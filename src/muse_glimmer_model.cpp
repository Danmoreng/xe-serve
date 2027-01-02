// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <span>
#include "muse_glimmer_model.hpp"
#include "host_util.hpp"
#include "muse_lora.hpp"
#include "muse_int4_defaults.hpp"
#include "muse_q4_strip.hpp"
#include "muse_dflash_l2_head.hpp"
#include "muse_dflash_w4_head.hpp"
#include "muse_q4_pack.hpp"
#include "muse_spec_policy.hpp"
#include "qwen4_adaptive_k.hpp"
#include "muse_swa_dma.hpp"
#include "env_flag.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "llama_inkling2_exl3_helpers.hpp"
#include "prefill_precision.hpp"
#include "safetensors.hpp"
#include "xe_core/paged_kv_table.hpp"
#include "xe_core/tp_prefill_overlap.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_lora.hpp"
#include "xefitq_v4_multigpu_plan.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

namespace {

inline float mg_bf2f_cpu(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t mg_f2bf_cpu(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

using xe2::f16_to_f32;
using xe2::f32_to_f16;

inline uint32_t ceil_div_u32(int a, int b) noexcept {
    return (uint32_t)((a + b - 1) / b);
}

struct MuseLinear {
    MuseQuantFormat fmt = MuseQuantFormat::BF16;
    int N = 0;
    int K = 0;
    void* w_dev = nullptr;      // BF16 [N, K] | Q4 Wp [N, K/2] | NVFP4 Wp [N, K/2]
    void* sc_dev = nullptr;     // Q4 Wsc [N, K/256] half | NVFP4 Wsc_e4m3 [N, K/16] uchar
    void* off_dev = nullptr;    // Q4 Woff [N, K/256] half
    float sc2 = 1.0f;           // NVFP4 tensor-level weight_scale_2
    size_t w_bytes = 0;
    size_t sc_bytes = 0;
    size_t off_bytes = 0;
    size_t weight_bytes = 0;
    bool q4_t16 = false;        // Q4 w_dev holds 16-row tiles with inline scales; sc_dev / off_dev are null
    std::vector<Q4Exl3Part> exl3_parts; // EXL3 mul1 super-tile parts (when fmt == EXL3_MUL1)
    int xefitq_id = -1;         // index into Impl::xefitq->slots when backed by XeFITQ v4.0/v4.1
    bool is_xefitq() const noexcept { return xefitq_id >= 0; }
};

// One allocation for weights, scales and offsets, in this order and sized by w_bytes / sc_bytes / off_bytes.
void alloc_linear_weights(L0Runtime& rt, MuseLinear& lin) {
    lin.w_dev = rt.alloc_device(lin.w_bytes + lin.sc_bytes + lin.off_bytes);
    uint8_t* tail = static_cast<uint8_t*>(lin.w_dev) + lin.w_bytes;
    lin.sc_dev = lin.sc_bytes > 0 ? tail : nullptr;
    lin.off_dev = lin.off_bytes > 0 ? tail + lin.sc_bytes : nullptr;
}

struct MuseLayerWeights {
    int layer_idx = 0;
    int global_idx = -1; // 0..num_global-1 when is_global
    bool is_global = false;
    bool use_rope = true;
    float rope_theta = 500000.0f;

    void* input_ln = nullptr;     // BF16 [D] centered (1 + w)
    void* post_attn_ln = nullptr; // BF16 [D] centered (1 + w), eps=post_norm_eps
    void* pre_ffn_ln = nullptr;   // BF16 [D] centered (1 + w), eps=rms_norm_eps
    void* post_ffn_ln = nullptr;  // BF16 [D] centered (1 + w), eps=post_norm_eps

    bool fused_qkvg = false;      // true when [Q | K | V | Gate] are concatenated into qkvg_proj (0 extra VRAM!)
    MuseLinear qkvg_proj;
    MuseLinear q_proj;
    MuseLinear k_proj;
    MuseLinear v_proj;
    MuseLinear gate_proj; // self_attn.gate_proj (output sigmoid gate)
    MuseLinear o_proj;

    bool fused_mlp_gu = false;    // true when [mlp_gate | mlp_up] are concatenated into mlp_gu (0 extra VRAM!)
    MuseLinear mlp_gu;
    MuseLinear mlp_gate;
    MuseLinear mlp_up;
    MuseLinear mlp_down;

    // KV Cache:
    //   SWA layers: BF16 ring [swa_ring_cap, H_kv_local, 128]
    //   Global layers (BF16): linear [max_seq, H_kv_local, 128]
    //   Global layers (Q4):   K_q4/V_q4 [max_seq, H_kv_local, 64] uchar, K_sc/K_off/V_sc/V_off [max_seq, H_kv_local, 4] half
    int kv_cap = 0;
    int ring_cap = 0; // >0 for SWA ring, 0 for linear global
    bool kv_q4 = false;
    size_t kv_slot_elems = 0; // BF16: uint16 elems/slot; Q4: uchar bytes/slot
    size_t sc_slot_elems = 0; // Q4: half elems/slot
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_sc = nullptr;
    void* k_off = nullptr;
    void* v_sc = nullptr;
    void* v_off = nullptr;

    struct LoraDevProj {
        void* a = nullptr;  // FP32 [rank, in_dim]
        void* bt = nullptr; // FP32 [rank, out_dim] (transposed B for coalesced q4_lora_b_add_bt_m8)
        int rank = 0;
        int in_dim = 0;
        int out_dim = 0;
        bool active() const { return a != nullptr && bt != nullptr && rank > 0; }
    };
    std::array<LoraDevProj, muse_lora_module_count()> lora{};
    float lora_scale = 0.0f;
};

struct MuseDFlashConvWeights {
    bool present = false;
    void* base_kernel = nullptr; // BF16 [2, 2, D]
    MuseLinear kernel_proj;      // [2 * 2 * (D / G), D]
};

struct MuseDFlashLayerWeights {
    void* input_ln = nullptr;     // BF16 [D] standard (w)
    void* post_attn_ln = nullptr; // BF16 [D] standard (w)
    void* q_norm = nullptr;       // BF16 [128]
    void* k_norm = nullptr;       // BF16 [128]

    MuseDFlashConvWeights attn_conv;
    MuseDFlashConvWeights mlp_conv;

    bool fused_qkv = false;
    MuseLinear qkv_proj; // optional fused [(Hq + 2*Hkv)*128, D]
    MuseLinear q_proj;
    MuseLinear k_proj;
    MuseLinear v_proj;
    MuseLinear o_proj;

    bool fused_mlp_gu = false;    // true when [mlp_gate | mlp_up] are concatenated into mlp_gu (0 extra VRAM!)
    MuseLinear mlp_gu;
    MuseLinear mlp_gate;
    MuseLinear mlp_up;
    MuseLinear mlp_down;

    // Context SWA ring cache: BF16 [df_ring_cap, H_kv_df, 128]
    void* k_cache = nullptr;
    void* v_cache = nullptr;
};

struct MuseDFlashRuntime {
    bool loaded = false;
    MuseDFlashConfig cfg;
    int ring_cap = 0;
    int ctx_pos = 0;
    int hq_local = 0;
    int hkv_local = 0;
    int inter_local = 0;
    bool tp_sharded = false;
    bool use_target_logit_transform = false;

    MuseLinear fc;           // [D, n_taps * D]
    void* hidden_norm = nullptr; // BF16 [D]
    void* final_norm = nullptr;  // BF16 [D]
    std::vector<MuseDFlashLayerWeights> layers;

    // CandidateSelector
    MuseLinear sel_hidden_proj;        // [rank, D]
    std::vector<uint16_t> pred_cb_host; // [V, rank] BF16 (host RAM, rank 0 only on TP=2)
    std::vector<uint16_t> succ_cb_host; // [V, rank] BF16 (host RAM, rank 0 only on TP=2)

    // Scratch buffers (allocated once at load)
    static constexpr int kMaxCtxChunk = 512;
    void* d_taps[5] = {nullptr, nullptr, nullptr, nullptr, nullptr}; // [max_tap_rows, D] BF16
    int max_tap_rows = 0;
    int last_tap_rows = 0;
    int last_tap_pos0 = 0;

    void* d_packed_taps = nullptr; // [kMaxCtxChunk, 5 * D] BF16
    void* d_ctx_fc = nullptr;      // [kMaxCtxChunk, D] BF16
    void* d_ctx_h = nullptr;       // [kMaxCtxChunk, D] BF16
    void* d_ctx_k = nullptr;       // [kMaxCtxChunk, hkv_local * 128] BF16
    void* d_ctx_v = nullptr;       // [kMaxCtxChunk, hkv_local * 128] BF16

    void* d_blk_ids = nullptr;     // [B] int32
    int* h_blk_ids = nullptr;      // pinned [B] int32
    void* d_res = nullptr;         // [B, D] BF16
    void* d_h = nullptr;           // [B, D] BF16
    void* d_conv_delta = nullptr;  // [B, 4 * (D / G)] BF16
    void* d_conv_tmp = nullptr;    // [B, D] BF16
    void* d_qkv = nullptr;         // [B, (hq_local + 2*hkv_local) * 128] BF16
    void* d_q = nullptr;           // [B, hq_local * 128] BF16
    void* d_k = nullptr;           // [B, hkv_local * 128] BF16
    void* d_v = nullptr;           // [B, hkv_local * 128] BF16
    void* d_attn_o = nullptr;      // [B, hq_local * 128] BF16
    void* d_o = nullptr;           // [B, D] BF16
    void* d_mlp_g = nullptr;       // [B, 2 * inter_local] BF16 (fused [gate | up]; d_mlp_u aliases second half)
    void* d_mlp_u = nullptr;       // [B, inter_local] BF16 alias into d_mlp_g + B * inter_local
    void* d_mlp_act = nullptr;     // [B, inter_local] BF16
    void* d_mlp_out = nullptr;     // [B, D] BF16
    void* d_skv_m = nullptr;       // [B, hq_local, kMaxSkvSplits] float32 (cooperative SLM split-KV)
    void* d_skv_l = nullptr;       // [B, hq_local, kMaxSkvSplits] float32
    void* d_skv_o = nullptr;       // [B, hq_local, kMaxSkvSplits, 128] float32
    void* d_sel_h = nullptr;       // [B, rank] BF16
    uint16_t* h_sel_h = nullptr;   // pinned [B, rank] BF16

    uint64_t calls_total = 0;
    uint64_t proposed_total = 0;
    uint64_t accepted_total = 0;
    MuseDFlashL2Head l2_head;
    MuseDFlashW4FullHead w4_head;
};

// Helper: pick first existing tensor key from candidates.
const TensorView* find_any_tensor(const SafetensorsStore& st, std::initializer_list<std::string> names,
                                  std::string* matched_name = nullptr) {
    for (const auto& nm : names) {
        if (st.has(nm)) {
            if (matched_name) *matched_name = nm;
            return &st.get(nm);
        }
    }
    return nullptr;
}

// Convert raw tensor buffer (BF16 / F16 / F32) to BF16 vector on host.
void tensor_to_bf16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                         const TensorView& tv, std::vector<uint16_t>& out,
                         size_t row_off = 0, size_t n_rows = 0, size_t row_cols = 0) {
    const size_t total_elems = [&] {
        size_t p = 1;
        for (int64_t d : tv.shape) p *= (size_t)d;
        return p;
    }();
    const size_t elem_b = (tv.dtype == "F32") ? 4 : ((tv.dtype == "BF16" || tv.dtype == "F16") ? 2 : 0);
    if (elem_b == 0) {
        throw std::runtime_error("MuseGlimmer: unsupported floating dtype '" + tv.dtype + "'");
    }
    std::vector<uint8_t> raw(total_elems * elem_b);
    stream.read_host(st, tv, raw.data());

    const size_t start_e = (n_rows > 0) ? (row_off * row_cols) : 0;
    const size_t count_e = (n_rows > 0) ? (n_rows * row_cols) : total_elems;
    if (start_e + count_e > total_elems) {
        throw std::runtime_error("MuseGlimmer: tensor slice out of bounds");
    }
    out.resize(count_e);
    if (tv.dtype == "BF16") {
        std::memcpy(out.data(), raw.data() + start_e * 2, count_e * 2);
    } else if (tv.dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data()) + start_e;
        for (size_t i = 0; i < count_e; ++i) out[i] = mg_f2bf_cpu(f16_to_f32(src[i]));
    } else {
        const float* src = reinterpret_cast<const float*>(raw.data()) + start_e;
        for (size_t i = 0; i < count_e; ++i) out[i] = mg_f2bf_cpu(src[i]);
    }
}

// Convert raw scale/offset tensor (F16 / BF16 / F32) to FP16 (half) vector on host.
// Supports both [full_n, full_g] and transposed [full_g, full_n] layouts.
void tensor_to_f16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                        const TensorView& tv, std::vector<uint16_t>& out,
                        int full_n, int full_g, int row_off, int n_rows, int col_off, int n_cols) {
    const size_t elem_b = (tv.dtype == "F32") ? 4 : ((tv.dtype == "BF16" || tv.dtype == "F16") ? 2 : 0);
    if (elem_b == 0) {
        throw std::runtime_error("MuseGlimmer: unsupported scale/offset dtype '" + tv.dtype + "'");
    }
    const size_t full_elems = (size_t)full_n * (size_t)full_g;
    if (tv.nbytes != full_elems * elem_b) {
        throw std::runtime_error("MuseGlimmer: scale/offset byte size mismatch (expected " +
                                 std::to_string(full_elems * elem_b) + ", got " + std::to_string(tv.nbytes) + ")");
    }
    const bool transposed = (tv.shape.size() == 2 && tv.shape[0] == full_g && tv.shape[1] == full_n && full_n != full_g);
    std::vector<uint8_t> raw(tv.nbytes);
    stream.read_host(st, tv, raw.data());

    out.resize((size_t)n_rows * (size_t)n_cols);
    auto read_one_f16 = [&](size_t idx) -> uint16_t {
        if (tv.dtype == "F16") {
            uint16_t h = 0;
            std::memcpy(&h, raw.data() + idx * 2, 2);
            return h;
        }
        if (tv.dtype == "BF16") {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + idx * 2, 2);
            return f32_to_f16(mg_bf2f_cpu(b));
        }
        float f = 0.0f;
        std::memcpy(&f, raw.data() + idx * 4, 4);
        return f32_to_f16(f);
    };
    for (int r = 0; r < n_rows; ++r) {
        const size_t dbase = (size_t)r * (size_t)n_cols;
        if (!transposed && tv.dtype == "F16") {
            const size_t sbase = (size_t)(row_off + r) * (size_t)full_g + (size_t)col_off;
            std::memcpy(out.data() + dbase, raw.data() + sbase * 2, (size_t)n_cols * 2);
        } else {
            for (int c = 0; c < n_cols; ++c) {
                const size_t sidx = transposed
                                        ? ((size_t)(col_off + c) * (size_t)full_n + (size_t)(row_off + r))
                                        : ((size_t)(row_off + r) * (size_t)full_g + (size_t)(col_off + c));
                out[dbase + (size_t)c] = read_one_f16(sidx);
            }
        }
    }
}

void load_codebook_bf16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                             const std::string& base_name, int V, int rank, std::vector<uint16_t>& out) {
    const TensorView* tv_raw = find_any_tensor(st, {base_name, base_name + ".weight", base_name + "_packed"});
    if (!tv_raw) {
        throw std::runtime_error("MuseDFlash: missing candidate_selector codebook '" + base_name + "'");
    }
    if (tv_raw->dtype == "BF16" || tv_raw->dtype == "F16" || tv_raw->dtype == "F32") {
        tensor_to_bf16_host(st, stream, *tv_raw, out);
        if (out.size() != (size_t)V * (size_t)rank) {
            throw std::runtime_error("MuseDFlash: codebook '" + base_name + "' element count mismatch");
        }
        return;
    }
    // Optional fractional_q4 quantized codebook (gs=256)
    const TensorView* tv_sc = find_any_tensor(st, {
        base_name + "_scale", base_name + "_scales", base_name + ".weight_scale", base_name + ".scales"
    });
    const TensorView* tv_off = find_any_tensor(st, {
        base_name + "_offset", base_name + "_offsets", base_name + ".weight_offset", base_name + ".offsets"
    });
    if (!tv_sc || !tv_off || (rank % 256) != 0 || tv_raw->nbytes != (size_t)V * (size_t)(rank / 2)) {
        throw std::runtime_error("MuseDFlash: unsupported quantized codebook layout for '" + base_name + "'");
    }
    const int G = rank / 256;
    std::vector<uint8_t> wp(tv_raw->nbytes);
    stream.read_host(st, *tv_raw, wp.data());
    std::vector<uint16_t> sc, off;
    tensor_to_f16_host(st, stream, *tv_sc, sc, V, G, 0, V, 0, G);
    tensor_to_f16_host(st, stream, *tv_off, off, V, G, 0, V, 0, G);
    out.resize((size_t)V * (size_t)rank);
    for (int v = 0; v < V; ++v) {
        const uint8_t* wrow = wp.data() + (size_t)v * (size_t)(rank / 2);
        uint16_t* drow = out.data() + (size_t)v * (size_t)rank;
        for (int g = 0; g < G; ++g) {
            const float s = f16_to_f32(sc[(size_t)v * (size_t)G + (size_t)g]);
            const float o = f16_to_f32(off[(size_t)v * (size_t)G + (size_t)g]);
            for (int j = 0; j < 128; ++j) {
                const uint8_t b = wrow[(size_t)g * 128ULL + (size_t)j];
                drow[(size_t)g * 256ULL + (size_t)(2 * j)]     = mg_f2bf_cpu(((float)(b & 0xFu) + o) * s);
                drow[(size_t)g * 256ULL + (size_t)(2 * j + 1)] = mg_f2bf_cpu(((float)(b >> 4)   + o) * s);
            }
        }
    }
}

float read_scalar_f32(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream, const TensorView& tv) {
    if (tv.dtype == "F32" && tv.nbytes == 4) {
        float v = 1.0f;
        stream.read_host(st, tv, &v);
        return v;
    }
    if (tv.dtype == "BF16" && tv.nbytes == 2) {
        uint16_t b = 0;
        stream.read_host(st, tv, &b);
        return mg_bf2f_cpu(b);
    }
    if (tv.dtype == "F16" && tv.nbytes == 2) {
        uint16_t h = 0;
        stream.read_host(st, tv, &h);
        return f16_to_f32(h);
    }
    throw std::runtime_error("MuseGlimmer: unsupported scalar tensor dtype '" + tv.dtype + "'");
}

void* upload_bf16_vec(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                      const TensorView& tv, size_t expected_elems) {
    std::vector<uint16_t> h;
    tensor_to_bf16_host(st, stream, tv, h);
    if (h.size() != expected_elems) {
        throw std::runtime_error("MuseGlimmer: BF16 tensor element count mismatch (expected " +
                                 std::to_string(expected_elems) + ", got " + std::to_string(h.size()) + ")");
    }
    void* dev = rt.alloc_device(expected_elems * sizeof(uint16_t));
    {
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(dev, h.data(), expected_elems * sizeof(uint16_t));
        rt.sync();
    }
    return dev;
}

// Load one linear weight (full, column-sliced, or row-sliced) supporting BF16, fractional_q4 (gs=256), NVFP4 (gs=16), and EXL3 (mul1).
// Fail-closed: only allows the model's declared quant_format or BF16 (for unquantized layers in mixed quant configs).
MuseLinear load_muse_linear(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                            const std::string& base_name, MuseQuantFormat model_fmt,
                            int full_n, int full_k,
                            int row_off, int local_n, int col_off, int local_k,
                            size_t& weight_vram_acc,
                            const Exl3Config* exl3_cfg = nullptr,
                            bool transpose_q4_scales = true,
                            bool host_resident = false) {
    MuseLinear lin;
    lin.N = local_n;
    lin.K = local_k;

    // Native EXL3 (mul1) path: reuses shared Hadamard-128 super-tile packing (1x, --tp 2, --pp auto).
    if (st.has(base_name + ".qweight") || st.has(base_name + ".trellis")) {
        if (model_fmt != MuseQuantFormat::EXL3_MUL1 || exl3_cfg == nullptr) {
            throw std::runtime_error("MuseGlimmer: fail-closed: EXL3 tensor '" + base_name +
                                     "' found in non-EXL3 model (" + muse_quant_format_name(model_fmt) + ")");
        }
        const auto& meta = exl3_cfg->require_exl3_mul1(base_name);
        const TensorView& tv_tr = st.has(base_name + ".trellis") ? st.get(base_name + ".trellis")
                                                                 : st.get(base_name + ".qweight");
        const TensorView& tv_suh = st.get(base_name + ".suh");
        const TensorView& tv_svh = st.get(base_name + ".svh");
        const int stored_k = tv_suh.shape.empty() ? 0 : (int)tv_suh.shape[0];
        const int stored_n = tv_svh.shape.empty() ? 0 : (int)tv_svh.shape[0];
        const int local_n_pad = ((local_n + 127) / 128) * 128;
        if (stored_k != full_k || (stored_k % 128) != 0 ||
            stored_n < full_n || stored_n >= full_n + 128 || (stored_n % 128) != 0 ||
            (col_off % 128) != 0 || (local_k % 128) != 0 ||
            (row_off % 128) != 0 || row_off + local_n_pad > stored_n) {
            throw std::runtime_error("MuseGlimmer: EXL3 shape/slice alignment mismatch for '" + base_name + "'");
        }
        std::vector<uint16_t> full_tr(tv_tr.nbytes / 2);
        stream.read_host(st, tv_tr, full_tr.data());
        std::vector<uint16_t> suh_all, svh_all;
        tensor_to_f16_host(st, stream, tv_suh, suh_all, stored_k, 1, col_off, local_k, 0, 1);
        tensor_to_f16_host(st, stream, tv_svh, svh_all, stored_n, 1, row_off, local_n_pad, 0, 1);

        // Slice trellis [stored_k/16, stored_n/16, bits2*8] if TP-sharded, else pack directly.
        const int kb_full = stored_k / 16, nb_full = stored_n / 16;
        const int kb_loc = local_k / 16, nb_loc = local_n_pad / 16;
        const int kb_off = col_off / 16, nb_off = row_off / 16;
        const int tile_u16 = meta.bits2 * 8;
        std::vector<uint16_t> loc_tr;
        const uint16_t* tr_ptr = full_tr.data();
        if (kb_off != 0 || kb_loc != kb_full || nb_off != 0 || nb_loc != nb_full) {
            loc_tr.resize((size_t)kb_loc * (size_t)nb_loc * (size_t)tile_u16);
            for (int kb = 0; kb < kb_loc; ++kb) {
                const size_t src_off = ((size_t)(kb_off + kb) * (size_t)nb_full + (size_t)nb_off) * (size_t)tile_u16;
                const size_t dst_off = ((size_t)kb * (size_t)nb_loc) * (size_t)tile_u16;
                std::memcpy(loc_tr.data() + dst_off, full_tr.data() + src_off,
                            (size_t)nb_loc * (size_t)tile_u16 * sizeof(uint16_t));
            }
            tr_ptr = loc_tr.data();
        }
        std::vector<uint32_t> w_pack;
        exl3_pack_supertile(tr_ptr, local_k, local_n_pad, meta.bits2, w_pack);

        Q4Exl3Part dp{};
        dp.bits2 = meta.bits2;
        dp.K = local_k;
        dp.N = local_n_pad;
        dp.col_offset = 0;
        const size_t wp_b = w_pack.size() * sizeof(uint32_t);
        const size_t suh_b = suh_all.size() * sizeof(uint16_t);
        const size_t svh_b = svh_all.size() * sizeof(uint16_t);
        dp.w_pack = rt.alloc_device(wp_b);
        dp.suh = rt.alloc_device(suh_b);
        dp.svh = rt.alloc_device(svh_b);
        {
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(dp.w_pack, w_pack.data(), wp_b);   // h2d-batch-synced
            rt.h2d(dp.suh, suh_all.data(), suh_b);    // h2d-batch-synced
            rt.h2d(dp.svh, svh_all.data(), svh_b);    // h2d-batch-synced
            rt.sync();
        }
        lin.fmt = MuseQuantFormat::EXL3_MUL1;
        lin.exl3_parts.push_back(dp);
        lin.weight_bytes = wp_b + suh_b + svh_b;
        weight_vram_acc += lin.weight_bytes;
        return lin;
    }

    const TensorView* tv_sc2 = find_any_tensor(st, {base_name + ".weight_scale_2"});
    const TensorView* tv_off = find_any_tensor(st, {
        base_name + ".weight_offset", base_name + ".weight_offsets",
        base_name + ".weight_zero_point", base_name + ".weight_zero_points",
        base_name + ".offsets", base_name + ".offset"
    });
    const TensorView* tv_wp = find_any_tensor(st, {base_name + ".weight_packed", base_name + ".weight"});
    if (!tv_wp) {
        throw std::runtime_error("MuseGlimmer: missing weight tensor for '" + base_name + "'");
    }

    const bool is_nvfp4 = (tv_sc2 != nullptr);
    const bool is_packed_int = (tv_wp->dtype == "U8" || tv_wp->dtype == "UINT8" ||
                                tv_wp->dtype == "I32" || tv_wp->dtype == "U32");
    const bool is_q4 = (!is_nvfp4) && (tv_off != nullptr || st.has(base_name + ".weight_packed") ||
                                       (model_fmt == MuseQuantFormat::FRACTIONAL_Q4 && is_packed_int));

    if (is_nvfp4) {
        if (model_fmt != MuseQuantFormat::NVFP4) {
            throw std::runtime_error("MuseGlimmer: fail-closed: NVFP4 tensor '" + base_name +
                                     "' found in non-NVFP4 model (" + muse_quant_format_name(model_fmt) + ")");
        }
        if ((full_k % 16) != 0 || (col_off % 16) != 0 || (local_k % 16) != 0) {
            throw std::runtime_error("MuseGlimmer: NVFP4 K/slice must be divisible by 16 for '" + base_name + "'");
        }
        const TensorView* tv_sc = find_any_tensor(st, {base_name + ".weight_scale", base_name + ".weight_scales"});
        if (!tv_sc) throw std::runtime_error("MuseGlimmer: missing NVFP4 weight_scale for '" + base_name + "'");
        if (tv_wp->dtype != "U8" && tv_wp->dtype != "UINT8") {
            throw std::runtime_error("MuseGlimmer: NVFP4 weight must be U8 for '" + base_name + "' (got " + tv_wp->dtype + ")");
        }
        lin.fmt = MuseQuantFormat::NVFP4;
        lin.sc2 = read_scalar_f32(st, stream, *tv_sc2);

        const size_t full_k2 = (size_t)full_k / 2;
        const size_t loc_k2 = (size_t)local_k / 2;
        const size_t full_k16 = (size_t)full_k / 16;
        const size_t loc_k16 = (size_t)local_k / 16;
        const size_t wp_bytes = (size_t)local_n * loc_k2;
        const size_t sc_bytes = (size_t)local_n * loc_k16;
        lin.w_dev = rt.alloc_device(wp_bytes);
        lin.sc_dev = rt.alloc_device(sc_bytes);

        if (row_off == 0 && local_n == full_n && col_off == 0 && local_k == full_k) {
            stream.upload(st, *tv_wp, lin.w_dev);
            stream.upload(st, *tv_sc, lin.sc_dev);
        } else {
            std::vector<uint8_t> raw_w(tv_wp->nbytes);
            std::vector<uint8_t> raw_s(tv_sc->nbytes);
            stream.read_host(st, *tv_wp, raw_w.data());
            stream.read_host(st, *tv_sc, raw_s.data());
            std::vector<uint8_t> sl_w(wp_bytes);
            std::vector<uint8_t> sl_s(sc_bytes);
            for (int r = 0; r < local_n; ++r) {
                std::memcpy(sl_w.data() + (size_t)r * loc_k2,
                            raw_w.data() + (size_t)(row_off + r) * full_k2 + (size_t)(col_off / 2), loc_k2);
                std::memcpy(sl_s.data() + (size_t)r * loc_k16,
                            raw_s.data() + (size_t)(row_off + r) * full_k16 + (size_t)(col_off / 16), loc_k16);
            }
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(lin.w_dev, sl_w.data(), wp_bytes); // h2d-batch-synced
            rt.h2d(lin.sc_dev, sl_s.data(), sc_bytes); // h2d-batch-synced
            rt.sync();
        }
        lin.w_bytes = wp_bytes;
        lin.sc_bytes = sc_bytes;
        lin.weight_bytes = wp_bytes + sc_bytes;
        weight_vram_acc += lin.weight_bytes;
        return lin;
    }

    if (is_q4) {
        if (model_fmt != MuseQuantFormat::FRACTIONAL_Q4) {
            throw std::runtime_error("MuseGlimmer: fail-closed: fractional_q4 tensor '" + base_name +
                                     "' found in non-fractional_q4 model (" + muse_quant_format_name(model_fmt) + ")");
        }
        if ((full_k % 256) != 0 || (col_off % 256) != 0 || (local_k % 256) != 0) {
            throw std::runtime_error("MuseGlimmer: fractional_q4 K/slice must be divisible by 256 for '" + base_name + "'");
        }
        const TensorView* tv_sc = find_any_tensor(st, {
            base_name + ".weight_scale", base_name + ".weight_scales", base_name + ".scales", base_name + ".scale"
        });
        if (!tv_sc || !tv_off) {
            throw std::runtime_error("MuseGlimmer: missing fractional_q4 scale/offset for '" + base_name + "'");
        }
        if (!is_packed_int || tv_wp->nbytes != (size_t)full_n * (size_t)(full_k / 2)) {
            throw std::runtime_error("MuseGlimmer: fractional_q4 packed weight dtype/size mismatch for '" + base_name +
                                     "' (dtype=" + tv_wp->dtype + ", bytes=" + std::to_string(tv_wp->nbytes) + ")");
        }
        lin.fmt = MuseQuantFormat::FRACTIONAL_Q4;

        const size_t full_k2 = (size_t)full_k / 2;
        const size_t loc_k2 = (size_t)local_k / 2;
        const int full_g = full_k / 256;
        const int loc_g = local_k / 256;
        const size_t wp_bytes = (size_t)local_n * loc_k2;
        const size_t gs_bytes = (size_t)local_n * (size_t)loc_g * sizeof(uint16_t);
        lin.w_bytes = wp_bytes;
        lin.sc_bytes = gs_bytes;
        lin.off_bytes = gs_bytes;
        alloc_linear_weights(rt, lin);

        const bool whole = (row_off == 0 && local_n == full_n && col_off == 0 && local_k == full_k);
        if (whole) {
            stream.upload(st, *tv_wp, lin.w_dev);
        } else {
            std::vector<uint8_t> raw_w(tv_wp->nbytes);
            stream.read_host(st, *tv_wp, raw_w.data());
            std::vector<uint8_t> sl_w(wp_bytes);
            for (int r = 0; r < local_n; ++r) {
                std::memcpy(sl_w.data() + (size_t)r * loc_k2,
                            raw_w.data() + (size_t)(row_off + r) * full_k2 + (size_t)(col_off / 2), loc_k2);
            }
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(lin.w_dev, sl_w.data(), wp_bytes);
            rt.sync();
        }
        // Transpose FRACTIONAL_Q4 scales & offsets [local_n, loc_g] -> [loc_g, local_n] (0 extra VRAM)
        // for 100% coalesced 32-byte cache-line loads across all 16 lanes in M=1, M<=16, and M>16 kernels.
        // Note: embed_tokens passes transpose_q4_scales=false so mg_q4_embed_bf16 keeps [V, G] random-row locality.
        if (!transpose_q4_scales && whole && tv_sc->dtype == "F16" && tv_off->dtype == "F16") {
            stream.upload(st, *tv_sc, lin.sc_dev);
            stream.upload(st, *tv_off, lin.off_dev);
        } else {
            std::vector<uint16_t> h_sc, h_off;
            tensor_to_f16_host(st, stream, *tv_sc, h_sc, full_n, full_g, row_off, local_n, col_off / 256, loc_g);
            tensor_to_f16_host(st, stream, *tv_off, h_off, full_n, full_g, row_off, local_n, col_off / 256, loc_g);
            if (transpose_q4_scales) {
                std::vector<uint16_t> h_sc_t((size_t)loc_g * (size_t)local_n);
                std::vector<uint16_t> h_off_t((size_t)loc_g * (size_t)local_n);
                for (int r = 0; r < local_n; ++r) {
                    for (int g = 0; g < loc_g; ++g) {
                        const size_t src_i = (size_t)r * (size_t)loc_g + (size_t)g;
                        const size_t dst_i = (size_t)g * (size_t)local_n + (size_t)r;
                        h_sc_t[dst_i] = h_sc[src_i];
                        h_off_t[dst_i] = h_off[src_i];
                    }
                }
                h_sc.swap(h_sc_t);
                h_off.swap(h_off_t);
            }
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(lin.sc_dev, h_sc.data(), gs_bytes); // h2d-batch-synced
            rt.h2d(lin.off_dev, h_off.data(), gs_bytes); // h2d-batch-synced
            rt.sync();
        }
        lin.weight_bytes = wp_bytes + 2 * gs_bytes;
        weight_vram_acc += lin.weight_bytes;
        return lin;
    }

    // BF16 (or F16/F32 converted to BF16)
    if (tv_wp->dtype != "BF16" && tv_wp->dtype != "F16" && tv_wp->dtype != "F32") {
        throw std::runtime_error("MuseGlimmer: fail-closed: unsupported tensor dtype '" + tv_wp->dtype +
                                 "' for '" + base_name + "'");
    }
    lin.fmt = MuseQuantFormat::BF16;
    const size_t bytes = (size_t)local_n * (size_t)local_k * sizeof(uint16_t);
    const bool whole = (row_off == 0 && local_n == full_n && col_off == 0 && local_k == full_k);
    if (host_resident && whole && tv_wp->dtype == "BF16") {
        // Row-gather tables (embed_tokens) stay in pinned host USM: the GPU kernel reads only the
        // rows it needs over PCIe, so the table costs 0 B of VRAM.
        lin.w_dev = rt.alloc_host_cached(bytes);
        stream.read_host(st, *tv_wp, lin.w_dev);
        lin.w_bytes = bytes;
        std::fprintf(stderr, "[muse_glimmer] embed_tokens: %.2f GiB BF16 in pinned host RAM (XE_EMBED_HOST=1)\n",
                     (double)bytes / 1073741824.0);
        return lin;
    }
    lin.w_dev = rt.alloc_device(bytes);
    if (whole && tv_wp->dtype == "BF16") {
        stream.upload(st, *tv_wp, lin.w_dev);
    } else {
        std::vector<uint16_t> full_bf16;
        tensor_to_bf16_host(st, stream, *tv_wp, full_bf16);
        if (full_bf16.size() != (size_t)full_n * (size_t)full_k) {
            throw std::runtime_error("MuseGlimmer: BF16 linear shape mismatch for '" + base_name + "'");
        }
        std::vector<uint16_t> sl((size_t)local_n * (size_t)local_k);
        for (int r = 0; r < local_n; ++r) {
            std::memcpy(sl.data() + (size_t)r * (size_t)local_k,
                        full_bf16.data() + (size_t)(row_off + r) * (size_t)full_k + (size_t)col_off,
                        (size_t)local_k * sizeof(uint16_t));
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(lin.w_dev, sl.data(), bytes);
        rt.sync();
    }
    lin.w_bytes = bytes;
    lin.weight_bytes = bytes;
    weight_vram_acc += bytes;
    return lin;
}

// Concatenate [q, k, v, gate] along output rows into one contiguous linear weight (0 extra VRAM!).
// Frees the 4 source allocations after a single synced D2D copy.
bool try_fuse_qkvg_linear(L0Runtime& rt, MuseLinear& q, MuseLinear& k, MuseLinear& v, MuseLinear& g,
                          MuseLinear& out) {
    if (q.is_xefitq() || k.is_xefitq() || v.is_xefitq() || g.is_xefitq()) return false;
    if (q.fmt != k.fmt || k.fmt != v.fmt || v.fmt != g.fmt) return false;
    if (q.K != k.K || k.K != v.K || v.K != g.K) return false;
    if (q.fmt != MuseQuantFormat::FRACTIONAL_Q4 && q.fmt != MuseQuantFormat::BF16) return false;

    MuseLinear* parts[4] = {&q, &k, &v, &g};
    out = MuseLinear{};
    out.fmt = q.fmt;
    out.K = q.K;
    for (auto* p : parts) {
        out.N += p->N;
        out.w_bytes += p->w_bytes;
        out.sc_bytes += p->sc_bytes;
        out.off_bytes += p->off_bytes;
        out.weight_bytes += p->weight_bytes;
    }
    alloc_linear_weights(rt, out);

    size_t w_off = 0;
    int col_off = 0;
    const int G = (out.fmt == MuseQuantFormat::FRACTIONAL_Q4) ? (out.K / 256) : 0;
    for (auto* p : parts) {
        rt.d2d(static_cast<uint8_t*>(out.w_dev) + w_off, p->w_dev, p->w_bytes);
        w_off += p->w_bytes;
        if (p->sc_bytes > 0 && G > 0) {
            // sc_dev / off_dev are stored in [G, N] layout: concatenate each group row g along N.
            const size_t part_row_b = (size_t)p->N * sizeof(uint16_t);
            const size_t out_row_b  = (size_t)out.N * sizeof(uint16_t);
            const size_t dst_col_b  = (size_t)col_off * sizeof(uint16_t);
            for (int g = 0; g < G; ++g) {
                rt.d2d(static_cast<uint8_t*>(out.sc_dev) + (size_t)g * out_row_b + dst_col_b,
                       static_cast<const uint8_t*>(p->sc_dev) + (size_t)g * part_row_b, part_row_b);
                if (p->off_bytes > 0) {
                    rt.d2d(static_cast<uint8_t*>(out.off_dev) + (size_t)g * out_row_b + dst_col_b,
                           static_cast<const uint8_t*>(p->off_dev) + (size_t)g * part_row_b, part_row_b);
                }
            }
        }
        col_off += p->N;
    }
    rt.sync();
    for (auto* p : parts) {
        rt.free_device(p->w_dev, p->w_bytes + p->sc_bytes + p->off_bytes);
        p->w_dev = p->sc_dev = p->off_dev = nullptr;
    }
    return true;
}

// Concatenate [mlp_gate, mlp_up] along output rows into one contiguous linear weight (0 extra VRAM!).
// Transposed FRACTIONAL_Q4 scales/offsets [G, I] are concatenated cleanly into [G, 2*I]; frees the 2 source buffers.
bool try_fuse_mlp_gu_linear(L0Runtime& rt, MuseLinear& g, MuseLinear& u, MuseLinear& out) {
    if (g.is_xefitq() || u.is_xefitq()) return false;
    if (g.fmt != u.fmt || g.K != u.K || g.N != u.N) return false;
    if (g.fmt != MuseQuantFormat::FRACTIONAL_Q4 && g.fmt != MuseQuantFormat::BF16) return false;

    MuseLinear* parts[2] = {&g, &u};
    out = MuseLinear{};
    out.fmt = g.fmt;
    out.K = g.K;
    for (auto* p : parts) {
        out.N += p->N;
        out.w_bytes += p->w_bytes;
        out.sc_bytes += p->sc_bytes;
        out.off_bytes += p->off_bytes;
        out.weight_bytes += p->weight_bytes;
    }
    alloc_linear_weights(rt, out);

    size_t w_off = 0;
    int col_off = 0;
    const int G = (out.fmt == MuseQuantFormat::FRACTIONAL_Q4) ? (out.K / 256) : 0;
    for (auto* p : parts) {
        rt.d2d(static_cast<uint8_t*>(out.w_dev) + w_off, p->w_dev, p->w_bytes);
        w_off += p->w_bytes;
        if (p->sc_bytes > 0 && G > 0) {
            const size_t part_row_b = (size_t)p->N * sizeof(uint16_t);
            const size_t out_row_b  = (size_t)out.N * sizeof(uint16_t);
            const size_t dst_col_b  = (size_t)col_off * sizeof(uint16_t);
            for (int grp = 0; grp < G; ++grp) {
                rt.d2d(static_cast<uint8_t*>(out.sc_dev) + (size_t)grp * out_row_b + dst_col_b,
                       static_cast<const uint8_t*>(p->sc_dev) + (size_t)grp * part_row_b, part_row_b);
                if (p->off_bytes > 0) {
                    rt.d2d(static_cast<uint8_t*>(out.off_dev) + (size_t)grp * out_row_b + dst_col_b,
                           static_cast<const uint8_t*>(p->off_dev) + (size_t)grp * part_row_b, part_row_b);
                }
            }
        }
        col_off += p->N;
    }
    rt.sync();
    for (auto* p : parts) {
        rt.free_device(p->w_dev, p->w_bytes + p->sc_bytes + p->off_bytes);
        p->w_dev = p->sc_dev = p->off_dev = nullptr;
    }
    return true;
}

MuseGlimmerTopKRow merge_tp2_topk_row(const MuseGlimmerTopKRow& r0, const MuseGlimmerTopKRow& r1) {
    MuseGlimmerTopKRow m;
    const int n0 = std::min(r0.count, MuseGlimmerTopKRow::kShardK);
    const int n1 = std::min(r1.count, MuseGlimmerTopKRow::kShardK);
    // Descending 2-way merge (val desc, idx asc tie-break).
    // Both shards are sorted descending by mg_top64_s2_f32; keep all up to kMaxCand sorted
    // so m.idx[0] is the true global argmax and top-k/top-p consumers see ordered candidates.
    int i = 0, j = 0, out = 0;
    while ((i < n0 || j < n1) && out < MuseGlimmerTopKRow::kMaxCand) {
        bool pick0 = false;
        if (i >= n0) {
            pick0 = false;
        } else if (j >= n1) {
            pick0 = true;
        } else {
            const float v0 = r0.val[i];
            const float v1 = r1.val[j];
            pick0 = (v0 > v1) || (v0 == v1 && r0.idx[i] < r1.idx[j]);
        }
        if (pick0) {
            m.val[out] = r0.val[i];
            m.idx[out] = r0.idx[i];
            ++i;
        } else {
            m.val[out] = r1.val[j];
            m.idx[out] = r1.idx[j];
            ++j;
        }
        ++out;
    }
    m.count = out;
    m.tail_bound = std::max(r0.tail_bound, r1.tail_bound);
    return m;
}

Exl3PrefillDtype resolve_muse_xefitq_policy() {
    if (const char* e = env_str("XE_PREFILL_PRECISION")) {
        return prefill_precision_to_exl3_dtype(parse_prefill_precision(e));
    }
    if (const char* e = env_str("XE_EXL3_PREFILL_DTYPE")) {
        return parse_exl3_prefill_dtype(e);
    }
    return Exl3PrefillDtype::Auto;
}

MuseGlimmerConfig load_muse_config_with_xefitq(const std::string& model_dir,
                                               bool& out_is_xefitq,
                                               bool& out_is_v4p1) {
    out_is_xefitq = false;
    out_is_v4p1 = false;
    {
        SafetensorsStore st_det;
        st_det.open_dir(model_dir);
        const XeFitqDetectResult det = detect_xefitq_format_or_throw(st_det);
        if (det.tag == QuantFormatTag::XeFitqV4 || det.tag == QuantFormatTag::XeFitqV4p1) {
            out_is_xefitq = true;
            out_is_v4p1 = (det.tag == QuantFormatTag::XeFitqV4p1);
        }
    }
    if (!out_is_xefitq) {
        return MuseGlimmerConfig::from_dir(model_dir);
    }
    try {
        return MuseGlimmerConfig::from_dir(model_dir);
    } catch (const std::exception&) {
        JsonVal root;
        if (!muse_detail::read_optional_json_file(std::filesystem::path(model_dir) / "config.json", root)) {
            throw;
        }
        root.obj.erase("quantization_config");
        if (auto it = root.obj.find("text_config"); it != root.obj.end() && it->second.type == JsonVal::Object) {
            it->second.obj.erase("quantization_config");
        }
        auto has_dt = [](const JsonVal& o) {
            return (o.has("dtype") && o.at("dtype").type == JsonVal::String && !o.at("dtype").str.empty()) ||
                   (o.has("torch_dtype") && o.at("torch_dtype").type == JsonVal::String && !o.at("torch_dtype").str.empty());
        };
        const bool root_has_dt = has_dt(root);
        const bool text_has_dt = root.has("text_config") && root.at("text_config").type == JsonVal::Object &&
                                 has_dt(root.at("text_config"));
        if (!root_has_dt && !text_has_dt) {
            JsonVal dt;
            dt.type = JsonVal::String;
            dt.str = "bfloat16";
            root.obj["dtype"] = std::move(dt);
        }
        return MuseGlimmerConfig::from_json(root, nullptr, nullptr);
    }
}

std::string find_muse_zipf_header_key(const SafetensorsStore& st, const std::string& base) {
    return find_kroq_zipf_header_key(st, base);
}

std::vector<uint16_t> decode_muse_zipf_bf16(const SafetensorsStore& st, const std::string& base,
                                            int expect_vocab, int expect_h,
                                            int row_off, int row_cnt) {
    if (row_off < 0 || row_cnt <= 0 || row_off + row_cnt > expect_vocab) {
        throw std::runtime_error("MuseGlimmer KroQ Zipf slice out of bounds on '" + base + "'");
    }
    const XeFitqZipfHostData z = load_xefitq_zipf_from_store_or_throw(st, base, expect_vocab, expect_h);
    const XeFitqZipfHeader& zh = z.index.hdr;
    std::vector<uint16_t> out_bf16((size_t)row_cnt * (size_t)zh.hidden_size, 0u);
    std::vector<float> row_f32(zh.k_pad, 0.0f);
    for (int r = 0; r < row_cnt; ++r) {
        const uint32_t tok = static_cast<uint32_t>(row_off + r);
        const uint8_t t = z.index.get_row_tier(tok);
        const size_t t_words = z.index.tier_payload_bytes(t) / sizeof(uint16_t);
        const auto t_span = std::span<const uint16_t>(z.payload_all.data() + z.tier_payload_off[t], t_words);
        if (!z.index.decode_embed_row_f32(tok, t_span, z.row_scale, z.row_offset, z.suh_bit1, row_f32)) {
            throw std::runtime_error("MuseGlimmer KroQ Zipf decode_embed_row_f32 failed");
        }
        uint16_t* dst = out_bf16.data() + (size_t)r * (size_t)zh.hidden_size;
        for (uint32_t k = 0; k < zh.hidden_size; ++k) dst[k] = mg_f2bf_cpu(row_f32[k]);
    }
    return out_bf16;
}

struct MuseXeFitqSlot {
    XeFitqV4Linear w{};
    std::vector<float> h_suh_f32; // populated only when XE_LORA is active, cleared after LoRA load
    std::vector<float> h_svh_f32; // populated only when XE_LORA is active, cleared after LoRA load

    MuseXeFitqSlot() = default;
    MuseXeFitqSlot(const MuseXeFitqSlot&) = delete;
    MuseXeFitqSlot& operator=(const MuseXeFitqSlot&) = delete;
    MuseXeFitqSlot(MuseXeFitqSlot&&) noexcept = default;
    MuseXeFitqSlot& operator=(MuseXeFitqSlot&& o) noexcept {
        if (this != &o) {
            release();
            w = std::move(o.w);
            h_suh_f32 = std::move(o.h_suh_f32);
            h_svh_f32 = std::move(o.h_svh_f32);
        }
        return *this;
    }
    ~MuseXeFitqSlot() { release(); }

    void release() noexcept {
        w.release();
        h_suh_f32.clear();
        h_svh_f32.clear();
    }

    size_t device_bytes() const noexcept {
        return w.total_vram_bytes();
    }

    static std::vector<float> read_sign_vec_f32(const SafetensorsStore& st, const std::string& key,
                                                uint32_t total_len, uint32_t begin, uint32_t count) {
        std::vector<float> out(count, 1.0f);
        if (!st.has(key)) return out;
        const TensorView& tv = st.get(key);
        if (tv.dtype == "U8" && tv.nbytes == (size_t)(total_len + 7u) / 8u) {
            std::vector<uint8_t> bits(tv.nbytes);
            st.read_tensor(tv, bits.data());
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t k = begin + i;
                out[i] = (((bits[k >> 3] >> (k & 7u)) & 1u) != 0u) ? -1.0f : 1.0f;
            }
        } else if (tv.dtype == "F16" && tv.nbytes == (size_t)total_len * 2u) {
            std::vector<uint16_t> h(total_len);
            st.read_tensor(tv, h.data());
            for (uint32_t i = 0; i < count; ++i) out[i] = f16_to_f32(h[begin + i]);
        } else if (tv.dtype == "BF16" && tv.nbytes == (size_t)total_len * 2u) {
            std::vector<uint16_t> b(total_len);
            st.read_tensor(tv, b.data());
            for (uint32_t i = 0; i < count; ++i) out[i] = mg_bf2f_cpu(b[begin + i]);
        } else if (tv.dtype == "F32" && tv.nbytes == (size_t)total_len * 4u) {
            std::vector<float> f(total_len);
            st.read_tensor(tv, f.data());
            for (uint32_t i = 0; i < count; ++i) out[i] = f[begin + i];
        }
        return out;
    }

    void load_shard(L0Runtime& r, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
                    const std::string& base_name, const XeFitqV4ShardSpec& shard,
                    XeFitqV4HMode h_in_mode, bool keep_host_lora_signs) {
        MuseXeFitqSlot tmp;
        try {
            // XeFitqV4Linear::load uploads d_suh_f16 (when FLAG_SUH_IS_FP16) or d_suh_bit1 plus d_suh_bf16.
            tmp.w.load(r, st, stream, base_name, shard, h_in_mode);
            if (keep_host_lora_signs) {
                const std::string hdr_key = XeFitqV4Linear::find_header_key(st, base_name);
                const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
                const uint32_t k_begin = tmp.w.slice.col_begin;
                const uint32_t k_cnt = tmp.w.hdr.k_pad;
                const uint32_t full_k = tmp.w.slice.full_k_pad;
                std::vector<float> suh_f32;
                if (tmp.w.hdr.suh_is_fp16() && st.has(stem + ".suh_f16")) {
                    suh_f32 = read_sign_vec_f32(st, stem + ".suh_f16", full_k, k_begin, k_cnt);
                } else if (tmp.w.hdr.suh_is_fp16() && st.has(stem + ".suh")) {
                    suh_f32 = read_sign_vec_f32(st, stem + ".suh", full_k, k_begin, k_cnt);
                } else if (st.has(stem + ".suh_bit1")) {
                    suh_f32 = read_sign_vec_f32(st, stem + ".suh_bit1", full_k, k_begin, k_cnt);
                } else if (st.has(stem + ".suh_f16")) {
                    suh_f32 = read_sign_vec_f32(st, stem + ".suh_f16", full_k, k_begin, k_cnt);
                } else if (st.has(stem + ".suh")) {
                    suh_f32 = read_sign_vec_f32(st, stem + ".suh", full_k, k_begin, k_cnt);
                }
                if (!suh_f32.empty()) tmp.h_suh_f32 = std::move(suh_f32);
                const uint32_t n_begin = tmp.w.slice.row_begin;
                const uint32_t n_cnt = tmp.w.hdr.n_pad;
                const uint32_t full_n = tmp.w.slice.full_n_pad;
                if (st.has(stem + ".svh")) {
                    tmp.h_svh_f32 = read_sign_vec_f32(st, stem + ".svh", full_n, n_begin, n_cnt);
                } else {
                    tmp.h_svh_f32.assign(n_cnt, 1.0f);
                }
                const float g = tmp.w.raw_g_scale;
                std::vector<float> s_row_f32;
                if (tmp.w.hdr.has_s_row() && st.has(stem + ".s_row")) {
                    s_row_f32 = read_sign_vec_f32(st, stem + ".s_row", full_n, n_begin, n_cnt);
                }
                for (uint32_t i = 0; i < n_cnt; ++i) {
                    const float sr = (i < s_row_f32.size()) ? s_row_f32[i] : 1.0f;
                    tmp.h_svh_f32[i] *= sr * g;
                }
            }
        } catch (...) {
            tmp.release();
            throw;
        }
        *this = std::move(tmp);
    }
};

struct MuseXeFitqScratch {
    L0Runtime* rt = nullptr;
    void* d_a_f16 = nullptr;
    size_t a_f16_bytes = 0;
    void* d_a_i8 = nullptr;
    size_t a_i8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;
    int cap_rows = 0;
    int a8_cap_rows = 0;
    int cap_k = 0;

    MuseXeFitqScratch() = default;
    MuseXeFitqScratch(const MuseXeFitqScratch&) = delete;
    MuseXeFitqScratch& operator=(const MuseXeFitqScratch&) = delete;
    ~MuseXeFitqScratch() { release(); }

    void release() noexcept {
        if (rt) {
            if (d_strip) { try { rt->free_device(d_strip, strip_bytes); } catch (...) {} }
            if (d_sx)    { try { rt->free_device(d_sx, sx_bytes); } catch (...) {} }
            if (d_a_i8)  { try { rt->free_device(d_a_i8, a_i8_bytes); } catch (...) {} }
            if (d_a_f16) { try { rt->free_device(d_a_f16, a_f16_bytes); } catch (...) {} }
        }
        d_strip = d_sx = d_a_i8 = d_a_f16 = nullptr;
        strip_bytes = sx_bytes = a_i8_bytes = a_f16_bytes = 0;
        cap_rows = a8_cap_rows = cap_k = 0;
        rt = nullptr;
    }

    void ensure(L0Runtime& r, int max_rows, int max_k, int max_n, int xe_cores) {
        const int vram_row_cap = (r.total_vram_bytes_ > 0 && r.total_vram_bytes_ <= (16ULL << 30)) ? 1024
                               : (r.total_vram_bytes_ > 0 && r.total_vram_bytes_ < (24ULL << 30))  ? 2048
                               : 4096;
        const bool no_bigm_hoist = env_flag_on("XE_MUSE_NO_BIGM_ACTQ_HOIST");
        const int a8_vram_cap = (!no_bigm_hoist && r.total_vram_bytes_ >= (24ULL << 30)) ? 8192 : vram_row_cap;
        const int eff_rows    = std::max(1, std::min(max_rows, vram_row_cap));
        const int eff_a8_rows = std::max(eff_rows, std::min(max_rows, a8_vram_cap));
        if (rt == &r && eff_rows <= cap_rows && eff_a8_rows <= a8_cap_rows &&
            max_k <= cap_k && d_a_f16 != nullptr) return;
        release();
        rt = &r;
        const size_t need_f16 = (size_t)eff_rows * (size_t)max_k * sizeof(uint16_t);
        const size_t need_i8  = (size_t)eff_a8_rows * (size_t)max_k;
        // Contiguous scale scratch: fits both 4-way per-row ActQ4 AND per-128-group g128 ActQ.
        const size_t sx_per_row = std::max<size_t>(4ULL, (static_cast<size_t>(max_k) + 127ULL) / 128ULL);
        const size_t need_sx  = std::max<size_t>(sx_per_row * (size_t)eff_a8_rows * sizeof(float), 4096ULL);
        const size_t strip_cap = (r.total_vram_bytes_ >= (24ULL << 30) && xe_cores >= 32)
            ? (size_t(40) << 20) : (size_t(20) << 20);
        const int strip_n = xefitq_v4_l2_strip_n_s8(std::max(128, max_n), std::max(256, max_k),
                                                    xe_cores, strip_cap);
        const size_t need_strip = std::min<size_t>(
            strip_cap,
            std::max<size_t>(size_t(4) << 20,
                             (size_t)strip_n * (size_t)max_k * sizeof(uint16_t)));
        try {
            d_a_f16 = r.alloc_device(need_f16, 64); a_f16_bytes = need_f16;
            d_a_i8  = r.alloc_device(need_i8, 64);  a_i8_bytes  = need_i8;
            d_sx    = r.alloc_device(need_sx, 64);  sx_bytes    = need_sx;
            d_strip = r.alloc_device(need_strip, 64); strip_bytes = need_strip;
            cap_rows = eff_rows;
            a8_cap_rows = eff_a8_rows;
            cap_k = max_k;
        } catch (...) {
            release();
            throw;
        }
    }
};

struct MuseXeFitqState {
    bool is_v4p1 = false;
    bool no_kroq_fusion = false; // XE_MUSE_NO_KROQ_FUSION=1 rolls back fused Muse KroQ ActQ epilogues
    bool no_pair_triple = false; // XE_MUSE_NO_PAIR_TRIPLE=1 rolls back M=1 pair/triple decode fusion
    XeFitqV4EnvFlags env{};
    Exl3PrefillDtype policy = Exl3PrefillDtype::Auto;
    XeFitqV4Kernels kernels{};
    MuseXeFitqScratch scratch{};
    std::vector<MuseXeFitqSlot> slots;
    std::unordered_map<int, XeFitqV4LoraGpu> lora_gpu;

    // Muse-specific fused KroQ prefill & M=1 pair decode kernels (loaded from kernels.mod_{prefill,decode})
    ze_kernel_handle_t k_attn_sigmoid_gate_actq = nullptr;
    ze_kernel_handle_t k_post_pre_norm_actq2 = nullptr;
    ze_kernel_handle_t k_post_pre_norm_actq4 = nullptr;
    ze_kernel_handle_t k_tp2_unpack_post_pre_norm_actq2 = nullptr;
    ze_kernel_handle_t k_tp2_unpack_post_pre_norm_actq4 = nullptr;
    ze_kernel_handle_t k_pair_m1_k4 = nullptr;
    ze_kernel_handle_t k_pair_m1_k3 = nullptr;
    ze_kernel_handle_t k_quad_m1_k4 = nullptr;
    ze_kernel_handle_t k_quad_m1_k3 = nullptr;
    ze_kernel_handle_t k_pair_m1_s32_k4 = nullptr;
    ze_kernel_handle_t k_pair_m1_s32_k3 = nullptr;
    ze_kernel_handle_t k_quad_m1_s32_k4 = nullptr;
    ze_kernel_handle_t k_quad_m1_s32_k3 = nullptr;
    ze_kernel_handle_t k_pair_m1_s32_k3p5 = nullptr;
    ze_kernel_handle_t k_pair_m1_s32_k5 = nullptr;
    ze_kernel_handle_t k_pair_m1_s32_gen_even = nullptr;
    ze_kernel_handle_t k_quad_m1_s32_gen_even = nullptr;
    ze_kernel_handle_t k_quad_splitk_epi = nullptr;

    void load_muse_kernels(L0Runtime& rt) {
        no_kroq_fusion = env_flag_on("XE_MUSE_NO_KROQ_FUSION");
        no_pair_triple = env_flag_on("XE_MUSE_NO_PAIR_TRIPLE");
        if (kernels.mod_prefill != nullptr) {
            k_attn_sigmoid_gate_actq = rt.get_kernel(
                kernels.mod_prefill, "xefitq_v4_prefill_attn_sigmoid_gate_had128_actq_s8");
            k_post_pre_norm_actq2 = rt.get_kernel(
                kernels.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq2_s8");
            k_post_pre_norm_actq4 = rt.get_kernel(
                kernels.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq4_s8");
            k_tp2_unpack_post_pre_norm_actq2 = rt.get_kernel(
                kernels.mod_prefill, "xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq2_s8");
            k_tp2_unpack_post_pre_norm_actq4 = rt.get_kernel(
                kernels.mod_prefill, "xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq4_s8");
        }
        if (kernels.mod_decode != nullptr) {
            k_pair_m1_k4       = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_k4");
            k_pair_m1_k3       = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_k3");
            k_quad_m1_k4       = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_dec_m1_k4");
            k_quad_m1_k3       = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_dec_m1_k3");
            k_pair_m1_s32_k4   = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_s32_k4");
            k_pair_m1_s32_k3   = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_s32_k3");
            k_quad_m1_s32_k4          = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_dec_m1_s32_k4");
            k_quad_m1_s32_k3          = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_dec_m1_s32_k3");
            k_pair_m1_s32_k3p5        = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_s32_k3p5");
            k_pair_m1_s32_k5          = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_s32_k5");
            k_pair_m1_s32_gen_even    = rt.get_kernel(kernels.mod_decode, "xefitq_v4_pair_dec_m1_s32_gen_even");
            k_quad_m1_s32_gen_even    = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_dec_m1_s32_gen_even");
            k_quad_splitk_epi         = rt.get_kernel(kernels.mod_decode, "xefitq_v4_quad_splitk_h128_epilogue");
        }
    }

    int add_slot(MuseXeFitqSlot&& s) {
        const int id = static_cast<int>(slots.size());
        slots.push_back(std::move(s));
        return id;
    }

    void clear_host_lora_signs() {
        for (auto& s : slots) {
            s.h_suh_f32.clear();
            s.h_suh_f32.shrink_to_fit();
            s.h_svh_f32.clear();
            s.h_svh_f32.shrink_to_fit();
        }
    }

    static bool m1_part_fuse_ok(const XeFitqV4Linear& w) noexcept {
        return w.valid() && w.scales_folded_into_svh && w.hdr.state_bits == 16u &&
               (w.hdr.n16 == 64u || w.hdr.n16 == 48u) &&
               (w.hdr.n_pad & 127u) == 0u && (w.hdr.k_pad & 127u) == 0u &&
               w.hdr.n_out == w.hdr.n_pad;
    }

    static bool m1_part_even_fuse_ok(const XeFitqV4Linear& w) noexcept {
        return w.valid() && w.scales_folded_into_svh && w.hdr.state_bits == 16u &&
               w.hdr.n16 >= 12u && w.hdr.n16 <= 96u && (w.hdr.n16 & 1u) == 0u &&
               (w.hdr.n_pad & 127u) == 0u && (w.hdr.k_pad & 127u) == 0u &&
               w.hdr.n_out == w.hdr.n_pad;
    }

    static int h_in_mode_int(const XeFitqV4Linear& w) noexcept {
        return (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
    }

    static int h_out_mode_int(const XeFitqV4Linear& w) noexcept {
        return (w.h_out == XeFitqV4HMode::H16) ? 1 : (w.h_out == XeFitqV4HMode::H128 ? 2 : 0);
    }

    static float* m1_partial_slice(void* base, size_t cap, size_t& off,
                                   int n_pad, int k_splits) noexcept {
        if (k_splits <= 1) return nullptr;
        const size_t need = (size_t)n_pad * (size_t)k_splits * sizeof(float);
        if (base == nullptr || off + need > cap) {
            return reinterpret_cast<float*>(static_cast<uintptr_t>(1));
        }
        float* p = reinterpret_cast<float*>(static_cast<char*>(base) + off);
        off += need;
        return p;
    }

    static float* m1_xrot_slice(void* base, size_t cap, size_t off,
                                int k_dim, int n_mats) noexcept {
        const size_t aligned_off = (off + 255u) & ~static_cast<size_t>(255u);
        const size_t need = static_cast<size_t>(n_mats) * static_cast<size_t>(k_dim) * sizeof(float);
        if (base == nullptr || aligned_off + need > cap) return nullptr;
        return reinterpret_cast<float*>(static_cast<char*>(base) + aligned_off);
    }

    static bool m1_partial_ok(const float* p) noexcept {
        return p != reinterpret_cast<float*>(static_cast<uintptr_t>(1));
    }

    bool can_pair_m1(int a_id, int b_id) const noexcept {
        if (env.no_fuse || no_pair_triple || !kernels.loaded || a_id < 0 || b_id < 0) return false;
        const auto& a = slots[(size_t)a_id].w;
        const auto& b = slots[(size_t)b_id].w;
        if (!m1_part_even_fuse_ok(a) || !m1_part_even_fuse_ok(b)) return false;
        if (a.hdr.k_pad != b.hdr.k_pad || a.h_in != b.h_in || a.h_out != b.h_out) return false;
        if (a.hdr.n16 == b.hdr.n16 && (a.hdr.n16 == 64u || a.hdr.n16 == 48u)) {
            ze_kernel_handle_t pk = (a.hdr.n16 == 64u) ? k_pair_m1_k4 : k_pair_m1_k3;
            ze_kernel_handle_t pk_s32 = (a.hdr.n16 == 64u) ? k_pair_m1_s32_k4 : k_pair_m1_s32_k3;
            return pk != nullptr || (pk_s32 != nullptr && kernels.k_rot_x_m1 != nullptr);
        }
        if (!xefitq_v4_s32_m1_enabled() || kernels.k_rot_x_m1 == nullptr) return false;
        if (a.hdr.n16 == 56u && b.hdr.n16 == 56u && a.hdr.mask16 == 0xAAAAu && b.hdr.mask16 == 0xAAAAu &&
            k_pair_m1_s32_k3p5 != nullptr) return true;
        if (a.hdr.n16 == 80u && b.hdr.n16 == 80u && a.hdr.mask16 == 0u && b.hdr.mask16 == 0u &&
            k_pair_m1_s32_k5 != nullptr) return true;
        return k_pair_m1_s32_gen_even != nullptr;
    }

    bool try_launch_pair_m1(L0Runtime& rt, int a_id, int b_id,
                            const void* x_bf16, void* out_a, void* out_b) const {
        if (!can_pair_m1(a_id, b_id)) return false;
        const auto& a = slots[(size_t)a_id].w;
        const auto& b = slots[(size_t)b_id].w;
        const bool is_k34 = (a.hdr.n16 == b.hdr.n16 && (a.hdr.n16 == 64u || a.hdr.n16 == 48u));
        const bool is_k3p5 = (a.hdr.n16 == 56u && b.hdr.n16 == 56u && a.hdr.mask16 == 0xAAAAu && b.hdr.mask16 == 0xAAAAu);
        const bool is_k5 = (a.hdr.n16 == 80u && b.hdr.n16 == 80u && a.hdr.mask16 == 0u && b.hdr.mask16 == 0u);
        ze_kernel_handle_t pk = is_k34 ? ((a.hdr.n16 == 64u) ? k_pair_m1_k4 : k_pair_m1_k3) : nullptr;
        ze_kernel_handle_t pk_s32 = nullptr;
        bool use_gen_even = false;
        if (is_k34) {
            pk_s32 = (a.hdr.n16 == 64u) ? k_pair_m1_s32_k4 : k_pair_m1_s32_k3;
        } else if (is_k3p5 && k_pair_m1_s32_k3p5 != nullptr) {
            pk_s32 = k_pair_m1_s32_k3p5;
        } else if (is_k5 && k_pair_m1_s32_k5 != nullptr) {
            pk_s32 = k_pair_m1_s32_k5;
        } else {
            use_gen_even = true;
        }
        int use_suh_a = 0, use_suh_b = 0;
        const void* suh_a = xefitq_v4_suh_ptr(a, use_suh_a);
        const void* suh_b = xefitq_v4_suh_ptr(b, use_suh_b);
        const int ks_a = xefitq_v4_choose_m1_ksplits(kernels, a, (int)a.hdr.n_pad, (int)a.hdr.k_pad,
                                                     scratch.d_strip, scratch.strip_bytes);
        const int ks_b = xefitq_v4_choose_m1_ksplits(kernels, b, (int)b.hdr.n_pad, (int)b.hdr.k_pad,
                                                     scratch.d_strip, scratch.strip_bytes);
        size_t poff = 0;
        float* partial_a = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)a.hdr.n_pad, ks_a);
        float* partial_b = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)b.hdr.n_pad, ks_b);
        if (!m1_partial_ok(partial_a) || !m1_partial_ok(partial_b)) return false;
        if ((ks_a > 1 || ks_b > 1) && kernels.k_splitk_epilogue == nullptr) return false;
        const uint32_t gx = (a.hdr.n_pad + b.hdr.n_pad) >> 7;
        const uint32_t gy = (uint32_t)std::max(ks_a, ks_b);
        bool launched_s32 = false;
        if (xefitq_v4_s32_m1_enabled() && (use_gen_even ? k_pair_m1_s32_gen_even != nullptr : pk_s32 != nullptr) && kernels.k_rot_x_m1 != nullptr &&
            (!is_k34 || (a.hdr.n_pad + b.hdr.n_pad) >= 4096u)) {
            const bool same_suh = (use_suh_a == use_suh_b) && (use_suh_a == 0 || suh_a == suh_b);
            const int n_mats = same_suh ? 1 : 2;
            const int xr_stride = same_suh ? 0 : (int)a.hdr.k_pad;
            if (float* xrot = m1_xrot_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)a.hdr.k_pad, n_mats)) {
                xefitq_v4_launch_rot_x_m1(rt, kernels, x_bf16, suh_a, suh_b, suh_a, suh_a,
                                          xrot, (int)a.hdr.k_pad, n_mats,
                                          use_suh_a, use_suh_b, use_suh_a, use_suh_a, h_in_mode_int(a));
                if (use_gen_even) {
                    rt.launch(k_pair_m1_s32_gen_even, gx, gy, 1u, 1024u, 1u, 1u,
                              a.d_payload, b.d_payload, xrot,
                              a.d_svh_f16, b.d_svh_f16, out_a, out_b, partial_a, partial_b,
                              (int)a.hdr.n_pad, (int)a.hdr.n_out, (int)b.hdr.n_pad, (int)b.hdr.n_out,
                              (int)a.hdr.k_pad, h_out_mode_int(a), ks_a, ks_b, xr_stride,
                              (uint32_t)a.hdr.n16, (uint32_t)a.hdr.mask16,
                              (uint32_t)b.hdr.n16, (uint32_t)b.hdr.mask16);
                } else {
                    rt.launch(pk_s32, gx, gy, 1u, 1024u, 1u, 1u,
                              a.d_payload, b.d_payload, xrot,
                              a.d_svh_f16, b.d_svh_f16, out_a, out_b, partial_a, partial_b,
                              (int)a.hdr.n_pad, (int)a.hdr.n_out, (int)b.hdr.n_pad, (int)b.hdr.n_out,
                              (int)a.hdr.k_pad, h_out_mode_int(a), ks_a, ks_b, xr_stride);
                }
                launched_s32 = true;
            }
        }
        if (!launched_s32) {
            if (pk == nullptr) return false;
            rt.launch(pk, gx, gy, 1u, 512u, 1u, 1u,
                      a.d_payload, b.d_payload, x_bf16, suh_a, suh_b,
                      a.d_svh_f16, b.d_svh_f16, out_a, out_b, partial_a, partial_b,
                      (int)a.hdr.n_pad, (int)a.hdr.n_out, (int)b.hdr.n_pad, (int)b.hdr.n_out,
                      (int)a.hdr.k_pad, use_suh_a, use_suh_b,
                      h_in_mode_int(a), h_out_mode_int(a), ks_a, ks_b);
        }
        if (ks_a > 1) {
            rt.launch(kernels.k_splitk_epilogue, (a.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                      partial_a, a.d_svh_f16, out_a, (int)a.hdr.n_pad, (int)a.hdr.n_out, ks_a, h_out_mode_int(a));
        }
        if (ks_b > 1) {
            rt.launch(kernels.k_splitk_epilogue, (b.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                      partial_b, b.d_svh_f16, out_b, (int)b.hdr.n_pad, (int)b.hdr.n_out, ks_b, h_out_mode_int(b));
        }
        return true;
    }

    bool can_quad_m1(int a_id, int b_id, int c_id, int d_id) const noexcept {
        if (env.no_fuse || no_pair_triple || !kernels.loaded ||
            a_id < 0 || b_id < 0 || c_id < 0 || d_id < 0) return false;
        const auto& a = slots[(size_t)a_id].w;
        const auto& b = slots[(size_t)b_id].w;
        const auto& c = slots[(size_t)c_id].w;
        const auto& d = slots[(size_t)d_id].w;
        if (!m1_part_even_fuse_ok(a) || !m1_part_even_fuse_ok(b) ||
            !m1_part_even_fuse_ok(c) || !m1_part_even_fuse_ok(d)) return false;
        if (a.hdr.k_pad != b.hdr.k_pad || a.hdr.k_pad != c.hdr.k_pad || a.hdr.k_pad != d.hdr.k_pad ||
            a.h_in != b.h_in || a.h_in != c.h_in || a.h_in != d.h_in ||
            a.h_out != b.h_out || a.h_out != c.h_out || a.h_out != d.h_out) return false;
        if (a.hdr.n16 == b.hdr.n16 && a.hdr.n16 == c.hdr.n16 && a.hdr.n16 == d.hdr.n16 &&
            (a.hdr.n16 == 64u || a.hdr.n16 == 48u)) {
            ze_kernel_handle_t qk = (a.hdr.n16 == 64u) ? k_quad_m1_k4 : k_quad_m1_k3;
            ze_kernel_handle_t qk_s32 = (a.hdr.n16 == 64u) ? k_quad_m1_s32_k4 : k_quad_m1_s32_k3;
            return qk != nullptr || (qk_s32 != nullptr && kernels.k_rot_x_m1 != nullptr);
        }
        return xefitq_v4_s32_m1_enabled() && k_quad_m1_s32_gen_even != nullptr && kernels.k_rot_x_m1 != nullptr;
    }

    bool try_launch_quad_m1(L0Runtime& rt, int a_id, int b_id, int c_id, int d_id,
                            const void* x_bf16, void* out_a, void* out_b, void* out_c, void* out_d) const {
        if (!can_quad_m1(a_id, b_id, c_id, d_id)) return false;
        const auto& a = slots[(size_t)a_id].w;
        const auto& b = slots[(size_t)b_id].w;
        const auto& c = slots[(size_t)c_id].w;
        const auto& d = slots[(size_t)d_id].w;
        const bool is_k34 = (a.hdr.n16 == b.hdr.n16 && a.hdr.n16 == c.hdr.n16 && a.hdr.n16 == d.hdr.n16 &&
                             (a.hdr.n16 == 64u || a.hdr.n16 == 48u));
        const bool is_k4 = (a.hdr.n16 == 64u);
        ze_kernel_handle_t qk = is_k34 ? (is_k4 ? k_quad_m1_k4 : k_quad_m1_k3) : nullptr;
        ze_kernel_handle_t qk_s32_fix = is_k4 ? k_quad_m1_s32_k4 : k_quad_m1_s32_k3;
        const bool use_gen_even = !is_k34;
        int use_suh_a = 0, use_suh_b = 0, use_suh_c = 0, use_suh_d = 0;
        const void* suh_a = xefitq_v4_suh_ptr(a, use_suh_a);
        const void* suh_b = xefitq_v4_suh_ptr(b, use_suh_b);
        const void* suh_c = xefitq_v4_suh_ptr(c, use_suh_c);
        const void* suh_d = xefitq_v4_suh_ptr(d, use_suh_d);
        const bool use_s32 = xefitq_v4_s32_m1_enabled() && (use_gen_even ? k_quad_m1_s32_gen_even != nullptr : qk_s32_fix != nullptr) && kernels.k_rot_x_m1 != nullptr;
        int ks_a = xefitq_v4_choose_m1_ksplits(kernels, a, (int)a.hdr.n_pad, (int)a.hdr.k_pad,
                                               scratch.d_strip, scratch.strip_bytes);
        int ks_b = xefitq_v4_choose_m1_ksplits(kernels, b, (int)b.hdr.n_pad, (int)b.hdr.k_pad,
                                               scratch.d_strip, scratch.strip_bytes);
        int ks_c = xefitq_v4_choose_m1_ksplits(kernels, c, (int)c.hdr.n_pad, (int)c.hdr.k_pad,
                                               scratch.d_strip, scratch.strip_bytes);
        int ks_d = xefitq_v4_choose_m1_ksplits(kernels, d, (int)d.hdr.n_pad, (int)d.hdr.k_pad,
                                               scratch.d_strip, scratch.strip_bytes);
        if (use_s32) {
            const int ta = static_cast<int>(a.hdr.n_pad >> 7);
            const int tb = static_cast<int>(b.hdr.n_pad >> 7);
            const int tc = static_cast<int>(c.hdr.n_pad >> 7);
            const int td = static_cast<int>(d.hdr.n_pad >> 7);
            const int tot_tiles = ta + tb + tc + td;
            const int n_kblk = static_cast<int>(a.hdr.k_pad >> 7);
            if (kernels.xe_cores >= 32 && ta >= 32 && tb >= 32 && tc <= 8 && td <= 8 && n_kblk >= 4) {
                // Wave 8B L=512 SIMD32 on 32 Xe-cores (bmg_g31): ks=(3,3,4,4) -> 224 WGs = 7.00 WGs/Xe-core
                // with nearly uniform K/3 vs K/4 work per WG (504 GB/s @4.0, 435 GB/s @3.0 vs 448/367 base).
                ks_a = 3; ks_b = 3; ks_c = 4; ks_d = 4;
            } else if (tot_tiles <= kernels.xe_cores * 4 && n_kblk >= 4) {
                ks_a = 2; ks_b = 2; ks_c = 4; ks_d = 4;
            }
        }
        size_t poff = 0;
        float* partial_a = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)a.hdr.n_pad, ks_a);
        float* partial_b = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)b.hdr.n_pad, ks_b);
        float* partial_c = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)c.hdr.n_pad, ks_c);
        float* partial_d = m1_partial_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)d.hdr.n_pad, ks_d);
        if (!m1_partial_ok(partial_a) || !m1_partial_ok(partial_b) ||
            !m1_partial_ok(partial_c) || !m1_partial_ok(partial_d)) return false;
        const bool any_sk = (ks_a > 1 || ks_b > 1 || ks_c > 1 || ks_d > 1);
        if (any_sk && k_quad_splitk_epi == nullptr && kernels.k_splitk_epilogue == nullptr) return false;
        const uint32_t gx = (a.hdr.n_pad >> 7) * (uint32_t)ks_a +
                            (b.hdr.n_pad >> 7) * (uint32_t)ks_b +
                            (c.hdr.n_pad >> 7) * (uint32_t)ks_c +
                            (d.hdr.n_pad >> 7) * (uint32_t)ks_d;
        bool launched_s32 = false;
        if (use_s32) {
            const bool same_suh = (use_suh_a == use_suh_b && use_suh_a == use_suh_c && use_suh_a == use_suh_d) &&
                                  (use_suh_a == 0 || (suh_a == suh_b && suh_a == suh_c && suh_a == suh_d));
            const int n_mats = same_suh ? 1 : 4;
            const int xr_stride = same_suh ? 0 : (int)a.hdr.k_pad;
            if (float* xrot = m1_xrot_slice(scratch.d_strip, scratch.strip_bytes, poff, (int)a.hdr.k_pad, n_mats)) {
                xefitq_v4_launch_rot_x_m1(rt, kernels, x_bf16, suh_a, suh_b, suh_c, suh_d,
                                          xrot, (int)a.hdr.k_pad, n_mats,
                                          use_suh_a, use_suh_b, use_suh_c, use_suh_d, h_in_mode_int(a));
                if (use_gen_even) {
                    rt.launch(k_quad_m1_s32_gen_even, gx, 1u, 1u, 512u, 1u, 1u,
                              a.d_payload, b.d_payload, c.d_payload, d.d_payload,
                              xrot,
                              a.d_svh_f16, b.d_svh_f16, c.d_svh_f16, d.d_svh_f16,
                              out_a, out_b, out_c, out_d,
                              partial_a, partial_b, partial_c, partial_d,
                              (int)a.hdr.n_pad, (int)a.hdr.n_out,
                              (int)b.hdr.n_pad, (int)b.hdr.n_out,
                              (int)c.hdr.n_pad, (int)c.hdr.n_out,
                              (int)d.hdr.n_pad, (int)d.hdr.n_out,
                              (int)a.hdr.k_pad, h_out_mode_int(a),
                              ks_a, ks_b, ks_c, ks_d, xr_stride,
                              (uint32_t)a.hdr.n16, (uint32_t)a.hdr.mask16,
                              (uint32_t)b.hdr.n16, (uint32_t)b.hdr.mask16,
                              (uint32_t)c.hdr.n16, (uint32_t)c.hdr.mask16,
                              (uint32_t)d.hdr.n16, (uint32_t)d.hdr.mask16);
                } else {
                    rt.launch(qk_s32_fix, gx, 1u, 1u, 512u, 1u, 1u,
                              a.d_payload, b.d_payload, c.d_payload, d.d_payload,
                              xrot,
                              a.d_svh_f16, b.d_svh_f16, c.d_svh_f16, d.d_svh_f16,
                              out_a, out_b, out_c, out_d,
                              partial_a, partial_b, partial_c, partial_d,
                              (int)a.hdr.n_pad, (int)a.hdr.n_out,
                              (int)b.hdr.n_pad, (int)b.hdr.n_out,
                              (int)c.hdr.n_pad, (int)c.hdr.n_out,
                              (int)d.hdr.n_pad, (int)d.hdr.n_out,
                              (int)a.hdr.k_pad, h_out_mode_int(a),
                              ks_a, ks_b, ks_c, ks_d, xr_stride);
                }
                launched_s32 = true;
            }
        }
        if (!launched_s32) {
            if (qk == nullptr) return false;
            rt.launch(qk, gx, 1u, 1u, 512u, 1u, 1u,
                      a.d_payload, b.d_payload, c.d_payload, d.d_payload,
                      x_bf16,
                      suh_a, suh_b, suh_c, suh_d,
                      a.d_svh_f16, b.d_svh_f16, c.d_svh_f16, d.d_svh_f16,
                      out_a, out_b, out_c, out_d,
                      partial_a, partial_b, partial_c, partial_d,
                      (int)a.hdr.n_pad, (int)a.hdr.n_out,
                      (int)b.hdr.n_pad, (int)b.hdr.n_out,
                      (int)c.hdr.n_pad, (int)c.hdr.n_out,
                      (int)d.hdr.n_pad, (int)d.hdr.n_out,
                      (int)a.hdr.k_pad,
                      use_suh_a, use_suh_b, use_suh_c, use_suh_d,
                      h_in_mode_int(a), h_out_mode_int(a),
                      ks_a, ks_b, ks_c, ks_d);
        }
        if (any_sk) {
            if (k_quad_splitk_epi != nullptr) {
                const uint32_t egx = ((ks_a > 1) ? (a.hdr.n_pad >> 7) : 0u) +
                                     ((ks_b > 1) ? (b.hdr.n_pad >> 7) : 0u) +
                                     ((ks_c > 1) ? (c.hdr.n_pad >> 7) : 0u) +
                                     ((ks_d > 1) ? (d.hdr.n_pad >> 7) : 0u);
                rt.launch(k_quad_splitk_epi, egx, 1u, 1u, 128u, 1u, 1u,
                          partial_a, partial_b, partial_c, partial_d,
                          a.d_svh_f16, b.d_svh_f16, c.d_svh_f16, d.d_svh_f16,
                          out_a, out_b, out_c, out_d,
                          (int)a.hdr.n_pad, (int)a.hdr.n_out, ks_a,
                          (int)b.hdr.n_pad, (int)b.hdr.n_out, ks_b,
                          (int)c.hdr.n_pad, (int)c.hdr.n_out, ks_c,
                          (int)d.hdr.n_pad, (int)d.hdr.n_out, ks_d,
                          h_out_mode_int(a));
            } else {
                if (ks_a > 1) rt.launch(kernels.k_splitk_epilogue, (a.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                                        partial_a, a.d_svh_f16, out_a, (int)a.hdr.n_pad, (int)a.hdr.n_out, ks_a, h_out_mode_int(a));
                if (ks_b > 1) rt.launch(kernels.k_splitk_epilogue, (b.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                                        partial_b, b.d_svh_f16, out_b, (int)b.hdr.n_pad, (int)b.hdr.n_out, ks_b, h_out_mode_int(b));
                if (ks_c > 1) rt.launch(kernels.k_splitk_epilogue, (c.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                                        partial_c, c.d_svh_f16, out_c, (int)c.hdr.n_pad, (int)c.hdr.n_out, ks_c, h_out_mode_int(c));
                if (ks_d > 1) rt.launch(kernels.k_splitk_epilogue, (d.hdr.n_pad + 127u) / 128u, 1u, 1u, 128u, 1u, 1u,
                                        partial_d, d.d_svh_f16, out_d, (int)d.hdr.n_pad, (int)d.hdr.n_out, ks_d, h_out_mode_int(d));
            }
        }
        return true;
    }

    // Legacy K=4.0 H_16-only triple QKV (kept for backward compatibility when suh==null).
    bool can_triple_qkv(int q_id, int k_id, int v_id) const noexcept {
        if (env.no_fuse || !kernels.loaded || kernels.k_triple_qkv == nullptr) return false;
        if (q_id < 0 || k_id < 0 || v_id < 0) return false;
        const auto& sq = slots[(size_t)q_id];
        const auto& sk = slots[(size_t)k_id];
        const auto& sv = slots[(size_t)v_id];
        if (!sq.w.valid() || !sk.w.valid() || !sv.w.valid()) return false;
        return sq.w.hdr.state_bits == 16u && sk.w.hdr.state_bits == 16u && sv.w.hdr.state_bits == 16u &&
               sq.w.hdr.n16 == 64u && sk.w.hdr.n16 == 64u && sv.w.hdr.n16 == 64u &&
               sq.w.hdr.n_out == sq.w.hdr.n_pad && sk.w.hdr.n_out == sk.w.hdr.n_pad && sv.w.hdr.n_out == sv.w.hdr.n_pad &&
               sq.w.hdr.k_pad == sk.w.hdr.k_pad && sk.w.hdr.k_pad == sv.w.hdr.k_pad &&
               sk.w.hdr.n_pad == sv.w.hdr.n_pad && sq.w.hdr.n_pad >= sk.w.hdr.n_pad &&
               !sq.w.hdr.use_h128_out() && !sk.w.hdr.use_h128_out() && !sv.w.hdr.use_h128_out() &&
               sq.w.h_in == XeFitqV4HMode::H16 && sk.w.h_in == XeFitqV4HMode::H16 && sv.w.h_in == XeFitqV4HMode::H16 &&
               sq.w.d_suh_f16 == nullptr && sk.w.d_suh_f16 == nullptr && sv.w.d_suh_f16 == nullptr &&
               sq.w.d_suh_bf16 == nullptr && sk.w.d_suh_bf16 == nullptr && sv.w.d_suh_bf16 == nullptr;
    }

    void launch_triple_qkv(L0Runtime& rt, int q_id, int k_id, int v_id,
                           const void* x_bf16, void* out_q, void* out_k, void* out_v) const {
        const auto& sq = slots[(size_t)q_id];
        const auto& sk = slots[(size_t)k_id];
        const auto& sv = slots[(size_t)v_id];
        const int k_dim = static_cast<int>(sq.w.hdr.k_pad);
        const int h_in_mode = (sq.w.h_in == XeFitqV4HMode::H128) ? 2 : (sq.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(sq.w, use_suh);
        rt.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                  x_bf16, d_suh, scratch.d_a_f16, 1, k_dim, use_suh, h_in_mode);
        const int apply_out_h16 = (sq.w.h_out == XeFitqV4HMode::H16) ? 1 : 0;
        xefitq_v4_launch_triple_qkv(rt, kernels, sq.w, sk.w, sv.w,
                                    scratch.d_a_f16, /*d_suh_f16=*/nullptr,
                                    out_q, out_k, out_v,
                                    /*apply_in_h16=*/0, apply_out_h16, env);
    }

    bool can_pair_gateup_silu(int g_id, int u_id, bool has_down_lora) const noexcept {
        if (!muse_xefitq_can_fuse_mlp_down(has_down_lora, env)) return false;
        if (!kernels.loaded || kernels.k_pair_gateup_silu == nullptr) return false;
        if (g_id < 0 || u_id < 0) return false;
        const auto& sg = slots[(size_t)g_id];
        const auto& su = slots[(size_t)u_id];
        return xefitq_v4_can_pair_gateup_silu(sg.w, su.w, has_down_lora, env) &&
               !sg.w.hdr.use_h128_out() && !su.w.hdr.use_h128_out() &&
               sg.w.h_in == XeFitqV4HMode::H16 && su.w.h_in == XeFitqV4HMode::H16 &&
               sg.w.d_suh_f16 == nullptr && su.w.d_suh_f16 == nullptr &&
               sg.w.d_suh_bf16 == nullptr && su.w.d_suh_bf16 == nullptr;
    }

    void launch_pair_gateup_silu(L0Runtime& rt, int g_id, int u_id,
                                 const void* x_bf16, void* out_act_bf16) const {
        const auto& sg = slots[(size_t)g_id];
        const auto& su = slots[(size_t)u_id];
        const int k_dim = static_cast<int>(sg.w.hdr.k_pad);
        const int h_in_mode = (sg.w.h_in == XeFitqV4HMode::H128) ? 2 : (sg.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(sg.w, use_suh);
        rt.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                  x_bf16, d_suh, scratch.d_a_f16, 1, k_dim, use_suh, h_in_mode);
        const int apply_out_h16 = (sg.w.h_out == XeFitqV4HMode::H16) ? 1 : 0;
        xefitq_v4_launch_pair_gateup_silu(rt, kernels, sg.w, su.w,
                                          scratch.d_a_f16, /*d_suh_f16=*/nullptr, out_act_bf16,
                                          /*apply_in_h16=*/0, apply_out_h16);
    }

    bool can_prefill_i8_slot(int id, int M, int expected_k) const noexcept {
        if (no_kroq_fusion || !kernels.loaded || id < 0 || M <= 16) return false;
        const int eff_a8_cap = (scratch.a8_cap_rows > 0) ? scratch.a8_cap_rows : scratch.cap_rows;
        if (M > eff_a8_cap || kernels.k_gemm_s8s8_32x32 == nullptr || scratch.d_strip == nullptr) return false;
        const auto& s = slots[(size_t)id];
        if (!s.w.valid() || static_cast<int>(s.w.hdr.k_pad) != expected_k) return false;
        if (s.w.h_in != XeFitqV4HMode::H128 && s.w.h_in != XeFitqV4HMode::H16) return false;
        return select_xefitq_v4_route(M, s.w.hdr, policy, /*is_gemma4_12b=*/false, env) ==
               XeFitqV4Route::L2StripS8S8;
    }

    void launch_prepped_linear(L0Runtime& rt, int id, const void* d_a_i8, const void* d_sx,
                               void* y_bf16, int M, int out_n) const {
        if (M <= 0) return;
        const auto& s = slots[(size_t)id];
        xefitq_v4_launch_prefill_linear(
            rt, kernels, s.w, d_a_i8, d_sx, scratch.d_strip, scratch.strip_bytes,
            /*d_res_bf16=*/nullptr, y_bf16, M, out_n, /*col_off=*/0, policy,
            /*is_gemma4_12b=*/false, env, {}, scratch.d_strip, scratch.strip_bytes);
    }

    void launch_linear(L0Runtime& rt, int id, const void* x_bf16, void* y_bf16, int M, int out_n) const {
        if (M <= 0) return;
        const auto& s = slots[(size_t)id];
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(s.w, use_suh);
        const XeFitqV4RowScratch row_sc{scratch.d_a_f16, scratch.d_a_i8, scratch.d_sx,
                                        scratch.d_strip, scratch.strip_bytes, scratch.cap_rows,
                                        scratch.a8_cap_rows, scratch.sx_bytes};
        xefitq_v4_launch_linear_rows_ext(rt, kernels, s.w, x_bf16, d_suh, use_suh,
                                         y_bf16, M, out_n, /*col_off=*/0, row_sc, policy,
                                         /*is_gemma4_12b=*/false, env);
    }

    bool try_launch_quad_batch_h2(L0Runtime& rt, int q_id, int g_id, int k_id, int v_id,
                                  const void* x_bf16, void* y_q, void* y_g, void* y_k, void* y_v, int M) const {
        if (env.no_fuse || no_kroq_fusion || !kernels.loaded || M < 2 || M > 16 ||
            q_id < 0 || g_id < 0 || k_id < 0 || v_id < 0) return false;
        const auto& w0 = slots[(size_t)q_id].w;
        const auto& w1 = slots[(size_t)g_id].w;
        const auto& w2 = slots[(size_t)k_id].w;
        const auto& w3 = slots[(size_t)v_id].w;
        if (w0.hdr.k_pad != w1.hdr.k_pad || w0.hdr.k_pad != w2.hdr.k_pad || w0.hdr.k_pad != w3.hdr.k_pad) return false;
        const int k_dim = static_cast<int>(w0.hdr.k_pad);
        if (w0.hdr.zeroslm_3600() && w1.hdr.zeroslm_3600() && w2.hdr.zeroslm_3600() && w3.hdr.zeroslm_3600()) {
            if (!kernels.k_actq_had128_multi4 || (k_dim & 127) != 0 ||
                w0.h_in != XeFitqV4HMode::H128 || w1.h_in != XeFitqV4HMode::H128 ||
                w2.h_in != XeFitqV4HMode::H128 || w3.h_in != XeFitqV4HMode::H128) return false;
            if (select_xefitq_v4_route(M, w0.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx ||
                select_xefitq_v4_route(M, w1.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx ||
                select_xefitq_v4_route(M, w2.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx ||
                select_xefitq_v4_route(M, w3.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx) return false;
            const size_t a8_b = static_cast<size_t>(M) * static_cast<size_t>(k_dim);
            const size_t a8_stride = (a8_b + 255u) & ~size_t(255u);
            const size_t sx_b = static_cast<size_t>(M) * sizeof(float);
            const size_t sx_stride = (sx_b + 63u) & ~size_t(63u);
            if (!scratch.d_a_i8 || scratch.a_i8_bytes < 4u * a8_stride ||
                !scratch.d_sx || scratch.sx_bytes < 4u * sx_stride) return false;
            int u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            const void* s0 = xefitq_v4_suh_ptr(w0, u0);
            const void* s1 = xefitq_v4_suh_ptr(w1, u1);
            const void* s2 = xefitq_v4_suh_ptr(w2, u2);
            const void* s3 = xefitq_v4_suh_ptr(w3, u3);
            auto* ab = static_cast<uint8_t*>(scratch.d_a_i8);
            auto* sb = static_cast<uint8_t*>(scratch.d_sx);
            void* a0 = ab; void* a1 = ab + a8_stride; void* a2 = ab + 2u * a8_stride; void* a3 = ab + 3u * a8_stride;
            void* x0 = sb; void* x1 = sb + sx_stride; void* x2 = sb + 2u * sx_stride; void* x3 = sb + 3u * sx_stride;
            xefitq_v4_launch_prefill_actq_multi4(
                rt, kernels, x_bf16,
                s0 ? s0 : x_bf16, s1 ? s1 : x_bf16, s2 ? s2 : x_bf16, s3 ? s3 : x_bf16,
                a0, a1, a2, a3, x0, x1, x2, x3, M, k_dim, u0, u1, u2, u3);
            launch_prepped_linear(rt, q_id, a0, x0, y_q, M, static_cast<int>(w0.hdr.n_out));
            launch_prepped_linear(rt, g_id, a1, x1, y_g, M, static_cast<int>(w1.hdr.n_out));
            launch_prepped_linear(rt, k_id, a2, x2, y_k, M, static_cast<int>(w2.hdr.n_out));
            launch_prepped_linear(rt, v_id, a3, x3, y_v, M, static_cast<int>(w3.hdr.n_out));
            return true;
        }
        if (!kernels.k_muse_rot_f16_multi4_mwg_h2 || !kernels.k_quad_batch_f16_m16_even_h2) return false;
        if (w0.hdr.zeroslm_3600() || w1.hdr.zeroslm_3600() || w2.hdr.zeroslm_3600() || w3.hdr.zeroslm_3600()) return false;
        if (!xefitq_v4_h2_even_batch_ok(w0) || !xefitq_v4_h2_even_batch_ok(w1) ||
            !xefitq_v4_h2_even_batch_ok(w2) || !xefitq_v4_h2_even_batch_ok(w3)) return false;
        if (w0.h_in != w1.h_in || w0.h_in != w2.h_in || w0.h_in != w3.h_in ||
            w0.hdr.use_h128_out() != w1.hdr.use_h128_out() ||
            w0.hdr.use_h128_out() != w2.hdr.use_h128_out() ||
            w0.hdr.use_h128_out() != w3.hdr.use_h128_out() ||
            w0.hdr.n_out != w0.hdr.n_pad || w1.hdr.n_out != w1.hdr.n_pad ||
            w2.hdr.n_out != w2.hdr.n_pad || w3.hdr.n_out != w3.hdr.n_pad) return false;
        const size_t f16_b = static_cast<size_t>(M) * static_cast<size_t>(k_dim) * sizeof(uint16_t);
        const size_t f16_stride = (f16_b + 255u) & ~size_t(255u);
        if (!scratch.d_a_f16 || scratch.a_f16_bytes < 4u * f16_stride) return false;
        int u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        const void* s0 = xefitq_v4_suh_ptr(w0, u0);
        const void* s1 = xefitq_v4_suh_ptr(w1, u1);
        const void* s2 = xefitq_v4_suh_ptr(w2, u2);
        const void* s3 = xefitq_v4_suh_ptr(w3, u3);
        auto* base = static_cast<uint8_t*>(scratch.d_a_f16);
        void* a0 = base;
        void* a1 = base + f16_stride;
        void* a2 = base + 2u * f16_stride;
        void* a3 = base + 3u * f16_stride;
        xefitq_v4_launch_muse_rot_f16_multi4_mwg_h2(
            rt, kernels, x_bf16,
            s0 ? s0 : x_bf16, s1 ? s1 : x_bf16, s2 ? s2 : x_bf16, s3 ? s3 : x_bf16,
            a0, a1, a2, a3, M, k_dim, u0, u1, u2, u3, h_in_mode_int(w0));
        xefitq_v4_launch_quad_batch_xmx_f16_even_h2(
            rt, kernels, w0, w1, w2, w3, a0, a1, a2, a3, y_q, y_g, y_k, y_v, M);
        return true;
    }

    bool try_launch_attn_gate_o_batch_h2(L0Runtime& rt, int o_id,
                                         const void* d_attn_o, const void* d_gate, void* d_out,
                                         int M, int q_dim, int out_n) const {
        if (env.no_fuse || no_kroq_fusion || !kernels.loaded || M < 2 || M > 16 || o_id < 0) return false;
        const auto& w = slots[(size_t)o_id].w;
        if (w.hdr.zeroslm_3600()) {
            const int eff_a8_cap = (scratch.a8_cap_rows > 0) ? scratch.a8_cap_rows : scratch.cap_rows;
            if (!k_attn_sigmoid_gate_actq || M > eff_a8_cap || q_dim > 8192 || (q_dim & 127) != 0 ||
                static_cast<int>(w.hdr.k_pad) != q_dim ||
                (w.h_in != XeFitqV4HMode::H128 && w.h_in != XeFitqV4HMode::H16) ||
                select_xefitq_v4_route(M, w.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx) return false;
            int us = 0;
            const void* suh = xefitq_v4_suh_ptr(w, us);
            const int use_h128 = (w.h_in == XeFitqV4HMode::H128) ? 1 : 0;
            rt.launch(k_attn_sigmoid_gate_actq, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                      d_attn_o, d_gate, suh ? suh : d_attn_o,
                      scratch.d_a_i8, scratch.d_sx, M, q_dim, us, use_h128);
            launch_prepped_linear(rt, o_id, scratch.d_a_i8, scratch.d_sx, d_out, M, out_n);
            return true;
        }
        if (!kernels.k_muse_attn_gate_rot_f16_mwg_h2 || !kernels.k_dense_batch_f16_m16_even_h2) return false;
        if (!xefitq_v4_h2_even_batch_ok(w) || static_cast<int>(w.hdr.k_pad) != q_dim ||
            static_cast<int>(w.hdr.n_out) != out_n || w.hdr.n_out != w.hdr.n_pad) return false;
        const size_t f16_b = static_cast<size_t>(M) * static_cast<size_t>(q_dim) * sizeof(uint16_t);
        if (!scratch.d_a_f16 || scratch.a_f16_bytes < f16_b) return false;
        int us = 0;
        const void* suh = xefitq_v4_suh_ptr(w, us);
        xefitq_v4_launch_muse_attn_gate_rot_f16_mwg_h2(
            rt, kernels, d_attn_o, d_gate, suh ? suh : d_attn_o,
            scratch.d_a_f16, M, q_dim, us, h_in_mode_int(w));
        xefitq_v4_launch_dense_batch_xmx_f16_even_h2(
            rt, kernels, w, scratch.d_a_f16, nullptr, d_out, M, out_n, 0);
        return true;
    }

    bool try_launch_pair_batch_h2(L0Runtime& rt, int a_id, int b_id,
                                  const void* x_bf16, void* y_a, void* y_b, int M) const {
        if (env.no_fuse || no_kroq_fusion || !kernels.loaded || M < 2 || M > 16 ||
            a_id < 0 || b_id < 0) return false;
        const auto& w0 = slots[(size_t)a_id].w;
        const auto& w1 = slots[(size_t)b_id].w;
        if (w0.hdr.k_pad != w1.hdr.k_pad) return false;
        const int k_dim = static_cast<int>(w0.hdr.k_pad);
        if (w0.hdr.zeroslm_3600() && w1.hdr.zeroslm_3600()) {
            if (!kernels.k_actq_had128_multi2 || (k_dim & 127) != 0 ||
                w0.h_in != XeFitqV4HMode::H128 || w1.h_in != XeFitqV4HMode::H128) return false;
            if (select_xefitq_v4_route(M, w0.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx ||
                select_xefitq_v4_route(M, w1.hdr, policy, false, env) != XeFitqV4Route::DirectRegBatchXmx) return false;
            const size_t a8_b = static_cast<size_t>(M) * static_cast<size_t>(k_dim);
            const size_t a8_stride = (a8_b + 255u) & ~size_t(255u);
            const size_t sx_b = static_cast<size_t>(M) * sizeof(float);
            const size_t sx_stride = (sx_b + 63u) & ~size_t(63u);
            if (!scratch.d_a_i8 || scratch.a_i8_bytes < 2u * a8_stride ||
                !scratch.d_sx || scratch.sx_bytes < 2u * sx_stride) return false;
            int u0 = 0, u1 = 0;
            const void* s0 = xefitq_v4_suh_ptr(w0, u0);
            const void* s1 = xefitq_v4_suh_ptr(w1, u1);
            auto* ab = static_cast<uint8_t*>(scratch.d_a_i8);
            auto* sb = static_cast<uint8_t*>(scratch.d_sx);
            void* a0 = ab; void* a1 = ab + a8_stride;
            void* x0 = sb; void* x1 = sb + sx_stride;
            xefitq_v4_launch_prefill_actq_multi2(
                rt, kernels, x_bf16,
                s0 ? s0 : x_bf16, s1 ? s1 : x_bf16,
                a0, a1, x0, x1, M, k_dim, u0, u1);
            launch_prepped_linear(rt, a_id, a0, x0, y_a, M, static_cast<int>(w0.hdr.n_out));
            launch_prepped_linear(rt, b_id, a1, x1, y_b, M, static_cast<int>(w1.hdr.n_out));
            return true;
        }
        if (!kernels.k_rot_f16_multi2_mwg_h2 || !kernels.k_pair_batch_f16_m16_even_h2) return false;
        if (w0.hdr.zeroslm_3600() || w1.hdr.zeroslm_3600()) return false;
        if (!xefitq_v4_h2_even_batch_ok(w0) || !xefitq_v4_h2_even_batch_ok(w1)) return false;
        if (w0.h_in != w1.h_in ||
            w0.hdr.use_h128_out() != w1.hdr.use_h128_out() ||
            w0.hdr.n_out != w0.hdr.n_pad || w1.hdr.n_out != w1.hdr.n_pad) return false;
        const size_t f16_b = static_cast<size_t>(M) * static_cast<size_t>(k_dim) * sizeof(uint16_t);
        const size_t f16_stride = (f16_b + 255u) & ~size_t(255u);
        if (!scratch.d_a_f16 || scratch.a_f16_bytes < 2u * f16_stride) return false;
        int u0 = 0, u1 = 0;
        const void* s0 = xefitq_v4_suh_ptr(w0, u0);
        const void* s1 = xefitq_v4_suh_ptr(w1, u1);
        auto* base = static_cast<uint8_t*>(scratch.d_a_f16);
        void* a0 = base;
        void* a1 = base + f16_stride;
        xefitq_v4_launch_rot_f16_multi2(
            rt, kernels, x_bf16, s0 ? s0 : x_bf16, s1 ? s1 : x_bf16,
            a0, a1, M, k_dim, u0, u1, h_in_mode_int(w0));
        xefitq_v4_launch_pair_batch_xmx_f16_even_h2(
            rt, kernels, w0, w1, a0, a1, y_a, y_b,
            M, static_cast<int>(w0.hdr.n_out), 0, static_cast<int>(w1.hdr.n_out), 0);
        return true;
    }

    bool try_launch_silu_mul_down(L0Runtime& rt, int id, void* gate_bf16, const void* up_bf16,
                                  void* y_bf16, int M, int inter_k, int out_n) const {
        if (!env.no_fuse && !no_kroq_fusion && M >= 2 && M <= 16 && id >= 0 &&
            kernels.k_muse_silu_mul_rot_f16_mwg_h2 != nullptr &&
            kernels.k_dense_batch_f16_m16_even_h2 != nullptr) {
            const auto& w = slots[(size_t)id].w;
            const size_t f16_b = static_cast<size_t>(M) * static_cast<size_t>(inter_k) * sizeof(uint16_t);
            if (!w.hdr.zeroslm_3600() && xefitq_v4_h2_even_batch_ok(w) && static_cast<int>(w.hdr.k_pad) == inter_k &&
                static_cast<int>(w.hdr.n_out) == out_n && w.hdr.n_out == w.hdr.n_pad &&
                scratch.d_a_f16 != nullptr && scratch.a_f16_bytes >= f16_b) {
                int us = 0;
                const void* suh = xefitq_v4_suh_ptr(w, us);
                xefitq_v4_launch_muse_silu_mul_rot_f16_mwg_h2(
                    rt, kernels, gate_bf16, up_bf16, suh ? suh : gate_bf16,
                    scratch.d_a_f16, M, inter_k, inter_k, us, h_in_mode_int(w));
                xefitq_v4_launch_dense_batch_xmx_f16_even_h2(
                    rt, kernels, w, scratch.d_a_f16, nullptr, y_bf16, M, out_n, 0);
                return true;
            }
        }
        const int eff_a8_cap = (scratch.a8_cap_rows > 0) ? scratch.a8_cap_rows : scratch.cap_rows;
        if (M <= 1 || M > eff_a8_cap || !kernels.k_silu_mul_actq || (inter_k & 127) != 0) return false;
        const auto& s = slots[(size_t)id];
        if (!s.w.valid() || (s.w.h_in != XeFitqV4HMode::H128 && s.w.h_in != XeFitqV4HMode::H16) ||
            static_cast<int>(s.w.hdr.k_pad) != inter_k) return false;
        const XeFitqV4Route route = select_xefitq_v4_route(M, s.w.hdr, policy, /*is_gemma4_12b=*/false, env);
        if (xefitq_v4_route_is_fp16(route)) return false;
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(s.w, use_suh);
        const int use_h128 = (s.w.h_in == XeFitqV4HMode::H128) ? 1 : 0;
        xefitq_v4_launch_prefill_silu_mul_actq(
            rt, kernels, gate_bf16, up_bf16, d_suh,
            scratch.d_a_i8, scratch.d_sx, M, inter_k, inter_k, use_suh, use_h128);
        if (route == XeFitqV4Route::VerifyXmxM2_16 &&
            out_n == static_cast<int>(s.w.hdr.n_pad) && !s.w.hdr.use_h128_out()) {
            xefitq_v4_launch_verify_m2_16(rt, kernels, s.w, scratch.d_a_i8, scratch.d_sx, y_bf16, M);
            return true;
        }
        // gate_bf16 (d_mlp_g) is dead once fused SiLU+H128+ActQuant finishes -> zero-VRAM exact INT32 K-slice buffer!
        const size_t dead_gate_bytes = static_cast<size_t>(M) * static_cast<size_t>(inter_k) * sizeof(uint16_t);
        xefitq_v4_launch_prefill_linear(
            rt, kernels, s.w, scratch.d_a_i8, scratch.d_sx, scratch.d_strip, scratch.strip_bytes,
            /*d_res_bf16=*/nullptr, y_bf16, M, out_n, /*col_off=*/0, policy,
            /*is_gemma4_12b=*/false, env, {}, gate_bf16, dead_gate_bytes);
        return true;
    }
};

} // namespace

// ============================================================================================================
// MuseGlimmerModel::Impl
// ============================================================================================================

struct MuseGlimmerModel::Impl {
    static constexpr int kMaxBatchSlots = 32;
    static constexpr int kMaxBatchRows = 64;
    std::vector<Span> pending, last;
    std::vector<int> positions;
    std::vector<int> df_positions;
    int slots = 1;
    void* ring(void* buf, int draft_slot_id) const {
        const int hkv = (df.hkv_local > 0) ? df.hkv_local : df.cfg.num_key_value_heads;
        return static_cast<uint16_t*>(buf) + size_t(draft_slot_id) * df.ring_cap * hkv * df.cfg.head_dim;
    }


    L0Runtime* rt = nullptr;
    MuseGlimmerConfig cfg;
    MuseGlimmerOptions opt;
    std::string model_dir;
    int lb = 0, le = 0;
    bool use_xmx_bf16 = false; // XE_MG_XMX_BF16=1 rolls back QAT INT8 XMX to BF16 XMX
    bool xmx_verify = false;   // XE_MG_XMX_VERIFY=1 legacy override (L2-Strip INT8 XMX M<=16 is now 0-ULP ndiff=0 ON by default!)
    bool use_bf16_act = false; // XE_MG_BF16_ACT=1 forces raw BF16-activation GEMV instead of exact QAT INT8a
    bool tp_bf16_prefill = false; // XE_MG_TP_BF16_PREFILL=1 forces BF16 P2P AllReduce during M>16 prefill instead of INT8
    bool use_graph = true;     // XE_MUSE_NO_GRAPH=1 disables L0 recorded command-list graph replay
    bool use_tp_fuse = true;   // XE_MUSE_NO_TP_FUSE=1 disables fused TP2 P2P AR + sandwich norm
    bool use_tp_wire_i8 = false; // XE_MUSE_TP_WIRE_I8=1 enables INT8-g32 P2P wire compression inside fused TP2 AR
    bool use_df_tp = false;    // 5L DFlash-2 stays replicated on TP2 (10 P2P barriers/step regressed -33 tok/s)
    bool no_bf16_lmhead_xmx = false; // XE_MUSE_NO_BF16_LMHEAD_XMX=1 rolls back M>=2 BF16 lm_head XMX to scalar GEMV
    bool imm_dirty = true;     // tracks pending immediate-list commands before recorded graph replay

    // Loaded zebin modules: 256-GRF + 128-GRF lean 0-spill decode/verify/batch kernels + xe2_ops XMX lm_head
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_module_handle_t mod_xe2 = nullptr;
    ze_kernel_handle_t k_lm_head_bf16_xmx_f32 = nullptr;

    // Lean 128-GRF kernels (mod128)
    ze_kernel_handle_t k_q4_embed = nullptr;
    ze_kernel_handle_t k_bf16_embed = nullptr;
    ze_kernel_handle_t k_centered_rmsnorm = nullptr;
    ze_kernel_handle_t k_post_add_pre_norm = nullptr;
    ze_kernel_handle_t k_post_add_pre_norm_quant_i8 = nullptr;
    ze_kernel_handle_t k_post_add = nullptr;
    ze_kernel_handle_t k_q4_gemv_bf16 = nullptr;
    ze_kernel_handle_t k_q4_gemv_f32 = nullptr;
    ze_kernel_handle_t k_q4_gemv_2r_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_gemv_2r_i8_f32 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m16_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m16_i8_f32 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m16_sk4_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m16_sk8_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m32_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m32_i8_f32 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m32_sk8_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_xmx_m32_sk4_i8_f32 = nullptr;
    ze_kernel_handle_t k_q4_strip_dequant_i8 = nullptr;
    ze_kernel_handle_t k_q4_t16s_repack = nullptr;
    ze_kernel_handle_t k_q4_t16s_gemv_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_t16s_xmx_m8x2_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_t16s_xmx_m16_i8_bf16 = nullptr;
    ze_kernel_handle_t k_q4_t16s_strip_dequant_i8 = nullptr;
    ze_kernel_handle_t k_silu_mul = nullptr;
    ze_kernel_handle_t k_silu_mul_split = nullptr;
    ze_kernel_handle_t k_silu_mul_split_quant_i8 = nullptr;
    ze_kernel_handle_t k_silu_mul_split_quant_i8_slm = nullptr; // M <= 16 verify variant (null on older packs)
    ze_kernel_handle_t k_attn_sigmoid_gate = nullptr;
    ze_kernel_handle_t k_attn_sigmoid_gate_strided = nullptr;
    ze_kernel_handle_t k_rope_inv_freq = nullptr;
    ze_kernel_handle_t k_qk_norm_rope_kv_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_rope_kv_qkvg_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4 = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4_qkvg = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_bf16 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_q4 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_bf16_m4 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_q4_m4 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s2 = nullptr;
    // Fused multi-slot batch kernels (mod128)
    ze_kernel_handle_t k_qk_norm_rope_kv_batch_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_rope_kv_qkvg_batch_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4_batch = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4_qkvg_batch = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_batch_bf16 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s1_batch_q4 = nullptr;
    ze_kernel_handle_t k_bf16_gemv_bf16 = nullptr;
    ze_kernel_handle_t k_bf16_gemv_f32 = nullptr;
    ze_kernel_handle_t k_nvfp4_gemv_bf16 = nullptr;
    ze_kernel_handle_t k_nvfp4_gemv_f32 = nullptr;
    ze_kernel_handle_t k_nvfp4_xmx_m16_bf16 = nullptr;
    ze_kernel_handle_t k_nvfp4_xmx_m16_f32 = nullptr;
    ze_kernel_handle_t k_nvfp4_strip_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_act_quant_i8 = nullptr;
    ze_kernel_handle_t k_df_gconv = nullptr;
    ze_kernel_handle_t k_df_qk_norm_rope = nullptr;
    ze_kernel_handle_t k_df_bidir_attn_slm_s1 = nullptr;
    ze_kernel_handle_t k_df_bidir_attn_xmx = nullptr; // XMX drafter attention (B <= 16); null on older packs
    bool use_xmx_draft_attn = false;

    struct MuseZcKvState {
        static constexpr size_t kBlockTokens = 1024;
        struct L0Backend {
            L0Runtime& rt;
            void* alloc_block(size_t bytes) { return rt.alloc_device(bytes, 64); }
            void free_block(void* ptr, size_t bytes) noexcept {
                try { rt.free_device(ptr, bytes); } catch (...) {}
            }
            void d2d(void* dst, const void* src, size_t bytes) { rt.d2d(dst, src, bytes); }
            void sync() { rt.sync(); }
        };
        struct KeyHash {
            size_t operator()(const core::PagedKvKey& k) const noexcept {
                uint64_t h = k.prefix_chain_hash;
                auto mix = [&](uint64_t v) noexcept { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
                mix(k.block_idx); mix(k.kv_layout_wire); mix(k.state_dtype); mix(k.model_identity_hash);
                return static_cast<size_t>(h);
            }
        };
        struct SwaLayerBuf {
            std::vector<uint8_t> k;
            std::vector<uint8_t> v;
        };
        struct SwaSnap {
            int full_end = 0;
            int valid_rows = 0;
            std::vector<SwaLayerBuf> layers;
            std::list<core::PagedKvKey>::iterator lru_it;
            uint64_t bytes() const noexcept {
                uint64_t b = 0;
                for (const auto& l : layers) b += l.k.size() + l.v.size();
                return b;
            }
        };

        L0Backend backend;
        core::PagedKvGeom geom;
        int max_slots = 0;
        int max_blocks = 0;
        size_t max_swa_snaps = 8;
        uint64_t model_hash = 0;
        std::atomic<uint64_t> swa_snap_bytes{0};
        std::unique_ptr<core::PagedKvTable<L0Backend>> table;
        void* d_tbl = nullptr;
        uint64_t* h_tbl = nullptr;
        size_t tbl_bytes = 0;
        ze_module_handle_t mod = nullptr;
        ze_kernel_handle_t k_qkv = nullptr;
        ze_kernel_handle_t k_qkvg = nullptr;
        ze_kernel_handle_t k_s1 = nullptr;
        ze_kernel_handle_t k_pre_xmx = nullptr;
        std::list<core::PagedKvKey> swa_lru;
        std::unordered_map<core::PagedKvKey, SwaSnap, KeyHash> swa_snaps;

        explicit MuseZcKvState(L0Runtime& r) : backend{r} {}
        ~MuseZcKvState() {
            swa_snaps.clear();
            swa_lru.clear();
            table.reset();
            if (d_tbl) { try { backend.rt.free_device(d_tbl, tbl_bytes); } catch (...) {} d_tbl = nullptr; }
            if (h_tbl) { try { backend.rt.free_host(h_tbl); } catch (...) {} h_tbl = nullptr; }
        }
        void init(const std::string& kernel_dir, const core::PagedKvGeom& g, int n_slots, int n_blocks,
                  uint64_t mhash) {
            geom = g;
            max_slots = n_slots;
            max_blocks = n_blocks;
            model_hash = mhash;
            mod = backend.rt.load_module(
                kernel_dir, "muse_paged_kv",
                "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
            k_qkv     = backend.rt.get_kernel(mod, "mg_pg_qk_norm_kv_bf16");
            k_qkvg    = backend.rt.get_kernel(mod, "mg_pg_qk_norm_kv_qkvg_bf16");
            k_s1      = backend.rt.get_kernel(mod, "mg_pg_gqa_splitkv_s1_bf16_d128");
            k_pre_xmx = backend.rt.get_kernel(mod, "mg_pg_gqa_prefill_xmx_d128");
            for (ze_kernel_handle_t k : {k_qkv, k_qkvg, k_s1, k_pre_xmx}) {
                ze_check(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                         "zeKernelSetIndirectAccess(muse_pg)");
            }
            const size_t max_cached = static_cast<size_t>(env_int("XE_MUSE_KV_ZEROCOPY_CACHE_BLOCKS", 256, 16, 4096));
            max_swa_snaps = static_cast<size_t>(env_int("XE_MUSE_KV_ZEROCOPY_SWA_SNAPS", 8, 1, 64));
            table = std::make_unique<core::PagedKvTable<L0Backend>>(
                backend, geom, max_slots, max_blocks, max_cached);
            tbl_bytes = static_cast<size_t>(geom.num_layers) * static_cast<size_t>(max_slots) *
                        static_cast<size_t>(max_blocks) * sizeof(uint64_t);
            d_tbl = backend.rt.alloc_device(tbl_bytes, 64);
            h_tbl = static_cast<uint64_t*>(backend.rt.alloc_host(tbl_bytes, 64));
            std::memset(h_tbl, 0, tbl_bytes);
            backend.rt.h2d(d_tbl, h_tbl, tbl_bytes);
            backend.rt.sync();
        }
        core::PagedKvKeyContext key_ctx() const noexcept { return {0, 0u, 0u, model_hash}; }
        uint64_t* layer_tbl_dev(int gl) const noexcept {
            return static_cast<uint64_t*>(d_tbl) +
                   static_cast<size_t>(gl) * static_cast<size_t>(max_slots) * static_cast<size_t>(max_blocks);
        }
        uint64_t* slot_tbl_dev(int gl, int slot) const noexcept {
            return layer_tbl_dev(gl) + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks);
        }
        void sync_slot_tbl(int slot) {
            if (!table || !table->take_slot_dirty(slot)) return;
            const size_t row_bytes = static_cast<size_t>(max_blocks) * sizeof(uint64_t);
            for (int gl = 0; gl < geom.num_layers; ++gl) {
                uint64_t* h_row = h_tbl + (static_cast<size_t>(gl) * static_cast<size_t>(max_slots) +
                                           static_cast<size_t>(slot)) * static_cast<size_t>(max_blocks);
                table->fill_slot_layer_ptrs(gl, slot, h_row, max_blocks);
                backend.rt.h2d(slot_tbl_dev(gl, slot), h_row, row_bytes); // h2d-batch-synced
            }
            backend.rt.sync();
        }
        void prepare_slot_write(int slot, int start_pos, int end_pos) {
            if (!table) return;
            if (table->prepare_slot_write(slot, start_pos, end_pos)) sync_slot_tbl(slot);
        }
        void release_slot(int slot) {
            if (!table) return;
            table->release_slot(slot);
            sync_slot_tbl(slot);
        }
    };
    std::unique_ptr<MuseZcKvState> zc;
    ze_kernel_handle_t k_tp2_ar_add = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_post_pre_norm = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_i8_g32_post_pre_norm = nullptr;
    ze_kernel_handle_t k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum = nullptr;
    ze_kernel_handle_t k_post_norm_add_pre_norm_exl3_rot_asum = nullptr;
    ze_kernel_handle_t k_tp2_barrier_peer = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_p2p = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8 = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_post_pre_norm = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_g128_p2p = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_g128 = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_g128_post_pre_norm = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_g128_cols_p2p = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm = nullptr;
    ze_kernel_handle_t k_post_add_pre_norm_had128_actq2 = nullptr;
    ze_kernel_handle_t k_post_add_pre_norm_had128_actq4 = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2 = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_s2_gate_exl3_rot_sum = nullptr;
    ze_kernel_handle_t k_attn_sigmoid_gate_had128_actq_row = nullptr;
    ze_kernel_handle_t k_qk_norm_rope_kv_bf16_row_d128 = nullptr;
    ze_kernel_handle_t k_attn_sigmoid_gate_had128_actq_row_256 = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_g128_p2p_256 = nullptr;
    bool use_ar_exl3_rot = true;
    bool use_s2_gate_rot = true;
    bool use_bf16_r16_prefill = true;
    bool use_bf16_bc32_fast_prefill = true;
    bool use_bf16_r64h4_prefill = true;
    bool use_q4_bc32_prefill = true;
    bool use_bcs_ar = true;
    ze_kernel_handle_t k_argmax_top64 = nullptr;
    ze_kernel_handle_t k_top64_s1 = nullptr;
    ze_kernel_handle_t k_top64_s2 = nullptr;
    ze_kernel_handle_t k_top64_s1_strided = nullptr;
    ze_kernel_handle_t k_top64_s2_scaled = nullptr;
    ze_kernel_handle_t k_top64_merge_pairs = nullptr;
    ze_kernel_handle_t k_logit_scale_softcap_f32 = nullptr;
    ze_kernel_handle_t k_add_bf16 = nullptr;
    ze_kernel_handle_t k_copy_bf16 = nullptr;
    ze_kernel_handle_t k_pack_taps = nullptr;
    // Graph-replay device-meta, tree KV compaction, and fused DFlash-2 QKV kernels (mod128)
    ze_kernel_handle_t k_qk_norm_rope_kv_meta_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_rope_kv_qkvg_meta_bf16 = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4_meta = nullptr;
    ze_kernel_handle_t k_qk_norm_kv_q4_qkvg_meta = nullptr;
    ze_kernel_handle_t k_kv_compact_bf16_all = nullptr;
    ze_kernel_handle_t k_kv_compact_q4_all = nullptr;
    ze_kernel_handle_t k_pack_taps_indexed = nullptr;
    ze_kernel_handle_t k_df_qkv_norm_rope_split = nullptr;
    ze_kernel_handle_t k_df_qk_norm_rope_meta = nullptr;
    ze_kernel_handle_t k_kv_compact_bf16_all_meta = nullptr;
    ze_kernel_handle_t k_kv_compact_q4_all_meta = nullptr;
    ze_kernel_handle_t k_pack_taps_indexed_meta = nullptr;
    ze_kernel_handle_t k_df_ctx_kv_write_meta = nullptr;

    // 256-GRF XMX DPAS prefill + L2-Strip + Graph/Tree Split-KV kernels (mod256)
    ze_kernel_handle_t k_q4_gemm_xmx_bf16 = nullptr;
    ze_kernel_handle_t k_q4_gemm_xmx_f32 = nullptr;
    ze_kernel_handle_t k_dp_gemm_i8 = nullptr;
    ze_kernel_handle_t k_dp_gemm_i8_sm = nullptr;
    ze_kernel_handle_t k_nvfp4_gemm_xmx_bf16 = nullptr;
    ze_kernel_handle_t k_nvfp4_dp_gemm_bf16 = nullptr;
    ze_kernel_handle_t k_nvfp4_dp_gemm_bf16_sm = nullptr;
    ze_kernel_handle_t k_bf16_gemm_xmx_bf16 = nullptr;
    ze_kernel_handle_t k_gqa_prefill_xmx = nullptr;
    ze_kernel_handle_t k_gqa_prefill_xmx_r16 = nullptr;
    ze_kernel_handle_t k_gqa_prefill_xmx_r16_bc32_fast = nullptr;
    ze_kernel_handle_t k_gqa_prefill_xmx_r64_h4_bc32 = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_xmx = nullptr; // XMX split-KV verify attention (BF16 KV, M <= 16); null on older packs
    ze_kernel_handle_t k_gqa_splitkv_batch_bf16_xmx = nullptr; // Multi-slot XMX split-KV attention (BF16 KV); null on older packs
    ze_kernel_handle_t k_gqa_splitkv_xmx_meta = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_xmx_r16_meta = nullptr;
    ze_kernel_handle_t k_df_bidir_attn_xmx_meta = nullptr;
    bool use_xmx_verify_attn = false;
    ze_kernel_handle_t k_gqa_prefill_q4_xmx = nullptr;
    ze_kernel_handle_t k_gqa_prefill_q4_xmx_r16 = nullptr;      // 16 query rows per work-group; null on older packs
    ze_kernel_handle_t k_gqa_prefill_q4_xmx_r16_bc32 = nullptr; // Bc=32 interior-unmasked Q4 prefill; null on older packs
    ze_kernel_handle_t k_gqa_splitkv_q4_xmx = nullptr;          // XMX split-KV verify attention (Q4 KV, M <= 8); null on older packs
    ze_kernel_handle_t k_gqa_splitkv_q4_xmx_r16 = nullptr;      // same rows, 9 <= M <= 16
    ze_kernel_handle_t k_gqa_splitkv_batch_q4_xmx = nullptr;    // Multi-slot XMX split-KV attention (Q4 KV); null on older packs
    ze_kernel_handle_t k_gqa_splitkv_q4_xmx_meta = nullptr;
    ze_kernel_handle_t k_gqa_splitkv_q4_xmx_r16_meta = nullptr;
    bool use_xmx_verify_attn_q4 = false;

    // Device-meta, precomputed RoPE inv_freq, multi-layer KV compaction tables & L0 recorded graph caches
    MuseStepMeta* h_step_meta = nullptr;
    void* d_step_meta = nullptr;
    MusePostMeta* h_post_meta = nullptr;
    void* d_post_meta = nullptr;
    uint64_t post_meta_seq = 0;
    int32_t* h_graph_tok_ids = nullptr; // pinned [kMaxVerify] int32 for graph-recorded H2D
    int32_t* h_df_meta = nullptr;       // pinned [4] int32: [anchor_pos, ctx_len, ctx_start, 0]
    void* d_df_meta = nullptr;
    int32_t* h_compact_path = nullptr;  // pinned [kMaxVerify] int32
    void* d_compact_path = nullptr;
    std::vector<std::pair<uint32_t, void*>> rope_inv_freq_cache; // (float_bits(theta), device float[HD/2])
    void* d_df_rope_inv_freq = nullptr;
    int n_compact_bf16 = 0;
    void* d_ck_bf16_ptrs = nullptr;
    void* d_cv_bf16_ptrs = nullptr;
    void* d_ck_bf16_rc = nullptr;
    int n_compact_q4 = 0;
    void* d_ck_q4_k = nullptr;
    void* d_ck_q4_ksc = nullptr;
    void* d_ck_q4_koff = nullptr;
    void* d_ck_q4_v = nullptr;
    void* d_ck_q4_vsc = nullptr;
    void* d_ck_q4_voff = nullptr;
    std::unordered_map<uint64_t, ze_command_list_handle_t> fwd_graphs;
    std::unordered_map<uint64_t, ze_command_list_handle_t> df_propose_graphs;
    std::unordered_map<uint64_t, ze_command_list_handle_t> post_verify_graphs;

    // Shared EXL3 (mul1) modules & runtime (loaded lazily when cfg.quant_format == EXL3_MUL1)
    bool exl3_ready = false;
    std::unique_ptr<Exl3Config> exl3_cfg;
    ze_module_handle_t mod_exl3 = nullptr;
    ze_module_handle_t mod_exl3_128 = nullptr;
    ze_kernel_handle_t k_exl3_in_f16 = nullptr;
    ze_kernel_handle_t k_exl3_in_i8 = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16{};
    Exl3DecSk exl3_sk{};
    Exl3DpKernels exl3_dp{};
    Exl3DpScratch exl3_dp_scratch{};
    bool exl3_dp_enabled = false;
    Exl3PrefillDtype exl3_prefill_dtype = Exl3PrefillDtype::Auto;
    int packed_policy_rows = 0; // logical span size, scoped to forward_prefill_multi
    void* d_exl3_a_f16 = nullptr;
    size_t exl3_a_f16_bytes = 0;
    void* d_logits_exl3_pad = nullptr;

    // XeFITQ v4.0/v4.1 runtime state (allocated when detect_xefitq_format_or_throw matches)
    std::unique_ptr<MuseXeFitqState> xefitq;

    // Weights
    MuseLinear embed_tokens; // present on first stage (and last stage if DFlash-2 attached)
    MuseLinear lm_head;      // present on last stage (column-sharded on TP=2)
    void* final_norm = nullptr; // BF16 [D] standard RMSNorm (last stage)
    std::vector<MuseLayerWeights> layers;

    // DFlash-2 assistant
    MuseDFlashRuntime df;
    // Runtime PEFT LoRA (--lora, single-GPU, reuses q4_lora_* kernels from qwen4_ops)
    ze_module_handle_t mod_q4_lora = nullptr;
    ze_kernel_handle_t k_lora_a_proj = nullptr;
    ze_kernel_handle_t k_lora_a_proj_m8 = nullptr;
    ze_kernel_handle_t k_lora_b_add = nullptr;
    ze_kernel_handle_t k_lora_b_add_bt_m8 = nullptr;
    ze_kernel_handle_t k_lora_lmh_add = nullptr;
    void* d_lora_h = nullptr;
    int lora_h_cap_rows = 0;
    int lora_max_rank = 0;
    MuseLayerWeights::LoraDevProj lora_lmhead{};
    float lora_lmhead_scale = 0.0f;
    // Target tap capture map: layer_idx -> tap index [0..4] (captured right BEFORE layer_idx runs)
    std::array<int, 5> tap_layer_ids{{-1, -1, -1, -1, -1}};
    int n_taps = 0;

    // Geometry
    int hq_local = 0;
    int hkv_local = 0;
    int inter_local = 0;
    int v_off = 0;
    int v_local = 0;
    int swa_ring_cap = 0; // sliding_window + kSwaPrefillMargin (guarantees 0-overwrite prefill + 0-copy rollback!)
    int prefill_chunk_cap = 1024;
    bool prefill_chunk_settled = false;
    int cur_pos = 0;
    float last_argmax_v = -1e38f;
    size_t weight_vram_bytes = 0;
    size_t kv_vram_bytes = 0;

    // Reusable activation scratch (pre-allocated once; zero per-token heap allocations!)
    int scratch_rows = 0;
    void* d_tok_ids = nullptr;     // [max_M] int32
    int* h_tok_ids = nullptr;      // pinned [max_seq_len] int32 (indexed by start_pos for race-free multi-chunk async h2d)
    int h_tok_ids_cap = 0;
    static constexpr int kTokRingSlots = 8;
    int* h_tok_ring = nullptr;     // pinned [kTokRingSlots * h_tok_ring_stride] int32 (async batched prefill ring)
    int h_tok_ring_stride = 0;
    ze_event_pool_handle_t tok_ring_pool = nullptr;
    ze_event_handle_t tok_ring_ev[kTokRingSlots] = {};
    bool tok_ring_armed[kTokRingSlots] = {};
    int tok_ring_next = 0;
    void* d_res = nullptr;         // [max_M, D] BF16
    void* d_h = nullptr;           // [max_M, D] BF16
    void* d_q = nullptr;           // [max_M, hq_local * 128] BF16
    void* d_k = nullptr;           // [max_M, hkv_local * 128] BF16
    void* d_v = nullptr;           // [max_M, hkv_local * 128] BF16
    void* d_gate = nullptr;        // [max_M, hq_local * 128] BF16
    void* d_qkvg = nullptr;        // [max_M, (2*hq_local + 2*hkv_local) * 128] BF16 (fused QKVG)
    void* d_attn_o = nullptr;      // [max_M, hq_local * 128] BF16
    void* d_sub_out = nullptr;     // [max_M, D] BF16
    void* d_mlp_g = nullptr;       // [max_M, 2 * inter_local] BF16 (fused [gate | up]; d_mlp_u aliases second half)
    void* d_mlp_u = nullptr;       // [max_M, inter_local] BF16 alias into d_mlp_g + max_M * inter_local
    void* d_mlp_act = nullptr;     // [max_M, inter_local] BF16
    void* d_xi8 = nullptr;         // [max_M, max(D, inter_local, 5*D_df)] int8
    void* d_xsc = nullptr;         // [max_M] half
    void* d_xgsum = nullptr;       // [max_K / 256 + 1, max_M] float32 (transposed [G, M])
    static constexpr size_t kQ4StripBytes = 20ULL << 20; // up to 20 MiB L2-resident VNNI strip (SKU-capped & dynamically scaled against A_i8)
    size_t q4_l2_target_bytes = 22ULL << 20;
    size_t q4_strip_min_bytes = 12ULL << 20;
    size_t q4_strip_cap_bytes = 20ULL << 20;
    int gpu_xe_cores = 32;
    int xmx_m32_max = 32;
    int xmx_tiled_max = 96; // tiles: 16-row passes over the weights beat the strip up to here (B580 and B70), M = 128 does not
    int xmx_splitk_override = -1; // -1: auto (ON for slots > 1 on >= 24 Xe-cores, OFF for single-slot 0-ULP exactness), 0: force off, 1: force on
    void* d_q4_strip = nullptr;    // [muse_q4_strip_buffer_bytes(q4_strip_cap_bytes)] weight strip scratch
    static constexpr int kMaxSkvSplits = 32;
    int skv_cap_rows = 0;
    void* d_skv_m = nullptr;       // [skv_cap_rows, hq_local, kMaxSkvSplits] float32
    void* d_skv_l = nullptr;       // [skv_cap_rows, hq_local, kMaxSkvSplits] float32
    void* d_skv_o = nullptr;       // [skv_cap_rows, hq_local, kMaxSkvSplits, 128] float32
    int batch_meta_cap = 0;
    void* d_slot_ids = nullptr;    // [batch_meta_cap] int32
    void* d_pos_ids = nullptr;     // [batch_meta_cap] int32
    void* d_attn_blocks = nullptr; // [batch_meta_cap, 4] int32: [row0, rows, slot, pos0] per <=8-row slot block
    int* h_slot_ids = nullptr;     // pinned [batch_meta_cap] int32
    int* h_pos_ids = nullptr;      // pinned [batch_meta_cap] int32
    int* h_attn_blocks = nullptr;  // pinned [batch_meta_cap, 4] int32

    // LM-head & 2-stage parallel top-64 buffers (allocated on last stage, supports M=1..head_cap)
    static constexpr int kTop64Parts = 32;
    int head_cap = 0;
    void* d_logits = nullptr;          // [head_cap, v_local] float32
    void* d_top64_part_ids = nullptr;  // [head_cap, kTop64Parts, 64] int32
    void* d_top64_part_vals = nullptr; // [head_cap, kTop64Parts, 64] float32
    void* d_top64_ids = nullptr;       // [head_cap, 64] int32
    void* d_top64_vals = nullptr;      // [head_cap, 64] float32
    int* h_top64_ids = nullptr;        // pinned [head_cap, 64] int32
    float* h_top64_vals = nullptr;     // pinned [head_cap, 64] float32
    bool last_logits_raw_exl3 = false; // true when fast strided top-64 skipped mg_logit_scale_softcap_f32
    bool last_logits_raw_bf16 = false; // true when BF16 XMX lm_head + scaled top-64 skipped mg_logit_scale_softcap_f32

    // TP=2 peer AllReduce (zero-host-sync P2P BF16 for M<=16, INT8 BCS P2P for M>16, host relay fallback)
    void* tp_recv_dev[2] = {nullptr, nullptr};
    void* tp_peer_recv[2] = {nullptr, nullptr};
    void* tp_pack_local_dev = nullptr;
    void* tp_flags_dev = nullptr;
    void* tp_sync_dev = nullptr;
    void* tp_peer_bufs_dev = nullptr;
    void* tp_peer_flags_dev = nullptr;
    void* tp_host_buf[2] = {nullptr, nullptr};
    void* tp_peer_host[2] = {nullptr, nullptr};
    int tp_max_rows = 0;
    size_t tp_slot_bytes = 0;
    size_t tp_pack_local_bytes = 0;
    // Per-epoch-slot recv size. The recv slab is double-buffered by allreduce epoch
    // (ep & 1). Each epoch slot must hold the LARGEST wire format — the INT8 BCS pack
    // is align16(rows*H) int8 bytes + rows*4 per-row float scales (H = 6656, so
    // 6660 * rows, ~half of tp_slot_bytes = 13312 * rows), so the bf16 payload
    // (tp_slot_bytes) is the binding size. tp_epoch_bytes rounds that up to a
    // 64 KiB boundary for CCS tail headroom (see init_tp2_buffers).
    size_t tp_epoch_bytes = 0;
    uint64_t tp_ar_seq = 0;

    // PP P2P handoff (2 double-buffered slots for async pipelined prefill + single-slot decode)
    MuseGlimmerModel* next_stage = nullptr;
    ze_event_handle_t out_link_ready[2] = {nullptr, nullptr};
    ze_event_handle_t out_link_free[2]  = {nullptr, nullptr};
    ze_event_handle_t in_link_ready[2]  = {nullptr, nullptr};
    ze_event_handle_t in_link_free[2]   = {nullptr, nullptr};
    void* link_inbox_dev[2] = {nullptr, nullptr};
    size_t link_inbox_bytes = 0;

    void load_kernels() {
        mod256 = rt->load_module(opt.kernel_dir, "muse_glimmer_ops",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod128 = rt->load_module(opt.kernel_dir, "muse_glimmer_ops_decode128",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");

        k_q4_embed                   = rt->get_kernel(mod128, "mg_q4_embed_bf16");
        k_bf16_embed                 = rt->get_kernel(mod128, "mg_bf16_embed_bf16");
        k_centered_rmsnorm           = rt->get_kernel(mod128, "mg_centered_rmsnorm_bf16");
        k_post_add_pre_norm          = rt->get_kernel(mod128, "mg_post_norm_add_pre_norm_bf16");
        k_post_add_pre_norm_quant_i8 = rt->get_kernel(mod128, "mg_post_norm_add_pre_norm_quant_i8_bf16");
        k_post_add                   = rt->get_kernel(mod128, "mg_post_norm_add_bf16");
        k_q4_gemv_bf16               = rt->get_kernel(mod128, "mg_q4_gemv_bf16");
        k_q4_gemv_f32                = rt->get_kernel(mod128, "mg_q4_gemv_f32");
        k_q4_gemv_2r_i8_bf16         = rt->get_kernel(mod128, "mg_q4_gemv_2r_i8_bf16");
        k_q4_gemv_2r_i8_f32          = rt->get_kernel(mod128, "mg_q4_gemv_2r_i8_f32");
        k_q4_xmx_m16_i8_bf16         = rt->get_kernel(mod128, "mg_q4_xmx_m16_i8_bf16");
        k_q4_xmx_m16_i8_f32          = rt->get_kernel(mod128, "mg_q4_xmx_m16_i8_f32");
        k_q4_xmx_m16_sk4_i8_bf16     = rt->get_kernel(mod128, "mg_q4_xmx_m16_sk4_i8_bf16");
        k_q4_xmx_m16_sk8_i8_bf16     = rt->get_kernel(mod128, "mg_q4_xmx_m16_sk8_i8_bf16");
        k_q4_xmx_m32_i8_bf16         = rt->get_kernel(mod128, "mg_q4_xmx_m32_i8_bf16");
        k_q4_xmx_m32_i8_f32          = rt->get_kernel(mod128, "mg_q4_xmx_m32_i8_f32");
        k_q4_xmx_m32_sk8_i8_bf16     = rt->get_kernel(mod128, "mg_q4_xmx_m32_sk8_i8_bf16");
        k_q4_xmx_m32_sk4_i8_f32      = rt->get_kernel(mod128, "mg_q4_xmx_m32_sk4_i8_f32");
        k_q4_strip_dequant_i8        = rt->get_kernel(mod128, "mg_q4_strip_dequant_sc_i8");
        // Tiled INT4 path: all five kernels or none, so a pack without them keeps the row-major layout.
        k_q4_t16s_repack             = rt->try_get_kernel(mod128, "mg_q4_t16s_repack");
        k_q4_t16s_gemv_i8_bf16       = rt->try_get_kernel(mod128, "mg_q4_t16s_gemv_i8_bf16");
        k_q4_t16s_xmx_m8x2_i8_bf16   = rt->try_get_kernel(mod128, "mg_q4_t16s_xmx_m8x2_i8_bf16");
        k_q4_t16s_xmx_m16_i8_bf16    = rt->try_get_kernel(mod128, "mg_q4_t16s_xmx_m16_i8_bf16");
        k_q4_t16s_strip_dequant_i8   = rt->try_get_kernel(mod128, "mg_q4_t16s_strip_dequant_i8");
        k_silu_mul                   = rt->get_kernel(mod128, "mg_silu_mul_bf16");
        k_silu_mul_split             = rt->get_kernel(mod128, "mg_silu_mul_split_bf16");
        k_silu_mul_split_quant_i8    = rt->get_kernel(mod128, "mg_silu_mul_split_quant_i8_bf16");
        k_silu_mul_split_quant_i8_slm = rt->try_get_kernel(mod128, "mg_silu_mul_split_quant_i8_slm_bf16");
        k_attn_sigmoid_gate          = rt->get_kernel(mod128, "mg_attn_sigmoid_gate_bf16");
        k_attn_sigmoid_gate_strided  = rt->get_kernel(mod128, "mg_attn_sigmoid_gate_strided_bf16");
        k_rope_inv_freq              = rt->try_get_kernel(mod128, "mg_rope_inv_freq");
        k_qk_norm_rope_kv_bf16       = rt->get_kernel(mod128, "mg_qk_norm_rope_kv_bf16");
        k_qk_norm_rope_kv_qkvg_bf16  = rt->get_kernel(mod128, "mg_qk_norm_rope_kv_qkvg_bf16");
        k_qk_norm_kv_q4              = rt->get_kernel(mod128, "mg_qk_norm_kv_q4_global");
        k_qk_norm_kv_q4_qkvg         = rt->get_kernel(mod128, "mg_qk_norm_kv_q4_global_qkvg");
        k_gqa_splitkv_s1_bf16        = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_bf16_d128");
        k_gqa_splitkv_s1_q4          = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_q4_d128");
        k_gqa_splitkv_s1_bf16_m4     = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_bf16_m4_d128");
        k_gqa_splitkv_s1_q4_m4       = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_q4_m4_d128");
        k_gqa_splitkv_s2             = rt->get_kernel(mod128, "mg_gqa_splitkv_s2_bf16");
        k_gqa_splitkv_s2_gate_exl3_rot_sum   = rt->try_get_kernel(mod128, "mg_gqa_splitkv_s2_gate_exl3_rot_sum_bf16");
        k_attn_sigmoid_gate_had128_actq_row  = rt->try_get_kernel(mod128, "mg_attn_sigmoid_gate_had128_actq_row");
        k_qk_norm_rope_kv_batch_bf16 = rt->get_kernel(mod128, "mg_qk_norm_rope_kv_batch_bf16");
        k_qk_norm_rope_kv_qkvg_batch_bf16 = rt->get_kernel(mod128, "mg_qk_norm_rope_kv_qkvg_batch_bf16");
        k_qk_norm_kv_q4_batch        = rt->get_kernel(mod128, "mg_qk_norm_kv_q4_global_batch");
        k_qk_norm_kv_q4_qkvg_batch   = rt->get_kernel(mod128, "mg_qk_norm_kv_q4_global_qkvg_batch");
        k_gqa_splitkv_s1_batch_bf16  = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_batch_bf16_d128");
        k_gqa_splitkv_s1_batch_q4    = rt->get_kernel(mod128, "mg_gqa_splitkv_s1_batch_q4_d128");
        k_bf16_gemv_bf16             = rt->get_kernel(mod128, "mg_bf16_gemv_bf16");
        k_bf16_gemv_f32              = rt->get_kernel(mod128, "mg_bf16_gemv_f32");
        k_nvfp4_gemv_bf16            = rt->get_kernel(mod128, "mg_nvfp4_gemv_bf16");
        k_nvfp4_gemv_f32             = rt->get_kernel(mod128, "mg_nvfp4_gemv_f32");
        k_nvfp4_xmx_m16_bf16         = rt->get_kernel(mod128, "mg_nvfp4_xmx_m16_bf16");
        k_nvfp4_xmx_m16_f32          = rt->get_kernel(mod128, "mg_nvfp4_xmx_m16_f32");
        k_nvfp4_strip_dequant_bf16   = rt->get_kernel(mod128, "mg_nvfp4_strip_dequant_bf16");
        k_act_quant_i8               = rt->get_kernel(mod128, "mg_act_quant_i8");
        k_df_gconv                   = rt->get_kernel(mod128, "mg_dflash_grouped_conv_bf16");
        k_df_qk_norm_rope            = rt->get_kernel(mod128, "mg_dflash_qk_norm_rope_bf16");
        k_df_bidir_attn_slm_s1       = rt->get_kernel(mod128, "mg_dflash_bidir_attn_slm_s1_d128");
        k_tp2_ar_add                = rt->get_kernel(mod128, "mg_tp2_ar_add_bf16");
        k_tp2_ar_p2p_bf16           = rt->get_kernel(mod128, "mg_tp2_ar_p2p_bf16");
        k_tp2_ar_p2p_post_pre_norm  = rt->try_get_kernel(mod128, "mg_tp2_ar_p2p_post_pre_norm_bf16");
        k_tp2_ar_p2p_i8_g32_post_pre_norm = rt->try_get_kernel(mod128, "mg_tp2_ar_p2p_i8_g32_post_pre_norm_bf16");
        k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum = rt->try_get_kernel(mod128, "mg_tp2_ar_p2p_post_pre_norm_exl3_rot_asum_bf16");
        k_post_norm_add_pre_norm_exl3_rot_asum   = rt->try_get_kernel(mod128, "mg_post_norm_add_pre_norm_exl3_rot_asum_bf16");
        k_tp2_barrier_peer          = rt->get_kernel(mod128, "mg_tp2_barrier_peer");
        k_tp2_ar_pack_i8_p2p        = rt->get_kernel(mod128, "mg_tp2_ar_pack_i8_p2p");
        k_tp2_ar_unpack_add_i8      = rt->get_kernel(mod128, "mg_tp2_ar_unpack_add_i8");
        k_tp2_ar_unpack_add_i8_post_pre_norm      = rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16");
        k_tp2_ar_pack_i8_g128_p2p                 = rt->try_get_kernel(mod128, "mg_tp2_ar_pack_i8_g128_p2p");
        k_qk_norm_rope_kv_bf16_row_d128           = rt->try_get_kernel(mod256, "mg_qk_norm_rope_kv_bf16_row_d128");
        k_attn_sigmoid_gate_had128_actq_row_256   = rt->try_get_kernel(mod256, "mg_attn_sigmoid_gate_had128_actq_row");
        k_tp2_ar_pack_i8_g128_p2p_256             = rt->try_get_kernel(mod256, "mg_tp2_ar_pack_i8_g128_p2p");
        k_tp2_ar_unpack_add_i8_g128               = rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_g128");
        k_tp2_ar_unpack_add_i8_g128_post_pre_norm = rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_g128_post_pre_norm_bf16");
        k_tp2_ar_pack_i8_g128_cols_p2p                 = rt->try_get_kernel(mod128, "mg_tp2_ar_pack_i8_g128_cols_p2p");
        k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm = rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_bf16");
        k_post_add_pre_norm_had128_actq2 = rt->try_get_kernel(mod128, "mg_post_norm_add_pre_norm_had128_actq2_bf16");
        k_post_add_pre_norm_had128_actq4 = rt->try_get_kernel(mod128, "mg_post_norm_add_pre_norm_had128_actq4_bf16");
        k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2 =
            rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2_bf16");
        k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4 =
            rt->try_get_kernel(mod128, "mg_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4_bf16");
        k_argmax_top64              = rt->get_kernel(mod128, "mg_argmax_top64_f32");
        k_top64_s1                  = rt->get_kernel(mod128, "mg_top64_s1_f32");
        k_top64_s1_strided          = rt->try_get_kernel(mod128, "mg_top64_s1_strided_f32");
        k_top64_s2                  = rt->get_kernel(mod128, "mg_top64_s2_f32");
        k_top64_s2_scaled           = rt->try_get_kernel(mod128, "mg_top64_s2_scaled_f32");
        k_top64_merge_pairs         = rt->try_get_kernel(mod128, "mg_top64_merge_pairs_f32");
        k_logit_scale_softcap_f32   = rt->get_kernel(mod128, "mg_logit_scale_softcap_f32");
        k_add_bf16                  = rt->get_kernel(mod128, "mg_add_bf16");
        k_copy_bf16                 = rt->get_kernel(mod128, "mg_copy_bf16");
        k_pack_taps                 = rt->get_kernel(mod128, "mg_pack_taps_bf16");
        k_qk_norm_rope_kv_meta_bf16      = rt->try_get_kernel(mod128, "mg_qk_norm_rope_kv_meta_bf16");
        k_qk_norm_rope_kv_qkvg_meta_bf16 = rt->try_get_kernel(mod128, "mg_qk_norm_rope_kv_qkvg_meta_bf16");
        k_qk_norm_kv_q4_meta             = rt->try_get_kernel(mod128, "mg_qk_norm_kv_q4_global_meta");
        k_qk_norm_kv_q4_qkvg_meta        = rt->try_get_kernel(mod128, "mg_qk_norm_kv_q4_global_qkvg_meta");
        k_kv_compact_bf16_all            = rt->try_get_kernel(mod128, "mg_kv_compact_bf16_all");
        k_kv_compact_q4_all              = rt->try_get_kernel(mod128, "mg_kv_compact_q4_all");
        k_kv_compact_bf16_all_meta       = rt->try_get_kernel(mod128, "mg_kv_compact_bf16_all_meta");
        k_kv_compact_q4_all_meta         = rt->try_get_kernel(mod128, "mg_kv_compact_q4_all_meta");
        k_pack_taps_indexed              = rt->try_get_kernel(mod128, "mg_pack_taps_indexed_bf16");
        k_pack_taps_indexed_meta         = rt->try_get_kernel(mod128, "mg_pack_taps_indexed_meta_bf16");
        k_df_qkv_norm_rope_split         = rt->try_get_kernel(mod128, "mg_dflash_qkv_norm_rope_split_bf16");
        k_df_qk_norm_rope_meta           = rt->try_get_kernel(mod128, "mg_dflash_qk_norm_rope_meta_bf16");
        k_df_ctx_kv_write_meta           = rt->try_get_kernel(mod128, "mg_dflash_ctx_kv_write_meta_bf16");
        for (ze_kernel_handle_t k : {k_kv_compact_bf16_all, k_kv_compact_q4_all,
                                     k_kv_compact_bf16_all_meta, k_kv_compact_q4_all_meta,
                                     k_tp2_ar_p2p_post_pre_norm, k_tp2_ar_p2p_i8_g32_post_pre_norm,
                                     k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum}) {
            if (k != nullptr) {
                ze_check(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                         "zeKernelSetIndirectAccess(muse_meta_p2p)");
            }
        }

        k_q4_gemm_xmx_bf16          = rt->get_kernel(mod256, "mg_q4_gemm_xmx_bf16");
        k_q4_gemm_xmx_f32           = rt->get_kernel(mod256, "mg_q4_gemm_xmx_f32");
        k_dp_gemm_i8                = rt->get_kernel(mod256, "mg_dp_gemm_sc_i8");
        k_dp_gemm_i8_sm             = rt->get_kernel(mod256, "mg_dp_gemm_sc_i8_sm");
        k_nvfp4_gemm_xmx_bf16       = rt->get_kernel(mod256, "mg_nvfp4_gemm_xmx_bf16");
        k_nvfp4_dp_gemm_bf16        = rt->get_kernel(mod256, "mg_nvfp4_dp_gemm_bf16");
        k_nvfp4_dp_gemm_bf16_sm     = rt->get_kernel(mod256, "mg_nvfp4_dp_gemm_bf16_sm");
        k_bf16_gemm_xmx_bf16        = rt->get_kernel(mod256, "mg_bf16_gemm_xmx_bf16");
        k_gqa_prefill_xmx           = rt->get_kernel(mod256, "mg_gqa_prefill_xmx_d128");
        k_gqa_prefill_xmx_r16       = rt->try_get_kernel(mod256, "mg_gqa_prefill_xmx_r16_d128");
        k_gqa_prefill_xmx_r16_bc32_fast = rt->try_get_kernel(mod256, "mg_gqa_prefill_xmx_r16_bc32_fast_d128");
        k_gqa_prefill_xmx_r64_h4_bc32   = rt->try_get_kernel(mod256, "mg_gqa_prefill_xmx_r64_h4_bc32_d128");
        k_gqa_splitkv_xmx           = rt->try_get_kernel(mod256, "mg_gqa_splitkv_xmx_d128");
        k_gqa_splitkv_batch_bf16_xmx = rt->try_get_kernel(mod256, "mg_gqa_splitkv_batch_bf16_xmx_d128");
        k_gqa_splitkv_xmx_meta      = rt->try_get_kernel(mod256, "mg_gqa_splitkv_xmx_meta_d128");
        k_gqa_splitkv_xmx_r16_meta  = rt->try_get_kernel(mod256, "mg_gqa_splitkv_xmx_r16_meta_d128");
        k_df_bidir_attn_xmx         = rt->try_get_kernel(mod256, "mg_dflash_bidir_attn_xmx_d128");
        k_df_bidir_attn_xmx_meta    = rt->try_get_kernel(mod256, "mg_dflash_bidir_attn_xmx_meta_d128");
        { const char* e = std::getenv("XE_MG_XMX_DRAFT_ATTN"); use_xmx_draft_attn = k_df_bidir_attn_xmx && !(e && e[0] == '0' && e[1] == 0); }
        { const char* e = std::getenv("XE_MG_XMX_VERIFY_ATTN"); use_xmx_verify_attn = k_gqa_splitkv_xmx && !(e && e[0] == '0' && e[1] == 0); }
        k_gqa_prefill_q4_xmx          = rt->get_kernel(mod256, "mg_gqa_prefill_q4_xmx_d128");
        k_gqa_prefill_q4_xmx_r16      = rt->try_get_kernel(mod256, "mg_gqa_prefill_q4_xmx_r16_d128");
        k_gqa_prefill_q4_xmx_r16_bc32 = rt->try_get_kernel(mod256, "mg_gqa_prefill_q4_xmx_r16_bc32_d128");
        k_gqa_splitkv_q4_xmx          = rt->try_get_kernel(mod256, "mg_gqa_splitkv_q4_xmx_d128");
        k_gqa_splitkv_q4_xmx_r16      = rt->try_get_kernel(mod256, "mg_gqa_splitkv_q4_xmx_r16_d128");
        k_gqa_splitkv_batch_q4_xmx    = rt->try_get_kernel(mod256, "mg_gqa_splitkv_batch_q4_xmx_d128");
        k_gqa_splitkv_q4_xmx_meta     = rt->try_get_kernel(mod256, "mg_gqa_splitkv_q4_xmx_meta_d128");
        k_gqa_splitkv_q4_xmx_r16_meta = rt->try_get_kernel(mod256, "mg_gqa_splitkv_q4_xmx_r16_meta_d128");
        { const char* e = std::getenv("XE_MG_XMX_VERIFY_ATTN");
          use_xmx_verify_attn_q4 = k_gqa_splitkv_q4_xmx && k_gqa_splitkv_q4_xmx_r16 && !(e && e[0] == '0' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_AR_ROT"); use_ar_exl3_rot = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_S2_GATE_ROT"); use_s2_gate_rot = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_BF16_R16"); use_bf16_r16_prefill = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_BF16_BC32_FAST"); use_bf16_bc32_fast_prefill = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_BF16_R64H4"); use_bf16_r64h4_prefill = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_NO_Q4_BC32"); use_q4_bc32_prefill = !(e && e[0] == '1' && e[1] == 0); }
        { const char* e = std::getenv("XE_MUSE_TP_PREFILL_AR");
          if (e && std::string(e) == "bf16") tp_bf16_prefill = true; }
        { const char* e = std::getenv("XE_MUSE_NO_BCS_AR"); use_bcs_ar = !(e && e[0] == '1' && e[1] == 0); }

        // Query SKU Xe-core count and L2 cache size for SKU-safe L2-strip sizing (B50..B70).
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        const bool have_props = zeDeviceGetProperties(rt->device_, &props) == ZE_RESULT_SUCCESS;
        if (have_props && props.numSlices > 0 && props.numSubslicesPerSlice > 0) {
            gpu_xe_cores = static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
        }
        size_t l2 = 0;
        uint32_t c_count = 0;
        if (zeDeviceGetCacheProperties(rt->device_, &c_count, nullptr) == ZE_RESULT_SUCCESS && c_count) {
            std::vector<ze_device_cache_properties_t> caches(c_count);
            for (auto& c : caches) c.stype = ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES;
            if (zeDeviceGetCacheProperties(rt->device_, &c_count, caches.data()) == ZE_RESULT_SUCCESS) {
                for (const auto& c : caches) l2 = std::max(l2, c.cacheSize);
            }
        }
        if (l2 > 0) {
            // Keep L2-strip budget within L2 capacity across all Battlemage SKUs (4..24 MiB L2).
            q4_l2_target_bytes = std::min(size_t(22) << 20, (l2 * size_t(11)) / size_t(12));
            q4_strip_min_bytes = std::min(size_t(12) << 20, std::max(size_t(2) << 20, l2 / size_t(2)));
            q4_strip_cap_bytes = std::min(kQ4StripBytes, std::max(q4_strip_min_bytes, (l2 * size_t(5)) / size_t(6)));
        } else if (have_props && props.deviceId == 0xE212) {
            q4_l2_target_bytes = size_t(3) << 20;
            q4_strip_min_bytes = size_t(2) << 20;
            q4_strip_cap_bytes = size_t(2) << 20;
        } else if (have_props && (props.deviceId == 0xE20B || props.deviceId == 0xE20C || props.deviceId == 0xE211)) {
            q4_l2_target_bytes = size_t(16) << 20;
            q4_strip_min_bytes = size_t(9) << 20;
            q4_strip_cap_bytes = size_t(14) << 20;
        }
        if (const char* em = std::getenv("XE_MG_XMX_M32_MAX")) {
            const int v = std::atoi(em);
            if (v >= 16 && v <= 128) xmx_m32_max = xmx_tiled_max = v;
        }
        if (const char* esk = std::getenv("XE_MG_XMX_SPLITK")) {
            xmx_splitk_override = (std::atoi(esk) != 0) ? 1 : 0;
        }
        no_bf16_lmhead_xmx = env_flag_on("XE_MUSE_NO_BF16_LMHEAD_XMX");
        if (!no_bf16_lmhead_xmx && mod_xe2 == nullptr) {
            try {
                mod_xe2 = rt->load_module(
                    opt.kernel_dir, "xe2_ops",
                    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
                k_lm_head_bf16_xmx_f32 = rt->get_kernel(mod_xe2, "lm_head_bf16_xmx_f32");
            } catch (...) {
                mod_xe2 = nullptr;
                k_lm_head_bf16_xmx_f32 = nullptr;
            }
        }
        if (xefitq) {
            xefitq->kernels.try_load(*rt, opt.kernel_dir);
            xefitq->kernels.require_loaded("MuseGlimmer");
            xefitq->load_muse_kernels(*rt);
        }
    }

    bool use_q4_xmx_splitk() const noexcept {
        if (xmx_splitk_override >= 0) return xmx_splitk_override != 0;
        // Single-slot decode/verify keeps sequential G-order m16/m32 kernels for 0-ULP ndiff=0 exactness
        // and avoids extra WG/SLM overhead on 20-Xe-core SKUs (e.g. Arc Pro B65 at DFlash K=7).
        // Multi-slot batches on >=24 Xe-core SKUs (e.g. Arc Pro B70) enable split-K for DRAM/L2 concurrency.
        return slots > 1 && gpu_xe_cores >= 24;
    }

    // Single-slot fractional_q4 projections use 16-row tiles (XE_MG_Q4_T16=0 keeps the row-major layout). Batched slots
    // stay row-major for their split-K kernels unless XE_MG_Q4_T16=1: the tiled kernels round the same for every row
    // count, so a greedy request gets the same text alone and next to others. The BF16-activation rollbacks and an
    // explicit split-K choice always stay row-major.
    bool use_q4_t16() const {
        const char* e = std::getenv("XE_MG_Q4_T16");
        const bool on = e && *e ? std::strcmp(e, "0") != 0 : slots == 1;
        return on && xmx_splitk_override <= 0 && !use_xmx_bf16 && !use_bf16_act &&
               k_q4_t16s_repack && k_q4_t16s_gemv_i8_bf16 && k_q4_t16s_xmx_m8x2_i8_bf16 &&
               k_q4_t16s_xmx_m16_i8_bf16 && k_q4_t16s_strip_dequant_i8;
    }

    // Rebuild the given projections as 16-row tiles after load. A tile keeps each 256-column group next to its scales and
    // offsets and fills the same allocation, so a bounded bounce buffer is enough and the weights take no extra VRAM.
    // The buffer is smaller than any projection on purpose: the driver hands a freed 32 MiB block to the next layer's 29 MiB
    // projection and loses the difference in every layer.
    void tile_q4_linears(std::initializer_list<MuseLinear*> lins) {
        if (!use_q4_t16()) return;
        constexpr size_t kBounce = size_t(8) << 20;
        void* bounce = nullptr;
        for (MuseLinear* lin : lins) {
            if (lin->fmt != MuseQuantFormat::FRACTIONAL_Q4 || !lin->w_dev || lin->q4_t16 ||
                lin->N % 32 != 0 || lin->K % 256 != 0) continue;
            if (!bounce) bounce = rt->alloc_device(kBounce, 64);
            if (!muse_q4_tile_in_place(*rt, k_q4_t16s_repack, lin->w_dev, lin->N, lin->K, bounce, kBounce)) continue;
            lin->w_bytes = muse_q4_tiled_bytes(lin->N, lin->K);
            lin->sc_dev = lin->off_dev = nullptr;
            lin->sc_bytes = lin->off_bytes = 0;
            lin->q4_t16 = true;
        }
        if (!bounce) return;
        rt->sync();
        rt->free_device(bounce, kBounce);
    }

    void load_exl3_kernels() {
        if (exl3_ready) return;
        mod_exl3     = rt->load_module(opt.kernel_dir, "qwen4_exl3",
                                       "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        mod_exl3_128 = rt->load_module(opt.kernel_dir, "qwen4_exl3_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DEXL3_DECODE128_ONLY");
        k_exl3_in_f16 = rt->get_kernel(mod_exl3_128, "exl3_input_had128_bf16");
        k_exl3_in_i8  = rt->get_kernel(mod_exl3_128, "exl3_input_had128_actq_g128");
        k_exl3_dense_dec[0] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b4");
        k_exl3_dense_dec[1] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b5");
        k_exl3_dense_dec[2] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b6");
        k_exl3_dense_dec[3] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b7");
        k_exl3_dense_dec[4] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b8");
        k_exl3_dense_dec[5] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b10");
        k_exl3_dense_dec[6] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b12");
        k_exl3_dense_dec[7] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b14");
        k_exl3_dense_dec[8] = rt->get_kernel(mod_exl3_128, "exl3_mul1_dense_dec_b16");
        k_exl3_lmhead_dec[4] = rt->get_kernel(mod_exl3_128, "exl3_mul1_lmhead_dec_b8");
        k_exl3_lmhead_dec[5] = rt->get_kernel(mod_exl3_128, "exl3_mul1_lmhead_dec_b10");
        k_exl3_lmhead_dec[6] = rt->get_kernel(mod_exl3_128, "exl3_mul1_lmhead_dec_b12");
        k_exl3_lmhead_dec[8] = rt->get_kernel(mod_exl3_128, "exl3_mul1_lmhead_dec_b16");
        k_exl3_dense_pre_f16[0] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b4");
        k_exl3_dense_pre_f16[1] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b5");
        k_exl3_dense_pre_f16[2] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b6");
        k_exl3_dense_pre_f16[3] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b7");
        k_exl3_dense_pre_f16[4] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b8");
        k_exl3_dense_pre_f16[5] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b10");
        k_exl3_dense_pre_f16[6] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b12");
        k_exl3_dense_pre_f16[7] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b14");
        k_exl3_dense_pre_f16[8] = rt->get_kernel(mod_exl3, "exl3_mul1_dense_pre_f16_b16");
        exl3_sk = exl3_dec_sk_load(*rt, mod_exl3_128);
        exl3_dp_enabled = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
        if (const char* pd = std::getenv("XE_EXL3_PREFILL_DTYPE")) {
            exl3_prefill_dtype = parse_exl3_prefill_dtype(pd);
        }
        if (exl3_dp_enabled) {
            exl3_dp = exl3_dp_load_kernels(*rt, opt.kernel_dir, /*want_int8=*/true, k_exl3_in_f16, k_exl3_in_i8);
            exl3_dp_attach_decode128_prep(*rt, exl3_dp, mod_exl3_128);
        }
        exl3_ready = true;
    }

    void init_tok_ring() {
        if (slots <= 1 || h_tok_ring != nullptr) return;
        const int stride = std::max(kMaxVerify, prefill_chunk_cap);
        h_tok_ring = static_cast<int*>(rt->alloc_host((size_t)kTokRingSlots * (size_t)stride * sizeof(int32_t)));
        h_tok_ring_stride = stride;
        ze_event_pool_desc_t epd{};
        epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        epd.count = kTokRingSlots;
        ze_check(zeEventPoolCreate(rt->context_, &epd, 1, &rt->device_, &tok_ring_pool), "EventPoolCreate(mg_tok_ring)");
        ze_event_desc_t ed{};
        ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
        for (int i = 0; i < kTokRingSlots; ++i) {
            ed.index = (uint32_t)i;
            ze_check(zeEventCreate(tok_ring_pool, &ed, &tok_ring_ev[i]), "EventCreate(mg_tok_ring)");
            tok_ring_armed[i] = false;
        }
        tok_ring_next = 0;
    }

    void destroy_tok_ring() noexcept {
        for (int i = 0; i < kTokRingSlots; ++i) {
            if (tok_ring_ev[i]) { zeEventDestroy(tok_ring_ev[i]); tok_ring_ev[i] = nullptr; }
            tok_ring_armed[i] = false;
        }
        if (tok_ring_pool) { zeEventPoolDestroy(tok_ring_pool); tok_ring_pool = nullptr; }
        if (h_tok_ring && rt) { rt->free_host(h_tok_ring); h_tok_ring = nullptr; }
        h_tok_ring_stride = 0;
    }

    void clear_recorded_graphs() noexcept {
        if (!rt) {
            fwd_graphs.clear();
            df_propose_graphs.clear();
            post_verify_graphs.clear();
            return;
        }
        try { rt->drain_deferred(); } catch (...) {}
        post_meta_seq = 0;
        for (auto& kv : fwd_graphs) {
            if (kv.second) { try { rt->destroy_recorded(kv.second); } catch (...) {} }
        }
        fwd_graphs.clear();
        for (auto& kv : df_propose_graphs) {
            if (kv.second) { try { rt->destroy_recorded(kv.second); } catch (...) {} }
        }
        df_propose_graphs.clear();
        for (auto& kv : post_verify_graphs) {
            if (kv.second) { try { rt->destroy_recorded(kv.second); } catch (...) {} }
        }
        post_verify_graphs.clear();
    }

    void* get_or_create_rope_inv_freq(float theta, int HD) {
        if (theta <= 0.0f) theta = 10000.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &theta, sizeof(bits));
        for (const auto& kv : rope_inv_freq_cache) {
            if (kv.first == bits) return kv.second;
        }
        const int half_d = std::max(1, HD / 2);
        void* dev = rt->alloc_device((size_t)half_d * sizeof(float));
        if (k_rope_inv_freq) {
            // Match on-the-fly RoPE in the non-meta kernels, including mixed-slot batches.
            rt->launch(k_rope_inv_freq, ceil_div_u32(half_d, 64), 1, 1, 64, 1, 1, dev, theta, HD);
            rt->sync();
        } else {
            // Backwards compatibility with kernel packs predating mg_rope_inv_freq.
            std::vector<float> inv((size_t)half_d);
            for (int i = 0; i < half_d; ++i)
                inv[(size_t)i] = std::pow(theta, -2.0f * (float)i / (float)HD);
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(dev, inv.data(), (size_t)half_d * sizeof(float));
            rt->sync();
        }
        rope_inv_freq_cache.emplace_back(bits, dev);
        return dev;
    }

    void init_meta_and_compact_tables() {
        if (!h_step_meta) {
            h_step_meta = static_cast<MuseStepMeta*>(rt->alloc_host(sizeof(MuseStepMeta)));
            *h_step_meta = MuseStepMeta{};
            d_step_meta = rt->alloc_device(sizeof(MuseStepMeta));
            h_graph_tok_ids = static_cast<int32_t*>(rt->alloc_host((size_t)kMaxBatchRows * sizeof(int32_t)));
            h_df_meta = static_cast<int32_t*>(rt->alloc_host(4ULL * sizeof(int32_t)));
            d_df_meta = rt->alloc_device(4ULL * sizeof(int32_t));
            h_compact_path = static_cast<int32_t*>(rt->alloc_host((size_t)kMaxVerify * sizeof(int32_t)));
            std::memset(h_compact_path, 0, (size_t)kMaxVerify * sizeof(int32_t));
            d_compact_path = rt->alloc_device((size_t)kMaxVerify * sizeof(int32_t));
            h_post_meta = static_cast<MusePostMeta*>(rt->alloc_host(sizeof(MusePostMeta)));
            *h_post_meta = MusePostMeta{};
            d_post_meta = rt->alloc_device(sizeof(MusePostMeta));
        }
        // Precompute RoPE inverse frequencies for every target layer theta & DFlash-2 theta.
        (void)get_or_create_rope_inv_freq(10000.0f, cfg.head_dim);
        for (const auto& lw : layers) {
            if (lw.use_rope) (void)get_or_create_rope_inv_freq(lw.rope_theta, cfg.head_dim);
        }
        if (df.loaded) {
            d_df_rope_inv_freq = get_or_create_rope_inv_freq((float)df.cfg.rope_theta, df.cfg.head_dim);
        }
        // Build persistent per-slot multi-layer KV pointer tables for 1-launch tree KV compaction (non-ZC).
        if (!zc) {
            std::vector<uint64_t> bf_k, bf_v;
            std::vector<int32_t> bf_rc;
            std::vector<uint64_t> q4_k, q4_ks, q4_ko, q4_v, q4_vs, q4_vo;
            n_compact_bf16 = 0;
            n_compact_q4 = 0;
            for (const auto& lw : layers) {
                if (lw.kv_q4) ++n_compact_q4;
                else if (lw.k_cache && lw.v_cache) {
                    ++n_compact_bf16;
                    bf_rc.push_back(lw.ring_cap);
                }
            }
            bf_k.reserve((size_t)slots * (size_t)n_compact_bf16);
            bf_v.reserve((size_t)slots * (size_t)n_compact_bf16);
            q4_k.reserve((size_t)slots * (size_t)n_compact_q4);
            q4_ks.reserve((size_t)slots * (size_t)n_compact_q4);
            q4_ko.reserve((size_t)slots * (size_t)n_compact_q4);
            q4_v.reserve((size_t)slots * (size_t)n_compact_q4);
            q4_vs.reserve((size_t)slots * (size_t)n_compact_q4);
            q4_vo.reserve((size_t)slots * (size_t)n_compact_q4);
            for (int s = 0; s < slots; ++s) {
                for (const auto& lw : layers) {
                    if (lw.kv_q4) {
                        const size_t kv_off_b = (size_t)s * lw.kv_slot_elems;
                        const size_t sc_off_b = (size_t)s * lw.sc_slot_elems * sizeof(uint16_t);
                        q4_k.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.k_cache) + kv_off_b));
                        q4_ks.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.k_sc) + sc_off_b));
                        q4_ko.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.k_off) + sc_off_b));
                        q4_v.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.v_cache) + kv_off_b));
                        q4_vs.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.v_sc) + sc_off_b));
                        q4_vo.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.v_off) + sc_off_b));
                    } else if (lw.k_cache && lw.v_cache) {
                        const size_t kv_off_b = (size_t)s * lw.kv_slot_elems * sizeof(uint16_t);
                        bf_k.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.k_cache) + kv_off_b));
                        bf_v.push_back(reinterpret_cast<uint64_t>(static_cast<uint8_t*>(lw.v_cache) + kv_off_b));
                    }
                }
            }
            L0Runtime::DmaUnwindGuard guard(*rt);
            if (n_compact_bf16 > 0) {
                const size_t pb = (size_t)slots * (size_t)n_compact_bf16 * sizeof(uint64_t);
                const size_t rb = (size_t)n_compact_bf16 * sizeof(int32_t);
                d_ck_bf16_ptrs = rt->alloc_device(pb);
                d_cv_bf16_ptrs = rt->alloc_device(pb);
                d_ck_bf16_rc   = rt->alloc_device(rb);
                rt->h2d(d_ck_bf16_ptrs, bf_k.data(), pb); // h2d-batch-synced
                rt->h2d(d_cv_bf16_ptrs, bf_v.data(), pb); // h2d-batch-synced
                rt->h2d(d_ck_bf16_rc,   bf_rc.data(), rb); // h2d-batch-synced
            }
            if (n_compact_q4 > 0) {
                const size_t pb = (size_t)slots * (size_t)n_compact_q4 * sizeof(uint64_t);
                d_ck_q4_k    = rt->alloc_device(pb);
                d_ck_q4_ksc  = rt->alloc_device(pb);
                d_ck_q4_koff = rt->alloc_device(pb);
                d_ck_q4_v    = rt->alloc_device(pb);
                d_ck_q4_vsc  = rt->alloc_device(pb);
                d_ck_q4_voff = rt->alloc_device(pb);
                rt->h2d(d_ck_q4_k,    q4_k.data(),  pb); // h2d-batch-synced
                rt->h2d(d_ck_q4_ksc,  q4_ks.data(), pb); // h2d-batch-synced
                rt->h2d(d_ck_q4_koff, q4_ko.data(), pb); // h2d-batch-synced
                rt->h2d(d_ck_q4_v,    q4_v.data(),  pb); // h2d-batch-synced
                rt->h2d(d_ck_q4_vsc,  q4_vs.data(), pb); // h2d-batch-synced
                rt->h2d(d_ck_q4_voff, q4_vo.data(), pb); // h2d-batch-synced
            }
            if (n_compact_bf16 > 0 || n_compact_q4 > 0) rt->sync();
        }
    }

    static void* slot_ptr_table(void* base, int slot, int n_layers) noexcept {
        return static_cast<uint64_t*>(base) + (size_t)slot * (size_t)n_layers;
    }

    void drain_post_async() {
        if (post_meta_seq != 0) {
            rt->drain_deferred();
            post_meta_seq = 0;
        }
    }

    void destroy_extra_buffers() noexcept {
        clear_recorded_graphs();
        if (!rt) return;
        df.w4_head.destroy(rt);
        auto rel_h = [&](auto*& p) { if (p) { try { rt->free_host(p); } catch (...) {} p = nullptr; } };
        auto rel_d = [&](void*& p, size_t b) { if (p) { try { rt->free_device(p, b); } catch (...) {} p = nullptr; } };
        rel_h(h_step_meta);
        rel_d(d_step_meta, sizeof(MuseStepMeta));
        rel_h(h_graph_tok_ids);
        rel_h(h_df_meta);
        rel_d(d_df_meta, 4ULL * sizeof(int32_t));
        rel_h(h_compact_path);
        rel_d(d_compact_path, (size_t)kMaxVerify * sizeof(int32_t));
        rel_h(h_post_meta);
        rel_d(d_post_meta, sizeof(MusePostMeta));
        const size_t rf_b = (size_t)std::max(1, cfg.head_dim / 2) * sizeof(float);
        for (auto& kv : rope_inv_freq_cache) rel_d(kv.second, rf_b);
        rope_inv_freq_cache.clear();
        d_df_rope_inv_freq = nullptr;
        if (n_compact_bf16 > 0) {
            const size_t pb = (size_t)slots * (size_t)n_compact_bf16 * sizeof(uint64_t);
            const size_t rb = (size_t)n_compact_bf16 * sizeof(int32_t);
            rel_d(d_ck_bf16_ptrs, pb);
            rel_d(d_cv_bf16_ptrs, pb);
            rel_d(d_ck_bf16_rc,   rb);
            n_compact_bf16 = 0;
        }
        if (n_compact_q4 > 0) {
            const size_t pb = (size_t)slots * (size_t)n_compact_q4 * sizeof(uint64_t);
            rel_d(d_ck_q4_k, pb); rel_d(d_ck_q4_ksc, pb); rel_d(d_ck_q4_koff, pb);
            rel_d(d_ck_q4_v, pb); rel_d(d_ck_q4_vsc, pb); rel_d(d_ck_q4_voff, pb);
            n_compact_q4 = 0;
        }
        rel_d(link_inbox_dev[0], link_inbox_bytes);
        rel_d(link_inbox_dev[1], link_inbox_bytes);
        link_inbox_bytes = 0;
        xefitq.reset();
    }

    void ensure_exl3_a_f16(size_t need) {
        if (need <= exl3_a_f16_bytes) return;
        if (d_exl3_a_f16) {
            rt->sync();
            clear_recorded_graphs();
            rt->free_device(d_exl3_a_f16, exl3_a_f16_bytes);
            d_exl3_a_f16 = exl3_dp_scratch.a_f16 = nullptr;
            exl3_a_f16_bytes = 0;
        }
        d_exl3_a_f16 = rt->alloc_device(need);
        exl3_a_f16_bytes = need;
        exl3_dp_scratch.a_f16 = d_exl3_a_f16;
    }

    void alloc_scratch_rows(int cap, int max_k, bool fused_qkvg, size_t xi8_bytes) {
        const int D = cfg.hidden_size;
        const int Q = hq_local * cfg.head_dim;
        const int KV = hkv_local * cfg.head_dim;
        const int I = inter_local;
        d_tok_ids = rt->alloc_device((size_t)cap * sizeof(int32_t));
        const int need_tok_cap = std::max(opt.max_seq_len, cap);
        if (!h_tok_ids || h_tok_ids_cap < need_tok_cap) {
            if (h_tok_ids) rt->free_host(h_tok_ids);
            h_tok_ids = static_cast<int*>(rt->alloc_host((size_t)need_tok_cap * sizeof(int32_t)));
            h_tok_ids_cap = need_tok_cap;
        }
        d_res     = rt->alloc_device((size_t)cap * (size_t)D * sizeof(uint16_t));
        d_h       = rt->alloc_device((size_t)cap * (size_t)D * sizeof(uint16_t));
        d_q       = rt->alloc_device((size_t)cap * (size_t)Q * sizeof(uint16_t));
        d_k       = rt->alloc_device((size_t)cap * (size_t)KV * sizeof(uint16_t));
        d_v       = rt->alloc_device((size_t)cap * (size_t)KV * sizeof(uint16_t));
        d_gate    = rt->alloc_device((size_t)cap * (size_t)Q * sizeof(uint16_t));
        if (fused_qkvg) d_qkvg = rt->alloc_device((size_t)cap * (size_t)(2 * Q + 2 * KV) * sizeof(uint16_t));
        d_attn_o  = rt->alloc_device((size_t)cap * (size_t)Q * sizeof(uint16_t));
        d_sub_out = rt->alloc_device((size_t)cap * (size_t)D * sizeof(uint16_t));
        d_mlp_g   = rt->alloc_device((size_t)cap * (size_t)(2 * I) * sizeof(uint16_t));
        d_mlp_u   = static_cast<uint8_t*>(d_mlp_g) + (size_t)cap * (size_t)I * sizeof(uint16_t);
        d_mlp_act = rt->alloc_device((size_t)cap * (size_t)I * sizeof(uint16_t));
        d_xi8     = rt->alloc_device(xi8_bytes);
        d_xsc     = rt->alloc_device((size_t)cap * sizeof(uint16_t));
        d_xgsum   = rt->alloc_device((size_t)cap * (size_t)(max_k / 256 + 1) * sizeof(float));
        // An EXL3 or XeFITQ target without a Q4 drafter has no INT4 projection.
        const bool target_no_q4 = (cfg.quant_format == MuseQuantFormat::EXL3_MUL1) || (xefitq != nullptr);
        if (!d_q4_strip && (!target_no_q4 ||
                            (df.loaded && df.cfg.quant_format != MuseQuantFormat::EXL3_MUL1))) {
            d_q4_strip = rt->alloc_device(muse_q4_strip_buffer_bytes(q4_strip_cap_bytes), 64);
        }
        if (xefitq) {
            const int xe_dim = std::max({D, I, Q});
            xefitq->scratch.ensure(*rt, cap, xe_dim, xe_dim, xefitq->kernels.xe_cores);
        }
        if (!d_skv_m) {
            skv_cap_rows = (slots > 1) ? std::max({kMaxVerify, slots, 32}) : kMaxVerify;
            const size_t skv_n = (size_t)skv_cap_rows * (size_t)hq_local * (size_t)kMaxSkvSplits;
            d_skv_m = rt->alloc_device(skv_n * sizeof(float));
            d_skv_l = rt->alloc_device(skv_n * sizeof(float));
            d_skv_o = rt->alloc_device(skv_n * 128ULL * sizeof(float));
        }
        if (exl3_ready) {
            // INT8 strips never touch the FP16 input, so it only has to hold the chunks below their minimum row count.
            // A part that does need more rows in FP16 grows it (ensure_exl3_a_f16).
            const int rows_f16 = exl3_dp_enabled ? std::min(cap, exl3_dp_min_rows_i8(exl3_dp.cores)) : cap;
            const size_t quad_need = 4ULL * (size_t)std::max(64, kMaxVerify) * (size_t)D * sizeof(uint16_t);
            ensure_exl3_a_f16(std::max((size_t)rows_f16 * (size_t)max_k * sizeof(uint16_t), quad_need));
            if (exl3_dp_enabled) {
                if (!exl3_dp_scratch.strip) exl3_dp_scratch.strip = rt->alloc_device(exl3_dp_scratch_bytes(), 64);
                exl3_dp_scratch.a_f16 = d_exl3_a_f16;
                exl3_dp_scratch.a_i8  = d_xi8;
                exl3_dp_scratch.sx    = rt->alloc_device((size_t)(max_k / 128 + 1) * (size_t)cap * sizeof(float));
                exl3_dp_scratch.xhat  = rt->alloc_device(4ULL * (size_t)cap * sizeof(float));
            }
        }
        if (df.loaded && cap > df.max_tap_rows) {
            const size_t old = (size_t)df.max_tap_rows;
            df.max_tap_rows = cap;
            for (int t = 0; t < n_taps; ++t) {
                if (df.d_taps[t]) rt->free_device(df.d_taps[t], old * (size_t)D * sizeof(uint16_t));
                df.d_taps[t] = nullptr;
            }
            for (int t = 0; t < n_taps; ++t) df.d_taps[t] = rt->alloc_device((size_t)cap * (size_t)D * sizeof(uint16_t));
        }
    }

    // `headroom`: bytes that must still fit after the allocation, otherwise it fails like one that is too large.
    void ensure_scratch(int M, size_t headroom = 0) {
        if (M <= scratch_rows) return;
        const int cap = slots > 1 ? std::max(M, prefill_chunk_cap) : std::max(M, std::min(prefill_chunk_cap, std::max(64, M)));
        const int D = cfg.hidden_size;
        const int Q = hq_local * cfg.head_dim;
        const int KV = hkv_local * cfg.head_dim;
        const int I = inter_local;
        const int max_k = std::max({D, I, Q, df.loaded ? (int)df.cfg.target_layer_ids.size() * D : D});
        // The drafter's 5 x D wide fc input arrives in chunks of kMaxCtxChunk rows, not in whole prefill chunks.
        // 2 * D holds 4 contiguous [M, D/2] INT4 quad-prep views (Q, Gate, K, V) on both 1x/PP2 and TP=2.
        const int target_k = std::max({2 * D, I, Q});
        const auto xi8_bytes = [&](size_t rows) {
            return std::max(rows * (size_t)target_k, std::min(rows, (size_t)MuseDFlashRuntime::kMaxCtxChunk) * (size_t)max_k);
        };
        const bool fused_qkvg = std::any_of(layers.begin(), layers.end(), [](const auto& l) { return l.fused_qkvg; });
        const auto release = [&](size_t old) {
            auto rel = [&](void*& p, size_t b) {
                if (p) { rt->free_device(p, b); p = nullptr; }
            };
            rel(d_tok_ids, old * sizeof(int32_t));
            rel(d_res,     old * (size_t)D * sizeof(uint16_t));
            rel(d_h,       old * (size_t)D * sizeof(uint16_t));
            rel(d_q,       old * (size_t)Q * sizeof(uint16_t));
            rel(d_k,       old * (size_t)KV * sizeof(uint16_t));
            rel(d_v,       old * (size_t)KV * sizeof(uint16_t));
            rel(d_gate,    old * (size_t)Q * sizeof(uint16_t));
            rel(d_qkvg,    old * (size_t)(2 * Q + 2 * KV) * sizeof(uint16_t));
            rel(d_attn_o,  old * (size_t)Q * sizeof(uint16_t));
            rel(d_sub_out, old * (size_t)D * sizeof(uint16_t));
            rel(d_mlp_g,   old * (size_t)(2 * I) * sizeof(uint16_t));
            d_mlp_u = nullptr;
            rel(d_mlp_act, old * (size_t)I * sizeof(uint16_t));
            rel(d_xi8,     xi8_bytes(old));
            rel(d_xsc,     old * sizeof(uint16_t));
            rel(d_xgsum,   old * (size_t)(max_k / 256 + 1) * sizeof(float));
            if (exl3_ready && exl3_dp_enabled) {
                rel(exl3_dp_scratch.sx,   (size_t)(max_k / 128 + 1) * old * sizeof(float));
                rel(exl3_dp_scratch.xhat, 4ULL * old * sizeof(float));
            }
            for (void*& p : df.d_taps) rel(p, (size_t)df.max_tap_rows * (size_t)D * sizeof(uint16_t));
            df.max_tap_rows = 0;
            scratch_rows = 0;
        };
        if (scratch_rows > 0) {
            // Re-alloc larger scratch if a batch exceeds the initial 256-row decode/verify allocation.
            rt->sync();
            clear_recorded_graphs();
            release((size_t)scratch_rows);
        }
        try {
            alloc_scratch_rows(cap, max_k, fused_qkvg, xi8_bytes((size_t)cap));
            if (headroom > 0) rt->check_vram_budget(headroom, "prefill scratch headroom");
        } catch (...) { // out of VRAM: leave no half-sized set behind, so that a smaller request still runs
            release((size_t)cap);
            throw;
        }
        scratch_rows = cap;
    }

    // Before the first long prompt: keep 8192-row chunks only if their scratch fits next to the KV cache.
    int settle_prefill_chunk() {
        if (prefill_chunk_settled || slots > 1) return prefill_chunk_cap;
        const int want = prefill_chunk_cap;
        prefill_chunk_cap = muse_settle_prefill_chunk(want, [&](int rows) {
            try {
                ensure_scratch(rows, kMusePrefillChunkHeadroomBytes);
                return true;
            } catch (const VramBudgetError&) {
                return false;
            }
        });
        prefill_chunk_settled = true;
        if (prefill_chunk_cap != want)
            std::fprintf(stderr, "[muse_glimmer] prefill chunk %d -> %d rows: the larger scratch does not fit next to the KV cache\n",
                         want, prefill_chunk_cap);
        return prefill_chunk_cap;
    }

    void ensure_batch_scratch(int need_rows) {
        if (need_rows > batch_meta_cap) {
            rt->sync();
            clear_recorded_graphs();
            const int cap = std::max(need_rows, std::max(64, batch_meta_cap * 2));
            if (d_slot_ids)    rt->free_device(d_slot_ids,    (size_t)batch_meta_cap * sizeof(int32_t));
            if (d_pos_ids)     rt->free_device(d_pos_ids,     (size_t)batch_meta_cap * sizeof(int32_t));
            if (d_attn_blocks) rt->free_device(d_attn_blocks, (size_t)batch_meta_cap * 4ULL * sizeof(int32_t));
            if (h_slot_ids)    rt->free_host(h_slot_ids);
            if (h_pos_ids)     rt->free_host(h_pos_ids);
            if (h_attn_blocks) rt->free_host(h_attn_blocks);
            d_slot_ids    = rt->alloc_device((size_t)cap * sizeof(int32_t));
            d_pos_ids     = rt->alloc_device((size_t)cap * sizeof(int32_t));
            d_attn_blocks = rt->alloc_device((size_t)cap * 4ULL * sizeof(int32_t));
            h_slot_ids    = static_cast<int*>(rt->alloc_host((size_t)cap * sizeof(int32_t)));
            h_pos_ids     = static_cast<int*>(rt->alloc_host((size_t)cap * sizeof(int32_t)));
            h_attn_blocks = static_cast<int*>(rt->alloc_host((size_t)cap * 4ULL * sizeof(int32_t)));
            batch_meta_cap = cap;
        }
        if (need_rows > skv_cap_rows) {
            rt->sync();
            clear_recorded_graphs();
            const size_t old_n = (size_t)skv_cap_rows * (size_t)hq_local * (size_t)kMaxSkvSplits;
            if (d_skv_m) rt->free_device(d_skv_m, old_n * sizeof(float));
            if (d_skv_l) rt->free_device(d_skv_l, old_n * sizeof(float));
            if (d_skv_o) rt->free_device(d_skv_o, old_n * 128ULL * sizeof(float));
            const int cap = std::max(need_rows, std::max(32, skv_cap_rows * 2));
            const size_t skv_n = (size_t)cap * (size_t)hq_local * (size_t)kMaxSkvSplits;
            d_skv_m = rt->alloc_device(skv_n * sizeof(float));
            d_skv_l = rt->alloc_device(skv_n * sizeof(float));
            d_skv_o = rt->alloc_device(skv_n * 128ULL * sizeof(float));
            skv_cap_rows = cap;
        }
        if (le == cfg.num_hidden_layers && need_rows > head_cap) {
            rt->sync();
            alloc_last_stage_head_scratch(need_rows);
        }
    }

    void alloc_last_stage_head_scratch(int need_rows = 0) {
        const int target = std::max({need_rows, kMaxVerify, (slots > 1) ? slots : kMaxVerify});
        if (target <= head_cap && d_logits != nullptr) return;
        if (d_logits) {
            clear_recorded_graphs();
            rt->free_device(d_logits, (size_t)head_cap * (size_t)v_local * sizeof(float));
            if (d_logits_exl3_pad) {
                rt->free_device(d_logits_exl3_pad, (size_t)head_cap * (size_t)lm_head.exl3_parts[0].N * sizeof(float));
                d_logits_exl3_pad = nullptr;
            }
            rt->free_device(d_top64_part_ids,  (size_t)head_cap * (size_t)kTop64Parts * 64ULL * sizeof(int32_t));
            rt->free_device(d_top64_part_vals, (size_t)head_cap * (size_t)kTop64Parts * 64ULL * sizeof(float));
            rt->free_device(d_top64_ids,       (size_t)head_cap * 64ULL * sizeof(int32_t));
            rt->free_device(d_top64_vals,      (size_t)head_cap * 64ULL * sizeof(float));
            rt->free_host(h_top64_ids);
            rt->free_host(h_top64_vals);
        }
        head_cap          = target;
        d_logits          = rt->alloc_device((size_t)head_cap * (size_t)v_local * sizeof(float));
        if (lm_head.fmt == MuseQuantFormat::EXL3_MUL1 && !lm_head.exl3_parts.empty() &&
            lm_head.exl3_parts[0].N > v_local) {
            d_logits_exl3_pad = rt->alloc_device((size_t)head_cap * (size_t)lm_head.exl3_parts[0].N * sizeof(float));
        }
        d_top64_part_ids  = rt->alloc_device((size_t)head_cap * (size_t)kTop64Parts * 64ULL * sizeof(int32_t));
        d_top64_part_vals = rt->alloc_device((size_t)head_cap * (size_t)kTop64Parts * 64ULL * sizeof(float));
        d_top64_ids       = rt->alloc_device((size_t)head_cap * 64ULL * sizeof(int32_t));
        d_top64_vals      = rt->alloc_device((size_t)head_cap * 64ULL * sizeof(float));
        h_top64_ids       = static_cast<int*>(rt->alloc_host((size_t)head_cap * 64ULL * sizeof(int32_t)));
        h_top64_vals      = static_cast<float*>(rt->alloc_host((size_t)head_cap * 64ULL * sizeof(float)));
    }

    static size_t tp2_i8_g128_pack_bytes(int nr, int H) noexcept {
        return core::tp_int8_g128_fp16_slice_bytes(nr, H);
    }

    void init_tp2_buffers() {
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr) return;
        if (opt.tp_peer->p2p && !rt->has_copy_engine()) rt->init_copy_engine(16);
        if (rt->has_copy_engine()) (void)rt->init_copy_gpu_events(16);  // TpBcsSliceOverlap's device-only hand-off bank
        tp_max_rows = std::max(kMaxVerify, prefill_chunk_cap);
        tp_slot_bytes = (size_t)tp_max_rows * (size_t)cfg.hidden_size * sizeof(uint16_t);
        // Per-epoch-slot size: the bf16 payload (tp_slot_bytes = rows * H * 2) is
        // the binding wire format. The INT8 BCS pack is align16(rows*H) int8 bytes
        // + rows*4 per-row float scales (6660 * rows for H = 6656, ~half of
        // tp_slot_bytes), so max(tp_slot_bytes, pack_b_full) == tp_slot_bytes for
        // every row count. The 64 KiB round-up is pure CCS tail headroom
        // (intel-xpu gotchas: exact-sized dynamic buffers trigger intermittent
        // `EngineClass: 5 ccs` page faults when the write length lands within
        // ~a page of a GPU page boundary). It is NOT a no-op: the default caps
        // (2048/4096) happen to be exact 64 KiB multiples, but
        // XE_MG_PREFILL_CHUNK accepts any 64..4096, and a non-multiple cap
        // (e.g. 1000 rows -> 13,312,000 bytes) would otherwise leave the slot
        // tail unpadded. The fail-closed check in tp2_allreduce_inplace guards
        // any future format that outgrows the slot.
        const size_t pack_b_g128 = core::tp_int8_g128_fp16_slice_bytes(tp_max_rows, cfg.hidden_size) + 512ULL;
        const size_t pack_b_full = core::tp_int8_row_f32_slice_bytes(tp_max_rows, cfg.hidden_size);
        const size_t pack_b_max = std::max(pack_b_full, pack_b_g128);
        tp_epoch_bytes = ((std::max(tp_slot_bytes, pack_b_max) + (64ULL << 10) - 1) & ~((64ULL << 10) - 1));
        void* recv_slab = rt->alloc_device_peer(2 * tp_epoch_bytes, 4096);
        tp_recv_dev[0] = recv_slab;
        tp_recv_dev[1] = static_cast<uint8_t*>(recv_slab) + tp_epoch_bytes;
        // MUSE_TP2_BATCH FIX: host slabs are allocated unconditionally. Under P2P the
        // drafter top-64 shard exchange in dflash_propose_shard publishes rank 1's shard
        // into rank 0's rank_host[0] slab; when this was null under P2P the exchange was
        // a silent no-op and the selector only ever saw rank 0's half-vocab top-64
        // (half-blind drafts). Cost is host RAM only; the P2P allreduce fast path is
        // unaffected (tp_host_buf is only used by the non-P2P relay).
        // Stride is tp_epoch_bytes (not tp_slot_bytes) so tp_host_buf[1] matches
        // tp_peer_host[1] and the device recv slab (see #439).
        void* host_slab = rt->alloc_host(2 * tp_epoch_bytes);
        tp_host_buf[0] = host_slab;
        tp_host_buf[1] = static_cast<uint8_t*>(host_slab) + tp_epoch_bytes;
        if (opt.tp_peer->p2p) {
            tp_pack_local_bytes = pack_b_max;
            tp_pack_local_dev = rt->alloc_device_peer(pack_b_max, 4096);
            tp_flags_dev      = rt->alloc_device_peer(64, 64);
            tp_sync_dev       = rt->alloc_device_peer(256, 64);
            tp_peer_bufs_dev  = rt->alloc_device_peer(2 * sizeof(uint64_t), 64);
            tp_peer_flags_dev = rt->alloc_device_peer(2 * sizeof(uint64_t), 64);
            rt->memset_zero(tp_flags_dev, 64);
            rt->memset_zero(tp_sync_dev, 256);
        }
        opt.tp_peer->publish_rank(opt.tp_rank, recv_slab, tp_flags_dev, host_slab,
                                  2 * tp_epoch_bytes, tp_max_rows,
                                  (size_t)tp_max_rows * (size_t)cfg.hidden_size, opt.tp_size);
    }

    void link_tp_peers() {
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr) return;
        const int peer = 1 - opt.tp_rank;
        if (opt.tp_peer->p2p) {
            void* pr = opt.tp_peer->rank_recv[peer];
            tp_peer_recv[0] = pr;
            tp_peer_recv[1] = static_cast<uint8_t*>(pr) + tp_epoch_bytes;
            const uint64_t bufs[2] = {
                reinterpret_cast<uint64_t>(opt.tp_peer->rank_recv[0]),
                reinterpret_cast<uint64_t>(opt.tp_peer->rank_recv[1])
            };
            const uint64_t flags[2] = {
                reinterpret_cast<uint64_t>(opt.tp_peer->rank_flags[0]),
                reinterpret_cast<uint64_t>(opt.tp_peer->rank_flags[1])
            };
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(tp_peer_bufs_dev, bufs, sizeof(bufs)); // h2d-batch-synced
                rt->h2d(tp_peer_flags_dev, flags, sizeof(flags)); // h2d-batch-synced
                rt->sync();
            }
            for (int r = 0; r < 2; ++r) {
                ze_check(zeContextMakeMemoryResident(rt->context_, rt->device_,
                                                     opt.tp_peer->rank_recv[r], 2 * tp_epoch_bytes),
                         "zeContextMakeMemoryResident(mg_tp_recv)");
                ze_check(zeContextMakeMemoryResident(rt->context_, rt->device_,
                                                     opt.tp_peer->rank_flags[r], 64),
                         "zeContextMakeMemoryResident(mg_tp_flags)");
            }
        } else {
            void* ph = opt.tp_peer->rank_host[peer];
            tp_peer_host[0] = ph;
            tp_peer_host[1] = static_cast<uint8_t*>(ph) + tp_epoch_bytes;
        }
        opt.tp_peer->mark_linked(opt.tp_rank);
    }

    void launch_tp_barrier_peer() {
        rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, opt.tp_rank);
    }

    void tp2_allreduce_inplace(void* local_dev, int M, int D) {
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr) return;
        if (opt.tp_peer->p2p) {
            // Fast path M <= 16: single-kernel zero-host-sync GPU P2P BF16 AllReduce (0 rt->sync(), 0 host_barrier!).
            if (M <= kMaxVerify && (D % 8) == 0) {
                ++tp_ar_seq;
                // Epoch-slot stride must match the recv region layout (tp_epoch_bytes
                // per slot, not tp_slot_bytes) so the kernel's slot_off = slot*slot_stride
                // lands inside the double-buffered region.
                const int slot_bf16_stride = (int)(tp_epoch_bytes / sizeof(uint16_t));
                rt->launch(k_tp2_ar_p2p_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                           local_dev, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           opt.tp_rank, M, D, slot_bf16_stride);
                return;
            }
            const bool use_g128 = !tp_bf16_prefill && ((D % 128) == 0) &&
                                  k_tp2_ar_pack_i8_g128_p2p != nullptr && k_tp2_ar_unpack_add_i8_g128 != nullptr;
            const bool use_i8 = !tp_bf16_prefill && ((D % 16) == 0);
            const bool bcs_ok = use_bcs_ar && rt->has_copy_engine() && tp_pack_local_dev != nullptr;
            for (int r0 = 0; r0 < M; r0 += tp_max_rows) {
                const int nr = std::min(tp_max_rows, M - r0);
                const int elems = nr * D;
                const size_t bytes = (size_t)elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)D * sizeof(uint16_t);
                const uint64_t ep = ++tp_ar_seq;
                const int slot = (int)(ep & 1ULL);
                if (use_g128) {
                    const size_t pb = tp2_i8_g128_pack_bytes(nr, D);
                    if (pb > tp_epoch_bytes) {
                        throw std::runtime_error("Fail-closed: TP i8_g128 pack exceeds epoch slot (" +
                                                 std::to_string(pb) + " > " + std::to_string(tp_epoch_bytes) + ")");
                    }
                    if (bcs_ok && pb <= tp_pack_local_bytes && pb <= tp_epoch_bytes) {
                        ze_event_handle_t ev0 = rt->copy_event(0);
                        ze_event_handle_t ev_done = rt->copy_event(4);
                        rt->launch(k_tp2_ar_pack_i8_g128_p2p, (uint32_t)nr, 1, 1, 256, 1, 1,
                                   src, tp_pack_local_dev, nr, D);
                        core::tp_bcs_handoff_copy(*rt, ev0, tp_peer_recv[slot], tp_pack_local_dev, pb, ev_done);
                        core::tp_ccs_finish_bcs_and_barrier(*rt, ev_done, [&] { launch_tp_barrier_peer(); });
                    } else {
                        rt->launch(k_tp2_ar_pack_i8_g128_p2p, (uint32_t)nr, 1, 1, 256, 1, 1,
                                   src, tp_peer_recv[slot], nr, D);
                        launch_tp_barrier_peer();
                        rt->barrier();
                    }
                    rt->launch(k_tp2_ar_unpack_add_i8_g128, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src, tp_recv_dev[slot], nr, D);
                } else if (use_i8) {
                    const size_t packed_bytes = core::tp_int8_row_f32_slice_bytes(nr, D);
                    // Fail-closed (contracts §3): the packed shard must fit the epoch slot.
                    if (packed_bytes > tp_epoch_bytes) {
                        throw std::runtime_error("Fail-closed: TP i8 pack exceeds epoch slot (" +
                                                 std::to_string(packed_bytes) + " > " + std::to_string(tp_epoch_bytes) + ")");
                    }
                    rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src, tp_peer_recv[slot], nr, D);
                    launch_tp_barrier_peer();
                    rt->barrier(); // L1/L2 invalidate after peer P2P write to tp_recv_dev[slot]!
                    rt->launch(k_tp2_ar_unpack_add_i8, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src, tp_recv_dev[slot], nr, D);
                } else {
                    rt->d2d(tp_peer_recv[slot], src, bytes);
                    launch_tp_barrier_peer();
                    rt->barrier();
                    rt->launch(k_tp2_ar_add, ceil_div_u32(elems, 256), 1, 1, 256, 1, 1,
                               src, tp_recv_dev[slot], elems);
                }
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += tp_max_rows) {
                const int nr = std::min(tp_max_rows, M - r0);
                const int elems = nr * D;
                const size_t bytes = (size_t)elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(local_dev) + (size_t)r0 * (size_t)D * sizeof(uint16_t);
                const int slot = (int)((++tp_ar_seq) & 1ULL);
                rt->d2h(tp_host_buf[slot], src, bytes);
                rt->sync();
                opt.tp_peer->host_barrier(2);
                rt->h2d(tp_recv_dev[slot], tp_peer_host[slot], bytes);
                rt->launch(k_tp2_ar_add, ceil_div_u32(elems, 256), 1, 1, 256, 1, 1,
                           src, tp_recv_dev[slot], elems);
                rt->sync();
                opt.tp_peer->host_barrier(2);
            }
        }
    }

    // Fused prefill TP=2 P2P AllReduce + centered sandwich RMSNorm (default INT8 g128 + full-speed BCS P2P DMA).
    bool tp2_prefill_ar_fused_sandwich(void* sub_out, void* residual, void* post_w, void* pre_w, void* norm_out,
                                       int M, int D, float post_eps, float pre_eps) {
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || tp_bf16_prefill) return false;
        if (D > 8192 || (D % 128) != 0) return false;
        if (k_tp2_ar_pack_i8_g128_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_post_pre_norm == nullptr) return false;
        const bool bcs_ok = use_bcs_ar && rt->has_copy_engine() && tp_pack_local_dev != nullptr;
        for (int r0 = 0; r0 < M; r0 += tp_max_rows) {
            const int nr = std::min(tp_max_rows, M - r0);
            const size_t row_off_b = (size_t)r0 * (size_t)D * sizeof(uint16_t);
            void* s_ptr = static_cast<uint8_t*>(sub_out)  + row_off_b;
            void* r_ptr = static_cast<uint8_t*>(residual) + row_off_b;
            void* n_ptr = static_cast<uint8_t*>(norm_out) + row_off_b;
            const uint64_t ep = ++tp_ar_seq;
            const int slot = (int)(ep & 1ULL);
            const size_t pb = tp2_i8_g128_pack_bytes(nr, D);
            if (bcs_ok && pb <= tp_pack_local_bytes && pb <= tp_slot_bytes) {
                ze_event_handle_t ev0 = rt->copy_event(0);
                ze_event_handle_t ev_done = rt->copy_event(4);
                rt->launch(k_tp2_ar_pack_i8_g128_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, s_ptr, tp_pack_local_dev, nr, D);
                core::tp_bcs_handoff_copy(*rt, ev0, tp_peer_recv[slot], tp_pack_local_dev, pb, ev_done);
                core::tp_ccs_finish_bcs_and_barrier(*rt, ev_done, [&] { launch_tp_barrier_peer(); });
            } else {
                rt->launch(k_tp2_ar_pack_i8_g128_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, s_ptr, tp_peer_recv[slot], nr, D);
                launch_tp_barrier_peer();
                rt->barrier();
            }
            rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm, (uint32_t)nr, 1, 1, 256, 1, 1,
                       tp_recv_dev[slot], s_ptr, r_ptr, post_w, pre_w, n_ptr,
                       nr, D, post_eps, pre_eps);
        }
        return true;
    }

    static int muse_tp_overlap_req_slices() {
        static const int req = []() -> int {
            if (env_bool("XE_NO_MUSE_TP_OVERLAP")) return -1; // explicit rollback
            const char* e = env_str("XE_MUSE_TP_OVERLAP");
            if (e == nullptr || (e[0] == '1' && e[1] == '\0')) return 0; // auto (S=4 on M>=1024)
            if (e[0] == '0' && e[1] == '\0') return -1; // disabled rollback
            if (e[0] == '2' && e[1] == '\0') return 2;
            if (e[0] == '4' && e[1] == '\0') return 4;
            if (e[0] == '8' && e[1] == '\0') return 8;
            return 0;
        }();
        return req;
    }

    // Sub-tile row-sliced EXL3 projection + BCS P2P AllReduce overlap (ndiff=0 bit-exact with tp2_allreduce_inplace).
    // Splits M into S=2..8 256-row-aligned slices: CCS executes slice s+1 GEMM (reusing the single dequantized weight
    // strip in exl3_dp_scratch.strip) concurrently with BCS transferring slice s over PCIe P2P.
    // Returns 0 = not taken, 1 = projection + AllReduce done, 2 = projection + AllReduce + fused sandwich norm done.
    template <typename PrepSliceFn>
    int launch_exl3_tp2_overlap_and_allreduce(const MuseLinear& lin, void* x, void* out, int M, int D, int layer_idx,
                                              const char* proj_name, bool allow_xmx, bool recording, bool has_lora,
                                              PrepSliceFn&& prep_slice_fn,
                                              void* post_w = nullptr, void* pre_w = nullptr) {
        const int req = muse_tp_overlap_req_slices();
        if (req < 0 || recording || has_lora || !allow_xmx || M <= 16) return 0;
        if (opt.tp_size != 2 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || !rt->has_copy_engine()) return 0;
        if (M > tp_max_rows || (D % 16) != 0) return 0;
        const bool use_i8 = !tp_bf16_prefill;
        if (use_i8 && tp_pack_local_dev == nullptr) return 0;
        if (lin.fmt != MuseQuantFormat::EXL3_MUL1 || lin.exl3_parts.size() != 1 || !exl3_dp_enabled) return 0;
        const int S = exl3_dp_choose_tp_slices(M, req);
        if (S < 2 || S > 8) return 0;

        const auto& part = lin.exl3_parts[0];
        const Exl3DpPath dp = exl3_dp_choose_layer(layer_idx, part.bits2, M, part.N, part.K);
        if (dp == Exl3DpPath::Legacy) return 0;
        if (dp == Exl3DpPath::StripFp16) ensure_exl3_a_f16((size_t)M * (size_t)part.K * sizeof(uint16_t));

        const int sm = M / S;
        const size_t slice_bytes = use_i8
            ? core::tp_int8_row_f32_slice_bytes(sm, D)
            : core::tp_bf16_wire_bytes((size_t)sm * (size_t)D);
        if (slice_bytes * (size_t)S > tp_slot_bytes) return 0;

        const uint64_t ep = ++tp_ar_seq;
        const int slot = (int)(ep & 1ULL);
        std::vector<Exl3DpRowSlice> slices;
        slices.reserve((size_t)S);
        for (int si = 0; si < S; ++si) slices.push_back({si * sm, sm});

        Exl3DpPart dpp;
        dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
        dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
        dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;

        rt->ts_project(M, layer_idx, proj_name, [&] { return lin.weight_bytes; }, [&] {
            exl3_dp_launch_part_sliced(
                *rt, exl3_dp, exl3_dp_scratch, dp, dpp, slices, prep_slice_fn,
                [&](size_t si, int m0, int cnt) {
                    void* src_s = static_cast<uint8_t*>(out) + (size_t)m0 * (size_t)D * sizeof(uint16_t);
                    const size_t off_s = si * slice_bytes;
                    ze_event_handle_t ev_c2b  = rt->copy_event((uint32_t)si);
                    ze_event_handle_t ev_done = (si + 1 == slices.size()) ? rt->copy_event(9) : nullptr;
                    void* peer_s = static_cast<uint8_t*>(tp_peer_recv[slot]) + off_s;
                    const void* dma_src = src_s;
                    if (use_i8) {
                        void* pack_s = static_cast<uint8_t*>(tp_pack_local_dev) + off_s;
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)cnt, 1, 1, 256, 1, 1, src_s, pack_s, cnt, D);
                        dma_src = pack_s;
                    }
                    core::tp_bcs_handoff_copy(*rt, ev_c2b, peer_s, dma_src, slice_bytes, ev_done);
                });
        });

        core::tp_ccs_finish_bcs_and_barrier(*rt, rt->copy_event(9), [&] { launch_tp_barrier_peer(); });
        if (use_i8) {
            if (post_w != nullptr && pre_w != nullptr && D <= 8192 &&
                k_tp2_ar_unpack_add_i8_post_pre_norm != nullptr) {
                const int64_t sb64 = (int64_t)slice_bytes;
                rt->launch(k_tp2_ar_unpack_add_i8_post_pre_norm, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_res, out, tp_recv_dev[slot], post_w, pre_w, d_h,
                           M, D, sm, sb64, cfg.post_norm_eps, cfg.rms_norm_eps);
                return 2;
            }
            for (int si = 0; si < S; ++si) {
                void* src_s  = static_cast<uint8_t*>(out) + (size_t)(si * sm) * (size_t)D * sizeof(uint16_t);
                void* recv_s = static_cast<uint8_t*>(tp_recv_dev[slot]) + (size_t)si * slice_bytes;
                rt->launch(k_tp2_ar_unpack_add_i8, (uint32_t)sm, 1, 1, 256, 1, 1, src_s, recv_s, sm, D);
            }
        } else {
            const int elems = M * D;
            rt->launch(k_tp2_ar_add, ceil_div_u32(elems, 256), 1, 1, 256, 1, 1, out, tp_recv_dev[slot], elems);
        }
        return 1;
    }

    struct KroqPreppedView {
        void* a_i8 = nullptr;
        void* sx   = nullptr;
    };

    // Zero-VRAM multi-slot INT8 activation views for fused sandwich-norm + ActQ2/4 (reuses d_xi8 / d_mlp_act / xefitq->scratch.d_sx).
    KroqPreppedView kroq_prepped_view(int slot_idx, int M, int D) const {
        KroqPreppedView v{};
        const size_t stride_a = (size_t)M * (size_t)D;
        if (slot_idx == 0) {
            v.a_i8 = d_xi8;
        } else if (slot_idx == 1) {
            v.a_i8 = static_cast<uint8_t*>(d_xi8) + stride_a;
        } else if (slot_idx == 2) {
            v.a_i8 = d_mlp_act;
        } else {
            v.a_i8 = static_cast<uint8_t*>(d_mlp_act) + stride_a;
        }
        v.sx = static_cast<float*>(xefitq->scratch.d_sx) + (size_t)slot_idx * (size_t)M;
        return v;
    }

    bool can_fuse_kroq_actq_lin(const MuseLinear& lin, int M, int expected_k) const noexcept {
        return xefitq != nullptr && lin.is_xefitq() &&
               xefitq->can_prefill_i8_slot(lin.xefitq_id, M, expected_k);
    }

    // Sub-tile row-sliced XeFITQ v4 projection + BCS P2P AllReduce overlap (default S=2 on KroQ M<=4096 -> cuts barriers 416->208!).
    // Supports pre-quantized input (input_a8_prepped), fused SiLU+H128+ActQ (silu_gate/silu_up), and fused TP2 unpack+norm+ActQ2/4.
    // Returns 0 = not taken, 1 = projection + AllReduce done, 2 = projection + AllReduce + fused sandwich norm done.
    int launch_xefitq_tp2_overlap_and_allreduce(const MuseLinear& lin, void* x, void* out, int M, int D, int layer_idx,
                                                const char* proj_name, bool allow_xmx, bool recording, bool has_lora,
                                                void* post_w = nullptr, void* pre_w = nullptr,
                                                bool input_a8_prepped = false,
                                                const void* silu_gate = nullptr, const void* silu_up = nullptr,
                                                int fuse_actq_n = 0, const int* fuse_slot_ids = nullptr,
                                                bool* out_actq_prepped = nullptr) {
        if (out_actq_prepped) *out_actq_prepped = false;
        const int req = muse_tp_overlap_req_slices();
        if (req < 0 || recording || has_lora || !allow_xmx || M <= 16) return 0;
        if (opt.tp_size != 2 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || !rt->has_copy_engine()) return 0;
        if (M > tp_max_rows || (D % 16) != 0) return 0;
        const bool use_i8 = !tp_bf16_prefill;
        if (use_i8 && tp_pack_local_dev == nullptr) return 0;
        if (!lin.is_xefitq() || !xefitq) return 0;

        int kroq_req = req;
        if (const int v = static_cast<int>(env_int("XE_MUSE_TP2_SLICES", 0, 2, 8)); v >= 2) {
            kroq_req = v;
        } else if (kroq_req == 0 && M <= 4096) {
            // S=2 halves CCS<->BCS barrier/pack overhead (416 -> 208/chunk) while keeping full BCS overlap.
            kroq_req = 2;
        }
        const int S = exl3_dp_choose_tp_slices(M, kroq_req);
        if (S < 2 || S > 8 || (M % S) != 0) return 0;

        const int sm = M / S;
        const size_t slice_bytes = use_i8
            ? core::tp_int8_row_f32_slice_bytes(sm, D)
            : core::tp_bf16_wire_bytes((size_t)sm * (size_t)D);
        if (slice_bytes * (size_t)S > tp_slot_bytes) return 0;

        const auto& xslot = xefitq->slots[(size_t)lin.xefitq_id];
        const auto& w = xslot.w;
        const auto& xk = xefitq->kernels;
        const auto& sc = xefitq->scratch;
        const int n_tot = static_cast<int>(w.hdr.n_pad);
        const int n_out = static_cast<int>(w.hdr.n_out);
        const int k_dim = static_cast<int>(w.hdr.k_pad);
        const int f16_chunk_rows = xefitq_v4_row_chunk_cap(sc.cap_rows);
        const int a8_chunk_rows  = xefitq_v4_row_chunk_cap(sc.a8_cap_rows > 0 ? sc.a8_cap_rows : sc.cap_rows);
        const bool all_a8_once   = (M <= a8_chunk_rows) && (k_dim <= sc.cap_k);
        const bool all_f16_once  = (M <= f16_chunk_rows) && (k_dim <= sc.cap_k);
        const bool use_h128 = (w.h_in == XeFitqV4HMode::H128);
        const int apply_h128 = w.hdr.use_h128_out() ? 1 : 0;
        const float eff_g = w.scales_folded_into_svh ? 1.0f : w.g_scale;
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(w, use_suh);
        const XeFitqV4Route route = select_xefitq_v4_route(sm, w.hdr, xefitq->policy,
                                                           /*is_gemma4_12b=*/false, xefitq->env);
        const bool want_fused_silu = (silu_gate != nullptr && silu_up != nullptr);
        const int i8_strip_n = (route == XeFitqV4Route::L2StripS8S8 && xk.loaded && w.valid() &&
                                xk.k_gemm_s8s8_32x32 != nullptr &&
                                sc.d_a_i8 != nullptr && sc.d_sx != nullptr && sc.d_strip != nullptr)
                                   ? xefitq_v4_strip_n_for_sku(n_tot, k_dim, xk.xe_cores, sc.strip_bytes)
                                   : 0;
        // Pre-quantized input or fused SiLU+ActQ requires the L2StripS8S8 full-M activation path.
        if (input_a8_prepped && (i8_strip_n <= 0 || !all_a8_once)) return 0;
        if (want_fused_silu) {
            static const bool tp2_fused_silu_off = !env_bool_default("XE_MUSE_TP2_FUSED_SILU", true);
            if (tp2_fused_silu_off || i8_strip_n <= 0 || !all_a8_once ||
                xk.k_silu_mul_actq == nullptr || (k_dim & 127) != 0 ||
                (w.h_in != XeFitqV4HMode::H128 && w.h_in != XeFitqV4HMode::H16)) {
                return 0;
            }
        }

        const uint64_t ep = ++tp_ar_seq;
        const int slot = (int)(ep & 1ULL);

        auto emit_bcs_slice = [&](int si) {
            const int m0 = si * sm;
            void* out_s = static_cast<uint8_t*>(out) + (size_t)m0 * (size_t)D * sizeof(uint16_t);
            const size_t off_s = (size_t)si * slice_bytes;
            ze_event_handle_t ev_c2b  = rt->copy_event((uint32_t)si);
            ze_event_handle_t ev_done = (si + 1 == S) ? rt->copy_event(9) : nullptr;
            void* peer_s = static_cast<uint8_t*>(tp_peer_recv[slot]) + off_s;
            const void* dma_src = out_s;
            if (use_i8) {
                void* pack_s = static_cast<uint8_t*>(tp_pack_local_dev) + off_s;
                rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)sm, 1, 1, 256, 1, 1, out_s, pack_s, sm, D);
                dma_src = pack_s;
            }
            core::tp_bcs_handoff_copy(*rt, ev_c2b, peer_s, dma_src, slice_bytes, ev_done);
        };

        rt->ts_project(M, layer_idx, proj_name, [&] { return lin.weight_bytes; }, [&] {
            if (i8_strip_n > 0) {
                const float w_scale = kXeFitqV4Scale3600 * eff_g;
                if (want_fused_silu) {
                    xefitq_v4_launch_prefill_silu_mul_actq(
                        *rt, xk, silu_gate, silu_up, d_suh,
                        sc.d_a_i8, sc.d_sx, M, k_dim, k_dim, use_suh, use_h128 ? 1 : 0);
                } else if (!input_a8_prepped && all_a8_once) {
                    xefitq_v4_launch_prefill_actq(*rt, xk, x, d_suh, sc.d_a_i8, sc.d_sx,
                                                  M, k_dim, use_h128, use_suh);
                }
                // Hoist weight strip_s8 unpack outside the S-slice loop AND launch full-M GEMM on
                // non-last strips (only slice the last strip for BCS pipelining -> 0-ULP ndiff=0!).
                for (int n_begin = 0; n_begin < n_tot; n_begin += i8_strip_n) {
                    const int n_cnt = std::min(i8_strip_n, n_tot - n_begin);
                    const bool is_last_strip = (n_begin + n_cnt >= n_tot);
                    xefitq_v4_launch_strip_s8(*rt, xk, w, sc.d_strip, nullptr, n_begin, n_cnt, 0);
                    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128);
                    if (all_a8_once && !is_last_strip) {
                        const uint32_t gy = static_cast<uint32_t>((M + 255) / 256);
                        rt->launch(xk.k_gemm_s8s8_32x32, gx, gy, 1u, 512u, 1u, 1u,
                                   sc.d_a_i8, sc.d_sx, sc.d_strip, w.d_svh_f16, nullptr, out,
                                   M, n_cnt, k_dim, n_begin, D, 0, n_out, w_scale, apply_h128, 0);
                        continue;
                    }
                    for (int si = 0; si < S; ++si) {
                        const int m0 = si * sm;
                        if (all_a8_once) {
                            const void* a_ptr = static_cast<const uint8_t*>(sc.d_a_i8) + (size_t)m0 * (size_t)k_dim;
                            const void* sx_ptr = static_cast<const float*>(sc.d_sx) + (size_t)m0;
                            void* out_s = static_cast<uint8_t*>(out) + (size_t)m0 * (size_t)D * sizeof(uint16_t);
                            const uint32_t gy = static_cast<uint32_t>((sm + 255) / 256);
                            rt->launch(xk.k_gemm_s8s8_32x32, gx, gy, 1u, 512u, 1u, 1u,
                                       a_ptr, sx_ptr, sc.d_strip, w.d_svh_f16, nullptr, out_s,
                                       sm, n_cnt, k_dim, n_begin, D, 0, n_out, w_scale, apply_h128, 0);
                        } else {
                            for (int r_off = 0; r_off < sm; r_off += a8_chunk_rows) {
                                const int rows = std::min(a8_chunk_rows, sm - r_off);
                                const int r0 = m0 + r_off;
                                const void* xr = static_cast<const uint8_t*>(x) + (size_t)r0 * (size_t)k_dim * 2u;
                                void* yr = static_cast<uint8_t*>(out) + (size_t)r0 * (size_t)D * 2u;
                                xefitq_v4_launch_prefill_actq(*rt, xk, xr, d_suh, sc.d_a_i8, sc.d_sx,
                                                              rows, k_dim, use_h128, use_suh);
                                const uint32_t gy = static_cast<uint32_t>((rows + 255) / 256);
                                rt->launch(xk.k_gemm_s8s8_32x32, gx, gy, 1u, 512u, 1u, 1u,
                                           sc.d_a_i8, sc.d_sx, sc.d_strip, w.d_svh_f16, nullptr, yr,
                                           rows, n_cnt, k_dim, n_begin, D, 0, n_out, w_scale, apply_h128, 0);
                            }
                        }
                        if (is_last_strip) emit_bcs_slice(si);
                    }
                }
                return;
            }
            if (route == XeFitqV4Route::ExactFp16 && xk.loaded && w.valid() &&
                xk.k_rot_f16 != nullptr && xk.k_strip_f16 != nullptr && xk.k_gemm_f16_32x32 != nullptr &&
                sc.d_a_f16 != nullptr && sc.d_strip != nullptr) {
                const int strip_n = xefitq_v4_strip_n_for_sku(n_tot, k_dim, xk.xe_cores, sc.strip_bytes / 2u);
                if (strip_n > 0) {
                    const int h_in_mode = (w.h_in == XeFitqV4HMode::H128) ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
                    const int n_tiles_n_tot = n_tot >> 4;
                    const int ka = static_cast<int>(w.hdr.n16 >> 4);
                    const uint32_t frac_mask16 = static_cast<uint32_t>(w.hdr.mask16);
                    const int is_b18 = (w.hdr.state_bits == 18u) ? 1 : 0;
                    if (all_f16_once) {
                        rt->launch(xk.k_rot_f16, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                                   x, d_suh, sc.d_a_f16, M, k_dim, use_suh, h_in_mode);
                    }
                    for (int n_begin = 0; n_begin < n_tot; n_begin += strip_n) {
                        const int n_cnt = std::min(strip_n, n_tot - n_begin);
                        const bool is_last_strip = (n_begin + n_cnt >= n_tot);
                        const uint32_t sgx = static_cast<uint32_t>((n_cnt + 127) / 128);
                        const uint32_t sgy = static_cast<uint32_t>(k_dim >> 4);
                        rt->launch(xk.k_strip_f16, sgx, sgy, 1u, 128u, 1u, 1u,
                                   w.d_payload, sc.d_strip, n_begin, n_cnt, k_dim, n_tiles_n_tot, ka, frac_mask16, is_b18);
                        const uint32_t ggx = static_cast<uint32_t>((n_cnt + 127) / 128);
                        if (all_f16_once && !is_last_strip) {
                            const uint32_t ggy = static_cast<uint32_t>((M + 255) / 256);
                            rt->launch(xk.k_gemm_f16_32x32, ggx, ggy, 1u, 512u, 1u, 1u,
                                       sc.d_a_f16, sc.d_strip, w.d_svh_f16, nullptr, out,
                                       M, n_cnt, k_dim, n_begin, D, 0, n_out, eff_g, apply_h128, 0);
                            continue;
                        }
                        for (int si = 0; si < S; ++si) {
                            const int m0 = si * sm;
                            if (all_f16_once) {
                                const void* a_ptr = static_cast<const uint8_t*>(sc.d_a_f16) + (size_t)m0 * (size_t)k_dim * 2u;
                                void* out_s = static_cast<uint8_t*>(out) + (size_t)m0 * (size_t)D * 2u;
                                const uint32_t ggy = static_cast<uint32_t>((sm + 255) / 256);
                                rt->launch(xk.k_gemm_f16_32x32, ggx, ggy, 1u, 512u, 1u, 1u,
                                           a_ptr, sc.d_strip, w.d_svh_f16, nullptr, out_s,
                                           sm, n_cnt, k_dim, n_begin, D, 0, n_out, eff_g, apply_h128, 0);
                            } else {
                                for (int r_off = 0; r_off < sm; r_off += f16_chunk_rows) {
                                    const int rows = std::min(f16_chunk_rows, sm - r_off);
                                    const int r0 = m0 + r_off;
                                    const void* xr = static_cast<const uint8_t*>(x) + (size_t)r0 * (size_t)k_dim * 2u;
                                    void* yr = static_cast<uint8_t*>(out) + (size_t)r0 * (size_t)D * 2u;
                                    rt->launch(xk.k_rot_f16, static_cast<uint32_t>(rows), 1u, 1u, 128u, 1u, 1u,
                                               xr, d_suh, sc.d_a_f16, rows, k_dim, use_suh, h_in_mode);
                                    const uint32_t ggy = static_cast<uint32_t>((rows + 255) / 256);
                                    rt->launch(xk.k_gemm_f16_32x32, ggx, ggy, 1u, 512u, 1u, 1u,
                                               sc.d_a_f16, sc.d_strip, w.d_svh_f16, nullptr, yr,
                                               rows, n_cnt, k_dim, n_begin, D, 0, n_out, eff_g, apply_h128, 0);
                                }
                            }
                            if (is_last_strip) emit_bcs_slice(si);
                        }
                    }
                    return;
                }
            }
            for (int si = 0; si < S; ++si) {
                const int m0 = si * sm;
                const void* x_s = static_cast<const uint8_t*>(x) + (size_t)m0 * (size_t)lin.K * sizeof(uint16_t);
                void* out_s     = static_cast<uint8_t*>(out)     + (size_t)m0 * (size_t)D * sizeof(uint16_t);
                xefitq->launch_linear(*rt, lin.xefitq_id, x_s, out_s, sm, D);
                emit_bcs_slice(si);
            }
        });

        core::tp_ccs_finish_bcs_and_barrier(*rt, rt->copy_event(9), [&] { launch_tp_barrier_peer(); });
        if (use_i8) {
            if (post_w != nullptr && pre_w != nullptr && D <= 8192) {
                const int64_t sb64 = (int64_t)slice_bytes;
                if (fuse_actq_n == 2 && fuse_slot_ids != nullptr && (D % 128) == 0 &&
                    xefitq->k_tp2_unpack_post_pre_norm_actq2 != nullptr) {
                    const void* suhs[2];
                    int use_suh_mask = 0;
                    int use_h128_mask = 0;
                    for (int i = 0; i < 2; ++i) {
                        const auto& sw = xefitq->slots[(size_t)fuse_slot_ids[i]].w;
                        int us = 0;
                        const void* p = xefitq_v4_suh_ptr(sw, us);
                        suhs[i] = p ? p : post_w;
                        use_suh_mask  |= (us & 3) << (2 * i);
                        use_h128_mask |= ((sw.h_in == XeFitqV4HMode::H128) ? 1 : 0) << i;
                    }
                    const KroqPreppedView v0 = kroq_prepped_view(0, M, D);
                    const KroqPreppedView v1 = kroq_prepped_view(1, M, D);
                    rt->launch(xefitq->k_tp2_unpack_post_pre_norm_actq2, (uint32_t)M, 1, 1, 128, 1, 1,
                               d_res, out, tp_recv_dev[slot], post_w, pre_w,
                               suhs[0], suhs[1], v0.a_i8, v1.a_i8, v0.sx, v1.sx,
                               M, D, sm, sb64, cfg.post_norm_eps, cfg.rms_norm_eps,
                               use_suh_mask, use_h128_mask);
                    if (out_actq_prepped) *out_actq_prepped = true;
                    return 2;
                }
                if (fuse_actq_n == 4 && fuse_slot_ids != nullptr && (D % 128) == 0 &&
                    xefitq->k_tp2_unpack_post_pre_norm_actq4 != nullptr) {
                    const void* suhs[4];
                    int use_suh_mask = 0;
                    int use_h128_mask = 0;
                    for (int i = 0; i < 4; ++i) {
                        const auto& sw = xefitq->slots[(size_t)fuse_slot_ids[i]].w;
                        int us = 0;
                        const void* p = xefitq_v4_suh_ptr(sw, us);
                        suhs[i] = p ? p : post_w;
                        use_suh_mask  |= (us & 3) << (2 * i);
                        use_h128_mask |= ((sw.h_in == XeFitqV4HMode::H128) ? 1 : 0) << i;
                    }
                    const KroqPreppedView v0 = kroq_prepped_view(0, M, D);
                    const KroqPreppedView v1 = kroq_prepped_view(1, M, D);
                    const KroqPreppedView v2 = kroq_prepped_view(2, M, D);
                    const KroqPreppedView v3 = kroq_prepped_view(3, M, D);
                    rt->launch(xefitq->k_tp2_unpack_post_pre_norm_actq4, (uint32_t)M, 1, 1, 128, 1, 1,
                               d_res, out, tp_recv_dev[slot], post_w, pre_w,
                               suhs[0], suhs[1], suhs[2], suhs[3],
                               v0.a_i8, v1.a_i8, v2.a_i8, v3.a_i8,
                               v0.sx, v1.sx, v2.sx, v3.sx,
                               M, D, sm, sb64, cfg.post_norm_eps, cfg.rms_norm_eps,
                               use_suh_mask, use_h128_mask);
                    if (out_actq_prepped) *out_actq_prepped = true;
                    return 2;
                }
                if (k_tp2_ar_unpack_add_i8_post_pre_norm != nullptr) {
                    rt->launch(k_tp2_ar_unpack_add_i8_post_pre_norm, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, out, tp_recv_dev[slot], post_w, pre_w, d_h,
                               M, D, sm, sb64, cfg.post_norm_eps, cfg.rms_norm_eps);
                    return 2;
                }
            }
            for (int si = 0; si < S; ++si) {
                void* src_s  = static_cast<uint8_t*>(out) + (size_t)(si * sm) * (size_t)D * sizeof(uint16_t);
                void* recv_s = static_cast<uint8_t*>(tp_recv_dev[slot]) + (size_t)si * slice_bytes;
                rt->launch(k_tp2_ar_unpack_add_i8, (uint32_t)sm, 1, 1, 256, 1, 1, src_s, recv_s, sm, D);
            }
        } else {
            const int elems = M * D;
            rt->launch(k_tp2_ar_add, ceil_div_u32(elems, 256), 1, 1, 256, 1, 1, out, tp_recv_dev[slot], elems);
        }
        return 1;
    }

    Exl3DpPath exl3_dp_choose_layer(int /*layer_idx*/, int bits2, int M, int N, int K) const {
        // The GEMM still processes all M rows. Only its dtype and strip
        // eligibility must be selected as if each sequence were alone.
        const int rows = packed_policy_rows ? packed_policy_rows : M;
        return exl3_dp_choose(exl3_prefill_dtype, /*auto_int8=*/true, bits2, rows, N, K,
                              /*is_lm_head=*/false, exl3_dp_min_rows_i8(exl3_dp.cores));
    }

    // Zero-bubble CCS+BCS overlapped TP=2 P2P AllReduce + sandwich norm (default lossless INT8 g128):
    //   - Single-strip (e.g. o_proj): row-sliced GEMM -> pack -> BCS copy -> unpack+norm.
    //   - Multi-strip (e.g. down_proj, N=6656 K=9984): column-striped (strip_cols=1024, exact PANEL_N=8,
    //     L2-hot 9.75 MiB/strip, 0 redundant weight dequant!) so 6/7 strips overlap behind CCS compute!
    Exl3DpScratch exl3_dp_i8_view(int slot_idx, int M, int D) const {
        Exl3DpScratch v = exl3_dp_scratch;
        const size_t stride_a = (size_t)M * (size_t)D;
        if (slot_idx == 0) {
            v.a_i8 = d_xi8;
        } else if (slot_idx == 1) {
            v.a_i8 = static_cast<uint8_t*>(d_xi8) + stride_a;
        } else if (slot_idx == 2) {
            v.a_i8 = d_mlp_act;
        } else {
            v.a_i8 = static_cast<uint8_t*>(d_mlp_act) + stride_a;
        }
        v.sx   = static_cast<float*>(exl3_dp_scratch.sx)   + (size_t)slot_idx * (size_t)M;
        v.xhat = static_cast<float*>(exl3_dp_scratch.xhat) + (size_t)slot_idx * (size_t)M;
        return v;
    }

    bool can_exl3_dp_i8_part(const MuseLinear& lin, int M, int D, int layer_idx) const {
        if (!exl3_dp_enabled || !exl3_dp.row_i8_enabled) return false;
        if (lin.fmt != MuseQuantFormat::EXL3_MUL1 || lin.exl3_parts.size() != 1) return false;
        const auto& p = lin.exl3_parts[0];
        if (p.K != D || p.col_offset != 0 || p.N != lin.N) return false;
        return exl3_dp_choose_layer(layer_idx, p.bits2, M, p.N, p.K) == Exl3DpPath::StripInt8;
    }

    bool exl3_tp2_sliced_gemm_and_sandwich_ar(
        const Exl3DpPart& dpp, Exl3DpPath dp,
        void* residual, void* post_w, void* pre_w, void* norm_out,
        int M, int D, float post_eps, float pre_eps,
        int fuse_actq_n = 0, const void* const* fuse_suhs = nullptr, bool* out_actq_prepped = nullptr
    ) {
        if (out_actq_prepped) *out_actq_prepped = false;
        if (muse_tp_overlap_req_slices() < 0) return false;
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || tp_bf16_prefill) return false;
        if (!use_bcs_ar || !rt->has_copy_engine() || tp_pack_local_dev == nullptr) return false;
        if (M <= kMaxVerify || M > tp_max_rows || D > 8192 || (D % 128) != 0) return false;
        if (dpp.ldc != D || dpp.col_off != 0 || dpp.M != M || dpp.N != D) return false;
        const Exl3DpStripPlan plan = exl3_dp_plan_strips(dpp.N, dpp.K, dp, dpp.M, exl3_dp.cores, exl3_dp.max_strip_bytes);

        // Multi-strip column-striped CCS/BCS overlap (e.g. down_proj N=6656, K=9984: 6x1024 + 512 cols, 0 re-dequant!)
        if (plan.num_strips > 1) {
            if (dp != Exl3DpPath::StripInt8 || !exl3_dp.row_i8_enabled || !dpp.row_prep_done) return false;
            if (k_tp2_ar_pack_i8_g128_cols_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm == nullptr) return false;
            const int bslot = exl3_dp_i8_slot(dpp.bits2);
            if (bslot < 0) return false;
            ze_kernel_handle_t k_strip = exl3_dp.strip_i8[static_cast<size_t>(bslot)];
            if (k_strip == nullptr || exl3_dp.gemm_i8_row == nullptr) return false;
            int strip_cols = 1024;
            const size_t max_cols_fit = (exl3_dp_scratch_bytes() / (size_t)dpp.K) & ~127ULL;
            if ((size_t)strip_cols > max_cols_fit) strip_cols = (int)max_cols_fit;
            if (strip_cols < 256 || D <= strip_cols) return false;
            const int n_strips = (D + strip_cols - 1) / strip_cols;
            if (n_strips < 2 || n_strips > 14) return false;

            auto strip_pack_bytes = [&](int nc) -> size_t {
                return (size_t)M * (size_t)nc + (size_t)M * (size_t)(nc >> 7) * sizeof(uint16_t);
            };
            const size_t full_stride = (strip_pack_bytes(strip_cols) + 63ULL) & ~63ULL;
            const int last_cols = D - (n_strips - 1) * strip_cols;
            const size_t total_packed = (size_t)(n_strips - 1) * full_stride + strip_pack_bytes(last_cols);
            if (total_packed > tp_pack_local_bytes || total_packed > tp_slot_bytes) return false;

            const uint64_t ep = ++tp_ar_seq;
            const int slot = (int)(ep & 1ULL);
            const uint32_t blk_groups = (uint32_t)((dpp.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
            const uint32_t gy = (uint32_t)((M + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
            ze_event_handle_t ev_done = core::tp_bcs_handoff_event(*rt, 15);

            for (int si = 0; si < n_strips; ++si) {
                const int n_begin = si * strip_cols;
                const int n_cnt   = std::min(strip_cols, D - n_begin);
                const bool is_last = (si + 1 == n_strips);
                const size_t cur_off = (size_t)si * full_stride;
                const size_t sb = strip_pack_bytes(n_cnt);

                rt->launch(k_strip, (uint32_t)((n_cnt + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                           dpp.w_pack, exl3_dp_scratch.strip, dpp.N, n_begin, n_cnt, dpp.K, kExl3DpBlocksPerItem);
                const uint32_t gx = (uint32_t)((n_cnt + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
                rt->launch(exl3_dp.gemm_i8_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                           exl3_dp_scratch.a_i8, exl3_dp_scratch.sx, exl3_dp_scratch.xhat,
                           exl3_dp_scratch.strip, dpp.svh, dpp.out,
                           M, n_cnt, dpp.K, n_begin, dpp.ldc, dpp.col_off, dpp.apply_h128);

                void* pack_dst = static_cast<uint8_t*>(tp_pack_local_dev) + cur_off;
                void* peer_dst = static_cast<uint8_t*>(tp_peer_recv[slot]) + cur_off;
                rt->launch(k_tp2_ar_pack_i8_g128_cols_p2p, (uint32_t)M, 1, 1, 128, 1, 1,
                           dpp.out, pack_dst, M, D, n_begin, n_cnt);
                core::tp_bcs_handoff_copy(*rt, core::tp_bcs_handoff_event(*rt, (uint32_t)si), peer_dst, pack_dst, sb,
                                          is_last ? ev_done : nullptr);
            }

            core::tp_ccs_finish_bcs_and_barrier(*rt, ev_done, [&] { launch_tp_barrier_peer(); });

            if (fuse_actq_n == 4 && fuse_suhs != nullptr &&
                k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4 != nullptr) {
                const Exl3DpScratch v0 = exl3_dp_i8_view(0, M, D);
                const Exl3DpScratch v1 = exl3_dp_i8_view(1, M, D);
                const Exl3DpScratch v2 = exl3_dp_i8_view(2, M, D);
                const Exl3DpScratch v3 = exl3_dp_i8_view(3, M, D);
                rt->launch(k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4, (uint32_t)M, 1, 1, 256, 1, 1,
                           tp_recv_dev[slot], dpp.out, residual, post_w, pre_w,
                           fuse_suhs[0], fuse_suhs[1], fuse_suhs[2], fuse_suhs[3],
                           v0.a_i8, v1.a_i8, v2.a_i8, v3.a_i8,
                           v0.sx, v1.sx, v2.sx, v3.sx,
                           v0.xhat, v1.xhat, v2.xhat, v3.xhat,
                           M, D, strip_cols, post_eps, pre_eps);
                if (out_actq_prepped) *out_actq_prepped = true;
            } else {
                rt->launch(k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm, (uint32_t)M, 1, 1, 256, 1, 1,
                           tp_recv_dev[slot], dpp.out, residual, post_w, pre_w, norm_out,
                           M, D, strip_cols, post_eps, pre_eps);
            }
            return true;
        }

        if (plan.num_strips != 1) return false;
        if (k_tp2_ar_pack_i8_g128_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_post_pre_norm == nullptr) return false;

        int slice_rows = 1024;
        if (M <= 512) slice_rows = 256;
        else if (M <= 2048) slice_rows = 512;
        else slice_rows = std::max(256, (((M + 3) / 4 + 255) / 256) * 256);
        if (M <= slice_rows || (M + slice_rows - 1) / slice_rows > 8) return false;

        auto pack_bytes_for = [&](int nr) -> size_t {
            return tp2_i8_g128_pack_bytes(nr, D);
        };
        core::TpSliceRec recs[8];
        int n_slices = 0;
        size_t total_packed = 0;
        if (!core::tp_plan_uniform_slices(M, slice_rows, pack_bytes_for, recs, 8, n_slices, total_packed, 64u)) {
            return false;
        }
        if (total_packed > tp_pack_local_bytes || total_packed > tp_slot_bytes) return false;

        std::vector<Exl3DpRowSlice> slices;
        slices.reserve((size_t)n_slices);
        for (int i = 0; i < n_slices; ++i) slices.push_back({recs[i].r0, recs[i].nr});

        const uint64_t ep = ++tp_ar_seq;
        const int slot = (int)(ep & 1ULL);
        ze_event_handle_t ev_done = core::tp_bcs_handoff_event(*rt, 15);

        exl3_dp_launch_part_sliced(
            *rt, exl3_dp, exl3_dp_scratch, dp, dpp, slices,
            [](int, int) { return false; },
            [&](size_t si, int r0, int nr) {
                const size_t cur_off = recs[si].byte_off;
                const size_t sb = pack_bytes_for(nr);
                const bool is_last = (si + 1 == slices.size());
                void* s_ptr    = static_cast<uint8_t*>(dpp.out) + (size_t)r0 * (size_t)D * sizeof(uint16_t);
                void* pack_dst = static_cast<uint8_t*>(tp_pack_local_dev) + cur_off;
                void* peer_dst = static_cast<uint8_t*>(tp_peer_recv[slot]) + cur_off;
                rt->launch(k_tp2_ar_pack_i8_g128_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, s_ptr, pack_dst, nr, D);
                core::tp_bcs_handoff_copy(*rt, core::tp_bcs_handoff_event(*rt, (uint32_t)si), peer_dst, pack_dst, sb,
                                          is_last ? ev_done : nullptr);
            }
        );

        core::tp_ccs_finish_bcs_and_barrier(*rt, ev_done, [&] { launch_tp_barrier_peer(); });

        const bool do_actq2 = (fuse_actq_n == 2 && fuse_suhs != nullptr &&
                               k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2 != nullptr);
        const Exl3DpScratch v0 = exl3_dp_i8_view(0, M, D);
        const Exl3DpScratch v1 = exl3_dp_i8_view(1, M, D);
        for (int i = 0; i < n_slices; ++i) {
            const int r0 = recs[i].r0;
            const int nr = recs[i].nr;
            void* my_sl = static_cast<uint8_t*>(tp_recv_dev[slot]) + recs[i].byte_off;
            const size_t row_off_b = (size_t)r0 * (size_t)D * sizeof(uint16_t);
            void* s_ptr = static_cast<uint8_t*>(dpp.out)  + row_off_b;
            void* r_ptr = static_cast<uint8_t*>(residual) + row_off_b;
            if (do_actq2) {
                const size_t a_off = (size_t)r0 * (size_t)D;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2, (uint32_t)nr, 1, 1, 256, 1, 1,
                           my_sl, s_ptr, r_ptr, post_w, pre_w,
                           fuse_suhs[0], fuse_suhs[1],
                           static_cast<uint8_t*>(v0.a_i8) + a_off, static_cast<uint8_t*>(v1.a_i8) + a_off,
                           static_cast<float*>(v0.sx) + r0, static_cast<float*>(v1.sx) + r0,
                           static_cast<float*>(v0.xhat) + r0, static_cast<float*>(v1.xhat) + r0,
                           nr, D, post_eps, pre_eps);
            } else {
                void* n_ptr = static_cast<uint8_t*>(norm_out) + row_off_b;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm, (uint32_t)nr, 1, 1, 256, 1, 1,
                           my_sl, s_ptr, r_ptr, post_w, pre_w, n_ptr,
                           nr, D, post_eps, pre_eps);
            }
        }
        if (do_actq2 && out_actq_prepped) *out_actq_prepped = true;
        return true;
    }

    using Tp2SliceRec = core::TpSliceRec;

    // Geometric tapering slice planner forwarded to cross-engine xe2::core::tp_plan_tapered_slices.
    static bool plan_tp2_tapered_slices(int M, int max_nr, int D, Tp2SliceRec* recs, int max_recs,
                                        int& out_n_slices, size_t& out_total_packed, int min_tail = 512) noexcept {
        return core::tp_plan_tapered_slices(
            M, max_nr, [D](int nr) noexcept { return core::tp_int8_g128_fp16_slice_bytes(nr, D); },
            recs, max_recs, out_n_slices, out_total_packed, min_tail);
    }

    struct Tp2MlpStripPlan {
        int gslot = -1, uslot = -1, dslot = -1;
        int max_nr = 0;
        bool use_dh_for_u = false;
        void* g_slice = nullptr;
        void* u_slice = nullptr;
        void* gate_strip = nullptr;
        void* up_strip = nullptr;
        void* down_strip = nullptr;
        void* silu_a_i8 = nullptr;
    };

    bool muse_tp2_plan_mlp_strips(const MuseLayerWeights& lw, int layer_idx, int M, int D, Tp2MlpStripPlan& out) const {
        if (muse_tp_overlap_req_slices() < 0) return false;
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || tp_bf16_prefill) return false;
        if (!use_bcs_ar || !rt->has_copy_engine() || tp_pack_local_dev == nullptr) return false;
        if (M < 1024 || M > tp_max_rows || D > 8192 || (D % 128) != 0 || (inter_local % 128) != 0 || inter_local > 20480) return false;
        if (lw.fused_mlp_gu || lw.lora_scale != 0.0f || !exl3_dp_enabled || !exl3_dp.row_i8_enabled) return false;
        if (exl3_dp.gemm_i8_row == nullptr || exl3_dp.prep_silu_i8_row_128_reg == nullptr) return false;
        if (k_tp2_ar_pack_i8_g128_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_post_pre_norm == nullptr) return false;
        if (lw.mlp_gate.fmt != MuseQuantFormat::EXL3_MUL1 || lw.mlp_gate.exl3_parts.size() != 1) return false;
        if (lw.mlp_up.fmt   != MuseQuantFormat::EXL3_MUL1 || lw.mlp_up.exl3_parts.size()   != 1) return false;
        if (lw.mlp_down.fmt != MuseQuantFormat::EXL3_MUL1 || lw.mlp_down.exl3_parts.size() != 1) return false;

        const auto& gp = lw.mlp_gate.exl3_parts[0];
        const auto& up = lw.mlp_up.exl3_parts[0];
        const auto& dp = lw.mlp_down.exl3_parts[0];
        if (gp.N != inter_local || gp.K != D || gp.col_offset != 0) return false;
        if (up.N != inter_local || up.K != D || up.col_offset != 0) return false;
        if (dp.N != D || dp.K != inter_local || dp.col_offset != 0) return false;
        if (exl3_dp_choose_layer(layer_idx, gp.bits2, M, gp.N, gp.K) != Exl3DpPath::StripInt8) return false;
        if (exl3_dp_choose_layer(layer_idx, up.bits2, M, up.N, up.K) != Exl3DpPath::StripInt8) return false;
        if (exl3_dp_choose_layer(layer_idx, dp.bits2, M, dp.N, dp.K) != Exl3DpPath::StripInt8) return false;
        out.gslot = exl3_dp_i8_slot(gp.bits2);
        out.uslot = exl3_dp_i8_slot(up.bits2);
        out.dslot = exl3_dp_i8_slot(dp.bits2);
        if (out.gslot < 0 || out.uslot < 0 || out.dslot < 0) return false;
        if (!exl3_dp.strip_i8[static_cast<size_t>(out.gslot)] ||
            !exl3_dp.strip_i8[static_cast<size_t>(out.uslot)] ||
            !exl3_dp.strip_i8[static_cast<size_t>(out.dslot)]) return false;

        const size_t mlp_g_bytes      = (size_t)scratch_rows * (size_t)(2 * inter_local) * sizeof(uint16_t);
        const size_t mlp_act_bytes    = (size_t)scratch_rows * (size_t)inter_local * sizeof(uint16_t);
        const size_t dh_bytes         = (size_t)scratch_rows * (size_t)D * sizeof(uint16_t);
        const size_t gu_strip_bytes   = ((size_t)inter_local * (size_t)D + 63ULL) & ~63ULL;
        const size_t down_strip_bytes = ((size_t)D * (size_t)inter_local + 63ULL) & ~63ULL;
        if (2ULL * gu_strip_bytes + 128ULL >= mlp_g_bytes || down_strip_bytes + 64ULL >= mlp_act_bytes) return false;

        const size_t rem_g = mlp_g_bytes - 2ULL * gu_strip_bytes - 128ULL;
        const size_t rem_a = mlp_act_bytes - down_strip_bytes;
        const int max_nr_g2 = (int)(rem_g / (2ULL * (size_t)inter_local * sizeof(uint16_t)));
        const int max_nr_g1 = (int)(rem_g / ((size_t)inter_local * sizeof(uint16_t)));
        const int max_nr_dh = (int)(dh_bytes / ((size_t)inter_local * sizeof(uint16_t)));
        const int max_nr_a  = (int)(rem_a / (size_t)inter_local);
        out.use_dh_for_u = (std::min(max_nr_g1, max_nr_dh) > max_nr_g2);
        const int max_nr_gu = out.use_dh_for_u ? std::min(max_nr_g1, max_nr_dh) : max_nr_g2;
        out.max_nr = std::min({max_nr_gu, max_nr_a, M, 2048});
        out.max_nr = (out.max_nr / 256) * 256;
        if (out.max_nr < 512) return false;

        const size_t gu_slice_bytes = ((size_t)out.max_nr * (size_t)inter_local * sizeof(uint16_t) + 63ULL) & ~63ULL;
        const size_t silu_a_bytes   = (size_t)out.max_nr * (size_t)inter_local;
        const size_t n_g_in_mlpg    = out.use_dh_for_u ? 1ULL : 2ULL;
        if (n_g_in_mlpg * gu_slice_bytes + 2ULL * gu_strip_bytes > mlp_g_bytes) return false;
        if (out.use_dh_for_u && gu_slice_bytes > dh_bytes) return false;
        if (down_strip_bytes + silu_a_bytes > mlp_act_bytes) return false;

        out.g_slice    = d_mlp_g;
        out.u_slice    = out.use_dh_for_u ? d_h : (static_cast<uint8_t*>(d_mlp_g) + gu_slice_bytes);
        out.gate_strip = static_cast<uint8_t*>(d_mlp_g) + n_g_in_mlpg * gu_slice_bytes;
        out.up_strip   = static_cast<uint8_t*>(out.gate_strip) + gu_strip_bytes;
        out.down_strip = d_mlp_act;
        out.silu_a_i8  = static_cast<uint8_t*>(d_mlp_act) + down_strip_bytes;
        return true;
    }

    // Overlap next-stage MLP weight strip dequant with the final slice's BCS P2P DMA (0 aliasing: d_mlp_g & d_mlp_act are dead!).
    bool muse_tp2_try_predecode_mlp_strips(const MuseLayerWeights& lw, int layer_idx, int M, int D) {
        Tp2MlpStripPlan mp;
        if (!muse_tp2_plan_mlp_strips(lw, layer_idx, M, D, mp)) return false;
        Tp2SliceRec recs[12];
        int n_slices = 0;
        size_t total_packed = 0;
        if (!plan_tp2_tapered_slices(M, mp.max_nr, D, recs, 12, n_slices, total_packed)) return false;
        if (total_packed > tp_pack_local_bytes || total_packed > tp_slot_bytes) return false;
        const auto& gp = lw.mlp_gate.exl3_parts[0];
        const auto& up = lw.mlp_up.exl3_parts[0];
        const auto& dp = lw.mlp_down.exl3_parts[0];
        const uint32_t gu_blk_groups   = (uint32_t)((D / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
        const uint32_t down_blk_groups = (uint32_t)((inter_local / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
        const uint32_t gu_strip_gx     = (uint32_t)((inter_local + 127) / 128);
        const uint32_t down_strip_gx   = (uint32_t)((D + 127) / 128);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.gslot)], gu_strip_gx, gu_blk_groups, 1u, 128u, 1u, 1u,
                   gp.w_pack, mp.gate_strip, gp.N, 0, gp.N, gp.K, kExl3DpBlocksPerItem);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.uslot)], gu_strip_gx, gu_blk_groups, 1u, 128u, 1u, 1u,
                   up.w_pack, mp.up_strip, up.N, 0, up.N, up.K, kExl3DpBlocksPerItem);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.dslot)], down_strip_gx, down_blk_groups, 1u, 128u, 1u, 1u,
                   dp.w_pack, mp.down_strip, dp.N, 0, dp.N, dp.K, kExl3DpBlocksPerItem);
        return true;
    }

    // Overlap next-layer Attn (gate_proj + q_proj + o_proj) strip dequant in dead d_mlp_g with MLP's final BCS P2P DMA!
    bool muse_tp2_try_predecode_attn_strips(const MuseLayerWeights& next_lw, int M, int q_dim, int D) {
        if (!muse_tp2_can_defer_q_and_gate(next_lw, next_lw.layer_idx, M, q_dim, D)) return false;
        const auto& gp = next_lw.gate_proj.exl3_parts[0];
        const auto& qp = next_lw.q_proj.exl3_parts[0];
        const auto& op = next_lw.o_proj.exl3_parts[0];
        const size_t gate_strip_bytes = ((size_t)gp.N * (size_t)gp.K + 63ULL) & ~63ULL;
        const size_t q_strip_bytes    = ((size_t)qp.N * (size_t)qp.K + 63ULL) & ~63ULL;
        const size_t o_strip_bytes    = ((size_t)op.N * (size_t)op.K + 63ULL) & ~63ULL;
        const size_t mlp_g_bytes      = (size_t)scratch_rows * (size_t)(2 * inter_local) * sizeof(uint16_t);
        if (gate_strip_bytes + q_strip_bytes + o_strip_bytes > mlp_g_bytes) return false;
        const int gslot = exl3_dp_i8_slot(gp.bits2);
        const int qslot = exl3_dp_i8_slot(qp.bits2);
        const int oslot = exl3_dp_i8_slot(op.bits2);
        if (gslot < 0 || qslot < 0 || oslot < 0) return false;
        void* gate_strip = d_mlp_g;
        void* q_strip    = static_cast<uint8_t*>(d_mlp_g) + gate_strip_bytes;
        void* o_strip    = static_cast<uint8_t*>(q_strip) + q_strip_bytes;
        const uint32_t g_blk = (uint32_t)((gp.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
        const uint32_t q_blk = (uint32_t)((qp.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
        const uint32_t o_blk = (uint32_t)((op.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(gslot)], (uint32_t)((gp.N + 127) / 128), g_blk, 1u, 128u, 1u, 1u,
                   gp.w_pack, gate_strip, gp.N, 0, gp.N, gp.K, kExl3DpBlocksPerItem);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(qslot)], (uint32_t)((qp.N + 127) / 128), q_blk, 1u, 128u, 1u, 1u,
                   qp.w_pack, q_strip, qp.N, 0, qp.N, qp.K, kExl3DpBlocksPerItem);
        rt->launch(exl3_dp.strip_i8[static_cast<size_t>(oslot)], (uint32_t)((op.N + 127) / 128), o_blk, 1u, 128u, 1u, 1u,
                   op.w_pack, o_strip, op.N, 0, op.N, op.K, kExl3DpBlocksPerItem);
        return true;
    }

    bool muse_tp2_can_defer_q_and_gate(
        const MuseLayerWeights& lw, int layer_idx, int M, int q_dim, int D
    ) const {
        if (muse_tp_overlap_req_slices() < 0) return false;
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || tp_bf16_prefill) return false;
        if (!use_bcs_ar || !rt->has_copy_engine() || tp_pack_local_dev == nullptr) return false;
        if (M < 1024 || M > tp_max_rows || D > 8192 || (D % 128) != 0 || q_dim > 4096 || (q_dim % 128) != 0 || q_dim > D) return false;
        if (lw.kv_q4 || lw.fused_qkvg || lw.lora_scale != 0.0f) return false;
        if (lw.o_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.o_proj.exl3_parts.size() != 1 || !exl3_dp_enabled) return false;
        if (lw.gate_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.gate_proj.exl3_parts.size() != 1) return false;
        if (lw.q_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.q_proj.exl3_parts.size() != 1) return false;
        const int gqa_n = (hkv_local > 0) ? (hq_local / hkv_local) : 0;
        if (!use_bf16_r64h4_prefill || !use_bf16_r16_prefill || gqa_n < 4 || (gqa_n % 4) != 0) return false;
        if (k_gqa_prefill_xmx_r64_h4_bc32 == nullptr || k_attn_sigmoid_gate_had128_actq_row == nullptr) return false;
        if (k_qk_norm_rope_kv_bf16 == nullptr) return false;
        if (k_tp2_ar_pack_i8_g128_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_post_pre_norm == nullptr) return false;

        const auto& opart = lw.o_proj.exl3_parts[0];
        if (opart.N != D || lw.o_proj.N != D || opart.col_offset != 0 || opart.K != q_dim) return false;
        const Exl3DpPath odp = exl3_dp_choose_layer(layer_idx, opart.bits2, M, opart.N, opart.K);
        if (odp != Exl3DpPath::StripInt8 || !exl3_dp.row_i8_enabled || exl3_dp.gemm_i8_row == nullptr) return false;
        if (exl3_dp_plan_strips(opart.N, opart.K, odp, M, exl3_dp.cores, exl3_dp.max_strip_bytes).num_strips != 1) return false;
        const int oslot = exl3_dp_i8_slot(opart.bits2);
        if (oslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(oslot)] == nullptr) return false;

        const auto& gpart = lw.gate_proj.exl3_parts[0];
        const auto& qpart = lw.q_proj.exl3_parts[0];
        if (gpart.N != q_dim || lw.gate_proj.N != q_dim || gpart.col_offset != 0 || gpart.K != D) return false;
        if (qpart.N != q_dim || lw.q_proj.N != q_dim || qpart.col_offset != 0 || qpart.K != D) return false;
        if (exl3_dp_choose_layer(layer_idx, gpart.bits2, M, gpart.N, gpart.K) != Exl3DpPath::StripInt8) return false;
        if (exl3_dp_choose_layer(layer_idx, qpart.bits2, M, qpart.N, qpart.K) != Exl3DpPath::StripInt8) return false;
        const int gslot = exl3_dp_i8_slot(gpart.bits2);
        const int qslot = exl3_dp_i8_slot(qpart.bits2);
        if (gslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(gslot)] == nullptr) return false;
        if (qslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(qslot)] == nullptr) return false;
        const size_t gate_strip_bytes = ((size_t)gpart.N * (size_t)gpart.K + 63ULL) & ~63ULL;
        const size_t q_strip_bytes    = ((size_t)qpart.N * (size_t)qpart.K + 63ULL) & ~63ULL;
        const size_t mlp_g_bytes = (size_t)scratch_rows * (size_t)(2 * inter_local) * sizeof(uint16_t);
        if (gate_strip_bytes + q_strip_bytes > mlp_g_bytes) return false;
        // o_proj input uses slot 2 (d_mlp_act, sx/xhat + 2*M) which is dead after full-M k_proj/v_proj!
        if ((size_t)inter_local * sizeof(uint16_t) < 2ULL * (size_t)D) return false;

        Tp2SliceRec recs[12];
        int n_slices = 0;
        size_t total_packed = 0;
        const int attn_max_nr   = (M <= 6144) ? std::min(M, 1536) : std::min(M, 2048);
        const int attn_min_tail = (M <= 6144) ? 768 : 512;
        if (!plan_tp2_tapered_slices(M, attn_max_nr, D, recs, 12, n_slices, total_packed, attn_min_tail)) return false;
        return (total_packed <= tp_pack_local_bytes && total_packed <= tp_slot_bytes);
    }

    // Wave-aligned Causal Sliced Attention (optional deferred q_proj + qk_norm_rope_kv + r64_h4 + gate_proj)
    // + SigmoidGate/H128/ActQ + o_proj GEMM + BCS P2P AllReduce + 1-Launch Contiguous Zero-d_h Sandwich Norm & 2-Way MLP ActQuant.
    // Moving q_proj + qk_norm_rope_kv + gate_proj inside the slice loop keeps d_q, d_attn_o, d_gate L2-hot
    // AND extends CCS behind BCS P2P DMA while wave-aligning o_proj (2048 rows -> gx=52*gy=8 = 13.0 exact full waves!).
    bool muse_tp2_sliced_attn_and_o_proj_ar(
        const MuseLayerWeights& lw, int layer_idx,
        void* kc, void* vc, int M, int sp_pos, int swa_win, float attn_scale,
        int q_dim, int D,
        const void* mlp_gate_suh = nullptr, const void* mlp_up_suh = nullptr, bool* out_mlp_prepped = nullptr,
        bool defer_q_and_gate = false,
        bool attn_strips_predecoded = false,
        bool predecode_mlp = false,
        bool* out_mlp_strips_predecoded = nullptr
    ) {
        if (out_mlp_prepped) *out_mlp_prepped = false;
        if (out_mlp_strips_predecoded) *out_mlp_strips_predecoded = false;
        if (muse_tp_overlap_req_slices() < 0) return false;
        if (opt.tp_size <= 1 || opt.tp_peer == nullptr || !opt.tp_peer->p2p || tp_bf16_prefill) return false;
        if (!use_bcs_ar || !rt->has_copy_engine() || tp_pack_local_dev == nullptr) return false;
        if (M < 1024 || M > tp_max_rows || D > 8192 || (D % 128) != 0 || q_dim > 4096 || (q_dim % 128) != 0) return false;
        if (lw.kv_q4 || lw.fused_qkvg || lw.lora_scale != 0.0f) return false;
        if (lw.o_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.o_proj.exl3_parts.size() != 1 || !exl3_dp_enabled) return false;
        const int gqa_n = (hkv_local > 0) ? (hq_local / hkv_local) : 0;
        if (!use_bf16_r64h4_prefill || !use_bf16_r16_prefill || gqa_n < 4 || (gqa_n % 4) != 0) return false;
        if (k_gqa_prefill_xmx_r64_h4_bc32 == nullptr || k_attn_sigmoid_gate_had128_actq_row == nullptr) return false;
        if (k_tp2_ar_pack_i8_g128_p2p == nullptr || k_tp2_ar_unpack_add_i8_g128_post_pre_norm == nullptr) return false;

        const auto& part = lw.o_proj.exl3_parts[0];
        if (part.N != D || lw.o_proj.N != D || part.col_offset != 0 || part.K != q_dim) return false;
        const Exl3DpPath dp = exl3_dp_choose_layer(layer_idx, part.bits2, M, part.N, part.K);
        if (dp != Exl3DpPath::StripInt8 || !exl3_dp.row_i8_enabled || exl3_dp.gemm_i8_row == nullptr) return false;
        const Exl3DpStripPlan plan = exl3_dp_plan_strips(part.N, part.K, dp, M, exl3_dp.cores, exl3_dp.max_strip_bytes);
        if (plan.num_strips != 1) return false;
        const int bslot = exl3_dp_i8_slot(part.bits2);
        if (bslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(bslot)] == nullptr) return false;

        int gslot = -1, qslot = -1;
        size_t gate_strip_bytes = 0, q_strip_bytes = 0;
        const size_t mlp_g_bytes = (size_t)scratch_rows * (size_t)(2 * inter_local) * sizeof(uint16_t);
        if (defer_q_and_gate) {
            if (q_dim > D || k_qk_norm_rope_kv_bf16 == nullptr) return false;
            if ((size_t)inter_local * sizeof(uint16_t) < 2ULL * (size_t)D) return false;
            if (lw.gate_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.gate_proj.exl3_parts.size() != 1) return false;
            if (lw.q_proj.fmt != MuseQuantFormat::EXL3_MUL1 || lw.q_proj.exl3_parts.size() != 1) return false;
            const auto& gp = lw.gate_proj.exl3_parts[0];
            const auto& qp = lw.q_proj.exl3_parts[0];
            if (gp.N != q_dim || lw.gate_proj.N != q_dim || gp.col_offset != 0 || gp.K != D) return false;
            if (qp.N != q_dim || lw.q_proj.N != q_dim || qp.col_offset != 0 || qp.K != D) return false;
            gslot = exl3_dp_i8_slot(gp.bits2);
            qslot = exl3_dp_i8_slot(qp.bits2);
            if (gslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(gslot)] == nullptr) return false;
            if (qslot < 0 || exl3_dp.strip_i8[static_cast<size_t>(qslot)] == nullptr) return false;
            gate_strip_bytes = ((size_t)gp.N * (size_t)gp.K + 63ULL) & ~63ULL;
            q_strip_bytes    = ((size_t)qp.N * (size_t)qp.K + 63ULL) & ~63ULL;
            if (gate_strip_bytes + q_strip_bytes > mlp_g_bytes) return false;
        }
        const size_t o_strip_bytes = ((size_t)part.N * (size_t)part.K + 63ULL) & ~63ULL;
        const bool use_predecoded_attn = defer_q_and_gate && attn_strips_predecoded &&
                                         (gate_strip_bytes + q_strip_bytes + o_strip_bytes <= mlp_g_bytes);

        auto pack_bytes_for = [&](int nr) -> size_t {
            return tp2_i8_g128_pack_bytes(nr, D);
        };
        Tp2SliceRec recs[12];
        int n_slices = 0;
        size_t total_packed = 0;
        const int attn_max_nr   = (M <= 6144) ? std::min(M, 1536) : std::min(M, 2048);
        const int attn_min_tail = (M <= 6144) ? 768 : 512;
        if (!plan_tp2_tapered_slices(M, attn_max_nr, D, recs, 12, n_slices, total_packed, attn_min_tail)) return false;
        if (total_packed > tp_pack_local_bytes || total_packed > tp_slot_bytes) return false;

        // Decode o_proj (13 MiB) and optional deferred gate_proj + q_proj (2x13 MiB in dead d_mlp_g) ONCE before slice 0,
        // or consume them directly when already pre-decoded during the previous layer's MLP final BCS P2P DMA!
        const Q4Exl3Part* gpart_ptr = nullptr;
        const Q4Exl3Part* qpart_ptr = nullptr;
        void* gate_strip = d_mlp_g;
        void* q_strip    = static_cast<uint8_t*>(d_mlp_g) + gate_strip_bytes;
        void* o_strip    = use_predecoded_attn ? (static_cast<uint8_t*>(q_strip) + q_strip_bytes) : exl3_dp_scratch.strip;
        uint32_t gate_gx = 0, q_gx = 0;
        const Exl3DpScratch gv0 = exl3_dp_i8_view(0, M, D);
        const Exl3DpScratch gv1 = exl3_dp_i8_view(1, M, D);
        // When defer_q_and_gate is active, gv0/gv1 live in d_xi8 + sx/xhat[0..2*M), while slot 2
        // (d_mlp_act + sx/xhat[2*M..3*M)) is completely dead after k_proj/v_proj -> zero-aliasing o_proj input!
        const Exl3DpScratch o_in = defer_q_and_gate ? exl3_dp_i8_view(2, M, D) : exl3_dp_scratch;
        if (!use_predecoded_attn) {
            const uint32_t blk_groups = (uint32_t)((part.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
            rt->launch(exl3_dp.strip_i8[static_cast<size_t>(bslot)], (uint32_t)((part.N + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                       part.w_pack, o_strip, part.N, 0, part.N, part.K, kExl3DpBlocksPerItem);
        }
        if (defer_q_and_gate) {
            gpart_ptr = &lw.gate_proj.exl3_parts[0];
            qpart_ptr = &lw.q_proj.exl3_parts[0];
            if (!use_predecoded_attn) {
                const uint32_t g_blk_groups = (uint32_t)((gpart_ptr->K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
                const uint32_t q_blk_groups = (uint32_t)((qpart_ptr->K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
                rt->launch(exl3_dp.strip_i8[static_cast<size_t>(qslot)], (uint32_t)((qpart_ptr->N + 127) / 128), q_blk_groups, 1u, 128u, 1u, 1u,
                           qpart_ptr->w_pack, q_strip, qpart_ptr->N, 0, qpart_ptr->N, qpart_ptr->K, kExl3DpBlocksPerItem);
                rt->launch(exl3_dp.strip_i8[static_cast<size_t>(gslot)], (uint32_t)((gpart_ptr->N + 127) / 128), g_blk_groups, 1u, 128u, 1u, 1u,
                           gpart_ptr->w_pack, gate_strip, gpart_ptr->N, 0, gpart_ptr->N, gpart_ptr->K, kExl3DpBlocksPerItem);
            }
            q_gx    = (uint32_t)((qpart_ptr->N + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
            gate_gx = (uint32_t)((gpart_ptr->N + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        }

        const uint64_t ep = ++tp_ar_seq;
        const int slot = (int)(ep & 1ULL);
        const uint32_t gx = (uint32_t)((part.N + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        const uint32_t attn_gy = (uint32_t)(hkv_local * (gqa_n / 4));
        const int kv_dim = hkv_local * cfg.head_dim;
        const bool do_actq2 = (mlp_gate_suh != nullptr && mlp_up_suh != nullptr &&
                               k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2 != nullptr);
        const Exl3DpScratch v0 = exl3_dp_i8_view(0, M, D);
        const Exl3DpScratch v1 = exl3_dp_i8_view(1, M, D);
        auto launch_attn_unpack = [&](int r_start, int r_count, size_t recv_off) {
            void* my_sl = static_cast<uint8_t*>(tp_recv_dev[slot]) + recv_off;
            const size_t row_off_b = (size_t)r_start * (size_t)D * sizeof(uint16_t);
            void* s_ptr = static_cast<uint8_t*>(d_sub_out) + row_off_b;
            void* r_ptr = static_cast<uint8_t*>(d_res)     + row_off_b;
            if (do_actq2) {
                const size_t a_off = (size_t)r_start * (size_t)D;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm_had128_actq2, (uint32_t)r_count, 1u, 1u, 256u, 1u, 1u,
                           my_sl, s_ptr, r_ptr, lw.post_attn_ln, lw.pre_ffn_ln,
                           mlp_gate_suh, mlp_up_suh,
                           static_cast<uint8_t*>(v0.a_i8) + a_off, static_cast<uint8_t*>(v1.a_i8) + a_off,
                           static_cast<float*>(v0.sx) + r_start, static_cast<float*>(v1.sx) + r_start,
                           static_cast<float*>(v0.xhat) + r_start, static_cast<float*>(v1.xhat) + r_start,
                           r_count, D, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else {
                void* n_ptr = static_cast<uint8_t*>(d_h) + row_off_b;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm, (uint32_t)r_count, 1u, 1u, 256u, 1u, 1u,
                           my_sl, s_ptr, r_ptr, lw.post_attn_ln, lw.pre_ffn_ln, n_ptr,
                           r_count, D, cfg.post_norm_eps, cfg.rms_norm_eps);
            }
        };

        void* peer_recv_bases[1] = {tp_peer_recv[slot]};
        core::TpBcsSliceOverlap<L0Runtime>(*rt, opt.tp_size).run(
            M, recs, n_slices, tp_pack_local_dev, peer_recv_bases, pack_bytes_for,
            [&](int /*si*/, const core::TpSliceRec& rec) {
                const int sr0 = rec.r0;
                const int nr  = rec.nr;
                const size_t q_off_b = (size_t)sr0 * (size_t)q_dim * sizeof(uint16_t);
                void* q_ptr    = defer_q_and_gate ? d_q    : (static_cast<uint8_t*>(d_q) + q_off_b);
                void* gate_ptr = defer_q_and_gate ? d_gate : (static_cast<uint8_t*>(d_gate) + q_off_b);
                void* sub_ptr  = static_cast<uint8_t*>(d_sub_out) + (size_t)sr0 * (size_t)D * sizeof(uint16_t);
                const uint32_t gy = (uint32_t)((nr + kExl3DpWgTileM - 1) / kExl3DpWgTileM);

                // 0. Optional deferred q_proj + QK-norm/RoPE/KV-store for [sr0, sr0+nr) -> L2-hot d_q[0..nr)!
                //    Causal mask only attends to positions <= sp_pos + sr0 + nr - 1, all written by slices 0..si!
                if (defer_q_and_gate) {
                    rt->launch(exl3_dp.gemm_i8_row, q_gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                               static_cast<uint8_t*>(gv0.a_i8) + (size_t)sr0 * (size_t)D,
                               static_cast<float*>(gv0.sx) + sr0,
                               static_cast<float*>(gv0.xhat) + sr0,
                               q_strip, qpart_ptr->svh, d_q,
                               nr, qpart_ptr->N, qpart_ptr->K, 0, q_dim, 0, 1);
                    const size_t kv_off_b = (size_t)sr0 * (size_t)kv_dim * sizeof(uint16_t);
                    if (cfg.head_dim == 128 && k_qk_norm_rope_kv_bf16_row_d128 != nullptr) {
                        rt->launch(k_qk_norm_rope_kv_bf16_row_d128, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u,
                                   d_q, static_cast<uint8_t*>(d_k) + kv_off_b, static_cast<uint8_t*>(d_v) + kv_off_b,
                                   kc, vc, nr, hq_local, hkv_local, sp_pos + sr0, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(k_qk_norm_rope_kv_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)nr, 1u, 64u, 1u, 1u,
                                   d_q, static_cast<uint8_t*>(d_k) + kv_off_b, static_cast<uint8_t*>(d_v) + kv_off_b,
                                   kc, vc, nr, hq_local, hkv_local, cfg.head_dim, sp_pos + sr0, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                }
                // 1. Causal GQA prefill for [sr0, sr0+nr) -> d_attn_o[0..nr) (L2-hot!)
                rt->launch(k_gqa_prefill_xmx_r64_h4_bc32,
                           ceil_div_u32(nr, 64u), attn_gy, 1u, 512u, 1u, 1u,
                           q_ptr, kc, vc, d_attn_o,
                           nr, hq_local, hkv_local, sp_pos + sr0, lw.ring_cap, swa_win, attn_scale);
                // 1b. Optional deferred gate_proj for [sr0, sr0+nr) -> d_gate[0..nr) (L2-hot for step 2 & extends CCS behind BCS!)
                if (defer_q_and_gate) {
                    rt->launch(exl3_dp.gemm_i8_row, gate_gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                               static_cast<uint8_t*>(gv1.a_i8) + (size_t)sr0 * (size_t)D,
                               static_cast<float*>(gv1.sx) + sr0,
                               static_cast<float*>(gv1.xhat) + sr0,
                               gate_strip, gpart_ptr->svh, d_gate,
                               nr, gpart_ptr->N, gpart_ptr->K, 0, q_dim, 0, 1);
                }
                // 2. Fused SigmoidGate + H128 + per-row INT8 act quant -> o_in.{a_i8, sx, xhat}[0..nr)
                ze_kernel_handle_t k_gate_pre = k_attn_sigmoid_gate_had128_actq_row_256
                                                    ? k_attn_sigmoid_gate_had128_actq_row_256
                                                    : k_attn_sigmoid_gate_had128_actq_row;
                rt->launch(k_gate_pre, (uint32_t)nr, 1u, 1u, 128u, 1u, 1u,
                           d_attn_o, gate_ptr, part.suh, o_in.a_i8,
                           o_in.sx, o_in.xhat, nr, q_dim);
                // 3+4. o_proj XMX GEMM + bit-exact TP2 AR per-128-group INT8 pack (256-GRF to avoid 128<->256 flush).
                void* pack_dst = static_cast<uint8_t*>(tp_pack_local_dev) + rec.byte_off;
                rt->launch(exl3_dp.gemm_i8_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                           o_in.a_i8, o_in.sx, o_in.xhat,
                           o_strip, part.svh, sub_ptr,
                           nr, part.N, part.K, 0, D, 0, 1);
                ze_kernel_handle_t k_pack_pre = k_tp2_ar_pack_i8_g128_p2p_256
                                                    ? k_tp2_ar_pack_i8_g128_p2p_256
                                                    : k_tp2_ar_pack_i8_g128_p2p;
                rt->launch(k_pack_pre, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u,
                           sub_ptr, pack_dst, nr, D);
            },
            [&] {
                // Hide the final slice's BCS P2P DMA completely behind CCS by pre-decoding MLP strips into dead d_mlp_g & d_mlp_act!
                if (predecode_mlp && do_actq2 && out_mlp_strips_predecoded != nullptr) {
                    *out_mlp_strips_predecoded = muse_tp2_try_predecode_mlp_strips(lw, layer_idx, M, D);
                }
            },
            [&] { launch_tp_barrier_peer(); },
            [&](int r_start, int r_count) { launch_attn_unpack(r_start, r_count, pack_bytes_for(r_start)); },
            [&](int /*si*/, const core::TpSliceRec& rec) { launch_attn_unpack(rec.r0, rec.nr, rec.byte_off); });
        if (do_actq2 && out_mlp_prepped) *out_mlp_prepped = true;
        return true;
    }

    // Zero-re-dequant full-strip row-sliced SwiGLU MLP (mlp_gate + mlp_up + silu_actq + mlp_down) + BCS P2P AllReduce
    // + Zero-d_h Sandwich Norm & 4-Way Next-Layer QKVG H128 ActQuant.
    // All 3 weight strips (gate, up, down) are decoded ONCE into existing scratch (d_mlp_g tail + d_mlp_act head, 0 extra VRAM!)
    // — or pre-decoded behind Attention's final BCS P2P DMA for zero tail stall!
    // Geometric tapering slices hide ~94% of the BCS P2P wire transfer behind the ~6.7 ms MLP CCS while keeping
    // each slice's A_i8 + B_panel <= 20.5 MiB (< 24 MiB L2) with 1 full-N gx=52/78 GEMM per slice!
    bool muse_tp2_sliced_mlp_and_down_ar(
        const MuseLayerWeights& lw, int layer_idx, int M, int D,
        void* next_input_ln,
        const void* const* qkvg_suhs = nullptr, bool* out_qkvg_prepped = nullptr,
        bool mlp_strips_predecoded = false,
        const MuseLayerWeights* next_lw_for_attn_predecode = nullptr,
        int next_q_dim = 0,
        bool* out_next_attn_strips_predecoded = nullptr
    ) {
        if (out_qkvg_prepped) *out_qkvg_prepped = false;
        if (out_next_attn_strips_predecoded) *out_next_attn_strips_predecoded = false;
        if (next_input_ln == nullptr && k_tp2_ar_unpack_add_i8_g128 == nullptr) return false;

        Tp2MlpStripPlan mp;
        if (!muse_tp2_plan_mlp_strips(lw, layer_idx, M, D, mp)) return false;

        const auto& gp = lw.mlp_gate.exl3_parts[0];
        const auto& up = lw.mlp_up.exl3_parts[0];
        const auto& dp = lw.mlp_down.exl3_parts[0];

        auto pack_bytes_for = [&](int nr) -> size_t {
            return tp2_i8_g128_pack_bytes(nr, D);
        };
        Tp2SliceRec recs[12];
        int n_slices = 0;
        size_t total_packed = 0;
        if (!plan_tp2_tapered_slices(M, mp.max_nr, D, recs, 12, n_slices, total_packed)) return false;
        if (total_packed > tp_pack_local_bytes || total_packed > tp_slot_bytes) return false;

        void* silu_sx   = static_cast<float*>(exl3_dp_scratch.sx)   + (size_t)2 * (size_t)M;
        void* silu_xhat = static_cast<float*>(exl3_dp_scratch.xhat) + (size_t)2 * (size_t)M;

        // Decode all 3 trellis weight matrices ONCE into scratch before slice 0 (unless already pre-decoded during Attn BCS tail!).
        if (!mlp_strips_predecoded) {
            const uint32_t gu_blk_groups   = (uint32_t)((D / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
            const uint32_t down_blk_groups = (uint32_t)((inter_local / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
            const uint32_t gu_strip_gx     = (uint32_t)((inter_local + 127) / 128);
            const uint32_t down_strip_gx   = (uint32_t)((D + 127) / 128);
            rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.gslot)], gu_strip_gx, gu_blk_groups, 1u, 128u, 1u, 1u,
                       gp.w_pack, mp.gate_strip, gp.N, 0, gp.N, gp.K, kExl3DpBlocksPerItem);
            rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.uslot)], gu_strip_gx, gu_blk_groups, 1u, 128u, 1u, 1u,
                       up.w_pack, mp.up_strip, up.N, 0, up.N, up.K, kExl3DpBlocksPerItem);
            rt->launch(exl3_dp.strip_i8[static_cast<size_t>(mp.dslot)], down_strip_gx, down_blk_groups, 1u, 128u, 1u, 1u,
                       dp.w_pack, mp.down_strip, dp.N, 0, dp.N, dp.K, kExl3DpBlocksPerItem);
        }

        const uint64_t ep = ++tp_ar_seq;
        const int slot = (int)(ep & 1ULL);
        const uint32_t gu_gx   = (uint32_t)((inter_local + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        const uint32_t down_gx = (uint32_t)((D + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        const Exl3DpScratch iv0 = exl3_dp_i8_view(0, M, D);
        const Exl3DpScratch iv1 = exl3_dp_i8_view(1, M, D);
        const bool do_actq4 = (next_input_ln != nullptr && qkvg_suhs != nullptr &&
                               k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4 != nullptr);
        const Exl3DpScratch ov0 = exl3_dp_i8_view(0, M, D);
        const Exl3DpScratch ov1 = exl3_dp_i8_view(1, M, D);
        const Exl3DpScratch ov2 = exl3_dp_i8_view(2, M, D);
        const Exl3DpScratch ov3 = exl3_dp_i8_view(3, M, D);
        auto launch_mlp_unpack = [&](int r_start, int r_count, size_t recv_off) {
            void* my_sl = static_cast<uint8_t*>(tp_recv_dev[slot]) + recv_off;
            const size_t row_off_b = (size_t)r_start * (size_t)D * sizeof(uint16_t);
            void* s_ptr = static_cast<uint8_t*>(d_sub_out) + row_off_b;
            void* r_ptr = static_cast<uint8_t*>(d_res)     + row_off_b;
            if (do_actq4) {
                const size_t a_off = (size_t)r_start * (size_t)D;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_cols_post_pre_norm_had128_actq4, (uint32_t)r_count, 1u, 1u, 256u, 1u, 1u,
                           my_sl, s_ptr, r_ptr, lw.post_ffn_ln, next_input_ln,
                           qkvg_suhs[0], qkvg_suhs[1], qkvg_suhs[2], qkvg_suhs[3],
                           static_cast<uint8_t*>(ov0.a_i8) + a_off, static_cast<uint8_t*>(ov1.a_i8) + a_off,
                           static_cast<uint8_t*>(ov2.a_i8) + a_off, static_cast<uint8_t*>(ov3.a_i8) + a_off,
                           static_cast<float*>(ov0.sx) + r_start, static_cast<float*>(ov1.sx) + r_start,
                           static_cast<float*>(ov2.sx) + r_start, static_cast<float*>(ov3.sx) + r_start,
                           static_cast<float*>(ov0.xhat) + r_start, static_cast<float*>(ov1.xhat) + r_start,
                           static_cast<float*>(ov2.xhat) + r_start, static_cast<float*>(ov3.xhat) + r_start,
                           r_count, D, /*strip_cols=*/D, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else if (next_input_ln != nullptr) {
                void* n_ptr = static_cast<uint8_t*>(d_h) + row_off_b;
                rt->launch(k_tp2_ar_unpack_add_i8_g128_post_pre_norm, (uint32_t)r_count, 1u, 1u, 256u, 1u, 1u,
                           my_sl, s_ptr, r_ptr, lw.post_ffn_ln, next_input_ln, n_ptr,
                           r_count, D, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else {
                rt->launch(k_tp2_ar_unpack_add_i8_g128, (uint32_t)r_count, 1u, 1u, 256u, 1u, 1u,
                           s_ptr, my_sl, r_count, D);
            }
        };

        void* peer_recv_bases[1] = {tp_peer_recv[slot]};
        core::TpBcsSliceOverlap<L0Runtime>(*rt, opt.tp_size).run(
            M, recs, n_slices, tp_pack_local_dev, peer_recv_bases, pack_bytes_for,
            [&](int /*si*/, const core::TpSliceRec& rec) {
                const int sr0 = rec.r0;
                const int nr  = rec.nr;
                const uint32_t gy = (uint32_t)((nr + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
                const size_t in_a_off = (size_t)sr0 * (size_t)D;
                void* sub_ptr = static_cast<uint8_t*>(d_sub_out) + (size_t)sr0 * (size_t)D * sizeof(uint16_t);

                // 1. mlp_gate & mlp_up -> mp.g_slice / mp.u_slice
                rt->launch(exl3_dp.gemm_i8_row, gu_gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                           static_cast<uint8_t*>(iv0.a_i8) + in_a_off,
                           static_cast<float*>(iv0.sx) + sr0,
                           static_cast<float*>(iv0.xhat) + sr0,
                           mp.gate_strip, gp.svh, mp.g_slice,
                           nr, gp.N, gp.K, 0, inter_local, 0, 1);
                rt->launch(exl3_dp.gemm_i8_row, gu_gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                           static_cast<uint8_t*>(iv1.a_i8) + in_a_off,
                           static_cast<float*>(iv1.sx) + sr0,
                           static_cast<float*>(iv1.xhat) + sr0,
                           mp.up_strip, up.svh, mp.u_slice,
                           nr, up.N, up.K, 0, inter_local, 0, 1);
                // 2. Fused register-only SiLU*Up + H128 + per-row INT8 ActQuant -> mp.silu_a_i8[0..nr)
                rt->launch(exl3_dp.prep_silu_i8_row_128_reg, (uint32_t)nr, 1u, 1u, 512u, 1u, 1u,
                           mp.g_slice, mp.u_slice, dp.suh, mp.silu_a_i8, silu_sx, silu_xhat, nr, inter_local);
                // 3+4. Full-N mlp_down XMX GEMM + bit-exact TP2 AR per-128-group INT8 pack (256-GRF to avoid 128<->256 flush).
                void* pack_dst = static_cast<uint8_t*>(tp_pack_local_dev) + rec.byte_off;
                rt->launch(exl3_dp.gemm_i8_row, down_gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                           mp.silu_a_i8, silu_sx, silu_xhat,
                           mp.down_strip, dp.svh, sub_ptr,
                           nr, dp.N, dp.K, 0, D, 0, 1);
                ze_kernel_handle_t k_pack_pre = k_tp2_ar_pack_i8_g128_p2p_256
                                                    ? k_tp2_ar_pack_i8_g128_p2p_256
                                                    : k_tp2_ar_pack_i8_g128_p2p;
                rt->launch(k_pack_pre, (uint32_t)nr, 1u, 1u, 256u, 1u, 1u,
                           sub_ptr, pack_dst, nr, D);
            },
            [&] {
                // Hide the final slice's BCS P2P DMA behind CCS by pre-decoding next layer's gate/q/o strips into dead d_mlp_g!
                if (do_actq4 && next_lw_for_attn_predecode != nullptr && out_next_attn_strips_predecoded != nullptr) {
                    *out_next_attn_strips_predecoded = muse_tp2_try_predecode_attn_strips(*next_lw_for_attn_predecode, M, next_q_dim, D);
                }
            },
            [&] { launch_tp_barrier_peer(); },
            [&](int r_start, int r_count) { launch_mlp_unpack(r_start, r_count, pack_bytes_for(r_start)); },
            [&](int /*si*/, const core::TpSliceRec& rec) { launch_mlp_unpack(rec.r0, rec.nr, rec.byte_off); });
        if (do_actq4 && out_qkvg_prepped) *out_qkvg_prepped = true;
        return true;
    }

    void launch_exl3_linear_bf16(const MuseLinear& lin, void* x, void* y, int M, int layer_idx, bool allow_xmx) {
        const bool use_dec = (M <= 16) || !allow_xmx;
        if (use_dec && lin.exl3_parts.size() == 1) {
            const auto& p0 = lin.exl3_parts[0];
            const Q4Exl3Part* qparts[1] = {&p0};
            void* qouts[1] = {y};
            if (exl3_quad_launch(*rt, exl3_sk, 1, qparts, x, d_exl3_a_f16, exl3_a_f16_bytes, qouts, M, 1)) {
                return;
            }
            if (p0.bits2 == 8 &&
                exl3_pair_b8_launch(*rt, exl3_sk, p0, nullptr,
                                    x, d_exl3_a_f16, exl3_a_f16_bytes, y, nullptr, M, 1)) {
                return;
            }
            if (p0.bits2 == 10 &&
                exl3_b10_ha_launch(*rt, exl3_sk, p0, nullptr,
                                   x, d_exl3_a_f16, exl3_a_f16_bytes, y, nullptr, M, 1)) {
                return;
            }
        }
        for (const auto& part : lin.exl3_parts) {
            const int slot = exl3_bits2_index(part.bits2);
            if (slot < 0) {
                throw std::runtime_error("MuseGlimmer: fail-closed invalid EXL3 bits2=" + std::to_string(part.bits2));
            }
            if (!use_dec && exl3_dp_enabled) {
                const Exl3DpPath dp = exl3_dp_choose_layer(layer_idx, part.bits2, M, part.N, part.K);
                if (dp != Exl3DpPath::Legacy) {
                    if (dp == Exl3DpPath::StripFp16) ensure_exl3_a_f16((size_t)M * (size_t)part.K * sizeof(uint16_t));
                    Exl3DpPart dpp;
                    dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = y;
                    dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                    dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                    exl3_dp_launch_part(*rt, exl3_dp, exl3_dp_scratch, dp, dpp);
                    continue;
                }
            }
            ensure_exl3_a_f16((size_t)M * (size_t)part.K * sizeof(uint16_t));
            rt->launch(k_exl3_in_f16, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                       x, part.suh, d_exl3_a_f16, M, part.K);
            if (use_dec) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int nm = std::min(16, M - r0);
                    const uint8_t* a_ptr = static_cast<const uint8_t*>(d_exl3_a_f16) +
                                           (size_t)r0 * (size_t)part.K * sizeof(uint16_t);
                    uint8_t* y_ptr = static_cast<uint8_t*>(y) +
                                     (size_t)r0 * (size_t)part.N * sizeof(uint16_t);
                    exl3_dense_dec_launch(*rt, exl3_sk, k_exl3_dense_dec[(size_t)slot], part.bits2,
                                          a_ptr, part.w_pack, part.svh, y_ptr, nm, part.N, part.K, 1, false);
                }
            } else {
                // exl3_mul1_dense_pre_f16_b* tiles 128 output rows per WG with 128 work-items (8 SGs),
                // matching gemma4/llama/qwen3_hybrid/deepseek_v41/inkling2.
                rt->launch(k_exl3_dense_pre_f16[(size_t)slot], (uint32_t)((part.N + 127) / 128),
                           (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                           d_exl3_a_f16, part.w_pack, part.svh, y, M, part.N, part.K, 1);
            }
        }
    }

    // L2-Strip Dequant-Once helper for FRACTIONAL_Q4 exact QAT INT8 (367 TOPS, M > xmx_m32_max).
    // muse_q4_strip_columns() picks the strip width that fills whole rounds of work-groups on this GPU.
    void launch_q4_l2strip_bf16(const MuseLinear& lin, void* x, void* y, int M, bool reuse_act) {
        if (!d_q4_strip) d_q4_strip = rt->alloc_device(muse_q4_strip_buffer_bytes(q4_strip_cap_bytes), 64);
        const int K = lin.K;
        const int N = lin.N;
        if (!reuse_act) {
            rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                       x, d_xi8, d_xsc, d_xgsum, M, K);
        }
        const int strip_n = muse_q4_strip_columns(M, N, K, gpu_xe_cores, q4_strip_cap_bytes);
        const uint32_t gy_dq = (uint32_t)(K / 256);
        for (int nb = 0; nb < N; nb += strip_n) {
            const int nc = std::min(strip_n, N - nb);
            if (lin.q4_t16) {
                rt->launch(k_q4_t16s_strip_dequant_i8, ceil_div_u32(nc, 64), gy_dq, 1, 64, 1, 1,
                           lin.w_dev, d_q4_strip, nb, nc, K);
            } else {
                rt->launch(k_q4_strip_dequant_i8, ceil_div_u32(nc, 64), gy_dq, 1, 64, 1, 1,
                           lin.w_dev, lin.sc_dev, lin.off_dev, d_q4_strip, nb, nc, K, N);
            }
            if (muse_q4_strip_small_groups(M, nc, gpu_xe_cores)) {
                rt->launch(k_dp_gemm_i8_sm, ceil_div_u32(nc, 128), ceil_div_u32(M, 64), 1, 128, 1, 1,
                           d_xi8, d_xsc, d_xgsum, d_q4_strip, y, M, nc, K, N, nb);
            } else {
                rt->launch(k_dp_gemm_i8, ceil_div_u32(nc, 128), ceil_div_u32(M, 128), 1, 256, 1, 1,
                           d_xi8, d_xsc, d_xgsum, d_q4_strip, y, M, nc, K, N, nb);
            }
        }
    }

    // L2-Strip Dequant-Once helper for NVFP4 (gs=16) BF16 XMX (M > 16, K % 128 == 0, N % 16 == 0).
    // Reuses d_q4_strip (zero extra VRAM) and dynamically sizes strip_n against the PANEL_M=4 A_bf16 panel.
    void launch_nvfp4_l2strip_bf16(const MuseLinear& lin, void* x, void* y, int M) {
        const int K = lin.K;
        const int N = lin.N;
        const size_t a_panel_bytes = (size_t)std::min(M, 512) * (size_t)K * sizeof(uint16_t);
        const size_t avail = (q4_l2_target_bytes > a_panel_bytes) ? (q4_l2_target_bytes - a_panel_bytes) : q4_strip_min_bytes;
        const size_t strip_budget = std::max(q4_strip_min_bytes, std::min(q4_strip_cap_bytes, avail));
        int strip_n = (int)(strip_budget / ((size_t)K * sizeof(uint16_t)));
        strip_n = std::max(128, (strip_n / 128) * 128);
        const uint32_t gy_dq = (uint32_t)(K / 128);
        for (int nb = 0; nb < N; nb += strip_n) {
            const int nc = std::min(strip_n, N - nb);
            rt->launch(k_nvfp4_strip_dequant_bf16, ceil_div_u32(nc, 64), gy_dq, 1, 64, 1, 1,
                       lin.w_dev, lin.sc_dev, lin.sc2, d_q4_strip, nb, nc, K);
            if (M <= 768 && nc <= 768) {
                rt->launch(k_nvfp4_dp_gemm_bf16_sm, ceil_div_u32(nc, 128), ceil_div_u32(M, 64), 1, 128, 1, 1,
                           x, d_q4_strip, y, M, nc, K, N, nb);
            } else {
                rt->launch(k_nvfp4_dp_gemm_bf16, ceil_div_u32(nc, 128), ceil_div_u32(M, 128), 1, 256, 1, 1,
                           x, d_q4_strip, y, M, nc, K, N, nb);
            }
        }
    }

    // Dispatch linear projection y[M, N] = x[M, K] @ W[N, K]^T -> BF16.
    // Unified 0-ULP ndiff=0 exact QAT INT8 path for FRACTIONAL_Q4 (K % 256 == 0, N % 16 == 0):
    //   M == 1   -> mg_q4_gemv_2r_i8_bf16 (2 rows/SG, ~95-98% MBU, exact int32 group dot)
    //   M = 2..16-> mg_q4_xmx_m16_i8_bf16 (1-launch 128-GRF register-unpack XMX, 0 SLM, 0-ULP exact with M=1!)
    //   M > 16   -> 16 MiB L2-Strip exact QAT INT8 mg_dp_gemm_sc_i8
    // Tiled weights (lin.q4_t16) take mg_q4_t16s_gemv_i8_bf16 (M = 1), mg_q4_t16s_xmx_m8x2_i8_bf16 (M <= 16),
    // mg_q4_t16s_xmx_m16_i8_bf16 (M <= xmx_tiled_max) and the tiled strip dequant above that: same integer dots, same FP32
    // order, same output bits.
    void launch_linear_bf16(const MuseLinear& lin, void* x, void* y, int M,
                            int layer_idx, const char* prof_name,
                            bool reuse_act_i8 = false, bool allow_xmx = true) {
        const int K = lin.K;
        const int N = lin.N;
        const bool use_xmx = allow_xmx && (M >= 5);
        rt->ts_project(M, layer_idx, prof_name, [&] { return lin.weight_bytes; }, [&] {
            if (lin.is_xefitq() && xefitq) {
                xefitq->launch_linear(*rt, lin.xefitq_id, x, y, M, N);
            } else if (lin.fmt == MuseQuantFormat::EXL3_MUL1) {
                launch_exl3_linear_bf16(lin, x, y, M, layer_idx, allow_xmx);
            } else if (lin.fmt == MuseQuantFormat::FRACTIONAL_Q4) {
                if (lin.q4_t16) {
                    if (M > xmx_tiled_max) {
                        launch_q4_l2strip_bf16(lin, x, y, M, reuse_act_i8);
                        return;
                    }
                    if (!reuse_act_i8) {
                        rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                   x, d_xi8, d_xsc, d_xgsum, M, K);
                    }
                    if (M == 1 && K <= 32768) {
                        rt->launch(k_q4_t16s_gemv_i8_bf16, ceil_div_u32(N, 16), 1, 1, 128, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lin.w_dev, y, M, K, N);
                    } else if (M > 16) {
                        rt->launch(k_q4_t16s_xmx_m16_i8_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 16), 1, 64, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lin.w_dev, y, M, K, N);
                    } else {
                        rt->launch(k_q4_t16s_xmx_m8x2_i8_bf16, ceil_div_u32(N, 32), 1, 1, 64, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lin.w_dev, y, M, K, N);
                    }
                } else if (!use_xmx_bf16 && !use_bf16_act && (K % 256) == 0 && (N % 16) == 0) {
                    if (M == 1) {
                        if (!reuse_act_i8) {
                            rt->launch(k_act_quant_i8, 1, 1, 1, 256, 1, 1,
                                       x, d_xi8, d_xsc, d_xgsum, 1, K);
                        }
                        rt->launch(k_q4_gemv_2r_i8_bf16, ceil_div_u32(N, 16), 1, 1, 128, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, 1, K, N);
                    } else if (M <= 16) {
                        if (!reuse_act_i8) {
                            rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                       x, d_xi8, d_xsc, d_xgsum, M, K);
                        }
                        const bool use_sk = use_q4_xmx_splitk();
                        if (use_sk && K >= 6656 && N >= 16384 && (K / 256) >= 8) {
                            rt->launch(k_q4_xmx_m16_sk8_i8_bf16, ceil_div_u32(N, 16), ceil_div_u32(M, 16), 1, 128, 1, 1,
                                       d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                        } else if (use_sk && (K / 256) >= 4) {
                            rt->launch(k_q4_xmx_m16_sk4_i8_bf16, ceil_div_u32(N, 16), ceil_div_u32(M, 16), 1, 64, 1, 1,
                                       d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                        } else {
                            rt->launch(k_q4_xmx_m16_i8_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 16), 1, 64, 1, 1,
                                       d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                        }
                    } else if (M <= xmx_m32_max) {
                        if (!reuse_act_i8) {
                            rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                       x, d_xi8, d_xsc, d_xgsum, M, K);
                        }
                        if (use_q4_xmx_splitk() && (K / 256) >= 8) {
                            rt->launch(k_q4_xmx_m32_sk8_i8_bf16, ceil_div_u32(N, 16), ceil_div_u32(M, 32), 1, 128, 1, 1,
                                       d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                        } else {
                            rt->launch(k_q4_xmx_m32_i8_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                                       d_xi8, d_xsc, d_xgsum, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                        }
                    } else {
                        launch_q4_l2strip_bf16(lin, x, y, M, reuse_act_i8);
                    }
                } else if (!use_xmx) {
                    rt->launch(k_q4_gemv_bf16, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                } else {
                    rt->launch(k_q4_gemm_xmx_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.off_dev, y, M, K, N);
                }
            } else if (lin.fmt == MuseQuantFormat::NVFP4) {
                const bool aligned_32 = (K % 32) == 0 && (N % 16) == 0;
                const bool aligned_128 = (K % 128) == 0 && (N % 16) == 0;
                if (M == 1 || !allow_xmx) {
                    rt->launch(k_nvfp4_gemv_bf16, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.sc2, y, M, K, N);
                } else if (M <= 64 && aligned_32) {
                    rt->launch(k_nvfp4_xmx_m16_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 16), 1, 64, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.sc2, y, M, K, N);
                } else if (aligned_128 && allow_xmx) {
                    launch_nvfp4_l2strip_bf16(lin, x, y, M);
                } else if (use_xmx) {
                    rt->launch(k_nvfp4_gemm_xmx_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.sc2, y, M, K, N);
                } else {
                    rt->launch(k_nvfp4_gemv_bf16, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lin.w_dev, lin.sc_dev, lin.sc2, y, M, K, N);
                }
            } else {
                if (!use_xmx || (K % 32) != 0) {
                    rt->launch(k_bf16_gemv_bf16, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lin.w_dev, y, M, K, N);
                } else {
                    rt->launch(k_bf16_gemm_xmx_bf16, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                               x, lin.w_dev, y, M, K, N);
                }
            }
        });
    }

    // Dispatch LM head logits[M, N] FP32 with fused out_mult & softcap (0-ULP ndiff=0 across M=1 and M=2..16!).
    void launch_lm_head_f32(void* x, void* logits_out, int M, float out_mult, float softcap,
                            bool allow_xmx = true, bool skip_exl3_scale_softcap = false) {
        const int K = lm_head.K;
        const int N = lm_head.N;
        rt->ts_project(M, -1, "lm_head", [&] { return lm_head.weight_bytes; }, [&] {
            if (lm_head.fmt == MuseQuantFormat::FRACTIONAL_Q4) {
                if (!use_xmx_bf16 && !use_bf16_act && (K % 256) == 0 && (N % 16) == 0) {
                    rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                               x, d_xi8, d_xsc, d_xgsum, M, K);
                    if (M == 1) {
                        rt->launch(k_q4_gemv_2r_i8_f32, ceil_div_u32(N, 16), 1, 1, 128, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev,
                                   logits_out, 1, K, N, out_mult, softcap);
                    } else if (M <= 16) {
                        rt->launch(k_q4_xmx_m16_i8_f32, ceil_div_u32(N, 64), ceil_div_u32(M, 16), 1, 64, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev,
                                   logits_out, M, K, N, out_mult, softcap);
                    } else if (use_q4_xmx_splitk() && (K / 256) >= 4) {
                        rt->launch(k_q4_xmx_m32_sk4_i8_f32, ceil_div_u32(N, 16), ceil_div_u32(M, 32), 1, 64, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev,
                                   logits_out, M, K, N, out_mult, softcap);
                    } else {
                        rt->launch(k_q4_xmx_m32_i8_f32, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                                   d_xi8, d_xsc, d_xgsum, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev,
                                   logits_out, M, K, N, out_mult, softcap);
                    }
                } else if (M == 1 || !allow_xmx) {
                    rt->launch(k_q4_gemv_f32, ceil_div_u32(N, 16), 1, 1, 128, 1, 1,
                               x, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev, logits_out,
                               M, K, N, out_mult, softcap);
                } else {
                    rt->launch(k_q4_gemm_xmx_f32, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1,
                               x, lm_head.w_dev, lm_head.sc_dev, lm_head.off_dev, logits_out,
                               M, K, N, out_mult, softcap);
                }
            } else if (lm_head.fmt == MuseQuantFormat::NVFP4) {
                if (M >= 2 && (K % 32) == 0 && (N % 16) == 0) {
                    rt->launch(k_nvfp4_xmx_m16_f32, ceil_div_u32(N, 64), ceil_div_u32(M, 16), 1, 64, 1, 1,
                               x, lm_head.w_dev, lm_head.sc_dev, lm_head.sc2, logits_out,
                               M, K, N, out_mult, softcap);
                } else {
                    rt->launch(k_nvfp4_gemv_f32, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lm_head.w_dev, lm_head.sc_dev, lm_head.sc2, logits_out,
                               M, K, N, out_mult, softcap);
                }
            } else if (lm_head.fmt == MuseQuantFormat::EXL3_MUL1) {
                const auto& part = lm_head.exl3_parts[0];
                const int slot = exl3_bits2_index(part.bits2);
                if (slot < 0 || k_exl3_lmhead_dec[(size_t)slot] == nullptr) {
                    throw std::runtime_error("MuseGlimmer: fail-closed EXL3 lm_head bits2=" +
                                             std::to_string(part.bits2) + " has no FP32 kernel");
                }
                void* raw_dst = (part.N != N && d_logits_exl3_pad != nullptr) ? d_logits_exl3_pad : logits_out;
                const bool use_lmh_ha = (part.bits2 == 12 && exl3_sk.pair_b8_enabled &&
                                         exl3_sk.pair_rot_asum != nullptr && exl3_sk.lmhead_b12_ha != nullptr &&
                                         exl3_sk.pair_asum != nullptr &&
                                         (size_t)std::min(16, M) * (size_t)part.K * sizeof(uint16_t) <= exl3_a_f16_bytes);
                if (use_lmh_ha) {
                    for (int r0 = 0; r0 < M; r0 += 16) {
                        const int nm = std::min(16, M - r0);
                        const uint8_t* x_ptr = static_cast<const uint8_t*>(x) +
                                               (size_t)r0 * (size_t)part.K * sizeof(uint16_t);
                        uint8_t* dst_ptr = static_cast<uint8_t*>(raw_dst) +
                                           (size_t)r0 * (size_t)part.N * sizeof(float);
                        rt->launch(exl3_sk.pair_rot_asum, (uint32_t)nm, 1u, 1u, 512u, 1u, 1u,
                                   x_ptr, part.suh, part.suh, d_exl3_a_f16, exl3_sk.pair_asum, nm, part.K);
                        rt->launch(exl3_sk.lmhead_b12_ha, (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                                   d_exl3_a_f16, exl3_sk.pair_asum, part.w_pack, part.svh, dst_ptr, nm, part.N, part.K, 1);
                    }
                } else {
                    ensure_exl3_a_f16((size_t)M * (size_t)part.K * sizeof(uint16_t));
                    rt->launch(k_exl3_in_f16, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                               x, part.suh, d_exl3_a_f16, M, part.K);
                    for (int r0 = 0; r0 < M; r0 += 16) {
                        const int nm = std::min(16, M - r0);
                        const uint8_t* a_ptr = static_cast<const uint8_t*>(d_exl3_a_f16) +
                                               (size_t)r0 * (size_t)part.K * sizeof(uint16_t);
                        uint8_t* dst_ptr = static_cast<uint8_t*>(raw_dst) +
                                           (size_t)r0 * (size_t)part.N * sizeof(float);
                        exl3_dense_dec_launch(*rt, exl3_sk, k_exl3_lmhead_dec[(size_t)slot], part.bits2,
                                              a_ptr, part.w_pack, part.svh, dst_ptr, nm, part.N, part.K, 1, true);
                    }
                }
                if (skip_exl3_scale_softcap) {
                    if (lora_lmhead.active() && lora_lmhead_scale != 0.0f) {
                        launch_lora_lmhead(x, raw_dst, M, part.N);
                    }
                } else if (raw_dst != logits_out || out_mult != 1.0f || softcap > 0.0f) {
                    if (lora_lmhead.active() && lora_lmhead_scale != 0.0f) {
                        launch_lora_lmhead(x, raw_dst, M, part.N);
                    }
                    rt->launch(k_logit_scale_softcap_f32, ceil_div_u32(N, 1024), (uint32_t)M, 1u, 256u, 1u, 1u,
                               raw_dst, logits_out, M, N, part.N, out_mult, softcap);
                } else if (lora_lmhead.active() && lora_lmhead_scale != 0.0f) {
                    launch_lora_lmhead(x, logits_out, M, N);
                }
            } else {
                const bool use_bf16_xmx = !no_bf16_lmhead_xmx &&
                                          k_lm_head_bf16_xmx_f32 != nullptr &&
                                          M >= 2 && (K % 32) == 0 && lm_head.w_dev != nullptr;
                if (use_bf16_xmx) {
                    const bool has_lora_lm = lora_lmhead.active() && lora_lmhead_scale != 0.0f;
                    const bool direct_softcap = !skip_exl3_scale_softcap && !has_lora_lm && out_mult == 1.0f;
                    rt->launch(k_lm_head_bf16_xmx_f32, ceil_div_u32(N, 128), ceil_div_u32(M, 32), 1u, 64u, 1u, 1u,
                               x, lm_head.w_dev, logits_out, M, N, K, direct_softcap ? softcap : 0.0f);
                    if (has_lora_lm) {
                        launch_lora_lmhead(x, logits_out, M, N);
                    }
                    if (!skip_exl3_scale_softcap && !direct_softcap && (out_mult != 1.0f || softcap > 0.0f)) {
                        rt->launch(k_logit_scale_softcap_f32, ceil_div_u32(N, 1024), (uint32_t)M, 1u, 256u, 1u, 1u,
                                   logits_out, logits_out, M, N, N, out_mult, softcap);
                    }
                } else {
                    rt->launch(k_bf16_gemv_f32, ceil_div_u32(N, 8), 1, 1, 128, 1, 1,
                               x, lm_head.w_dev, logits_out, M, K, N, out_mult, softcap);
                    if (lora_lmhead.active() && lora_lmhead_scale != 0.0f) {
                        launch_lora_lmhead(x, logits_out, M, N);
                    }
                }
            }
            if ((lm_head.fmt == MuseQuantFormat::FRACTIONAL_Q4 || lm_head.fmt == MuseQuantFormat::NVFP4) &&
                lora_lmhead.active() && lora_lmhead_scale != 0.0f) {
                launch_lora_lmhead(x, logits_out, M, N);
            }
        });
    }

    bool can_use_exl3_strided_top64(float out_mult, float softcap) const noexcept {
        return lm_head.fmt == MuseQuantFormat::EXL3_MUL1 && !lm_head.exl3_parts.empty() &&
               out_mult > 0.0f && softcap >= 0.0f &&
               k_top64_s1_strided != nullptr && k_top64_s2_scaled != nullptr &&
               v_local >= kTop64Parts * 64;
    }

    bool can_use_bf16_xmx_strided_top64(int M, float out_mult, float softcap) const noexcept {
        return lm_head.fmt != MuseQuantFormat::FRACTIONAL_Q4 &&
               lm_head.fmt != MuseQuantFormat::NVFP4 &&
               lm_head.fmt != MuseQuantFormat::EXL3_MUL1 &&
               !no_bf16_lmhead_xmx && k_lm_head_bf16_xmx_f32 != nullptr &&
               lm_head.w_dev != nullptr && M >= 2 && (lm_head.K % 32) == 0 &&
               (out_mult != 1.0f || softcap > 0.0f) &&
               out_mult > 0.0f && softcap >= 0.0f &&
               k_top64_s1_strided != nullptr && k_top64_s2_scaled != nullptr &&
               v_local >= kTop64Parts * 64;
    }

    // Fused LM-head + top-64 path: on EXL3 & BF16-XMX skips full-vocab mg_logit_scale_softcap_f32 (25.86 MB DRAM R/W +
    // 3.23M tanh() per 16-row step) by reading raw logits directly in stage-1 and scaling only the 64 winners.
    void launch_lm_head_top64_f32(void* x, int M, float out_mult, float softcap, bool allow_xmx = true) {
        if (can_use_exl3_strided_top64(out_mult, softcap)) {
            const auto& part = lm_head.exl3_parts[0];
            void* raw_dst = (part.N != lm_head.N && d_logits_exl3_pad != nullptr) ? d_logits_exl3_pad : d_logits;
            launch_lm_head_f32(x, d_logits, M, out_mult, softcap, allow_xmx, /*skip_exl3_scale_softcap=*/true);
            const int n_parts = (M > 4) ? 16 : kTop64Parts;
            rt->launch(k_top64_s1_strided, (uint32_t)n_parts, (uint32_t)M, 1, 64, 1, 1,
                       raw_dst, d_top64_part_ids, d_top64_part_vals, M, v_local, part.N, n_parts);
            rt->launch(k_top64_s2_scaled, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_top64_part_ids, d_top64_part_vals, d_top64_ids, d_top64_vals,
                       M, n_parts, out_mult, softcap);
            last_logits_raw_exl3 = true;
            last_logits_raw_bf16 = false;
        } else if (can_use_bf16_xmx_strided_top64(M, out_mult, softcap)) {
            launch_lm_head_f32(x, d_logits, M, out_mult, softcap, allow_xmx, /*skip_exl3_scale_softcap=*/true);
            rt->launch(k_top64_s1_strided, (uint32_t)kTop64Parts, (uint32_t)M, 1, 64, 1, 1,
                       d_logits, d_top64_part_ids, d_top64_part_vals, M, v_local, lm_head.N, kTop64Parts);
            rt->launch(k_top64_s2_scaled, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_top64_part_ids, d_top64_part_vals, d_top64_ids, d_top64_vals,
                       M, kTop64Parts, out_mult, softcap);
            last_logits_raw_exl3 = false;
            last_logits_raw_bf16 = true;
        } else {
            launch_lm_head_f32(x, d_logits, M, out_mult, softcap, allow_xmx, false);
            launch_top64_f32(d_logits, M, v_local);
            last_logits_raw_exl3 = false;
            last_logits_raw_bf16 = false;
        }
    }

    void ensure_lora_scratch(int M) {
        if (lora_max_rank <= 0 || M <= lora_h_cap_rows) return;
        const int cap = std::max(M, std::max(64, lora_h_cap_rows * 2));
        if (d_lora_h != nullptr) {
            rt->sync();
            rt->free_device(d_lora_h, (size_t)lora_h_cap_rows * (size_t)lora_max_rank * sizeof(float));
        }
        d_lora_h = rt->alloc_device((size_t)cap * (size_t)lora_max_rank * sizeof(float));
        lora_h_cap_rows = cap;
    }

    void launch_lora_apply(const MuseLayerWeights::LoraDevProj& proj, const void* x, void* dst,
                           int M, int dst_stride, int col_offset, float scale, int xefitq_id = -1) {
        if (!proj.active() || scale == 0.0f) return;
        ensure_lora_scratch(M);
        if (k_lora_a_proj_m8 != nullptr) {
            rt->launch(k_lora_a_proj_m8, (uint32_t)proj.rank, (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u,
                       x, proj.a, d_lora_h, M, proj.in_dim, proj.rank);
        } else {
            rt->launch(k_lora_a_proj, (uint32_t)proj.rank, (uint32_t)M, 1u, 16u, 1u, 1u,
                       x, proj.a, d_lora_h, M, proj.in_dim, proj.rank);
        }
        if (xefitq_id >= 0 && xefitq && xefitq->kernels.k_lora_merge &&
            dst_stride == proj.out_dim && col_offset == 0) {
            auto it = xefitq->lora_gpu.find(xefitq_id);
            if (it != xefitq->lora_gpu.end() && it->second.d_b_mat() != nullptr) {
                xefitq_v4_launch_lora_merge(*rt, xefitq->kernels, dst, it->second.d_b_mat(), d_lora_h,
                                            nullptr, dst, M, proj.out_dim, proj.rank, scale, /*h_mode=*/0);
                return;
            }
        }
        if (k_lora_b_add_bt_m8 != nullptr) {
            rt->launch(k_lora_b_add_bt_m8, (uint32_t)((proj.out_dim + 255) / 256), (uint32_t)((M + 7) / 8), 1u, 256u, 1u, 1u,
                       dst, proj.bt, d_lora_h, M, dst_stride, col_offset, proj.out_dim, proj.rank, scale);
        } else {
            rt->launch(k_lora_b_add, (uint32_t)((proj.out_dim + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                       dst, proj.bt, d_lora_h, M, dst_stride, col_offset, proj.out_dim, proj.rank, scale);
        }
    }

    void launch_lora_lmhead(const void* x, void* logits_f32, int M, int logit_stride) {
        if (!lora_lmhead.active() || lora_lmhead_scale == 0.0f) return;
        ensure_lora_scratch(M);
        if (k_lora_a_proj_m8 != nullptr) {
            rt->launch(k_lora_a_proj_m8, (uint32_t)lora_lmhead.rank, (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u,
                       x, lora_lmhead.a, d_lora_h, M, lora_lmhead.in_dim, lora_lmhead.rank);
        } else {
            rt->launch(k_lora_a_proj, (uint32_t)lora_lmhead.rank, (uint32_t)M, 1u, 16u, 1u, 1u,
                       x, lora_lmhead.a, d_lora_h, M, lora_lmhead.in_dim, lora_lmhead.rank);
        }
        if (logit_stride == lora_lmhead.out_dim) {
            rt->launch(k_lora_lmh_add, (uint32_t)((lora_lmhead.out_dim + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                       logits_f32, lora_lmhead.bt, d_lora_h, M, lora_lmhead.out_dim, lora_lmhead.rank, lora_lmhead_scale);
        } else {
            for (int r = 0; r < M; ++r) {
                auto* dst_r = static_cast<float*>(logits_f32) + (size_t)r * (size_t)logit_stride;
                auto* h_r = static_cast<float*>(d_lora_h) + (size_t)r * (size_t)lora_lmhead.rank;
                rt->launch(k_lora_lmh_add, (uint32_t)((lora_lmhead.out_dim + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                           dst_r, lora_lmhead.bt, h_r, 1, lora_lmhead.out_dim, lora_lmhead.rank, lora_lmhead_scale);
            }
        }
    }

    void load_lora_adapter_if_requested() {
        const char* lora_dir_env = std::getenv("XE_LORA");
        if (!lora_dir_env || lora_dir_env[0] == '\0') return;
        if (opt.tp_size > 1 || lb != 0 || le != cfg.num_hidden_layers) {
            throw std::runtime_error("Fail-closed: MuseGlimmer --lora currently supports single GPU only");
        }
        float user_scale = 1.0f;
        if (const char* sc_env = std::getenv("XE_LORA_SCALE")) {
            if (sc_env[0] != '\0') user_scale = std::stof(sc_env);
        }
        MuseLoraModelSpec spec;
        spec.hidden_size = cfg.hidden_size;
        spec.num_layers = cfg.num_hidden_layers;
        spec.num_heads = cfg.num_attention_heads;
        spec.num_kv_heads = cfg.num_key_value_heads;
        spec.head_dim = cfg.head_dim;
        spec.intermediate_size = cfg.intermediate_size;
        spec.vocab_size = cfg.vocab_size;

        const MuseLoraAdapter adapter = load_muse_lora_adapter(lora_dir_env, spec, user_scale);
        mod_q4_lora = rt->load_module(opt.kernel_dir, "qwen4_ops",
                                      "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        k_lora_a_proj      = rt->try_get_kernel(mod_q4_lora, "q4_lora_a_proj_bf16_f32");
        k_lora_a_proj_m8   = rt->try_get_kernel(mod_q4_lora, "q4_lora_a_proj_m8_bf16_f32");
        k_lora_b_add       = rt->try_get_kernel(mod_q4_lora, "q4_lora_b_add_f32_bf16");
        k_lora_b_add_bt_m8 = rt->try_get_kernel(mod_q4_lora, "q4_lora_b_add_bt_m8_f32_bf16");
        k_lora_lmh_add     = rt->try_get_kernel(mod_q4_lora, "q4_lora_lmhead_add_f32");
        if ((!k_lora_a_proj_m8 && !k_lora_a_proj) || (!k_lora_b_add_bt_m8 && !k_lora_b_add)) {
            throw std::runtime_error("Fail-closed: --lora needs q4_lora_* kernels in qwen4_ops");
        }
        if (adapter.has_lm_head && !k_lora_lmh_add) {
            throw std::runtime_error("Fail-closed: --lora with lm_head needs q4_lora_lmhead_add_f32 in qwen4_ops");
        }
        lora_max_rank = adapter.rank;
        size_t lora_bytes = 0;
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            std::vector<std::vector<float>> bt_hold;
            bt_hold.reserve(adapter.projections.size() + (adapter.has_lm_head ? 1u : 0u));
            for (const auto& p : adapter.projections) {
                auto& lw = layers[(size_t)(p.layer - lb)];
                auto& dst = lw.lora[(size_t)muse_lora_module_index(p.module)];
                const size_t ab = p.a.size() * sizeof(float);
                const size_t bb = p.b.size() * sizeof(float);
                dst.a = rt->alloc_device(ab);
                dst.bt = rt->alloc_device(bb);
                dst.rank = p.rank;
                dst.in_dim = p.in_dim;
                dst.out_dim = p.out_dim;
                bt_hold.push_back(qwen4_lora_transpose_b(p.b, p.out_dim, p.rank));
                rt->h2d(dst.a, p.a.data(), ab); // h2d-batch-synced
                rt->h2d(dst.bt, bt_hold.back().data(), bb); // h2d-batch-synced
                lw.lora_scale = adapter.scale;
                lora_bytes += ab + bb;
            }
            if (adapter.has_lm_head) {
                const auto& p = adapter.lm_head;
                const size_t ab = p.a.size() * sizeof(float);
                const size_t bb = p.b.size() * sizeof(float);
                lora_lmhead.a = rt->alloc_device(ab);
                lora_lmhead.bt = rt->alloc_device(bb);
                lora_lmhead.rank = p.rank;
                lora_lmhead.in_dim = p.in_dim;
                lora_lmhead.out_dim = p.out_dim;
                lora_lmhead_scale = adapter.scale;
                bt_hold.push_back(qwen4_lora_transpose_b(p.b, p.out_dim, p.rank));
                rt->h2d(lora_lmhead.a, p.a.data(), ab); // h2d-batch-synced
                rt->h2d(lora_lmhead.bt, bt_hold.back().data(), bb); // h2d-batch-synced
                lora_bytes += ab + bb;
            }
            rt->sync();
        }
        if (xefitq) {
            auto muse_lin_for = [](const MuseLayerWeights& lw, MuseLoraModule m) -> const MuseLinear* {
                switch (m) {
                    case MuseLoraModule::QProj:        return &lw.q_proj;
                    case MuseLoraModule::KProj:        return &lw.k_proj;
                    case MuseLoraModule::VProj:        return &lw.v_proj;
                    case MuseLoraModule::AttnGateProj: return &lw.gate_proj;
                    case MuseLoraModule::OProj:        return &lw.o_proj;
                    case MuseLoraModule::MlpGateProj:  return &lw.mlp_gate;
                    case MuseLoraModule::MlpUpProj:    return &lw.mlp_up;
                    case MuseLoraModule::MlpDownProj:  return &lw.mlp_down;
                    default:                           return nullptr;
                }
            };
            for (const auto& p : adapter.projections) {
                const auto& lw = layers[(size_t)(p.layer - lb)];
                const MuseLinear* lin = muse_lin_for(lw, p.module);
                if (!lin || !lin->is_xefitq()) continue;
                const auto& slot = xefitq->slots[(size_t)lin->xefitq_id];
                const uint32_t in_hdim =
                    (slot.w.h_in == XeFitqV4HMode::H128) ? 128u : (slot.w.h_in == XeFitqV4HMode::H16 ? 16u : 0u);
                const uint8_t out_hdim =
                    (slot.w.h_out == XeFitqV4HMode::H128) ? 128u : (slot.w.h_out == XeFitqV4HMode::H16 ? 16u : 0u);
                const MuseXeFitqLoraPlan plan = prepare_muse_xefitq_lora(
                    p, adapter.scale, in_hdim, out_hdim, slot.h_suh_f32, slot.h_svh_f32, xefitq->env);
                if (!plan.active()) continue;
                XeFitqV4LoraGpu gpu_lora;
                gpu_lora.upload(*rt, plan.out_dim, plan.in_dim, plan.rank, /*h_mode=*/0, plan.a_rot, plan.b_raw);
                lora_bytes += (size_t)plan.rank * (size_t)(plan.in_dim + plan.out_dim) * sizeof(uint16_t);
                xefitq->lora_gpu.emplace(lin->xefitq_id, std::move(gpu_lora));
            }
        }
        weight_vram_bytes += lora_bytes;
        std::fprintf(stderr, "[MuseLora] Loaded PEFT LoRA from %s (r=%d, alpha=%.1f, scale=%.4f, projs=%zu, lm_head=%s, %.2f MiB VRAM)\n",
                     lora_dir_env, adapter.rank, adapter.lora_alpha, adapter.scale,
                     adapter.projections.size(), adapter.has_lm_head ? "yes" : "no",
                     (double)lora_bytes / (1024.0 * 1024.0));
    }

    // 2-stage parallel GPU Top-64 across all Xe-cores (32 partitions -> ~22 us vs 691 us single-WG!).
    void launch_top64_f32(void* logits_dev, int M, int V) {
        if (V >= kTop64Parts * 64) {
            const int n_parts = (M > 4) ? 16 : kTop64Parts;
            rt->launch(k_top64_s1, (uint32_t)n_parts, (uint32_t)M, 1, 64, 1, 1,
                       logits_dev, d_top64_part_ids, d_top64_part_vals, M, V, n_parts);
            rt->launch(k_top64_s2, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_top64_part_ids, d_top64_part_vals, d_top64_ids, d_top64_vals, M, n_parts);
        } else {
            rt->launch(k_argmax_top64, (uint32_t)M, 1, 1, 256, 1, 1,
                       logits_dev, d_top64_ids, d_top64_vals, M, V);
        }
    }

    void launch_embed(void* ids_dev, void* out_dev, int M, bool apply_norm) {
        const int D = cfg.hidden_size;
        const int an = apply_norm ? 1 : 0;
        if (embed_tokens.fmt == MuseQuantFormat::FRACTIONAL_Q4) {
            rt->launch(k_q4_embed, (uint32_t)M, 1, 1, 256, 1, 1,
                       embed_tokens.w_dev, embed_tokens.sc_dev, embed_tokens.off_dev,
                       ids_dev, out_dev, M, D, an, cfg.rms_norm_eps);
        } else if (embed_tokens.fmt == MuseQuantFormat::BF16) {
            rt->launch(k_bf16_embed, (uint32_t)M, 1, 1, 256, 1, 1,
                       embed_tokens.w_dev, ids_dev, out_dev, M, D, an, cfg.rms_norm_eps);
        } else {
            throw std::runtime_error("MuseGlimmer: fail-closed: unsupported embed_tokens quant format (" +
                                     std::string(muse_quant_format_name(embed_tokens.fmt)) + ")");
        }
    }

    int tap_slot_for_layer(int layer_idx) const noexcept {
        for (int t = 0; t < n_taps; ++t) {
            if (tap_layer_ids[(size_t)t] == layer_idx) return t;
        }
        return -1;
    }

    void capture_tap_if_needed(int layer_idx, int M, MuseGlimmerStageState* io) {
        const int slot = tap_slot_for_layer(layer_idx);
        if (slot < 0) return;
        const int elems = M * cfg.hidden_size;
        if (df.loaded && df.d_taps[slot] != nullptr) {
            rt->launch(k_copy_bf16, ceil_div_u32(elems, 256), 1, 1, 256, 1, 1,
                       df.d_taps[slot], d_res, elems);
        } else if (io != nullptr) {
            // Multi-stage PP where an earlier stage holds a target_layer_id for DFlash-2 on the last stage.
            std::vector<uint16_t> buf((size_t)elems);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(buf.data(), d_res, (size_t)elems * sizeof(uint16_t));
                rt->sync();
            }
            io->taps_host.emplace_back(layer_idx, std::move(buf));
        }
    }

    void load_target_weights(const std::string& model_dir) {
        if (cfg.quant_format == MuseQuantFormat::EXL3_MUL1) {
            load_exl3_kernels();
            exl3_cfg = std::make_unique<Exl3Config>(Exl3Config::load_dir(model_dir));
        }
        SafetensorsStore st;
        st.open_dir(model_dir);
        SafetensorsStore::H2DStream stream(*rt);

        // Auto-detect tensor prefix: multimodal wrapper ("model.language_model.") vs text-only ("model.").
        std::string pfx = "model.";
        if (st.has("model.language_model.embed_tokens.weight") ||
            st.has("model.language_model.embed_tokens.weight_packed") ||
            !find_muse_zipf_header_key(st, "model.language_model.embed_tokens").empty() ||
            XeFitqV4Linear::has_layer(st, "model.language_model.layers.0.self_attn.q_proj") ||
            st.has("model.language_model.layers.0.input_layernorm.weight")) {
            pfx = "model.language_model.";
        }

        const bool keep_lora_signs = (env_str("XE_LORA") != nullptr);
        auto load_lin = [&](const std::string& base, int full_n, int full_k,
                            int row_off, int loc_n, int col_off, int loc_k,
                            XeFitqV4ShardAxis axis,
                            bool transpose_q4_scales = true,
                            bool host_resident = false) -> MuseLinear {
            if (xefitq && XeFitqV4Linear::has_layer(st, base)) {
                if (full_n <= 0 || full_k <= 0 || loc_n <= 0 || loc_k <= 0 ||
                    row_off < 0 || col_off < 0 ||
                    row_off > full_n || loc_n > full_n - row_off ||
                    col_off > full_k || loc_k > full_k - col_off) {
                    throw std::runtime_error("Fail-closed: invalid MuseGlimmer XeFITQ slice bounds for '" + base +
                                             "': row [" + std::to_string(row_off) + "+" + std::to_string(loc_n) +
                                             "/" + std::to_string(full_n) + "], col [" +
                                             std::to_string(col_off) + "+" + std::to_string(loc_k) +
                                             "/" + std::to_string(full_k) + "]");
                }
                if (axis == XeFitqV4ShardAxis::None &&
                    (row_off != 0 || loc_n != full_n || col_off != 0 || loc_k != full_k)) {
                    throw std::runtime_error("Fail-closed: MuseGlimmer XeFITQ unsharded axis with sub-slice for '" + base + "'");
                }
                uint32_t exp_begin = 0u;
                uint32_t exp_count = 0u;
                if (axis == XeFitqV4ShardAxis::RowN && (row_off != 0 || loc_n != full_n)) {
                    exp_begin = static_cast<uint32_t>(row_off);
                    exp_count = static_cast<uint32_t>(loc_n);
                } else if (axis == XeFitqV4ShardAxis::ColK && (col_off != 0 || loc_k != full_k)) {
                    exp_begin = static_cast<uint32_t>(col_off);
                    exp_count = static_cast<uint32_t>(loc_k);
                }
                MuseXeFitqSlot slot;
                const XeFitqV4ShardSpec spec{axis, opt.tp_rank, opt.tp_size, /*align_override=*/0u,
                                             exp_begin, exp_count};
                slot.load_shard(*rt, st, &stream, base, spec, XeFitqV4HMode::H128, keep_lora_signs);
                if (static_cast<int>(slot.w.hdr.n_out) != loc_n ||
                    static_cast<int>(slot.w.hdr.k_in) != loc_k ||
                    static_cast<int>(slot.w.hdr.k_pad) != loc_k ||
                    static_cast<int>(slot.w.hdr.n_pad) < loc_n) {
                    throw std::runtime_error("Fail-closed: MuseGlimmer XeFITQ shard shape mismatch for '" + base +
                                             "': got " + std::to_string(slot.w.hdr.n_out) + "x" +
                                             std::to_string(slot.w.hdr.k_in) + " (pad " +
                                             std::to_string(slot.w.hdr.n_pad) + "x" +
                                             std::to_string(slot.w.hdr.k_pad) + "), expected " +
                                             std::to_string(loc_n) + "x" + std::to_string(loc_k));
                }
                const size_t dev_b = slot.device_bytes();
                MuseLinear lin;
                lin.fmt = MuseQuantFormat::BF16;
                lin.N = loc_n;
                lin.K = loc_k;
                lin.weight_bytes = dev_b;
                lin.xefitq_id = xefitq->add_slot(std::move(slot));
                weight_vram_bytes += dev_b;
                return lin;
            }
            if (xefitq && !find_muse_zipf_header_key(st, base).empty()) {
                std::vector<uint16_t> bf16 = decode_muse_zipf_bf16(st, base, full_n, full_k, row_off, loc_n);
                const size_t bytes = bf16.size() * sizeof(uint16_t);
                MuseLinear lin;
                lin.fmt = MuseQuantFormat::BF16;
                lin.N = loc_n;
                lin.K = loc_k;
                lin.w_bytes = bytes;
                lin.weight_bytes = bytes;
                if (host_resident) {
                    lin.w_dev = rt->alloc_host(bytes);
                    std::memcpy(lin.w_dev, bf16.data(), bytes);
                } else {
                    lin.w_dev = rt->alloc_device(bytes);
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(lin.w_dev, bf16.data(), bytes);
                    rt->sync();
                    weight_vram_bytes += bytes;
                }
                return lin;
            }
            return load_muse_linear(*rt, st, stream, base, cfg.quant_format,
                                    full_n, full_k, row_off, loc_n, col_off, loc_k,
                                    weight_vram_bytes, exl3_cfg.get(), transpose_q4_scales, host_resident);
        };

        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int Hq = cfg.num_attention_heads;
        const int Hkv = cfg.num_key_value_heads;
        const int HD = cfg.head_dim;

        const bool is_first = (lb == 0);
        const bool is_last = (le == cfg.num_hidden_layers);
        const bool need_embed = is_first || (is_last && !opt.dflash_dir.empty());

        if (need_embed) {
            embed_tokens = load_lin(pfx + "embed_tokens", cfg.vocab_size, D, 0, cfg.vocab_size, 0, D,
                                    XeFitqV4ShardAxis::None, /*transpose_q4_scales=*/false,
                                    /*host_resident=*/env_flag_on("XE_EMBED_HOST"));
        }

        layers.resize((size_t)(le - lb));
        const bool zc_req = env_flag_on("XE_MUSE_KV_ZEROCOPY");
        int num_global_layers = 0;
        if (zc_req) {
            if (opt.tp_size != 1 || lb != 0 || le != cfg.num_hidden_layers ||
                opt.kv_quant != MuseKvQuant::BF16 || HD != 128 || !opt.dflash_dir.empty()) {
                throw std::runtime_error(
                    "Fail-closed: XE_MUSE_KV_ZEROCOPY=1 requires single-GPU full-model BF16 KV D=128 without --dflash");
            }
            for (int li = lb; li < le; ++li) {
                if (cfg.is_global_layer(li)) ++num_global_layers;
            }
            if (num_global_layers > 0) {
                uint64_t mh = 1469598103934665603ULL;
                for (unsigned char ch : model_dir) mh = (mh ^ ch) * 1099511628211ULL;
                auto mix = [&](uint64_t v) { mh ^= v + 0x9E3779B97F4A7C15ULL + (mh << 6) + (mh >> 2); };
                mix(static_cast<uint64_t>(cfg.num_hidden_layers));
                mix(static_cast<uint64_t>(Hkv));
                mix(static_cast<uint64_t>(HD));
                mix(static_cast<uint64_t>(cfg.sliding_window));
                mix(static_cast<uint64_t>(cfg.quant_format));
                const size_t blk_bytes = MuseZcKvState::kBlockTokens * (size_t)hkv_local * (size_t)HD * 2ULL * sizeof(uint16_t);
                const int max_blocks = std::max(1, (opt.max_seq_len + (int)MuseZcKvState::kBlockTokens - 1) /
                                                       (int)MuseZcKvState::kBlockTokens);
                zc = std::make_unique<MuseZcKvState>(*rt);
                zc->init(opt.kernel_dir, core::PagedKvGeom{MuseZcKvState::kBlockTokens, num_global_layers, blk_bytes},
                         slots, max_blocks, mh);
                std::fprintf(stderr,
                             "[Muse-ZC] zero-copy paged global KV enabled: %d global layers, %.2f MiB/1024-tok blk, "
                             "slots=%d, max_blocks=%d, static global KV avoided=%.2f GiB\n",
                             num_global_layers, zc->geom.bundle_bytes() / 1048576.0, slots, max_blocks,
                             ((double)slots * (double)opt.max_seq_len * (double)num_global_layers *
                              (double)hkv_local * (double)HD * 4.0) / 1073741824.0);
            }
        }
        int next_global_idx = 0;
        const int q_row_off = opt.tp_rank * hq_local * HD;
        const int kv_row_off = opt.tp_rank * hkv_local * HD;
        const int inter_off = opt.tp_rank * inter_local;

        for (int li = lb; li < le; ++li) {
            auto& lw = layers[(size_t)(li - lb)];
            lw.layer_idx = li;
            lw.is_global = cfg.is_global_layer(li);
            lw.global_idx = lw.is_global ? next_global_idx++ : -1;
            lw.use_rope = cfg.layer_uses_rope(li);
            lw.rope_theta = lw.use_rope ? cfg.layer_rope_theta[(size_t)li] : 0.0f;

            const std::string lp = pfx + "layers." + std::to_string(li) + ".";
            const TensorView* tv_in = find_any_tensor(st, {lp + "input_layernorm.weight"});
            const TensorView* tv_pa = find_any_tensor(st, {lp + "post_attn_norm.weight", lp + "post_attention_layernorm.weight"});
            const TensorView* tv_pf = find_any_tensor(st, {lp + "pre_feedforward_layernorm.weight"});
            const TensorView* tv_po = find_any_tensor(st, {lp + "post_feedforward_layernorm.weight", lp + "post_ffn_norm.weight"});
            // SGLang-renamed checkpoints map post_attention_layernorm -> pre_ffn when post_attn_norm exists.
            if (!tv_pf && st.has(lp + "post_attn_norm.weight") && st.has(lp + "post_attention_layernorm.weight")) {
                tv_pf = &st.get(lp + "post_attention_layernorm.weight");
            }
            if (!tv_in || !tv_pa || !tv_pf || !tv_po) {
                throw std::runtime_error("MuseGlimmer: missing sandwich norm weights for layer " + std::to_string(li));
            }
            lw.input_ln     = upload_bf16_vec(*rt, st, stream, *tv_in, (size_t)D);
            lw.post_attn_ln = upload_bf16_vec(*rt, st, stream, *tv_pa, (size_t)D);
            lw.pre_ffn_ln   = upload_bf16_vec(*rt, st, stream, *tv_pf, (size_t)D);
            lw.post_ffn_ln  = upload_bf16_vec(*rt, st, stream, *tv_po, (size_t)D);
            weight_vram_bytes += 4ULL * (size_t)D * sizeof(uint16_t);

            lw.q_proj = load_lin(lp + "self_attn.q_proj", Hq * HD, D, q_row_off, hq_local * HD, 0, D,
                                 XeFitqV4ShardAxis::RowN);
            lw.k_proj = load_lin(lp + "self_attn.k_proj", Hkv * HD, D, kv_row_off, hkv_local * HD, 0, D,
                                 XeFitqV4ShardAxis::RowN);
            lw.v_proj = load_lin(lp + "self_attn.v_proj", Hkv * HD, D, kv_row_off, hkv_local * HD, 0, D,
                                 XeFitqV4ShardAxis::RowN);
            const std::string gate_base = st.has(lp + "self_attn.gate_proj.weight") ||
                                          st.has(lp + "self_attn.gate_proj.weight_packed") ||
                                          st.has(lp + "self_attn.gate_proj.trellis") ||
                                          st.has(lp + "self_attn.gate_proj.qweight") ||
                                          XeFitqV4Linear::has_layer(st, lp + "self_attn.gate_proj")
                                              ? (lp + "self_attn.gate_proj")
                                              : (lp + "self_attn.output_gate_proj");
            lw.gate_proj = load_lin(gate_base, Hq * HD, D, q_row_off, hq_local * HD, 0, D,
                                    XeFitqV4ShardAxis::RowN);
            // Fuse [Q | K | V | Gate] into 1 contiguous linear (0 extra VRAM, -156 launches/tok, eliminates 12% MBU K/V!)
            lw.fused_qkvg = try_fuse_qkvg_linear(*rt, lw.q_proj, lw.k_proj, lw.v_proj, lw.gate_proj, lw.qkvg_proj);
            lw.o_proj = load_lin(lp + "self_attn.o_proj", D, Hq * HD, 0, D, q_row_off, hq_local * HD,
                                 XeFitqV4ShardAxis::ColK);

            lw.mlp_gate = load_lin(lp + "mlp.gate_proj", I, D, inter_off, inter_local, 0, D,
                                   XeFitqV4ShardAxis::RowN);
            lw.mlp_up   = load_lin(lp + "mlp.up_proj", I, D, inter_off, inter_local, 0, D,
                                   XeFitqV4ShardAxis::RowN);
            // Fuse [mlp_gate | mlp_up] into 1 contiguous linear (0 extra VRAM, -52 launches/step, ~96% MBU at M=1!)
            lw.fused_mlp_gu = try_fuse_mlp_gu_linear(*rt, lw.mlp_gate, lw.mlp_up, lw.mlp_gu);
            lw.mlp_down = load_lin(lp + "mlp.down_proj", D, I, 0, D, inter_off, inter_local,
                                   XeFitqV4ShardAxis::ColK);
            tile_q4_linears({&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.gate_proj, &lw.qkvg_proj, &lw.o_proj,
                             &lw.mlp_gate, &lw.mlp_up, &lw.mlp_gu, &lw.mlp_down});

            // Allocate KV cache (contiguous across slots; slot 0 sits at offset 0)
            if (!lw.is_global) {
                lw.kv_cap = swa_ring_cap;
                lw.ring_cap = swa_ring_cap;
                lw.kv_q4 = false;
                lw.kv_slot_elems = (size_t)lw.kv_cap * (size_t)hkv_local * (size_t)HD;
                lw.sc_slot_elems = 0;
                const size_t kv_b = (size_t)slots * lw.kv_slot_elems * sizeof(uint16_t);
                lw.k_cache = rt->alloc_device(kv_b);
                lw.v_cache = rt->alloc_device(kv_b);
                kv_vram_bytes += 2 * kv_b;
            } else if (opt.kv_quant == MuseKvQuant::Q4) {
                lw.kv_cap = opt.max_seq_len;
                lw.ring_cap = 0;
                lw.kv_q4 = true;
                lw.kv_slot_elems = (size_t)lw.kv_cap * (size_t)hkv_local * (size_t)(HD / 2);
                lw.sc_slot_elems = (size_t)lw.kv_cap * (size_t)hkv_local * (size_t)(HD / 32);
                const size_t q4_b = (size_t)slots * lw.kv_slot_elems;
                const size_t sc_b = (size_t)slots * lw.sc_slot_elems * sizeof(uint16_t);
                lw.k_cache = rt->alloc_device(q4_b);
                lw.v_cache = rt->alloc_device(q4_b);
                lw.k_sc    = rt->alloc_device(sc_b);
                lw.k_off   = rt->alloc_device(sc_b);
                lw.v_sc    = rt->alloc_device(sc_b);
                lw.v_off   = rt->alloc_device(sc_b);
                kv_vram_bytes += 2 * q4_b + 4 * sc_b;
            } else if (zc) {
                lw.kv_cap = opt.max_seq_len;
                lw.ring_cap = 0;
                lw.kv_q4 = false;
                lw.kv_slot_elems = 0;
                lw.sc_slot_elems = 0;
            } else {
                lw.kv_cap = opt.max_seq_len;
                lw.ring_cap = 0;
                lw.kv_q4 = false;
                lw.kv_slot_elems = (size_t)lw.kv_cap * (size_t)hkv_local * (size_t)HD;
                lw.sc_slot_elems = 0;
                const size_t kv_b = (size_t)slots * lw.kv_slot_elems * sizeof(uint16_t);
                lw.k_cache = rt->alloc_device(kv_b);
                lw.v_cache = rt->alloc_device(kv_b);
                kv_vram_bytes += 2 * kv_b;
            }
        }

        if (is_last) {
            const TensorView* tv_fn = find_any_tensor(st, {pfx + "norm.weight"});
            if (!tv_fn) throw std::runtime_error("MuseGlimmer: missing final norm weight");
            final_norm = upload_bf16_vec(*rt, st, stream, *tv_fn, (size_t)D);
            weight_vram_bytes += (size_t)D * sizeof(uint16_t);

            const bool lmh_has_zipf = !find_muse_zipf_header_key(st, "lm_head").empty();
            const bool lmh_has_xev4 = XeFitqV4Linear::has_layer(st, "lm_head");
            if (st.has("lm_head.weight") || st.has("lm_head.weight_packed") ||
                st.has("lm_head.trellis") || st.has("lm_head.qweight") ||
                lmh_has_zipf || lmh_has_xev4) {
                if (xefitq && lmh_has_xev4 && !lmh_has_zipf && !st.has("lm_head.weight")) {
                    throw std::runtime_error("MuseGlimmer: fail-closed: lm_head.xev4 requires XEZ4 Zipf or BF16 lm_head");
                }
                lm_head = load_lin("lm_head", cfg.vocab_size, D, v_off, v_local, 0, D, XeFitqV4ShardAxis::RowN);
            } else if (cfg.tie_word_embeddings) {
                lm_head = load_lin(pfx + "embed_tokens", cfg.vocab_size, D, v_off, v_local, 0, D, XeFitqV4ShardAxis::RowN);
            } else {
                throw std::runtime_error("MuseGlimmer: missing lm_head weights");
            }
        }
        st.drop_pages();
        load_lora_adapter_if_requested();
        if (xefitq) xefitq->clear_host_lora_signs();
    }

    // Every device buffer that holds linear global KV (row = position), with its bytes per row.
    template <typename F> void for_each_global_kv(F&& f) const {
        const size_t vals = (size_t)hkv_local * (size_t)cfg.head_dim;
        for (const auto& lw : layers) {
            if (!lw.is_global) continue;
            const size_t kv_b = lw.kv_q4 ? vals / 2 : vals * sizeof(uint16_t);
            f(lw.k_cache, kv_b);
            f(lw.v_cache, kv_b);
            if (!lw.kv_q4) continue;
            for (void* sc : {lw.k_sc, lw.k_off, lw.v_sc, lw.v_off}) f(sc, vals / 32 * sizeof(uint16_t));
        }
    }

    MuseLinear load_muse_linear_bf16_rtn_q4(SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                            const std::string& base_name, int full_n, int full_k,
                                            uint64_t& bf16_bytes_acc, uint64_t& q4_bytes_acc,
                                            int& count_acc, double& quant_ms_acc) {
        if ((full_k % 256) != 0 || (full_n % 16) != 0) {
            throw std::runtime_error("MuseDFlash: --dflash-int4 requires K % 256 == 0 and N % 16 == 0 for '" +
                                     base_name + "' (got N=" + std::to_string(full_n) +
                                     ", K=" + std::to_string(full_k) + ")");
        }
        const TensorView* tv_w = find_any_tensor(st, {base_name + ".weight"});
        if (!tv_w) {
            throw std::runtime_error("MuseDFlash: missing BF16 weight tensor for '" + base_name + "'");
        }
        const size_t expected_bytes = (size_t)full_n * (size_t)full_k * sizeof(uint16_t);
        std::vector<uint16_t> w_bf16_tmp;
        const uint16_t* w_ptr = nullptr;
        if (!SafetensorsStore::is_virtual(*tv_w) && tv_w->data != nullptr &&
            (reinterpret_cast<uintptr_t>(tv_w->data) % alignof(uint16_t)) == 0 &&
            tv_w->dtype == "BF16" && tv_w->nbytes == expected_bytes) {
            w_ptr = reinterpret_cast<const uint16_t*>(tv_w->data);
        } else {
            tensor_to_bf16_host(st, stream, *tv_w, w_bf16_tmp, 0, (size_t)full_n, (size_t)full_k);
            w_ptr = w_bf16_tmp.data();
        }
        bf16_bytes_acc += (uint64_t)expected_bytes;

        const auto qt0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> packed;
        std::vector<uint16_t> scale_t;
        std::vector<uint16_t> offset_t;
        quantize_bf16_to_fractional_q4_g256(w_ptr, full_n, full_k, packed, scale_t, offset_t);
        quant_ms_acc += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - qt0).count();
        w_bf16_tmp.clear();
        w_bf16_tmp.shrink_to_fit();

        MuseLinear lin;
        lin.fmt = MuseQuantFormat::FRACTIONAL_Q4;
        lin.K = full_k;
        lin.N = full_n;
        lin.w_bytes = packed.size();
        lin.sc_bytes = scale_t.size() * sizeof(uint16_t);
        lin.off_bytes = offset_t.size() * sizeof(uint16_t);
        lin.weight_bytes = lin.w_bytes + lin.sc_bytes + lin.off_bytes;
        alloc_linear_weights(*rt, lin);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, packed.data(), lin.w_bytes);      // h2d-batch-synced
            rt->h2d(lin.sc_dev, scale_t.data(), lin.sc_bytes);   // h2d-batch-synced
            rt->h2d(lin.off_dev, offset_t.data(), lin.off_bytes); // h2d-batch-synced
            rt->sync();
        }
        weight_vram_bytes += lin.weight_bytes;
        q4_bytes_acc += lin.weight_bytes;
        ++count_acc;
        return lin;
    }

    void load_dflash_assistant(const std::string& draft_dir) {
        df.cfg = MuseDFlashConfig::from_dir(draft_dir, &cfg);
        if (slots > 1 && (df.cfg.block_size != 16 ||
                          df.cfg.target_layer_ids.size() != 5 || df.cfg.conv_kernel_size != 2))
            throw std::invalid_argument("batching requires DFlash-2 assistant with block size 16, five taps and width-2 convolution");
        if ((int)df.cfg.target_layer_ids.size() != 5) {
            throw std::runtime_error("MuseDFlash: expected 5 target_layer_ids (got " +
                                     std::to_string(df.cfg.target_layer_ids.size()) + ")");
        }
        n_taps = (int)df.cfg.target_layer_ids.size();
        for (int t = 0; t < n_taps; ++t) {
            const int lid = df.cfg.target_layer_ids[(size_t)t];
            if (lid < 0 || lid >= cfg.num_hidden_layers) {
                throw std::runtime_error("MuseDFlash: target_layer_ids[" + std::to_string(t) + "]=" +
                                         std::to_string(lid) + " out of range [0, " +
                                         std::to_string(cfg.num_hidden_layers - 1) + "]");
            }
            // target_layer_ids are 0-based layer indices; the drafter expects the residual AFTER
            // layer lid, i.e. HF hidden_states[lid + 1] (captured via capture_tap_if_needed(l + 1)).
            tap_layer_ids[(size_t)t] = lid + 1;
        }
        // Per packed_quant_config.json & SGLang DFlash2DraftModel: target lm_head runs WITHOUT
        // output_multiplier / softcap (out_mult=1.0, softcap=0.0) unless opted in via env var.
        df.use_target_logit_transform = env_flag_on("XE_MG_DF_TARGET_LOGIT_TRANSFORM");

        // Non-last stages only need tap_layer_ids populated so they can forward taps across PP!
        if (le != cfg.num_hidden_layers) return;

        std::unique_ptr<Exl3Config> df_exl3_cfg;
        if (df.cfg.quant_format == MuseQuantFormat::EXL3_MUL1) {
            load_exl3_kernels();
            df_exl3_cfg = std::make_unique<Exl3Config>(Exl3Config::load_dir(draft_dir));
        }
        const Exl3Config* df_ec = df_exl3_cfg.get();

        SafetensorsStore st;
        st.open_dir(draft_dir);
        SafetensorsStore::H2DStream stream(*rt);

        auto resolve_base = [&](std::initializer_list<std::string> cands) -> std::string {
            for (const auto& c : cands) {
                if (st.has(c + ".weight") || st.has(c + ".weight_packed") ||
                    st.has(c + ".trellis") || st.has(c + ".qweight")) return c;
            }
            return *cands.begin();
        };

        const int D = df.cfg.hidden_size;
        const int I = df.cfg.intermediate_size;
        const int Hq = df.cfg.num_attention_heads;
        const int Hkv = df.cfg.num_key_value_heads;
        const int HD = df.cfg.head_dim;
        const int conv_out = 2 * df.cfg.conv_kernel_size * (D / df.cfg.conv_group_size);
        const bool quantize_bf16 = opt.dflash_int4 && (opt.tp_size == 1) && (df.cfg.quant_format == MuseQuantFormat::BF16);
        if (opt.dflash_int4 && opt.tp_size > 1 && df.cfg.quant_format == MuseQuantFormat::BF16) {
            std::fprintf(stderr,
                         "[MuseDFlash] --dflash-int4 is single-GPU only (tp_size=%d); keeping BF16 drafter weights\n",
                         opt.tp_size);
        }
        uint64_t df_rtn_bf16_bytes = 0;
        uint64_t df_rtn_q4_bytes = 0;
        int df_rtn_count = 0;
        double df_rtn_quant_ms = 0.0;
        const auto df_rtn_t0 = std::chrono::steady_clock::now();
        auto load_df_heavy = [&](const std::string& base, int full_n, int full_k,
                                 int n_off = 0, int n_len = -1, int k_off = 0, int k_len = -1) -> MuseLinear {
            if (n_len < 0) n_len = full_n;
            if (k_len < 0) k_len = full_k;
            if (quantize_bf16) {
                return load_muse_linear_bf16_rtn_q4(st, stream, base, full_n, full_k,
                                                    df_rtn_bf16_bytes, df_rtn_q4_bytes,
                                                    df_rtn_count, df_rtn_quant_ms);
            }
            return load_muse_linear(*rt, st, stream, base, df.cfg.quant_format,
                                    full_n, full_k, n_off, n_len, k_off, k_len, weight_vram_bytes, df_ec);
        };

        const std::string lpfx = st.has("model.layers.0.input_layernorm.weight") ? "model.layers." : "layers.";
        bool all_sep_qkv = true;
        for (int l = 0; l < df.cfg.num_hidden_layers; ++l) {
            const std::string lp = lpfx + std::to_string(l) + ".";
            if (!(st.has(lp + "self_attn.q_proj.weight") || st.has(lp + "self_attn.q_proj.weight_packed") ||
                  st.has(lp + "self_attn.q_proj.trellis") || st.has(lp + "self_attn.q_proj.qweight"))) {
                all_sep_qkv = false;
                break;
            }
        }
        const bool can_df_tp = (opt.tp_size > 1) && use_df_tp && all_sep_qkv &&
                               (Hq % opt.tp_size) == 0 && (Hkv % opt.tp_size) == 0 && (I % opt.tp_size) == 0 &&
                               (((Hq / opt.tp_size) * HD) % 128) == 0 &&
                               (((Hkv / opt.tp_size) * HD) % 128) == 0 &&
                               ((I / opt.tp_size) % 128) == 0;
        df.tp_sharded = can_df_tp;
        df.hq_local    = can_df_tp ? (Hq / opt.tp_size)  : Hq;
        df.hkv_local   = can_df_tp ? (Hkv / opt.tp_size) : Hkv;
        df.inter_local = can_df_tp ? (I / opt.tp_size)   : I;
        const int df_q_off  = can_df_tp ? (opt.tp_rank * df.hq_local * HD)  : 0;
        const int df_kv_off = can_df_tp ? (opt.tp_rank * df.hkv_local * HD) : 0;
        const int df_i_off  = can_df_tp ? (opt.tp_rank * df.inter_local)    : 0;

        const std::string fc_base = resolve_base({"fc", "model.fc", "encoder.fc"});
        df.fc = load_df_heavy(fc_base, D, n_taps * D);
        tile_q4_linears({&df.fc});

        const TensorView* tv_hn = find_any_tensor(st, {"hidden_norm.weight", "model.hidden_norm.weight", "encoder.output_norm_enc.weight"});
        const TensorView* tv_fn = find_any_tensor(st, {"norm.weight", "model.norm.weight"});
        if (!tv_hn || !tv_fn) {
            throw std::runtime_error("MuseDFlash: missing hidden_norm.weight or norm.weight");
        }
        df.hidden_norm = upload_bf16_vec(*rt, st, stream, *tv_hn, (size_t)D);
        df.final_norm  = upload_bf16_vec(*rt, st, stream, *tv_fn, (size_t)D);
        weight_vram_bytes += 2ULL * (size_t)D * sizeof(uint16_t);

        df.ring_cap = df.cfg.sliding_window + 32;
        df.layers.resize((size_t)df.cfg.num_hidden_layers);

        for (int l = 0; l < df.cfg.num_hidden_layers; ++l) {
            auto& dl = df.layers[(size_t)l];
            const std::string lp = lpfx + std::to_string(l) + ".";
            const TensorView* tv_in = find_any_tensor(st, {lp + "input_layernorm.weight"});
            const TensorView* tv_pa = find_any_tensor(st, {lp + "post_attention_layernorm.weight"});
            const TensorView* tv_qn = find_any_tensor(st, {lp + "self_attn.q_norm.weight"});
            const TensorView* tv_kn = find_any_tensor(st, {lp + "self_attn.k_norm.weight"});
            if (!tv_in || !tv_pa || !tv_qn || !tv_kn) {
                throw std::runtime_error("MuseDFlash: missing norm weights for draft layer " + std::to_string(l));
            }
            dl.input_ln     = upload_bf16_vec(*rt, st, stream, *tv_in, (size_t)D);
            dl.post_attn_ln = upload_bf16_vec(*rt, st, stream, *tv_pa, (size_t)D);
            dl.q_norm       = upload_bf16_vec(*rt, st, stream, *tv_qn, (size_t)HD);
            dl.k_norm       = upload_bf16_vec(*rt, st, stream, *tv_kn, (size_t)HD);
            weight_vram_bytes += (2ULL * (size_t)D + 2ULL * (size_t)HD) * sizeof(uint16_t);

            if (const TensorView* tv_ab = find_any_tensor(st, {lp + "attention_conv.base_kernel"})) {
                dl.attn_conv.present = true;
                dl.attn_conv.base_kernel = upload_bf16_vec(*rt, st, stream, *tv_ab, 2ULL * (size_t)df.cfg.conv_kernel_size * (size_t)D);
                weight_vram_bytes += 2ULL * (size_t)df.cfg.conv_kernel_size * (size_t)D * sizeof(uint16_t);
                dl.attn_conv.kernel_proj = load_muse_linear(*rt, st, stream, lp + "attention_conv.kernel_projection",
                                                            df.cfg.quant_format, conv_out, D, 0, conv_out, 0, D, weight_vram_bytes, df_ec);
            }
            if (const TensorView* tv_mb = find_any_tensor(st, {lp + "mlp_conv.base_kernel"})) {
                dl.mlp_conv.present = true;
                dl.mlp_conv.base_kernel = upload_bf16_vec(*rt, st, stream, *tv_mb, 2ULL * (size_t)df.cfg.conv_kernel_size * (size_t)D);
                weight_vram_bytes += 2ULL * (size_t)df.cfg.conv_kernel_size * (size_t)D * sizeof(uint16_t);
                dl.mlp_conv.kernel_proj = load_muse_linear(*rt, st, stream, lp + "mlp_conv.kernel_projection",
                                                           df.cfg.quant_format, conv_out, D, 0, conv_out, 0, D, weight_vram_bytes, df_ec);
            }

            if (st.has(lp + "self_attn.q_proj.weight") || st.has(lp + "self_attn.q_proj.weight_packed") ||
                st.has(lp + "self_attn.q_proj.trellis") || st.has(lp + "self_attn.q_proj.qweight")) {
                dl.fused_qkv = false;
                dl.q_proj = load_df_heavy(lp + "self_attn.q_proj", Hq * HD, D, df_q_off, df.hq_local * HD, 0, D);
                dl.k_proj = load_df_heavy(lp + "self_attn.k_proj", Hkv * HD, D, df_kv_off, df.hkv_local * HD, 0, D);
                dl.v_proj = load_df_heavy(lp + "self_attn.v_proj", Hkv * HD, D, df_kv_off, df.hkv_local * HD, 0, D);
            } else {
                dl.fused_qkv = true;
                dl.qkv_proj = load_df_heavy(lp + "self_attn.qkv_proj", (Hq + 2 * Hkv) * HD, D);
            }
            dl.o_proj = load_df_heavy(lp + "self_attn.o_proj", D, Hq * HD, 0, D, df_q_off, df.hq_local * HD);
            dl.mlp_gate = load_df_heavy(lp + "mlp.gate_proj", I, D, df_i_off, df.inter_local, 0, D);
            dl.mlp_up   = load_df_heavy(lp + "mlp.up_proj", I, D, df_i_off, df.inter_local, 0, D);
            dl.fused_mlp_gu = try_fuse_mlp_gu_linear(*rt, dl.mlp_gate, dl.mlp_up, dl.mlp_gu);
            dl.mlp_down = load_df_heavy(lp + "mlp.down_proj", D, I, 0, D, df_i_off, df.inter_local);
            tile_q4_linears({&dl.q_proj, &dl.k_proj, &dl.v_proj, &dl.qkv_proj, &dl.o_proj,
                             &dl.mlp_gate, &dl.mlp_up, &dl.mlp_gu, &dl.mlp_down});

            const size_t kv_b = slots * (size_t)df.ring_cap * (size_t)df.hkv_local * (size_t)HD * sizeof(uint16_t);
            dl.k_cache = rt->alloc_device(kv_b);
            dl.v_cache = rt->alloc_device(kv_b);
            kv_vram_bytes += 2 * kv_b;
        }

        // CandidateSelector
        const std::string spfx = st.has("model.candidate_selector.hidden_projection.weight") ||
                                 st.has("model.candidate_selector.hidden_projection.weight_packed") ||
                                 st.has("model.candidate_selector.hidden_projection.trellis") ||
                                 st.has("model.candidate_selector.hidden_projection.qweight")
                                     ? "model.candidate_selector."
                                     : "candidate_selector.";
        df.sel_hidden_proj = load_muse_linear(*rt, st, stream, spfx + "hidden_projection", df.cfg.quant_format,
                                              df.cfg.selector_rank, D, 0, df.cfg.selector_rank, 0, D, weight_vram_bytes, df_ec);
        if (quantize_bf16) {
            df.cfg.quant_format = MuseQuantFormat::FRACTIONAL_Q4;
            df.cfg.weight_group_size = 256;
            const double rtn_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - df_rtn_t0).count();
            const double inv_gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[MuseDFlash] --dflash-int4: quantized %d BF16 matrices to fractional_q4 gs=256 (%.2f GiB -> %.2f GiB, saved %.2f GiB, quant=%.0f ms, total=%.0f ms)\n",
                         df_rtn_count,
                         (double)df_rtn_bf16_bytes * inv_gib,
                         (double)df_rtn_q4_bytes * inv_gib,
                         (double)(df_rtn_bf16_bytes - df_rtn_q4_bytes) * inv_gib,
                         df_rtn_quant_ms, rtn_ms);
        }

        // Keep predecessor/successor codebooks in host RAM (saves ~207 MiB VRAM; rank 0 only on TP=2).
        if (opt.tp_rank == 0) {
            const std::string pred_name = st.has(spfx + "predecessor_codebook") || st.has(spfx + "predecessor_codebook_packed")
                                              ? (spfx + "predecessor_codebook")
                                              : "candidate_selector.predecessor_codebook";
            const std::string succ_name = st.has(spfx + "successor_codebook") || st.has(spfx + "successor_codebook_packed")
                                              ? (spfx + "successor_codebook")
                                              : "candidate_selector.successor_codebook";
            load_codebook_bf16_host(st, stream, pred_name, df.cfg.vocab_size, df.cfg.selector_rank, df.pred_cb_host);
            load_codebook_bf16_host(st, stream, succ_name, df.cfg.vocab_size, df.cfg.selector_rank, df.succ_cb_host);
        }

        // Allocate DFlash scratch buffers (sharded across TP ranks when df.tp_sharded is active).
        const int B = df.cfg.block_size;
        const int C = MuseDFlashRuntime::kMaxCtxChunk;
        const int hq_l = df.hq_local;
        const int hkv_l = df.hkv_local;
        const int i_l = df.inter_local;
        df.d_packed_taps = rt->alloc_device((size_t)C * (size_t)(n_taps * D) * sizeof(uint16_t));
        df.d_ctx_fc      = rt->alloc_device((size_t)C * (size_t)D * sizeof(uint16_t));
        df.d_ctx_h       = rt->alloc_device((size_t)C * (size_t)D * sizeof(uint16_t));
        df.d_ctx_k       = rt->alloc_device((size_t)C * (size_t)(hkv_l * HD) * sizeof(uint16_t));
        df.d_ctx_v       = rt->alloc_device((size_t)C * (size_t)(hkv_l * HD) * sizeof(uint16_t));

        df.d_blk_ids     = rt->alloc_device((size_t)B * sizeof(int32_t));
        df.h_blk_ids     = static_cast<int*>(rt->alloc_host((size_t)B * sizeof(int32_t)));
        df.d_res         = rt->alloc_device((size_t)B * (size_t)D * sizeof(uint16_t));
        df.d_h           = rt->alloc_device((size_t)B * (size_t)D * sizeof(uint16_t));
        df.d_conv_delta  = rt->alloc_device((size_t)B * (size_t)conv_out * sizeof(uint16_t));
        df.d_conv_tmp    = rt->alloc_device((size_t)B * (size_t)D * sizeof(uint16_t));
        df.d_qkv         = rt->alloc_device((size_t)B * (size_t)((hq_l + 2 * hkv_l) * HD) * sizeof(uint16_t));
        df.d_q           = rt->alloc_device((size_t)B * (size_t)(hq_l * HD) * sizeof(uint16_t));
        df.d_k           = rt->alloc_device((size_t)B * (size_t)(hkv_l * HD) * sizeof(uint16_t));
        df.d_v           = rt->alloc_device((size_t)B * (size_t)(hkv_l * HD) * sizeof(uint16_t));
        df.d_attn_o      = rt->alloc_device((size_t)B * (size_t)(hq_l * HD) * sizeof(uint16_t));
        df.d_o           = rt->alloc_device((size_t)B * (size_t)D * sizeof(uint16_t));
        df.d_mlp_g       = rt->alloc_device((size_t)B * (size_t)(2 * i_l) * sizeof(uint16_t));
        df.d_mlp_u       = static_cast<uint8_t*>(df.d_mlp_g) + (size_t)B * (size_t)i_l * sizeof(uint16_t);
        df.d_mlp_act     = rt->alloc_device((size_t)B * (size_t)i_l * sizeof(uint16_t));
        df.d_mlp_out     = rt->alloc_device((size_t)B * (size_t)D * sizeof(uint16_t));
        const size_t df_skv_n = (size_t)B * (size_t)hq_l * (size_t)kMaxSkvSplits;
        df.d_skv_m       = rt->alloc_device(df_skv_n * sizeof(float));
        df.d_skv_l       = rt->alloc_device(df_skv_n * sizeof(float));
        df.d_skv_o       = rt->alloc_device(df_skv_n * 128ULL * sizeof(float));
        df.d_sel_h       = rt->alloc_device((size_t)B * (size_t)df.cfg.selector_rank * sizeof(uint16_t));
        df.h_sel_h       = static_cast<uint16_t*>(rt->alloc_host((size_t)B * (size_t)df.cfg.selector_rank * sizeof(uint16_t)));

        df.loaded = true;
        st.drop_pages();
        if (opt.tp_size == 1 && slots == 1 && !df.use_target_logit_transform && df.cfg.selector_top_k <= MuseDFlashL2Head::kTopKOut) {
            df.l2_head.init(*rt, opt.kernel_dir, model_dir, draft_dir, cfg, exl3_cfg.get());
        } else if (MuseDFlashL2Head::env_requested()) {
            throw std::runtime_error("MuseDFlashL2Head: requires tp_size=1, batch_slots=1, selector_top_k<=16, and no target logit transform");
        }
        if (!df.l2_head.ready && slots == 1 && k_top64_merge_pairs != nullptr &&
            cfg.quant_format == MuseQuantFormat::EXL3_MUL1 && exl3_cfg != nullptr) {
            df.w4_head.init(*rt, opt.kernel_dir, model_dir, cfg, exl3_cfg.get(), v_off, v_local);
        }
        if (df.tp_sharded) {
            std::fprintf(stderr, "[MuseDFlash] TP=%d rank=%d sharded assistant (Hq=%d Hkv=%d I=%d)\n",
                         opt.tp_size, opt.tp_rank, df.hq_local, df.hkv_local, df.inter_local);
        }
    }

    // Core transformer forward for layers [lb, le) on M tokens starting at start_pos.
    // On exit, d_res holds post-layer-le-1 residual (and on last stage, d_h holds final-normed hidden states).
    std::vector<Span> run_layers(const std::vector<int32_t>& tokens, int start_pos, MuseGlimmerStageState* io,
                    const std::function<bool()>* abort_fn,
                    const MuseGlimmerVisionContext* vision = nullptr,
                    bool use_meta = false, bool recording = false,
                    bool multi_span_prefill = false) {
        if (!recording) {
            drain_post_async();
            imm_dirty = true;
        }
        last.clear();
        std::vector<Span> active_layout;
        if (slots > 1) {
            active_layout.swap(pending);
            if (tokens.empty()) throw std::invalid_argument("empty batch");
        }
        const int M = (int)tokens.size();
        if (M <= 0) return {};
        if (start_pos < 0 || start_pos > opt.max_seq_len - M) {
            throw std::runtime_error("MuseGlimmer: sequence length " + std::to_string(int64_t(start_pos) + M) +
                                     " exceeds max_seq_len=" + std::to_string(opt.max_seq_len));
        }
        const Span single{0, start_pos, M};
        const auto spans = slots > 1 ? std::span<const Span>(active_layout) : std::span<const Span>(&single, 1);
        const bool multi_span = spans.size() > 1;
        const bool packed_exl3 = multi_span_prefill && cfg.quant_format == MuseQuantFormat::EXL3_MUL1;
        int total = 0;
        uint64_t active = 0;
        if (slots > 1 && ((vision && (spans.size() != 1 || spans[0].position != start_pos)) ||
                          io || M > prefill_chunk_cap || (multi_span && !multi_span_prefill && M > kMaxBatchRows)))
            throw std::runtime_error("Muse batching requires one GPU, single-span vision prefill, and <= 64 multi-slot decode rows");
        for (auto span : spans) {
            if (span.slot < 0 || span.slot >= slots || (active & (1ULL << span.slot)) ||
                span.rows <= 0 || span.rows > M - total || (multi_span && !multi_span_prefill && span.rows > kMaxVerify) ||
                span.position < 0 || span.position > opt.max_seq_len - span.rows)
                throw std::runtime_error("invalid sequence span");
            total += span.rows;
            active |= (1ULL << span.slot);
        }
        if (total != M) throw std::runtime_error("row count mismatch");
        ensure_scratch(M);
        int num_attn_blocks = 0;
        if (multi_span && !multi_span_prefill) {
            ensure_batch_scratch(M);
            int row = 0;
            for (const auto& span : spans) {
                int rem = span.rows;
                int off = 0;
                while (rem > 0) {
                    const int chunk = std::min(8, rem);
                    if (!recording) {
                        h_attn_blocks[num_attn_blocks * 4 + 0] = row + off;
                        h_attn_blocks[num_attn_blocks * 4 + 1] = chunk;
                        h_attn_blocks[num_attn_blocks * 4 + 2] = span.slot;
                        h_attn_blocks[num_attn_blocks * 4 + 3] = span.position + off;
                    }
                    ++num_attn_blocks;
                    off += chunk;
                    rem -= chunk;
                }
                if (!recording) {
                    for (int r = 0; r < span.rows; ++r) {
                        h_slot_ids[row + r] = span.slot;
                        h_pos_ids[row + r]  = span.position + r;
                    }
                }
                row += span.rows;
            }
            rt->h2d(d_slot_ids, h_slot_ids, (size_t)M * sizeof(int32_t));
            rt->h2d(d_pos_ids,  h_pos_ids,  (size_t)M * sizeof(int32_t));
            if (num_attn_blocks > 0) {
                rt->h2d(d_attn_blocks, h_attn_blocks, (size_t)num_attn_blocks * 4ULL * sizeof(int32_t));
            }
        }

        const int D = cfg.hidden_size;
        const int HD = cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        const size_t act_bytes = (size_t)M * (size_t)D * sizeof(uint16_t);

        // Stage input: embed on first stage, else receive from previous PP stage.
        if (lb == 0) {
            if (use_meta) {
                if (!recording) {
                    std::memcpy(h_graph_tok_ids, tokens.data(), (size_t)M * sizeof(int32_t));
                }
                rt->h2d(d_step_meta, h_step_meta, sizeof(MuseStepMeta));
                rt->h2d(d_tok_ids, h_graph_tok_ids, (size_t)M * sizeof(int32_t));
            } else if (recording && multi_span) {
                rt->h2d(d_tok_ids, h_graph_tok_ids, (size_t)M * sizeof(int32_t));
            } else if (slots > 1 && h_tok_ring != nullptr && M <= h_tok_ring_stride) {
                // Event-guarded rotating pinned host ring so consecutive prefill_batch() chunks
                // across any slot never overwrite an in-flight async h2d(d_tok_ids, ...).
                const int r = tok_ring_next;
                tok_ring_next = (tok_ring_next + 1) % kTokRingSlots;
                if (tok_ring_armed[r]) {
                    rt->event_host_sync(tok_ring_ev[r]);
                    rt->event_host_reset(tok_ring_ev[r]);
                    tok_ring_armed[r] = false;
                }
                int* h_dst = h_tok_ring + (size_t)r * (size_t)h_tok_ring_stride;
                std::memcpy(h_dst, tokens.data(), (size_t)M * sizeof(int32_t));
                rt->h2d(d_tok_ids, h_dst, (size_t)M * sizeof(int32_t));
                rt->ccs_barrier_signal(tok_ring_ev[r]);
                tok_ring_armed[r] = true;
            } else {
                // Index pinned host ring by start_pos so back-to-back un-synced prefill chunks
                // never clobber an earlier chunk's in-flight async h2d(d_tok_ids, ...).
                int* h_dst = h_tok_ids + start_pos;
                std::memcpy(h_dst, tokens.data(), (size_t)M * sizeof(int32_t));
                rt->h2d(d_tok_ids, h_dst, (size_t)M * sizeof(int32_t));
            }
            launch_embed(d_tok_ids, d_res, M, cfg.normalize_tok_embeddings);
            if (vision != nullptr && vision->active()) {
                L0Runtime::DmaUnwindGuard guard(*rt);
                bool copied_any = false;
                for (const auto& span : vision->spans) {
                    if (span.num_tokens <= 0 || span.embeds_bf16 == nullptr) continue;
                    const int lo = std::max(start_pos, span.prompt_pos);
                    const int hi = std::min(start_pos + M, span.prompt_pos + span.num_tokens);
                    if (lo >= hi) continue;
                    const size_t n_rows = (size_t)(hi - lo);
                    const size_t bytes = n_rows * (size_t)D * sizeof(uint16_t);
                    void* dst = static_cast<uint8_t*>(d_res) + (size_t)(lo - start_pos) * (size_t)D * sizeof(uint16_t);
                    const uint16_t* src = span.embeds_bf16 + (size_t)(lo - span.prompt_pos) * (size_t)D;
                    rt->h2d(dst, src, bytes);
                    copied_any = true;
                }
                if (copied_any) rt->sync();
            }
        } else {
            if (io == nullptr) throw std::runtime_error("MuseGlimmer: non-first PP stage requires StageState");
            const int p2p_s = io->p2p_slot & 1;
            if (io->via_p2p && in_link_ready[p2p_s] != nullptr && link_inbox_dev[p2p_s] != nullptr &&
                act_bytes <= link_inbox_bytes) {
                rt->ccs_wait(in_link_ready[p2p_s]);
                rt->ccs_reset_event(in_link_ready[p2p_s]);
                rt->d2d(d_res, link_inbox_dev[p2p_s], act_bytes);
                if (in_link_free[p2p_s] != nullptr) rt->ccs_barrier_signal(in_link_free[p2p_s]);
            } else if (io->hidden_pinned != nullptr && io->hidden_pinned_elems >= (size_t)M * (size_t)D) {
                rt->h2d(d_res, io->hidden_pinned, act_bytes);
            } else {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(d_res, io->hidden.data(), act_bytes);
                rt->sync();
            }
        }

        if (lb == 0 && n_taps > 0) {
            capture_tap_if_needed(0, M, io);
        }

        // First layer in this stage starts with centered input_layernorm.
        if (!layers.empty()) {
            rt->launch(k_centered_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_res, layers[0].input_ln, d_h, M, D, cfg.rms_norm_eps, 1);
        }

        // Target XMX gating: prefill (M > 16) uses L2-Strip XMX; verify (M <= 16) uses 1-launch 0-ULP XMX.
        const bool target_allow_xmx = (!multi_span || multi_span_prefill) && ((M > 16) || (xmx_verify && M >= 5));
        bool h_i8_valid = false; // tracks whether d_xi8/d_xsc/d_xgsum already hold quantized d_h
        bool final_norm_done = false;
        bool exl3_qkvg_rot_ready  = false; // previous layer fused norm+4-way rot into d_exl3_a_f16
        bool exl3_mlp_rot_ready   = false; // post-attn fused norm+2-way rot into d_exl3_a_f16
        bool exl3_dp_qkvg_prepped = false; // previous layer fused sandwich norm + 4-way H128 per-row INT8 actq
        bool exl3_dp_mlp_prepped  = false; // post-attn fused sandwich norm + 2-way H128 per-row INT8 actq
        bool kroq_qkvg_prepped    = false; // previous layer fused sandwich norm + 4-way KroQ INT8 actq
        bool kroq_mlp_prepped     = false; // post-attn fused sandwich norm + 2-way KroQ INT8 actq
        bool tp2_attn_strips_predecoded = false; // previous layer MLP BCS tail pre-decoded next layer gate/q/o strips into d_mlp_g
        bool tp2_mlp_strips_predecoded  = false; // current layer Attn BCS tail pre-decoded MLP gate/up/down strips into d_mlp_g/d_mlp_act

        auto can_exl3_quad_qkvg = [&](const MuseLayerWeights& w) -> bool {
            if (M > 64 || !exl3_sk.quad_enabled || w.fused_qkvg || w.lora_scale != 0.0f) return false;
            if (w.q_proj.fmt != MuseQuantFormat::EXL3_MUL1 || w.gate_proj.fmt != MuseQuantFormat::EXL3_MUL1 ||
                w.k_proj.fmt != MuseQuantFormat::EXL3_MUL1 || w.v_proj.fmt != MuseQuantFormat::EXL3_MUL1) return false;
            if (w.q_proj.exl3_parts.size() != 1 || w.gate_proj.exl3_parts.size() != 1 ||
                w.k_proj.exl3_parts.size() != 1 || w.v_proj.exl3_parts.size() != 1) return false;
            const int b = w.q_proj.exl3_parts[0].bits2;
            if (w.gate_proj.exl3_parts[0].bits2 != b || w.k_proj.exl3_parts[0].bits2 != b ||
                w.v_proj.exl3_parts[0].bits2 != b) return false;
            if (exl3_quad_kernel(exl3_sk, b) == nullptr) return false;
            return 4ULL * (size_t)M * (size_t)D * sizeof(uint16_t) <= exl3_a_f16_bytes;
        };
        auto can_exl3_quad_mlp_gu = [&](const MuseLayerWeights& w) -> bool {
            if (M > 64 || !exl3_sk.quad_enabled || w.fused_mlp_gu || w.lora_scale != 0.0f) return false;
            if (w.mlp_gate.fmt != MuseQuantFormat::EXL3_MUL1 || w.mlp_up.fmt != MuseQuantFormat::EXL3_MUL1) return false;
            if (w.mlp_gate.exl3_parts.size() != 1 || w.mlp_up.exl3_parts.size() != 1) return false;
            const int b = w.mlp_gate.exl3_parts[0].bits2;
            if (w.mlp_up.exl3_parts[0].bits2 != b || exl3_quad_kernel(exl3_sk, b) == nullptr) return false;
            return 2ULL * (size_t)M * (size_t)D * sizeof(uint16_t) <= exl3_a_f16_bytes;
        };
        auto can_exl3_s2_gate_o = [&](const MuseLayerWeights& w) -> bool {
            if ((multi_span_prefill && !packed_exl3) || M > kMaxVerify || !use_s2_gate_rot || k_gqa_splitkv_s2_gate_exl3_rot_sum == nullptr) return false;
            if (!exl3_sk.quad_enabled || w.fused_qkvg || w.lora_scale != 0.0f) return false;
            if (w.o_proj.fmt != MuseQuantFormat::EXL3_MUL1 || w.o_proj.exl3_parts.size() != 1) return false;
            const auto& op = w.o_proj.exl3_parts[0];
            if (exl3_quad_kernel(exl3_sk, op.bits2) == nullptr) return false;
            if ((op.N / 128) * ((M + 15) / 16) < 32) return false;
            return (size_t)M * (size_t)op.K * sizeof(uint16_t) <= exl3_a_f16_bytes;
        };

        for (size_t idx = 0; idx < layers.size(); ++idx) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                rt->sync(); // drain in-flight h2d(d_tok_ids, h_tok_ids + start_pos) before caller reuses h_tok_ids
                return {};
            }
            const auto& lw = layers[idx];
            const int l = lw.layer_idx;

            const int q_dim = hq_local * HD;
            const int kv_dim = hkv_local * HD;
            const int qkvg_stride = 2 * q_dim + 2 * kv_dim;
            const int gate_off = q_dim + 2 * kv_dim;
            exl3_dp_mlp_prepped = false;
            kroq_mlp_prepped = false;
            const bool layer_attn_strips_predecoded = tp2_attn_strips_predecoded;
            tp2_attn_strips_predecoded = false;
            tp2_mlp_strips_predecoded = false;

            // 1. Attention Q/K/V/Gate projections (ONE shared matmul across ALL active slots!)
            bool q_and_gate_deferred = false;
            if (lw.fused_qkvg) {
                exl3_qkvg_rot_ready = false;
                exl3_dp_qkvg_prepped = false;
                kroq_qkvg_prepped = false;
                launch_linear_bf16(lw.qkvg_proj, d_h, d_qkvg, M, l, "qkvg_proj", h_i8_valid, target_allow_xmx);
                if (lw.lora_scale != 0.0f) {
                    const int kv_dim = hkv_local * HD;
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::QProj)],        d_h, d_qkvg, M, qkvg_stride, 0,              lw.lora_scale);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::KProj)],        d_h, d_qkvg, M, qkvg_stride, q_dim,          lw.lora_scale);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::VProj)],        d_h, d_qkvg, M, qkvg_stride, q_dim + kv_dim, lw.lora_scale);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::AttnGateProj)], d_h, d_qkvg, M, qkvg_stride, gate_off,       lw.lora_scale);
                }
                h_i8_valid = false;
            } else {
                bool did_prepped_dp_qkvg = false;
                if (kroq_qkvg_prepped && xefitq) {
                    kroq_qkvg_prepped = false;
                    auto run_kroq_prepped = [&](const MuseLinear& lin, void* out_ptr, int slot_idx, const char* pname) {
                        const KroqPreppedView v = kroq_prepped_view(slot_idx, M, D);
                        rt->ts_project(M, l, pname, [&] { return lin.weight_bytes; }, [&] {
                            xefitq->launch_prepped_linear(*rt, lin.xefitq_id, v.a_i8, v.sx, out_ptr, M, lin.N);
                        });
                    };
                    run_kroq_prepped(lw.q_proj,    d_q,    0, "q_proj");
                    run_kroq_prepped(lw.gate_proj, d_gate, 1, "gate_proj");
                    run_kroq_prepped(lw.k_proj,    d_k,    2, "k_proj");
                    run_kroq_prepped(lw.v_proj,    d_v,    3, "v_proj");
                    did_prepped_dp_qkvg = true;
                } else if (exl3_dp_qkvg_prepped) {
                    exl3_dp_qkvg_prepped = false;
                    exl3_qkvg_rot_ready = false;
                    const bool mlp_is_q4_pre = !use_xmx_bf16 && !use_bf16_act && (D % 256) == 0 && (inter_local % 16) == 0 &&
                        (lw.fused_mlp_gu ? (lw.mlp_gu.fmt == MuseQuantFormat::FRACTIONAL_Q4)
                                         : (lw.mlp_gate.fmt == MuseQuantFormat::FRACTIONAL_Q4 &&
                                            lw.mlp_up.fmt == MuseQuantFormat::FRACTIONAL_Q4));
                    q_and_gate_deferred = !(zc && lw.is_global) && !multi_span && !use_meta &&
                                          target_allow_xmx && !mlp_is_q4_pre &&
                                          muse_tp2_can_defer_q_and_gate(lw, l, M, q_dim, D);
                    auto run_prepped_qkvg = [&](const MuseLinear& lin, void* out_ptr, int slot_idx, const char* pname) {
                        const auto& part = lin.exl3_parts[0];
                        const Exl3DpScratch view = exl3_dp_i8_view(slot_idx, M, D);
                        Exl3DpPart dpp;
                        dpp.x = nullptr; dpp.suh = part.suh; dpp.w_pack = part.w_pack;
                        dpp.svh = part.svh; dpp.out = out_ptr;
                        dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                        dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                        dpp.prep_done = true; dpp.row_prep_done = true;
                        rt->ts_project(M, l, pname, [&] { return lin.weight_bytes; }, [&] {
                            exl3_dp_launch_part(*rt, exl3_dp, view, Exl3DpPath::StripInt8, dpp);
                        });
                    };
                    if (!q_and_gate_deferred) {
                        run_prepped_qkvg(lw.q_proj,    d_q,    0, "q_proj");
                        run_prepped_qkvg(lw.gate_proj, d_gate, 1, "gate_proj");
                    }
                    run_prepped_qkvg(lw.k_proj,    d_k,    2, "k_proj");
                    run_prepped_qkvg(lw.v_proj,    d_v,    3, "v_proj");
                    did_prepped_dp_qkvg = true;
                }
                bool did_quad_qkvg = did_prepped_dp_qkvg;
                if (!did_quad_qkvg && can_exl3_quad_qkvg(lw)) {
                    const Q4Exl3Part* qparts[4] = {
                        &lw.q_proj.exl3_parts[0], &lw.gate_proj.exl3_parts[0],
                        &lw.k_proj.exl3_parts[0], &lw.v_proj.exl3_parts[0]
                    };
                    void* qouts[4] = {d_q, d_gate, d_k, d_v};
                    rt->ts_project(M, l, "qkvg_quad", [&] {
                        return lw.q_proj.weight_bytes + lw.gate_proj.weight_bytes +
                               lw.k_proj.weight_bytes + lw.v_proj.weight_bytes;
                    }, [&] {
                        did_quad_qkvg = exl3_quad_launch(*rt, exl3_sk, 4, qparts, d_h,
                                                         d_exl3_a_f16, exl3_a_f16_bytes, qouts, M, 1,
                                                         exl3_qkvg_rot_ready, exl3_qkvg_rot_ready ? 1 : 0);
                    });
                }
                exl3_qkvg_rot_ready = false;
                if (!did_quad_qkvg) {
                    if (M == 1 && xefitq && lw.q_proj.is_xefitq() && lw.k_proj.is_xefitq() && lw.v_proj.is_xefitq() &&
                        xefitq->can_triple_qkv(lw.q_proj.xefitq_id, lw.k_proj.xefitq_id, lw.v_proj.xefitq_id)) {
                        rt->ts_project(M, l, "qkv_triple", [&] {
                            return lw.q_proj.weight_bytes + lw.k_proj.weight_bytes + lw.v_proj.weight_bytes;
                        }, [&] {
                            xefitq->launch_triple_qkv(*rt, lw.q_proj.xefitq_id, lw.k_proj.xefitq_id, lw.v_proj.xefitq_id,
                                                      d_h, d_q, d_k, d_v);
                        });
                        launch_linear_bf16(lw.gate_proj, d_h, d_gate, M, l, "gate_proj", false, target_allow_xmx);
                    } else {
                        const bool share_qkvg = (lw.q_proj.fmt == MuseQuantFormat::FRACTIONAL_Q4) && !use_xmx_bf16 &&
                                                !use_bf16_act && (D % 256) == 0;
                        const bool try_qg_pair = (M <= 16) && exl3_sk.pair_b8_enabled &&
                                                 lw.q_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                                                 lw.gate_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                                                 lw.q_proj.exl3_parts.size() == 1 &&
                                                 lw.gate_proj.exl3_parts.size() == 1 &&
                                                 lw.q_proj.exl3_parts[0].bits2 == 8 &&
                                                 lw.gate_proj.exl3_parts[0].bits2 == 8;
                        bool did_qg_pair = false;
                        bool did_kv_pair = false;
                        if (opt.tp_size == 1 && !q_and_gate_deferred && lw.lora_scale == 0.0f &&
                            M >= 2 && M <= 16 && xefitq &&
                            lw.q_proj.is_xefitq() && lw.gate_proj.is_xefitq() &&
                            lw.k_proj.is_xefitq() && lw.v_proj.is_xefitq()) {
                            rt->ts_project(M, l, "qgkv_quad_h2",
                                [&] { return lw.q_proj.weight_bytes + lw.gate_proj.weight_bytes +
                                             lw.k_proj.weight_bytes + lw.v_proj.weight_bytes; },
                                [&] {
                                    if (xefitq->try_launch_quad_batch_h2(*rt,
                                            lw.q_proj.xefitq_id, lw.gate_proj.xefitq_id,
                                            lw.k_proj.xefitq_id, lw.v_proj.xefitq_id,
                                            d_h, d_q, d_gate, d_k, d_v, M)) {
                                        did_qg_pair = true;
                                        did_kv_pair = true;
                                    }
                                });
                        }
                        if (!did_qg_pair && M == 1 && xefitq &&
                            lw.q_proj.is_xefitq() && lw.gate_proj.is_xefitq() &&
                            lw.k_proj.is_xefitq() && lw.v_proj.is_xefitq() &&
                            xefitq->can_quad_m1(lw.q_proj.xefitq_id, lw.gate_proj.xefitq_id,
                                                lw.k_proj.xefitq_id, lw.v_proj.xefitq_id)) {
                            rt->ts_project(M, l, "qgkv_quad_m1",
                                [&] { return lw.q_proj.weight_bytes + lw.gate_proj.weight_bytes +
                                             lw.k_proj.weight_bytes + lw.v_proj.weight_bytes; },
                                [&] {
                                    if (xefitq->try_launch_quad_m1(*rt,
                                            lw.q_proj.xefitq_id, lw.gate_proj.xefitq_id,
                                            lw.k_proj.xefitq_id, lw.v_proj.xefitq_id,
                                            d_h, d_q, d_gate, d_k, d_v)) {
                                        did_qg_pair = true;
                                        did_kv_pair = true;
                                    }
                                });
                        }
                        if (!did_qg_pair && M == 1 && xefitq && lw.q_proj.is_xefitq() && lw.gate_proj.is_xefitq() &&
                            xefitq->can_pair_m1(lw.q_proj.xefitq_id, lw.gate_proj.xefitq_id)) {
                            rt->ts_project(M, l, "qg_pair_m1", [&] { return lw.q_proj.weight_bytes + lw.gate_proj.weight_bytes; }, [&] {
                                did_qg_pair = xefitq->try_launch_pair_m1(*rt, lw.q_proj.xefitq_id, lw.gate_proj.xefitq_id,
                                                                         d_h, d_q, d_gate);
                            });
                        }
                        if (!did_qg_pair && try_qg_pair) {
                            rt->ts_project(M, l, "qg_proj", [&] { return lw.q_proj.weight_bytes + lw.gate_proj.weight_bytes; }, [&] {
                                did_qg_pair = exl3_pair_b8_launch(*rt, exl3_sk, lw.q_proj.exl3_parts[0], &lw.gate_proj.exl3_parts[0],
                                                                  d_h, d_exl3_a_f16, exl3_a_f16_bytes, d_q, d_gate, M, 1);
                            });
                        }
                        if (share_qkvg && !h_i8_valid) {
                            rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                       d_h, d_xi8, d_xsc, d_xgsum, M, D);
                        }
                        if (!did_qg_pair) {
                            launch_linear_bf16(lw.q_proj,    d_h, d_q,    M, l, "q_proj",    share_qkvg, target_allow_xmx);
                        }
                        if (!did_kv_pair && M == 1 && xefitq && lw.k_proj.is_xefitq() && lw.v_proj.is_xefitq() &&
                            xefitq->can_pair_m1(lw.k_proj.xefitq_id, lw.v_proj.xefitq_id)) {
                            rt->ts_project(M, l, "kv_pair_m1", [&] { return lw.k_proj.weight_bytes + lw.v_proj.weight_bytes; }, [&] {
                                did_kv_pair = xefitq->try_launch_pair_m1(*rt, lw.k_proj.xefitq_id, lw.v_proj.xefitq_id,
                                                                         d_h, d_k, d_v);
                            });
                        }
                        if (!did_kv_pair && M <= 16 && lw.k_proj.fmt == MuseQuantFormat::EXL3_MUL1 && lw.v_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                            lw.k_proj.exl3_parts.size() == 1 && lw.v_proj.exl3_parts.size() == 1 &&
                            lw.k_proj.exl3_parts[0].bits2 == 8 && lw.v_proj.exl3_parts[0].bits2 == 8) {
                            rt->ts_project(M, l, "kv_proj", [&] { return lw.k_proj.weight_bytes + lw.v_proj.weight_bytes; }, [&] {
                                did_kv_pair = exl3_pair_kv_sk_b8_launch(*rt, exl3_sk, lw.k_proj.exl3_parts[0], lw.v_proj.exl3_parts[0],
                                                                        d_h, d_k, d_v, M, 1);
                            });
                        }
                        if (!did_kv_pair) {
                            launch_linear_bf16(lw.k_proj,    d_h, d_k,    M, l, "k_proj",    share_qkvg, target_allow_xmx);
                            launch_linear_bf16(lw.v_proj,    d_h, d_v,    M, l, "v_proj",    share_qkvg, target_allow_xmx);
                        }
                        if (!did_qg_pair) {
                            launch_linear_bf16(lw.gate_proj, d_h, d_gate, M, l, "gate_proj", share_qkvg, target_allow_xmx);
                        }
                    }
                }
                if (lw.lora_scale != 0.0f) {
                    const int kv_dim = hkv_local * HD;
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::QProj)],        d_h, d_q,    M, q_dim,  0, lw.lora_scale, lw.q_proj.xefitq_id);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::KProj)],        d_h, d_k,    M, kv_dim, 0, lw.lora_scale, lw.k_proj.xefitq_id);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::VProj)],        d_h, d_v,    M, kv_dim, 0, lw.lora_scale, lw.v_proj.xefitq_id);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::AttnGateProj)], d_h, d_gate, M, q_dim,  0, lw.lora_scale, lw.gate_proj.xefitq_id);
                }
                h_i8_valid = false;
            }

            // 2-3. QK-norm + RoPE/NoPE + KV store + Attention:
            //      - Multi-slot decode/verify (spans.size() > 1): fused 1-launch batch kernels across all slots!
            //      - Single-span (slots == 1 or single-slot prefill_batch): direct slot-offset kernels.
            const int swa_win = lw.is_global ? 0 : cfg.sliding_window;
            const int n_splits = lw.is_global ? 32 : 16; // fixed per layer type -> 0-ULP M-invariant (ndiff = 0)!
            bool o_proj_rot_ready = false;
            bool did_fused_attn_o_ar = false;
            const bool fuse_s2_o = can_exl3_s2_gate_o(lw);
            auto launch_splitkv_s2 = [&](int rows_s2, int row_offset = 0) {
                // Each packed span has separate attention scratch, but Gate,
                // rotated activations and FP32 row sums use packed row indices.
                const size_t base = (size_t)row_offset * q_dim;
                if (fuse_s2_o && (rows_s2 == M || packed_exl3)) {
                    rt->launch(k_gqa_splitkv_s2_gate_exl3_rot_sum, (uint32_t)rows_s2, 1, 1, 256, 1, 1,
                               d_skv_m, d_skv_l, d_skv_o,
                               static_cast<uint16_t*>(d_gate) + base, lw.o_proj.exl3_parts[0].suh,
                               static_cast<uint16_t*>(d_exl3_a_f16) + base,
                               static_cast<float*>(exl3_sk.pair_asum) + (size_t)row_offset * kExl3AsumPartStride,
                               rows_s2, hq_local, n_splits, 1);
                    o_proj_rot_ready = true;
                } else {
                    rt->launch(k_gqa_splitkv_s2, (uint32_t)hq_local, (uint32_t)rows_s2, 1, 16, 1, 1,
                               d_skv_m, d_skv_l, d_skv_o, static_cast<uint16_t*>(d_attn_o) + base,
                               rows_s2, hq_local, n_splits);
                }
            };
            if (zc && lw.is_global) {
                const int gl = lw.global_idx;
                void* dummy_i32 = d_slot_ids ? d_slot_ids : d_tok_ids;
                void* dummy_pos = d_pos_ids ? d_pos_ids : d_tok_ids;
                if (multi_span) {
                    uint64_t* blk_tbl = zc->layer_tbl_dev(gl);
                    if (lw.fused_qkvg) {
                        rt->launch(zc->k_qkvg, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_qkvg, d_q, blk_tbl, d_slot_ids, d_pos_ids,
                                   M, hq_local, hkv_local, HD, qkvg_stride, zc->max_blocks, 1, 0,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(zc->k_qkv, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, blk_tbl, d_slot_ids, d_pos_ids,
                                   M, hq_local, hkv_local, HD, zc->max_blocks, 1, 0,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                    rt->launch(zc->k_s1, (uint32_t)hkv_local, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                               d_q, blk_tbl, d_slot_ids, d_pos_ids, d_skv_m, d_skv_l, d_skv_o,
                               M, hq_local, hkv_local, zc->max_blocks, 1, 0, attn_scale, n_splits);
                    launch_splitkv_s2(M);
                } else {
                    const Span& sp = spans[0];
                    if (gl == 0) zc->prepare_slot_write(sp.slot, sp.position, sp.position + M);
                    uint64_t* slot_blks = zc->slot_tbl_dev(gl, sp.slot);
                    if (lw.fused_qkvg) {
                        rt->launch(zc->k_qkvg, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_qkvg, d_q, slot_blks, dummy_i32, dummy_pos,
                                   M, hq_local, hkv_local, HD, qkvg_stride, zc->max_blocks, 0, sp.position,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(zc->k_qkv, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, slot_blks, dummy_i32, dummy_pos,
                                   M, hq_local, hkv_local, HD, zc->max_blocks, 0, sp.position,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                    if (M <= kMaxVerify) {
                        rt->launch(zc->k_s1, (uint32_t)hkv_local, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                                   d_q, slot_blks, dummy_i32, dummy_pos, d_skv_m, d_skv_l, d_skv_o,
                                   M, hq_local, hkv_local, zc->max_blocks, 0, sp.position, attn_scale, n_splits);
                        launch_splitkv_s2(M);
                    } else {
                        rt->launch(zc->k_pre_xmx, ceil_div_u32(M, 8), (uint32_t)hkv_local, 1, 256, 1, 1,
                                   d_q, slot_blks, d_attn_o, M, hq_local, hkv_local, sp.position, attn_scale);
                    }
                }
            } else if (multi_span && !multi_span_prefill) {
                if (lw.fused_qkvg) {
                    if (lw.kv_q4) {
                        rt->launch(k_qk_norm_kv_q4_qkvg_batch, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_qkvg, d_q, lw.k_cache, lw.k_sc, lw.k_off, lw.v_cache, lw.v_sc, lw.v_off,
                                   d_slot_ids, d_pos_ids, M, hq_local, hkv_local, HD, qkvg_stride,
                                   (uint64_t)lw.kv_slot_elems, (uint64_t)lw.sc_slot_elems,
                                   cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(k_qk_norm_rope_kv_qkvg_batch_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_qkvg, d_q, lw.k_cache, lw.v_cache, d_slot_ids, d_pos_ids,
                                   M, hq_local, hkv_local, HD, qkvg_stride,
                                   (uint64_t)lw.kv_slot_elems, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                } else {
                    if (lw.kv_q4) {
                        rt->launch(k_qk_norm_kv_q4_batch, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, lw.k_cache, lw.k_sc, lw.k_off, lw.v_cache, lw.v_sc, lw.v_off,
                                   d_slot_ids, d_pos_ids, M, hq_local, hkv_local, HD,
                                   (uint64_t)lw.kv_slot_elems, (uint64_t)lw.sc_slot_elems,
                                   cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(k_qk_norm_rope_kv_batch_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, lw.k_cache, lw.v_cache, d_slot_ids, d_pos_ids,
                                   M, hq_local, hkv_local, HD,
                                   (uint64_t)lw.kv_slot_elems, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                }
                if (lw.kv_q4) {
                    if (use_xmx_verify_attn_q4 && k_gqa_splitkv_batch_q4_xmx != nullptr && num_attn_blocks > 0) {
                        rt->launch(k_gqa_splitkv_batch_q4_xmx,
                                   (uint32_t)num_attn_blocks, (uint32_t)hkv_local, (uint32_t)n_splits,
                                   256, 1, 1,
                                   d_q, lw.k_cache, lw.k_sc, lw.k_off, lw.v_cache, lw.v_sc, lw.v_off,
                                   d_attn_blocks, d_skv_m, d_skv_l, d_skv_o,
                                   num_attn_blocks, hq_local, hkv_local,
                                   (uint64_t)lw.kv_slot_elems, (uint64_t)lw.sc_slot_elems,
                                   attn_scale, n_splits);
                    } else {
                        rt->launch(k_gqa_splitkv_s1_batch_q4, (uint32_t)hkv_local, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                                   d_q, lw.k_cache, lw.k_sc, lw.k_off, lw.v_cache, lw.v_sc, lw.v_off,
                                   d_slot_ids, d_pos_ids, d_skv_m, d_skv_l, d_skv_o,
                                   M, hq_local, hkv_local,
                                   (uint64_t)lw.kv_slot_elems, (uint64_t)lw.sc_slot_elems,
                                   attn_scale, n_splits);
                    }
                } else {
                    if (use_xmx_verify_attn && k_gqa_splitkv_batch_bf16_xmx != nullptr && num_attn_blocks > 0 &&
                        ((lw.kv_slot_elems * sizeof(uint16_t)) & 63ULL) == 0) {
                        rt->launch(k_gqa_splitkv_batch_bf16_xmx,
                                   (uint32_t)num_attn_blocks, (uint32_t)hkv_local, (uint32_t)n_splits,
                                   256, 1, 1,
                                   d_q, lw.k_cache, lw.v_cache, d_attn_blocks,
                                   d_skv_m, d_skv_l, d_skv_o,
                                   num_attn_blocks, hq_local, hkv_local,
                                   (uint64_t)lw.kv_slot_elems, lw.ring_cap, swa_win,
                                   attn_scale, n_splits);
                    } else {
                        rt->launch(k_gqa_splitkv_s1_batch_bf16, (uint32_t)hkv_local, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                                   d_q, lw.k_cache, lw.v_cache, d_slot_ids, d_pos_ids,
                                   d_skv_m, d_skv_l, d_skv_o,
                                   M, hq_local, hkv_local,
                                   (uint64_t)lw.kv_slot_elems, lw.ring_cap, swa_win, attn_scale, n_splits);
                    }
                }
                launch_splitkv_s2(M);
            } else if (multi_span && multi_span_prefill) {
                int row_off = 0;
                for (const auto& sp : spans) {
                    const int sp_M = sp.rows;
                    const int sp_pos = sp.position;
                    const size_t kv_off_b = lw.kv_q4
                                                ? ((size_t)sp.slot * lw.kv_slot_elems)
                                                : ((size_t)sp.slot * lw.kv_slot_elems * sizeof(uint16_t));
                    const size_t sc_off_b = (size_t)sp.slot * lw.sc_slot_elems * sizeof(uint16_t);
                    void* kc = static_cast<uint8_t*>(lw.k_cache) + kv_off_b;
                    void* vc = static_cast<uint8_t*>(lw.v_cache) + kv_off_b;
                    void* ks = lw.k_sc  ? static_cast<uint8_t*>(lw.k_sc)  + sc_off_b : nullptr;
                    void* ko = lw.k_off ? static_cast<uint8_t*>(lw.k_off) + sc_off_b : nullptr;
                    void* vs = lw.v_sc  ? static_cast<uint8_t*>(lw.v_sc)  + sc_off_b : nullptr;
                    void* vo = lw.v_off ? static_cast<uint8_t*>(lw.v_off) + sc_off_b : nullptr;
                    void* q_ptr    = static_cast<uint8_t*>(d_q)      + (size_t)row_off * (size_t)q_dim * sizeof(uint16_t);
                    void* k_ptr    = static_cast<uint8_t*>(d_k)      + (size_t)row_off * (size_t)kv_dim * sizeof(uint16_t);
                    void* v_ptr    = static_cast<uint8_t*>(d_v)      + (size_t)row_off * (size_t)kv_dim * sizeof(uint16_t);
                    void* o_ptr    = static_cast<uint8_t*>(d_attn_o) + (size_t)row_off * (size_t)q_dim * sizeof(uint16_t);
                    void* qkvg_ptr = lw.fused_qkvg
                                         ? (static_cast<uint8_t*>(d_qkvg) + (size_t)row_off * (size_t)qkvg_stride * sizeof(uint16_t))
                                         : nullptr;
                    if (lw.fused_qkvg) {
                        if (lw.kv_q4) {
                            rt->launch(k_qk_norm_kv_q4_qkvg, (uint32_t)(hq_local + hkv_local), (uint32_t)sp_M, 1, 64, 1, 1,
                                       qkvg_ptr, q_ptr, kc, ks, ko, vc, vs, vo,
                                       sp_M, hq_local, hkv_local, HD, qkvg_stride, sp_pos, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        } else {
                            rt->launch(k_qk_norm_rope_kv_qkvg_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)sp_M, 1, 64, 1, 1,
                                       qkvg_ptr, q_ptr, kc, vc,
                                       sp_M, hq_local, hkv_local, HD, qkvg_stride, sp_pos, lw.ring_cap,
                                       lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        }
                    } else if (lw.kv_q4) {
                        rt->launch(k_qk_norm_kv_q4, (uint32_t)(hq_local + hkv_local), (uint32_t)sp_M, 1, 64, 1, 1,
                                   q_ptr, k_ptr, v_ptr, kc, ks, ko, vc, vs, vo,
                                   sp_M, hq_local, hkv_local, HD, sp_pos, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(k_qk_norm_rope_kv_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)sp_M, 1, 64, 1, 1,
                                   q_ptr, k_ptr, v_ptr, kc, vc,
                                   sp_M, hq_local, hkv_local, HD, sp_pos, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                    // Match single-span XMX attention for short spans, including
                    // the tiny post-checkpoint suffix at the end of a prompt.
                    if (lw.kv_q4) {
                        if (packed_exl3 && sp_M <= kMaxVerify && use_xmx_verify_attn_q4) {
                            const bool r16 = (sp_M > 8) && (hkv_local > 1);
                            rt->launch(r16 ? k_gqa_splitkv_q4_xmx_r16 : k_gqa_splitkv_q4_xmx, ceil_div_u32(sp_M, r16 ? 16 : 8),
                                       (uint32_t)hkv_local, (uint32_t)n_splits, r16 ? 512u : 256u, 1, 1,
                                       q_ptr, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, sp_M, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(sp_M, row_off);
                        } else if (sp_M == 1) {
                            rt->launch(k_gqa_splitkv_s1_q4, (uint32_t)hkv_local, (uint32_t)n_splits, 1u, 256, 1, 1,
                                       q_ptr, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, 1, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(sp_M, row_off);
                        } else if (sp_M <= kMaxVerify) {
                            rt->launch(k_gqa_splitkv_s1_q4_m4, (uint32_t)hkv_local, (uint32_t)n_splits, ceil_div_u32(sp_M, 4), 256, 1, 1,
                                       q_ptr, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, sp_M, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(sp_M, row_off);
                        } else {
                            ze_kernel_handle_t k_q4_pre = k_gqa_prefill_q4_xmx;
                            uint32_t q4_rm = 8u, q4_wgs = 256u;
                            if (use_q4_bc32_prefill && k_gqa_prefill_q4_xmx_r16_bc32 != nullptr) {
                                k_q4_pre = k_gqa_prefill_q4_xmx_r16_bc32; q4_rm = 16u; q4_wgs = 512u;
                            } else if (k_gqa_prefill_q4_xmx_r16 != nullptr) {
                                k_q4_pre = k_gqa_prefill_q4_xmx_r16; q4_rm = 16u; q4_wgs = 512u;
                            }
                            rt->launch(k_q4_pre, ceil_div_u32(sp_M, q4_rm), (uint32_t)hkv_local, 1, q4_wgs, 1, 1,
                                       q_ptr, kc, ks, ko, vc, vs, vo, o_ptr,
                                       sp_M, hq_local, hkv_local, sp_pos, attn_scale);
                        }
                    } else if (packed_exl3 && sp_M <= kMaxVerify && use_xmx_verify_attn) {
                        rt->launch(k_gqa_splitkv_xmx, ceil_div_u32(sp_M, 8), (uint32_t)hkv_local, (uint32_t)n_splits, 256, 1, 1,
                                   q_ptr, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   sp_M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(sp_M, row_off);
                    } else if (sp_M == 1) {
                        rt->launch(k_gqa_splitkv_s1_bf16, (uint32_t)hkv_local, (uint32_t)n_splits, 1u, 256, 1, 1,
                                   q_ptr, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   1, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(sp_M, row_off);
                    } else if (sp_M <= kMaxVerify) {
                        rt->launch(k_gqa_splitkv_s1_bf16_m4, (uint32_t)hkv_local, (uint32_t)n_splits, ceil_div_u32(sp_M, 4), 256, 1, 1,
                                   q_ptr, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   sp_M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(sp_M, row_off);
                    } else {
                        const int gqa_n = (hkv_local > 0) ? (hq_local / hkv_local) : 0;
                        const bool bf16_r64h4 = use_bf16_r64h4_prefill && use_bf16_r16_prefill &&
                                                (gqa_n >= 4) && ((gqa_n % 4) == 0) && (sp_M >= 64) &&
                                                (k_gqa_prefill_xmx_r64_h4_bc32 != nullptr);
                        if (bf16_r64h4) {
                            rt->launch(k_gqa_prefill_xmx_r64_h4_bc32,
                                       ceil_div_u32(sp_M, 64u), (uint32_t)(hkv_local * (gqa_n / 4)), 1,
                                       512u, 1, 1,
                                       q_ptr, kc, vc, o_ptr,
                                       sp_M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale);
                        } else {
                            const bool bf16_bc32 = use_bf16_bc32_fast_prefill && use_bf16_r16_prefill && (sp_M >= 64) && (k_gqa_prefill_xmx_r16_bc32_fast != nullptr);
                            const bool bf16_r16 = bf16_bc32 || (use_bf16_r16_prefill && (packed_exl3 || sp_M >= 256) &&
                                                                k_gqa_prefill_xmx_r16 != nullptr);
                            ze_kernel_handle_t k_bf16_pre = bf16_bc32 ? k_gqa_prefill_xmx_r16_bc32_fast
                                                                      : (bf16_r16 ? k_gqa_prefill_xmx_r16 : k_gqa_prefill_xmx);
                            rt->launch(k_bf16_pre,
                                       ceil_div_u32(sp_M, bf16_r16 ? 16u : 8u), (uint32_t)hkv_local, 1,
                                       bf16_r16 ? 512u : 256u, 1, 1,
                                       q_ptr, kc, vc, o_ptr,
                                       sp_M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale);
                        }
                    }
                    row_off += sp_M;
                }
            } else {
                const Span& sp = spans[0];
                const int sp_pos = sp.position;
                const size_t kv_off_b = lw.kv_q4
                                            ? ((size_t)sp.slot * lw.kv_slot_elems)
                                            : ((size_t)sp.slot * lw.kv_slot_elems * sizeof(uint16_t));
                const size_t sc_off_b = (size_t)sp.slot * lw.sc_slot_elems * sizeof(uint16_t);
                void* kc = static_cast<uint8_t*>(lw.k_cache) + kv_off_b;
                void* vc = static_cast<uint8_t*>(lw.v_cache) + kv_off_b;
                void* ks = lw.k_sc  ? static_cast<uint8_t*>(lw.k_sc)  + sc_off_b : nullptr;
                void* ko = lw.k_off ? static_cast<uint8_t*>(lw.k_off) + sc_off_b : nullptr;
                void* vs = lw.v_sc  ? static_cast<uint8_t*>(lw.v_sc)  + sc_off_b : nullptr;
                void* vo = lw.v_off ? static_cast<uint8_t*>(lw.v_off) + sc_off_b : nullptr;

                if (use_meta) {
                    void* rf = get_or_create_rope_inv_freq(lw.use_rope ? lw.rope_theta : 10000.0f, HD);
                    if (lw.fused_qkvg) {
                        if (lw.kv_q4) {
                            rt->launch(k_qk_norm_kv_q4_qkvg_meta, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                       d_qkvg, d_q, kc, ks, ko, vc, vs, vo, d_step_meta,
                                       M, hq_local, hkv_local, HD, qkvg_stride, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        } else {
                            rt->launch(k_qk_norm_rope_kv_qkvg_meta_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                       d_qkvg, d_q, kc, vc, d_step_meta, rf,
                                       M, hq_local, hkv_local, HD, qkvg_stride, lw.ring_cap,
                                       lw.use_rope ? 1 : 0, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        }
                    } else if (lw.kv_q4) {
                        rt->launch(k_qk_norm_kv_q4_meta, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, kc, ks, ko, vc, vs, vo, d_step_meta,
                                   M, hq_local, hkv_local, HD, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else {
                        rt->launch(k_qk_norm_rope_kv_meta_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, kc, vc, d_step_meta, rf,
                                   M, hq_local, hkv_local, HD, lw.ring_cap,
                                   lw.use_rope ? 1 : 0, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    }
                    if (lw.kv_q4) {
                        const bool r16 = (M > 8) && (hkv_local > 1 || n_splits >= 32) && (k_gqa_splitkv_q4_xmx_r16_meta != nullptr);
                        rt->launch(r16 ? k_gqa_splitkv_q4_xmx_r16_meta : k_gqa_splitkv_q4_xmx_meta,
                                   ceil_div_u32(M, r16 ? 16 : 8), (uint32_t)hkv_local, (uint32_t)n_splits,
                                   r16 ? 512u : 256u, 1, 1,
                                   d_q, kc, ks, ko, vc, vs, vo,
                                   d_skv_m, d_skv_l, d_skv_o, d_step_meta,
                                   M, hq_local, hkv_local, attn_scale, n_splits);
                    } else {
                        const bool r16 = (M > 8) && (hkv_local > 1 || n_splits >= 32) && (k_gqa_splitkv_xmx_r16_meta != nullptr);
                        rt->launch(r16 ? k_gqa_splitkv_xmx_r16_meta : k_gqa_splitkv_xmx_meta,
                                   ceil_div_u32(M, r16 ? 16 : 8), (uint32_t)hkv_local, (uint32_t)n_splits,
                                   r16 ? 512u : 256u, 1, 1,
                                   d_q, kc, vc, d_skv_m, d_skv_l, d_skv_o, d_step_meta,
                                   M, hq_local, hkv_local, lw.ring_cap, swa_win, attn_scale, n_splits);
                    }
                    launch_splitkv_s2(M);
                } else {
                    if (lw.fused_qkvg) {
                        if (lw.kv_q4) {
                            rt->launch(k_qk_norm_kv_q4_qkvg, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                       d_qkvg, d_q, kc, ks, ko, vc, vs, vo,
                                       M, hq_local, hkv_local, HD, qkvg_stride, sp_pos, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        } else {
                            rt->launch(k_qk_norm_rope_kv_qkvg_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                       d_qkvg, d_q, kc, vc,
                                       M, hq_local, hkv_local, HD, qkvg_stride, sp_pos, lw.ring_cap,
                                       lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        }
                    } else if (lw.kv_q4) {
                        rt->launch(k_qk_norm_kv_q4, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                   d_q, d_k, d_v, kc, ks, ko, vc, vs, vo,
                                   M, hq_local, hkv_local, HD, sp_pos, cfg.qk_scale_factor, cfg.rms_norm_eps);
                    } else if (!q_and_gate_deferred) {
                        if (M > 16 && HD == 128 && k_qk_norm_rope_kv_bf16_row_d128 != nullptr) {
                            rt->launch(k_qk_norm_rope_kv_bf16_row_d128, (uint32_t)M, 1, 1, 256, 1, 1,
                                       d_q, d_k, d_v, kc, vc,
                                       M, hq_local, hkv_local, sp_pos, lw.ring_cap,
                                       lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        } else {
                            rt->launch(k_qk_norm_rope_kv_bf16, (uint32_t)(hq_local + hkv_local), (uint32_t)M, 1, 64, 1, 1,
                                       d_q, d_k, d_v, kc, vc,
                                       M, hq_local, hkv_local, HD, sp_pos, lw.ring_cap,
                                       lw.use_rope ? 1 : 0, lw.rope_theta, cfg.qk_scale_factor, cfg.rms_norm_eps);
                        }
                    }

                    if (lw.kv_q4) {
                        if (M <= kMaxVerify && use_xmx_verify_attn_q4) {
                            // Both work-group shapes give the same bytes per row, so M=1 matches any verify batch.
                            const bool r16 = (M > 8) && (hkv_local > 1 || n_splits >= 32) && (k_gqa_splitkv_q4_xmx_r16 != nullptr);
                            rt->launch(r16 ? k_gqa_splitkv_q4_xmx_r16 : k_gqa_splitkv_q4_xmx, ceil_div_u32(M, r16 ? 16 : 8),
                                       (uint32_t)hkv_local, (uint32_t)n_splits, r16 ? 512u : 256u, 1, 1,
                                       d_q, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, M, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(M);
                        } else if (M == 1) {
                            rt->launch(k_gqa_splitkv_s1_q4, (uint32_t)hkv_local, (uint32_t)n_splits, 1u, 256, 1, 1,
                                       d_q, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, 1, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(1);
                        } else if (M <= kMaxVerify) {
                            rt->launch(k_gqa_splitkv_s1_q4_m4, (uint32_t)hkv_local, (uint32_t)n_splits, ceil_div_u32(M, 4), 256, 1, 1,
                                       d_q, kc, ks, ko, vc, vs, vo,
                                       d_skv_m, d_skv_l, d_skv_o, M, hq_local, hkv_local, sp_pos, attn_scale, n_splits);
                            launch_splitkv_s2(M);
                        } else {
                            const bool bc32 = use_q4_bc32_prefill && (k_gqa_prefill_q4_xmx_r16_bc32 != nullptr);
                            const bool r16  = bc32 || (k_gqa_prefill_q4_xmx_r16 != nullptr);
                            ze_kernel_handle_t k_q4p = bc32 ? k_gqa_prefill_q4_xmx_r16_bc32
                                                            : (r16 ? k_gqa_prefill_q4_xmx_r16 : k_gqa_prefill_q4_xmx);
                            rt->launch(k_q4p, ceil_div_u32(M, r16 ? 16 : 8),
                                       (uint32_t)hkv_local, 1, r16 ? 512u : 256u, 1, 1,
                                       d_q, kc, ks, ko, vc, vs, vo, d_attn_o,
                                       M, hq_local, hkv_local, sp_pos, attn_scale);
                        }
                    } else if (M <= kMaxVerify && use_xmx_verify_attn) {
                        rt->launch(k_gqa_splitkv_xmx, ceil_div_u32(M, 8), (uint32_t)hkv_local, (uint32_t)n_splits, 256, 1, 1,
                                   d_q, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(M);
                    } else if (M == 1) {
                        rt->launch(k_gqa_splitkv_s1_bf16, (uint32_t)hkv_local, (uint32_t)n_splits, 1u, 256, 1, 1,
                                   d_q, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   1, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(1);
                    } else if (M <= kMaxVerify) {
                        rt->launch(k_gqa_splitkv_s1_bf16_m4, (uint32_t)hkv_local, (uint32_t)n_splits, ceil_div_u32(M, 4), 256, 1, 1,
                                   d_q, kc, vc, d_skv_m, d_skv_l, d_skv_o,
                                   M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale, n_splits);
                        launch_splitkv_s2(M);
                    } else {
                        const int gqa_n = (hkv_local > 0) ? (hq_local / hkv_local) : 0;
                        const bool r64h4 = use_bf16_r64h4_prefill && use_bf16_r16_prefill &&
                                           (gqa_n >= 4) && ((gqa_n % 4) == 0) && (M >= 64) &&
                                           (k_gqa_prefill_xmx_r64_h4_bc32 != nullptr);
                        if (r64h4) {
                            const bool mlp_is_q4 = !use_xmx_bf16 && !use_bf16_act && (D % 256) == 0 && (inter_local % 16) == 0 &&
                                (lw.fused_mlp_gu ? (lw.mlp_gu.fmt == MuseQuantFormat::FRACTIONAL_Q4)
                                                 : (lw.mlp_gate.fmt == MuseQuantFormat::FRACTIONAL_Q4 &&
                                                    lw.mlp_up.fmt == MuseQuantFormat::FRACTIONAL_Q4));
                            const bool fuse_mlp_actq2 = target_allow_xmx && (M > 16) && !lw.fused_mlp_gu && (lw.lora_scale == 0.0f) &&
                                                        (D <= 8192) && ((D % 128) == 0) && (D >= 512) &&
                                                        can_exl3_dp_i8_part(lw.mlp_gate, M, D, l) &&
                                                        can_exl3_dp_i8_part(lw.mlp_up,   M, D, l);
                            const bool can_predecode_mlp = fuse_mlp_actq2;
                            if (target_allow_xmx && !mlp_is_q4 &&
                                muse_tp2_sliced_attn_and_o_proj_ar(
                                    lw, l, kc, vc, M, sp_pos, swa_win, attn_scale, q_dim, D,
                                    fuse_mlp_actq2 ? lw.mlp_gate.exl3_parts[0].suh : nullptr,
                                    fuse_mlp_actq2 ? lw.mlp_up.exl3_parts[0].suh   : nullptr,
                                    &exl3_dp_mlp_prepped,
                                    q_and_gate_deferred,
                                    layer_attn_strips_predecoded,
                                    can_predecode_mlp,
                                    &tp2_mlp_strips_predecoded)) {
                                did_fused_attn_o_ar = true;
                            } else {
                                rt->launch(k_gqa_prefill_xmx_r64_h4_bc32,
                                           ceil_div_u32(M, 64u), (uint32_t)(hkv_local * (gqa_n / 4)), 1,
                                           512u, 1, 1,
                                           d_q, kc, vc, d_attn_o,
                                           M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale);
                            }
                        } else {
                            const bool bc32 = use_bf16_bc32_fast_prefill && use_bf16_r16_prefill && (M >= 64) && (k_gqa_prefill_xmx_r16_bc32_fast != nullptr);
                            const bool r16  = bc32 || (use_bf16_r16_prefill && (k_gqa_prefill_xmx_r16 != nullptr));
                            ze_kernel_handle_t k_bf16_pre = bc32 ? k_gqa_prefill_xmx_r16_bc32_fast
                                                                 : (r16 ? k_gqa_prefill_xmx_r16 : k_gqa_prefill_xmx);
                            rt->launch(k_bf16_pre, ceil_div_u32(M, r16 ? 16 : 8),
                                       (uint32_t)hkv_local, 1, r16 ? 512u : 256u, 1, 1,
                                       d_q, kc, vc, d_attn_o,
                                       M, hq_local, hkv_local, sp_pos, lw.ring_cap, swa_win, attn_scale);
                        }
                    }
                }
            }
            // 4. Sigmoid output gate + o_proj + optional TP2 AllReduce + sandwich norm (fused on TP=2 P2P!)
            const bool next_mlp_i8 = !use_xmx_bf16 && !use_bf16_act && (D % 256) == 0 && (inter_local % 16) == 0 &&
                (lw.fused_mlp_gu ? (lw.mlp_gu.fmt == MuseQuantFormat::FRACTIONAL_Q4)
                                 : (lw.mlp_gate.fmt == MuseQuantFormat::FRACTIONAL_Q4 &&
                                    lw.mlp_up.fmt == MuseQuantFormat::FRACTIONAL_Q4));
            const bool can_fuse_mlp_dp_actq2 = target_allow_xmx && (M > 16) && !lw.fused_mlp_gu && (lw.lora_scale == 0.0f) &&
                                               (D <= 8192) && ((D % 128) == 0) && (D >= 512) &&
                                               can_exl3_dp_i8_part(lw.mlp_gate, M, D, l) &&
                                               can_exl3_dp_i8_part(lw.mlp_up,   M, D, l);
            const bool can_fuse_mlp_kroq_actq2 = target_allow_xmx && (M > 16) && !lw.fused_mlp_gu && (lw.lora_scale == 0.0f) &&
                                                 (D <= 8192) && ((D % 128) == 0) &&
                                                 can_fuse_kroq_actq_lin(lw.mlp_gate, M, D) &&
                                                 can_fuse_kroq_actq_lin(lw.mlp_up,   M, D);
            const int mlp_slot_ids[2] = {lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id};
            const bool tp_can_fuse = (opt.tp_size > 1) && (opt.tp_peer != nullptr) && opt.tp_peer->p2p &&
                                     use_tp_fuse && (M <= kMaxVerify) && (D <= 8192) && ((D % 32) == 0) &&
                                     (k_tp2_ar_p2p_post_pre_norm != nullptr);
            const bool has_o_lora = (lw.lora_scale != 0.0f && lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::OProj)].active());
            const bool o_fuse_norm = !next_mlp_i8 && !tp_can_fuse;
            int o_ar_rc = 0;
            if (did_fused_attn_o_ar) {
                o_ar_rc = 2;
            } else if (o_proj_rot_ready) {
                const Q4Exl3Part* oparts[1] = {&lw.o_proj.exl3_parts[0]};
                void* oouts[1] = {d_sub_out};
                rt->ts_project(M, l, "o_proj", [&] { return lw.o_proj.weight_bytes; }, [&] {
                    exl3_quad_launch(*rt, exl3_sk, 1, oparts, d_attn_o, d_exl3_a_f16, exl3_a_f16_bytes,
                                     oouts, M, 1, /*skip_rot=*/true, /*override_n_part=*/1);
                });
            } else {
                bool did_fused_o_prefill = false;
                if (!lw.fused_qkvg && !has_o_lora &&
                    lw.o_proj.fmt == MuseQuantFormat::EXL3_MUL1 && target_allow_xmx && (M > 16) &&
                    exl3_dp_enabled && lw.o_proj.exl3_parts.size() == 1 &&
                    q_dim <= 4096 && (q_dim % 128) == 0) {
                    const auto& part = lw.o_proj.exl3_parts[0];
                    const Exl3DpPath dp = exl3_dp_choose_layer(l, part.bits2, M, part.N, part.K);
                    if (dp == Exl3DpPath::StripInt8 &&
                        exl3_dp.row_i8_enabled && k_attn_sigmoid_gate_had128_actq_row != nullptr) {
                        rt->ts_project(M, l, "o_proj", [&] { return lw.o_proj.weight_bytes; }, [&] {
                            ze_kernel_handle_t k_gate_run = k_attn_sigmoid_gate_had128_actq_row_256
                                                                ? k_attn_sigmoid_gate_had128_actq_row_256
                                                                : k_attn_sigmoid_gate_had128_actq_row;
                            rt->launch(k_gate_run, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                                       d_attn_o, d_gate, part.suh, exl3_dp_scratch.a_i8,
                                       exl3_dp_scratch.sx, exl3_dp_scratch.xhat, M, q_dim);
                            Exl3DpPart dpp;
                            dpp.x = nullptr; dpp.suh = part.suh; dpp.w_pack = part.w_pack;
                            dpp.svh = part.svh; dpp.out = d_sub_out;
                            dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                            dpp.ldc = lw.o_proj.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                            dpp.prep_done = true; dpp.row_prep_done = true;
                            const void* mlp_suhs[2] = {
                                can_fuse_mlp_dp_actq2 ? lw.mlp_gate.exl3_parts[0].suh : nullptr,
                                can_fuse_mlp_dp_actq2 ? lw.mlp_up.exl3_parts[0].suh   : nullptr
                            };
                            if (!next_mlp_i8 && exl3_tp2_sliced_gemm_and_sandwich_ar(
                                    dpp, Exl3DpPath::StripInt8, d_res, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                                    M, D, cfg.post_norm_eps, cfg.rms_norm_eps,
                                    can_fuse_mlp_dp_actq2 ? 2 : 0,
                                    can_fuse_mlp_dp_actq2 ? mlp_suhs : nullptr,
                                    &exl3_dp_mlp_prepped)) {
                                o_ar_rc = 2;
                            } else {
                                exl3_dp_launch_part(*rt, exl3_dp, exl3_dp_scratch, Exl3DpPath::StripInt8, dpp);
                            }
                        });
                        did_fused_o_prefill = true;
                    }
                }
                if (!did_fused_o_prefill && opt.tp_size == 1 && !lw.fused_qkvg && !has_o_lora &&
                    lw.lora_scale == 0.0f && lw.o_proj.is_xefitq() && M >= 2 && M <= 16 && xefitq) {
                    rt->ts_project(M, l, "o_proj_h2", [&] { return lw.o_proj.weight_bytes; }, [&] {
                        did_fused_o_prefill = xefitq->try_launch_attn_gate_o_batch_h2(
                            *rt, lw.o_proj.xefitq_id, d_attn_o, d_gate, d_sub_out, M, q_dim, D);
                    });
                }
                if (!did_fused_o_prefill && !lw.fused_qkvg && !has_o_lora &&
                    lw.o_proj.is_xefitq() && target_allow_xmx && (M > 16) &&
                    xefitq && xefitq->k_attn_sigmoid_gate_actq != nullptr &&
                    q_dim <= 8192 && (q_dim % 128) == 0 &&
                    can_fuse_kroq_actq_lin(lw.o_proj, M, q_dim)) {
                    const auto& ow = xefitq->slots[(size_t)lw.o_proj.xefitq_id].w;
                    int use_suh = 0;
                    const void* d_suh = xefitq_v4_suh_ptr(ow, use_suh);
                    const void* suh_arg = d_suh ? d_suh : d_attn_o;
                    const int use_h128 = (ow.h_in == XeFitqV4HMode::H128) ? 1 : 0;
                    rt->launch(xefitq->k_attn_sigmoid_gate_actq, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                               d_attn_o, d_gate, suh_arg,
                               xefitq->scratch.d_a_i8, xefitq->scratch.d_sx,
                               M, q_dim, use_suh, use_h128);
                    o_ar_rc = launch_xefitq_tp2_overlap_and_allreduce(
                        lw.o_proj, d_attn_o, d_sub_out, M, D, l, "o_proj", target_allow_xmx, recording, has_o_lora,
                        o_fuse_norm ? lw.post_attn_ln : nullptr,
                        o_fuse_norm ? lw.pre_ffn_ln : nullptr,
                        /*input_a8_prepped=*/true, nullptr, nullptr,
                        (o_fuse_norm && can_fuse_mlp_kroq_actq2) ? 2 : 0,
                        (o_fuse_norm && can_fuse_mlp_kroq_actq2) ? mlp_slot_ids : nullptr,
                        &kroq_mlp_prepped);
                    if (o_ar_rc == 0) {
                        rt->ts_project(M, l, "o_proj", [&] { return lw.o_proj.weight_bytes; }, [&] {
                            xefitq->launch_prepped_linear(*rt, lw.o_proj.xefitq_id,
                                                          xefitq->scratch.d_a_i8, xefitq->scratch.d_sx,
                                                          d_sub_out, M, D);
                        });
                    }
                    did_fused_o_prefill = true;
                }
                if (!did_fused_o_prefill) {
                    if (lw.fused_qkvg) {
                        rt->launch(k_attn_sigmoid_gate_strided, ceil_div_u32(q_dim, 2048), (uint32_t)M, 1, 256, 1, 1,
                                   d_attn_o, d_qkvg, M, q_dim, gate_off, qkvg_stride);
                    } else {
                        const int q_elems = M * q_dim;
                        rt->launch(k_attn_sigmoid_gate, ceil_div_u32(q_elems, 256), 1, 1, 256, 1, 1,
                                   d_attn_o, d_gate, q_elems);
                    }
                    if (lw.o_proj.is_xefitq()) {
                        o_ar_rc = launch_xefitq_tp2_overlap_and_allreduce(
                            lw.o_proj, d_attn_o, d_sub_out, M, D, l, "o_proj", target_allow_xmx, recording, has_o_lora,
                            o_fuse_norm ? lw.post_attn_ln : nullptr,
                            o_fuse_norm ? lw.pre_ffn_ln : nullptr,
                            /*input_a8_prepped=*/false, nullptr, nullptr,
                            (o_fuse_norm && can_fuse_mlp_kroq_actq2) ? 2 : 0,
                            (o_fuse_norm && can_fuse_mlp_kroq_actq2) ? mlp_slot_ids : nullptr,
                            &kroq_mlp_prepped);
                    } else {
                        o_ar_rc = launch_exl3_tp2_overlap_and_allreduce(
                            lw.o_proj, d_attn_o, d_sub_out, M, D, l, "o_proj", target_allow_xmx, recording, has_o_lora,
                            [](int, int) { return false; },
                            o_fuse_norm ? lw.post_attn_ln : nullptr,
                            o_fuse_norm ? lw.pre_ffn_ln : nullptr);
                    }
                    if (o_ar_rc == 0) {
                        launch_linear_bf16(lw.o_proj, d_attn_o, d_sub_out, M, l, "o_proj", false, target_allow_xmx);
                    }
                }
            }
            if (lw.lora_scale != 0.0f) {
                launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::OProj)], d_attn_o, d_sub_out, M, D, 0, lw.lora_scale, lw.o_proj.xefitq_id);
            }

            // 5. Fused sandwich norm (+ L1-hot INT8 act_quant or 512-lane EXL3 rot_asum or BCS prefill AR+norm!)
            const bool can_fuse_mlp_rot = use_ar_exl3_rot && !next_mlp_i8 && (M <= kMaxVerify) &&
                                          (D <= 8192) && ((D % 128) == 0) && can_exl3_quad_mlp_gu(lw);
            exl3_mlp_rot_ready = false;
            if (o_ar_rc == 2) {
                h_i8_valid = false;
            } else if (tp_can_fuse && !next_mlp_i8) {
                if (!recording) ++tp_ar_seq;
                const int slot_bf16_stride = (int)(tp_epoch_bytes / sizeof(uint16_t));
                if (can_fuse_mlp_rot && !use_tp_wire_i8 && k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum != nullptr) {
                    const auto& pg = lw.mlp_gate.exl3_parts[0];
                    const auto& pu = lw.mlp_up.exl3_parts[0];
                    rt->launch(k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum, (uint32_t)M, 1, 1, 512, 1, 1,
                               d_sub_out, d_res, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                               pg.suh, pu.suh, pg.suh, pg.suh, d_exl3_a_f16, exl3_sk.pair_asum,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               opt.tp_rank, M, D, slot_bf16_stride, cfg.post_norm_eps, cfg.rms_norm_eps, 2, 1);
                    exl3_mlp_rot_ready = true;
                } else {
                    ze_kernel_handle_t k_ar_fuse = (use_tp_wire_i8 && k_tp2_ar_p2p_i8_g32_post_pre_norm)
                                                       ? k_tp2_ar_p2p_i8_g32_post_pre_norm
                                                       : k_tp2_ar_p2p_post_pre_norm;
                    rt->launch(k_ar_fuse, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               opt.tp_rank, M, D, slot_bf16_stride, cfg.post_norm_eps, cfg.rms_norm_eps, 1);
                }
                h_i8_valid = false;
            } else if (opt.tp_size == 1 && can_fuse_mlp_rot && k_post_norm_add_pre_norm_exl3_rot_asum != nullptr) {
                const auto& pg = lw.mlp_gate.exl3_parts[0];
                const auto& pu = lw.mlp_up.exl3_parts[0];
                rt->launch(k_post_norm_add_pre_norm_exl3_rot_asum, (uint32_t)M, 1, 1, 512, 1, 1,
                           d_sub_out, d_res, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                           pg.suh, pu.suh, pg.suh, pg.suh, d_exl3_a_f16, exl3_sk.pair_asum,
                           M, D, cfg.post_norm_eps, cfg.rms_norm_eps, 2, 1);
                exl3_mlp_rot_ready = true;
                h_i8_valid = false;
            } else if (opt.tp_size == 1 && can_fuse_mlp_dp_actq2 && k_post_add_pre_norm_had128_actq2 != nullptr) {
                const Exl3DpScratch v0 = exl3_dp_i8_view(0, M, D);
                const Exl3DpScratch v1 = exl3_dp_i8_view(1, M, D);
                rt->launch(k_post_add_pre_norm_had128_actq2, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_res, d_sub_out, lw.post_attn_ln, lw.pre_ffn_ln,
                           lw.mlp_gate.exl3_parts[0].suh, lw.mlp_up.exl3_parts[0].suh,
                           v0.a_i8, v1.a_i8, v0.sx, v1.sx, v0.xhat, v1.xhat,
                           M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                exl3_dp_mlp_prepped = true;
                h_i8_valid = false;
            } else if (opt.tp_size == 1 && can_fuse_mlp_kroq_actq2 && xefitq &&
                       xefitq->k_post_pre_norm_actq2 != nullptr) {
                const void* suhs[2];
                int use_suh_mask = 0;
                int use_h128_mask = 0;
                for (int i = 0; i < 2; ++i) {
                    const auto& sw = xefitq->slots[(size_t)mlp_slot_ids[i]].w;
                    int us = 0;
                    const void* p = xefitq_v4_suh_ptr(sw, us);
                    suhs[i] = p ? p : lw.post_attn_ln;
                    use_suh_mask  |= (us & 3) << (2 * i);
                    use_h128_mask |= ((sw.h_in == XeFitqV4HMode::H128) ? 1 : 0) << i;
                }
                const KroqPreppedView v0 = kroq_prepped_view(0, M, D);
                const KroqPreppedView v1 = kroq_prepped_view(1, M, D);
                rt->launch(xefitq->k_post_pre_norm_actq2, (uint32_t)M, 1, 1, 128, 1, 1,
                           d_res, d_sub_out, lw.post_attn_ln, lw.pre_ffn_ln,
                           suhs[0], suhs[1], v0.a_i8, v1.a_i8, v0.sx, v1.sx,
                           M, D, cfg.post_norm_eps, cfg.rms_norm_eps,
                           use_suh_mask, use_h128_mask);
                kroq_mlp_prepped = true;
                h_i8_valid = false;
            } else if (opt.tp_size > 1 && o_ar_rc == 0 && M > kMaxVerify && !next_mlp_i8 &&
                       tp2_prefill_ar_fused_sandwich(d_sub_out, d_res, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                                                     M, D, cfg.post_norm_eps, cfg.rms_norm_eps)) {
                h_i8_valid = false;
            } else {
                if (opt.tp_size > 1 && o_ar_rc == 0) tp2_allreduce_inplace(d_sub_out, M, D);
                if (next_mlp_i8) {
                    rt->launch(k_post_add_pre_norm_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                               d_xi8, d_xsc, d_xgsum, M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                    h_i8_valid = true;
                } else {
                    rt->launch(k_post_add_pre_norm, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_attn_ln, lw.pre_ffn_ln, d_h,
                               M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                    h_i8_valid = false;
                }
            }

            // 6. SwiGLU MLP: load-time fused [mlp_gate | mlp_up] + fused split-SwiGLU+act_quant -> mlp_down (0-ULP ndiff=0!)
            int mlp_ar_rc = 0;
            const bool has_next_layer = (idx + 1 < layers.size());
            const bool next_qkv_i8 = has_next_layer && !use_xmx_bf16 && !use_bf16_act && (D % 256) == 0 &&
                (layers[idx + 1].fused_qkvg
                     ? (layers[idx + 1].qkvg_proj.fmt == MuseQuantFormat::FRACTIONAL_Q4 && (layers[idx + 1].qkvg_proj.N % 16) == 0)
                     : (layers[idx + 1].q_proj.fmt == MuseQuantFormat::FRACTIONAL_Q4 && (layers[idx + 1].q_proj.N % 16) == 0));
            const bool can_fuse_qkvg_dp_actq4 = has_next_layer && target_allow_xmx && (M > 16) &&
                                                !layers[idx + 1].fused_qkvg && (layers[idx + 1].lora_scale == 0.0f) &&
                                                (D <= 8192) && ((D % 128) == 0) && (D >= 512) &&
                                                ((size_t)inter_local * sizeof(uint16_t) >= 2ULL * (size_t)D) &&
                                                can_exl3_dp_i8_part(layers[idx + 1].q_proj,    M, D, layers[idx + 1].layer_idx) &&
                                                can_exl3_dp_i8_part(layers[idx + 1].gate_proj, M, D, layers[idx + 1].layer_idx) &&
                                                can_exl3_dp_i8_part(layers[idx + 1].k_proj,    M, D, layers[idx + 1].layer_idx) &&
                                                can_exl3_dp_i8_part(layers[idx + 1].v_proj,    M, D, layers[idx + 1].layer_idx);
            const bool can_fuse_qkvg_kroq_actq4 = has_next_layer && target_allow_xmx && (M > 16) &&
                                                  !layers[idx + 1].fused_qkvg && (layers[idx + 1].lora_scale == 0.0f) &&
                                                  (D <= 8192) && ((D % 128) == 0) &&
                                                  ((size_t)inter_local * sizeof(uint16_t) >= 2ULL * (size_t)D) &&
                                                  can_fuse_kroq_actq_lin(layers[idx + 1].q_proj,    M, D) &&
                                                  can_fuse_kroq_actq_lin(layers[idx + 1].gate_proj, M, D) &&
                                                  can_fuse_kroq_actq_lin(layers[idx + 1].k_proj,    M, D) &&
                                                  can_fuse_kroq_actq_lin(layers[idx + 1].v_proj,    M, D);
            const int next_qkvg_ids[4] = {
                has_next_layer ? layers[idx + 1].q_proj.xefitq_id    : -1,
                has_next_layer ? layers[idx + 1].gate_proj.xefitq_id : -1,
                has_next_layer ? layers[idx + 1].k_proj.xefitq_id    : -1,
                has_next_layer ? layers[idx + 1].v_proj.xefitq_id    : -1
            };
            const bool mlp_fuse_norm = has_next_layer && !next_qkv_i8 && !tp_can_fuse;
            void* mlp_post_w = mlp_fuse_norm ? lw.post_ffn_ln : nullptr;
            void* mlp_pre_w  = mlp_fuse_norm ? layers[idx + 1].input_ln : nullptr;
            if (lw.fused_mlp_gu) {
                exl3_mlp_rot_ready = false;
                exl3_dp_mlp_prepped = false;
                kroq_mlp_prepped = false;
                launch_linear_bf16(lw.mlp_gu, d_h, d_mlp_g, M, l, "mlp_gu", h_i8_valid, target_allow_xmx);
                if (lw.lora_scale != 0.0f) {
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpGateProj)], d_h, d_mlp_g, M, 2 * inter_local, 0,           lw.lora_scale);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpUpProj)],   d_h, d_mlp_g, M, 2 * inter_local, inter_local, lw.lora_scale);
                }
                h_i8_valid = false;
                const bool down_q4_i8 = !use_xmx_bf16 && !use_bf16_act &&
                                        lw.mlp_down.fmt == MuseQuantFormat::FRACTIONAL_Q4 &&
                                        (inter_local % 256) == 0 && (D % 16) == 0 &&
                                        !(lw.lora_scale != 0.0f && lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpDownProj)].active());
                if (down_q4_i8) {
                    rt->launch((k_silu_mul_split_quant_i8_slm && M <= 16 && inter_local <= 20480)
                                   ? k_silu_mul_split_quant_i8_slm : k_silu_mul_split_quant_i8,
                               (uint32_t)M, 1, 1, 256, 1, 1,
                               d_mlp_g, d_xi8, d_xsc, d_xgsum, M, inter_local);
                    launch_linear_bf16(lw.mlp_down, d_mlp_act, d_sub_out, M, l, "mlp_down", true, target_allow_xmx);
                } else {
                    rt->launch(k_silu_mul_split, ceil_div_u32(inter_local, 2048), (uint32_t)M, 1, 256, 1, 1,
                               d_mlp_g, d_mlp_act, M, inter_local);
                    launch_linear_bf16(lw.mlp_down, d_mlp_act, d_sub_out, M, l, "mlp_down", false, target_allow_xmx);
                }
            } else {
                const bool has_down_lora = (lw.lora_scale != 0.0f && lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpDownProj)].active());
                const bool has_gu_lora = (lw.lora_scale != 0.0f &&
                                          (lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpGateProj)].active() ||
                                           lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpUpProj)].active()));
                bool xefitq_silu_done = false;
                bool did_prepped_dp_mlp = false;
                bool did_fused_mlp_down_ar = false;
                if (kroq_mlp_prepped && xefitq) {
                    kroq_mlp_prepped = false;
                    auto run_kroq_prepped_mlp = [&](const MuseLinear& lin, void* out_ptr, int slot_idx, const char* pname) {
                        const KroqPreppedView v = kroq_prepped_view(slot_idx, M, D);
                        rt->ts_project(M, l, pname, [&] { return lin.weight_bytes; }, [&] {
                            xefitq->launch_prepped_linear(*rt, lin.xefitq_id, v.a_i8, v.sx, out_ptr, M, lin.N);
                        });
                    };
                    run_kroq_prepped_mlp(lw.mlp_gate, d_mlp_g, 0, "mlp_gate");
                    run_kroq_prepped_mlp(lw.mlp_up,   d_mlp_u, 1, "mlp_up");
                    did_prepped_dp_mlp = true;
                } else if (exl3_dp_mlp_prepped) {
                    exl3_dp_mlp_prepped = false;
                    exl3_mlp_rot_ready = false;
                    if ((!has_next_layer || !next_qkv_i8) && target_allow_xmx) {
                        const bool fuse_next_actq4 = has_next_layer && can_fuse_qkvg_dp_actq4;
                        const void* qkvg_suhs[4] = {
                            fuse_next_actq4 ? layers[idx + 1].q_proj.exl3_parts[0].suh    : nullptr,
                            fuse_next_actq4 ? layers[idx + 1].gate_proj.exl3_parts[0].suh : nullptr,
                            fuse_next_actq4 ? layers[idx + 1].k_proj.exl3_parts[0].suh    : nullptr,
                            fuse_next_actq4 ? layers[idx + 1].v_proj.exl3_parts[0].suh    : nullptr
                        };
                        const bool mlp_strips_predecoded = tp2_mlp_strips_predecoded;
                        tp2_mlp_strips_predecoded = false;
                        const bool can_predecode_next_attn = fuse_next_actq4 && !multi_span && !use_meta &&
                                                             !(zc && layers[idx + 1].is_global);
                        if (muse_tp2_sliced_mlp_and_down_ar(
                                lw, l, M, D, has_next_layer ? layers[idx + 1].input_ln : nullptr,
                                fuse_next_actq4 ? qkvg_suhs : nullptr,
                                &exl3_dp_qkvg_prepped,
                                mlp_strips_predecoded,
                                can_predecode_next_attn ? &layers[idx + 1] : nullptr,
                                q_dim,
                                &tp2_attn_strips_predecoded)) {
                            mlp_ar_rc = has_next_layer ? 2 : 1;
                            did_fused_mlp_down_ar = true;
                            did_prepped_dp_mlp = true;
                        }
                    }
                    if (!did_fused_mlp_down_ar) {
                        auto run_prepped_mlp = [&](const MuseLinear& lin, void* out_ptr, int slot_idx, const char* pname) {
                            const auto& part = lin.exl3_parts[0];
                            const Exl3DpScratch view = exl3_dp_i8_view(slot_idx, M, D);
                            Exl3DpPart dpp;
                            dpp.x = nullptr; dpp.suh = part.suh; dpp.w_pack = part.w_pack;
                            dpp.svh = part.svh; dpp.out = out_ptr;
                            dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                            dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                            dpp.prep_done = true; dpp.row_prep_done = true;
                            rt->ts_project(M, l, pname, [&] { return lin.weight_bytes; }, [&] {
                                exl3_dp_launch_part(*rt, exl3_dp, view, Exl3DpPath::StripInt8, dpp);
                            });
                        };
                        run_prepped_mlp(lw.mlp_gate, d_mlp_g, 0, "mlp_gate");
                        run_prepped_mlp(lw.mlp_up,   d_mlp_u, 1, "mlp_up");
                        did_prepped_dp_mlp = true;
                    }
                }
                bool did_gu_quad = did_prepped_dp_mlp;
                if (!did_gu_quad && can_exl3_quad_mlp_gu(lw)) {
                    const Q4Exl3Part* guparts[2] = {&lw.mlp_gate.exl3_parts[0], &lw.mlp_up.exl3_parts[0]};
                    void* guouts[2] = {d_mlp_g, d_mlp_u};
                    rt->ts_project(M, l, "mlp_gu", [&] { return lw.mlp_gate.weight_bytes + lw.mlp_up.weight_bytes; }, [&] {
                        did_gu_quad = exl3_quad_launch(*rt, exl3_sk, 2, guparts, d_h,
                                                       d_exl3_a_f16, exl3_a_f16_bytes, guouts, M, 1,
                                                       exl3_mlp_rot_ready, exl3_mlp_rot_ready ? 1 : 0);
                    });
                }
                exl3_mlp_rot_ready = false;
                if (!did_gu_quad) {
                    if (M == 1 && xefitq && lw.mlp_gate.is_xefitq() && lw.mlp_up.is_xefitq() &&
                        !has_gu_lora && muse_xefitq_can_fuse_mlp_down(has_down_lora, xefitq->env) &&
                        xefitq->can_pair_gateup_silu(lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id, has_down_lora)) {
                        rt->ts_project(M, l, "mlp_gu_silu", [&] { return lw.mlp_gate.weight_bytes + lw.mlp_up.weight_bytes; }, [&] {
                            xefitq->launch_pair_gateup_silu(*rt, lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id, d_h, d_mlp_act);
                        });
                        xefitq_silu_done = true;
                    } else {
                        const bool try_gu_pair = (M <= 16) && exl3_sk.pair_b8_enabled &&
                                                 lw.mlp_gate.fmt == MuseQuantFormat::EXL3_MUL1 &&
                                                 lw.mlp_up.fmt == MuseQuantFormat::EXL3_MUL1 &&
                                                 lw.mlp_gate.exl3_parts.size() == 1 &&
                                                 lw.mlp_up.exl3_parts.size() == 1 &&
                                                 lw.mlp_gate.exl3_parts[0].bits2 == 8 &&
                                                 lw.mlp_up.exl3_parts[0].bits2 == 8;
                        bool did_gu_pair = false;
                        if (opt.tp_size == 1 && lw.lora_scale == 0.0f && M >= 2 && M <= 16 && xefitq &&
                            lw.mlp_gate.is_xefitq() && lw.mlp_up.is_xefitq()) {
                            rt->ts_project(M, l, "mlp_gu_pair_h2",
                                [&] { return lw.mlp_gate.weight_bytes + lw.mlp_up.weight_bytes; },
                                [&] {
                                    did_gu_pair = xefitq->try_launch_pair_batch_h2(
                                        *rt, lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id,
                                        d_h, d_mlp_g, d_mlp_u, M);
                                });
                        }
                        if (!did_gu_pair && M == 1 && xefitq && lw.mlp_gate.is_xefitq() && lw.mlp_up.is_xefitq() &&
                            xefitq->can_pair_m1(lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id)) {
                            rt->ts_project(M, l, "mlp_gu_pair_m1", [&] { return lw.mlp_gate.weight_bytes + lw.mlp_up.weight_bytes; }, [&] {
                                did_gu_pair = xefitq->try_launch_pair_m1(*rt, lw.mlp_gate.xefitq_id, lw.mlp_up.xefitq_id,
                                                                         d_h, d_mlp_g, d_mlp_u);
                            });
                        }
                        if (!did_gu_pair && try_gu_pair) {
                            rt->ts_project(M, l, "mlp_gu", [&] { return lw.mlp_gate.weight_bytes + lw.mlp_up.weight_bytes; }, [&] {
                                did_gu_pair = exl3_pair_b8_launch(*rt, exl3_sk, lw.mlp_gate.exl3_parts[0], &lw.mlp_up.exl3_parts[0],
                                                                  d_h, d_exl3_a_f16, exl3_a_f16_bytes, d_mlp_g, d_mlp_u, M, 1);
                            });
                        }
                        if (!did_gu_pair) {
                            if (next_mlp_i8 && !h_i8_valid) {
                                rt->launch(k_act_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                           d_h, d_xi8, d_xsc, d_xgsum, M, D);
                            }
                            launch_linear_bf16(lw.mlp_gate, d_h, d_mlp_g, M, l, "mlp_gate", next_mlp_i8, target_allow_xmx);
                            launch_linear_bf16(lw.mlp_up,   d_h, d_mlp_u, M, l, "mlp_up",   next_mlp_i8, target_allow_xmx);
                        }
                    }
                }
                if (!xefitq_silu_done && lw.lora_scale != 0.0f) {
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpGateProj)], d_h, d_mlp_g, M, inter_local, 0, lw.lora_scale, lw.mlp_gate.xefitq_id);
                    launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpUpProj)],   d_h, d_mlp_u, M, inter_local, 0, lw.lora_scale, lw.mlp_up.xefitq_id);
                }
                h_i8_valid = false;
                bool did_fused_down_prefill = did_fused_mlp_down_ar;
                if (!did_fused_down_prefill && !xefitq_silu_done && !has_down_lora && (lw.mlp_down.fmt == MuseQuantFormat::EXL3_MUL1) &&
                    target_allow_xmx && (M > 16) && exl3_dp_enabled &&
                    lw.mlp_down.exl3_parts.size() == 1 && lw.mlp_down.exl3_parts[0].K <= 65536) {
                    const auto& part = lw.mlp_down.exl3_parts[0];
                    const Exl3DpPath dp = exl3_dp_choose_layer(l, part.bits2, M, part.N, part.K);
                    if (dp == Exl3DpPath::StripInt8 && exl3_dp.row_i8_enabled &&
                        (exl3_dp.prep_silu_i8_row_128_reg != nullptr || exl3_dp.prep_silu_i8_row_128 != nullptr || exl3_dp.prep_silu_i8_row != nullptr)) {
                        rt->ts_project(M, l, "mlp_down", [&] { return lw.mlp_down.weight_bytes; }, [&] {
                            if (exl3_dp.prep_silu_i8_row_128_reg != nullptr && part.K <= 20480) {
                                rt->launch(exl3_dp.prep_silu_i8_row_128_reg, (uint32_t)M, 1u, 1u, 512u, 1u, 1u,
                                           d_mlp_g, d_mlp_u, part.suh, exl3_dp_scratch.a_i8,
                                           exl3_dp_scratch.sx, exl3_dp_scratch.xhat, M, part.K);
                            } else if (exl3_dp.prep_silu_i8_row_128 != nullptr) {
                                rt->launch(exl3_dp.prep_silu_i8_row_128, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                                           d_mlp_g, d_mlp_u, part.suh, d_mlp_act, exl3_dp_scratch.a_i8,
                                           exl3_dp_scratch.sx, exl3_dp_scratch.xhat, M, part.K);
                            } else {
                                rt->launch(exl3_dp.prep_silu_i8_row, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                                           d_mlp_g, d_mlp_u, part.suh, exl3_dp_scratch.a_i8,
                                           exl3_dp_scratch.sx, exl3_dp_scratch.xhat, M, part.K);
                            }
                            Exl3DpPart dpp;
                            dpp.x = nullptr; dpp.suh = part.suh; dpp.w_pack = part.w_pack;
                            dpp.svh = part.svh; dpp.out = d_sub_out;
                            dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                            dpp.ldc = lw.mlp_down.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                            dpp.prep_done = true; dpp.row_prep_done = true;
                            // d_mlp_g/d_mlp_u are dead once fused SiLU+H128+ActQuant completes -> zero-VRAM Split-K buffer!
                            dpp.partial_i32 = d_mlp_g;
                            dpp.partial_i32_bytes = (size_t)scratch_rows * (size_t)(2 * inter_local) * sizeof(uint16_t);
                            const void* qkvg_suhs[4] = {
                                can_fuse_qkvg_dp_actq4 ? layers[idx + 1].q_proj.exl3_parts[0].suh    : nullptr,
                                can_fuse_qkvg_dp_actq4 ? layers[idx + 1].gate_proj.exl3_parts[0].suh : nullptr,
                                can_fuse_qkvg_dp_actq4 ? layers[idx + 1].k_proj.exl3_parts[0].suh    : nullptr,
                                can_fuse_qkvg_dp_actq4 ? layers[idx + 1].v_proj.exl3_parts[0].suh    : nullptr
                            };
                            if (has_next_layer && !next_qkv_i8 && exl3_tp2_sliced_gemm_and_sandwich_ar(
                                    dpp, Exl3DpPath::StripInt8, d_res, lw.post_ffn_ln, layers[idx + 1].input_ln, d_h,
                                    M, D, cfg.post_norm_eps, cfg.rms_norm_eps,
                                    can_fuse_qkvg_dp_actq4 ? 4 : 0,
                                    can_fuse_qkvg_dp_actq4 ? qkvg_suhs : nullptr,
                                    &exl3_dp_qkvg_prepped)) {
                                mlp_ar_rc = 2;
                            } else {
                                exl3_dp_launch_part(*rt, exl3_dp, exl3_dp_scratch, Exl3DpPath::StripInt8, dpp);
                            }
                        });
                        did_fused_down_prefill = true;
                    }
                }
                if (!did_fused_down_prefill) {
                    bool did_silu_down = false;
                    if (!xefitq_silu_done && !has_down_lora && lw.lora_scale == 0.0f &&
                        opt.tp_size == 1 && M > 1 && xefitq && lw.mlp_down.is_xefitq()) {
                        rt->ts_project(M, l, "mlp_down", [&] { return lw.mlp_down.weight_bytes; }, [&] {
                            did_silu_down = xefitq->try_launch_silu_mul_down(
                                *rt, lw.mlp_down.xefitq_id, d_mlp_g, d_mlp_u, d_sub_out, M, inter_local, D);
                        });
                    } else if (!xefitq_silu_done && !has_down_lora && lw.lora_scale == 0.0f &&
                               opt.tp_size == 2 && M > 16 && xefitq && lw.mlp_down.is_xefitq()) {
                        mlp_ar_rc = launch_xefitq_tp2_overlap_and_allreduce(
                            lw.mlp_down, d_mlp_act, d_sub_out, M, D, l, "mlp_down", target_allow_xmx, recording, has_down_lora,
                            mlp_post_w, mlp_pre_w,
                            /*input_a8_prepped=*/false, d_mlp_g, d_mlp_u,
                            (mlp_fuse_norm && can_fuse_qkvg_kroq_actq4) ? 4 : 0,
                            (mlp_fuse_norm && can_fuse_qkvg_kroq_actq4) ? next_qkvg_ids : nullptr,
                            &kroq_qkvg_prepped);
                        if (mlp_ar_rc > 0) did_silu_down = true;
                    }
                    if (!did_silu_down && !xefitq_silu_done && !has_down_lora && M <= 64 && lw.mlp_down.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        lw.mlp_down.exl3_parts.size() == 1) {
                        rt->ts_project(M, l, "mlp_down", [&] { return lw.mlp_down.weight_bytes; }, [&] {
                            did_silu_down = exl3_quad_silu_down_launch(*rt, exl3_sk, lw.mlp_down.exl3_parts[0],
                                                                       d_mlp_g, d_mlp_u, d_exl3_a_f16, exl3_a_f16_bytes,
                                                                       d_sub_out, M, 1);
                            if (!did_silu_down && M <= 16 && lw.mlp_down.exl3_parts[0].bits2 == 8) {
                                did_silu_down = exl3_silu_down_b8_launch(*rt, exl3_sk, lw.mlp_down.exl3_parts[0],
                                                                         d_mlp_g, d_mlp_u, d_exl3_a_f16, exl3_a_f16_bytes,
                                                                         d_sub_out, M, 1);
                            }
                        });
                    }
                    if (!did_silu_down) {
                        if (!xefitq_silu_done) {
                            const int i_elems = M * inter_local;
                            rt->launch(k_silu_mul, ceil_div_u32(i_elems, 2048), 1, 1, 256, 1, 1,
                                       d_mlp_g, d_mlp_u, d_mlp_act, i_elems);
                        }
                        if (lw.mlp_down.is_xefitq()) {
                            mlp_ar_rc = launch_xefitq_tp2_overlap_and_allreduce(
                                lw.mlp_down, d_mlp_act, d_sub_out, M, D, l, "mlp_down", target_allow_xmx, recording, has_down_lora,
                                mlp_post_w, mlp_pre_w,
                                /*input_a8_prepped=*/false, nullptr, nullptr,
                                (mlp_fuse_norm && can_fuse_qkvg_kroq_actq4) ? 4 : 0,
                                (mlp_fuse_norm && can_fuse_qkvg_kroq_actq4) ? next_qkvg_ids : nullptr,
                                &kroq_qkvg_prepped);
                        } else {
                            mlp_ar_rc = launch_exl3_tp2_overlap_and_allreduce(
                                lw.mlp_down, d_mlp_act, d_sub_out, M, D, l, "mlp_down", target_allow_xmx, recording, has_down_lora,
                                [](int, int) { return false; }, mlp_post_w, mlp_pre_w);
                        }
                        if (mlp_ar_rc == 0) {
                            launch_linear_bf16(lw.mlp_down, d_mlp_act, d_sub_out, M, l, "mlp_down", false, target_allow_xmx);
                        }
                    }
                }
            }
            if (lw.lora_scale != 0.0f) {
                launch_lora_apply(lw.lora[(size_t)muse_lora_module_index(MuseLoraModule::MlpDownProj)], d_mlp_act, d_sub_out, M, D, 0, lw.lora_scale, lw.mlp_down.xefitq_id);
            }

            // 7. Next-layer sandwich fusion (+ L1-hot INT8 act_quant or 512-lane EXL3 4-way rot_asum or BCS prefill AR+norm!)
            if (mlp_ar_rc == 2) {
                h_i8_valid = false;
            } else if (has_next_layer) {
                const auto& next_lw = layers[idx + 1];
                const bool can_fuse_qkvg_rot = use_ar_exl3_rot && !next_qkv_i8 && (M <= kMaxVerify) &&
                                               (D <= 8192) && ((D % 128) == 0) && can_exl3_quad_qkvg(next_lw);
                if (tp_can_fuse && !next_qkv_i8) {
                    if (!recording) ++tp_ar_seq;
                    const int slot_bf16_stride = (int)(tp_epoch_bytes / sizeof(uint16_t));
                    if (can_fuse_qkvg_rot && !use_tp_wire_i8 && k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum != nullptr) {
                        rt->launch(k_tp2_ar_p2p_post_pre_norm_exl3_rot_asum, (uint32_t)M, 1, 1, 512, 1, 1,
                                   d_sub_out, d_res, lw.post_ffn_ln, next_lw.input_ln, d_h,
                                   next_lw.q_proj.exl3_parts[0].suh, next_lw.gate_proj.exl3_parts[0].suh,
                                   next_lw.k_proj.exl3_parts[0].suh, next_lw.v_proj.exl3_parts[0].suh,
                                   d_exl3_a_f16, exl3_sk.pair_asum,
                                   tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   opt.tp_rank, M, D, slot_bf16_stride, cfg.post_norm_eps, cfg.rms_norm_eps, 4, 1);
                        exl3_qkvg_rot_ready = true;
                    } else {
                        ze_kernel_handle_t k_ar_fuse = (use_tp_wire_i8 && k_tp2_ar_p2p_i8_g32_post_pre_norm)
                                                           ? k_tp2_ar_p2p_i8_g32_post_pre_norm
                                                           : k_tp2_ar_p2p_post_pre_norm;
                        rt->launch(k_ar_fuse, (uint32_t)M, 1, 1, 256, 1, 1,
                                   d_res, d_sub_out, lw.post_ffn_ln, next_lw.input_ln, d_h,
                                   tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   opt.tp_rank, M, D, slot_bf16_stride, cfg.post_norm_eps, cfg.rms_norm_eps, 1);
                    }
                    h_i8_valid = false;
                } else if (opt.tp_size == 1 && can_fuse_qkvg_rot && k_post_norm_add_pre_norm_exl3_rot_asum != nullptr) {
                    rt->launch(k_post_norm_add_pre_norm_exl3_rot_asum, (uint32_t)M, 1, 1, 512, 1, 1,
                               d_sub_out, d_res, lw.post_ffn_ln, next_lw.input_ln, d_h,
                               next_lw.q_proj.exl3_parts[0].suh, next_lw.gate_proj.exl3_parts[0].suh,
                               next_lw.k_proj.exl3_parts[0].suh, next_lw.v_proj.exl3_parts[0].suh,
                               d_exl3_a_f16, exl3_sk.pair_asum,
                               M, D, cfg.post_norm_eps, cfg.rms_norm_eps, 4, 1);
                    exl3_qkvg_rot_ready = true;
                    h_i8_valid = false;
                } else if (opt.tp_size == 1 && can_fuse_qkvg_dp_actq4 && k_post_add_pre_norm_had128_actq4 != nullptr) {
                    const Exl3DpScratch v0 = exl3_dp_i8_view(0, M, D);
                    const Exl3DpScratch v1 = exl3_dp_i8_view(1, M, D);
                    const Exl3DpScratch v2 = exl3_dp_i8_view(2, M, D);
                    const Exl3DpScratch v3 = exl3_dp_i8_view(3, M, D);
                    rt->launch(k_post_add_pre_norm_had128_actq4, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_ffn_ln, next_lw.input_ln,
                               next_lw.q_proj.exl3_parts[0].suh, next_lw.gate_proj.exl3_parts[0].suh,
                               next_lw.k_proj.exl3_parts[0].suh, next_lw.v_proj.exl3_parts[0].suh,
                               v0.a_i8, v1.a_i8, v2.a_i8, v3.a_i8,
                               v0.sx, v1.sx, v2.sx, v3.sx,
                               v0.xhat, v1.xhat, v2.xhat, v3.xhat,
                               M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                    exl3_dp_qkvg_prepped = true;
                    h_i8_valid = false;
                } else if (opt.tp_size == 1 && can_fuse_qkvg_kroq_actq4 && xefitq &&
                           xefitq->k_post_pre_norm_actq4 != nullptr) {
                    const void* suhs[4];
                    int use_suh_mask = 0;
                    int use_h128_mask = 0;
                    for (int i = 0; i < 4; ++i) {
                        const auto& sw = xefitq->slots[(size_t)next_qkvg_ids[i]].w;
                        int us = 0;
                        const void* p = xefitq_v4_suh_ptr(sw, us);
                        suhs[i] = p ? p : lw.post_ffn_ln;
                        use_suh_mask  |= (us & 3) << (2 * i);
                        use_h128_mask |= ((sw.h_in == XeFitqV4HMode::H128) ? 1 : 0) << i;
                    }
                    const KroqPreppedView v0 = kroq_prepped_view(0, M, D);
                    const KroqPreppedView v1 = kroq_prepped_view(1, M, D);
                    const KroqPreppedView v2 = kroq_prepped_view(2, M, D);
                    const KroqPreppedView v3 = kroq_prepped_view(3, M, D);
                    rt->launch(xefitq->k_post_pre_norm_actq4, (uint32_t)M, 1, 1, 128, 1, 1,
                               d_res, d_sub_out, lw.post_ffn_ln, next_lw.input_ln,
                               suhs[0], suhs[1], suhs[2], suhs[3],
                               v0.a_i8, v1.a_i8, v2.a_i8, v3.a_i8,
                               v0.sx, v1.sx, v2.sx, v3.sx,
                               M, D, cfg.post_norm_eps, cfg.rms_norm_eps,
                               use_suh_mask, use_h128_mask);
                    kroq_qkvg_prepped = true;
                    h_i8_valid = false;
                } else if (opt.tp_size > 1 && mlp_ar_rc == 0 && M > kMaxVerify && !next_qkv_i8 &&
                           tp2_prefill_ar_fused_sandwich(d_sub_out, d_res, lw.post_ffn_ln, next_lw.input_ln, d_h,
                                                         M, D, cfg.post_norm_eps, cfg.rms_norm_eps)) {
                    h_i8_valid = false;
                } else {
                    if (opt.tp_size > 1 && mlp_ar_rc == 0) tp2_allreduce_inplace(d_sub_out, M, D);
                    if (next_qkv_i8) {
                        rt->launch(k_post_add_pre_norm_quant_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                                   d_res, d_sub_out, lw.post_ffn_ln, next_lw.input_ln, d_h,
                                   d_xi8, d_xsc, d_xgsum, M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                        h_i8_valid = true;
                    } else {
                        rt->launch(k_post_add_pre_norm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   d_res, d_sub_out, lw.post_ffn_ln, next_lw.input_ln, d_h,
                                   M, D, cfg.post_norm_eps, cfg.rms_norm_eps);
                        h_i8_valid = false;
                    }
                }
            } else {
                if (tp_can_fuse && le == cfg.num_hidden_layers && final_norm != nullptr) {
                    if (!recording) ++tp_ar_seq;
                    const int slot_bf16_stride = (int)(tp_epoch_bytes / sizeof(uint16_t));
                    ze_kernel_handle_t k_ar_fuse = (use_tp_wire_i8 && k_tp2_ar_p2p_i8_g32_post_pre_norm)
                                                       ? k_tp2_ar_p2p_i8_g32_post_pre_norm
                                                       : k_tp2_ar_p2p_post_pre_norm;
                    rt->launch(k_ar_fuse, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_ffn_ln, final_norm, d_h,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               opt.tp_rank, M, D, slot_bf16_stride, cfg.post_norm_eps, cfg.rms_norm_eps, 0);
                    final_norm_done = true;
                } else {
                    if (opt.tp_size > 1 && mlp_ar_rc == 0) tp2_allreduce_inplace(d_sub_out, M, D);
                    rt->launch(k_post_add, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_res, d_sub_out, lw.post_ffn_ln, M, D, cfg.post_norm_eps);
                }
                h_i8_valid = false;
            }

            // Capture post-layer residual if layer (l + 1) is in DFlash target_layer_ids (matching sglang_muse_glimmer.py!)
            if (n_taps > 0) {
                capture_tap_if_needed(l + 1, M, io);
            }
        }

        cur_pos = start_pos + M;
        if (df.loaded) {
            df.last_tap_rows = M;
            df.last_tap_pos0 = start_pos;
        }

        // Non-last stage: hand off d_res to next PP stage via double-buffered P2P or pinned host relay.
        if (le < cfg.num_hidden_layers) {
            if (io == nullptr) throw std::runtime_error("MuseGlimmer: non-last PP stage requires StageState");
            const int p2p_s = io->p2p_slot & 1;
            if (io->allow_p2p && next_stage != nullptr && out_link_ready[p2p_s] != nullptr &&
                next_stage->link_inbox_ready(act_bytes, p2p_s)) {
                if (out_link_free[p2p_s] != nullptr) {
                    rt->ccs_wait(out_link_free[p2p_s]);
                    rt->ccs_reset_event(out_link_free[p2p_s]);
                }
                rt->d2d(next_stage->impl_->link_inbox_dev[p2p_s], d_res, act_bytes);
                rt->ccs_barrier_signal(out_link_ready[p2p_s]);
                io->via_p2p = true;
            } else {
                io->via_p2p = false;
                uint16_t* dst_pin = io->out_hidden_pinned ? io->out_hidden_pinned : io->hidden_pinned;
                if (dst_pin != nullptr && io->hidden_pinned_elems >= (size_t)M * (size_t)D) {
                    rt->d2h(dst_pin, d_res, act_bytes);
                    rt->sync();
                } else {
                    io->hidden.resize((size_t)M * (size_t)D);
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(io->hidden.data(), d_res, act_bytes);
                    rt->sync();
                }
            }
            return {};
        }

        // Last stage: standard RMSNorm (centered=0) using model.language_model.norm.weight!
        if (!final_norm_done) {
            rt->launch(k_centered_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_res, final_norm, d_h, M, D, cfg.rms_norm_eps, 0);
        }
        return active_layout;
    }

    int run_head_and_readback(int M, std::vector<float>* logits, bool all_logits, bool skip_logits,
                              std::vector<int>* out_argmax_rows, std::vector<float>* out_argmax_vals,
                              std::vector<MuseGlimmerTopKRow>* out_topk_rows) {
        if (le < cfg.num_hidden_layers || skip_logits) return -1;
        const int D = cfg.hidden_size;
        const int nrows = all_logits ? M : 1;
        const int row_limit = (slots > 1) ? kMaxBatchRows : kMaxVerify;
        if (nrows > row_limit) {
            throw std::runtime_error("MuseGlimmer: all_logits rows (" + std::to_string(nrows) +
                                     ") exceeds limit (" + std::to_string(row_limit) + ")");
        }
        if (nrows > head_cap) {
            rt->sync();
            alloc_last_stage_head_scratch(nrows);
        }
        void* h_in = all_logits
                         ? d_h
                         : (static_cast<uint8_t*>(d_h) + (size_t)(M - 1) * (size_t)D * sizeof(uint16_t));
        if (logits == nullptr) {
            launch_lm_head_top64_f32(h_in, nrows, (float)cfg.output_multiplier, cfg.final_logit_softcapping,
                                     /*allow_xmx=*/xmx_verify);
        } else {
            launch_lm_head_f32(h_in, d_logits, nrows, (float)cfg.output_multiplier, cfg.final_logit_softcapping,
                               /*allow_xmx=*/xmx_verify);
            launch_top64_f32(d_logits, nrows, v_local);
            last_logits_raw_exl3 = false;
            last_logits_raw_bf16 = false;
        }
        rt->d2h(h_top64_ids,  d_top64_ids,  (size_t)nrows * 64ULL * sizeof(int32_t));
        rt->d2h(h_top64_vals, d_top64_vals, (size_t)nrows * 64ULL * sizeof(float));

        if (logits != nullptr) {
            if (opt.tp_size == 1) {
                logits->resize((size_t)nrows * (size_t)v_local);
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(logits->data(), d_logits, (size_t)nrows * (size_t)v_local * sizeof(float));
                rt->sync();
            } else {
                // TP=2: each rank writes its vocab shard into the shared caller buffer [nrows, vocab_size].
                std::vector<float> tmp((size_t)nrows * (size_t)v_local);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(tmp.data(), d_logits, tmp.size() * sizeof(float));
                    rt->sync();
                }
                for (int r = 0; r < nrows; ++r) {
                    std::memcpy(logits->data() + (size_t)r * (size_t)cfg.vocab_size + (size_t)v_off,
                                tmp.data() + (size_t)r * (size_t)v_local,
                                (size_t)v_local * sizeof(float));
                }
            }
        } else {
            rt->sync();
        }

        if (out_argmax_rows != nullptr) {
            out_argmax_rows->resize((size_t)nrows);
            if (out_argmax_vals) out_argmax_vals->resize((size_t)nrows);
            for (int r = 0; r < nrows; ++r) {
                (*out_argmax_rows)[(size_t)r] = h_top64_ids[(size_t)r * 64ULL] + v_off;
                if (out_argmax_vals) (*out_argmax_vals)[(size_t)r] = h_top64_vals[(size_t)r * 64ULL];
            }
        }
        if (out_topk_rows != nullptr) {
            out_topk_rows->resize((size_t)nrows);
            const int cnt = std::min(64, v_local);
            for (int r = 0; r < nrows; ++r) {
                auto& tr = (*out_topk_rows)[(size_t)r];
                tr.count = cnt;
                for (int i = 0; i < cnt; ++i) {
                    tr.idx[i] = h_top64_ids[(size_t)r * 64ULL + (size_t)i] + v_off;
                    tr.val[i] = h_top64_vals[(size_t)r * 64ULL + (size_t)i];
                }
                tr.tail_bound = (cnt > 0) ? tr.val[cnt - 1] : -1e38f;
            }
        }
        last_argmax_v = h_top64_vals[(size_t)(nrows - 1) * 64ULL];
        return h_top64_ids[(size_t)(nrows - 1) * 64ULL] + v_off;
    }

    bool can_use_meta_kernels() const {
        return !zc && d_step_meta != nullptr && h_step_meta != nullptr &&
               h_graph_tok_ids != nullptr &&
               k_qk_norm_rope_kv_meta_bf16 != nullptr &&
               k_qk_norm_rope_kv_qkvg_meta_bf16 != nullptr &&
               k_qk_norm_kv_q4_meta != nullptr &&
               k_qk_norm_kv_q4_qkvg_meta != nullptr &&
               k_gqa_splitkv_xmx_meta != nullptr &&
               k_gqa_splitkv_q4_xmx_meta != nullptr &&
               use_xmx_verify_attn && use_xmx_verify_attn_q4;
    }

    bool can_use_fwd_graph(int M, bool /*all_logits*/, bool skip_logits, bool has_logits_out,
                           const MuseGlimmerStageState* io, const std::function<bool()>* abort_fn,
                           const MuseGlimmerVisionContext* vision) const {
        if (!use_graph || !can_use_meta_kernels()) return false;
        if (M < 1 || M > kMaxVerify) return false;
        if (skip_logits || has_logits_out) return false;
        if (lb != 0 || le != cfg.num_hidden_layers) return false;
        if (io != nullptr || (abort_fn && *abort_fn) || (vision != nullptr && vision->active())) return false;
        if (rt->ts_enabled_) return false;
        if (opt.tp_size > 1 && (!opt.tp_peer || !opt.tp_peer->p2p)) return false;
        return true;
    }

    // L0 recorded command-list replay for single-span decode / linear verify / tree verify (M <= 32).
    // Uses device-meta H2D inside the recorded graph so a single graph per slot handles every pos0 and tree topology!
    int run_fwd_graph_and_readback(const std::vector<int32_t>& tokens, int start_pos,
                                   const MuseTreePlan* tree_plan, bool all_logits,
                                   std::vector<int>* out_argmax_rows, std::vector<float>* out_argmax_vals,
                                   std::vector<MuseGlimmerTopKRow>* out_topk_rows, int slot = 0) {
        const int M = (int)tokens.size();
        if (M <= 0 || M > kMaxVerify) {
            throw std::runtime_error("MuseGlimmer: graph forward M=" + std::to_string(M) + " out of range");
        }
        if (slot < 0 || slot >= slots) {
            throw std::runtime_error("MuseGlimmer: graph forward slot=" + std::to_string(slot) + " out of range");
        }
        if (start_pos < 0 || start_pos > opt.max_seq_len - M) {
            throw std::runtime_error("MuseGlimmer: sequence length " + std::to_string(int64_t(start_pos) + M) +
                                     " exceeds max_seq_len=" + std::to_string(opt.max_seq_len));
        }
        const int nrows = all_logits ? M : 1;
        // Pre-allocate all scratch BEFORE graph lookup/recording so pointers never move mid-record.
        ensure_scratch(M);
        if (nrows > head_cap) {
            rt->sync();
            imm_dirty = false;
            alloc_last_stage_head_scratch(nrows);
        }
        if (exl3_ready) {
            const int df_k = df.loaded ? std::max(n_taps * cfg.hidden_size, df.inter_local) : 0;
            const int max_k = std::max({cfg.hidden_size, inter_local, hq_local * cfg.head_dim, df_k});
            ensure_exl3_a_f16((size_t)std::max(M, kMaxVerify) * (size_t)max_k * sizeof(uint16_t));
        }
        if (lora_max_rank > 0) ensure_lora_scratch(M);

        // Drain any prior immediate-list work (prefill, KV compact, DFlash ingest) before queue replay.
        if (imm_dirty) {
            rt->sync();
            imm_dirty = false;
        }

        // Populate pinned host inputs (read by H2D inside the recorded CL).
        std::memcpy(h_graph_tok_ids, tokens.data(), (size_t)M * sizeof(int32_t));
        if (tree_plan != nullptr) {
            tree_plan->fill_step_meta(start_pos, *h_step_meta);
        } else {
            h_step_meta->fill_linear(start_pos, M);
        }

        const uint64_t gkey = (uint64_t(slot) << 16) | (uint64_t(M) << 4) | (all_logits ? 1ULL : 0ULL);
        auto it = fwd_graphs.find(gkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != fwd_graphs.end()) {
            cl = it->second;
        } else {
            const uint64_t saved_ar_seq = tp_ar_seq;
            cl = rt->begin_record();
            try {
                if (slots > 1) pending = {{slot, start_pos, M}};
                (void)run_layers(tokens, start_pos, nullptr, nullptr, nullptr, /*use_meta=*/true, /*recording=*/true);
                const int D = cfg.hidden_size;
                void* h_in = all_logits
                                 ? d_h
                                 : (static_cast<uint8_t*>(d_h) + (size_t)(M - 1) * (size_t)D * sizeof(uint16_t));
                launch_lm_head_top64_f32(h_in, nrows, (float)cfg.output_multiplier, cfg.final_logit_softcapping,
                                         /*allow_xmx=*/xmx_verify);
                rt->d2h(h_top64_ids,  d_top64_ids,  (size_t)nrows * 64ULL * sizeof(int32_t));
                rt->d2h(h_top64_vals, d_top64_vals, (size_t)nrows * 64ULL * sizeof(float));
                rt->end_record(cl);
            } catch (...) {
                pending.clear();
                rt->abort_record();
                rt->destroy_recorded(cl);
                tp_ar_seq = saved_ar_seq;
                throw;
            }
            tp_ar_seq = saved_ar_seq;
            fwd_graphs.emplace(gkey, cl);
        }

        rt->execute_recorded(cl);
        post_meta_seq = 0; // execute_recorded syncs the in-order replay queue
        last_logits_raw_exl3 = can_use_exl3_strided_top64((float)cfg.output_multiplier, cfg.final_logit_softcapping);
        last_logits_raw_bf16 = can_use_bf16_xmx_strided_top64(nrows, (float)cfg.output_multiplier, cfg.final_logit_softcapping);
        if (opt.tp_size > 1 && opt.tp_peer && opt.tp_peer->p2p) {
            tp_ar_seq += 2ULL * (uint64_t)layers.size();
        }
        if (slots == 1) cur_pos = start_pos + M;
        if (df.loaded) {
            df.last_tap_rows = M;
            df.last_tap_pos0 = start_pos;
        }

        if (out_argmax_rows != nullptr) {
            out_argmax_rows->resize((size_t)nrows);
            if (out_argmax_vals) out_argmax_vals->resize((size_t)nrows);
            for (int r = 0; r < nrows; ++r) {
                (*out_argmax_rows)[(size_t)r] = h_top64_ids[(size_t)r * 64ULL] + v_off;
                if (out_argmax_vals) (*out_argmax_vals)[(size_t)r] = h_top64_vals[(size_t)r * 64ULL];
            }
        }
        if (out_topk_rows != nullptr) {
            out_topk_rows->resize((size_t)nrows);
            const int cnt = std::min(64, v_local);
            for (int r = 0; r < nrows; ++r) {
                auto& tr = (*out_topk_rows)[(size_t)r];
                tr.count = cnt;
                for (int i = 0; i < cnt; ++i) {
                    tr.idx[i] = h_top64_ids[(size_t)r * 64ULL + (size_t)i] + v_off;
                    tr.val[i] = h_top64_vals[(size_t)r * 64ULL + (size_t)i];
                }
                tr.tail_bound = (cnt > 0) ? tr.val[cnt - 1] : -1e38f;
            }
        }
        last_argmax_v = h_top64_vals[(size_t)(nrows - 1) * 64ULL];
        return h_top64_ids[(size_t)(nrows - 1) * 64ULL] + v_off;
    }

    bool can_use_batch_graph(int M, bool all_logits, const MuseGlimmerStageState* io,
                             const MuseGlimmerVisionContext* vision) const {
        if (!use_graph || slots <= 1 || zc) return false;
        if (M < 2 || M > kMaxBatchRows || !all_logits) return false;
        if (lb != 0 || le != cfg.num_hidden_layers) return false;
        if (opt.tp_size > 1 && (!opt.tp_peer || !opt.tp_peer->p2p || M > kMaxVerify)) return false;
        if (io != nullptr || (vision != nullptr && vision->active()) || rt->ts_enabled_) return false;
        return h_graph_tok_ids != nullptr;
    }

    // L0 recorded command-list replay for multi-slot decode/verify (spans.size() > 1, M <= kMaxBatchRows).
    // All multi-slot kernels read slot/pos/attn_block tables from device memory, so ONE recorded graph per
    // (M, num_attn_blocks) pair serves every slot combination and sequence position in a single GPU submission!
    void run_batch_graph_and_readback(const std::vector<int32_t>& tokens, std::vector<Span> spans,
                                      std::vector<MuseGlimmerTopKRow>& out_topk_rows) {
        const int M = (int)tokens.size();
        int total = 0;
        uint64_t active = 0;
        for (const auto& span : spans) {
            if (span.slot < 0 || span.slot >= slots || (active & (1ULL << span.slot)) ||
                span.rows <= 0 || span.rows > M - total || span.rows > kMaxVerify ||
                span.position < 0 || span.position > opt.max_seq_len - span.rows) {
                throw std::runtime_error("invalid sequence span");
            }
            total += span.rows;
            active |= (1ULL << span.slot);
        }
        if (total != M) throw std::runtime_error("row count mismatch");

        ensure_scratch(M);
        ensure_batch_scratch(M);
        if (M > head_cap) {
            rt->sync();
            imm_dirty = false;
            alloc_last_stage_head_scratch(M);
        }
        if (exl3_ready) {
            const int df_k = df.loaded ? std::max(n_taps * cfg.hidden_size, df.inter_local) : 0;
            const int max_k = std::max({4 * cfg.hidden_size, inter_local, hq_local * cfg.head_dim, df_k});
            ensure_exl3_a_f16((size_t)std::max(M, kMaxVerify) * (size_t)max_k * sizeof(uint16_t));
        }
        if (lora_max_rank > 0) ensure_lora_scratch(M);
        if (imm_dirty) {
            rt->sync();
            imm_dirty = false;
        }

        std::memcpy(h_graph_tok_ids, tokens.data(), (size_t)M * sizeof(int32_t));
        int row = 0;
        int num_attn_blocks = 0;
        for (const auto& span : spans) {
            int rem = span.rows;
            int off = 0;
            while (rem > 0) {
                const int chunk = std::min(8, rem);
                h_attn_blocks[num_attn_blocks * 4 + 0] = row + off;
                h_attn_blocks[num_attn_blocks * 4 + 1] = chunk;
                h_attn_blocks[num_attn_blocks * 4 + 2] = span.slot;
                h_attn_blocks[num_attn_blocks * 4 + 3] = span.position + off;
                ++num_attn_blocks;
                off += chunk;
                rem -= chunk;
            }
            for (int r = 0; r < span.rows; ++r) {
                h_slot_ids[row + r] = span.slot;
                h_pos_ids[row + r]  = span.position + r;
            }
            row += span.rows;
        }

        const uint64_t gkey = (1ULL << 63) | (uint64_t(num_attn_blocks) << 16) | (uint64_t(M) << 4) | 1ULL;
        auto it = fwd_graphs.find(gkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != fwd_graphs.end()) {
            cl = it->second;
        } else {
            const uint64_t saved_ar_seq = tp_ar_seq;
            cl = rt->begin_record();
            try {
                pending = spans;
                (void)run_layers(tokens, 0, nullptr, nullptr, nullptr, /*use_meta=*/false, /*recording=*/true);
                launch_lm_head_top64_f32(d_h, M, (float)cfg.output_multiplier, cfg.final_logit_softcapping,
                                         /*allow_xmx=*/xmx_verify);
                rt->d2h(h_top64_ids,  d_top64_ids,  (size_t)M * 64ULL * sizeof(int32_t));
                rt->d2h(h_top64_vals, d_top64_vals, (size_t)M * 64ULL * sizeof(float));
                rt->end_record(cl);
            } catch (...) {
                pending.clear();
                rt->abort_record();
                rt->destroy_recorded(cl);
                tp_ar_seq = saved_ar_seq;
                throw;
            }
            tp_ar_seq = saved_ar_seq;
            fwd_graphs.emplace(gkey, cl);
        }

        rt->execute_recorded(cl);
        post_meta_seq = 0;
        last_logits_raw_exl3 = can_use_exl3_strided_top64((float)cfg.output_multiplier, cfg.final_logit_softcapping);
        last_logits_raw_bf16 = can_use_bf16_xmx_strided_top64(M, (float)cfg.output_multiplier, cfg.final_logit_softcapping);
        if (opt.tp_size > 1 && opt.tp_peer && opt.tp_peer->p2p) {
            tp_ar_seq += 2ULL * (uint64_t)layers.size();
        }
        if (df.loaded) {
            df.last_tap_rows = M;
            df.last_tap_pos0 = 0;
        }
        last = std::move(spans);

        out_topk_rows.resize((size_t)M);
        const int cnt = std::min(64, v_local);
        for (int r = 0; r < M; ++r) {
            auto& tr = out_topk_rows[(size_t)r];
            tr.count = cnt;
            for (int i = 0; i < cnt; ++i) {
                tr.idx[i] = h_top64_ids[(size_t)r * 64ULL + (size_t)i] + v_off;
                tr.val[i] = h_top64_vals[(size_t)r * 64ULL + (size_t)i];
            }
            tr.tail_bound = (cnt > 0) ? tr.val[cnt - 1] : -1e38f;
        }
        last_argmax_v = h_top64_vals[(size_t)(M - 1) * 64ULL];
    }

    // 1-launch multi-layer KV compaction for non-identity tree paths (pos0 + path_nodes[d] -> pos0 + d).
    void compact_kv_tree(int pos0, const int32_t* path_nodes, int n_commit, int slot = 0) {
        if (n_commit <= 1 || path_nodes == nullptr) return;
        bool is_identity = true;
        for (int d = 0; d < n_commit; ++d) {
            if (path_nodes[d] < d || path_nodes[d] >= kMaxVerify || (d > 0 && path_nodes[d] <= path_nodes[d - 1])) {
                throw std::invalid_argument("MuseGlimmer: compact_kv_tree requires strictly ascending path_nodes");
            }
            if (path_nodes[d] != d) is_identity = false;
        }
        if (is_identity) return;
        if (slot < 0 || slot >= slots || zc || !h_compact_path || !d_compact_path) {
            throw std::runtime_error("MuseGlimmer: compact_kv_tree requires valid non-ZC slot KV cache");
        }
        drain_post_async();
        const size_t bytes = (size_t)n_commit * sizeof(int32_t);
        if (imm_dirty && std::memcmp(h_compact_path, path_nodes, bytes) != 0) {
            rt->sync();
            imm_dirty = false;
        }
        std::memcpy(h_compact_path, path_nodes, bytes);
        rt->h2d(d_compact_path, h_compact_path, bytes);
        if (n_compact_bf16 > 0) {
            if (!k_kv_compact_bf16_all) throw std::runtime_error("MuseGlimmer: missing mg_kv_compact_bf16_all kernel");
            rt->launch(k_kv_compact_bf16_all, (uint32_t)n_compact_bf16, (uint32_t)hkv_local, 1u, 16u, 1u, 1u,
                       slot_ptr_table(d_ck_bf16_ptrs, slot, n_compact_bf16),
                       slot_ptr_table(d_cv_bf16_ptrs, slot, n_compact_bf16),
                       d_ck_bf16_rc, d_compact_path,
                       n_compact_bf16, pos0, n_commit, hkv_local);
        }
        if (n_compact_q4 > 0) {
            if (!k_kv_compact_q4_all) throw std::runtime_error("MuseGlimmer: missing mg_kv_compact_q4_all kernel");
            rt->launch(k_kv_compact_q4_all, (uint32_t)n_compact_q4, (uint32_t)hkv_local, 1u, 16u, 1u, 1u,
                       slot_ptr_table(d_ck_q4_k, slot, n_compact_q4),
                       slot_ptr_table(d_ck_q4_ksc, slot, n_compact_q4),
                       slot_ptr_table(d_ck_q4_koff, slot, n_compact_q4),
                       slot_ptr_table(d_ck_q4_v, slot, n_compact_q4),
                       slot_ptr_table(d_ck_q4_vsc, slot, n_compact_q4),
                       slot_ptr_table(d_ck_q4_voff, slot, n_compact_q4),
                       d_compact_path,
                       n_compact_q4, pos0, n_commit, hkv_local);
        }
        imm_dirty = true;
    }

    // P6: Fused single-submission async post-verify graph (target KV compact + tap gather + DFlash fc +
    // hidden_norm + 5-layer K/V proj + fused K-norm/RoPE/ring scatter). Eliminates ~20-35 host launches & stalls/step.
    void post_verify_commit(int pos0, const int32_t* path_nodes, int n_commit, bool do_compact, int slot = 0) {
        if (n_commit <= 0 || path_nodes == nullptr) return;
        if (slot < 0 || slot >= slots) throw std::out_of_range("invalid Muse slot");
        bool need_compact = do_compact && n_commit > 1;
        if (need_compact) {
            bool is_identity = true;
            for (int d = 0; d < n_commit; ++d) {
                if (path_nodes[d] != d) { is_identity = false; break; }
            }
            if (is_identity) need_compact = false;
        }
        bool all_sep_qkv = df.loaded;
        if (all_sep_qkv) {
            for (const auto& dl : df.layers) {
                if (dl.fused_qkv) { all_sep_qkv = false; break; }
            }
        }
        const bool can_post_graph =
            use_graph && !zc && !rt->ts_enabled_ && df.loaded && all_sep_qkv &&
            n_commit >= 1 && n_commit <= kMaxVerify &&
            n_commit <= df.last_tap_rows && n_commit <= MuseDFlashRuntime::kMaxCtxChunk &&
            h_post_meta != nullptr && d_post_meta != nullptr && d_df_rope_inv_freq != nullptr &&
            k_pack_taps_indexed_meta != nullptr && k_df_ctx_kv_write_meta != nullptr &&
            (n_compact_bf16 == 0 || k_kv_compact_bf16_all_meta != nullptr) &&
            (n_compact_q4 == 0 || k_kv_compact_q4_all_meta != nullptr);
        if (!can_post_graph) {
            if (need_compact) compact_kv_tree(pos0, path_nodes, n_commit, slot);
            if (df.loaded) dflash_ingest_tree_path(pos0, path_nodes, n_commit, slot);
            if (slots > 1) {
                positions[(size_t)slot] = pos0 + n_commit;
                if (df.loaded) df_positions[(size_t)slot] = pos0 + n_commit;
            }
            return;
        }

        const int D = df.cfg.hidden_size;
        const int Hkv = df.hkv_local;
        const int HD = df.cfg.head_dim;
        if (exl3_ready) {
            const int df_k = std::max(n_taps * D, df.inter_local);
            const int max_k = std::max({cfg.hidden_size, inter_local, hq_local * cfg.head_dim, df_k});
            ensure_exl3_a_f16((size_t)std::max(n_commit, kMaxVerify) * (size_t)max_k * sizeof(uint16_t));
        }
        if (imm_dirty) {
            rt->sync();
            imm_dirty = false;
        }
        if (post_meta_seq != 0) {
            rt->wait_submission(post_meta_seq);
        }
        h_post_meta->fill(pos0, n_commit, need_compact, path_nodes);

        const uint64_t gkey = (uint64_t(slot) << 16) | (uint64_t)n_commit;
        auto it = post_verify_graphs.find(gkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != post_verify_graphs.end()) {
            cl = it->second;
        } else {
            cl = rt->begin_record();
            try {
                rt->h2d(d_post_meta, h_post_meta, sizeof(MusePostMeta));
                if (n_compact_bf16 > 0) {
                    rt->launch(k_kv_compact_bf16_all_meta, (uint32_t)n_compact_bf16, (uint32_t)hkv_local, 1u, 16u, 1u, 1u,
                               slot_ptr_table(d_ck_bf16_ptrs, slot, n_compact_bf16),
                               slot_ptr_table(d_cv_bf16_ptrs, slot, n_compact_bf16),
                               d_ck_bf16_rc, d_post_meta,
                               n_compact_bf16, hkv_local);
                }
                if (n_compact_q4 > 0) {
                    rt->launch(k_kv_compact_q4_all_meta, (uint32_t)n_compact_q4, (uint32_t)hkv_local, 1u, 16u, 1u, 1u,
                               slot_ptr_table(d_ck_q4_k, slot, n_compact_q4),
                               slot_ptr_table(d_ck_q4_ksc, slot, n_compact_q4),
                               slot_ptr_table(d_ck_q4_koff, slot, n_compact_q4),
                               slot_ptr_table(d_ck_q4_v, slot, n_compact_q4),
                               slot_ptr_table(d_ck_q4_vsc, slot, n_compact_q4),
                               slot_ptr_table(d_ck_q4_voff, slot, n_compact_q4),
                               d_post_meta,
                               n_compact_q4, hkv_local);
                }
                rt->launch(k_pack_taps_indexed_meta, ceil_div_u32(D, 256), (uint32_t)n_commit, 1u, 256u, 1u, 1u,
                           df.d_taps[0], df.d_taps[1], df.d_taps[2], df.d_taps[3], df.d_taps[4],
                           d_post_meta, df.d_packed_taps, D);
                launch_linear_bf16(df.fc, df.d_packed_taps, df.d_ctx_fc, n_commit, -1, "df_fc", false);
                rt->launch(k_centered_rmsnorm, (uint32_t)n_commit, 1, 1, 256, 1, 1,
                           df.d_ctx_fc, df.hidden_norm, df.d_ctx_h, n_commit, D, df.cfg.rms_norm_eps, 0);
                const bool use_i8 = (df.cfg.quant_format == MuseQuantFormat::FRACTIONAL_Q4) && !use_xmx_bf16 &&
                                    !use_bf16_act && (D % 256) == 0;
                if (use_i8) {
                    rt->launch(k_act_quant_i8, (uint32_t)n_commit, 1, 1, 256, 1, 1,
                               df.d_ctx_h, d_xi8, d_xsc, d_xgsum, n_commit, D);
                }
                for (int l = 0; l < df.cfg.num_hidden_layers; ++l) {
                    const auto& dl = df.layers[(size_t)l];
                    bool did_kv_pair = false;
                    if (n_commit <= 16 &&
                        dl.k_proj.fmt == MuseQuantFormat::EXL3_MUL1 && dl.v_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.k_proj.exl3_parts.size() == 1 && dl.v_proj.exl3_parts.size() == 1 &&
                        dl.k_proj.exl3_parts[0].bits2 == 10 && dl.v_proj.exl3_parts[0].bits2 == 10) {
                        did_kv_pair = exl3_b10_ha_launch(*rt, exl3_sk, dl.k_proj.exl3_parts[0], &dl.v_proj.exl3_parts[0],
                                                         df.d_ctx_h, d_exl3_a_f16, exl3_a_f16_bytes,
                                                         df.d_ctx_k, df.d_ctx_v, n_commit, 1);
                    }
                    if (!did_kv_pair) {
                        launch_linear_bf16(dl.k_proj, df.d_ctx_h, df.d_ctx_k, n_commit, -1, "df_ctx_k", use_i8);
                        launch_linear_bf16(dl.v_proj, df.d_ctx_h, df.d_ctx_v, n_commit, -1, "df_ctx_v", use_i8);
                    }
                    rt->launch(k_df_ctx_kv_write_meta, (uint32_t)Hkv, (uint32_t)n_commit, 1u, 64u, 1u, 1u,
                               df.d_ctx_k, df.d_ctx_v, dl.k_norm,
                               ring(dl.k_cache, slot), ring(dl.v_cache, slot),
                               d_post_meta, d_df_rope_inv_freq, Hkv, HD, df.ring_cap, df.cfg.rms_norm_eps);
                }
                rt->end_record(cl);
            } catch (...) {
                rt->abort_record();
                rt->destroy_recorded(cl);
                throw;
            }
            post_verify_graphs.emplace(gkey, cl);
        }

        // Async submit onto the same in-order Level-Zero replay queue: overlaps directly with CPU work and
        // orders automatically ahead of the next recorded propose/verify graph without a host stall!
        rt->submit_recorded(cl);
        post_meta_seq = rt->defer_last_submission();
        if (slots == 1) {
            df.ctx_pos = pos0 + n_commit;
        } else {
            positions[(size_t)slot] = pos0 + n_commit;
            df_positions[(size_t)slot] = pos0 + n_commit;
        }
    }

    // DFlash-2: gather committed tree-path taps via mg_pack_taps_indexed_bf16 -> ingest into draft context KV.
    void dflash_ingest_tree_path(int pos0, const int32_t* path_nodes, int n_commit, int slot = 0) {
        if (!df.loaded || n_commit <= 0 || path_nodes == nullptr) return;
        drain_post_async();
        bool is_identity = true;
        for (int d = 0; d < n_commit; ++d) {
            if (path_nodes[d] != d) { is_identity = false; break; }
        }
        if (is_identity) {
            dflash_ingest_last(pos0, n_commit, 0, slot);
            return;
        }
        if (!k_pack_taps_indexed || !h_compact_path || !d_compact_path) {
            throw std::runtime_error("MuseDFlash: missing mg_pack_taps_indexed_bf16 kernel");
        }
        if (n_commit > df.last_tap_rows || n_commit > MuseDFlashRuntime::kMaxCtxChunk) {
            throw std::runtime_error("MuseDFlash: tree path ingest n_commit out of bounds");
        }
        const size_t bytes = (size_t)n_commit * sizeof(int32_t);
        if (std::memcmp(h_compact_path, path_nodes, bytes) != 0) {
            if (imm_dirty) {
                rt->sync();
                imm_dirty = false;
            }
            std::memcpy(h_compact_path, path_nodes, bytes);
            rt->h2d(d_compact_path, h_compact_path, bytes);
        }
        const int D = df.cfg.hidden_size;
        rt->launch(k_pack_taps_indexed, ceil_div_u32(D, 256), (uint32_t)n_commit, 1u, 256u, 1u, 1u,
                   df.d_taps[0], df.d_taps[1], df.d_taps[2], df.d_taps[3], df.d_taps[4],
                   d_compact_path, df.d_packed_taps, n_commit, D);
        const Span part{slot, pos0, n_commit};
        dflash_ingest_packed_chunk(pos0, n_commit, {&part, 1});
    }

    // DFlash-2: project packed target taps -> context KV across all 5 draft layers.
    void dflash_ingest_packed_chunk(int pos0, int n_rows, std::span<const Span> parts = {}) {
        drain_post_async();
        imm_dirty = true;
        const Span single{0, pos0, n_rows};
        if (parts.empty()) parts = {&single, 1};
        const int D = df.cfg.hidden_size;
        const int Hkv = df.hkv_local;
        const int HD = df.cfg.head_dim;
        const size_t row_kv_bytes = (size_t)Hkv * (size_t)HD * sizeof(uint16_t);

        launch_linear_bf16(df.fc, df.d_packed_taps, df.d_ctx_fc, n_rows, -1, "df_fc", false);
        rt->launch(k_centered_rmsnorm, (uint32_t)n_rows, 1, 1, 256, 1, 1,
                   df.d_ctx_fc, df.hidden_norm, df.d_ctx_h, n_rows, D, df.cfg.rms_norm_eps, 0);

        const bool use_i8 = (df.cfg.quant_format == MuseQuantFormat::FRACTIONAL_Q4) && !use_xmx_bf16 &&
                            !use_bf16_act && (D % 256) == 0;
        if (use_i8) {
            rt->launch(k_act_quant_i8, (uint32_t)n_rows, 1, 1, 256, 1, 1,
                       df.d_ctx_h, d_xi8, d_xsc, d_xgsum, n_rows, D);
        }

        for (int l = 0; l < df.cfg.num_hidden_layers; ++l) {
            const auto& dl = df.layers[(size_t)l];
            if (!dl.fused_qkv) {
                bool did_kv_pair = false;
                if (n_rows <= 16 &&
                    dl.k_proj.fmt == MuseQuantFormat::EXL3_MUL1 && dl.v_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                    dl.k_proj.exl3_parts.size() == 1 && dl.v_proj.exl3_parts.size() == 1 &&
                    dl.k_proj.exl3_parts[0].bits2 == 10 && dl.v_proj.exl3_parts[0].bits2 == 10) {
                    did_kv_pair = exl3_b10_ha_launch(*rt, exl3_sk, dl.k_proj.exl3_parts[0], &dl.v_proj.exl3_parts[0],
                                                     df.d_ctx_h, d_exl3_a_f16, exl3_a_f16_bytes,
                                                     df.d_ctx_k, df.d_ctx_v, n_rows, 1);
                }
                if (!did_kv_pair) {
                    launch_linear_bf16(dl.k_proj, df.d_ctx_h, df.d_ctx_k, n_rows, -1, "df_ctx_k", use_i8);
                    launch_linear_bf16(dl.v_proj, df.d_ctx_h, df.d_ctx_v, n_rows, -1, "df_ctx_v", use_i8);
                }
            } else {
                // Fused QKV fallback for context ingest: run full QKV and copy K, V slices.
                const int Q = df.hq_local * HD;
                const int KV = Hkv * HD;
                const int QKV = Q + 2 * KV;
                void* tmp_qkv = (n_rows <= df.cfg.block_size) ? df.d_qkv : rt->alloc_device((size_t)n_rows * (size_t)QKV * 2);
                launch_linear_bf16(dl.qkv_proj, df.d_ctx_h, tmp_qkv, n_rows, -1, "df_ctx_qkv", use_i8);
                rt->d2d_2d(df.d_ctx_k, (size_t)KV * 2, 0,
                           static_cast<const uint8_t*>(tmp_qkv) + (size_t)Q * 2, (size_t)QKV * 2,
                           (size_t)KV * 2, (size_t)n_rows);
                rt->d2d_2d(df.d_ctx_v, (size_t)KV * 2, 0,
                           static_cast<const uint8_t*>(tmp_qkv) + (size_t)(Q + KV) * 2, (size_t)QKV * 2,
                           (size_t)KV * 2, (size_t)n_rows);
                if (tmp_qkv != df.d_qkv) {
                    rt->sync();
                    rt->free_device(tmp_qkv, (size_t)n_rows * (size_t)QKV * 2);
                }
            }
            size_t off = 0;
            for (auto part : parts) {
                int pos0 = part.position, n_rows = part.rows;
                auto ctx_k = static_cast<uint8_t*>(df.d_ctx_k) + off;
                auto ctx_v = static_cast<uint8_t*>(df.d_ctx_v) + off;
                off += row_kv_bytes * n_rows;
                // Learned-weight k_norm + half-split RoPE (H_q=0 -> only processes K heads!)
                rt->launch(k_df_qk_norm_rope, (uint32_t)Hkv, (uint32_t)n_rows, 1, 64, 1, 1,
                           df.d_q, ctx_k, dl.q_norm, dl.k_norm,
                           n_rows, 0, Hkv, HD, pos0, (float)df.cfg.rope_theta, df.cfg.rms_norm_eps);

                // Scatter into SWA ring buffer [df.ring_cap, Hkv, 128] (at most 2 contiguous d2d copies!)
                int done = 0;
                while (done < n_rows) {
                    const int slot = (pos0 + done) % df.ring_cap;
                    const int seg = std::min(n_rows - done, df.ring_cap - slot);
                    const size_t seg_b = (size_t)seg * row_kv_bytes;
                    rt->d2d(static_cast<uint8_t*>(ring(dl.k_cache, part.slot)) + (size_t)slot * row_kv_bytes,
                            static_cast<const uint8_t*>(ctx_k) + (size_t)done * row_kv_bytes, seg_b);
                    rt->d2d(static_cast<uint8_t*>(ring(dl.v_cache, part.slot)) + (size_t)slot * row_kv_bytes,
                            static_cast<const uint8_t*>(ctx_v) + (size_t)done * row_kv_bytes, seg_b);
                    done += seg;
                }
            }
        }
        if (slots == 1) df.ctx_pos = pos0 + n_rows;
    }

    void dflash_ingest_last(int pos0, int n_rows, int row_offset, int slot = 0) {
        if (!df.loaded || n_rows <= 0) return;
        if (row_offset < 0 || row_offset + n_rows > df.last_tap_rows) {
            throw std::runtime_error("MuseDFlash: ingest row range out of bounds");
        }
        const int D = df.cfg.hidden_size;
        const size_t row_b = (size_t)D * sizeof(uint16_t);
        int done = 0;
        while (done < n_rows) {
            const int chunk = std::min(n_rows - done, MuseDFlashRuntime::kMaxCtxChunk);
            const size_t off = (size_t)(row_offset + done) * row_b;
            rt->launch(k_pack_taps, ceil_div_u32(D, 256), (uint32_t)chunk, 1, 256, 1, 1,
                       static_cast<const uint8_t*>(df.d_taps[0]) + off,
                       static_cast<const uint8_t*>(df.d_taps[1]) + off,
                       static_cast<const uint8_t*>(df.d_taps[2]) + off,
                       static_cast<const uint8_t*>(df.d_taps[3]) + off,
                       static_cast<const uint8_t*>(df.d_taps[4]) + off,
                       df.d_packed_taps, chunk, D);
            const Span part{slot, pos0 + done, chunk};
            dflash_ingest_packed_chunk(pos0 + done, chunk, {&part, 1});
            done += chunk;
        }
    }

    void dflash_ingest_host_taps(int pos0, int n_rows,
                                 const std::vector<std::pair<int, std::vector<uint16_t>>>& taps_host,
                                 int row_offset = 0) {
        if (!df.loaded || n_rows <= 0) return;
        if (row_offset < 0) throw std::runtime_error("MuseDFlash: negative row_offset");
        const int D = df.cfg.hidden_size;
        const size_t need = (size_t)n_rows * (size_t)D;
        ensure_scratch(row_offset + n_rows);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            for (const auto& kv : taps_host) {
                const int slot = tap_slot_for_layer(kv.first);
                if (slot < 0) continue;
                if (kv.second.size() < need) {
                    throw std::runtime_error("MuseDFlash: host tap buffer too small");
                }
                void* dst = static_cast<uint8_t*>(df.d_taps[slot]) + (size_t)row_offset * (size_t)D * sizeof(uint16_t);
                rt->h2d(dst, kv.second.data(), need * sizeof(uint16_t)); // h2d-batch-synced
            }
            rt->sync();
        }
        df.last_tap_rows = row_offset + n_rows;
        df.last_tap_pos0 = pos0 - row_offset;
        dflash_ingest_last(pos0, n_rows, row_offset);
    }

    // Run the 5-layer DFlash-2 draft backbone + draft LM head (W4 full-vocab or target shard) + selector hidden_projection.
    void dflash_propose_shard(int anchor_tok, int anchor_pos, int k,
                              std::vector<MuseGlimmerTopKRow>& out_unary_shards,
                              std::vector<uint16_t>& out_sel_h, std::span<const Proposal> jobs = {}) {
        if (!df.loaded) throw std::runtime_error("MuseDFlash: assistant not loaded");
        const int max_k = df.cfg.block_size - 1;
        if (k < 1 || k > max_k) {
            throw std::runtime_error("MuseDFlash: k=" + std::to_string(k) + " out of range [1.." + std::to_string(max_k) + "]");
        }
        const Proposal single{{0, std::min(anchor_pos, df.ctx_pos), k+1}, anchor_tok, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        const bool serial = jobs.empty();
        if (slots > 1 && serial) throw std::logic_error("use propose_batch for multiple slots");
        const int single_anchor = anchor_pos;
        if (serial) jobs = {&single, 1};
        const int B = k + (int)jobs.size();
        if (B > df.cfg.block_size) throw std::invalid_argument("assistant row overflow");
        const int D = df.cfg.hidden_size;
        const int Hq = df.hq_local;
        const int Hkv = df.hkv_local;
        const int HD = df.cfg.head_dim;
        const int I = df.inter_local;
        const float attn_scale = 1.0f / std::sqrt((float)HD);

        const bool use_l2_head = df.l2_head.ready && !df.use_target_logit_transform &&
                                 opt.tp_size == 1 && jobs.size() == 1 &&
                                 df.cfg.selector_top_k <= MuseDFlashL2Head::kTopKOut &&
                                 k >= 1 && k <= 16;
        const bool use_w4_head = !use_l2_head && df.w4_head.ready && k_top64_merge_pairs != nullptr &&
                                 jobs.size() == 1 && k >= 1 && k <= 16;
        if (use_l2_head) {
            df.l2_head.flush_dirty_ring(*rt);
        }
        const bool ts_active = env_flag_on("XE_MG_TS_ALL") && rt->ts_enabled_;
        std::chrono::steady_clock::time_point ts_t0;
        if (ts_active) {
            rt->ts_begin();
            ts_t0 = std::chrono::steady_clock::now();
        }

        // Single-slot DFlash-2 metadata + L0 recorded graph replay eligibility (works for any slot when jobs.size()==1).
        const bool single_slot_job = (jobs.size() == 1);
        const int target_slot = jobs[0].span.slot;
        const int single_ctx_end = jobs[0].span.position;
        const int single_rope_anchor = (anchor_pos > 0) ? anchor_pos : single_ctx_end;
        const int single_ctx_len = std::min(single_ctx_end, df.cfg.sliding_window);
        const int single_ctx_start = single_ctx_end - single_ctx_len;
        const int single_df_splits = ((single_ctx_len + B) >= 4096) ? 32 : (((single_ctx_len + B) >= 512) ? 16 : 4);
        const bool can_df_meta = single_slot_job &&
                                 h_df_meta != nullptr && d_df_meta != nullptr && d_df_rope_inv_freq != nullptr &&
                                 k_df_qkv_norm_rope_split != nullptr && k_df_qk_norm_rope_meta != nullptr &&
                                 k_df_bidir_attn_xmx_meta != nullptr &&
                                 use_xmx_draft_attn && B <= 16 && (Hq / Hkv) * ((B + 7) / 8) <= 16;
        const bool can_df_graph = use_graph && can_df_meta && !rt->ts_enabled_ &&
                                  (!df.tp_sharded || (opt.tp_peer != nullptr && opt.tp_peer->p2p));

        // 1. Target embed_tokens WITHOUT weightless RMSNorm (apply_norm = 0)!
        int row = 0;
        for (const auto& job : jobs) {
            df.h_blk_ids[row++] = job.anchor;
            for (int i = 1; i < job.span.rows; ++i) df.h_blk_ids[row++] = df.cfg.mask_token_id;
        }
        if (can_df_meta) {
            h_df_meta[0] = single_rope_anchor;
            h_df_meta[1] = single_ctx_len;
            h_df_meta[2] = single_ctx_start;
            h_df_meta[3] = 0;
        }

        const int rank = df.cfg.selector_rank;
        const float umult = df.use_target_logit_transform ? (float)cfg.output_multiplier : 1.0f;
        const float ucap  = df.use_target_logit_transform ? cfg.final_logit_softcapping : 0.0f;

        auto enqueue_propose_body = [&](bool use_meta_path) {
            if (use_meta_path) {
                rt->h2d(d_df_meta, h_df_meta, 4ULL * sizeof(int32_t));
            }
            rt->h2d(df.d_blk_ids, df.h_blk_ids, (size_t)B * sizeof(int32_t));
            launch_embed(df.d_blk_ids, df.d_res, B, /*apply_norm=*/false);

            // A grouped convolution reads row m-1. Restart its row index at every boundary.
            auto convolve = [&](void* input, void* kernel, int side) {
                size_t off = 0;
                for (const auto& job : jobs) {
                    int n = job.span.rows;
                    rt->launch(k_df_gconv, ceil_div_u32(D, 256), (uint32_t)n, 1, 256, 1, 1,
                               static_cast<uint16_t*>(input) + off * D,
                               static_cast<uint16_t*>(df.d_conv_delta) + off * 4 * (D / df.cfg.conv_group_size),
                               kernel, static_cast<uint16_t*>(df.d_conv_tmp) + off * D,
                               n, D, df.cfg.block_size, df.cfg.conv_group_size, side);
                    off += n;
                }
            };

            // 2. 5 DFlash decoder layers (standard RMSNorm, grouped conv, bidirectional attention, SwiGLU MLP)
            for (int l = 0; l < df.cfg.num_hidden_layers; ++l) {
                const auto& dl = df.layers[(size_t)l];

                // Pre-attention RMSNorm (standard, centered=0)
                rt->launch(k_centered_rmsnorm, (uint32_t)B, 1, 1, 256, 1, 1,
                           df.d_res, dl.input_ln, df.d_h, B, D, df.cfg.rms_norm_eps, 0);

                void* attn_in = df.d_h;
                if (dl.attn_conv.present) {
                    launch_linear_bf16(dl.attn_conv.kernel_proj, df.d_h, df.d_conv_delta, B, -1, "df_aconv_proj", false);
                    convolve(df.d_h, dl.attn_conv.base_kernel, 0);
                    attn_in = df.d_conv_tmp;
                }

                bool qk_norm_done = false;
                if (!dl.fused_qkv) {
                    bool did_qkv_quad = false;
                    if (B <= 64 && exl3_sk.quad_enabled &&
                        dl.q_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.k_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.v_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.q_proj.exl3_parts.size() == 1 &&
                        dl.k_proj.exl3_parts.size() == 1 &&
                        dl.v_proj.exl3_parts.size() == 1) {
                        const Q4Exl3Part* qparts[3] = {
                            &dl.q_proj.exl3_parts[0],
                            &dl.k_proj.exl3_parts[0],
                            &dl.v_proj.exl3_parts[0]
                        };
                        void* qouts[3] = {df.d_q, df.d_k, df.d_v};
                        ensure_exl3_a_f16(3ULL * (size_t)B * (size_t)D * sizeof(uint16_t));
                        did_qkv_quad = exl3_quad_launch(*rt, exl3_sk, 3, qparts, attn_in,
                                                        d_exl3_a_f16, exl3_a_f16_bytes, qouts, B, 1);
                    }
                    if (!did_qkv_quad) {
                        const bool use_i8 = (dl.q_proj.fmt == MuseQuantFormat::FRACTIONAL_Q4) && !use_xmx_bf16 &&
                                            !use_bf16_act && (D % 256) == 0;
                        if (use_i8) {
                            rt->launch(k_act_quant_i8, (uint32_t)B, 1, 1, 256, 1, 1,
                                       attn_in, d_xi8, d_xsc, d_xgsum, B, D);
                        }
                        launch_linear_bf16(dl.q_proj, attn_in, df.d_q, B, -1, "df_q", use_i8);
                        bool did_kv_pair = false;
                        if (B <= 16 &&
                            dl.k_proj.fmt == MuseQuantFormat::EXL3_MUL1 && dl.v_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                            dl.k_proj.exl3_parts.size() == 1 && dl.v_proj.exl3_parts.size() == 1 &&
                            dl.k_proj.exl3_parts[0].bits2 == 10 && dl.v_proj.exl3_parts[0].bits2 == 10) {
                            did_kv_pair = exl3_b10_ha_launch(*rt, exl3_sk, dl.k_proj.exl3_parts[0], &dl.v_proj.exl3_parts[0],
                                                             attn_in, d_exl3_a_f16, exl3_a_f16_bytes,
                                                             df.d_k, df.d_v, B, 1);
                        }
                        if (!did_kv_pair) {
                            launch_linear_bf16(dl.k_proj, attn_in, df.d_k, B, -1, "df_k", use_i8);
                            launch_linear_bf16(dl.v_proj, attn_in, df.d_v, B, -1, "df_v", use_i8);
                        }
                    }
                } else {
                    launch_linear_bf16(dl.qkv_proj, attn_in, df.d_qkv, B, -1, "df_qkv", false);
                    if (use_meta_path) {
                        // Single fused launch: split Q/K/V + Q/K RMSNorm + precomputed-table RoPE (eliminates 3 d2d_2d!)
                        rt->launch(k_df_qkv_norm_rope_split, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                                   df.d_qkv, df.d_q, df.d_k, df.d_v, dl.q_norm, dl.k_norm,
                                   d_df_meta, d_df_rope_inv_freq, B, Hq, Hkv, HD, df.cfg.rms_norm_eps);
                        qk_norm_done = true;
                    } else {
                        const int Q = Hq * HD;
                        const int KV = Hkv * HD;
                        const int QKV = Q + 2 * KV;
                        rt->d2d_2d(df.d_q, (size_t)Q * 2, 0, df.d_qkv, (size_t)QKV * 2, (size_t)Q * 2, (size_t)B);
                        rt->d2d_2d(df.d_k, (size_t)KV * 2, 0,
                                   static_cast<const uint8_t*>(df.d_qkv) + (size_t)Q * 2, (size_t)QKV * 2, (size_t)KV * 2, (size_t)B);
                        rt->d2d_2d(df.d_v, (size_t)KV * 2, 0,
                                   static_cast<const uint8_t*>(df.d_qkv) + (size_t)(Q + KV) * 2, (size_t)QKV * 2, (size_t)KV * 2, (size_t)B);
                    }
                }

                bool did_df_s2_o_fused = false;
                const bool can_df_s2_rot = (k_gqa_splitkv_s2_gate_exl3_rot_sum != nullptr) &&
                                           exl3_sk.quad_enabled && exl3_sk.pair_asum != nullptr &&
                                           B <= 64 &&
                                           dl.o_proj.fmt == MuseQuantFormat::EXL3_MUL1 &&
                                           dl.o_proj.exl3_parts.size() == 1 &&
                                           exl3_quad_kernel(exl3_sk, dl.o_proj.exl3_parts[0].bits2) != nullptr &&
                                           dl.o_proj.exl3_parts[0].K == Hq * HD &&
                                           (dl.o_proj.exl3_parts[0].N / 128) * ((B + 15) / 16) >= 32;
                if (use_meta_path) {
                    if (!qk_norm_done) {
                        rt->launch(k_df_qk_norm_rope_meta, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                                   df.d_q, df.d_k, dl.q_norm, dl.k_norm,
                                   d_df_meta, d_df_rope_inv_freq, B, Hq, Hkv, HD, df.cfg.rms_norm_eps);
                    }
                    rt->launch(k_df_bidir_attn_xmx_meta, (uint32_t)Hkv, (uint32_t)single_df_splits, 1u, 256, 1, 1,
                               df.d_q, ring(dl.k_cache, target_slot), ring(dl.v_cache, target_slot), df.d_k, df.d_v,
                               df.d_skv_m, df.d_skv_l, df.d_skv_o, d_df_meta,
                               B, df.ring_cap, Hq, Hkv, attn_scale, single_df_splits);
                    if (can_df_s2_rot) {
                        ensure_exl3_a_f16((size_t)B * (size_t)(Hq * HD) * sizeof(uint16_t));
                        rt->launch(k_gqa_splitkv_s2_gate_exl3_rot_sum, (uint32_t)B, 1, 1, 256, 1, 1,
                                   df.d_skv_m, df.d_skv_l, df.d_skv_o, df.d_attn_o,
                                   dl.o_proj.exl3_parts[0].suh, d_exl3_a_f16, exl3_sk.pair_asum,
                                   B, Hq, single_df_splits, 0);
                        const Q4Exl3Part* opart = &dl.o_proj.exl3_parts[0];
                        void* oout = df.d_o;
                        did_df_s2_o_fused = exl3_quad_launch(*rt, exl3_sk, 1, &opart, df.d_attn_o,
                                                             d_exl3_a_f16, exl3_a_f16_bytes, &oout, B, 1,
                                                             /*skip_rot=*/true, /*override_n_part=*/1);
                    }
                    if (!did_df_s2_o_fused) {
                        rt->launch(k_gqa_splitkv_s2, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                                   df.d_skv_m, df.d_skv_l, df.d_skv_o, df.d_attn_o, B, Hq, single_df_splits);
                    }
                } else {
                    size_t offset = 0;
                    for (const auto& job : jobs) {
                        const int jB = job.span.rows;
                        const int ctx_end = job.span.position;
                        const int j_anchor = serial ? single_anchor : ctx_end;
                        const int ctx_len = std::min(ctx_end, df.cfg.sliding_window);
                        const int ctx_start = ctx_end - ctx_len;
                        auto q = static_cast<uint16_t*>(df.d_q) + offset * Hq * HD;
                        auto keys = static_cast<uint16_t*>(df.d_k) + offset * Hkv * HD;
                        auto values = static_cast<uint16_t*>(df.d_v) + offset * Hkv * HD;
                        auto attn = static_cast<uint16_t*>(df.d_attn_o) + offset * Hq * HD;
                        offset += jB;
                        rt->launch(k_df_qk_norm_rope, (uint32_t)(Hq + Hkv), (uint32_t)jB, 1, 64, 1, 1,
                                   q, keys, dl.q_norm, dl.k_norm,
                                   jB, Hq, Hkv, HD, j_anchor, (float)df.cfg.rope_theta, df.cfg.rms_norm_eps);

                        const int tot_keys = ctx_len + jB;
                        const int df_splits = (tot_keys >= 4096) ? 32 : ((tot_keys >= 512) ? 16 : 4);
                        if (use_xmx_draft_attn && jB <= 16 && (Hq / Hkv) * ((jB + 7) / 8) <= 16) {
                            rt->launch(k_df_bidir_attn_xmx, (uint32_t)Hkv, (uint32_t)df_splits, 1u, 256, 1, 1,
                                       q, ring(dl.k_cache, job.span.slot), ring(dl.v_cache, job.span.slot), keys, values,
                                       df.d_skv_m, df.d_skv_l, df.d_skv_o,
                                       jB, ctx_len, df.ring_cap, ctx_start, Hq, Hkv, attn_scale, df_splits);
                        } else {
                            rt->launch(k_df_bidir_attn_slm_s1, (uint32_t)Hkv, (uint32_t)df_splits, ceil_div_u32(jB, 4), 256, 1, 1,
                                       q, ring(dl.k_cache, job.span.slot), ring(dl.v_cache, job.span.slot), keys, values,
                                       df.d_skv_m, df.d_skv_l, df.d_skv_o,
                                       jB, ctx_len, df.ring_cap, ctx_start, Hq, Hkv, attn_scale, df_splits);
                        }
                        if (jobs.size() == 1 && can_df_s2_rot) {
                            ensure_exl3_a_f16((size_t)B * (size_t)(Hq * HD) * sizeof(uint16_t));
                            rt->launch(k_gqa_splitkv_s2_gate_exl3_rot_sum, (uint32_t)jB, 1, 1, 256, 1, 1,
                                       df.d_skv_m, df.d_skv_l, df.d_skv_o, attn,
                                       dl.o_proj.exl3_parts[0].suh, d_exl3_a_f16, exl3_sk.pair_asum,
                                       jB, Hq, df_splits, 0);
                            const Q4Exl3Part* opart = &dl.o_proj.exl3_parts[0];
                            void* oout = df.d_o;
                            did_df_s2_o_fused = exl3_quad_launch(*rt, exl3_sk, 1, &opart, attn,
                                                                 d_exl3_a_f16, exl3_a_f16_bytes, &oout, jB, 1,
                                                                 /*skip_rot=*/true, /*override_n_part=*/1);
                        }
                        if (!did_df_s2_o_fused) {
                            rt->launch(k_gqa_splitkv_s2, (uint32_t)Hq, (uint32_t)jB, 1, 16, 1, 1,
                                       df.d_skv_m, df.d_skv_l, df.d_skv_o, attn, jB, Hq, df_splits);
                        }
                    }
                }

                if (!did_df_s2_o_fused) {
                    launch_linear_bf16(dl.o_proj, df.d_attn_o, df.d_o, B, -1, "df_o", false);
                }
                if (df.tp_sharded) tp2_allreduce_inplace(df.d_o, B, D);

                void* attn_res = df.d_o;
                if (dl.attn_conv.present) {
                    convolve(df.d_o, dl.attn_conv.base_kernel, 1);
                    attn_res = df.d_conv_tmp;
                }
                rt->launch(k_add_bf16, ceil_div_u32(B * D, 256), 1, 1, 256, 1, 1, df.d_res, attn_res, B * D);

                // Pre-MLP RMSNorm (standard, centered=0)
                rt->launch(k_centered_rmsnorm, (uint32_t)B, 1, 1, 256, 1, 1,
                           df.d_res, dl.post_attn_ln, df.d_h, B, D, df.cfg.rms_norm_eps, 0);

                void* mlp_in = df.d_h;
                if (dl.mlp_conv.present) {
                    launch_linear_bf16(dl.mlp_conv.kernel_proj, df.d_h, df.d_conv_delta, B, -1, "df_mconv_proj", false);
                    convolve(df.d_h, dl.mlp_conv.base_kernel, 0);
                    mlp_in = df.d_conv_tmp;
                }

                if (dl.fused_mlp_gu) {
                    launch_linear_bf16(dl.mlp_gu, mlp_in, df.d_mlp_g, B, -1, "df_mlp_gu", false);
                    const bool df_down_q4_i8 = !use_xmx_bf16 && !use_bf16_act &&
                                               dl.mlp_down.fmt == MuseQuantFormat::FRACTIONAL_Q4 &&
                                               (I % 256) == 0 && (D % 16) == 0;
                    if (df_down_q4_i8) {
                        rt->launch((k_silu_mul_split_quant_i8_slm && B <= 16 && I <= 20480)
                                       ? k_silu_mul_split_quant_i8_slm : k_silu_mul_split_quant_i8,
                                   (uint32_t)B, 1, 1, 256, 1, 1,
                                   df.d_mlp_g, d_xi8, d_xsc, d_xgsum, B, I);
                        launch_linear_bf16(dl.mlp_down, df.d_mlp_act, df.d_mlp_out, B, -1, "df_mlp_down", true);
                    } else {
                        rt->launch(k_silu_mul_split, ceil_div_u32(I, 2048), (uint32_t)B, 1, 256, 1, 1,
                                   df.d_mlp_g, df.d_mlp_act, B, I);
                        launch_linear_bf16(dl.mlp_down, df.d_mlp_act, df.d_mlp_out, B, -1, "df_mlp_down", false);
                    }
                } else {
                    const bool use_i8 = (dl.mlp_gate.fmt == MuseQuantFormat::FRACTIONAL_Q4) && !use_xmx_bf16 &&
                                        !use_bf16_act && (D % 256) == 0;
                    if (use_i8) {
                        rt->launch(k_act_quant_i8, (uint32_t)B, 1, 1, 256, 1, 1,
                                   mlp_in, d_xi8, d_xsc, d_xgsum, B, D);
                    }
                    bool did_df_gu = false;
                    if (B <= 64 && exl3_sk.quad_enabled &&
                        dl.mlp_gate.fmt == MuseQuantFormat::EXL3_MUL1 && dl.mlp_up.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.mlp_gate.exl3_parts.size() == 1 && dl.mlp_up.exl3_parts.size() == 1) {
                        const Q4Exl3Part* gparts[2] = {&dl.mlp_gate.exl3_parts[0], &dl.mlp_up.exl3_parts[0]};
                        void* gouts[2] = {df.d_mlp_g, df.d_mlp_u};
                        ensure_exl3_a_f16(2ULL * (size_t)B * (size_t)D * sizeof(uint16_t));
                        did_df_gu = exl3_quad_launch(*rt, exl3_sk, 2, gparts, mlp_in,
                                                     d_exl3_a_f16, exl3_a_f16_bytes, gouts, B, 1);
                    }
                    if (!did_df_gu && B <= 16 &&
                        dl.mlp_gate.fmt == MuseQuantFormat::EXL3_MUL1 && dl.mlp_up.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.mlp_gate.exl3_parts.size() == 1 && dl.mlp_up.exl3_parts.size() == 1 &&
                        dl.mlp_gate.exl3_parts[0].bits2 == 10 && dl.mlp_up.exl3_parts[0].bits2 == 10) {
                        did_df_gu = exl3_b10_ha_launch(*rt, exl3_sk, dl.mlp_gate.exl3_parts[0], &dl.mlp_up.exl3_parts[0],
                                                       mlp_in, d_exl3_a_f16, exl3_a_f16_bytes, df.d_mlp_g, df.d_mlp_u, B, 1);
                    }
                    if (!did_df_gu) {
                        launch_linear_bf16(dl.mlp_gate, mlp_in, df.d_mlp_g, B, -1, "df_mlp_g", use_i8);
                        launch_linear_bf16(dl.mlp_up,   mlp_in, df.d_mlp_u, B, -1, "df_mlp_u", use_i8);
                    }
                    bool did_df_down = false;
                    if (B <= 64 && exl3_sk.quad_enabled &&
                        dl.mlp_down.fmt == MuseQuantFormat::EXL3_MUL1 &&
                        dl.mlp_down.exl3_parts.size() == 1) {
                        ensure_exl3_a_f16((size_t)B * (size_t)I * sizeof(uint16_t));
                        did_df_down = exl3_quad_silu_down_launch(*rt, exl3_sk, dl.mlp_down.exl3_parts[0],
                                                                 df.d_mlp_g, df.d_mlp_u,
                                                                 d_exl3_a_f16, exl3_a_f16_bytes, df.d_mlp_out, B, 1);
                    }
                    if (!did_df_down) {
                        rt->launch(k_silu_mul, ceil_div_u32(B * I, 2048), 1, 1, 256, 1, 1,
                                   df.d_mlp_g, df.d_mlp_u, df.d_mlp_act, B * I);
                        launch_linear_bf16(dl.mlp_down, df.d_mlp_act, df.d_mlp_out, B, -1, "df_mlp_down", false);
                    }
                }
                if (df.tp_sharded) tp2_allreduce_inplace(df.d_mlp_out, B, D);

                void* mlp_res = df.d_mlp_out;
                if (dl.mlp_conv.present) {
                    convolve(df.d_mlp_out, dl.mlp_conv.base_kernel, 1);
                    mlp_res = df.d_conv_tmp;
                }
                rt->launch(k_add_bf16, ceil_div_u32(B * D, 256), 1, 1, 256, 1, 1, df.d_res, mlp_res, B * D);
            }

            // 3. Final draft norm -> mask rows [1 .. k] -> draft LM head (W4 full-vocab or target shard) + selector hidden_projection
            rt->launch(k_centered_rmsnorm, (uint32_t)B, 1, 1, 256, 1, 1,
                       df.d_res, df.final_norm, df.d_h, B, D, df.cfg.rms_norm_eps, 0);
            void* h_mask = static_cast<uint8_t*>(df.d_h) + (size_t)D * sizeof(uint16_t);

            if (jobs.size() > 1) {
                // Reuse dead projection output as a contiguous matrix of only the mask rows.
                size_t src = 0, dst = 0;
                for (const auto& job : jobs) {
                    size_t elements = size_t(job.span.rows - 1) * D;
                    rt->d2d(static_cast<uint16_t*>(df.d_o) + dst,
                            static_cast<uint16_t*>(df.d_h) + src + D, elements * sizeof(uint16_t));
                    dst += elements;
                    src += elements + D;
                }
                h_mask = df.d_o;
            }

            if (use_l2_head) {
                df.l2_head.enqueue_top16(*rt, h_mask, k);
            } else if (use_w4_head) {
                df.w4_head.enqueue_top64(*rt, k_top64_merge_pairs, h_mask, k,
                                         d_top64_ids, d_top64_vals, umult, ucap);
                rt->d2h(h_top64_ids,  d_top64_ids,  (size_t)k * 64ULL * sizeof(int32_t));
                rt->d2h(h_top64_vals, d_top64_vals, (size_t)k * 64ULL * sizeof(float));
            } else {
                launch_lm_head_top64_f32(h_mask, k, umult, ucap);
                rt->d2h(h_top64_ids,  d_top64_ids,  (size_t)k * 64ULL * sizeof(int32_t));
                rt->d2h(h_top64_vals, d_top64_vals, (size_t)k * 64ULL * sizeof(float));
            }

            if (opt.tp_rank == 0) {
                launch_linear_bf16(df.sel_hidden_proj, h_mask, df.d_sel_h, k, -1, "df_sel_hproj", false);
                rt->d2h(df.h_sel_h, df.d_sel_h, (size_t)k * (size_t)rank * sizeof(uint16_t));
            }
        };

        if (can_df_graph) {
            ensure_scratch(B);
            if (!use_l2_head && k > head_cap) {
                rt->sync();
                imm_dirty = false;
                alloc_last_stage_head_scratch(k);
            }
            if (exl3_ready) {
                const int max_k = std::max({D, inter_local, hq_local * cfg.head_dim, n_taps * D, I, Hq * HD});
                ensure_exl3_a_f16(4ULL * (size_t)std::max(B, kMaxVerify) * (size_t)max_k * sizeof(uint16_t));
            }
            if (imm_dirty) {
                rt->sync();
                imm_dirty = false;
            }
            const uint64_t head_mode = use_l2_head ? 1ULL : (use_w4_head ? 2ULL : 0ULL);
            const uint64_t gkey = (uint64_t(target_slot) << 20) | (uint64_t(k) << 10) | (uint64_t(single_df_splits) << 2) | head_mode;
            auto it = df_propose_graphs.find(gkey);
            ze_command_list_handle_t cl = nullptr;
            if (it != df_propose_graphs.end()) {
                cl = it->second;
                if (use_l2_head) ++df.l2_head.calls;
                if (use_w4_head) ++df.w4_head.calls;
            } else {
                const uint64_t saved_ar_seq = tp_ar_seq;
                cl = rt->begin_record();
                try {
                    enqueue_propose_body(/*use_meta_path=*/true);
                    rt->end_record(cl);
                } catch (...) {
                    rt->abort_record();
                    rt->destroy_recorded(cl);
                    tp_ar_seq = saved_ar_seq;
                    throw;
                }
                tp_ar_seq = saved_ar_seq;
                df_propose_graphs.emplace(gkey, cl);
            }
            rt->execute_recorded(cl);
            post_meta_seq = 0; // execute_recorded syncs the in-order replay queue
            if (df.tp_sharded && opt.tp_peer && opt.tp_peer->p2p) {
                tp_ar_seq += 2ULL * (uint64_t)df.layers.size();
            }
        } else {
            drain_post_async();
            enqueue_propose_body(/*use_meta_path=*/can_df_meta);
            rt->sync();
            imm_dirty = false;
        }
        if (ts_active) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
            rt->ts_dump("muse_dflash_propose", ms);
        }

        out_unary_shards.resize((size_t)k);
        if (use_l2_head) {
            const int cnt = MuseDFlashL2Head::kTopKOut;
            for (int e = 0; e < k; ++e) {
                auto& row = out_unary_shards[(size_t)e];
                row.count = cnt;
                for (int i = 0; i < cnt; ++i) {
                    row.idx[i] = df.l2_head.h_out_vocab[(size_t)e * (size_t)cnt + (size_t)i];
                    row.val[i] = df.l2_head.h_out_val[(size_t)e * (size_t)cnt + (size_t)i];
                }
                row.tail_bound = (cnt > 0) ? row.val[cnt - 1] : -1e38f;
            }
        } else {
            const int cnt = std::min(64, v_local);
            for (int e = 0; e < k; ++e) {
                auto& row = out_unary_shards[(size_t)e];
                row.count = cnt;
                for (int i = 0; i < cnt; ++i) {
                    row.idx[i] = h_top64_ids[(size_t)e * 64ULL + (size_t)i] + v_off;
                    row.val[i] = h_top64_vals[(size_t)e * 64ULL + (size_t)i];
                }
                row.tail_bound = (cnt > 0) ? row.val[cnt - 1] : -1e38f;
            }
        }
        if (opt.tp_rank == 0) {
            out_sel_h.assign(df.h_sel_h, df.h_sel_h + (size_t)k * (size_t)rank);
        }

        // MUSE_TP2_BATCH: batched proposals under TP=2. Both ranks produced per-rank
        // top-64 unary shards above (vocab-split lm_head). Rank 1 publishes its shard
        // (+ selector hidden rows when present) into the peer's host slab and waits;
        // rank 0 merges the shards (merge_tp2_topk_row -> full-vocab rows, identical
        // to the serial pipeline's dflash_propose merge) and runs the exact
        // candidate-selector walk per job chunk, writing drafts into the shared jobs.
        //
        // Gated on !serial: this in-shard merge only applies to genuine BATCHED
        // jobs (propose_batch passes real Proposal jobs with valid drafts). The single-slot
        // pipeline path (MuseGlimmerPipeline::dflash_propose) calls the shard with empty
        // jobs, which become the synthetic {&single,1} job whose drafts/ids/probs are null
        // — that path merges the per-rank shards itself (merge_tp2_topk_row over u0/u1) and
        // runs dflash_finish_selector externally, so it must NOT enter this block (entering
        // it dereferenced the null single.drafts and double-merged). serial == jobs.empty()
        // captured before the synthetic job is injected, so it cleanly separates the two.
        if (opt.tp_size > 1 && !serial && opt.tp_peer != nullptr) {
            const size_t shard_b = out_unary_shards.size() * sizeof(MuseGlimmerTopKRow);
            if (shard_b > 2 * tp_slot_bytes)
                throw std::runtime_error("MuseDFlash TP batch: shard exceeds peer staging slab");
            if (opt.tp_rank == 1) {
                // Publish rank 1's top-64 unary shard into rank 0's host slab, then wait for
                // rank 0 to finish reading (sel_hidden_proj is rank-0 only).
                // Host slabs are allocated unconditionally (init_tp2_buffers), so this exchange
                // works under both P2P and non-P2P paths.
                if (opt.tp_peer->rank_host[0] == nullptr) {
                    throw std::runtime_error("MuseDFlash TP batch: peer rank_host slab missing");
                }
                std::memcpy(opt.tp_peer->rank_host[0], out_unary_shards.data(), shard_b);
                std::atomic_thread_fence(std::memory_order_release);
                opt.tp_peer->host_barrier(2);
                opt.tp_peer->host_barrier(2);
            } else {
                // Rank 0: wait for rank 1's publish and merge the shards into
                // out_unary_shards. The candidate-selector walk itself is left to
                // the caller (propose_batch) so job.sampler advances exactly once
                // per chunk; running it here too would double-advance the RNG.
                opt.tp_peer->host_barrier(2);
                std::vector<MuseGlimmerTopKRow> peer_shard(out_unary_shards.size());
                if (opt.tp_peer->rank_host[0] == nullptr) {
                    throw std::runtime_error("MuseDFlash TP batch: own rank_host slab missing");
                }
                std::memcpy(peer_shard.data(), opt.tp_peer->rank_host[0], shard_b);
                std::vector<MuseGlimmerTopKRow> merged(out_unary_shards.size());
                for (size_t e = 0; e < out_unary_shards.size(); ++e)
                    merged[e] = merge_tp2_topk_row(out_unary_shards[e], peer_shard[e]);
                out_unary_shards = std::move(merged);
                // Rank 0's own sel_h rows are the selector input (rank 1 never computes
                // them — sel_hidden_proj is rank-0 only).
                out_sel_h.assign(df.h_sel_h, df.h_sel_h + (size_t)k * (size_t)rank);
                // Release rank 1 (it may reuse the slab for the next proposal round).
                opt.tp_peer->host_barrier(2);
            }
        }
    }

    // Exact CandidateSelector lattice scoring + path walk (matches sglang_dflash.py lines 2019-2172 bit-for-bit!).
    // XE_MUSE_ADAPTIVE_K: out_conf (optional) receives top_prob_t1 of each step's scored row — the
    // drafter's own confidence in that step (one entry per draft). Null = disabled (zero cost).
    int dflash_finish_selector(int anchor_tok, int k,
                               std::span<const MuseGlimmerTopKRow> merged_unary,
                               std::span<const uint16_t> sel_h_bf16,
                               std::vector<int32_t>& out_drafts,
                               const SamplingParams* sp, Sampler* sampler,
                               std::vector<std::vector<int>>* out_q_ids,
                               std::vector<std::vector<float>>* out_q_probs,
                               std::vector<float>* out_conf = nullptr) {
        const int top_k = std::min(df.cfg.selector_top_k, 64);
        const int rank = df.cfg.selector_rank;
        const int V = df.cfg.vocab_size;

        // Extract top_k sorted candidates per slot [k, top_k]
        std::vector<int> cand_id((size_t)k * (size_t)top_k, 0);
        std::vector<float> unary((size_t)k * (size_t)top_k, -1e30f);
        std::vector<std::pair<float, int>> tmp;
        tmp.reserve(MuseGlimmerTopKRow::kMaxCand);
        for (int e = 0; e < k; ++e) {
            const auto& row = merged_unary[(size_t)e];
            tmp.clear();
            for (int i = 0; i < row.count; ++i) tmp.emplace_back(row.val[i], row.idx[i]);
            const int take = std::min(top_k, (int)tmp.size());
            std::partial_sort(tmp.begin(), tmp.begin() + take, tmp.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            for (int c = 0; c < take; ++c) {
                unary[(size_t)e * (size_t)top_k + (size_t)c] = tmp[(size_t)c].first;
                cand_id[(size_t)e * (size_t)top_k + (size_t)c] = tmp[(size_t)c].second;
            }
        }

        const bool greedy = (sp == nullptr) || (sampler == nullptr) || !sp->needs_cpu_selection();
        out_drafts.clear();
        out_drafts.reserve((size_t)k);
        if (out_q_ids) { out_q_ids->clear(); out_q_ids->reserve((size_t)k); }
        if (out_q_probs) { out_q_probs->clear(); out_q_probs->reserve((size_t)k); }
        if (out_conf) { out_conf->clear(); out_conf->reserve((size_t)k); }

        std::vector<float> ph((size_t)rank);
        std::vector<float> row_scores((size_t)top_k);
        std::vector<float> row_probs((size_t)top_k);

        int prev_tok = anchor_tok;
        for (int e = 0; e < k; ++e) {
            // Compute only the realized predecessor row: ph[r] = pred_cb[prev_tok, r] * sel_h[e, r]
            const uint16_t* hrow = sel_h_bf16.data() + (size_t)e * (size_t)rank;
            if (prev_tok >= 0 && prev_tok < V) {
                const uint16_t* prow = df.pred_cb_host.data() + (size_t)prev_tok * (size_t)rank;
                for (int r = 0; r < rank; ++r) {
                    ph[(size_t)r] = mg_bf2f_cpu(prow[r]) * mg_bf2f_cpu(hrow[r]);
                }
            } else {
                std::fill(ph.begin(), ph.end(), 0.0f);
            }

            // Score all top_k successors for this slot: score[c] = unary[e, c] + dot(ph, succ_cb[cand_id[e, c]])
            for (int c = 0; c < top_k; ++c) {
                const int cid = cand_id[(size_t)e * (size_t)top_k + (size_t)c];
                float dot = 0.0f;
                if (cid >= 0 && cid < V) {
                    const uint16_t* srow = df.succ_cb_host.data() + (size_t)cid * (size_t)rank;
                    for (int r = 0; r < rank; ++r) {
                        dot += ph[(size_t)r] * mg_bf2f_cpu(srow[r]);
                    }
                }
                row_scores[(size_t)c] = unary[(size_t)e * (size_t)top_k + (size_t)c] + dot;
            }

            // XE_MUSE_ADAPTIVE_K: the drafter's own confidence in this step = T=1 softmax
            // probability of the best-scored candidate. History-only (a function of drafts
            // 0..e-1), so it is safe to feed the exact adaptive-K stopping rule.
            if (out_conf) out_conf->push_back(top_prob_t1(row_scores.data(), top_k));

            int chosen = 0;
            if (greedy) {
                float best = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < top_k; ++c) {
                    if (row_scores[(size_t)c] > best) {
                        best = row_scores[(size_t)c];
                        chosen = c;
                    }
                }
            } else {
                chosen = sampler->sample_small_logits(row_scores.data(), top_k, sp->temperature, row_probs.data());
            }

            const int tok = cand_id[(size_t)e * (size_t)top_k + (size_t)chosen];
            out_drafts.push_back(tok);
            if (out_q_ids) {
                out_q_ids->emplace_back(cand_id.begin() + (size_t)e * (size_t)top_k,
                                        cand_id.begin() + (size_t)(e + 1) * (size_t)top_k);
            }
            if (out_q_probs) {
                if (greedy) {
                    std::vector<float> oh((size_t)top_k, 0.0f);
                    oh[(size_t)chosen] = 1.0f;
                    out_q_probs->push_back(std::move(oh));
                } else {
                    out_q_probs->push_back(row_probs);
                }
            }
            prev_tok = tok;
        }
        df.calls_total += 1;
        df.proposed_total += (uint64_t)out_drafts.size();
        return (int)out_drafts.size();
    }

    // Best-first DFlash-2 candidate tree builder over the unary + bigram selector lattice.
    int dflash_finish_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                           std::span<const MuseGlimmerTopKRow> merged_unary,
                           std::span<const uint16_t> sel_h_bf16,
                           const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                           uint64_t seed_key, MuseTreePlan& out_plan,
                           float tree_slope = 0.0f) {
        const bool stoch = sp.needs_cpu_selection() && sp.temperature > 0.0f;
        const int want_k = stoch
                               ? std::max(df.cfg.selector_top_k, (sp.top_k > 0 ? std::min(sp.top_k, 64) : 64))
                               : df.cfg.selector_top_k;
        const int top_k = std::min(want_k, 64);
        const int rank = df.cfg.selector_rank;
        const int V = df.cfg.vocab_size;

        std::vector<int> cand_id((size_t)k_depth * (size_t)top_k, 0);
        std::vector<float> unary((size_t)k_depth * (size_t)top_k, -1e30f);
        std::vector<std::pair<float, int>> tmp;
        tmp.reserve(MuseGlimmerTopKRow::kMaxCand);
        for (int e = 0; e < k_depth; ++e) {
            const auto& row = merged_unary[(size_t)e];
            tmp.clear();
            for (int i = 0; i < row.count; ++i) tmp.emplace_back(row.val[i], row.idx[i]);
            const int take = std::min(top_k, (int)tmp.size());
            std::partial_sort(tmp.begin(), tmp.begin() + take, tmp.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            for (int c = 0; c < take; ++c) {
                unary[(size_t)e * (size_t)top_k + (size_t)c] = tmp[(size_t)c].first;
                cand_id[(size_t)e * (size_t)top_k + (size_t)c] = tmp[(size_t)c].second;
            }
        }

        muse_build_dflash_tree(anchor_tok, anchor_pos, k_depth, tree_width,
                               cand_id.data(), unary.data(), top_k,
                               sel_h_bf16.data(),
                               df.pred_cb_host.data(), df.succ_cb_host.data(),
                               rank, V, sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
        df.calls_total += 1;
        df.proposed_total += (uint64_t)std::max(0, out_plan.num_nodes - 1);
        return out_plan.num_nodes;
    }
};

// ============================================================================================================
// MuseGlimmerModel public methods
// ============================================================================================================

MuseGlimmerModel::MuseGlimmerModel(const std::string& model_dir, const MuseGlimmerOptions& opt)
    : owned_rt_(std::make_unique<L0Runtime>(opt.device)) {
    rt_ = owned_rt_.get();
    opt_ = opt;
    bool is_xefitq = false;
    bool is_xefitq_v4p1 = false;
    cfg_ = load_muse_config_with_xefitq(model_dir, is_xefitq, is_xefitq_v4p1);
    lb_ = std::max(0, opt_.layer_begin);
    le_ = (opt_.layer_end < 0) ? cfg_.num_hidden_layers : std::min(opt_.layer_end, cfg_.num_hidden_layers);
    if (lb_ > le_) throw std::runtime_error("MuseGlimmer: invalid layer range");

    impl_ = std::make_unique<Impl>();
    auto& d = *impl_;
    d.rt = rt_;
    d.cfg = cfg_;
    d.opt = opt_;
    d.model_dir = model_dir;
    if (is_xefitq) {
        d.xefitq = std::make_unique<MuseXeFitqState>();
        d.xefitq->is_v4p1 = is_xefitq_v4p1;
        d.xefitq->env = read_xefitq_v4_env_flags();
        d.xefitq->policy = resolve_muse_xefitq_policy();
    }
    d.slots = opt_.batch_slots;
    // MUSE_TP2_BATCH: batching runs on 1 GPU or TP2 (both ranks hold the full layer
    // stack with per-rank KV/vocab shards; the pipeline facade drives both ranks).
    if (d.slots < 1 || d.slots > Impl::kMaxBatchSlots ||
        (d.slots > 1 && ((opt_.tp_size != 1 && opt_.tp_size != 2) || opt_.layer_begin != 0 || le_ != cfg_.num_hidden_layers)))
        throw std::invalid_argument("batching requires a full GPU model (1x GPU or TP=2) and 2..32 slots");
    d.positions.assign((size_t)d.slots, 0);
    d.df_positions.assign((size_t)d.slots, 0);
    d.lb = lb_;
    d.le = le_;
    d.use_xmx_bf16 = env_flag_on("XE_MG_XMX_BF16");
    d.xmx_verify   = env_flag_on("XE_MG_XMX_VERIFY");
    d.use_bf16_act    = env_flag_on("XE_MG_BF16_ACT");
    d.tp_bf16_prefill = env_flag_on("XE_MG_TP_BF16_PREFILL");
    d.use_graph       = !env_flag_on("XE_MUSE_NO_GRAPH");
    d.use_tp_fuse     = !env_flag_on("XE_MUSE_NO_TP_FUSE");
    d.use_tp_wire_i8  = env_flag_on("XE_MUSE_TP_WIRE_I8");
    d.use_df_tp       = false;

    if (opt_.tp_size != 1 && opt_.tp_size != 2) {
        throw std::runtime_error("MuseGlimmer: tp_size must be 1 or 2");
    }
    if ((cfg_.num_attention_heads % opt_.tp_size) != 0 ||
        (cfg_.num_key_value_heads % opt_.tp_size) != 0 ||
        (cfg_.intermediate_size % opt_.tp_size) != 0) {
        throw std::runtime_error("MuseGlimmer: model dims not divisible by tp_size=" + std::to_string(opt_.tp_size));
    }
    d.hq_local = cfg_.num_attention_heads / opt_.tp_size;
    d.hkv_local = cfg_.num_key_value_heads / opt_.tp_size;
    d.inter_local = cfg_.intermediate_size / opt_.tp_size;
    if (opt_.tp_size == 1) {
        d.v_off = 0;
        d.v_local = cfg_.vocab_size;
    } else {
        const int half_v = (is_xefitq || cfg_.quant_format == MuseQuantFormat::EXL3_MUL1)
                               ? (((cfg_.vocab_size / 2 + 127) / 128) * 128)
                               : ((cfg_.vocab_size + 1) / 2);
        d.v_off = (opt_.tp_rank == 0) ? 0 : half_v;
        d.v_local = (opt_.tp_rank == 0) ? half_v : (cfg_.vocab_size - half_v);
    }
    // SWA ring_cap = sliding_window + prefill_chunk_cap guarantees:
    //   1) Chunked prefill of up to prefill_chunk_cap rows never overwrites keys needed by early rows of the chunk.
    //   2) Speculative verify (M <= 32) never overwrites live SWA keys -> O(1) zero-copy bit-exact rollback!
    const bool full_1slot = (d.slots == 1 && lb_ == 0 && le_ == cfg_.num_hidden_layers);
    const bool roomy_tp_batch = (opt_.tp_size >= 2 && lb_ == 0 && le_ == cfg_.num_hidden_layers &&
                                 rt_->total_vram_bytes_ >= (28ULL << 30) && d.slots <= 8);
    d.prefill_chunk_cap = (rt_->total_vram_bytes_ >= (24ULL << 30) && (full_1slot || roomy_tp_batch)) ? 8192
                        : ((rt_->total_vram_bytes_ >= (20ULL << 30)) ? 4096 : 2048);
    if (d.slots > 16) d.prefill_chunk_cap = std::min(d.prefill_chunk_cap, 1024);
    else if (d.slots > 4 && !roomy_tp_batch) {
        d.prefill_chunk_cap = std::min(d.prefill_chunk_cap, (rt_->total_vram_bytes_ >= (28ULL << 30)) ? 4096 : 2048);
    }
    if (const char* ec = std::getenv("XE_MG_PREFILL_CHUNK")) {
        const int v = std::atoi(ec);
        if (v >= 64 && v <= kMaxPrefill) d.prefill_chunk_cap = v;
    }
    d.swa_ring_cap = (cfg_.sliding_window + std::max(32, d.prefill_chunk_cap) + 15) & ~15;

    d.load_kernels();
    d.load_target_weights(model_dir);
    if (!opt_.dflash_dir.empty()) {
        d.load_dflash_assistant(opt_.dflash_dir);
    }
    if (le_ == cfg_.num_hidden_layers) {
        d.alloc_last_stage_head_scratch();
    }
    d.init_tp2_buffers();
    d.init_tok_ring();
    d.ensure_scratch(std::max(kMaxVerify, std::min(256, d.prefill_chunk_cap)));
    d.init_meta_and_compact_tables();
}

MuseGlimmerModel::MuseGlimmerModel(L0Runtime& rt, const std::string& model_dir, const MuseGlimmerOptions& opt)
    : rt_(&rt), opt_(opt) {
    bool is_xefitq = false;
    bool is_xefitq_v4p1 = false;
    cfg_ = load_muse_config_with_xefitq(model_dir, is_xefitq, is_xefitq_v4p1);
    lb_ = std::max(0, opt_.layer_begin);
    le_ = (opt_.layer_end < 0) ? cfg_.num_hidden_layers : std::min(opt_.layer_end, cfg_.num_hidden_layers);
    if (lb_ > le_) throw std::runtime_error("MuseGlimmer: invalid layer range");

    impl_ = std::make_unique<Impl>();
    auto& d = *impl_;
    d.rt = rt_;
    d.cfg = cfg_;
    d.opt = opt_;
    d.model_dir = model_dir;
    if (is_xefitq) {
        d.xefitq = std::make_unique<MuseXeFitqState>();
        d.xefitq->is_v4p1 = is_xefitq_v4p1;
        d.xefitq->env = read_xefitq_v4_env_flags();
        d.xefitq->policy = resolve_muse_xefitq_policy();
    }
    d.slots = opt_.batch_slots;
    // MUSE_TP2_BATCH: batching runs on 1 GPU or TP2 (both ranks hold the full layer
    // stack with per-rank KV/vocab shards; the pipeline facade drives both ranks).
    if (d.slots < 1 || d.slots > Impl::kMaxBatchSlots ||
        (d.slots > 1 && ((opt_.tp_size != 1 && opt_.tp_size != 2) || opt_.layer_begin != 0 || le_ != cfg_.num_hidden_layers)))
        throw std::invalid_argument("batching requires a full GPU model (1x GPU or TP=2) and 2..32 slots");
    d.positions.assign((size_t)d.slots, 0);
    d.df_positions.assign((size_t)d.slots, 0);
    d.lb = lb_;
    d.le = le_;
    d.use_xmx_bf16 = env_flag_on("XE_MG_XMX_BF16");
    d.xmx_verify   = env_flag_on("XE_MG_XMX_VERIFY");
    d.use_bf16_act    = env_flag_on("XE_MG_BF16_ACT");
    d.tp_bf16_prefill = env_flag_on("XE_MG_TP_BF16_PREFILL");
    d.use_graph       = !env_flag_on("XE_MUSE_NO_GRAPH");
    d.use_tp_fuse     = !env_flag_on("XE_MUSE_NO_TP_FUSE");
    d.use_tp_wire_i8  = env_flag_on("XE_MUSE_TP_WIRE_I8");
    d.use_df_tp       = false;

    if (opt_.tp_size != 1 && opt_.tp_size != 2) {
        throw std::runtime_error("MuseGlimmer: tp_size must be 1 or 2");
    }
    if ((cfg_.num_attention_heads % opt_.tp_size) != 0 ||
        (cfg_.num_key_value_heads % opt_.tp_size) != 0 ||
        (cfg_.intermediate_size % opt_.tp_size) != 0) {
        throw std::runtime_error("MuseGlimmer: model dims not divisible by tp_size=" + std::to_string(opt_.tp_size));
    }
    d.hq_local = cfg_.num_attention_heads / opt_.tp_size;
    d.hkv_local = cfg_.num_key_value_heads / opt_.tp_size;
    d.inter_local = cfg_.intermediate_size / opt_.tp_size;
    if (opt_.tp_size == 1) {
        d.v_off = 0;
        d.v_local = cfg_.vocab_size;
    } else {
        const int half_v = (is_xefitq || cfg_.quant_format == MuseQuantFormat::EXL3_MUL1)
                               ? (((cfg_.vocab_size / 2 + 127) / 128) * 128)
                               : ((cfg_.vocab_size + 1) / 2);
        d.v_off = (opt_.tp_rank == 0) ? 0 : half_v;
        d.v_local = (opt_.tp_rank == 0) ? half_v : (cfg_.vocab_size - half_v);
    }
    const bool full_1slot = (d.slots == 1 && lb_ == 0 && le_ == cfg_.num_hidden_layers);
    const bool roomy_tp_batch = (opt_.tp_size >= 2 && lb_ == 0 && le_ == cfg_.num_hidden_layers &&
                                 rt_->total_vram_bytes_ >= (28ULL << 30) && d.slots <= 8);
    d.prefill_chunk_cap = (rt_->total_vram_bytes_ >= (24ULL << 30) && (full_1slot || roomy_tp_batch)) ? 8192
                        : ((rt_->total_vram_bytes_ >= (20ULL << 30)) ? 4096 : 2048);
    if (d.slots > 16) d.prefill_chunk_cap = std::min(d.prefill_chunk_cap, 1024);
    else if (d.slots > 4 && !roomy_tp_batch) {
        d.prefill_chunk_cap = std::min(d.prefill_chunk_cap, (rt_->total_vram_bytes_ >= (28ULL << 30)) ? 4096 : 2048);
    }
    if (const char* ec = std::getenv("XE_MG_PREFILL_CHUNK")) {
        const int v = std::atoi(ec);
        if (v >= 64 && v <= kMaxPrefill) d.prefill_chunk_cap = v;
    }
    d.swa_ring_cap = (cfg_.sliding_window + std::max(32, d.prefill_chunk_cap) + 15) & ~15;

    d.load_kernels();
    d.load_target_weights(model_dir);
    if (!opt_.dflash_dir.empty()) {
        d.load_dflash_assistant(opt_.dflash_dir);
    }
    if (le_ == cfg_.num_hidden_layers) {
        d.alloc_last_stage_head_scratch();
    }
    d.init_tp2_buffers();
    d.init_tok_ring();
    d.ensure_scratch(std::max(kMaxVerify, std::min(256, d.prefill_chunk_cap)));
    d.init_meta_and_compact_tables();
}

MuseGlimmerModel::~MuseGlimmerModel() {
    if (rt_) rt_->sync();
    if (impl_) {
        impl_->destroy_extra_buffers();
        impl_->destroy_tok_ring();
    }
}

int MuseGlimmerModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                              bool all_logits, bool skip_logits,
                              const MuseGlimmerVisionContext* vision) {
    return forward_stage(tokens, start_pos, nullptr, logits, all_logits, skip_logits, nullptr, vision);
}

void MuseGlimmerModel::layout(std::vector<Span> spans) {
    if (impl_->slots == 1 || !impl_->pending.empty() || spans.empty())
        throw std::logic_error("invalid batch layout transition");
    impl_->last.clear();
    impl_->pending = std::move(spans);
}

int MuseGlimmerModel::chunk_limit() const { return impl_->prefill_chunk_cap; }

int MuseGlimmerModel::settle_prefill_chunk() { return impl_->settle_prefill_chunk(); }

bool MuseGlimmerModel::kv_zc_enabled() const { return impl_->zc != nullptr; }

void MuseGlimmerModel::zc_prepare_slot_write(int slot, int start_pos, int end_pos) {
    if (impl_->zc) impl_->zc->prepare_slot_write(slot, start_pos, end_pos);
}

void MuseGlimmerModel::zc_release_slot(int slot) {
    if (impl_->zc) impl_->zc->release_slot(slot);
}

uint64_t MuseGlimmerModel::zc_cache_bytes() const {
    return impl_->zc ? impl_->zc->swa_snap_bytes.load(std::memory_order_relaxed) : 0;
}

void MuseGlimmerModel::zc_log_stats(const char* tag) const {
    if (!impl_->zc || !impl_->zc->table) return;
    const auto s = impl_->zc->table->stats();
    const double ratio = s.live_vram_bytes > 0
                             ? static_cast<double>(s.private_equiv_bytes) / static_cast<double>(s.live_vram_bytes)
                             : 1.0;
    std::fprintf(stderr,
                 "[Muse-ZC %s] live=%.2f MiB pool=%.2f MiB priv_equiv=%.2f MiB (%.2fx) saved=%.2f MiB | "
                 "zc_attach=%llu blks (%llu calls) | cow=%llu (%.2f MiB) | cached=%zu evict=%llu swa_snaps=%zu (%.1f MiB host)\n",
                 tag ? tag : "stats", s.live_vram_bytes / 1048576.0, s.pool_vram_bytes / 1048576.0,
                 s.private_equiv_bytes / 1048576.0, ratio, s.bytes_saved / 1048576.0,
                 (unsigned long long)s.zc_attach_blocks, (unsigned long long)s.zc_attach_calls,
                 (unsigned long long)s.cow_detaches, s.cow_bytes_copied / 1048576.0,
                 s.cached_entries, (unsigned long long)s.evictions,
                 impl_->zc->swa_snaps.size(), impl_->zc->swa_snap_bytes.load(std::memory_order_relaxed) / 1048576.0);
}

void MuseGlimmerModel::zc_publish_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int full_end_tokens) {
    auto& d = *impl_;
    if (!d.zc || !d.zc->table) return;
    constexpr int kBlk = (int)Impl::MuseZcKvState::kBlockTokens;
    const int full_end = (full_end_tokens / kBlk) * kBlk;
    if (full_end < kBlk || (size_t)full_end > prompt_tokens.size() || full_end > d.positions.at(slot)) return;
    const int end_pos = d.positions[(size_t)slot];
    if (end_pos - full_end > d.prefill_chunk_cap) return;

    auto& zc = *d.zc;
    const auto ctx = zc.key_ctx();
    (void)zc.table->publish_prefix_blocks(slot, ctx, prompt_tokens.data(), (size_t)full_end);

    uint64_t chain = core::paged_kv_seed_hash(ctx.split_len);
    const size_t full_blocks = (size_t)(full_end / kBlk);
    for (size_t b = 0; b < full_blocks; ++b) {
        chain = core::paged_kv_extend_hash(chain, prompt_tokens.data() + b * kBlk, kBlk);
    }
    const core::PagedKvKey snap_key{chain, static_cast<uint32_t>(full_blocks - 1),
                                    ctx.kv_layout_wire, ctx.model_identity_hash, ctx.state_dtype};
    if (auto it = zc.swa_snaps.find(snap_key); it != zc.swa_snaps.end()) {
        zc.swa_lru.splice(zc.swa_lru.end(), zc.swa_lru, it->second.lru_it);
        return;
    }
    while (zc.swa_snaps.size() >= zc.max_swa_snaps && !zc.swa_lru.empty()) {
        const auto old_k = zc.swa_lru.front();
        zc.swa_lru.pop_front();
        if (auto oit = zc.swa_snaps.find(old_k); oit != zc.swa_snaps.end()) {
            zc.swa_snap_bytes.fetch_sub(oit->second.bytes(), std::memory_order_relaxed);
            zc.swa_snaps.erase(oit);
        }
    }

    const size_t swa_row_b = (size_t)d.hkv_local * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const int swa_valid = std::min(full_end, cfg_.sliding_window);
    const int swa_start = full_end - swa_valid;
    Impl::MuseZcKvState::SwaSnap snap;
    snap.full_end = full_end;
    snap.valid_rows = swa_valid;
    xe2::muse_capture_swa(*rt_, d.layers, snap.layers, slot, swa_start, swa_valid, swa_row_b);
    const uint64_t snap_bytes = snap.bytes();
    zc.swa_lru.push_back(snap_key);
    snap.lru_it = std::prev(zc.swa_lru.end());
    zc.swa_snaps.emplace(snap_key, std::move(snap));
    zc.swa_snap_bytes.fetch_add(snap_bytes, std::memory_order_relaxed);
    zc_log_stats("publish");
}

size_t MuseGlimmerModel::zc_try_attach_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int /*sys_prefix_tokens*/) {
    auto& d = *impl_;
    if (!d.zc || !d.zc->table || prompt_tokens.size() <= Impl::MuseZcKvState::kBlockTokens) return 0;
    constexpr size_t kBlk = Impl::MuseZcKvState::kBlockTokens;
    const size_t max_full_blocks = (prompt_tokens.size() - 1) >> 10;
    if (max_full_blocks == 0) return 0;

    auto& zc = *d.zc;
    const auto ctx = zc.key_ctx();
    uint64_t chain = core::paged_kv_seed_hash(ctx.split_len);
    size_t best_blocks = 0;
    core::PagedKvKey best_key{};
    for (size_t b = 0; b < max_full_blocks; ++b) {
        chain = core::paged_kv_extend_hash(chain, prompt_tokens.data() + b * kBlk, kBlk);
        const core::PagedKvKey key{chain, static_cast<uint32_t>(b),
                                   ctx.kv_layout_wire, ctx.model_identity_hash, ctx.state_dtype};
        if (zc.swa_snaps.find(key) != zc.swa_snaps.end()) {
            best_blocks = b + 1;
            best_key = key;
        }
    }
    if (best_blocks == 0) return 0;

    const size_t attached = zc.table->try_attach_shared_prefix(slot, ctx, prompt_tokens.data(), best_blocks * kBlk);
    if (attached != best_blocks) {
        if (attached > 0) zc.release_slot(slot);
        return 0;
    }

    auto sit = zc.swa_snaps.find(best_key);
    if (sit == zc.swa_snaps.end()) {
        zc.release_slot(slot);
        return 0;
    }
    auto& snap = sit->second;
    zc.swa_lru.splice(zc.swa_lru.end(), zc.swa_lru, snap.lru_it);

    const size_t swa_row_b = (size_t)d.hkv_local * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const int swa_start = snap.full_end - snap.valid_rows;
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t si = 0;
        for (const auto& lw : d.layers) {
            if (lw.is_global) continue;
            const auto& lb = snap.layers.at(si++);
            int done = 0;
            while (done < snap.valid_rows) {
                const int rslot = (swa_start + done) % lw.ring_cap;
                const int seg = std::min(snap.valid_rows - done, lw.ring_cap - rslot);
                const size_t seg_b = (size_t)seg * swa_row_b;
                const size_t kv_off_b = ((size_t)slot * lw.kv_slot_elems + (size_t)rslot * (size_t)d.hkv_local * (size_t)cfg_.head_dim) * sizeof(uint16_t);
                rt_->h2d(static_cast<uint8_t*>(lw.k_cache) + kv_off_b, lb.k.data() + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                rt_->h2d(static_cast<uint8_t*>(lw.v_cache) + kv_off_b, lb.v.data() + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                done += seg;
            }
        }
        rt_->sync();
    }
    zc.sync_slot_tbl(slot);
    d.positions.at(slot) = snap.full_end;
    zc_log_stats("attach");
    return static_cast<size_t>(snap.full_end);
}

int MuseGlimmerModel::slot_pos(int slot) const {
    if (slot < 0 || slot >= impl_->slots) throw std::out_of_range("invalid Muse slot");
    return (impl_->slots == 1) ? impl_->cur_pos : impl_->positions[(size_t)slot];
}

void MuseGlimmerModel::reset_slot_kv(int slot) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    if (d.slots == 1) {
        reset_kv();
        return;
    }
    d.drain_post_async();
    d.positions[(size_t)slot] = 0;
    d.df_positions[(size_t)slot] = 0;
}

bool MuseGlimmerModel::can_sam_tree() const {
    const auto& d = *impl_;
    return !d.zc && d.can_use_meta_kernels() &&
           d.h_compact_path != nullptr && d.d_compact_path != nullptr &&
           (d.n_compact_bf16 == 0 || d.k_kv_compact_bf16_all != nullptr) &&
           (d.n_compact_q4 == 0 || d.k_kv_compact_q4_all != nullptr);
}

bool MuseGlimmerModel::can_spec_tree() const {
    const auto& d = *impl_;
    return d.df.loaded && can_sam_tree();
}

void MuseGlimmerModel::dflash_propose_shard_slot(int slot, int anchor_tok, int anchor_pos, int k_depth,
                                                 std::vector<MuseGlimmerTopKRow>& out_unary_shards,
                                                 std::vector<uint16_t>& out_sel_h) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots || !d.df.loaded) {
        throw std::invalid_argument("MuseGlimmer: invalid slot or missing drafter for dflash_propose_shard_slot");
    }
    const int ctx_pos = (d.slots == 1) ? d.df.ctx_pos : d.df_positions[(size_t)slot];
    const Proposal job{{slot, std::min(anchor_pos, ctx_pos), k_depth + 1}, anchor_tok,
                       nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    d.dflash_propose_shard(anchor_tok, anchor_pos, k_depth, out_unary_shards, out_sel_h, {&job, 1});
}

int MuseGlimmerModel::dflash_propose_tree_slot(int slot, int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                               const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                               uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots || !d.df.loaded) {
        throw std::invalid_argument("MuseGlimmer: invalid slot or missing drafter for dflash_propose_tree_slot");
    }
    std::vector<MuseGlimmerTopKRow> unary;
    std::vector<uint16_t> sel_h;
    {
        const bool ts_on = rt_ && rt_->ts_enabled_ && env_flag_on("XE_MG_TS_DRAFT");
        std::chrono::steady_clock::time_point t0;
        if (ts_on) { rt_->ts_begin(); t0 = std::chrono::steady_clock::now(); }
        dflash_propose_shard_slot(slot, anchor_tok, anchor_pos, k_depth, unary, sel_h);
        if (ts_on) {
            rt_->sync();
            rt_->ts_dump("draft_propose_tree",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    return d.dflash_finish_tree(anchor_tok, anchor_pos, k_depth, tree_width,
                                unary, sel_h, sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
}

void MuseGlimmerModel::forward_topk_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                              std::vector<MuseGlimmerTopKRow>& out_rows) {
    auto& d = *impl_;
    const int M = plan.num_nodes;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    if (M <= 0 || M > kMaxVerify) {
        throw std::runtime_error("MuseGlimmer: forward_topk_tree_slot num_nodes=" + std::to_string(M) + " out of range");
    }
    if (!d.can_use_meta_kernels()) {
        throw std::runtime_error("MuseGlimmer: forward_topk_tree_slot requires non-ZC device-meta kernels");
    }
    std::vector<int32_t> tokens(plan.tokens.data(), plan.tokens.data() + M);
    const bool ts_verify = env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.can_use_fwd_graph(M, /*all_logits=*/true, false, false, nullptr, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, &plan, /*all_logits=*/true,
                                           nullptr, nullptr, &out_rows, slot);
        return;
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_verify) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    plan.fill_step_meta(start_pos, *d.h_step_meta);
    if (d.slots > 1) d.pending = {{slot, start_pos, M}};
    (void)d.run_layers(tokens, start_pos, nullptr, nullptr, nullptr, /*use_meta=*/true, /*recording=*/false);
    (void)d.run_head_and_readback(M, nullptr, /*all_logits=*/true, /*skip_logits=*/false,
                                  nullptr, nullptr, &out_rows);
    if (ts_verify) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "muse_tree_topk_slot M=%d pos=%d", M, start_pos);
        rt_->ts_dump(tag, ms);
    }
}

void MuseGlimmerModel::forward_argmax_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                                std::vector<int>& out_toks, std::vector<float>* out_vals) {
    auto& d = *impl_;
    const int M = plan.num_nodes;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    if (M <= 0 || M > kMaxVerify) {
        throw std::runtime_error("MuseGlimmer: forward_argmax_tree_slot num_nodes=" + std::to_string(M) + " out of range");
    }
    if (!d.can_use_meta_kernels()) {
        throw std::runtime_error("MuseGlimmer: forward_argmax_tree_slot requires non-ZC device-meta kernels");
    }
    std::vector<int32_t> tokens(plan.tokens.data(), plan.tokens.data() + M);
    const bool ts_verify = env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.can_use_fwd_graph(M, /*all_logits=*/true, false, false, nullptr, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, &plan, /*all_logits=*/true,
                                           &out_toks, out_vals, nullptr, slot);
        return;
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_verify) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    plan.fill_step_meta(start_pos, *d.h_step_meta);
    if (d.slots > 1) d.pending = {{slot, start_pos, M}};
    (void)d.run_layers(tokens, start_pos, nullptr, nullptr, nullptr, /*use_meta=*/true, /*recording=*/false);
    (void)d.run_head_and_readback(M, nullptr, /*all_logits=*/true, /*skip_logits=*/false,
                                  &out_toks, out_vals, nullptr);
    if (ts_verify) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        rt_->ts_dump("muse_tree_verify_slot", ms);
    }
}

void MuseGlimmerModel::forward_topk_slot(int slot, const std::vector<int32_t>& tokens, int start_pos,
                                         bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    const int M = (int)tokens.size();
    const bool ts_verify = M <= kMaxVerify && env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.can_use_fwd_graph(M, all_rows, false, false, nullptr, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, nullptr, all_rows,
                                           nullptr, nullptr, &out_rows, slot);
        return;
    }
    if (d.slots > 1) d.pending = {{slot, start_pos, M}};
    (void)d.run_layers(tokens, start_pos, nullptr, nullptr, nullptr, /*use_meta=*/false, /*recording=*/false);
    (void)d.run_head_and_readback(M, nullptr, all_rows, /*skip_logits=*/false,
                                  nullptr, nullptr, &out_rows);
}

void MuseGlimmerModel::post_verify_commit_slot(int slot, int pos0, const int32_t* path_nodes,
                                               int n_commit, bool do_compact) {
    impl_->post_verify_commit(pos0, path_nodes, n_commit, do_compact, slot);
}

void MuseGlimmerModel::validate_prefill_batch(Span part, const std::vector<int32_t>& ids, int total) const {
    const auto& d = *impl_;
    if (part.slot < 0 || part.slot >= d.slots || part.rows <= 0 || part.rows > chunk_limit() ||
        ids.size() != size_t(part.rows) || total > opt_.max_seq_len || part.position < 0 ||
        part.position > total - part.rows || (part.position && part.position != d.positions[part.slot]))
        throw std::invalid_argument("invalid batched prefill");
}

void MuseGlimmerModel::finish_prefill_batch(Span part, int total, bool capture_dflash_full, int dflash_target_pos) {
    auto& d = *impl_;
    const int end = part.position + part.rows;
    d.last.clear();
    if (d.df.loaded) {
        int from = capture_dflash_full ? part.position : std::max(part.position, total - d.df.cfg.sliding_window);
        if (dflash_target_pos > 0 && dflash_target_pos < total && end <= dflash_target_pos) {
            from = std::min(from, std::max(part.position, dflash_target_pos - d.df.cfg.sliding_window));
        }
        if (from < end) d.dflash_ingest_last(from, end - from, from - part.position, part.slot);
        if (capture_dflash_full || end == total || (dflash_target_pos > 0 && end == dflash_target_pos)) {
            d.df_positions[(size_t)part.slot] = end;
        }
    }
    d.positions[part.slot] = end;
}

void MuseGlimmerModel::sync_device() {
    if (impl_) impl_->drain_post_async();
    if (rt_) rt_->sync();
}

void MuseGlimmerModel::set_slot_position(int slot, int pos) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots || pos < 0 || pos > opt_.max_seq_len)
        throw std::invalid_argument("MuseGlimmer: invalid set_slot_position");
    d.drain_post_async();
    d.positions[(size_t)slot] = pos;
}

int MuseGlimmerModel::dflash_sliding_window() const {
    const auto& d = *impl_;
    return d.df.loaded ? d.df.cfg.sliding_window : 0;
}

size_t MuseGlimmerModel::estimate_slot_rank_bytes(int len) const {
    const auto& d = *impl_;
    if (len <= 0) return 0;
    const size_t kv_dim = (size_t)d.hkv_local * (size_t)cfg_.head_dim;
    size_t global_pos_b = 0;
    size_t swa_layers = 0;
    for (const auto& lw : d.layers) {
        if (lw.is_global) {
            global_pos_b += lw.kv_q4
                ? (2 * (kv_dim / 2) + 4 * (kv_dim / 32) * sizeof(uint16_t))
                : (2 * kv_dim * sizeof(uint16_t));
        } else {
            ++swa_layers;
        }
    }
    const size_t swa_valid = (size_t)std::min(len, cfg_.sliding_window);
    const size_t swa_b = swa_layers * 2 * swa_valid * kv_dim * sizeof(uint16_t);
    size_t df_b = 0;
    if (d.df.loaded) {
        const size_t df_valid = (size_t)std::min(len, d.df.cfg.sliding_window);
        const size_t df_row_b = (size_t)d.df.hkv_local * (size_t)d.df.cfg.head_dim * sizeof(uint16_t);
        df_b = d.df.layers.size() * 2 * df_valid * df_row_b;
    }
    return (size_t)len * global_pos_b + swa_b + df_b;
}

MuseRankSlotSnap MuseGlimmerModel::capture_slot_rank(int slot, int len,
                                                     const MuseRankSlotSnap* donor,
                                                     int donor_common,
                                                     uint64_t* out_d2h_bytes) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots || len <= 0 || len > opt_.max_seq_len)
        throw std::invalid_argument("MuseGlimmer: invalid capture_slot_rank arguments");
    if (d.zc) throw std::logic_error("MuseGlimmer: RAM slot snapshot unavailable with ZC paged KV");
    d.drain_post_async();
    rt_->sync();

    MuseRankSlotSnap out;
    out.lb = lb_;
    out.le = le_;
    out.tp_rank = opt_.tp_rank;
    out.tp_size = opt_.tp_size;
    out.has_dflash = d.df.loaded;

    const size_t kv_dim = (size_t)d.hkv_local * (size_t)cfg_.head_dim;
    size_t global_pos_b = 0;
    size_t swa_layers = 0;
    for (const auto& lw : d.layers) {
        if (lw.is_global) {
            global_pos_b += lw.kv_q4
                ? (2 * (kv_dim / 2) + 4 * (kv_dim / 32) * sizeof(uint16_t))
                : (2 * kv_dim * sizeof(uint16_t));
        } else {
            ++swa_layers;
        }
    }

    const bool donor_ok = donor && donor->lb == lb_ && donor->le == le_ &&
                          donor->tp_rank == opt_.tp_rank && donor->tp_size == opt_.tp_size;

    std::vector<std::shared_ptr<MuseGlobalBlock>> fresh_blocks;
    const int n_blocks = (len + kMuseRamBlockTokens - 1) / kMuseRamBlockTokens;
    out.blocks.reserve((size_t)n_blocks);
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int r0 = bi * kMuseRamBlockTokens;
        const int r1 = std::min(r0 + kMuseRamBlockTokens, len);
        const int rows = r1 - r0;
        if (donor_ok && rows == kMuseRamBlockTokens && r1 <= donor_common &&
            (size_t)bi < donor->blocks.size() && donor->blocks[(size_t)bi] &&
            donor->blocks[(size_t)bi]->row0 == r0 &&
            donor->blocks[(size_t)bi]->rows == kMuseRamBlockTokens) {
            out.blocks.push_back(donor->blocks[(size_t)bi]);
            continue;
        }
        auto blk = std::make_shared<MuseGlobalBlock>();
        blk->row0 = r0;
        blk->rows = rows;
        blk->data.resize((size_t)rows * global_pos_b);
        fresh_blocks.push_back(blk);
        out.blocks.push_back(blk);
    }

    const int swa_valid = std::min(len, cfg_.sliding_window);
    const int swa_lo = len - swa_valid;
    const size_t swa_row_b = kv_dim * sizeof(uint16_t);
    const int df_valid = d.df.loaded ? std::min(len, d.df.cfg.sliding_window) : 0;
    const int df_lo = len - df_valid;
    const size_t df_row_b = d.df.loaded
                                ? ((size_t)d.df.hkv_local * (size_t)d.df.cfg.head_dim * sizeof(uint16_t))
                                : 0;

    out.rings.cur_pos = len;
    out.rings.swa_lo = swa_lo;
    out.rings.swa_valid = swa_valid;
    out.rings.df_lo = df_lo;
    out.rings.df_valid = df_valid;
    const size_t ring_bytes = swa_layers * 2 * (size_t)swa_valid * swa_row_b +
                              (d.df.loaded ? d.df.layers.size() * 2 * (size_t)df_valid * df_row_b : 0);
    out.rings.data.resize(ring_bytes);

    uint64_t d2h_total = 0;
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        for (auto& blk : fresh_blocks) {
            const int r0 = blk->row0;
            const int rows = blk->rows;
            uint8_t* dst = blk->data.data();
            size_t off = 0;
            for (const auto& lw : d.layers) {
                if (!lw.is_global) continue;
                const size_t slot_elems = (size_t)slot * (size_t)lw.kv_cap * kv_dim;
                if (!lw.kv_q4) {
                    const size_t row_b = kv_dim * sizeof(uint16_t);
                    const size_t seg_b = (size_t)rows * row_b;
                    const uint8_t* kb = static_cast<const uint8_t*>(lw.k_cache) + slot_elems * sizeof(uint16_t);
                    const uint8_t* vb = static_cast<const uint8_t*>(lw.v_cache) + slot_elems * sizeof(uint16_t);
                    rt_->d2h(dst + off, kb + (size_t)r0 * row_b, seg_b); off += seg_b;
                    rt_->d2h(dst + off, vb + (size_t)r0 * row_b, seg_b); off += seg_b;
                } else {
                    const size_t q4_row_b = kv_dim / 2;
                    const size_t sc_row_b = (kv_dim / 32) * sizeof(uint16_t);
                    const size_t q4_seg_b = (size_t)rows * q4_row_b;
                    const size_t sc_seg_b = (size_t)rows * sc_row_b;
                    const uint8_t* kb  = static_cast<const uint8_t*>(lw.k_cache) + slot_elems / 2;
                    const uint8_t* vb  = static_cast<const uint8_t*>(lw.v_cache) + slot_elems / 2;
                    const uint8_t* ksb = static_cast<const uint8_t*>(lw.k_sc)    + (slot_elems / 32) * sizeof(uint16_t);
                    const uint8_t* kob = static_cast<const uint8_t*>(lw.k_off)   + (slot_elems / 32) * sizeof(uint16_t);
                    const uint8_t* vsb = static_cast<const uint8_t*>(lw.v_sc)    + (slot_elems / 32) * sizeof(uint16_t);
                    const uint8_t* vob = static_cast<const uint8_t*>(lw.v_off)   + (slot_elems / 32) * sizeof(uint16_t);
                    rt_->d2h(dst + off, kb  + (size_t)r0 * q4_row_b, q4_seg_b); off += q4_seg_b;
                    rt_->d2h(dst + off, vb  + (size_t)r0 * q4_row_b, q4_seg_b); off += q4_seg_b;
                    rt_->d2h(dst + off, ksb + (size_t)r0 * sc_row_b, sc_seg_b); off += sc_seg_b;
                    rt_->d2h(dst + off, kob + (size_t)r0 * sc_row_b, sc_seg_b); off += sc_seg_b;
                    rt_->d2h(dst + off, vsb + (size_t)r0 * sc_row_b, sc_seg_b); off += sc_seg_b;
                    rt_->d2h(dst + off, vob + (size_t)r0 * sc_row_b, sc_seg_b); off += sc_seg_b;
                }
            }
            d2h_total += off;
        }
        uint8_t* rdst = out.rings.data.data();
        size_t roff = 0;
        for (const auto& lw : d.layers) {
            if (lw.is_global) continue;
            const size_t slot_off_b = (size_t)slot * (size_t)lw.kv_cap * swa_row_b;
            const uint8_t* kb = static_cast<const uint8_t*>(lw.k_cache) + slot_off_b;
            const uint8_t* vb = static_cast<const uint8_t*>(lw.v_cache) + slot_off_b;
            uint8_t* kdst = rdst + roff;
            uint8_t* vdst = kdst + (size_t)swa_valid * swa_row_b;
            int done = 0;
            while (done < swa_valid) {
                const int rpos = (swa_lo + done) % lw.ring_cap;
                const int seg = std::min(swa_valid - done, lw.ring_cap - rpos);
                const size_t seg_b = (size_t)seg * swa_row_b;
                rt_->d2h(kdst + (size_t)done * swa_row_b, kb + (size_t)rpos * swa_row_b, seg_b);
                rt_->d2h(vdst + (size_t)done * swa_row_b, vb + (size_t)rpos * swa_row_b, seg_b);
                done += seg;
            }
            roff += 2 * (size_t)swa_valid * swa_row_b;
        }
        if (d.df.loaded && df_valid > 0) {
            for (size_t l = 0; l < d.df.layers.size(); ++l) {
                const auto& dl = d.df.layers[l];
                const uint8_t* kb = static_cast<const uint8_t*>(d.ring(dl.k_cache, slot));
                const uint8_t* vb = static_cast<const uint8_t*>(d.ring(dl.v_cache, slot));
                uint8_t* kdst = rdst + roff;
                uint8_t* vdst = kdst + (size_t)df_valid * df_row_b;
                int done = 0;
                while (done < df_valid) {
                    const int rpos = (df_lo + done) % d.df.ring_cap;
                    const int seg = std::min(df_valid - done, d.df.ring_cap - rpos);
                    const size_t seg_b = (size_t)seg * df_row_b;
                    rt_->d2h(kdst + (size_t)done * df_row_b, kb + (size_t)rpos * df_row_b, seg_b);
                    rt_->d2h(vdst + (size_t)done * df_row_b, vb + (size_t)rpos * df_row_b, seg_b);
                    done += seg;
                }
                roff += 2 * (size_t)df_valid * df_row_b;
            }
        }
        d2h_total += roff;
        rt_->sync();
    }

    for (auto& blk : fresh_blocks) {
        blk->checksum = muse_ram_checksum(blk->data.data(), blk->data.size());
    }
    out.rings.checksum = muse_ram_checksum(out.rings.data.data(), out.rings.data.size());
    if (out_d2h_bytes) *out_d2h_bytes = d2h_total;
    return out;
}

bool MuseGlimmerModel::restore_slot_rank(int slot, const MuseRankSlotSnap& snap, int restore_len,
                                         int skip_global_prefix,
                                         uint64_t* out_h2d_bytes,
                                         std::string* out_why) {
    auto fail = [&](const char* why) {
        if (out_why) *out_why = why;
        return false;
    };
    auto& d = *impl_;
    if (d.zc) return fail("zc_unsupported");
    if (slot < 0 || slot >= d.slots || restore_len <= 0 || restore_len > opt_.max_seq_len)
        return fail("invalid_range");
    if (snap.lb != lb_ || snap.le != le_ || snap.tp_rank != opt_.tp_rank || snap.tp_size != opt_.tp_size)
        return fail("rank_mismatch");
    if (d.df.loaded && !snap.has_dflash) return fail("missing_dflash");
    if (snap.rings.cur_pos < restore_len) return fail("ring_short");

    const int need_swa_lo = std::max(0, restore_len - cfg_.sliding_window);
    if (snap.rings.swa_lo > need_swa_lo) return fail("swa_window");
    const int need_df_lo = d.df.loaded ? std::max(0, restore_len - d.df.cfg.sliding_window) : 0;
    if (d.df.loaded && snap.rings.df_lo > need_df_lo) return fail("df_window");

    const size_t kv_dim = (size_t)d.hkv_local * (size_t)cfg_.head_dim;
    size_t global_pos_b = 0;
    size_t swa_layers = 0;
    for (const auto& lw : d.layers) {
        if (lw.is_global) {
            global_pos_b += lw.kv_q4
                ? (2 * (kv_dim / 2) + 4 * (kv_dim / 32) * sizeof(uint16_t))
                : (2 * kv_dim * sizeof(uint16_t));
        } else {
            ++swa_layers;
        }
    }
    const size_t swa_row_b = kv_dim * sizeof(uint16_t);
    const size_t df_row_b = d.df.loaded
                                ? ((size_t)d.df.hkv_local * (size_t)d.df.cfg.head_dim * sizeof(uint16_t))
                                : 0;
    const size_t exp_ring_b = swa_layers * 2 * (size_t)snap.rings.swa_valid * swa_row_b +
                              (snap.has_dflash && d.df.loaded
                                   ? d.df.layers.size() * 2 * (size_t)snap.rings.df_valid * df_row_b
                                   : 0);
    if (snap.rings.data.size() != exp_ring_b) return fail("ring_size");
    if (muse_ram_checksum(snap.rings.data.data(), snap.rings.data.size()) != snap.rings.checksum)
        return fail("ring_checksum");

    int next_row = 0;
    const int skip_g = std::clamp(skip_global_prefix, 0, restore_len);
    for (const auto& blk : snap.blocks) {
        if (!blk || blk->row0 != next_row || blk->rows <= 0) return fail("block_layout");
        if (blk->data.size() != (size_t)blk->rows * global_pos_b) return fail("block_size");
        if (blk->row0 < restore_len && blk->row0 + blk->rows > skip_g) {
            if (muse_ram_checksum(blk->data.data(), blk->data.size()) != blk->checksum)
                return fail("block_checksum");
        }
        next_row += blk->rows;
    }
    if (next_row < restore_len) return fail("block_coverage");

    d.drain_post_async();
    uint64_t h2d_total = 0;
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        for (const auto& blk : snap.blocks) {
            if (blk->row0 >= restore_len) break;
            const int sub_lo = std::max(blk->row0, skip_g);
            const int sub_hi = std::min(blk->row0 + blk->rows, restore_len);
            if (sub_lo >= sub_hi) continue;
            const int sub_off = sub_lo - blk->row0;
            const int sub_rows = sub_hi - sub_lo;
            const uint8_t* src = blk->data.data();
            size_t plane_off = 0;
            for (const auto& lw : d.layers) {
                if (!lw.is_global) continue;
                const size_t slot_elems = (size_t)slot * (size_t)lw.kv_cap * kv_dim;
                if (!lw.kv_q4) {
                    const size_t row_b = kv_dim * sizeof(uint16_t);
                    const size_t seg_b = (size_t)sub_rows * row_b;
                    const size_t blk_plane_b = (size_t)blk->rows * row_b;
                    uint8_t* kb = static_cast<uint8_t*>(lw.k_cache) + slot_elems * sizeof(uint16_t);
                    uint8_t* vb = static_cast<uint8_t*>(lw.v_cache) + slot_elems * sizeof(uint16_t);
                    rt_->h2d(kb + (size_t)sub_lo * row_b, src + plane_off + (size_t)sub_off * row_b, seg_b); // h2d-batch-synced
                    plane_off += blk_plane_b;
                    rt_->h2d(vb + (size_t)sub_lo * row_b, src + plane_off + (size_t)sub_off * row_b, seg_b); // h2d-batch-synced
                    plane_off += blk_plane_b;
                    h2d_total += 2 * seg_b;
                } else {
                    const size_t q4_row_b = kv_dim / 2;
                    const size_t sc_row_b = (kv_dim / 32) * sizeof(uint16_t);
                    const size_t q4_seg_b = (size_t)sub_rows * q4_row_b;
                    const size_t sc_seg_b = (size_t)sub_rows * sc_row_b;
                    const size_t q4_blk_b = (size_t)blk->rows * q4_row_b;
                    const size_t sc_blk_b = (size_t)blk->rows * sc_row_b;
                    uint8_t* kb  = static_cast<uint8_t*>(lw.k_cache) + slot_elems / 2;
                    uint8_t* vb  = static_cast<uint8_t*>(lw.v_cache) + slot_elems / 2;
                    uint8_t* ksb = static_cast<uint8_t*>(lw.k_sc)    + (slot_elems / 32) * sizeof(uint16_t);
                    uint8_t* kob = static_cast<uint8_t*>(lw.k_off)   + (slot_elems / 32) * sizeof(uint16_t);
                    uint8_t* vsb = static_cast<uint8_t*>(lw.v_sc)    + (slot_elems / 32) * sizeof(uint16_t);
                    uint8_t* vob = static_cast<uint8_t*>(lw.v_off)   + (slot_elems / 32) * sizeof(uint16_t);
                    rt_->h2d(kb  + (size_t)sub_lo * q4_row_b, src + plane_off + (size_t)sub_off * q4_row_b, q4_seg_b); plane_off += q4_blk_b; // h2d-batch-synced
                    rt_->h2d(vb  + (size_t)sub_lo * q4_row_b, src + plane_off + (size_t)sub_off * q4_row_b, q4_seg_b); plane_off += q4_blk_b; // h2d-batch-synced
                    rt_->h2d(ksb + (size_t)sub_lo * sc_row_b, src + plane_off + (size_t)sub_off * sc_row_b, sc_seg_b); plane_off += sc_blk_b; // h2d-batch-synced
                    rt_->h2d(kob + (size_t)sub_lo * sc_row_b, src + plane_off + (size_t)sub_off * sc_row_b, sc_seg_b); plane_off += sc_blk_b; // h2d-batch-synced
                    rt_->h2d(vsb + (size_t)sub_lo * sc_row_b, src + plane_off + (size_t)sub_off * sc_row_b, sc_seg_b); plane_off += sc_blk_b; // h2d-batch-synced
                    rt_->h2d(vob + (size_t)sub_lo * sc_row_b, src + plane_off + (size_t)sub_off * sc_row_b, sc_seg_b); plane_off += sc_blk_b; // h2d-batch-synced
                    h2d_total += 2 * q4_seg_b + 4 * sc_seg_b;
                }
            }
        }
        const uint8_t* rsrc = snap.rings.data.data();
        size_t roff = 0;
        const int r_swa_lo = std::max(snap.rings.swa_lo, need_swa_lo);
        const int r_swa_rows = restore_len - r_swa_lo;
        const int r_swa_src_off = r_swa_lo - snap.rings.swa_lo;
        for (const auto& lw : d.layers) {
            if (lw.is_global) continue;
            const size_t slot_off_b = (size_t)slot * (size_t)lw.kv_cap * swa_row_b;
            uint8_t* kb = static_cast<uint8_t*>(lw.k_cache) + slot_off_b;
            uint8_t* vb = static_cast<uint8_t*>(lw.v_cache) + slot_off_b;
            const uint8_t* ksrc = rsrc + roff + (size_t)r_swa_src_off * swa_row_b;
            const uint8_t* vsrc = rsrc + roff + (size_t)(snap.rings.swa_valid + r_swa_src_off) * swa_row_b;
            int done = 0;
            while (done < r_swa_rows) {
                const int rpos = (r_swa_lo + done) % lw.ring_cap;
                const int seg = std::min(r_swa_rows - done, lw.ring_cap - rpos);
                const size_t seg_b = (size_t)seg * swa_row_b;
                rt_->h2d(kb + (size_t)rpos * swa_row_b, ksrc + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                rt_->h2d(vb + (size_t)rpos * swa_row_b, vsrc + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                done += seg;
            }
            h2d_total += 2 * (size_t)r_swa_rows * swa_row_b;
            roff += 2 * (size_t)snap.rings.swa_valid * swa_row_b;
        }
        if (d.df.loaded && snap.has_dflash) {
            const int r_df_lo = std::max(snap.rings.df_lo, need_df_lo);
            const int r_df_rows = restore_len - r_df_lo;
            const int r_df_src_off = r_df_lo - snap.rings.df_lo;
            for (size_t l = 0; l < d.df.layers.size(); ++l) {
                const auto& dl = d.df.layers[l];
                uint8_t* kb = static_cast<uint8_t*>(d.ring(dl.k_cache, slot));
                uint8_t* vb = static_cast<uint8_t*>(d.ring(dl.v_cache, slot));
                const uint8_t* ksrc = rsrc + roff + (size_t)r_df_src_off * df_row_b;
                const uint8_t* vsrc = rsrc + roff + (size_t)(snap.rings.df_valid + r_df_src_off) * df_row_b;
                int done = 0;
                while (done < r_df_rows) {
                    const int rpos = (r_df_lo + done) % d.df.ring_cap;
                    const int seg = std::min(r_df_rows - done, d.df.ring_cap - rpos);
                    const size_t seg_b = (size_t)seg * df_row_b;
                    rt_->h2d(kb + (size_t)rpos * df_row_b, ksrc + (size_t)done * df_row_b, seg_b); // h2d-batch-synced
                    rt_->h2d(vb + (size_t)rpos * df_row_b, vsrc + (size_t)done * df_row_b, seg_b); // h2d-batch-synced
                    done += seg;
                }
                h2d_total += 2 * (size_t)r_df_rows * df_row_b;
                roff += 2 * (size_t)snap.rings.df_valid * df_row_b;
            }
            d.df_positions[(size_t)slot] = restore_len;
        }
        rt_->sync();
    }

    d.positions[(size_t)slot] = restore_len;
    if (out_h2d_bytes) *out_h2d_bytes = h2d_total;
    return true;
}

void MuseGlimmerModel::prefill_batch(Span part, const std::vector<int32_t>& ids, int total,
                                      std::vector<MuseGlimmerTopKRow>& rows,
                                      const MuseGlimmerVisionContext* vision,
                                      bool capture_dflash_full,
                                      int dflash_target_pos) {
    validate_prefill_batch(part, ids, total);
    auto& d = *impl_;
    const int end = part.position + part.rows;
    if (d.zc) d.zc->prepare_slot_write(part.slot, part.position, end);
    layout({part});
    if (end == total) {
        forward_topk(ids, part.position, nullptr, false, rows, vision);
    } else {
        rows.clear();
        L0Runtime::DmaUnwindGuard guard(*rt_);
        forward(ids, part.position, nullptr, false, true, vision);
        // Wait for the chunk, like the TP=2 path. Otherwise the scheduler queues a whole long prompt within milliseconds,
        // and a short request, a decoder or a cancel then waits for all of it.
        rt_->sync();
    }
    finish_prefill_batch(part, total, capture_dflash_full, dflash_target_pos);
}

void MuseGlimmerModel::validate_prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs,
                                                    const std::vector<int32_t>& ids) const {
    const auto& d = *impl_;
    if (d.slots == 1 || d.zc != nullptr || reqs.empty())
        throw std::invalid_argument("invalid multi-slot prefill");
    int total_rows = 0;
    uint64_t seen = 0;
    for (const auto& req : reqs) {
        const auto& sp = req.span;
        if (sp.slot < 0 || sp.slot >= d.slots || (seen & (1ULL << sp.slot)) ||
            sp.rows <= 0 || sp.rows > chunk_limit() - total_rows ||
            req.total > opt_.max_seq_len || sp.position < 0 || sp.position > req.total - sp.rows ||
            (sp.position && sp.position != d.positions[(size_t)sp.slot])) {
            throw std::invalid_argument("invalid multi-slot prefill span");
        }
        if (total_rows && cfg_.quant_format == MuseQuantFormat::EXL3_MUL1 &&
            !muse_exl3_prefill_compatible(reqs.front().span.rows, sp.rows, total_rows + sp.rows, tp2()))
            throw std::invalid_argument("incompatible Muse EXL3 prefill spans");
        seen |= (1ULL << sp.slot);
        total_rows += sp.rows;
    }
    if (ids.size() != (size_t)total_rows)
        throw std::invalid_argument("multi-slot prefill row count mismatch");
}

void MuseGlimmerModel::forward_prefill_multi(const std::vector<PrefillSpanReq>& reqs,
                                             const std::vector<int32_t>& ids,
                                             std::vector<MuseGlimmerTopKRow>& fin_rows,
                                             std::vector<int>& fin_indices) {
    auto& d = *impl_;
    std::vector<Span> spans;
    spans.reserve(reqs.size());
    fin_indices.clear();
    std::vector<int> fin_row_pos;
    int row_off = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& req = reqs[i];
        spans.push_back(req.span);
        if (req.span.position + req.span.rows == req.total) {
            fin_indices.push_back((int)i);
            fin_row_pos.push_back(row_off + req.span.rows - 1);
        }
        row_off += req.span.rows;
    }
    layout(std::move(spans));
    L0Runtime::DmaUnwindGuard guard(*rt_);
    {
        // The scheduler and validator require matching dispatch bands.
        // Restore the selection on failure as well as on success.
        struct RestoreRows {
            int& rows;
            int previous;
            ~RestoreRows() { rows = previous; }
        } restore{d.packed_policy_rows, d.packed_policy_rows};
        if (cfg_.quant_format == MuseQuantFormat::EXL3_MUL1 && !reqs.empty())
            d.packed_policy_rows = reqs.front().span.rows;
        (void)d.run_layers(ids, 0, nullptr, nullptr, nullptr, /*use_meta=*/false, /*recording=*/false,
                           /*multi_span_prefill=*/true);
    }
    fin_rows.clear();
    if (!fin_indices.empty() && le_ == cfg_.num_hidden_layers) {
        const int nrows = (int)fin_indices.size();
        const int D = cfg_.hidden_size;
        if (nrows > d.head_cap) {
            rt_->sync();
            d.alloc_last_stage_head_scratch(nrows);
        }
        for (int r = 0; r < nrows; ++r) {
            const uint8_t* src = static_cast<const uint8_t*>(d.d_h) + (size_t)fin_row_pos[(size_t)r] * (size_t)D * sizeof(uint16_t);
            uint8_t* dst = static_cast<uint8_t*>(d.d_sub_out) + (size_t)r * (size_t)D * sizeof(uint16_t);
            rt_->launch(d.k_copy_bf16, ceil_div_u32(D, 256), 1u, 1u, 256u, 1u, 1u, dst, src, D);
        }
        d.launch_lm_head_f32(d.d_sub_out, d.d_logits, nrows, (float)cfg_.output_multiplier, cfg_.final_logit_softcapping,
                             /*allow_xmx=*/d.xmx_verify);
        d.launch_top64_f32(d.d_logits, nrows, d.v_local);
        rt_->d2h(d.h_top64_ids,  d.d_top64_ids,  (size_t)nrows * 64ULL * sizeof(int32_t));
        rt_->d2h(d.h_top64_vals, d.d_top64_vals, (size_t)nrows * 64ULL * sizeof(float));
        rt_->sync();
        fin_rows.resize((size_t)nrows);
        const int cnt = std::min(64, d.v_local);
        for (int r = 0; r < nrows; ++r) {
            auto& tr = fin_rows[(size_t)r];
            tr.count = cnt;
            for (int j = 0; j < cnt; ++j) {
                tr.idx[j] = d.h_top64_ids[(size_t)r * 64ULL + (size_t)j] + d.v_off;
                tr.val[j] = d.h_top64_vals[(size_t)r * 64ULL + (size_t)j];
            }
            tr.tail_bound = (cnt > 0) ? tr.val[cnt - 1] : -1e38f;
        }
    } else if (d.h_tok_ring == nullptr || (int)ids.size() > d.h_tok_ring_stride) {
        rt_->sync();
    }
}

void MuseGlimmerModel::finish_prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs) {
    auto& d = *impl_;
    d.last.clear();
    int row_off = 0;
    for (const auto& req : reqs) {
        const auto& part = req.span;
        const int end = part.position + part.rows;
        if (d.df.loaded) {
            int from = req.capture_dflash_full ? part.position : std::max(part.position, req.total - d.df.cfg.sliding_window);
            if (req.dflash_target_pos > 0 && req.dflash_target_pos < req.total && end <= req.dflash_target_pos) {
                from = std::min(from, std::max(part.position, req.dflash_target_pos - d.df.cfg.sliding_window));
            }
            if (from < end) d.dflash_ingest_last(from, end - from, row_off + (from - part.position), part.slot);
            if (req.capture_dflash_full || end == req.total || (req.dflash_target_pos > 0 && end == req.dflash_target_pos)) {
                d.df_positions[(size_t)part.slot] = end;
            }
        }
        d.positions[(size_t)part.slot] = end;
        row_off += part.rows;
    }
}

void MuseGlimmerModel::prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs,
                                           const std::vector<int32_t>& ids,
                                           std::vector<MuseGlimmerTopKRow>& fin_rows,
                                           std::vector<int>& fin_indices) {
    validate_prefill_batch_multi(reqs, ids);
    forward_prefill_multi(reqs, ids, fin_rows, fin_indices);
    finish_prefill_batch_multi(reqs);
}

int MuseGlimmerModel::validate_propose_batch(const std::vector<Proposal>& jobs) const {
    const auto& d = *impl_;
    int total = 0;
    uint64_t seen = 0;
    const int blk = d.df.loaded ? d.df.cfg.block_size : 16;
    for (auto& job : jobs) {
        auto [slot, pos, n] = job.span;
        if (d.slots == 1 || !d.df.loaded || slot < 0 || slot >= d.slots || (seen & (1ULL << slot)) ||
            pos <= 0 || pos != d.positions[slot] || n < 2 || n > blk || total + n > Impl::kMaxBatchRows ||
            pos > opt_.max_seq_len - n || job.anchor < 0 || job.anchor >= d.cfg.vocab_size ||
            !job.drafts || (job.sampling && (!job.sampler || !job.ids || !job.probs)))
            throw std::invalid_argument("invalid DFlash batch");
        seen |= 1ULL << slot;
        total += n;
    }
    return total;
}

void MuseGlimmerModel::propose_batch_shard(const std::vector<Proposal>& jobs, int total_rows,
                                           std::vector<MuseGlimmerTopKRow>& out_unary,
                                           std::vector<uint16_t>& out_sel_h) {
    impl_->dflash_propose_shard(0, 0, total_rows - int(jobs.size()), out_unary, out_sel_h, jobs);
}

void MuseGlimmerModel::finish_batch_selector(const std::vector<Proposal>& jobs,
                                             const std::vector<MuseGlimmerTopKRow>& merged_unary,
                                             const std::vector<uint16_t>& sel_h) {
    auto& d = *impl_;
    const int rank = d.df.cfg.selector_rank;
    int off = 0;
    for (const auto& job : jobs) {
        const int k = job.span.rows - 1;
        int got = d.dflash_finish_selector(job.anchor, k,
            std::span(merged_unary).subspan(off, k),
            std::span(sel_h).subspan(size_t(off) * rank, size_t(k) * rank),
            *job.drafts, job.sampling, job.sampler, job.ids, job.probs);
        if (got != k) throw std::logic_error("unexpected proposal length");
        off += k;
    }
}

void MuseGlimmerModel::propose_batch(const std::vector<Proposal>& jobs) {
    if (jobs.empty()) return;
    (void)validate_propose_batch(jobs);
    const int blk = impl_->df.loaded ? impl_->df.cfg.block_size : 16;
    std::vector<MuseGlimmerTopKRow> unary;
    std::vector<uint16_t> hidden;
    size_t i = 0;
    while (i < jobs.size()) {
        size_t j = i;
        int chunk_rows = 0;
        while (j < jobs.size() && chunk_rows + jobs[j].span.rows <= blk) {
            chunk_rows += jobs[j].span.rows;
            ++j;
        }
        auto chunk = std::span<const Proposal>(jobs).subspan(i, j - i);
        impl_->dflash_propose_shard(0, 0, chunk_rows - (int)chunk.size(), unary, hidden, chunk);
        finish_batch_selector(std::vector<Proposal>(chunk.begin(), chunk.end()), unary, hidden);
        i = j;
    }
}

void MuseGlimmerModel::commit_batch(const std::vector<int>& counts) {
    auto& d = *impl_;
    auto& df = d.df;
    if (counts.empty() || counts.size() != d.last.size() || d.slots == 1)
        throw std::invalid_argument("missing target layout");
    int src = 0, dst = 0;
    std::vector<Span> parts;
    const int D = df.loaded ? df.cfg.hidden_size : 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        const Span part = d.last[i];
        const int n = counts[i];
        if (n < 0 || n > part.rows || part.position != d.positions[part.slot] ||
            part.rows > Impl::kMaxBatchRows - src || (df.loaded && src + n > df.last_tap_rows))
            throw std::invalid_argument("invalid DFlash commit");
        src += part.rows;
    }
    // Reject malformed later entries before touching any slot on the GPU.
    parts.reserve(counts.size());
    auto validated = std::move(d.last);
    d.last.clear();
    src = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        const Span part = validated[i];
        const int n = counts[i];
        if (n && df.loaded) {
            auto tap = [&](int t) { return static_cast<uint16_t*>(df.d_taps[t]) + size_t(src) * D; };
            rt_->launch(d.k_pack_taps, ceil_div_u32(D, 256), (uint32_t)n, 1, 256, 1, 1,
                        tap(0), tap(1), tap(2), tap(3), tap(4),
                        static_cast<uint16_t*>(df.d_packed_taps) + size_t(dst) * 5 * D, n, D);
            parts.push_back({part.slot, part.position, n});
            dst += n;
        }
        src += part.rows;
    }
    if (dst) d.dflash_ingest_packed_chunk(0, dst, parts);
    for (size_t i = 0; i < counts.size(); ++i) {
        const int s = validated[i].slot;
        d.positions[s] += counts[i];
        if (counts[i] > 0 && df.loaded) d.df_positions[(size_t)s] = d.positions[s];
    }
}


int MuseGlimmerModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, MuseGlimmerStageState* io,
                                    std::vector<float>* logits, bool all_logits, bool skip_logits,
                                    const std::function<bool()>* abort_fn,
                                    const MuseGlimmerVisionContext* vision) {
    auto& d = *impl_;
    const int M = (int)tokens.size();
    const bool ts_all = env_flag_on("XE_MG_TS_ALL");
    const bool ts_active = rt_->ts_mbu_decode(M) || (ts_all && rt_->ts_enabled_);
    if (!ts_active && d.slots == 1 && d.can_use_fwd_graph(M, all_logits, skip_logits, logits != nullptr, io, abort_fn, vision)) {
        return d.run_fwd_graph_and_readback(tokens, start_pos, nullptr, all_logits, nullptr, nullptr, nullptr, 0);
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_active) {
        rt_->ts_begin();
        ts_t0 = std::chrono::steady_clock::now();
    }
    auto completed = d.run_layers(tokens, start_pos, io, abort_fn, vision);
    if (abort_fn && (*abort_fn) && (*abort_fn)()) return -1;
    const int tok = d.run_head_and_readback(M, logits, all_logits, skip_logits, nullptr, nullptr, nullptr);
    if (ts_active) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        rt_->ts_dump(M == 1 ? "muse_decode" : "muse_prefill", ms);
    }
    if (d.slots > 1) d.last = std::move(completed);
    return tok;
}

void MuseGlimmerModel::forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos,
                                           MuseGlimmerStageState* io, std::vector<int>& out_toks,
                                           std::vector<float>* out_vals) {
    auto& d = *impl_;
    const bool ts_active = env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_active && d.slots == 1 && d.can_use_fwd_graph((int)tokens.size(), true, false, false, io, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, nullptr, /*all_logits=*/true,
                                           &out_toks, out_vals, nullptr, 0);
        return;
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_active) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    auto completed = d.run_layers(tokens, start_pos, io, nullptr);
    (void)d.run_head_and_readback((int)tokens.size(), nullptr, /*all_logits=*/true, /*skip_logits=*/false,
                                  &out_toks, out_vals, nullptr);
    if (ts_active) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        rt_->ts_dump("muse_verify", ms);
    }
    if (d.slots > 1) d.last = std::move(completed);
}

void MuseGlimmerModel::forward_topk(const std::vector<int32_t>& tokens, int start_pos,
                                    MuseGlimmerStageState* io, bool all_rows,
                                    std::vector<MuseGlimmerTopKRow>& out_rows,
                                    const MuseGlimmerVisionContext* vision) {
    auto& d = *impl_;
    // Per-kernel GPU timestamps for speculative verify steps (M <= 32): XE_SERVE_TS_PROFILE=1 XE_MG_TS_ALL=1.
    const bool ts_verify = (int)tokens.size() <= kMaxVerify && env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.slots > 1 && d.pending.size() > 1 &&
        d.can_use_batch_graph((int)tokens.size(), all_rows, io, vision)) {
        auto spans = std::move(d.pending);
        d.pending.clear();
        d.run_batch_graph_and_readback(tokens, std::move(spans), out_rows);
        return;
    }
    if (!ts_verify && d.can_use_fwd_graph((int)tokens.size(), all_rows, false, false, io, nullptr, vision)) {
        if (d.slots == 1) {
            (void)d.run_fwd_graph_and_readback(tokens, start_pos, nullptr, all_rows,
                                               nullptr, nullptr, &out_rows, 0);
            return;
        }
        if (d.pending.size() == 1 && d.pending[0].rows == (int)tokens.size()) {
            const Span sp = d.pending[0];
            d.pending.clear();
            (void)d.run_fwd_graph_and_readback(tokens, sp.position, nullptr, all_rows,
                                               nullptr, nullptr, &out_rows, sp.slot);
            d.last = {sp};
            return;
        }
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_verify) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    auto completed = d.run_layers(tokens, start_pos, io, nullptr, vision);
    (void)d.run_head_and_readback((int)tokens.size(), nullptr, all_rows, /*skip_logits=*/false,
                                  nullptr, nullptr, &out_rows);
    if (ts_verify) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "muse_topk M=%zu pos=%d", tokens.size(), start_pos);
        rt_->ts_dump(tag, ms);
    }
    if (d.slots > 1) d.last = std::move(completed);
}

void MuseGlimmerModel::forward_topk_tree(const MuseTreePlan& plan, int start_pos, MuseGlimmerStageState* io,
                                         std::vector<MuseGlimmerTopKRow>& out_rows) {
    auto& d = *impl_;
    const int M = plan.num_nodes;
    if (M <= 0 || M > kMaxVerify) {
        throw std::runtime_error("MuseGlimmer: forward_topk_tree num_nodes=" + std::to_string(M) + " out of range");
    }
    if (!d.can_use_meta_kernels()) {
        throw std::runtime_error("MuseGlimmer: forward_topk_tree requires single-slot non-ZC device-meta kernels");
    }
    std::vector<int32_t> tokens(plan.tokens.data(), plan.tokens.data() + M);
    const bool ts_verify = env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.can_use_fwd_graph(M, /*all_logits=*/true, false, false, io, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, &plan, /*all_logits=*/true,
                                           nullptr, nullptr, &out_rows);
        return;
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_verify) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    plan.fill_step_meta(start_pos, *d.h_step_meta);
    (void)d.run_layers(tokens, start_pos, io, nullptr, nullptr, /*use_meta=*/true, /*recording=*/false);
    (void)d.run_head_and_readback(M, nullptr, /*all_logits=*/true, /*skip_logits=*/false,
                                  nullptr, nullptr, &out_rows);
    if (ts_verify) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "muse_tree_topk M=%d pos=%d", M, start_pos);
        rt_->ts_dump(tag, ms);
    }
}

void MuseGlimmerModel::forward_argmax_tree(const MuseTreePlan& plan, int start_pos, MuseGlimmerStageState* io,
                                           std::vector<int>& out_toks, std::vector<float>* out_vals) {
    auto& d = *impl_;
    const int M = plan.num_nodes;
    if (M <= 0 || M > kMaxVerify) {
        throw std::runtime_error("MuseGlimmer: forward_argmax_tree num_nodes=" + std::to_string(M) + " out of range");
    }
    if (!d.can_use_meta_kernels()) {
        throw std::runtime_error("MuseGlimmer: forward_argmax_tree requires single-slot non-ZC device-meta kernels");
    }
    std::vector<int32_t> tokens(plan.tokens.data(), plan.tokens.data() + M);
    const bool ts_verify = env_flag_on("XE_MG_TS_ALL") && rt_->ts_enabled_;
    if (!ts_verify && d.can_use_fwd_graph(M, /*all_logits=*/true, false, false, io, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, &plan, /*all_logits=*/true,
                                           &out_toks, out_vals, nullptr);
        return;
    }
    std::chrono::steady_clock::time_point ts_t0;
    if (ts_verify) { rt_->ts_begin(); ts_t0 = std::chrono::steady_clock::now(); }
    plan.fill_step_meta(start_pos, *d.h_step_meta);
    (void)d.run_layers(tokens, start_pos, io, nullptr, nullptr, /*use_meta=*/true, /*recording=*/false);
    (void)d.run_head_and_readback(M, nullptr, /*all_logits=*/true, /*skip_logits=*/false,
                                  &out_toks, out_vals, nullptr);
    if (ts_verify) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        rt_->ts_dump("muse_tree_verify", ms);
    }
}

void MuseGlimmerModel::compact_kv_tree(int pos0, const int32_t* path_nodes, int n_commit) {
    impl_->compact_kv_tree(pos0, path_nodes, n_commit);
}

void MuseGlimmerModel::post_verify_commit(int pos0, const int32_t* path_nodes, int n_commit, bool do_compact) {
    impl_->post_verify_commit(pos0, path_nodes, n_commit, do_compact);
}

void MuseGlimmerModel::read_last_logits_row(int row, float* dst_shard) {
    auto& d = *impl_;
    if (le_ < cfg_.num_hidden_layers || !d.d_logits) return;
    const size_t row_b = (size_t)d.v_local * sizeof(float);
    L0Runtime::DmaUnwindGuard guard(*rt_);
    if ((d.last_logits_raw_exl3 && d.lm_head.fmt == MuseQuantFormat::EXL3_MUL1 && !d.lm_head.exl3_parts.empty()) ||
        d.last_logits_raw_bf16) {
        const size_t stride_n = (d.last_logits_raw_exl3 && !d.lm_head.exl3_parts.empty())
                                    ? (size_t)d.lm_head.exl3_parts[0].N
                                    : (size_t)d.v_local;
        const void* raw_src = (d.last_logits_raw_exl3 && !d.lm_head.exl3_parts.empty() &&
                               d.lm_head.exl3_parts[0].N != d.lm_head.N && d.d_logits_exl3_pad != nullptr)
                                  ? d.d_logits_exl3_pad
                                  : d.d_logits;
        rt_->d2h(dst_shard, static_cast<const uint8_t*>(raw_src) + (size_t)row * stride_n * sizeof(float), row_b);
        rt_->sync();
        const float out_mult = (float)cfg_.output_multiplier;
        const float softcap = cfg_.final_logit_softcapping;
        if (out_mult != 1.0f || softcap > 0.0f) {
            for (int i = 0; i < d.v_local; ++i) {
                float v = dst_shard[i] * out_mult;
                if (softcap > 0.0f) v = softcap * std::tanh(v / softcap);
                dst_shard[i] = v;
            }
        }
        return;
    }
    rt_->d2h(dst_shard, static_cast<const uint8_t*>(d.d_logits) + (size_t)row * row_b, row_b);
    rt_->sync();
}

int MuseGlimmerModel::decode_step(int32_t tok, int pos, std::vector<float>* logits) {
    return forward({tok}, pos, logits, false, false);
}

void MuseGlimmerModel::decode_verify_block(const std::vector<int32_t>& tokens, int start_pos,
                                           std::vector<int>& out_argmax, std::vector<float>* all_logits) {
    auto& d = *impl_;
    if (all_logits == nullptr && d.slots == 1 && d.can_use_fwd_graph((int)tokens.size(), true, false, false, nullptr, nullptr, nullptr)) {
        (void)d.run_fwd_graph_and_readback(tokens, start_pos, nullptr, /*all_logits=*/true,
                                           &out_argmax, nullptr, nullptr, 0);
        return;
    }
    auto completed = d.run_layers(tokens, start_pos, nullptr, nullptr);
    (void)d.run_head_and_readback((int)tokens.size(), all_logits, /*all_logits=*/true, /*skip_logits=*/false,
                                  &out_argmax, nullptr, nullptr);
    if (d.slots > 1) d.last = std::move(completed);
}

uint64_t MuseGlimmerModel::global_kv_row_bytes() const {
    if (impl_->slots > 1 || impl_->zc) return 0;
    uint64_t b = 0;
    impl_->for_each_global_kv([&](void*, size_t row_b) { b += row_b; });
    return b;
}

MuseGlimmerModel::GlobalKvRows MuseGlimmerModel::read_global_kv_rows(int first, int last) {
    if (global_kv_row_bytes() == 0 || first < 0 || last <= first || last > opt_.max_seq_len)
        throw std::logic_error("MuseGlimmer: invalid global KV row range");
    GlobalKvRows r;
    r.first = first;
    r.last = last;
    const size_t n = (size_t)(last - first);
    r.data.reset(new uint8_t[n * global_kv_row_bytes()]);
    uint8_t* dst = r.data.get();
    L0Runtime::DmaUnwindGuard guard(*rt_);
    impl_->for_each_global_kv([&](void* buf, size_t row_b) {
        rt_->d2h(dst, static_cast<const uint8_t*>(buf) + (size_t)first * row_b, n * row_b);
        dst += n * row_b;
    });
    rt_->sync();
    return r;
}

void MuseGlimmerModel::write_global_kv_rows(const GlobalKvRows& r, int limit) {
    if (global_kv_row_bytes() == 0 || !r.data) throw std::logic_error("MuseGlimmer: no global KV rows to restore");
    const size_t n = (size_t)(r.last - r.first);
    const int last = std::min(r.last, limit);
    if (last <= r.first) return;
    const uint8_t* src = r.data.get();
    L0Runtime::DmaUnwindGuard guard(*rt_);
    impl_->for_each_global_kv([&](void* buf, size_t row_b) {
        rt_->h2d(static_cast<uint8_t*>(buf) + (size_t)r.first * row_b, src, (size_t)(last - r.first) * row_b); // h2d-batch-synced
        src += n * row_b;
    });
    rt_->sync();
}

MuseGlimmerModel::StagePrefixSnap MuseGlimmerModel::capture_prefix_snapshot() {
    if (impl_->slots > 1) throw std::logic_error("batched snapshots unsupported; use capture_slot_prefix_snapshot");
    return capture_slot_prefix_snapshot(0);
}

MuseGlimmerModel::StagePrefixSnap MuseGlimmerModel::capture_slot_prefix_snapshot(int slot) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    d.drain_post_async();
    rt_->sync();
    const int pos = (d.slots == 1) ? d.cur_pos : d.positions[(size_t)slot];
    const int df_pos = (d.slots == 1) ? d.df.ctx_pos : d.df_positions[(size_t)slot];
    const bool df_valid_snap = d.df.loaded && (d.slots == 1 || df_pos == pos);
    StagePrefixSnap snap;
    snap.lb = lb_;
    snap.le = le_;
    snap.has_dflash = df_valid_snap;
    snap.cur_pos = pos;
    snap.df_ctx_pos = df_valid_snap ? df_pos : 0;

    const size_t swa_row_b = (size_t)d.hkv_local * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const int swa_valid = std::min(pos, cfg_.sliding_window);
    const int swa_start = pos - swa_valid;

    for (const auto& lw : d.layers) {
        if (lw.is_global) continue;
        StagePrefixSnap::SwaRingSnap rs;
        rs.layer_idx = lw.layer_idx;
        rs.valid_rows = swa_valid;
        if (swa_valid > 0) {
            rs.k_ring.resize((size_t)swa_valid * swa_row_b);
            rs.v_ring.resize((size_t)swa_valid * swa_row_b);
        }
        snap.swa_rings.push_back(std::move(rs));
    }

    const size_t df_row_b = df_valid_snap
                                ? ((size_t)d.df.hkv_local * (size_t)d.df.cfg.head_dim * sizeof(uint16_t))
                                : 0;
    const int df_valid = df_valid_snap ? std::min(df_pos, d.df.cfg.sliding_window) : 0;
    const int df_start = df_pos - df_valid;
    if (df_valid_snap) {
        snap.df_rings.resize(d.df.layers.size());
        for (size_t l = 0; l < d.df.layers.size(); ++l) {
            auto& rs = snap.df_rings[l];
            rs.layer_idx = (int)l;
            rs.valid_rows = df_valid;
            if (df_valid > 0) {
                rs.k_ring.resize((size_t)df_valid * df_row_b);
                rs.v_ring.resize((size_t)df_valid * df_row_b);
            }
        }
    }

    // Batched D2H with single final sync()!
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t si = 0;
        for (const auto& lw : d.layers) {
            if (lw.is_global) continue;
            auto& rs = snap.swa_rings[si++];
            const size_t slot_off_b = (size_t)slot * lw.kv_slot_elems * sizeof(uint16_t);
            const uint8_t* kc_base = static_cast<const uint8_t*>(lw.k_cache) + slot_off_b;
            const uint8_t* vc_base = static_cast<const uint8_t*>(lw.v_cache) + slot_off_b;
            int done = 0;
            while (done < swa_valid) {
                const int ring_i = (swa_start + done) % lw.ring_cap;
                const int seg = std::min(swa_valid - done, lw.ring_cap - ring_i);
                const size_t seg_b = (size_t)seg * swa_row_b;
                rt_->d2h(rs.k_ring.data() + (size_t)done * swa_row_b,
                         kc_base + (size_t)ring_i * swa_row_b, seg_b);
                rt_->d2h(rs.v_ring.data() + (size_t)done * swa_row_b,
                         vc_base + (size_t)ring_i * swa_row_b, seg_b);
                done += seg;
            }
        }
        if (df_valid_snap && df_valid > 0) {
            for (size_t l = 0; l < d.df.layers.size(); ++l) {
                const auto& dl = d.df.layers[l];
                auto& rs = snap.df_rings[l];
                const uint8_t* kc_base = static_cast<const uint8_t*>(d.ring(dl.k_cache, slot));
                const uint8_t* vc_base = static_cast<const uint8_t*>(d.ring(dl.v_cache, slot));
                int done = 0;
                while (done < df_valid) {
                    const int ring_i = (df_start + done) % d.df.ring_cap;
                    const int seg = std::min(df_valid - done, d.df.ring_cap - ring_i);
                    const size_t seg_b = (size_t)seg * df_row_b;
                    rt_->d2h(rs.k_ring.data() + (size_t)done * df_row_b,
                             kc_base + (size_t)ring_i * df_row_b, seg_b);
                    rt_->d2h(rs.v_ring.data() + (size_t)done * df_row_b,
                             vc_base + (size_t)ring_i * df_row_b, seg_b);
                    done += seg;
                }
            }
        }
        rt_->sync();
    }
    return snap;
}

void MuseGlimmerModel::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    if (impl_->slots > 1) throw std::logic_error("batched snapshots unsupported; use restore_slot_prefix_snapshot");
    restore_slot_prefix_snapshot(0, snap);
}

void MuseGlimmerModel::restore_slot_prefix_snapshot(int slot, const StagePrefixSnap& snap) {
    auto& d = *impl_;
    if (slot < 0 || slot >= d.slots) throw std::out_of_range("invalid Muse slot");
    d.drain_post_async();
    if (snap.lb != lb_ || snap.le != le_) {
        throw std::runtime_error("MuseGlimmer: prefix snapshot stage layer range mismatch");
    }
    const size_t swa_row_b = (size_t)d.hkv_local * (size_t)cfg_.head_dim * sizeof(uint16_t);
    const size_t df_row_b = d.df.loaded
                                ? ((size_t)d.df.hkv_local * (size_t)d.df.cfg.head_dim * sizeof(uint16_t))
                                : 0;

    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t si = 0;
        for (const auto& lw : d.layers) {
            if (lw.is_global) continue;
            const auto& rs = snap.swa_rings.at(si++);
            const int valid = rs.valid_rows;
            const int start = snap.cur_pos - valid;
            const uint8_t* kp = rs.k_ring.data();
            const uint8_t* vp = rs.v_ring.data();
            const size_t slot_off_b = (size_t)slot * lw.kv_slot_elems * sizeof(uint16_t);
            uint8_t* kc_base = static_cast<uint8_t*>(lw.k_cache) + slot_off_b;
            uint8_t* vc_base = static_cast<uint8_t*>(lw.v_cache) + slot_off_b;
            int done = 0;
            while (done < valid) {
                const int ring_i = (start + done) % lw.ring_cap;
                const int seg = std::min(valid - done, lw.ring_cap - ring_i);
                const size_t seg_b = (size_t)seg * swa_row_b;
                rt_->h2d(kc_base + (size_t)ring_i * swa_row_b,
                         kp + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                rt_->h2d(vc_base + (size_t)ring_i * swa_row_b,
                         vp + (size_t)done * swa_row_b, seg_b); // h2d-batch-synced
                done += seg;
            }
        }
        if (d.df.loaded && snap.has_dflash && snap.df_rings.size() == d.df.layers.size()) {
            for (size_t l = 0; l < d.df.layers.size(); ++l) {
                const auto& dl = d.df.layers[l];
                const auto& rs = snap.df_rings[l];
                const int valid = rs.valid_rows;
                const int start = snap.df_ctx_pos - valid;
                const uint8_t* kp = rs.k_ring.data();
                const uint8_t* vp = rs.v_ring.data();
                uint8_t* kc_base = static_cast<uint8_t*>(d.ring(dl.k_cache, slot));
                uint8_t* vc_base = static_cast<uint8_t*>(d.ring(dl.v_cache, slot));
                int done = 0;
                while (done < valid) {
                    const int ring_i = (start + done) % d.df.ring_cap;
                    const int seg = std::min(valid - done, d.df.ring_cap - ring_i);
                    const size_t seg_b = (size_t)seg * df_row_b;
                    rt_->h2d(kc_base + (size_t)ring_i * df_row_b,
                             kp + (size_t)done * df_row_b, seg_b); // h2d-batch-synced
                    rt_->h2d(vc_base + (size_t)ring_i * df_row_b,
                             vp + (size_t)done * df_row_b, seg_b); // h2d-batch-synced
                    done += seg;
                }
            }
            if (d.slots == 1) d.df.ctx_pos = snap.df_ctx_pos;
            d.df_positions[(size_t)slot] = snap.df_ctx_pos;
        } else if (d.slots > 1) {
            d.df_positions[(size_t)slot] = 0;
        }
        rt_->sync();
    }
    if (d.slots == 1) d.cur_pos = snap.cur_pos;
    d.positions[(size_t)slot] = snap.cur_pos;
}

void MuseGlimmerModel::rollback_kv(int keep_pos) {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    auto& d = *impl_;
    // O(1) zero-copy bit-exact rollback:
    //   - Global KV is linear at [0..keep_pos-1] (future tokens overwrite >= keep_pos).
    //   - SWA ring has ring_cap = sliding_window + prefill_chunk_cap >= sliding_window + 32,
    //     so speculative verify of M <= 16 never overwrote any slot in [keep_pos - sliding_window .. keep_pos - 1]!
    d.cur_pos = std::max(0, keep_pos);
    if (d.df.loaded && d.df.ctx_pos > d.cur_pos) {
        d.df.ctx_pos = d.cur_pos;
    }
}

void MuseGlimmerModel::reset_kv() {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    if (rt_) rt_->sync(); // drain prior prefill transfers before resetting the position
    auto& d = *impl_;
    if (d.zc) d.zc->release_slot(0);
    d.cur_pos = 0;
    d.df.ctx_pos = 0;
    d.df.last_tap_rows = 0;
    d.df.last_tap_pos0 = 0;
    d.df.l2_head.reset();
    d.imm_dirty = false;
}

bool MuseGlimmerModel::has_dflash() const { return impl_->df.loaded; }
int MuseGlimmerModel::dflash_max_k() const { return impl_->df.loaded ? (impl_->df.cfg.block_size - 1) : 0; }
void MuseGlimmerModel::dflash_reset() {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    impl_->df.ctx_pos = 0;
    impl_->df.last_tap_rows = 0;
    impl_->df.last_tap_pos0 = 0;
    impl_->df.l2_head.reset();
}
void MuseGlimmerModel::dflash_observe_tokens(const int32_t* ids, int n) {
    if (impl_->slots > 1) return;
    impl_->df.l2_head.observe(ids, n);
}
namespace {
// Per-kernel GPU timestamps for the DFlash drafter calls: XE_SERVE_TS_PROFILE=1 XE_MG_TS_DRAFT=1.
struct MuseDraftTs {
    L0Runtime* rt; const char* tag; bool on; std::chrono::steady_clock::time_point t0;
    MuseDraftTs(L0Runtime* r, const char* t) : rt(r), tag(t), on(r && r->ts_enabled_ && env_flag_on("XE_MG_TS_DRAFT")) {
        if (on) { rt->ts_begin(); t0 = std::chrono::steady_clock::now(); }
    }
    ~MuseDraftTs() {
        if (!on) return;
        rt->sync();
        rt->ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
};
}  // namespace

void MuseGlimmerModel::dflash_ingest_last(int pos0, int n_rows, int row_offset) {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    MuseDraftTs ts(rt_, "draft_ingest");
    impl_->dflash_ingest_last(pos0, n_rows, row_offset);
}
void MuseGlimmerModel::dflash_ingest_tree_path(int pos0, const int32_t* path_nodes, int n_commit) {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    MuseDraftTs ts(rt_, "draft_ingest_tree");
    impl_->dflash_ingest_tree_path(pos0, path_nodes, n_commit);
}
void MuseGlimmerModel::dflash_ingest_host_taps(int pos0, int n_rows,
                                               const std::vector<std::pair<int, std::vector<uint16_t>>>& taps_host,
                                               int row_offset) {
    if (impl_->slots > 1) throw std::logic_error("single-slot operation unavailable on batch model");
    impl_->dflash_ingest_host_taps(pos0, n_rows, taps_host, row_offset);
}

void MuseGlimmerModel::dflash_propose_shard(int anchor_tok, int anchor_pos, int k,
                                            std::vector<MuseGlimmerTopKRow>& out_unary_shards,
                                            std::vector<uint16_t>& out_mask_hidden) {
    impl_->dflash_propose_shard(anchor_tok, anchor_pos, k, out_unary_shards, out_mask_hidden);
}

int MuseGlimmerModel::dflash_finish_selector(int anchor_tok, int k,
                                             const std::vector<MuseGlimmerTopKRow>& merged_unary,
                                             const std::vector<uint16_t>& mask_hidden,
                                             std::vector<int32_t>& out_drafts,
                                             const SamplingParams* sp, Sampler* sampler,
                                             std::vector<std::vector<int>>* out_q_ids,
                                             std::vector<std::vector<float>>* out_q_probs,
                                     std::vector<float>* out_conf) {
    return impl_->dflash_finish_selector(anchor_tok, k, merged_unary, mask_hidden,
                                         out_drafts, sp, sampler, out_q_ids, out_q_probs, out_conf);
}

int MuseGlimmerModel::dflash_finish_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                         const std::vector<MuseGlimmerTopKRow>& merged_unary,
                                         const std::vector<uint16_t>& mask_hidden,
                                         const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                         uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope) {
    return impl_->dflash_finish_tree(anchor_tok, anchor_pos, k_depth, tree_width,
                                     merged_unary, mask_hidden, sp, tree_temp, use_tree_noise,
                                     seed_key, out_plan, tree_slope);
}

int MuseGlimmerModel::dflash_propose_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                          const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                          uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope) {
    std::vector<MuseGlimmerTopKRow> unary;
    std::vector<uint16_t> sel_h;
    {
        MuseDraftTs ts(rt_, "draft_propose_tree");
        impl_->dflash_propose_shard(anchor_tok, anchor_pos, k_depth, unary, sel_h);
    }
    return impl_->dflash_finish_tree(anchor_tok, anchor_pos, k_depth, tree_width,
                                     unary, sel_h, sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
}

int MuseGlimmerModel::dflash_propose(int anchor_tok, int anchor_pos, int k, std::vector<int32_t>& out_drafts,
                                     const SamplingParams* sp, Sampler* sampler,
                                     std::vector<std::vector<int>>* out_q_ids,
                                     std::vector<std::vector<float>>* out_q_probs,
                                     std::vector<float>* out_conf) {
    std::vector<MuseGlimmerTopKRow> unary;
    std::vector<uint16_t> sel_h;
    {
        MuseDraftTs ts(rt_, "draft_propose");
        impl_->dflash_propose_shard(anchor_tok, anchor_pos, k, unary, sel_h);
    }
    return impl_->dflash_finish_selector(anchor_tok, k, unary, sel_h, out_drafts, sp, sampler, out_q_ids, out_q_probs, out_conf);
}

std::string MuseGlimmerModel::dflash_stats() const {
    const auto& df = impl_->df;
    if (!df.loaded) return "dflash=off";
    char buf[192];
    std::snprintf(buf, sizeof(buf), "dflash2(B=%d,fmt=%s,tp=%d) calls=%llu proposed=%llu",
                  df.cfg.block_size, muse_quant_format_name(df.cfg.quant_format),
                  df.tp_sharded ? impl_->opt.tp_size : 1,
                  (unsigned long long)df.calls_total, (unsigned long long)df.proposed_total);
    std::string out(buf);
    if (df.l2_head.ready) {
        out += " ";
        out += df.l2_head.stats();
    } else if (df.w4_head.ready) {
        char wb[96];
        std::snprintf(wb, sizeof(wb), " w4_head=on(%.1fMiB)",
                      (double)(df.w4_head.w_bytes + df.w4_head.sc_bytes) / (1024.0 * 1024.0));
        out += wb;
    }
    return out;
}

void MuseGlimmerModel::link_producer_slot(int slot, MuseGlimmerModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    const int s = slot & 1;
    impl_->next_stage = next;
    impl_->out_link_ready[s] = ready;
    impl_->out_link_free[s] = free_ev;
}

void MuseGlimmerModel::link_consumer_slot(int slot, const L0Runtime* /*peer*/, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    const int s = slot & 1;
    impl_->in_link_ready[s] = ready;
    impl_->in_link_free[s] = free_ev;
    const size_t inbox_bytes = (size_t)kMaxVerify * (size_t)cfg_.hidden_size * sizeof(uint16_t);
    if (!impl_->link_inbox_dev[s]) {
        const size_t alloc_b = std::max(inbox_bytes, impl_->link_inbox_bytes);
        impl_->link_inbox_dev[s] = rt_->alloc_device_peer(alloc_b);
        if (impl_->link_inbox_bytes == 0) impl_->link_inbox_bytes = alloc_b;
    }
}

bool MuseGlimmerModel::ensure_link_inbox(size_t bytes) {
    if (bytes == 0) return true;
    if (impl_->link_inbox_dev[0] != nullptr && impl_->link_inbox_dev[1] != nullptr &&
        bytes <= impl_->link_inbox_bytes) {
        return true;
    }
    rt_->sync();
    for (int s = 0; s < 2; ++s) {
        if (impl_->link_inbox_dev[s] != nullptr) {
            rt_->free_device(impl_->link_inbox_dev[s], impl_->link_inbox_bytes);
            impl_->link_inbox_dev[s] = nullptr;
        }
    }
    impl_->link_inbox_bytes = 0;
    const size_t alloc_b = std::max(bytes, (size_t)kMaxVerify * (size_t)cfg_.hidden_size * sizeof(uint16_t));
    try {
        impl_->link_inbox_dev[0] = rt_->alloc_device_peer(alloc_b);
        impl_->link_inbox_dev[1] = rt_->alloc_device_peer(alloc_b);
        impl_->link_inbox_bytes = alloc_b;
        return true;
    } catch (...) {
        for (int s = 0; s < 2; ++s) {
            if (impl_->link_inbox_dev[s] != nullptr) {
                try { rt_->free_device(impl_->link_inbox_dev[s], alloc_b); } catch (...) {}
                impl_->link_inbox_dev[s] = nullptr;
            }
        }
        impl_->link_inbox_bytes = 0;
        return false;
    }
}

void MuseGlimmerModel::link_reset() {
    for (int s = 0; s < 2; ++s) {
        if (impl_->in_link_ready[s]) rt_->event_host_reset(impl_->in_link_ready[s]);
        if (impl_->out_link_ready[s]) rt_->event_host_reset(impl_->out_link_ready[s]);
        if (impl_->in_link_free[s]) ze_check(zeEventHostSignal(impl_->in_link_free[s]), "zeEventHostSignal(mg_in_free)");
        if (impl_->out_link_free[s]) ze_check(zeEventHostSignal(impl_->out_link_free[s]), "zeEventHostSignal(mg_out_free)");
    }
}

bool MuseGlimmerModel::link_inbox_ready(size_t bytes, int slot) const {
    const int s = slot & 1;
    return impl_->link_inbox_dev[s] != nullptr && bytes <= impl_->link_inbox_bytes;
}

void MuseGlimmerModel::link_tp_peers() { impl_->link_tp_peers(); }
float MuseGlimmerModel::last_argmax_val() const { return impl_->last_argmax_v; }
int MuseGlimmerModel::vocab_shard_offset() const { return impl_->v_off; }

std::string MuseGlimmerModel::describe() const {
    char buf[256];
    const double kv_gib = (impl_->kv_vram_bytes + (impl_->zc && impl_->zc->table ? impl_->zc->table->stats().pool_vram_bytes : 0ULL)) / 1073741824.0;
    const char* fmt_name = impl_->xefitq
                               ? (impl_->xefitq->is_v4p1 ? "KroQ" : "KroQ-v4.0")
                               : muse_quant_format_name(cfg_.quant_format);
    std::snprintf(buf, sizeof(buf),
                  "gpu%d[%s] layers=%d..%d fmt=%s kv=%s tp=%d/%d weights=%.2fGiB kv=%.2fGiB %s",
                  opt_.device, rt_->device_name_.c_str(), lb_, le_,
                  fmt_name,
                  impl_->zc ? "bf16_zc_paged" : (opt_.kv_quant == MuseKvQuant::Q4 ? "q4_global" : "bf16"),
                  opt_.tp_rank, opt_.tp_size,
                  impl_->weight_vram_bytes / 1073741824.0,
                  kv_gib,
                  impl_->df.loaded ? "dflash=on" : "dflash=off");
    return buf;
}

// ============================================================================================================
// MuseGlimmerPipeline
// ============================================================================================================

MuseGlimmerPipeline::MuseGlimmerPipeline(const std::string& model_dir, const MuseGlimmerPipelineOptions& opt)
    : opt_(opt) {
    bool is_xefitq = false;
    bool is_xefitq_v4p1 = false;
    const MuseGlimmerConfig cfg = load_muse_config_with_xefitq(model_dir, is_xefitq, is_xefitq_v4p1);
    std::vector<int> devs = opt_.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int i = 0; i < nd; ++i) devs.push_back(i);
        if (devs.empty()) devs = {opt_.model.device};
    }

    // --tp 2 across 2 GPUs
    if (opt_.tp > 1) {
        if (opt_.tp != 2 || devs.size() < 2) {
            throw std::runtime_error("MuseGlimmer --tp 2 requires at least 2 Level Zero GPUs");
        }
        tp_mode_ = true;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[0]));
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[1], runtimes_[0]->context_));
        if (opt_.force_spirv) {
            runtimes_[0]->force_spirv_ = true;
            runtimes_[1]->force_spirv_ = true;
        }
        const bool no_p2p = env_flag_on("XE_TP_NO_P2P");
        tp_peer_.size = 2;
        tp_peer_.p2p = !no_p2p && L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1]) &&
                       L0Runtime::can_access_peer(*runtimes_[1], *runtimes_[0]);
        tp_workers_ = std::make_unique<StageWorkerPool>(2, &tp_peer_);

        for (int r = 0; r < 2; ++r) {
            MuseGlimmerOptions mo = opt_.model;
            mo.device = devs[(size_t)r];
            mo.layer_begin = 0;
            mo.layer_end = cfg.num_hidden_layers;
            mo.tp_size = 2;
            mo.tp_rank = r;
            mo.tp_peer = &tp_peer_;
            stages_.push_back(std::make_unique<MuseGlimmerModel>(*runtimes_[(size_t)r], model_dir, mo));
        }
        stages_[0]->link_tp_peers();
        stages_[1]->link_tp_peers();
        return;
    }

    // General N-stage --pp auto / --pp 1..8+ across available GPUs
    int n_stages = opt_.pp;
    std::vector<int> kroq_auto_cuts;
    if (n_stages <= 0) {
        auto probed = L0Runtime::probe_devices();
        bool is_kroq_census = false;
        PPCensus kc;
        if (is_xefitq) {
            try { kc = kroq_pp_census_dir(model_dir, &is_kroq_census); } catch (...) { is_kroq_census = false; }
        }
        if (is_kroq_census && (int)kc.layer_bytes.size() == cfg.num_hidden_layers) {
            if (!opt_.model.dflash_dir.empty()) kc.back_extra += (2ULL << 30);
            std::vector<PPDevice> cand;
            cand.reserve(devs.size());
            for (int d_id : devs) {
                const uint64_t vb = (d_id >= 0 && d_id < (int)probed.size() && probed[(size_t)d_id].vram_bytes > 0)
                    ? probed[(size_t)d_id].vram_bytes : (16ULL << 30);
                cand.push_back({d_id, vb, 0});
            }
            const PPPlan plan = pp_auto_plan(kc, cand, PPCacheMode::Off);
            n_stages = plan.pp();
            devs = plan.devices;
            kroq_auto_cuts = plan.bounds;
        } else {
            // Estimate total weight + KV bytes and choose minimum stages that fit comfortably across available GPUs.
            const double bpw = (cfg.quant_format == MuseQuantFormat::BF16) ? 2.0 : 0.54;
            const uint64_t layer_params =
                (uint64_t)cfg.hidden_size * ((uint64_t)cfg.num_attention_heads * (uint64_t)cfg.head_dim * 3ULL +
                                             (uint64_t)cfg.num_key_value_heads * (uint64_t)cfg.head_dim * 2ULL +
                                             (uint64_t)cfg.intermediate_size * 3ULL);
            const uint64_t total_w = (uint64_t)((double)(layer_params * (uint64_t)cfg.num_hidden_layers +
                                                         2ULL * (uint64_t)cfg.vocab_size * (uint64_t)cfg.hidden_size) * bpw) +
                                     (opt_.model.dflash_dir.empty() ? 0ULL : (2ULL << 30));
            uint64_t min_vram = UINT64_MAX;
            for (int d_id : devs) {
                if (d_id >= 0 && d_id < (int)probed.size() && probed[(size_t)d_id].vram_bytes > 0) {
                    min_vram = std::min(min_vram, probed[(size_t)d_id].vram_bytes);
                }
            }
            const uint64_t usable = (min_vram != UINT64_MAX && min_vram > (3ULL << 30))
                                        ? ((min_vram - (2ULL << 30)) * 88ULL / 100ULL)
                                        : (12ULL << 30);
            const uint64_t needed = (total_w + usable - 1ULL) / std::max<uint64_t>(1ULL, usable);
            n_stages = (int)std::min<uint64_t>(std::max<uint64_t>(1ULL, needed),
                                               (uint64_t)std::min((int)devs.size(), cfg.num_hidden_layers));
        }
    }
    n_stages = std::max(1, std::min(n_stages, (int)std::min((int)devs.size(), cfg.num_hidden_layers)));

    // Shared Level Zero context across pipeline stages for GPU-Direct P2P handoff
    for (int s = 0; s < n_stages; ++s) {
        ze_context_handle_t shared_ctx = (s == 0) ? nullptr : runtimes_[0]->context_;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)s], shared_ctx));
        if (opt_.force_spirv) runtimes_.back()->force_spirv_ = true;
    }

    // Balance decoder layers across N stages (reserving slightly fewer layers on last stage for lm_head + DFlash-2)
    std::vector<int> cuts;
    if ((int)kroq_auto_cuts.size() == n_stages + 1) {
        cuts = std::move(kroq_auto_cuts);
    } else if (n_stages == 1) {
        cuts = {0, cfg.num_hidden_layers};
    } else {
        cuts.assign(1, 0);
        const int tail_penalty = opt_.model.dflash_dir.empty() ? 3 : 8;
        const int head_penalty = 2;
        const int total_cost = cfg.num_hidden_layers + head_penalty + tail_penalty;
        int acc = head_penalty;
        int next_s = 1;
        for (int l = 0; l < cfg.num_hidden_layers && next_s < n_stages; ++l) {
            acc += 1;
            if (acc >= (total_cost * next_s) / n_stages) {
                cuts.push_back(l + 1);
                ++next_s;
            }
        }
        while ((int)cuts.size() < n_stages) cuts.push_back(cfg.num_hidden_layers);
        cuts.push_back(cfg.num_hidden_layers);
    }

    for (int s = 0; s < n_stages; ++s) {
        MuseGlimmerOptions mo = opt_.model;
        mo.device = devs[(size_t)s];
        mo.layer_begin = cuts[(size_t)s];
        mo.layer_end = cuts[(size_t)(s + 1)];
        stages_.push_back(std::make_unique<MuseGlimmerModel>(*runtimes_[(size_t)s], model_dir, mo));
    }

    if (n_stages >= 2) {
        peer_p2p_ = setup_link();
        pp_workers_ = std::make_unique<StageWorkerPool>(n_stages);
    }
}

MuseGlimmerPipeline::~MuseGlimmerPipeline() {
    tp_workers_.reset();
    pp_workers_.reset();
    for (auto& r : runtimes_) if (r) r->sync();
    release_pinned();
    for (auto ev : link_ready_evs_) if (ev) zeEventDestroy(ev);
    for (auto ev : link_free_evs_) if (ev) zeEventDestroy(ev);
    for (auto pool : link_pools_) if (pool) zeEventPoolDestroy(pool);
    stages_.clear();
    // Destroy runtimes in REVERSE order (runtimes_[1..N-1] borrow runtimes_[0]->context_)!
    while (!runtimes_.empty()) runtimes_.pop_back();
}

bool MuseGlimmerPipeline::setup_link() {
    const size_t n = stages_.size();
    link_p2p_.assign(n > 1 ? n - 1 : 0, 0);
    if (n < 2 || env_flag_on("XE_TP_NO_P2P")) return false;
    bool any_p2p = false;
    for (size_t s = 0; s + 1 < n; ++s) {
        if (!L0Runtime::can_access_peer(*runtimes_[s], *runtimes_[s + 1])) continue;
        // CrossDevice pool (n_devs=0, devs=nullptr) is visible to BOTH producer and consumer GPUs!
        L0Runtime::EventPoolHandle ep{};
        try {
            ep = runtimes_[s]->create_event_pool(4, L0Runtime::EventScope::CrossDevice);
        } catch (...) {
            continue;
        }
        link_pools_.push_back(ep.pool);
        for (int slot = 0; slot < 2; ++slot) {
            ze_event_handle_t ready = ep.events[(size_t)(2 * slot)];
            ze_event_handle_t free_ev = ep.events[(size_t)(2 * slot + 1)];
            ze_check(zeEventHostSignal(free_ev), "zeEventHostSignal(mg_link_free)");
            stages_[s + 1]->link_consumer_slot(slot, runtimes_[s].get(), ready, free_ev);
            stages_[s]->link_producer_slot(slot, stages_[s + 1].get(), ready, free_ev);
            link_ready_evs_.push_back(ready);
            link_free_evs_.push_back(free_ev);
        }
        link_p2p_[s] = 1;
        any_p2p = true;
    }
    return any_p2p;
}

void MuseGlimmerPipeline::ensure_decode_pinned(size_t elems, size_t n_bufs) {
    if (decode_pinned_.size() >= n_bufs && decode_pinned_elems_ >= elems) return;
    release_pinned();
    decode_pinned_.resize(n_bufs, nullptr);
    for (size_t i = 0; i < n_bufs; ++i) {
        decode_pinned_[i] = runtimes_[0]->alloc_host(elems * sizeof(uint16_t));
    }
    decode_pinned_elems_ = elems;
}

void MuseGlimmerPipeline::release_pinned() {
    if (!runtimes_.empty()) {
        for (void* p : decode_pinned_) {
            if (p) runtimes_[0]->free_host(p);
        }
    }
    decode_pinned_.clear();
    decode_pinned_elems_ = 0;
}

void MuseGlimmerPipeline::tp_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    tp_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

int MuseGlimmerPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                                 bool all_logits, bool skip_logits,
                                 const MuseGlimmerVisionContext* vision) {
    if (tp_mode_) {
        const int nrows = all_logits ? (int)tokens.size() : 1;
        if (logits != nullptr && !skip_logits) {
            logits->resize((size_t)nrows * (size_t)config().vocab_size);
        }
        int tok0 = -1, tok1 = -1;
        tp_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits, vision); },
            [&] { tok1 = stages_[1]->forward(tokens, pos, logits, all_logits, skip_logits, vision); });
        if (skip_logits) return -1;
        return (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
    }
    if (stages_.size() == 1) {
        return stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits, vision);
    }
    const size_t elems = tokens.size() * (size_t)config().hidden_size;
    ensure_decode_pinned(elems);
    MuseGlimmerStageState io;
    io.start_pos = pos;
    io.hidden_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.hidden_pinned_elems = decode_pinned_elems_;
    int tok = -1;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const bool last = (s + 1 == stages_.size());
        tok = stages_[s]->forward_stage(tokens, pos, &io, last ? logits : nullptr,
                                        last ? all_logits : false, last ? skip_logits : true, nullptr,
                                        (s == 0) ? vision : nullptr);
    }
    last_pp_taps_ = std::move(io.taps_host);
    if (skip_logits && !runtimes_.empty()) runtimes_.back()->sync();
    return tok;
}

int MuseGlimmerPipeline::decode_step(int32_t tok, int pos, std::vector<float>* logits) {
    return forward({tok}, pos, logits, false, false);
}

void MuseGlimmerPipeline::decode_verify_block(const std::vector<int32_t>& tokens, int pos,
                                              std::vector<int>& out_argmax, std::vector<float>* all_logits) {
    if (all_logits == nullptr) {
        forward_argmax_rows(tokens, pos, out_argmax);
        return;
    }
    (void)forward(tokens, pos, all_logits, /*all_logits=*/true, /*skip_logits=*/false);
    const int nrows = (int)tokens.size();
    const int V = config().vocab_size;
    out_argmax.resize((size_t)nrows);
    for (int r = 0; r < nrows; ++r) {
        const float* row = all_logits->data() + (size_t)r * (size_t)V;
        int best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(row[v]) && row[v] > bv) { bv = row[v]; best = v; }
        }
        out_argmax[(size_t)r] = best;
    }
}

void MuseGlimmerPipeline::forward_argmax_rows(const std::vector<int32_t>& tokens, int pos,
                                              std::vector<int>& out_toks) {
    if (tp_mode_) {
        std::vector<int> t0, t1;
        std::vector<float> v0, v1;
        tp_parallel(
            [&] { stages_[0]->forward_argmax_rows(tokens, pos, nullptr, t0, &v0); },
            [&] { stages_[1]->forward_argmax_rows(tokens, pos, nullptr, t1, &v1); });
        out_toks.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) {
            out_toks[i] = (v1[i] > v0[i]) ? t1[i] : t0[i];
        }
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_toks, nullptr);
        return;
    }
    const size_t elems = tokens.size() * (size_t)config().hidden_size;
    ensure_decode_pinned(elems);
    MuseGlimmerStageState io;
    io.start_pos = pos;
    io.hidden_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.hidden_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr);
    }
    stages_.back()->forward_argmax_rows(tokens, pos, &io, out_toks, nullptr);
    last_pp_taps_ = std::move(io.taps_host);
}

void MuseGlimmerPipeline::forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                                       std::vector<MuseGlimmerTopKRow>& out_rows,
                                       const MuseGlimmerVisionContext* vision) {
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> r0, r1;
        tp_parallel(
            [&] { stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, r0, vision); },
            [&] { stages_[1]->forward_topk(tokens, pos, nullptr, all_rows, r1, vision); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, out_rows, vision);
        return;
    }
    const size_t elems = tokens.size() * (size_t)config().hidden_size;
    ensure_decode_pinned(elems);
    MuseGlimmerStageState io;
    io.start_pos = pos;
    io.hidden_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.hidden_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr, (s == 0) ? vision : nullptr);
    }
    stages_.back()->forward_topk(tokens, pos, &io, all_rows, out_rows, nullptr);
    last_pp_taps_ = std::move(io.taps_host);
}

int MuseGlimmerPipeline::chunk_limit() const { return stages_.at(0)->chunk_limit(); }
int MuseGlimmerPipeline::slot_pos(int slot) const { return stages_.at(0)->slot_pos(slot); }
void MuseGlimmerPipeline::reset_slot_kv(int slot) {
    for (auto& st : stages_) st->reset_slot_kv(slot);
}
bool MuseGlimmerPipeline::kv_zc_enabled() const { return stages_.at(0)->kv_zc_enabled(); }
size_t MuseGlimmerPipeline::zc_try_attach_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int sys_prefix_tokens) {
    if (!tp_mode_) return stages_.at(0)->zc_try_attach_prefix(slot, prompt_tokens, sys_prefix_tokens);
    size_t h0 = 0, h1 = 0;
    tp_parallel(
        [&] { h0 = stages_[0]->zc_try_attach_prefix(slot, prompt_tokens, sys_prefix_tokens); },
        [&] { h1 = stages_[1]->zc_try_attach_prefix(slot, prompt_tokens, sys_prefix_tokens); });
    return std::min(h0, h1);
}
void MuseGlimmerPipeline::zc_publish_prefix(int slot, const std::vector<int32_t>& prompt_tokens, int full_end_tokens) {
    if (!tp_mode_) { stages_.at(0)->zc_publish_prefix(slot, prompt_tokens, full_end_tokens); return; }
    tp_parallel(
        [&] { stages_[0]->zc_publish_prefix(slot, prompt_tokens, full_end_tokens); },
        [&] { stages_[1]->zc_publish_prefix(slot, prompt_tokens, full_end_tokens); });
}
void MuseGlimmerPipeline::zc_prepare_slot_write(int slot, int start_pos, int end_pos) {
    if (!tp_mode_) { stages_.at(0)->zc_prepare_slot_write(slot, start_pos, end_pos); return; }
    tp_parallel(
        [&] { stages_[0]->zc_prepare_slot_write(slot, start_pos, end_pos); },
        [&] { stages_[1]->zc_prepare_slot_write(slot, start_pos, end_pos); });
}
void MuseGlimmerPipeline::zc_release_slot(int slot) {
    if (!tp_mode_) { stages_.at(0)->zc_release_slot(slot); return; }
    tp_parallel(
        [&] { stages_[0]->zc_release_slot(slot); },
        [&] { stages_[1]->zc_release_slot(slot); });
}
uint64_t MuseGlimmerPipeline::zc_cache_bytes() const {
    uint64_t b = 0;
    for (const auto& st : stages_) b += st->zc_cache_bytes();
    return b;
}
void MuseGlimmerPipeline::zc_log_stats(const char* tag) const {
    stages_.at(0)->zc_log_stats(tag);
}
void MuseGlimmerPipeline::layout(std::vector<Span> spans) {
    if (tp_mode_) {
        auto spans1 = spans;
        stages_[0]->layout(std::move(spans));
        stages_[1]->layout(std::move(spans1));
        return;
    }
    stages_.at(0)->layout(std::move(spans));
}
void MuseGlimmerPipeline::prefill_batch(Span part, const std::vector<int32_t>& ids, int total,
                                        std::vector<MuseGlimmerTopKRow>& rows,
                                        const MuseGlimmerVisionContext* vision,
                                        bool capture_dflash_full,
                                        int dflash_target_pos) {
    if (!tp_mode_) {
        stages_.at(0)->prefill_batch(part, ids, total, rows, vision, capture_dflash_full, dflash_target_pos);
        return;
    }
    stages_[0]->validate_prefill_batch(part, ids, total);
    const int end = part.position + part.rows;
    layout({part});
    if (end == total) {
        forward_topk(ids, part.position, false, rows, vision);
    } else {
        rows.clear();
        tp_parallel(
            [&] {
                L0Runtime::DmaUnwindGuard guard(*runtimes_[0]);
                stages_[0]->forward(ids, part.position, nullptr, false, true, vision);
                stages_[0]->sync_device();
            },
            [&] {
                L0Runtime::DmaUnwindGuard guard(*runtimes_[1]);
                stages_[1]->forward(ids, part.position, nullptr, false, true, vision);
                stages_[1]->sync_device();
            });
    }
    tp_parallel(
        [&] { stages_[0]->finish_prefill_batch(part, total, capture_dflash_full, dflash_target_pos); },
        [&] { stages_[1]->finish_prefill_batch(part, total, capture_dflash_full, dflash_target_pos); });
    if (has_dflash()) stages_[0]->dflash_observe_tokens(ids.data(), (int)ids.size());
}
void MuseGlimmerPipeline::prefill_batch_multi(const std::vector<PrefillSpanReq>& reqs,
                                              const std::vector<int32_t>& ids,
                                              std::vector<MuseGlimmerTopKRow>& fin_rows,
                                              std::vector<int>& fin_indices) {
    if (!tp_mode_) {
        stages_.at(0)->prefill_batch_multi(reqs, ids, fin_rows, fin_indices);
        return;
    }
    stages_[0]->validate_prefill_batch_multi(reqs, ids);
    std::vector<MuseGlimmerTopKRow> r0, r1;
    std::vector<int> i0, i1;
    tp_parallel(
        [&] { stages_[0]->forward_prefill_multi(reqs, ids, r0, i0); },
        [&] { stages_[1]->forward_prefill_multi(reqs, ids, r1, i1); });
    fin_indices = std::move(i0);
    fin_rows.resize(r0.size());
    for (size_t k = 0; k < r0.size(); ++k) fin_rows[k] = merge_tp2_topk_row(r0[k], r1[k]);
    tp_parallel(
        [&] { stages_[0]->finish_prefill_batch_multi(reqs); },
        [&] { stages_[1]->finish_prefill_batch_multi(reqs); });
    if (has_dflash()) stages_[0]->dflash_observe_tokens(ids.data(), (int)ids.size());
}
void MuseGlimmerPipeline::propose_batch(const std::vector<Proposal>& jobs) {
    if (jobs.empty()) return;
    if (!tp_mode_) {
        stages_.at(0)->propose_batch(jobs);
        return;
    }
    (void)stages_[0]->validate_propose_batch(jobs);
    const int blk = has_dflash() ? 16 : 16;
    std::vector<MuseGlimmerTopKRow> u0, u1;
    std::vector<uint16_t> h0, h1;
    size_t i = 0;
    while (i < jobs.size()) {
        size_t j = i;
        int chunk_rows = 0;
        while (j < jobs.size() && chunk_rows + jobs[j].span.rows <= blk) {
            chunk_rows += jobs[j].span.rows;
            ++j;
        }
        std::vector<Proposal> chunk(jobs.begin() + (ptrdiff_t)i, jobs.begin() + (ptrdiff_t)j);
        tp_parallel(
            [&] { stages_[0]->propose_batch_shard(chunk, chunk_rows, u0, h0); },
            [&] { stages_[1]->propose_batch_shard(chunk, chunk_rows, u1, h1); });
        std::vector<MuseGlimmerTopKRow> merged(u0.size());
        for (size_t k = 0; k < u0.size(); ++k) merged[k] = merge_tp2_topk_row(u0[k], u1[k]);
        stages_[0]->finish_batch_selector(chunk, merged, h0);
        i = j;
    }
}
void MuseGlimmerPipeline::commit_batch(const std::vector<int>& counts) {
    if (!tp_mode_) { stages_.at(0)->commit_batch(counts); return; }
    tp_parallel(
        [&] { stages_[0]->commit_batch(counts); },
        [&] { stages_[1]->commit_batch(counts); });
}
bool MuseGlimmerPipeline::can_sam_tree() const {
    if (tp_mode_) return stages_.size() == 2 && stages_[0]->can_sam_tree() && stages_[1]->can_sam_tree();
    return stages_.size() == 1 && stages_[0]->can_sam_tree();
}
bool MuseGlimmerPipeline::can_spec_tree() const {
    if (tp_mode_) return stages_.size() == 2 && stages_[0]->can_spec_tree() && stages_[1]->can_spec_tree();
    return stages_.size() == 1 && stages_[0]->can_spec_tree();
}
int MuseGlimmerPipeline::dflash_propose_tree_slot(int slot, int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                                  const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                                  uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope) {
    if (!has_dflash() || k_depth <= 0 || tree_width <= 0) {
        out_plan.init_root(anchor_tok);
        return out_plan.num_nodes;
    }
    const int k_clamped = std::min(k_depth, std::min(dflash_max_k(), max_seq_len() - anchor_pos - 2));
    if (k_clamped <= 0) {
        out_plan.init_root(anchor_tok);
        return out_plan.num_nodes;
    }
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> u0, u1;
        std::vector<uint16_t> sel_h0, sel_h1;
        tp_parallel(
            [&] { stages_[0]->dflash_propose_shard_slot(slot, anchor_tok, anchor_pos, k_clamped, u0, sel_h0); },
            [&] { stages_[1]->dflash_propose_shard_slot(slot, anchor_tok, anchor_pos, k_clamped, u1, sel_h1); });
        std::vector<MuseGlimmerTopKRow> merged((size_t)k_clamped);
        for (int e = 0; e < k_clamped; ++e) merged[(size_t)e] = merge_tp2_topk_row(u0[(size_t)e], u1[(size_t)e]);
        return stages_[0]->dflash_finish_tree(anchor_tok, anchor_pos, k_clamped, tree_width,
                                              merged, sel_h0, sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
    }
    if (stages_.size() == 1) {
        return stages_[0]->dflash_propose_tree_slot(slot, anchor_tok, anchor_pos, k_clamped, tree_width,
                                                    sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
    }
    throw std::runtime_error("MuseGlimmer: dflash_propose_tree_slot requires 1x GPU or --tp 2");
}
void MuseGlimmerPipeline::forward_topk_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                                 std::vector<MuseGlimmerTopKRow>& out_rows) {
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> r0, r1;
        tp_parallel(
            [&] { stages_[0]->forward_topk_tree_slot(slot, plan, start_pos, r0); },
            [&] { stages_[1]->forward_topk_tree_slot(slot, plan, start_pos, r1); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk_tree_slot(slot, plan, start_pos, out_rows);
        return;
    }
    throw std::runtime_error("MuseGlimmer: forward_topk_tree_slot requires 1x GPU or --tp 2");
}
void MuseGlimmerPipeline::forward_argmax_tree_slot(int slot, const MuseTreePlan& plan, int start_pos,
                                                   std::vector<int>& out_toks) {
    if (tp_mode_) {
        std::vector<int> t0, t1;
        std::vector<float> v0, v1;
        tp_parallel(
            [&] { stages_[0]->forward_argmax_tree_slot(slot, plan, start_pos, t0, &v0); },
            [&] { stages_[1]->forward_argmax_tree_slot(slot, plan, start_pos, t1, &v1); });
        out_toks.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) {
            out_toks[i] = (v1[i] > v0[i]) ? t1[i] : t0[i];
        }
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_argmax_tree_slot(slot, plan, start_pos, out_toks, nullptr);
        return;
    }
    throw std::runtime_error("MuseGlimmer: forward_argmax_tree_slot requires 1x GPU or --tp 2");
}
void MuseGlimmerPipeline::forward_topk_slot(int slot, const std::vector<int32_t>& tokens, int start_pos,
                                            bool all_rows, std::vector<MuseGlimmerTopKRow>& out_rows) {
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> r0, r1;
        tp_parallel(
            [&] { stages_[0]->forward_topk_slot(slot, tokens, start_pos, all_rows, r0); },
            [&] { stages_[1]->forward_topk_slot(slot, tokens, start_pos, all_rows, r1); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk_slot(slot, tokens, start_pos, all_rows, out_rows);
        return;
    }
    throw std::runtime_error("MuseGlimmer: forward_topk_slot requires 1x GPU or --tp 2");
}
void MuseGlimmerPipeline::post_verify_commit_slot(int slot, int pos0, const int32_t* path_nodes,
                                                  int n_commit, bool do_compact) {
    if (n_commit <= 0 || path_nodes == nullptr) return;
    if (tp_mode_) {
        tp_parallel(
            [&] { stages_[0]->post_verify_commit_slot(slot, pos0, path_nodes, n_commit, do_compact); },
            [&] { stages_[1]->post_verify_commit_slot(slot, pos0, path_nodes, n_commit, do_compact); });
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->post_verify_commit_slot(slot, pos0, path_nodes, n_commit, do_compact);
        return;
    }
    throw std::runtime_error("MuseGlimmer: post_verify_commit_slot requires 1x GPU or --tp 2");
}
void MuseGlimmerPipeline::set_slot_position(int slot, int pos) {
    if (tp_mode_) {
        stages_[0]->set_slot_position(slot, pos);
        stages_[1]->set_slot_position(slot, pos);
    } else {
        stages_.at(0)->set_slot_position(slot, pos);
    }
}
int MuseGlimmerPipeline::dflash_sliding_window() const {
    return tp_mode_ ? stages_[0]->dflash_sliding_window() : stages_.back()->dflash_sliding_window();
}
size_t MuseGlimmerPipeline::estimate_slot_snapshot_bytes(int len) const {
    size_t tot = 0;
    for (const auto& st : stages_) tot += st->estimate_slot_rank_bytes(len);
    return tot;
}
std::shared_ptr<MuseSlotSnapshot> MuseGlimmerPipeline::capture_slot_snapshot(
    int slot, int len,
    std::vector<int32_t> tokens,
    std::vector<MuseImageTag> image_tags,
    const MuseSlotSnapshot* donor,
    int donor_common,
    uint64_t* out_d2h_bytes) {
    auto snap = std::make_shared<MuseSlotSnapshot>();
    snap->tokens = std::move(tokens);
    snap->image_tags = std::move(image_tags);
    snap->has_dflash = has_dflash();
    snap->swa_window = config().sliding_window;
    snap->df_window = dflash_sliding_window();
    snap->ranks.resize(stages_.size());
    const bool donor_ok = donor && donor->ranks.size() == stages_.size();
    uint64_t d2h_total = 0;
    if (tp_mode_) {
        uint64_t b0 = 0, b1 = 0;
        tp_parallel(
            [&] {
                snap->ranks[0] = stages_[0]->capture_slot_rank(
                    slot, len, donor_ok ? &donor->ranks[0] : nullptr, donor_common, &b0);
            },
            [&] {
                snap->ranks[1] = stages_[1]->capture_slot_rank(
                    slot, len, donor_ok ? &donor->ranks[1] : nullptr, donor_common, &b1);
            });
        d2h_total = b0 + b1;
    } else {
        for (size_t s = 0; s < stages_.size(); ++s) {
            uint64_t bs = 0;
            snap->ranks[s] = stages_[s]->capture_slot_rank(
                slot, len, donor_ok ? &donor->ranks[s] : nullptr, donor_common, &bs);
            d2h_total += bs;
        }
    }
    if (out_d2h_bytes) *out_d2h_bytes = d2h_total;
    return snap;
}
bool MuseGlimmerPipeline::restore_slot_snapshot(int slot, const MuseSlotSnapshot& snap,
                                                int restore_len, int skip_global_prefix,
                                                uint64_t* out_h2d_bytes, std::string* out_why) {
    const int target_len = (restore_len < 0) ? snap.len() : restore_len;
    if (snap.ranks.size() != stages_.size()) {
        if (out_why) *out_why = "stage_count_mismatch";
        return false;
    }
    uint64_t h2d_total = 0;
    if (tp_mode_) {
        bool ok0 = false, ok1 = false;
        uint64_t b0 = 0, b1 = 0;
        std::string w0, w1;
        tp_parallel(
            [&] { ok0 = stages_[0]->restore_slot_rank(slot, snap.ranks[0], target_len, skip_global_prefix, &b0, &w0); },
            [&] { ok1 = stages_[1]->restore_slot_rank(slot, snap.ranks[1], target_len, skip_global_prefix, &b1, &w1); });
        h2d_total = b0 + b1;
        if (!ok0 || !ok1) {
            if (out_why) *out_why = !ok0 ? w0 : w1;
            return false;
        }
    } else {
        for (size_t s = 0; s < stages_.size(); ++s) {
            uint64_t bs = 0;
            if (!stages_[s]->restore_slot_rank(slot, snap.ranks[s], target_len, skip_global_prefix, &bs, out_why))
                return false;
            h2d_total += bs;
        }
    }
    if (out_h2d_bytes) *out_h2d_bytes = h2d_total;
    return true;
}

void MuseGlimmerPipeline::forward_argmax_tree(const MuseTreePlan& plan, int pos, std::vector<int>& out_toks) {
    if (tp_mode_) {
        std::vector<int> t0, t1;
        std::vector<float> v0, v1;
        tp_parallel(
            [&] { stages_[0]->forward_argmax_tree(plan, pos, nullptr, t0, &v0); },
            [&] { stages_[1]->forward_argmax_tree(plan, pos, nullptr, t1, &v1); });
        out_toks.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) {
            out_toks[i] = (v1[i] > v0[i]) ? t1[i] : t0[i];
        }
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_argmax_tree(plan, pos, nullptr, out_toks, nullptr);
        return;
    }
    throw std::runtime_error("MuseGlimmer: forward_argmax_tree requires 1x GPU or --tp 2");
}

void MuseGlimmerPipeline::forward_topk_tree(const MuseTreePlan& plan, int pos,
                                            std::vector<MuseGlimmerTopKRow>& out_rows) {
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> r0, r1;
        tp_parallel(
            [&] { stages_[0]->forward_topk_tree(plan, pos, nullptr, r0); },
            [&] { stages_[1]->forward_topk_tree(plan, pos, nullptr, r1); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk_tree(plan, pos, nullptr, out_rows);
        return;
    }
    throw std::runtime_error("MuseGlimmer: forward_topk_tree requires 1x GPU or --tp 2");
}

void MuseGlimmerPipeline::compact_kv_tree(int pos0, const int32_t* path_nodes, int n_commit) {
    if (n_commit <= 1 || path_nodes == nullptr) return;
    if (tp_mode_) {
        tp_parallel(
            [&] { stages_[0]->compact_kv_tree(pos0, path_nodes, n_commit); },
            [&] { stages_[1]->compact_kv_tree(pos0, path_nodes, n_commit); });
    } else if (stages_.size() == 1) {
        stages_[0]->compact_kv_tree(pos0, path_nodes, n_commit);
    }
}

void MuseGlimmerPipeline::post_verify_commit(int pos0, const int32_t* path_nodes, int n_commit, bool do_compact) {
    if (n_commit <= 0 || path_nodes == nullptr) return;
    if (tp_mode_) {
        tp_parallel(
            [&] { stages_[0]->post_verify_commit(pos0, path_nodes, n_commit, do_compact); },
            [&] { stages_[1]->post_verify_commit(pos0, path_nodes, n_commit, do_compact); });
    } else if (stages_.size() == 1) {
        stages_[0]->post_verify_commit(pos0, path_nodes, n_commit, do_compact);
    } else {
        if (do_compact && n_commit > 1) compact_kv_tree(pos0, path_nodes, n_commit);
        if (has_dflash()) dflash_ingest_tree_path(pos0, path_nodes, n_commit);
    }
}

void MuseGlimmerPipeline::read_last_logits_row(int row, std::vector<float>& out_row) {
    const int V = config().vocab_size;
    out_row.resize((size_t)V);
    if (tp_mode_) {
        const int v_off1 = stages_[1]->vocab_shard_offset();
        tp_parallel(
            [&] { stages_[0]->read_last_logits_row(row, out_row.data()); },
            [&] { stages_[1]->read_last_logits_row(row, out_row.data() + v_off1); });
    } else {
        stages_.back()->read_last_logits_row(row, out_row.data());
    }
}

int MuseGlimmerPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                                 bool capture_dflash, const std::function<bool()>& abort_fn,
                                 const MuseGlimmerVisionContext* vision) {
    reset_kv();
    return prefill_from(prompt, 0, chunk, logits, capture_dflash, abort_fn, false, vision);
}

int MuseGlimmerPipeline::prefill_from(std::span<const int32_t> prompt, int start_pos, int chunk,
                                      std::vector<float>* logits, bool capture_dflash,
                                      const std::function<bool()>& abort_fn, bool skip_output,
                                      const MuseGlimmerVisionContext* vision,
                                      const std::function<bool(int)>& on_progress) {
    const int total = (int)prompt.size();
    if (start_pos >= total) return -1;
    if (capture_dflash && start_pos == 0) {
        for (auto& st : stages_) st->dflash_reset();
    }

    const int rem_tot = total - start_pos;
    bool has_env_chunk = false;
    int max_step = chunk_limit();
    if (!tp_mode_ && stages_.size() >= 2 && chunk <= 0) {
        // Exact 2-stage balanced pipeline makespan theorem:
        // T(c) = sum_i t_i + t_max is minimized by uniform chunks c* = sqrt((a/b) * N),
        // with a/b ~= 208 tok (fixed launch/strip overhead vs per-token compute).
        // Align to 256 rows (kExl3DpWgTileM) so every XMX GEMM M-tile is 100% full!
        const int opt_c = std::clamp((int)std::lround(std::sqrt(208.0 * (double)rem_tot)), 512, max_step);
        max_step = std::min(max_step, (opt_c + 255) & ~255);
    }
    if (const char* ec = std::getenv("XE_MG_PREFILL_CHUNK")) {
        const int v = std::atoi(ec);
        if (v >= 64 && v <= MuseGlimmerModel::kMaxPrefill) {
            max_step = v;
            has_env_chunk = true;
        }
    }
    if (!has_env_chunk && chunk <= 0 && !tp_mode_ && stages_.size() == 1 && rem_tot > kMusePrefillChunkFallback)
        max_step = std::min(max_step, stages_[0]->settle_prefill_chunk());
    const int step = (chunk > 0) ? std::min(chunk, max_step) : max_step;
    int tok = -1;

    // N-stage pipelined chunk prefill for PP >= 2 (balanced uniform chunks avoid tiny tail waves).
    if (!tp_mode_ && stages_.size() >= 2 && pp_workers_ != nullptr && !capture_dflash && rem_tot > step) {
        const int n_chk = (rem_tot + step - 1) / step;
        int bal_step = std::min(step, (rem_tot + n_chk - 1) / n_chk);
        if (!has_env_chunk && bal_step >= 512) {
            const int aligned = (bal_step + 255) & ~255;
            if (aligned <= step && aligned <= MuseGlimmerModel::kMaxPrefill) bal_step = aligned;
        } else if (!has_env_chunk && bal_step >= 128) {
            const int aligned = (bal_step + 63) & ~63;
            if (aligned <= step && aligned <= MuseGlimmerModel::kMaxPrefill) bal_step = aligned;
        }
        std::vector<std::pair<int, int>> chunks;
        chunks.reserve((size_t)n_chk);
        for (int p = start_pos; p < total; p += bal_step) {
            chunks.emplace_back(p, std::min(bal_step, total - p));
        }
        const int S = (int)stages_.size();
        const int nc = (int)chunks.size();

        // Optional async double-buffered GPU-Direct P2P pipeline (opt-in: concurrent cross-queue event resets can stall on some drivers; WAVE_HOST pinned relay is <0.8% on 16K).
        bool all_p2p = env_flag_on("XE_MG_PP_ASYNC_P2P") && (link_p2p_.size() == (size_t)(S - 1));
        const size_t inbox_need = (size_t)bal_step * (size_t)config().hidden_size * sizeof(uint16_t);
        for (int s = 0; all_p2p && s + 1 < S; ++s) {
            if (link_p2p_[(size_t)s] == 0 || !stages_[(size_t)(s + 1)]->ensure_link_inbox(inbox_need)) {
                all_p2p = false;
            }
        }
        if (all_p2p) {
            constexpr int kP2PBatch = 16;
            for (int c_begin = 0; c_begin < nc; c_begin += kP2PBatch) {
                if (abort_fn && abort_fn()) return -1;
                const int c_end = std::min(nc, c_begin + kP2PBatch);
                int last_tok = -1;
                bool got_last = false;
                std::vector<std::function<void()>> jobs((size_t)S);
                for (int s = 0; s < S; ++s) {
                    const bool is_last_stage = (s + 1 == S);
                    jobs[(size_t)s] = [&, s, is_last_stage, c_begin, c_end] {
                        std::vector<int32_t> slice;
                        slice.reserve((size_t)bal_step);
                        bool synced_last = false;
                        for (int c = c_begin; c < c_end; ++c) {
                            const int pos_c = chunks[(size_t)c].first;
                            const int n_c = chunks[(size_t)c].second;
                            slice.assign(prompt.begin() + pos_c, prompt.begin() + pos_c + n_c);
                            MuseGlimmerStageState io;
                            io.start_pos = pos_c;
                            io.allow_p2p = (s + 1 < S);
                            io.via_p2p = (s > 0);
                            io.p2p_slot = c & 1;
                            const bool is_last_chunk = (c + 1 == nc);
                            const bool do_skip_s = !is_last_stage || skip_output || !is_last_chunk;
                            int t_out = stages_[(size_t)s]->forward_stage(
                                slice, pos_c, &io,
                                do_skip_s ? nullptr : logits, false, do_skip_s, nullptr,
                                (s == 0) ? vision : nullptr);
                            if (is_last_stage && is_last_chunk) {
                                last_tok = t_out;
                                got_last = true;
                                synced_last = !do_skip_s;
                            }
                        }
                        if (!synced_last) runtimes_[(size_t)s]->sync();
                    };
                }
                pp_workers_->run(jobs);
                if (got_last) tok = last_tok;
                if (on_progress && c_end > c_begin) {
                    const auto& last_ch = chunks[(size_t)(c_end - 1)];
                    if (!on_progress(last_ch.first + last_ch.second)) return -1;
                }
            }
            return tok;
        }

        // Fallback: wave-pipelined pinned-host relay (when P2P is unavailable or disabled).
        ensure_decode_pinned((size_t)bal_step * (size_t)config().hidden_size, (size_t)(2 * (S - 1)));
        const int total_waves = nc + S - 1;
        for (int wave = 0; wave < total_waves; ++wave) {
            if (abort_fn && abort_fn()) return -1;
            std::vector<std::vector<int32_t>> slices((size_t)S);
            std::vector<MuseGlimmerStageState> ios((size_t)S);
            std::vector<int> pos_s((size_t)S, 0);
            std::vector<bool> run_s((size_t)S, false);
            int last_tok = -1;
            bool got_last = false;
            for (int s = 0; s < S; ++s) {
                const int c = wave - s;
                if (c < 0 || c >= nc) continue;
                run_s[(size_t)s] = true;
                pos_s[(size_t)s] = chunks[(size_t)c].first;
                const int n_c = chunks[(size_t)c].second;
                slices[(size_t)s].assign(prompt.begin() + pos_s[(size_t)s], prompt.begin() + pos_s[(size_t)s] + n_c);
                ios[(size_t)s].start_pos = pos_s[(size_t)s];
                ios[(size_t)s].hidden_pinned_elems = decode_pinned_elems_;
                ios[(size_t)s].allow_p2p = false;
                ios[(size_t)s].via_p2p = false;
                if (s > 0) {
                    ios[(size_t)s].hidden_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * (s - 1) + (c & 1))]);
                }
                if (s + 1 < S) {
                    ios[(size_t)s].out_hidden_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * s + (c & 1))]);
                }
            }
            std::vector<std::function<void()>> jobs((size_t)S);
            for (int s = 0; s < S; ++s) {
                if (!run_s[(size_t)s]) continue;
                const bool is_last_stage = (s + 1 == S);
                const bool is_last_chunk = (wave - s == nc - 1);
                const bool do_skip_s = !is_last_stage || skip_output || !is_last_chunk;
                jobs[(size_t)s] = [&, s, is_last_stage, is_last_chunk, do_skip_s] {
                    int t_out = stages_[(size_t)s]->forward_stage(
                        slices[(size_t)s], pos_s[(size_t)s], &ios[(size_t)s],
                        do_skip_s ? nullptr : logits, false, do_skip_s, &abort_fn,
                        (s == 0) ? vision : nullptr);
                    if (is_last_stage) {
                        if (do_skip_s) runtimes_[(size_t)s]->sync();
                        if (is_last_chunk) { last_tok = t_out; got_last = true; }
                    }
                };
            }
            pp_workers_->run(jobs);
            if (got_last) tok = last_tok;
            if (on_progress && wave >= S - 1) {
                const int done_c = wave - (S - 1);
                if (done_c >= 0 && done_c < nc && !on_progress(chunks[(size_t)done_c].first + chunks[(size_t)done_c].second))
                    return -1;
            }
        }
        return tok;
    }

    // Standard chunked prefill (1x GPU, TP=2, or PP with DFlash-2 tap ingestion)
    // Balanced 256-aligned chunks avoid tiny tail waves (e.g. 17889 -> 6144+6144+5601 instead of 8192+8192+1505).
    int run_step = step;
    if (!has_env_chunk && rem_tot > step) {
        const int n_chk = (rem_tot + step - 1) / step;
        const int bal = (rem_tot + n_chk - 1) / n_chk;
        const int aligned = (bal + 255) & ~255;
        if (aligned <= step) run_step = aligned;
    }
    // A chunk whose output is skipped is only queued, so the polls below would all pass before the GPU ran any of
    // it (#266). One GPU: the gate keeps the host one chunk ahead. Several: wait for every runtime before the poll.
    std::optional<L0PrefillAbortGate> abort_gate;
    if (abort_fn && runtimes_.size() == 1 && runtimes_[0]) abort_gate.emplace(*runtimes_[0], true);
    for (int p = start_pos; p < total; p += run_step) {
        if (abort_fn && abort_fn()) {
            for (auto& rt : runtimes_) if (rt) rt->sync();
            return -1;
        }
        const int n = std::min(run_step, total - p);
        const bool is_last_chunk = (p + n >= total);
        std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
        const bool do_skip = skip_output || !is_last_chunk;
        tok = forward(slice, p, do_skip ? nullptr : logits, false, do_skip, vision);
        if (abort_gate) {
            abort_gate->chunk_queued();
        } else if (abort_fn) {
            for (auto& rt : runtimes_) if (rt) rt->sync();
        }
        if (abort_fn && abort_fn()) {
            for (auto& rt : runtimes_) if (rt) rt->sync();
            return -1;
        }
        if (capture_dflash && has_dflash()) {
            stages_.back()->dflash_observe_tokens(slice.data(), n);
            // Only the trailing sliding_window tokens of a long prompt need to be ingested into DFlash-2's SWA-2048 context!
            const int df_win = stages_.back()->has_dflash() ? config().sliding_window : 0;
            const int keep_from = std::max(start_pos, total - df_win);
            const int chunk_end = p + n;
            if (chunk_end > keep_from) {
                const int r0 = std::max(0, keep_from - p);
                const int n_ing = n - r0;
                dflash_ingest_committed(p + r0, n_ing, r0);
            }
        }
        if (on_progress && !on_progress(p + n)) {
            for (auto& rt : runtimes_) if (rt) rt->sync();
            return -1;
        }
    }
    return tok;
}

MuseGlimmerPipeline::PrefixSnap MuseGlimmerPipeline::capture_prefix_snapshot() {
    PrefixSnap ps;
    ps.has_dflash = has_dflash();
    ps.stages.reserve(stages_.size());
    for (auto& st : stages_) ps.stages.push_back(st->capture_prefix_snapshot());
    return ps;
}

void MuseGlimmerPipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("MuseGlimmer: prefix snapshot stage count mismatch");
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        stages_[s]->restore_prefix_snapshot(snap.stages[s]);
    }
}

void MuseGlimmerPipeline::rollback_kv(int keep_pos) {
    for (auto& st : stages_) st->rollback_kv(keep_pos);
}

void MuseGlimmerPipeline::reset_kv() {
    if (tp_mode_) {
        tp_parallel([&] { stages_[0]->reset_kv(); }, [&] { stages_[1]->reset_kv(); });
    } else {
        for (auto& st : stages_) st->reset_kv();
    }
}

bool MuseGlimmerPipeline::has_dflash() const {
    return tp_mode_ ? stages_[0]->has_dflash() : stages_.back()->has_dflash();
}

int MuseGlimmerPipeline::dflash_max_k() const {
    return tp_mode_ ? stages_[0]->dflash_max_k() : stages_.back()->dflash_max_k();
}

void MuseGlimmerPipeline::dflash_ingest_committed(int pos0, int n_rows, int row_offset) {
    if (!has_dflash() || n_rows <= 0) return;
    if (tp_mode_) {
        tp_parallel(
            [&] { stages_[0]->dflash_ingest_last(pos0, n_rows, row_offset); },
            [&] { stages_[1]->dflash_ingest_last(pos0, n_rows, row_offset); });
    } else if (stages_.size() == 1) {
        stages_[0]->dflash_ingest_last(pos0, n_rows, row_offset);
    } else {
        // Multi-stage PP: merge earlier-stage host taps with last stage's local taps
        if (!last_pp_taps_.empty()) {
            const int D = config().hidden_size;
            std::vector<std::pair<int, std::vector<uint16_t>>> sliced;
            sliced.reserve(last_pp_taps_.size());
            for (const auto& kv : last_pp_taps_) {
                const size_t off = (size_t)row_offset * (size_t)D;
                const size_t cnt = (size_t)n_rows * (size_t)D;
                if (off + cnt <= kv.second.size()) {
                    sliced.emplace_back(kv.first, std::vector<uint16_t>(kv.second.begin() + (ptrdiff_t)off,
                                                                        kv.second.begin() + (ptrdiff_t)(off + cnt)));
                }
            }
            stages_.back()->dflash_ingest_host_taps(pos0, n_rows, sliced, row_offset);
        } else {
            stages_.back()->dflash_ingest_last(pos0, n_rows, row_offset);
        }
    }
}

void MuseGlimmerPipeline::dflash_ingest_tree_path(int pos0, const int32_t* path_nodes, int n_commit) {
    if (!has_dflash() || n_commit <= 0 || path_nodes == nullptr) return;
    if (tp_mode_) {
        tp_parallel(
            [&] { stages_[0]->dflash_ingest_tree_path(pos0, path_nodes, n_commit); },
            [&] { stages_[1]->dflash_ingest_tree_path(pos0, path_nodes, n_commit); });
    } else if (stages_.size() == 1) {
        stages_[0]->dflash_ingest_tree_path(pos0, path_nodes, n_commit);
    } else {
        dflash_ingest_committed(pos0, n_commit, 0);
    }
}

int MuseGlimmerPipeline::dflash_propose(int anchor_tok, int anchor_pos, int k, std::vector<int32_t>& out_drafts,
                                        const SamplingParams* sp, Sampler* sampler,
                                        std::vector<std::vector<int>>* out_q_ids,
                                        std::vector<std::vector<float>>* out_q_probs,
                                        std::vector<float>* out_conf) {
    if (!has_dflash() || k <= 0) return 0;
    const int k_clamped = std::min(k, std::min(dflash_max_k(), max_seq_len() - anchor_pos - 2));
    if (k_clamped <= 0) return 0;

    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> u0, u1;
        std::vector<uint16_t> sel_h0, sel_h1;
        tp_parallel(
            [&] { stages_[0]->dflash_propose_shard(anchor_tok, anchor_pos, k_clamped, u0, sel_h0); },
            [&] { stages_[1]->dflash_propose_shard(anchor_tok, anchor_pos, k_clamped, u1, sel_h1); });
        std::vector<MuseGlimmerTopKRow> merged((size_t)k_clamped);
        for (int e = 0; e < k_clamped; ++e) merged[(size_t)e] = merge_tp2_topk_row(u0[(size_t)e], u1[(size_t)e]);
        return stages_[0]->dflash_finish_selector(anchor_tok, k_clamped, merged, sel_h0,
                                                  out_drafts, sp, sampler, out_q_ids, out_q_probs, out_conf);
    }
    return stages_.back()->dflash_propose(anchor_tok, anchor_pos, k_clamped, out_drafts,
                                          sp, sampler, out_q_ids, out_q_probs, out_conf);
}

int MuseGlimmerPipeline::dflash_propose_tree(int anchor_tok, int anchor_pos, int k_depth, int tree_width,
                                             const SamplingParams& sp, float tree_temp, bool use_tree_noise,
                                             uint64_t seed_key, MuseTreePlan& out_plan, float tree_slope) {
    if (!has_dflash() || k_depth <= 0 || tree_width <= 0) {
        out_plan.init_root(anchor_tok);
        return out_plan.num_nodes;
    }
    const int k_clamped = std::min(k_depth, std::min(dflash_max_k(), max_seq_len() - anchor_pos - 2));
    if (k_clamped <= 0) {
        out_plan.init_root(anchor_tok);
        return out_plan.num_nodes;
    }
    if (tp_mode_) {
        std::vector<MuseGlimmerTopKRow> u0, u1;
        std::vector<uint16_t> sel_h0, sel_h1;
        tp_parallel(
            [&] { stages_[0]->dflash_propose_shard(anchor_tok, anchor_pos, k_clamped, u0, sel_h0); },
            [&] { stages_[1]->dflash_propose_shard(anchor_tok, anchor_pos, k_clamped, u1, sel_h1); });
        std::vector<MuseGlimmerTopKRow> merged((size_t)k_clamped);
        for (int e = 0; e < k_clamped; ++e) merged[(size_t)e] = merge_tp2_topk_row(u0[(size_t)e], u1[(size_t)e]);
        return stages_[0]->dflash_finish_tree(anchor_tok, anchor_pos, k_clamped, tree_width,
                                              merged, sel_h0, sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
    }
    return stages_.back()->dflash_propose_tree(anchor_tok, anchor_pos, k_clamped, tree_width,
                                               sp, tree_temp, use_tree_noise, seed_key, out_plan, tree_slope);
}

MuseSpecStepResult MuseGlimmerPipeline::dflash_spec_step(int anchor_tok, int anchor_pos, int k_cap,
                                                         int emitted_so_far, int max_tokens,
                                                         bool stop_on_eos, const std::set<int>& eos_ids,
                                                         const SamplingParams& sp, Sampler& sampler,
                                                         SpecAdaptiveBackoff& backoff,
                                                         MuseSpecPolicy* policy) {
    MuseSpecStepResult res;
    const bool greedy = !sp.needs_cpu_selection();
    // Penalties with temperature 0 still pick one argmax per row: propose the argmax chain, verify the penalized row.
    const bool sample_drafts = sp.temperature > 0.0f;
    const bool penalized_topk = PenalizedTopK::eligible(sp);
    const bool force_serial = env_flag_on("XE_MUSE_DFLASH_SERIAL");

    const int default_tw = muse_default_tree_width(config().quant_format);
    const int tw_cfg = (int)env_int("XE_MUSE_TREE_WIDTH", default_tw, 0, MuseGlimmerModel::kMaxVerify - 1);
    const bool coupled_gumbel_req = !greedy && !sp.has_penalties() && !sp.reports_logprobs() &&
                                    sp.suppressed_token_id < 0 && sp.temperature > 0.0f &&
                                    (env_int("XE_MUSE_COUPLED_GUMBEL", 1, 0, 1) != 0);
    const bool gpu_topk_exact = !sp.has_penalties() && !sp.reports_logprobs() &&
                                sp.suppressed_token_id < 0 && sp.temperature > 0.0f &&
                                sp.top_k > 0 && sp.top_k <= MuseGlimmerTopKRow::kShardK;
    // Coupled Gumbel-Max is active across all paths (serial/cooldown, copy, and tree) whenever
    // tree speculation or forced-serial parity mode is enabled, giving lossless exact target
    // distribution at T>0 AND bit-exact ndiff=0 between M=1 serial and tree verification.
    // When XE_MUSE_TREE_WIDTH=0 (linear baseline), keep standard rejection sampling.
    const bool coupled_gumbel = coupled_gumbel_req && (tw_cfg > 0 || force_serial);
    const uint64_t seed_key = coupled_gumbel ? muse_splitmix64(sp.seed ^ 0x4d75736547756d62ULL) : 0ULL;

    // 0. A context copy needs no drafter pass, so it also runs while DFlash-2 cools down.
    std::vector<int32_t> drafts;
    if (!force_serial && policy && has_dflash()) {
        const int cap = std::min({MuseGlimmerModel::kMaxVerify - 1, max_tokens - emitted_so_far - 1,
                                  max_seq_len() - anchor_pos - 2});
        policy->propose_copy(cap, drafts);
        res.copied = !drafts.empty();
    }
    const bool sam_enabled = MuseSpecPolicy::sam_tree_enabled();
    const bool sam_tree_eligible = !force_serial && !has_dflash() && sam_enabled && policy != nullptr &&
                                   can_sam_tree() && tw_cfg > 0 &&
                                   (greedy || (coupled_gumbel && gpu_topk_exact));
    const int k_eff = force_serial ? 0
                    : res.copied   ? (int)drafts.size()
                    : has_dflash() ? backoff.choose_k(std::min(k_cap, dflash_max_k()))
                    : sam_tree_eligible ? backoff.choose_k(std::min(k_cap, MuseSpecPolicy::kMaxDraft))
                                        : 0;

    // Cooldown or no drafter -> 1-token serial step (bit-exact!)
    if (k_eff <= 0 || anchor_pos + 2 >= max_seq_len()) {
        if ((has_dflash() || sam_tree_eligible) && !force_serial) backoff.tick();
        const auto t_ser0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        if (greedy) {
            next_tok = decode_step(anchor_tok, anchor_pos, nullptr);
        } else if (coupled_gumbel) {
            if (gpu_topk_exact) {
                std::vector<MuseGlimmerTopKRow> rows;
                forward_topk({anchor_tok}, anchor_pos, false, rows);
                next_tok = muse_sample_coupled_gumbel_topk(rows[0].val, rows[0].idx, rows[0].count,
                                                           sp, seed_key, anchor_pos);
            } else {
                std::vector<float> logits;
                (void)decode_step(anchor_tok, anchor_pos, &logits);
                next_tok = muse_sample_coupled_gumbel_full(logits.data(), config().vocab_size,
                                                           sp, seed_key, anchor_pos);
            }
        } else {
            if (gpu_topk_exact) {
                std::vector<MuseGlimmerTopKRow> rows;
                forward_topk({anchor_tok}, anchor_pos, false, rows);
                next_tok = sampler.sample_from_topk(rows[0].val, rows[0].idx, rows[0].count, sp);
            } else if (penalized_topk) {
                std::vector<MuseGlimmerTopKRow> rows;
                forward_topk({anchor_tok}, anchor_pos, false, rows);
                if (!sampler.sample_penalized_topk(rows[0].val, rows[0].idx, rows[0].count, rows[0].tail_bound, sp, next_tok)) {
                    std::vector<float> row;
                    read_last_logits_row(0, row);
                    next_tok = sampler.sample_one(row.data(), config().vocab_size, sp);
                }
            } else {
                std::vector<float> logits;
                (void)decode_step(anchor_tok, anchor_pos, &logits);
                next_tok = sampler.sample_one(logits.data(), config().vocab_size, sp);
            }
        }
        if (has_dflash()) {
            if (tp_mode_ || stages_.size() == 1) {
                const int32_t p0 = 0;
                post_verify_commit(anchor_pos, &p0, 1, /*do_compact=*/false);
            } else {
                dflash_ingest_committed(anchor_pos, 1, 0);
            }
        }
        if (policy != nullptr) {
            const double ser_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ser0).count();
            policy->observe_step_timing(1, 0, ser_ms, 0);
        }
        res.drafted = 0;
        res.accepted = 0;
        res.bonus = next_tok;
        res.n_commit = 1;
        res.used_draft = false;
        res.emitted.push_back(next_tok);
        return res;
    }

    // 1. Native Tree Verification (DFlash-2 + free SAM donor branches, OR zero-sidecar SAM standalone tree).
    // Supports greedy (T=0) and lossless Coupled Gumbel-Max (T>0) via xe2::core::TreeVerifyDriver.
    // Guarded by can_spec_tree() / can_sam_tree() so missing meta/compact kernels fall back cleanly to serial.
    const bool tree_kernels_ok = has_dflash() ? can_spec_tree() : (sam_tree_eligible && can_sam_tree());
    const bool use_tree = (has_dflash() || sam_tree_eligible) && !res.copied && tree_kernels_ok &&
                          tw_cfg > 0 && (greedy || (coupled_gumbel && gpu_topk_exact));
    if (use_tree) {
        const int k_depth = has_dflash() ? std::min(k_eff, dflash_max_k()) : std::min(k_eff, MuseSpecPolicy::kMaxDraft);
        const int tw = std::min({tw_cfg, MuseGlimmerModel::kMaxVerify - 1, max_seq_len() - anchor_pos - 2});
        if (tw > 0 && k_depth > 0) {
            MuseTreePlan plan;
            int n_nodes = 0;
            const auto t_draft0 = std::chrono::steady_clock::now();
            if (has_dflash()) {
                const float tree_temp = (float)env_double("XE_MUSE_TREE_TEMP", 1.0, 0.05, 10.0);
                const float tree_slope = (float)env_double("XE_MUSE_TREE_SLOPE", 0.0, -1.0, 1.0);
                const bool use_tree_noise = (env_int("XE_MUSE_TREE_NOISE", 1, 0, 1) != 0);
                n_nodes = dflash_propose_tree(anchor_tok, anchor_pos, k_depth, tw,
                                              sp, tree_temp, use_tree_noise, seed_key, plan, tree_slope);
                // Free SAM suffix-automaton branch donation into any remaining verify tree slots.
                if (sam_enabled && policy != nullptr && n_nodes > 0 && n_nodes < tw + 1) {
                    (void)muse_donate_sam_branches(policy->sam(), plan, tw + 1);
                    n_nodes = plan.num_nodes;
                }
            } else if (sam_enabled && policy != nullptr) {
                xe2::core::XeTreePlan sam_plan;
                const int sam_nodes = policy->propose_sam_tree(anchor_tok, std::min(tw + 1, 16), sam_plan);
                if (sam_nodes > 1) {
                    xe_tree_to_muse_plan(sam_plan, plan);
                    n_nodes = plan.num_nodes;
                }
            }
            const auto t_ver0 = std::chrono::steady_clock::now();
            if (n_nodes <= 1) {
                return dflash_spec_step(anchor_tok, anchor_pos, 0, emitted_so_far, max_tokens,
                                        stop_on_eos, eos_ids, sp, sampler, backoff, policy);
            }
            if (policy) {
                std::vector<int32_t> graft_toks;
                float graft_p = 0.0f;
                const int graft_cap = std::min(8, std::max(0, max_tokens - emitted_so_far - 1));
                if (graft_cap > 0 && policy->suggest_tree_graft(graft_cap, policy->ram_pool(), graft_toks, graft_p) > 0) {
                    muse_graft_suffix_into_tree(plan, tw + 1, graft_toks.data(), (int)graft_toks.size(), graft_p, 6);
                    n_nodes = plan.num_nodes;
                }
            }

            const auto is_eos_fn = [&](int32_t tok_id) -> bool { return eos_ids.count(static_cast<int>(tok_id)) > 0; };
            xe2::core::TreeVerifyResult tvr{};
            if (greedy) {
                std::vector<int> t_argmax;
                forward_argmax_tree(plan, anchor_pos, t_argmax);
                tvr = muse_verify_tree_with_driver(
                    plan, anchor_pos,
                    [&](int32_t node, int32_t) noexcept -> int32_t { return static_cast<int32_t>(t_argmax[(size_t)node]); },
                    emitted_so_far, max_tokens, stop_on_eos, is_eos_fn, [](int32_t) noexcept {});
            } else {
                std::vector<MuseGlimmerTopKRow> rows;
                forward_topk_tree(plan, anchor_pos, rows);
                tvr = muse_verify_tree_with_driver(
                    plan, anchor_pos,
                    [&](int32_t node, int32_t abs_pos) -> int32_t {
                        const auto& r = rows[(size_t)node];
                        return static_cast<int32_t>(muse_sample_coupled_gumbel_topk(r.val, r.idx, r.count, sp, seed_key, abs_pos));
                    },
                    emitted_so_far, max_tokens, stop_on_eos, is_eos_fn, [](int32_t) noexcept {});
            }

            backoff.on_round(has_dflash() ? k_depth : (n_nodes - 1), tvr.raw_accepted);
            const int n_commit = tvr.n_commit;
            rollback_kv(anchor_pos + n_commit);
            if (n_commit > 0) {
                post_verify_commit(anchor_pos, tvr.accepted_node_indices.data(), n_commit, tvr.needs_compact());
                if (has_dflash() && !tp_mode_) {
                    const int32_t a32 = (int32_t)anchor_tok;
                    stages_.back()->dflash_observe_tokens(&a32, 1);
                    if (tvr.accepted > 0) {
                        stages_.back()->dflash_observe_tokens(tvr.accepted_tokens.data(), std::min(tvr.accepted, n_commit));
                    }
                    if (n_commit > tvr.accepted) {
                        const int32_t b32 = tvr.bonus_token;
                        stages_.back()->dflash_observe_tokens(&b32, 1);
                    }
                }
            }
            if (policy != nullptr) {
                const auto t_end = std::chrono::steady_clock::now();
                const double draft_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_draft0).count();
                const double ver_ms = std::chrono::duration<double, std::milli>(t_end - t_ver0).count();
                policy->observe_step_timing(1, n_nodes - 1, ver_ms, tvr.accepted, draft_ms);
            }

            res.drafted = n_nodes - 1;
            res.accepted = tvr.accepted;
            res.bonus = tvr.bonus_token;
            res.n_commit = n_commit;
            res.used_draft = true;
            res.emitted.reserve((size_t)n_commit);
            for (int d = 0; d < tvr.accepted; ++d) res.emitted.push_back(tvr.accepted_tokens[(size_t)d]);
            if (n_commit > tvr.accepted) res.emitted.push_back(tvr.bonus_token);
            return res;
        }
    }

    // 2. Linear DFlash-2 or Context-Copy Proposal
    std::vector<std::vector<int>> q_ids;
    std::vector<std::vector<float>> q_probs;
    std::vector<float> conf;
    int k = k_eff;
    if (res.copied) {
        if (sample_drafts && !coupled_gumbel) { // a draft that is a function of history is a point mass
            for (int32_t t : drafts) {
                q_ids.push_back({(int)t});
                q_probs.push_back({1.0f});
            }
        }
    } else if (has_dflash()) {
        k = dflash_propose(anchor_tok, anchor_pos, k_eff, drafts,
                           sample_drafts ? &sp : nullptr, sample_drafts ? &sampler : nullptr,
                           sample_drafts ? &q_ids : nullptr, sample_drafts ? &q_probs : nullptr,
                           policy ? &conf : nullptr);
        if (policy && k > 0) k = policy->verify_len(conf.data(), k);
    } else {
        k = 0;
    }
    if (!sample_drafts) { // verify_*() ignores q at temperature 0
        q_ids.resize((size_t)std::max(k, 0));
        q_probs.resize((size_t)std::max(k, 0));
    }
    if (k <= 0) {
        return dflash_spec_step(anchor_tok, anchor_pos, 0, emitted_so_far, max_tokens,
                                stop_on_eos, eos_ids, sp, sampler, backoff, policy);
    }

    // 3. Linear Verify [anchor_tok, drafts[0..k-1]] in a single target forward
    std::vector<int32_t> v_toks;
    v_toks.reserve((size_t)k + 1);
    v_toks.push_back(anchor_tok);
    for (int d = 0; d < k; ++d) v_toks.push_back(drafts[(size_t)d]);

    int n_acc = 0;
    int bonus = 0;
    if (greedy) {
        std::vector<int> t_argmax;
        forward_argmax_rows(v_toks, anchor_pos, t_argmax);
        while (n_acc < k && t_argmax[(size_t)n_acc] == drafts[(size_t)n_acc]) {
            ++n_acc;
        }
        bonus = t_argmax[(size_t)n_acc];
    } else if (coupled_gumbel && res.copied) {
        // Coupled Gumbel-Max on context copy (point-mass draft): identical acceptance P(y*=d)=p(d) AND bit-exact!
        const int V = config().vocab_size;
        if (gpu_topk_exact) {
            std::vector<MuseGlimmerTopKRow> rows;
            forward_topk(v_toks, anchor_pos, true, rows);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                const int y = muse_sample_coupled_gumbel_topk(rows[(size_t)d].val, rows[(size_t)d].idx,
                                                              rows[(size_t)d].count, sp, seed_key, anchor_pos + d);
                if (y == drafts[(size_t)d]) {
                    ++n_acc;
                } else {
                    bonus = y;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = muse_sample_coupled_gumbel_topk(rows[(size_t)k].val, rows[(size_t)k].idx,
                                                        rows[(size_t)k].count, sp, seed_key, anchor_pos + k);
            }
        } else {
            std::vector<float> all_logits;
            (void)forward(v_toks, anchor_pos, &all_logits, /*all_logits=*/true, /*skip_logits=*/false);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                const float* row = all_logits.data() + (size_t)d * (size_t)V;
                const int y = muse_sample_coupled_gumbel_full(row, V, sp, seed_key, anchor_pos + d);
                if (y == drafts[(size_t)d]) {
                    ++n_acc;
                } else {
                    bonus = y;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = muse_sample_coupled_gumbel_full(all_logits.data() + (size_t)k * (size_t)V, V,
                                                        sp, seed_key, anchor_pos + k);
            }
        }
    } else {
        const int V = config().vocab_size;
        if (gpu_topk_exact) {
            std::vector<MuseGlimmerTopKRow> rows;
            forward_topk(v_toks, anchor_pos, true, rows);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                int repl = 0;
                const bool ok = sampler.verify_draft_token_dist_topk(
                    rows[(size_t)d].val, rows[(size_t)d].idx, rows[(size_t)d].count,
                    drafts[(size_t)d], q_ids[(size_t)d].data(), q_probs[(size_t)d].data(),
                    (int)q_ids[(size_t)d].size(), sp, repl);
                if (ok) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_from_topk(rows[(size_t)k].val, rows[(size_t)k].idx, rows[(size_t)k].count, sp);
            }
        } else if (penalized_topk) {
            // The top-64 list usually proves the penalized row; only rows it cannot prove are read back in full.
            std::vector<MuseGlimmerTopKRow> rows;
            std::vector<float> full;
            forward_topk(v_toks, anchor_pos, true, rows);
            bool rejected = false;
            for (int d = 0; d < k && !rejected; ++d) {
                const auto& r = rows[(size_t)d];
                const auto& qi = q_ids[(size_t)d];
                const auto& qp = q_probs[(size_t)d];
                int repl = 0;
                bool ok = false;
                if (!sampler.verify_penalized_topk(r.val, r.idx, r.count, r.tail_bound, drafts[(size_t)d],
                                                   qi.data(), qp.data(), (int)qi.size(), sp, ok, repl)) {
                    read_last_logits_row(d, full);
                    ok = sampler.verify_draft_token_dist(full.data(), V, drafts[(size_t)d], qi.data(), qp.data(),
                                                         (int)qi.size(), sp, repl);
                }
                if (ok) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                }
            }
            if (!rejected) {
                const auto& r = rows[(size_t)k];
                if (!sampler.sample_penalized_topk(r.val, r.idx, r.count, r.tail_bound, sp, bonus)) {
                    read_last_logits_row(k, full);
                    bonus = sampler.sample_one(full.data(), V, sp);
                }
            }
        } else {
            std::vector<float> all_logits;
            (void)forward(v_toks, anchor_pos, &all_logits, /*all_logits=*/true, /*skip_logits=*/false);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                int repl = 0;
                const float* row = all_logits.data() + (size_t)d * (size_t)V;
                const bool ok = sampler.verify_draft_token_dist(
                    row, V, drafts[(size_t)d], q_ids[(size_t)d].data(), q_probs[(size_t)d].data(),
                    (int)q_ids[(size_t)d].size(), sp, repl);
                if (ok) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_one(all_logits.data() + (size_t)k * (size_t)V, V, sp);
            }
        }
    }

    // 4. History-only backoff update + #189 post-EOS / max_tokens over-commit clamping BEFORE KV/DFlash commit!
    if (!res.copied) backoff.on_round(k, n_acc);
    if (policy) {
        if (res.copied) policy->on_copy_round(k, n_acc);
        else policy->on_draft_round(conf.data(), k, n_acc);
    }
    const int n_commit = clamp_spec_accepted_tokens(drafts.data(), n_acc, bonus,
                                                    emitted_so_far, max_tokens, stop_on_eos, eos_ids);
    rollback_kv(anchor_pos + n_commit);
    if (n_commit > 0) {
        if ((tp_mode_ || stages_.size() == 1) && n_commit <= MuseGlimmerModel::kMaxVerify) {
            int32_t id_path[MuseGlimmerModel::kMaxVerify];
            for (int i = 0; i < n_commit; ++i) id_path[i] = i;
            post_verify_commit(anchor_pos, id_path, n_commit, /*do_compact=*/false);
        } else {
            dflash_ingest_committed(anchor_pos, n_commit, 0);
        }
        if (!tp_mode_) {
            const int32_t a32 = (int32_t)anchor_tok;
            stages_.back()->dflash_observe_tokens(&a32, 1);
            if (n_acc > 0) stages_.back()->dflash_observe_tokens(drafts.data(), std::min(n_acc, n_commit));
            if (n_commit > n_acc) {
                const int32_t b32 = (int32_t)bonus;
                stages_.back()->dflash_observe_tokens(&b32, 1);
            }
        }
    }

    res.drafted = k;
    res.accepted = n_acc;
    res.bonus = bonus;
    res.n_commit = n_commit;
    res.used_draft = true;
    res.emitted.reserve((size_t)n_commit);
    for (int d = 0; d < n_acc; ++d) res.emitted.push_back(drafts[(size_t)d]);
    if (n_commit > n_acc) res.emitted.push_back(bonus);
    return res;
}

const MuseGlimmerConfig& MuseGlimmerPipeline::config() const { return stages_.front()->config(); }
int MuseGlimmerPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }

// ============================================================================================================
// MUSE_TP2_BATCH: TP2 multi-slot batch facade.
//
// Under --tp 2 both ranks hold the full layer stack with per-rank KV (hkv_local)
// and vocab (v_off) shards, and run_layers already TP-allreduces internally, so
// each rank can independently execute a multi-slot batch given identical layout
// spans. These facade methods fan every scheduler call out to both ranks via
// tp_parallel and merge the per-rank top-64 readback shards into full-vocab rows.
// Single-GPU (and PP) configurations forward straight to the owning stage.
// ============================================================================================================
MuseGlimmerModel::StagePrefixSnap MuseGlimmerPipeline::capture_slot_prefix_snapshot(int slot) {
    if (tp_mode_) {
        MuseGlimmerModel::StagePrefixSnap s0, s1;
        tp_parallel([&] { s0 = stages_[0]->capture_slot_prefix_snapshot(slot); },
                    [&] { s1 = stages_[1]->capture_slot_prefix_snapshot(slot); });
        // Per-rank KV shards differ (hkv_local rows each): keep rank 1's rings in
        // s0.peer so restore can put each rank's own snapshot back on its stage.
        s0.peer.push_back(std::move(s1));
        return s0;
    }
    return stages_.front()->capture_slot_prefix_snapshot(slot);
}

void MuseGlimmerPipeline::restore_slot_prefix_snapshot(int slot, const MuseGlimmerModel::StagePrefixSnap& snap) {
    if (tp_mode_) {
        if (snap.peer.size() != 1) {
            throw std::runtime_error("MuseGlimmerPipeline: TP2 prefix snapshot missing peer (rank 1) snapshot");
        }
        tp_parallel([&] { stages_[0]->restore_slot_prefix_snapshot(slot, snap); },
                    [&] { stages_[1]->restore_slot_prefix_snapshot(slot, snap.peer.front()); });
        return;
    }
    stages_.front()->restore_slot_prefix_snapshot(slot, snap);
}

std::string MuseGlimmerPipeline::describe() const {
    std::string s = tp_mode_ ? "MuseGlimmer(TP=2): " : ("MuseGlimmer(PP=" + std::to_string(stages_.size()) + "): ");
    for (size_t i = 0; i < stages_.size(); ++i) {
        if (i) s += " | ";
        s += stages_[i]->describe();
    }
    return s;
}

std::string MuseGlimmerPipeline::dflash_stats() const {
    return tp_mode_ ? stages_[0]->dflash_stats() : stages_.back()->dflash_stats();
}

} // namespace xe2
