// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_flag.hpp"
#include "int8_vnni_upload.hpp"
#include "nc_dflash_config.hpp"
#include "nc_dflash_prefix.hpp"
#include "nc_dflash_replay.hpp"
#include "nc_dflash_head.hpp"
#include "nc_dflash_layout.hpp"
#include "nc_dflash_selector.hpp"
#include "nc_dflash_taps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <dlfcn.h>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

namespace xe2 {

// Single-rank Nano DFlash2. The target owns the token embeddings and output
// projection. All device allocations belong to the same runtime as the target.
class NcDFlash {
    static constexpr int H = 3072, I = 12288, Q = 24, KV = 8, D = 128, B = 16;
    static constexpr int tap_capacity = 2048, groups = H / 16, coeffs = groups * 8;
    static constexpr int max_splits = 128, rank = 256, V = 262144;
    static constexpr float eps = 1.e-6f;
    struct Projection {
        core::XeLinear i8{};
        void *q4 = nullptr, *sc4 = nullptr, *off4 = nullptr;
        void* w = nullptr;
        int n = 0, k = 0;
    };
    struct Layer {
        Projection conv1, conv2, qkv, kv, out, up, down;
        void *base1, *base2, *in_norm, *mid_norm, *qn, *kn;
        void *key, *value, *freq;
        void *k_sc = nullptr, *v_sc = nullptr;
        int window, cap;
    };
    L0Runtime& rt;
    const int max_seq;
    const bool bf16 = env_flag_on("XE_NC_DFLASH_BF16");
    const int split_mode = nc_dflash_split_mode();
    const int split_cap = static_cast<int>(env_int("XE_NC_DFLASH_MAX_SPLITS", 32, 1, max_splits));
    bool q4_t16 = false;
    bool kv_i8 = false;
    int* ingest_args = nullptr;
    const bool append_explicit = std::getenv("XE_NC_DFLASH_APPEND") != nullptr &&
                                 std::getenv("XE_NC_DFLASH_APPEND")[0] != '\0' &&
                                 env_bool("XE_NC_DFLASH_APPEND");
    const bool append = nc_dflash_default_on("XE_NC_DFLASH_APPEND");
    const bool replay = (nc_dflash_default_on("XE_NC_DFLASH_REPLAY") || append_explicit) &&
                        !env_flag_on("XE_NO_GRAPH") && !env_flag_on("XE_DFLASH_NO_GRAPH");
    // Level Zero WithParameters has pNext, unlike the six-argument Exp API.
    // Look up the optional entry point only when requested. Older loaders
    // must continue to be usable with eager or regular queue replay.
    using Append = ze_result_t (ZE_APICALL *)(ze_command_list_handle_t, uint32_t,
        ze_command_list_handle_t*, const void*, ze_event_handle_t, uint32_t, ze_event_handle_t*);
    Append append_lists = nullptr;
    NcDFlashReplay<L0Runtime> graphs;
    bool reported_replay = false;
    std::array<Layer, 5> layers{};
    std::unique_ptr<NcDFlashSelector> selector;
    int pos = 0;
    Projection fc;
    void *taps, *hn, *fn, *hidden_projection, *d_anchor;
    void *h, *h_mask, *norm, *tmp, *conv, *coeff, *qkv, *q, *key, *val, *part, *ml, *att, *gu, *act;
    const uint16_t* h_mask_src = nullptr;
    void *x8, *sx, *selector_dev;
    uint16_t *noise_host, *selector_host;
    int* anchor_host;
    ze_kernel_handle_t k_readout, k_mm, k_norm, k_add, k_ctx, k_qkv, k_attn, k_merge, k_silu, k_conv;
    ze_kernel_handle_t k_ctx_i8{}, k_attn_i8{};
    ze_kernel_handle_t k_bf16_gemv{}, k_bf16_gemv_m16{};
    ze_kernel_handle_t k_quant, k_i8, k_i8split, k_i8pre;
    ze_kernel_handle_t k_q4quant{}, k_q4mm{}, k_q4split{}, k_q4split8{};
    void* gsum = nullptr;

    void* alloc(size_t bytes) { return rt.alloc_device(bytes, 64); }
    void* rows(size_t m, size_t width) { return alloc(m * width * sizeof(uint16_t)); }

    // Decide the layout before touching checkpoint data. Missing T16 kernels
    // in older packs must never cause a row-major kernel to read tiled data.
    void init_q4(const std::string& kernels, const std::string& flags) {
        auto mg = rt.load_module(kernels, "muse_glimmer_ops_decode128", flags + " -DMG_DECODE128_ONLY");
        k_q4quant = rt.get_kernel(mg, "mg_act_quant_i8");
        if (nc_dflash_default_on("XE_NC_DFLASH_Q4_T16")) {
            k_q4mm = rt.try_get_kernel(mg, "mg_q4_t16_xmx_m16_i8_bf16");
            if (k_q4mm) {
                q4_t16 = true;
                if (split_mode) k_q4split = rt.try_get_kernel(mg, "mg_q4_t16_xmx_m16_sk4_i8_bf16");
                if (split_mode == 2) k_q4split8 = rt.try_get_kernel(mg, "mg_q4_t16_xmx_m16_sk8_i8_bf16");
            } else {
                std::fprintf(stderr, "[nc-dflash2] T16 unavailable in this kernel pack, using row-major INT4\n");
            }
        }
        if (!q4_t16) {
            k_q4mm = rt.get_kernel(mg, "mg_q4_xmx_m16_i8_bf16");
            if (split_mode) k_q4split = rt.try_get_kernel(mg, "mg_q4_xmx_m16_sk4_i8_bf16");
            if (split_mode == 2) k_q4split8 = rt.try_get_kernel(mg, "mg_q4_xmx_m16_sk8_i8_bf16");
        }
        gsum = alloc(std::max(tap_capacity * H, B * I) / 256 * sizeof(float));
    }

    void load(const std::string& path, const std::string& kernels, const std::string& flags) {
        SafetensorsStore st;
        st.open_dir(path);
        const auto format = st.metadata().find("xe_nc_dflash2");
        const bool offline = format != st.metadata().end();
        const bool packed_fc = offline && format->second == "vnni-row-v1-fc";
        const bool q4 = offline && format->second == "u4-g256-v1";
        if (offline && !packed_fc && !q4 && format->second != "vnni-row-v1")
            throw std::invalid_argument("NemoChonk DFlash2: unsupported packing " + format->second);
        if (offline && bf16)
            throw std::invalid_argument("NemoChonk DFlash2: XE_NC_DFLASH_BF16 requires the BF16 checkpoint");
        if (q4) init_q4(kernels, flags);
        L0Runtime::DmaUnwindGuard guard(rt);
        selector = std::make_unique<NcDFlashSelector>(st);
        std::set<std::string> seen{"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"};
        auto tensor = [&](const std::string& name, const std::vector<int64_t>& shape,
                          std::string_view dtype = "BF16") -> const TensorView& {
            const auto& t = st.get(name);
            size_t bytes = (dtype == "BF16" || dtype == "F16") ? 2 : (dtype == "F32" ? 4 : 1);
            for (const int64_t d : shape) bytes *= (size_t)d;
            if (t.dtype != dtype || t.shape != shape || !t.data || t.nbytes != bytes || !seen.insert(name).second)
                throw std::invalid_argument("NemoChonk DFlash2: invalid tensor " + name);
            return t;
        };
        auto upload = [&](const std::string& name, const std::vector<int64_t>& shape) {
            const auto& t = tensor(name, shape);
            void* p = alloc(t.nbytes);
            rt.h2d(p, t.data, t.nbytes); // h2d-batch-synced: store remains mapped until the final sync
            return p;
        };
        auto proj = [&](std::initializer_list<std::pair<std::string, int>> parts, int k,
                        Projection* kv_view = nullptr) {
            Projection w;
            w.k = k;
            for (const auto& pair : parts) w.n += pair.second;
            if (q4) {
                if (k % 256 || w.n % 64 || (kv_view && (k != H || w.n != H + 2 * KV * D)))
                    throw std::invalid_argument("NemoChonk DFlash2: unsupported INT4 geometry");
                const int groups4 = k / 256;
                w.q4 = alloc((size_t)w.n * k / 2);
                std::vector<uint16_t> scales(w.n * groups4), offsets(scales.size());
                std::vector<uint32_t> tiled;
                size_t first = 0;
                for (const auto& [name, n] : parts) {
                    const auto& q = tensor(name + ".q4_weight", {n, k / 2}, "U8");
                    const auto& s = tensor(name + ".q4_scale", {n, groups4}, "F16");
                    const auto& o = tensor(name + ".q4_offset", {n, groups4}, "F16");
                    nc_dflash_q4_params(scales, groups4, first, {s.data, s.nbytes}, true);
                    nc_dflash_q4_params(offsets, groups4, first, {o.data, o.nbytes}, false);
                    auto* dst = static_cast<uint8_t*>(w.q4) + first * k / 2;
                    if (q4_t16) {
                        tiled.resize(q.nbytes / sizeof(uint32_t));
                        nc_dflash_q4_t16(tiled, {q.data, q.nbytes}, n, k);
                        L0Runtime::DmaUnwindGuard drain(rt);
                        rt.h2d(dst, tiled.data(), q.nbytes);
                        rt.sync();
                    } else {
                        rt.h2d(dst, q.data, q.nbytes); // h2d-batch-synced: store remains mapped
                    }
                    first += n;
                }
                auto upload_params = [&](Projection& dst, int start) {
                    const size_t stride = dst.n;
                    std::vector<uint16_t> packed(2 * stride * groups4);
                    const size_t size = packed.size() / 2;
                    for (int g = 0; g < groups4; ++g) {
                        std::copy_n(scales.data() + g * w.n + start, stride, packed.data() + g * stride);
                        std::copy_n(offsets.data() + g * w.n + start, stride, packed.data() + size + g * stride);
                    }
                    dst.sc4 = alloc(packed.size() * sizeof(uint16_t));
                    dst.off4 = static_cast<uint16_t*>(dst.sc4) + size;
                    L0Runtime::DmaUnwindGuard drain(rt);
                    rt.h2d(dst.sc4, packed.data(), packed.size() * sizeof(uint16_t));
                    rt.sync();
                };
                upload_params(w, 0);
                if (kv_view) {
                    kv_view->q4 = static_cast<uint8_t*>(w.q4) + (size_t)H * k / 2;
                    kv_view->k = k;
                    kv_view->n = w.n - H;
                    upload_params(*kv_view, H);
                }
                return w;
            }
            if (offline) {
                // Row-INT8 VNNI is contiguous in 16-row tiles. Fused QKV and gate/up
                // can be assembled by copying each part straight to its final offset.
                w.i8.bits = 8;
                w.i8.K = k;
                w.i8.N = w.n;
                w.i8.q_pack = alloc((size_t)w.n * k);
                w.i8.d_row = alloc((size_t)w.n * sizeof(float));
                size_t offset = 0;
                for (const auto& [name, n] : parts) {
                    if (n % 16 || k % 32)
                        throw std::invalid_argument("NemoChonk DFlash2: unaligned VNNI shape for " + name);
                    const auto& q = tensor(name + ".i8_vnni", {n / 16, k / 32, 8, 16, 4}, "I8");
                    const auto& s = tensor(name + ".i8_scale", {n}, "F32");
                    for (int r = 0; r < n; ++r) {
                        float scale;
                        std::memcpy(&scale, s.data + (size_t)r * sizeof(float), sizeof(float));
                        if (!std::isfinite(scale) || scale <= 0.0f)
                            throw std::invalid_argument("NemoChonk DFlash2: invalid row scale for " + name);
                    }
                    rt.h2d(static_cast<uint8_t*>(w.i8.q_pack) + offset * k, q.data, q.nbytes); // h2d-batch-synced: mapped until final sync
                    rt.h2d(static_cast<float*>(w.i8.d_row) + offset, s.data, s.nbytes); // h2d-batch-synced: mapped until final sync
                    offset += n;
                }
                return w;
            }
            std::vector<uint16_t> buf;
            for (const auto& pair : parts) {
                const auto& t = tensor(pair.first + ".weight", {pair.second, k});
                const auto* p = reinterpret_cast<const uint16_t*>(t.data);
                buf.insert(buf.end(), p, p + t.nbytes / 2);
            }
            if (bf16) {
                w.w = rows(w.n, k);
                rt.h2d(w.w, buf.data(), buf.size() * sizeof(uint16_t));
                rt.sync();
            } else {
                w.i8 = upload_bf16_rows_as_int8_vnni(rt, buf.data(), w.n, k);
            }
            return w;
        };
        if (packed_fc) fc = proj({{"fc", H}}, 5 * H);
        else {
            fc.n = H;
            fc.k = 5 * H;
            fc.w = upload("fc.weight", {H, 5 * H});
        }
        if (offline) std::fprintf(stderr, "[nc-dflash2] loading prepacked %s (%s)\n",
                                  q4 ? "INT4" : "INT8", format->second.c_str());
        hn = upload("hidden_norm.weight", {H});
        fn = upload("norm.weight", {H});
        hidden_projection = upload("candidate_selector.hidden_projection.weight", {rank, H});
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& w = layers[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "self_attn.";
            w.in_norm = upload(p + "input_layernorm.weight", {H});
            w.mid_norm = upload(p + "post_attention_layernorm.weight", {H});
            w.qn = upload(a + "q_norm.weight", {D});
            w.kn = upload(a + "k_norm.weight", {D});
            w.base1 = upload(p + "attention_conv.base_kernel", {2, 4, H});
            w.base2 = upload(p + "mlp_conv.base_kernel", {2, 4, H});
            w.conv1 = proj({{p + "attention_conv.kernel_projection", coeffs}}, H);
            w.conv2 = proj({{p + "mlp_conv.kernel_projection", coeffs}}, H);
            w.qkv = proj({{a + "q_proj", H}, {a + "k_proj", KV * D}, {a + "v_proj", KV * D}}, H, &w.kv);
            // K,V rows occupy the final contiguous slice of the fused projection.
            if (!q4) w.kv = w.qkv;
            w.kv.n = 2 * KV * D;
            if (bf16) {
                w.kv.w = static_cast<uint16_t*>(w.qkv.w) + H * H;
            } else if (!q4) {
                w.kv.i8.q_pack = static_cast<uint8_t*>(w.qkv.i8.q_pack) + H * H;
                w.kv.i8.d_row = static_cast<float*>(w.qkv.i8.d_row) + H;
                w.kv.i8.N = w.kv.n;
            }
            w.out = proj({{a + "o_proj", H}}, H);
            w.up = proj({{p + "mlp.gate_proj", I}, {p + "mlp.up_proj", I}}, H);
            w.down = proj({{p + "mlp.down_proj", H}}, I);
            // Last layer is global and has no rotary positions. A zero frequency
            // leaves both halves unchanged in the shared Q/K normalization kernels.
            w.window = i == 4 ? max_seq + B : 4096;
            w.cap = std::min(max_seq, w.window);
            if (kv_i8) {
                w.key = alloc((size_t)w.cap * KV * D);
                w.value = alloc((size_t)w.cap * KV * D);
                w.k_sc = alloc((size_t)w.cap * KV * sizeof(float));
                w.v_sc = alloc((size_t)w.cap * KV * sizeof(float));
            } else {
                w.key = rows(w.cap, KV * D);
                w.value = rows(w.cap, KV * D);
            }
            std::array<float, D / 2> freq{};
            if (i != 4) {
                for (int j = 0; j < D / 2; ++j) freq[j] = std::pow(10000.f, -2.f * j / D);
            }
            w.freq = alloc(sizeof(freq));
            rt.h2d(w.freq, freq.data(), sizeof(freq));
            rt.sync();
        }
        rt.sync();
        if (st.tensors().size() != seen.size()) throw std::invalid_argument("NemoChonk DFlash2: unexpected sidecar tensors");
    }

    void mm(void* input, void* weight, void* result, int m, int n, int k) {
        if (k_bf16_gemv && k_bf16_gemv_m16 && m <= B &&
            ((k == 5 * H && n == H) || (k == H && n == rank))) {
            if (m <= 4) {
                rt.launch(k_bf16_gemv, (n + 7) / 8, 1, 1, 128, 1, 1, input, weight, result, m, n, k, k, n, 0, 0);
            } else {
                rt.launch(k_bf16_gemv_m16, (n + 7) / 8, 1, 1, 128, 1, 1, input, weight, result, m, n, k, k, n, 0, 0);
            }
            return;
        }
        rt.launch(k_mm, (n + 63) / 64, (m + 63) / 64, 1, 64, 1, 1, input, weight, result, m, n, k);
    }
    void project(void* input, const Projection& w, void* result, int m) {
        const int n = w.n, k = w.k;
        if (w.q4) {
            // Same on-register unpack as Muse. Only activations are staged.
            rt.launch(k_q4quant, m, 1, 1, 256, 1, 1, input, x8, sx, gsum, m, k);
            const int splits = nc_dflash_q4_splits(split_mode, m, n, k, k_q4split != nullptr, k_q4split8 != nullptr);
            if (splits == 8)
                rt.launch(k_q4split8, n / 16, 1, 1, 128, 1, 1, x8, sx, gsum, w.q4, w.sc4, w.off4, result, m, k, n);
            else if (splits == 4)
                rt.launch(k_q4split, n / 16, 1, 1, 64, 1, 1, x8, sx, gsum, w.q4, w.sc4, w.off4, result, m, k, n);
            else
                rt.launch(k_q4mm, n / 64, (m + 15) / 16, 1, 64, 1, 1, x8, sx, gsum, w.q4, w.sc4, w.off4, result, m, k, n);
            return;
        }
        if (w.w) {
            mm(input, w.w, result, m, n, k);
            return;
        }
        rt.launch(k_quant, m, 1, 1, 256, 1, 1, input, x8, sx, k);
        if (m > B) {
            const int lsz = m >= 256 ? 512 : 256;
            rt.launch(k_i8pre, (n + 255) / 256, (m + lsz/2 - 1) / (lsz/2), 1, lsz, 1, 1,
                      x8, sx, w.i8.q_pack, w.i8.d_row, result, m, n, k);
        } else if (n >= 4096) {
            rt.launch(k_i8, (n + 127) / 128, 1, 1, 128, 1, 1, x8, sx, w.i8.q_pack, w.i8.d_row, result, m, n, k);
        } else {
            rt.launch(k_i8split, (n + 31) / 32, 1, 1, 256, 1, 1, x8, sx, w.i8.q_pack, w.i8.d_row, result, m, n, k);
        }
    }

public:
    NcDFlashHead draft_head;
    NcDFlash(L0Runtime& runtime, const std::string& path, const std::string& kernels, int seq,
             ze_module_handle_t xe2_ops) : rt(runtime), max_seq(seq) {
        if (append && replay) {
            append_lists = reinterpret_cast<Append>(dlsym(RTLD_DEFAULT, "zeCommandListImmediateAppendCommandListsWithParameters"));
            if (!append_lists && append_explicit)
                throw std::runtime_error("NemoChonk DFlash2: immediate append unavailable");
        }
        std::ifstream file(path + "/config.json");
        if (!file) throw std::runtime_error("NemoChonk DFlash2: missing config.json");
        nc_validate_dflash_config(std::string(std::istreambuf_iterator<char>(file), {}));
        if (seq < B || seq > 1048576) throw std::invalid_argument("NemoChonk DFlash2: invalid context size");
        const size_t start = rt.alloc_device_bytes_.load();
        const std::string f128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
        const std::string f = f128 + " -cl-intel-256-GRF-per-thread";
        auto df = rt.load_module(kernels, "qwen3_dflash2", f);
        auto q4 = rt.load_module(kernels, "qwen4_dflash2", f);
        auto d128 = rt.load_module(kernels, "qwen4_dflash2_decode128", f128);
        auto q128 = rt.load_module(kernels, "qwen4_ops_decode128", f128);
        draft_head.init(rt, q128);
        auto ops = rt.load_module(kernels, "deepseek_v41_ops_decode128", f128);
        auto tiers = rt.load_module(kernels, "qwen4_i8_tiers", f + " -ze-opt-large-register-file");
        k_readout = rt.get_kernel(ops, "dsv41_slice_copy_bf16");
        k_mm = rt.get_kernel(df, "dflash2_bf16_xmx_m64_bf16");
        k_norm = rt.get_kernel(df, "dflash2_rmsnorm_plain_bf16");
        k_add = rt.get_kernel(df, "dflash2_add_rmsnorm_plain_bf16");
        k_ctx = rt.get_kernel(df, "dflash2_ctx_kv_norm_rope_store_bf16");
        k_conv = rt.try_get_kernel(df, "dflash2_grouped_conv4_bf16");
        if (!k_conv)
            throw std::runtime_error("NemoChonk DFlash2 requires four-tap convolution. Rebuild qwen3_dflash2 with kernels/build_all.sh");
        k_qkv = rt.get_kernel(q4, "q4df_qkv_norm_rope_bf16");
        k_attn = rt.get_kernel(q4, "q4df_block_attn_xmx_m16_bf16");
        if (nc_dflash_default_on("XE_NC_DFLASH_KV_I8")) {
            k_ctx_i8 = rt.try_get_kernel(q4, "q4df_ctx_kv_norm_rope_store_dev_i8");
            k_attn_i8 = rt.try_get_kernel(q4, "q4df_block_attn_xmx_m16_i8kv");
            kv_i8 = k_ctx_i8 && k_attn_i8;
            if (!kv_i8) std::fprintf(stderr, "[nc-dflash2] INT8 KV kernels unavailable, using BF16 KV\n");
        }
        if (nc_dflash_default_on("XE_NC_DFLASH_FC_GEMV")) {
            auto nc128 = rt.load_module(kernels, "nemochonk_ops_decode128", f128 + " -DNC_DECODE128_ONLY");
            k_bf16_gemv = rt.try_get_kernel(nc128, "nc_bf16_gemv_bf16");
            k_bf16_gemv_m16 = rt.try_get_kernel(nc128, "nc_bf16_gemv_bf16_m16");
        }
        k_merge = rt.get_kernel(q4, "q4df_attn_merge_bf16");
        k_silu = rt.get_kernel(xe2_ops, "silu_mul_bf16");
        k_quant = rt.get_kernel(q128, "qwen4_actq8_rows");
        k_i8 = rt.get_kernel(d128, "q4df_i8_dpas_m16_nosplit");
        k_i8split = rt.get_kernel(d128, "q4df_i8_dpas_m16_ks8");
        k_i8pre = rt.get_kernel(tiers, "qwen4_i8_row_w8a8_prefill");
        load(path, kernels, f128);
        if (kv_i8) {
            // Immutable {pos0, r0} per start position. Ingest can be queued
            // repeatedly without overwriting an in-flight host transfer.
            std::vector<int> args(static_cast<size_t>(max_seq) * 2);
            for (int i = 0; i < max_seq; ++i) args[2 * i] = i;
            ingest_args = static_cast<int*>(alloc(args.size() * sizeof(int)));
            L0Runtime::DmaUnwindGuard drain(rt);
            rt.h2d(ingest_args, args.data(), args.size() * sizeof(int));
            rt.sync();
        }
        taps = rows(tap_capacity, 5 * H);
        tmp = rows(tap_capacity, H);
        norm = rows(tap_capacity, H);
        qkv = rows(tap_capacity, H + 2 * KV * D);
        h = rows(B, H);
        h_mask = rows(B - 1, H);
        coeff = rows(B, coeffs);
        conv = rows(B, H);
        q = rows(B, H);
        key = rows(B, KV * D);
        val = rows(B, KV * D);
        part = alloc(B * Q * split_cap * D * sizeof(float));
        ml = alloc(B * Q * split_cap * 2 * sizeof(float));
        att = rows(B, H);
        gu = rows(B, 2 * I);
        act = rows(B, I);
        x8 = alloc(tap_capacity * (fc.w ? H : 5 * H));
        sx = alloc(tap_capacity * sizeof(float));
        d_anchor = alloc(64);
        selector_dev = rows(B, rank);
        noise_host = static_cast<uint16_t*>(rt.alloc_host(B * H * 2, 64));
        selector_host = static_cast<uint16_t*>(rt.alloc_host(B * rank * 2, 64));
        anchor_host = static_cast<int*>(rt.alloc_host(64, 64));
        std::fprintf(stderr, "[nc-dflash2] 5 layers, block=16, selector=32, %s projections, t16=%d, split_mode=%d, "
                     "sk4=%d, sk8=%d, kv=%s, fc_gemv=%d, max_splits=%d, %.2f GiB incl. KV and scratch\n",
                     bf16 ? "BF16" : gsum ? "W4A8" : "INT8", (int)q4_t16, gsum ? split_mode : 0,
                     k_q4split != nullptr, k_q4split8 != nullptr, kv_i8 ? "INT8" : "BF16",
                     k_bf16_gemv && k_bf16_gemv_m16, split_cap,
                     (rt.alloc_device_bytes_.load() - start) / 1073741824.0);
    }
    ~NcDFlash() {
        // A list can already be cached when its first submission fails.
        try { graphs.release(rt); }
        catch (...) { /* The owning runtime retries teardown of outstanding lists. */ }
    }
    void capture(int block_index, const void* src, int row_offset, int m) {
        nc_dflash_capture(rt, k_readout, taps, tap_capacity, block_index, src, row_offset, m);
    }
    NcDraftPrefixLayout prefix_layout(int target_pos) const {
        static_assert(KV == NcDraftPrefixLayout::heads && D == NcDraftPrefixLayout::head_dim);
        NcDraftPrefixLayout layout{target_pos, max_seq, kv_i8, {}};
        for (size_t i = 0; i < layers.size(); ++i) layout.caps[i] = layers[i].cap;
        return layout;
    }
    void* prefix_plane(size_t layer, size_t plane) const {
        const auto& w = layers.at(layer);
        const auto ptr = std::array<void*, 4>{w.key, w.value, w.k_sc, w.v_sc}.at(plane);
        if (!ptr) throw std::logic_error("Nano DFlash2: missing prefix plane");
        return ptr;
    }
    // Called inside the stage DMA guard. The owner synchronizes before the
    // snapshot leaves scope or the next forward reads the restored rows.
    void capture_prefix(NcDraftPrefix& snap, int target_pos) {
        graphs.require_healthy(rt);
        if (pos != target_pos) throw std::logic_error("Nano DFlash2: target and draft prefix positions differ");
        snap.layout = prefix_layout(target_pos);
        snap.data.resize(snap.layout.bytes());
        snap.layout.spans([&](size_t i, size_t plane, size_t off, size_t n) {
            rt.d2h(snap.data.data() + off, prefix_plane(i, plane), n);
        });
    }
    void restore_prefix(const NcDraftPrefix& snap, int target_pos) {
        graphs.require_healthy(rt);
        snap.validate(prefix_layout(target_pos));
        snap.layout.spans([&](size_t i, size_t plane, size_t off, size_t n) {
            rt.h2d(prefix_plane(i, plane), snap.data.data() + off, n); // h2d-batch-synced
        });
        pos = target_pos;
    }
    void reset() {
        graphs.require_healthy(rt);
        pos = 0;
    }
    void ingest(int start, int count) {
        graphs.require_healthy(rt);
        if (start != pos || count <= 0 || count > tap_capacity || start > max_seq - count)
            throw std::logic_error("NemoChonk DFlash2: inconsistent committed tap interval");
        project(taps, fc, tmp, count);
        rt.launch(k_norm, count, 1, 1, 256, 1, 1, tmp, hn, norm, H, eps);
        for (const auto& w : layers) {
            project(norm, w.kv, qkv, count);
            if (kv_i8) {
                rt.launch(k_ctx_i8, KV, count, 1, 64, 1, 1, qkv, w.kn, w.freq,
                          w.key, w.value, w.k_sc, w.v_sc, ingest_args + 2 * start, KV, w.cap, eps);
            } else {
                rt.launch(k_ctx, KV, count, 1, 64, 1, 1, qkv, w.kn, w.freq, w.key, w.value, start, KV, w.cap, eps);
            }
        }
        pos += count;
    }

    // Only the pending token and the fixed mask token use the target embedding table.
    // The host staging buffers are reused after the synchronous top-k readback.
    void* predict(int at, int anchor, int k, const uint16_t* embeddings) {
        if (pos != at || k < 1 || k >= B || at + k >= max_seq || anchor < 0 || anchor >= V || !embeddings)
            throw std::logic_error("NemoChonk DFlash2: invalid draft span");
        if (replay) graphs.before_staging(rt);
        else graphs.require_healthy(rt);
        if (h_mask_src != embeddings) {
            for (int i = 1; i < B; ++i)
                std::memcpy(noise_host + i * H, embeddings + (size_t)999 * H, H * 2);
            L0Runtime::DmaUnwindGuard drain(rt);
            rt.h2d(h_mask, noise_host + H, (size_t)(B - 1) * H * 2);
            rt.sync();
            h_mask_src = embeddings;
        }
        anchor_host[0] = at;
        anchor_host[1] = anchor;
        std::memcpy(noise_host, embeddings + (size_t)anchor * H, H * 2);
        NcDFlashShape shape{k, {}};
        static_assert(B == 16 && max_splits == 128);
        for (size_t i = 0; i < layers.size(); ++i)
            shape.splits[i] = std::min(split_cap, NcDFlashShape::partitions(pos, layers[i].window));
        if (replay) {
            const bool ran = graphs.run(rt, shape, [&] { emit_predict(shape); },
                [&](ze_command_list_handle_t list) {
                    if (!append_lists) return false;
                    ze_check(append_lists(rt.cmdlist_, 1, &list, nullptr, nullptr, 0, nullptr),
                             "NemoChonk DFlash2: append predict");
                    return true;
                });
            if (ran && !reported_replay) {
                std::fprintf(stderr, "[nc-dflash2] predict replay active, k=%d append=%d\n", k, int(append_lists != nullptr));
                reported_replay = true;
            }
        } else {
            emit_predict(shape);
        }
        return static_cast<uint16_t*>(norm) + H;
    }

private:
    void emit_predict(const NcDFlashShape& shape) {
        rt.h2d(d_anchor, anchor_host, 2 * sizeof(int));
        rt.h2d(h, noise_host, H * 2);
        rt.d2d(static_cast<uint16_t*>(h) + H, h_mask, (size_t)(B - 1) * H * 2);
        rt.launch(k_norm, B, 1, 1, 256, 1, 1, h, layers[0].in_norm, norm, H, eps);
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& w = layers[i];
            project(norm, w.conv1, coeff, B);
            rt.launch(k_conv, H/256, B, 1, 256, 1, 1, norm, coeff, w.base1, conv, H, 0);
            project(conv, w.qkv, qkv, B);
            rt.launch(k_qkv, Q + KV, B, 1, 64, 1, 1, qkv, w.qn, w.kn, w.freq, q, key, val, d_anchor, Q, KV, eps);
            const int splits = shape.splits[i];
            if (kv_i8) {
                rt.launch(k_attn_i8, KV, splits, 1, 256, 1, 1, q, w.key, w.value, w.k_sc, w.v_sc,
                          key, val, part, ml, d_anchor, B, Q, KV, w.window, w.cap, 0, 1.f / std::sqrt((float)D));
            } else {
                rt.launch(k_attn, KV, splits, 1, 256, 1, 1, q, w.key, w.value, key, val, part, ml, d_anchor, B, Q, KV,
                          w.window, w.cap, 0, 1.f / std::sqrt((float)D));
            }
            rt.launch(k_merge, Q, B, 1, 16, 1, 1, part, ml, att, Q, splits);
            project(att, w.out, tmp, B);
            rt.launch(k_conv, H/256, B, 1, 256, 1, 1, tmp, coeff, w.base1, conv, H, 1);
            rt.launch(k_add, B, 1, 1, 256, 1, 1, h, conv, w.mid_norm, norm, H, eps);
            project(norm, w.conv2, coeff, B);
            rt.launch(k_conv, H/256, B, 1, 256, 1, 1, norm, coeff, w.base2, conv, H, 0);
            project(conv, w.up, gu, B);
            rt.launch(k_silu, I / 2048, B, 1, 256, 1, 1, gu, act, I);
            project(act, w.down, tmp, B);
            rt.launch(k_conv, H/256, B, 1, 256, 1, 1, tmp, coeff, w.base2, conv, H, 1);
            void* next = (i + 1 == layers.size()) ? fn : layers[i + 1].in_norm;
            rt.launch(k_add, B, 1, 1, 256, 1, 1, h, conv, next, norm, H, eps);
        }
        const int k = shape.k;
        mm(static_cast<uint16_t*>(norm) + H, hidden_projection, selector_dev, k, rank, H);
        rt.d2h(selector_host, selector_dev, (size_t)k * rank * 2);
    }

public:
    template <class Rows>
    NcDFlashTree propose(int anchor, int count, const Rows& rows, bool branch, float floor, float temperature,
                         const NcDFlashDraw& draw) const {
        return branch ? selector->tree(anchor, selector_host, count, rows, floor, temperature)
                      : selector->chain(anchor, selector_host, count, rows, floor, temperature, draw);
    }
    void move_tap(int dst, int src) {
        constexpr size_t stride = 5 * H;
        auto* p = static_cast<uint16_t*>(taps);
        rt.d2d(p + dst * stride, p + src * stride, stride * 2);
    }
    int select(int row, int prev, const float* logits, const int* ids) const {
        return selector->select(prev, selector_host + row * rank, logits, ids, 32);
    }
};
} // namespace xe2
