// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "lfm3_model.hpp"
#include "host_util.hpp"
#include "lfm3_dflash2.hpp"
#include "loader_common.hpp"
#include "int8_vnni_upload.hpp"
#include "qwen4_exl3.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace xe2 {

namespace {

inline uint16_t lfm3_f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline uint64_t lfm3_fnv1a64(const void* data, size_t nbytes) noexcept { return fnv1a64(data, nbytes); }

inline Exl3PrefillDtype lfm3_read_xefitq_prefill_policy() {
    const PrefillPrecision pp = parse_prefill_precision(env_str("XE_PREFILL_PRECISION"));
    if (pp != PrefillPrecision::Auto) return prefill_precision_to_exl3_dtype(pp);
    if (const char* ex = env_str("XE_EXL3_PREFILL_DTYPE")) return parse_exl3_prefill_dtype(ex);
    return Exl3PrefillDtype::Auto;
}

struct Lfm3XeFitqSlot {
    XeFitqV4Linear w;
    L0Runtime* l0 = nullptr;
    void* d_suh_bf16 = nullptr;
    size_t suh_bf16_bytes = 0;
    uint64_t suh_hash = 0;

    Lfm3XeFitqSlot() = default;
    ~Lfm3XeFitqSlot() noexcept { release(); }
    Lfm3XeFitqSlot(const Lfm3XeFitqSlot&) = delete;
    Lfm3XeFitqSlot& operator=(const Lfm3XeFitqSlot&) = delete;
    Lfm3XeFitqSlot(Lfm3XeFitqSlot&& o) noexcept
        : w(std::move(o.w)),
          l0(std::exchange(o.l0, nullptr)),
          d_suh_bf16(std::exchange(o.d_suh_bf16, nullptr)),
          suh_bf16_bytes(std::exchange(o.suh_bf16_bytes, 0)),
          suh_hash(o.suh_hash) {}
    Lfm3XeFitqSlot& operator=(Lfm3XeFitqSlot&& o) noexcept {
        if (this != &o) {
            release();
            w = std::move(o.w);
            l0 = std::exchange(o.l0, nullptr);
            d_suh_bf16 = std::exchange(o.d_suh_bf16, nullptr);
            suh_bf16_bytes = std::exchange(o.suh_bf16_bytes, 0);
            suh_hash = o.suh_hash;
        }
        return *this;
    }

    bool valid() const noexcept { return w.valid(); }
    size_t total_vram_bytes() const noexcept { return w.total_vram_bytes() + suh_bf16_bytes; }

    void release() noexcept {
        if (l0 && d_suh_bf16) {
            try { l0->free_device(d_suh_bf16, suh_bf16_bytes); } catch (...) {}
            d_suh_bf16 = nullptr;
            suh_bf16_bytes = 0;
        }
        l0 = nullptr;
        w.release();
    }

    void load(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
              const std::string& prefix, const XeFitqV4ShardSpec& shard = {},
              XeFitqV4HMode h_in_mode = XeFitqV4HMode::H128) {
        Lfm3XeFitqSlot tmp;
        tmp.l0 = &rt;
        tmp.w.load(rt, st, stream, prefix, shard, h_in_mode);

        // XeFitqV4Linear::load already uploads w.d_suh_f16 / w.d_suh_bf16 onto the GPU.
        // Only compute suh_hash on CPU for q/k/v and gate/up ActQ reuse checks (0 extra VRAM, 0 extra syncs!).
        const std::string hdr_key = XeFitqV4Linear::find_header_key(st, prefix);
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        const uint32_t k_pad = tmp.w.hdr.k_pad;
        if (tmp.w.hdr.suh_is_fp16()) {
            const std::string sk = st.has(stem + ".suh_f16") ? (stem + ".suh_f16") : (stem + ".suh");
            const auto& tv = st.get(sk);
            const auto* full_suh = reinterpret_cast<const uint16_t*>(tv.data);
            tmp.suh_hash = lfm3_fnv1a64(full_suh + tmp.w.slice.col_begin, k_pad * sizeof(uint16_t));
        } else {
            const std::string sk = st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1") : (stem + ".suh");
            const auto& tv = st.get(sk);
            const auto* full_suh = reinterpret_cast<const uint8_t*>(tv.data);
            if ((tmp.w.slice.col_begin & 7u) == 0u && (k_pad & 7u) == 0u) {
                tmp.suh_hash = lfm3_fnv1a64(full_suh + (tmp.w.slice.col_begin >> 3), k_pad >> 3);
            } else {
                std::vector<uint8_t> bits(k_pad);
                for (uint32_t i = 0; i < k_pad; ++i) {
                    const uint32_t g = tmp.w.slice.col_begin + i;
                    bits[i] = static_cast<uint8_t>((full_suh[g >> 3] >> (g & 7u)) & 1u);
                }
                tmp.suh_hash = lfm3_fnv1a64(bits.data(), bits.size());
            }
        }
        *this = std::move(tmp);
    }
};

struct Lfm3XeFitqZipfRuntime {
    L0Runtime* l0 = nullptr;
    XeFitqZipfLmHeadGpu gpu;
    void* d_payload_all = nullptr;
    size_t payload_all_bytes = 0;
    void* d_tier_bpw_n16 = nullptr;
    size_t tier_bpw_bytes = 0;
    void* d_tier_payload_off = nullptr;
    size_t tier_off_bytes = 0;
    std::vector<uint64_t> tier_payload_off;
    uint32_t z_flags = 0;
    bool loaded = false;

    ~Lfm3XeFitqZipfRuntime() noexcept { release(); }

    void release() noexcept {
        if (l0) {
            auto free_b = [&](void*& p, size_t& sz) noexcept {
                if (p) { try { l0->free_device(p, sz); } catch (...) {} p = nullptr; sz = 0; }
            };
            free_b(d_payload_all, payload_all_bytes);
            free_b(d_tier_bpw_n16, tier_bpw_bytes);
            free_b(d_tier_payload_off, tier_off_bytes);
        }
        tier_payload_off.clear();
        gpu.release();
        l0 = nullptr;
        loaded = false;
    }

    static std::string find_zipf_header(const SafetensorsStore& st, const std::string& prefix) {
        return find_kroq_zipf_header_key(st, prefix);
    }

    // Loads KRZ1/XEZ4 Zipf tied embed_tokens onto GPU and optionally reconstructs BF16 rows for tied lm_head.
    void load(L0Runtime& rt, const SafetensorsStore& st, const std::string& prefix,
              int expect_vocab, int expect_hidden, std::vector<uint16_t>* out_lmhead_bf16,
              bool need_inv_perm = false) {
        XeFitqZipfHostData zdata = load_xefitq_zipf_from_store_or_throw(st, prefix, expect_vocab, expect_hidden);
        const XeFitqZipfHeader& zh = zdata.index.hdr;
        const auto& idx = zdata.index;
        if (zh.block_size != kKrz1DefaultBlockSize) {
            throw std::runtime_error("LFM3 KroQ Zipf GPU gather requires block_size == 64 (got " +
                                     std::to_string(zh.block_size) + ")");
        }

        if (out_lmhead_bf16 != nullptr) {
            out_lmhead_bf16->assign((size_t)zh.vocab_size * zh.hidden_size, 0u);
            std::vector<float> row_f32(zh.k_pad, 0.0f);
            for (uint32_t tok = 0; tok < zh.vocab_size; ++tok) {
                const uint8_t t = idx.get_row_tier(tok);
                const size_t t_words = idx.tier_payload_bytes(t) / sizeof(uint16_t);
                const auto t_span = std::span<const uint16_t>(zdata.payload_all.data() + zdata.tier_payload_off[t], t_words);
                if (!idx.decode_embed_row_f32(tok, t_span, zdata.row_scale, zdata.row_offset, zdata.suh_bit1, row_f32)) {
                    throw std::runtime_error("LFM3 KroQ Zipf decode_embed_row_f32 failed");
                }
                uint16_t* dst = out_lmhead_bf16->data() + (size_t)tok * zh.hidden_size;
                for (uint32_t k = 0; k < zh.hidden_size; ++k) dst[k] = lfm3_f32_to_bf16_rne(row_f32[k]);
            }
        }
        if (need_inv_perm) zdata.index.build_ram_inv_perm();

        const bool has_row_off = zh.has_row_offset() && !zdata.row_offset.empty();
        const bool has_suh_b1 = !zdata.suh_bit1.empty();
        const uint32_t k_zflags = build_xefitq_zipf_kernel_flags(zh, has_row_off, has_suh_b1);
        const auto tier_bpw = zdata.index.tier_bpw_n16;

        release();
        l0 = &rt;
        try {
            gpu.upload_index_tables(rt, std::move(zdata.index), zdata.row_scale, zdata.row_offset, zdata.suh_bit1);
            payload_all_bytes = zdata.payload_all.size() * sizeof(uint16_t);
            d_payload_all = rt.alloc_device(payload_all_bytes, 64);
            tier_bpw_bytes = tier_bpw.size() * sizeof(uint16_t);
            d_tier_bpw_n16 = rt.alloc_device(tier_bpw_bytes, 64);
            tier_off_bytes = zdata.tier_payload_off.size() * sizeof(uint64_t);
            d_tier_payload_off = rt.alloc_device(tier_off_bytes, 64);
            L0Runtime::DmaUnwindGuard dma_guard(rt);
            rt.h2d(d_payload_all, zdata.payload_all.data(), payload_all_bytes); // h2d-batch-synced
            rt.h2d(d_tier_bpw_n16, tier_bpw.data(), tier_bpw_bytes); // h2d-batch-synced
            rt.h2d(d_tier_payload_off, zdata.tier_payload_off.data(), tier_off_bytes); // h2d-batch-synced
            rt.sync();
        } catch (...) {
            release();
            throw;
        }

        tier_payload_off = std::move(zdata.tier_payload_off);
        z_flags = k_zflags;
        loaded = true;
    }
};

struct Lfm3XeFitqLayer {
    Lfm3XeFitqSlot qkv_proj;
    Lfm3XeFitqSlot q_proj;
    Lfm3XeFitqSlot k_proj;
    Lfm3XeFitqSlot v_proj;
    Lfm3XeFitqSlot attn_gate;
    Lfm3XeFitqSlot o_proj;
    Lfm3XeFitqSlot conv_in;
    Lfm3XeFitqSlot conv_out;
    Lfm3XeFitqSlot mlp_gate_up;
    Lfm3XeFitqSlot w1;
    Lfm3XeFitqSlot w3;
    Lfm3XeFitqSlot mlp_down;
};

struct Lfm3XeFitqScratch {
    L0Runtime* l0 = nullptr;
    void* d_a_f16 = nullptr;
    size_t a_f16_bytes = 0;
    void* d_a_i8 = nullptr;
    size_t a_i8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;
    int max_rows = 0;
    mutable XeFitqV4RotM1Cache rot_cache;

    ~Lfm3XeFitqScratch() noexcept { release(); }

    void release() noexcept {
        if (!l0) return;
        auto free_b = [&](void*& p, size_t& sz) noexcept {
            if (p) { try { l0->free_device(p, sz); } catch (...) {} p = nullptr; sz = 0; }
        };
        free_b(d_a_f16, a_f16_bytes);
        free_b(d_a_i8, a_i8_bytes);
        free_b(d_sx, sx_bytes);
        free_b(d_strip, strip_bytes);
        max_rows = 0;
        rot_cache.clear();
        l0 = nullptr;
    }

    void alloc(L0Runtime& rt, size_t max_m, size_t max_k) {
        release();
        l0 = &rt;
        try {
            a_f16_bytes = max_m * max_k * sizeof(uint16_t);
            a_i8_bytes  = max_m * max_k;
            sx_bytes    = max_m * std::max<size_t>(1u, max_k / 128u) * sizeof(float);
            strip_bytes = std::max<size_t>(16ULL << 20, 1024ULL * max_k * sizeof(uint16_t));
            d_a_f16 = rt.alloc_device(a_f16_bytes, 64);
            d_a_i8  = rt.alloc_device(a_i8_bytes, 64);
            d_sx    = rt.alloc_device(sx_bytes, 64);
            d_strip = rt.alloc_device(strip_bytes, 64);
            max_rows = static_cast<int>(max_m);
        } catch (...) {
            release();
            throw;
        }
    }
};

const void* lfm3_slot_suh_ptr(const Lfm3XeFitqSlot& slot, int& use_suh) noexcept {
    const void* p = xefitq_v4_suh_ptr(slot.w, use_suh);
    if (p != nullptr) return p;
    if (slot.d_suh_bf16 != nullptr) { use_suh = 1; return slot.d_suh_bf16; }
    use_suh = 0;
    return nullptr;
}

void launch_lfm3_xefitq_linear(L0Runtime& l0, const XeFitqV4Kernels& kernels, const Lfm3XeFitqScratch& sc,
                               const Lfm3XeFitqSlot& slot, const void* d_x_bf16, void* d_out_bf16,
                               int M, int ldc, int col_off, Exl3PrefillDtype policy,
                               const XeFitqV4EnvFlags& env, bool actq_prepped = false) {
    const XeFitqV4Linear& w = slot.w;
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int n_dim = static_cast<int>(w.hdr.n_pad);
    int use_suh = 0;
    const void* d_suh = lfm3_slot_suh_ptr(slot, use_suh);
    const bool use_h128_in = (w.h_in == XeFitqV4HMode::H128);

    if (M == 1) {
        void* dst = (col_off > 0)
            ? static_cast<void*>(static_cast<uint16_t*>(d_out_bf16) + col_off)
            : d_out_bf16;
        xefitq_v4_launch_decode_m1_fused(l0, kernels, w, d_x_bf16, d_suh, use_suh,
                                         dst, sc.d_strip, sc.strip_bytes);
        return;
    }
    sc.rot_cache.clear();

    const XeFitqV4Route route = select_xefitq_v4_route(M, w.hdr, policy, /*is_gemma4_12b=*/false, env);
    if (xefitq_v4_route_is_fp16(route)) {
        xefitq_v4_launch_prefill_fp16_exact(l0, kernels, w, d_x_bf16, d_suh,
                                            sc.d_a_f16, sc.d_strip, sc.strip_bytes,
                                            nullptr, d_out_bf16, M, ldc, col_off, use_suh,
                                            route == XeFitqV4Route::DirectRegBatchXmxF16);
        return;
    }

    static const bool no_g128 = env_flag_on("XE_KROQ_NO_G128");
    if (!actq_prepped && route == XeFitqV4Route::L2StripS8S8 && !no_g128 &&
        (k_dim & 127) == 0 && w.hdr.state_bits == 16u && kernels.has_prefill_g128() &&
        sc.sx_bytes >= static_cast<size_t>(M) * static_cast<size_t>(k_dim >> 7) * sizeof(float)) {
        xefitq_v4_launch_prefill_actq_g128(l0, kernels, d_x_bf16, d_suh,
                                           sc.d_a_i8, sc.d_sx, M, k_dim, use_h128_in, use_suh);
        xefitq_v4_launch_prefill_linear_g128(l0, kernels, w, sc.d_a_i8, sc.d_sx,
                                             sc.d_strip, sc.strip_bytes, nullptr, d_out_bf16, M, ldc, col_off);
        return;
    }

    if (!actq_prepped) {
        xefitq_v4_launch_prefill_actq(l0, kernels, d_x_bf16, d_suh,
                                      sc.d_a_i8, sc.d_sx, M, k_dim, use_h128_in, use_suh);
    }

    if (route == XeFitqV4Route::VerifyXmxM2_16 && ldc == n_dim && col_off == 0 && !w.hdr.use_h128_out()) {
        xefitq_v4_launch_verify_m2_16(l0, kernels, w, sc.d_a_i8, sc.d_sx, d_out_bf16, M);
        return;
    }

    xefitq_v4_launch_prefill_linear(l0, kernels, w, sc.d_a_i8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                                    nullptr, d_out_bf16, M, ldc, col_off, policy, /*is_gemma4_12b=*/false, env,
                                    [&]() {
                                        xefitq_v4_launch_prefill_fp16_exact(
                                            l0, kernels, w, d_x_bf16, d_suh,
                                            sc.d_a_f16, sc.d_strip, sc.strip_bytes,
                                            nullptr, d_out_bf16, M, ldc, col_off, use_suh);
                                    });
}

std::vector<float> lfm3_inv_freq_zero_tail(int head_dim, double theta, double partial) {
    std::vector<float> inv((size_t)head_dim / 2, 0.0f);
    const int rotary = std::clamp((int)std::lround(head_dim * partial), 0, head_dim) & ~1;
    for (int i = 0; i < rotary / 2; ++i) {
        inv[(size_t)i] = (float)std::pow(theta, -2.0 * (double)i / (double)head_dim);
    }
    return inv;
}

void* upload_bf16_exact(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                        const std::vector<int64_t>& shape) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("LFM3 expected BF16 for " + name + ", got " + tv.dtype);
    }
    if (tv.shape != shape) {
        std::string got;
        for (size_t i = 0; i < tv.shape.size(); ++i) got += (i ? "x" : "") + std::to_string(tv.shape[i]);
        std::string want;
        for (size_t i = 0; i < shape.size(); ++i) want += (i ? "x" : "") + std::to_string(shape[i]);
        throw std::runtime_error("LFM3 shape mismatch for " + name + ": got " + got + ", want " + want);
    }
    size_t elems = 1;
    for (int64_t x : shape) elems *= (size_t)x;
    if (tv.nbytes != elems * 2) throw std::runtime_error("LFM3 byte-size mismatch for " + name);
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
        SafetensorsStore::H2DStream stream(l0);
        stream.upload(st, tv, dev);
    } else {
        l0.h2d(dev, tv.data, tv.nbytes);
    }
    return dev;
}

Lfm3Linear load_linear_bf16(L0Runtime& l0, const SafetensorsStore& st,
                            const std::vector<std::string>& prefixes, int K, int N,
                            bool pad_n32 = false, const std::vector<int>& part_rows = {}) {
    if (!part_rows.empty() && part_rows.size() != prefixes.size())
        throw std::runtime_error("LFM3 fused linear row-contract arity mismatch at " + prefixes[0]);
    std::vector<const TensorView*> parts;
    int n_sum = 0;
    for (size_t pi = 0; pi < prefixes.size(); ++pi) {
        const auto& p = prefixes[pi];
        const auto& tv = st.get(p + ".weight");
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != K) {
            throw std::runtime_error("LFM3 expected BF16 [N," + std::to_string(K) + "] at " + p + ".weight");
        }
        const int rows = (int)tv.shape[0];
        const int want_rows = !part_rows.empty() ? part_rows[pi] : (prefixes.size() == 1 ? N : rows);
        if (rows != want_rows || tv.nbytes != (size_t)rows * K * 2) {
            throw std::runtime_error("LFM3 matrix shape/byte mismatch at " + p + ".weight");
        }
        n_sum += rows;
        parts.push_back(&tv);
    }
    const int n_dev = pad_n32 ? 32 : N;
    if (n_sum != N || n_dev < N) {
        throw std::runtime_error("LFM3 fused linear N mismatch at " + prefixes[0]);
    }
    const size_t bytes = (size_t)n_dev * K * 2;
    void* dev = l0.alloc_device(bytes, 64);
    if (parts.size() == 1 && !pad_n32) {
        const auto& tv = *parts[0];
        if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
            SafetensorsStore::H2DStream stream(l0);
            stream.upload(st, tv, dev);
        } else {
            l0.h2d(dev, tv.data, tv.nbytes);
            l0.sync();
        }
    } else {
        std::vector<uint16_t> host((size_t)n_dev * K, 0);
        int noff = 0;
        for (const auto* tv : parts) {
            const int nr = (int)tv->shape[0];
            const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
            for (int r = 0; r < nr; ++r) {
                std::memcpy(host.data() + (size_t)(noff + r) * K, src + (size_t)r * K, (size_t)K * 2);
            }
            noff += nr;
        }
        l0.h2d(dev, host.data(), bytes);
        l0.sync();
    }
    return {dev, K, n_dev};
}

void check_exact_tensor_count(const SafetensorsStore& st, size_t want, const char* what) {
    if (st.num_tensors() != want) {
        throw std::runtime_error(std::string("LFM3 ") + what + " tensor count mismatch: got " +
                                 std::to_string(st.num_tensors()) + ", want " + std::to_string(want));
    }
}

} // namespace

struct Lfm3Engine::XeFitqState {
    XeFitqV4EngineState core;
    XeFitqV4Kernels kernels;
    Lfm3XeFitqZipfRuntime zipf;
    Lfm3XeFitqScratch scratch;
    Exl3PrefillDtype prefill_policy = Exl3PrefillDtype::Auto;
    std::vector<Lfm3XeFitqLayer> layers;
    bool use_zipf_lmh = false;
};

Lfm3Engine::Lfm3Engine(L0Runtime& l0, const std::string& kernel_dir,
                       const std::string& model_dir, int max_seq,
                       const std::string& draft_dir, bool graph, bool int8_lm_head)
    : l0_(l0), max_seq_(max_seq), use_graph_replay_(graph) {
    if (max_seq_ < 16 || max_seq_ > 262144) {
        throw std::runtime_error("LFM3 max_seq must be in 16..262144");
    }
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir, int8_lm_head);
    alloc_scratch_and_kv();
    if (!draft_dir.empty()) drafter_ = std::make_unique<Lfm3DFlash2Drafter>(*this, kernel_dir, draft_dir);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string fmt_tag = xefitq_
        ? quant_format_display_name(xefitq_->core.info.detect)
        : std::string("BF16");
    const std::string zipf_tag = (xefitq_ && xefitq_->zipf.loaded)
        ? (std::string("+") + xefitq_->zipf.gpu.index.hdr.magic_name() +
           (xefitq_->use_zipf_lmh ? "-lmh" : ""))
        : std::string();
    std::printf("[lfm3] Loaded %d layers (%s%s, H=%d, I=%d, Hq=%d, Hkv=%d, V=%d, max_seq=%d, graph=%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, fmt_tag.c_str(),
                zipf_tag.c_str(),
                cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.vocab_size, max_seq_, use_graph_replay_ ? 1 : 0, ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

Lfm3Engine::~Lfm3Engine() = default;

void Lfm3Engine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_xe2_128_ = l0_.load_module(kernel_dir, "xe2_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE2_OPS_DECODE128_ONLY");
    mod_lfm_ = l0_.load_module(kernel_dir, "lfm3_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_ = l0_.load_module(kernel_dir, "qwen4_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    k_attn_dec_    = l0_.get_kernel(mod_xe2_128_, "attn_gqa_slm_bf16_d128");
    k_attn_pre_    = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d128");
    k_attn_pre_xmx_= l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
    k_attn_s2_     = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_    = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_   = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
    k_linear_m16_  = l0_.get_kernel(mod_xe2_, "gemma4_ple_project_xmx_bf16");

    k_conv_prefill_       = l0_.get_kernel(mod_lfm_, "lfm_conv_prefill_bf16");
    k_conv_state_update_  = l0_.get_kernel(mod_lfm_, "lfm_conv_state_update_bf16");
    k_conv_fused_small_l7_= l0_.get_kernel(mod_lfm_, "lfm_conv_fused_small_l7_bf16");
    k_conv_prefill_tiled_l7_ = l0_.get_kernel(mod_lfm_, "lfm_conv_prefill_tiled_l7_bf16");
    k_attn_gate_mul_      = l0_.get_kernel(mod_lfm_, "lfm_attn_gate_mul_bf16");
    k_attn_gate_mul_vec_  = l0_.get_kernel(mod_lfm_, "lfm_attn_gate_mul_vec_bf16");
    k_attn_pre_gqa4_xmx_  = l0_.get_kernel(mod_lfm_, "lfm_attn_prefill_gqa4_xmx_d128");
    k_sandwich_fused_     = l0_.get_kernel(mod_lfm_, "lfm_rmsnorm_residual_rmsnorm_bf16");
    k_copy_taps_          = l0_.get_kernel(mod_lfm_, "lfm3_copy_taps_bf16");
    k_zipf_lmh_k4_m16_    = l0_.get_kernel(mod_lfm_, "lfm_zipf_lmhead_k4_m16");
    k_zipf_lmh_k3p5_m16_  = l0_.get_kernel(mod_lfm_, "lfm_zipf_lmhead_k3p5_m16");
    k_zipf_lmh_k6_m16_    = l0_.get_kernel(mod_lfm_, "lfm_zipf_lmhead_k6_m16");
    k_bf16_gemm_fast_     = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_fast");
    k_bf16_gemm_v2_       = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_v2");
    k_bf16_actq_i8_       = l0_.get_kernel(mod_q4_, "qwen4_bf16_actq_i8_row");
    k_bf16_w_strip_i8_    = l0_.get_kernel(mod_q4_, "qwen4_bf16_w_strip_to_i8");
    k_i8_gemm_s8s8_       = l0_.get_kernel(mod_q4_, "qwen4_i8_gemm_s8s8_32x32");
    const PrefillPrecision pp = parse_prefill_precision(env_str("XE_PREFILL_PRECISION"));
    use_int8_prefill_ = (pp == PrefillPrecision::Int8) &&
                        k_bf16_actq_i8_ != nullptr && k_bf16_w_strip_i8_ != nullptr && k_i8_gemm_s8s8_ != nullptr;
}

void Lfm3Engine::load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir,
                                         bool int8_lm_head) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    cfg_ = parse_lfm3_config_json(txt);

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;
    const int q_n = cfg_.num_heads * cfg_.head_dim;
    const int kv_n = cfg_.num_kv_heads * cfg_.head_dim;
    const int qkv_n = q_n + 2 * kv_n;

    const std::vector<float> inv_full = lfm3_inv_freq_zero_tail(cfg_.head_dim, cfg_.rope_theta_full, cfg_.partial_rotary_full);
    const std::vector<float> inv_slide = lfm3_inv_freq_zero_tail(cfg_.head_dim, cfg_.rope_theta_sliding, cfg_.partial_rotary_sliding);
    const size_t inv_bytes = (size_t)(cfg_.head_dim / 2) * sizeof(float);
    d_inv_freq_full_ = l0_.alloc_device(inv_bytes, 64);
    d_inv_freq_sliding_ = l0_.alloc_device(inv_bytes, 64);
    l0_.h2d(d_inv_freq_full_, inv_full.data(), inv_bytes);
    l0_.h2d(d_inv_freq_sliding_, inv_slide.data(), inv_bytes);
    l0_.sync();

    SafetensorsStore st;
    st.open_dir(model_dir);
    const XeFitqDetectResult det = detect_xefitq_format_or_throw(st);
    const bool is_xefitq = (det.tag == QuantFormatTag::XeFitqV4 || det.tag == QuantFormatTag::XeFitqV4p1);
    if (!is_xefitq) {
        check_exact_tensor_count(st, 286, "target");
    } else {
        xefitq_ = std::make_unique<XeFitqState>();
        xefitq_->core.info.detect = det;
        xefitq_->core.info.num_layers = cfg_.num_layers;
        xefitq_->core.info.layer_end = cfg_.num_layers;
        xefitq_->core.env = read_xefitq_v4_env_flags();
        xefitq_->prefill_policy = lfm3_read_xefitq_prefill_policy();
        if (!xefitq_->kernels.try_load(l0_, kernel_dir)) {
            throw std::runtime_error("LFM3 XeFITQ v4: failed to load xefitq_v4_decode/xefitq_v4_prefill kernels");
        }
        xefitq_->layers.resize((size_t)cfg_.num_layers);
    }

    static const bool force_zipf_bf16 = env_bool("XE_XEFITQ_ZIPF_LMHEAD_BF16");
    std::vector<uint16_t> zipf_lmh_bf16;
    if (xefitq_ && !Lfm3XeFitqZipfRuntime::find_zipf_header(st, "model.embed_tokens").empty()) {
        const bool want_zipf_lmh = !int8_lm_head && !force_zipf_bf16 &&
                                   xefitq_->kernels.k_zipf_lmh_generic != nullptr;
        xefitq_->zipf.load(l0_, st, "model.embed_tokens", V, H,
                           want_zipf_lmh ? nullptr : &zipf_lmh_bf16,
                           want_zipf_lmh);
        xefitq_->use_zipf_lmh = want_zipf_lmh;
    } else {
        embed_tokens_ = upload_bf16_exact(l0_, st, "model.embed_tokens.weight", {V, H});
    }
    final_norm_ = upload_bf16_exact(l0_, st, "model.embedding_norm.weight", {H});

    if (int8_lm_head) {
        ze_module_handle_t mod_i8 = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128",
            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_lm_head_i8_row_ = l0_.get_kernel(mod_i8, "qwen4_i8_lm_head_row_w8a16");
        const uint16_t* lm_src = !zipf_lmh_bf16.empty()
            ? zipf_lmh_bf16.data()
            : reinterpret_cast<const uint16_t*>(st.get("model.embed_tokens.weight").data);
        core::XeLinear lmi = upload_bf16_rows_as_int8_vnni(l0_, lm_src, V, H);
        lm_head_i8_w_ = lmi.q_pack;
        lm_head_i8_sc_ = lmi.d_row;
        use_int8_lmh_ = true;
    }
    if (!zipf_lmh_bf16.empty()) {
        if (!use_int8_lmh_) {
            const size_t bytes = zipf_lmh_bf16.size() * sizeof(uint16_t);
            lm_head_ = l0_.alloc_device(bytes, 64);
            l0_.h2d(lm_head_, zipf_lmh_bf16.data(), bytes);
            l0_.sync();
        }
    } else {
        lm_head_ = embed_tokens_; // official checkpoint is tied; strict config rejects untied variants
    }

    SafetensorsStore::H2DStream stream(l0_);
    std::vector<std::vector<uint16_t>> conv_lh_staging;
    conv_lh_staging.reserve((size_t)cfg_.num_layers);
    L0Runtime::DmaUnwindGuard conv_dma_guard(l0_);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[(size_t)l];
        const std::string lp = "model.layers." + std::to_string(l);
        const std::string& type = cfg_.layer_types[(size_t)l];
        lw.is_attention = (type != "conv");
        lw.is_sliding = (type == "sliding_attention");
        lw.operator_norm      = upload_bf16_exact(l0_, st, lp + ".operator_norm.weight", {H});
        lw.post_operator_norm = upload_bf16_exact(l0_, st, lp + ".post_operator_norm.weight", {H});
        lw.ffn_norm           = upload_bf16_exact(l0_, st, lp + ".ffn_norm.weight", {H});
        lw.post_ffn_norm      = upload_bf16_exact(l0_, st, lp + ".post_ffn_norm.weight", {H});

        auto try_load_xf = [&](Lfm3XeFitqSlot& slot, const std::string& prefix) -> bool {
            if (!xefitq_ || !XeFitqV4Linear::has_layer(st, prefix)) return false;
            slot.load(l0_, st, &stream, prefix);
            xefitq_->core.info.total_vram_bytes += slot.total_vram_bytes();
            return true;
        };

        if (lw.is_attention) {
            lw.q_norm = upload_bf16_exact(l0_, st, lp + ".self_attn.q_norm.weight", {cfg_.head_dim});
            lw.k_norm = upload_bf16_exact(l0_, st, lp + ".self_attn.k_norm.weight", {cfg_.head_dim});
            auto* xl = xefitq_ ? &xefitq_->layers[(size_t)l] : nullptr;
            if (xl && try_load_xf(xl->qkv_proj, lp + ".self_attn.qkv_proj")) {
                lw.qkv_proj = {nullptr, H, qkv_n};
            } else if (xl && XeFitqV4Linear::has_layer(st, lp + ".self_attn.q_proj") &&
                       XeFitqV4Linear::has_layer(st, lp + ".self_attn.k_proj") &&
                       XeFitqV4Linear::has_layer(st, lp + ".self_attn.v_proj")) {
                try_load_xf(xl->q_proj, lp + ".self_attn.q_proj");
                try_load_xf(xl->k_proj, lp + ".self_attn.k_proj");
                try_load_xf(xl->v_proj, lp + ".self_attn.v_proj");
                lw.qkv_proj = {nullptr, H, qkv_n};
            } else {
                lw.qkv_proj = load_linear_bf16(l0_, st, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, H, qkv_n,
                                               false, {q_n, kv_n, kv_n});
            }
            if (xl && try_load_xf(xl->attn_gate, lp + ".self_attn.gate_proj")) {
                lw.attn_gate = {nullptr, H, 32};
            } else {
                lw.attn_gate = load_linear_bf16(l0_, st, {lp + ".self_attn.gate_proj"}, H, cfg_.num_heads, true);
            }
            if (xl && try_load_xf(xl->o_proj, lp + ".self_attn.o_proj")) {
                lw.o_proj = {nullptr, q_n, H};
            } else {
                lw.o_proj = load_linear_bf16(l0_, st, {lp + ".self_attn.o_proj"}, q_n, H);
            }
        } else {
            const std::string cw_name = lp + ".conv.conv.weight";
            lw.conv_w = upload_bf16_exact(l0_, st, cw_name, {H, 1, cfg_.conv_kernel_size});
            const auto& cw_tv = st.get(cw_name);
            const auto* cw_src = reinterpret_cast<const uint16_t*>(cw_tv.data);
            const int Lc = cfg_.conv_kernel_size;
            conv_lh_staging.emplace_back((size_t)Lc * (size_t)H);
            auto& lh = conv_lh_staging.back();
            for (int c = 0; c < H; ++c) {
                for (int k = 0; k < Lc; ++k) {
                    lh[(size_t)k * H + c] = cw_src[(size_t)c * Lc + k];
                }
            }
            lw.conv_w_lh = l0_.alloc_device(lh.size() * sizeof(uint16_t), 64);
            l0_.h2d(lw.conv_w_lh, lh.data(), lh.size() * sizeof(uint16_t)); // h2d-batch-synced
            auto* xl = xefitq_ ? &xefitq_->layers[(size_t)l] : nullptr;
            if (xl && try_load_xf(xl->conv_in, lp + ".conv.in_proj")) {
                lw.conv_in = {nullptr, H, 3 * H};
            } else {
                lw.conv_in = load_linear_bf16(l0_, st, {lp + ".conv.in_proj"}, H, 3 * H);
            }
            if (xl && try_load_xf(xl->conv_out, lp + ".conv.out_proj")) {
                lw.conv_out = {nullptr, H, H};
            } else {
                lw.conv_out = load_linear_bf16(l0_, st, {lp + ".conv.out_proj"}, H, H);
            }
        }
        auto* xl = xefitq_ ? &xefitq_->layers[(size_t)l] : nullptr;
        if (xl && try_load_xf(xl->mlp_gate_up, lp + ".feed_forward.gate_up_proj")) {
            lw.mlp_gate_up = {nullptr, H, 2 * I};
        } else if (xl && XeFitqV4Linear::has_layer(st, lp + ".feed_forward.w1") &&
                   XeFitqV4Linear::has_layer(st, lp + ".feed_forward.w3")) {
            try_load_xf(xl->w1, lp + ".feed_forward.w1");
            try_load_xf(xl->w3, lp + ".feed_forward.w3");
            lw.mlp_gate_up = {nullptr, H, 2 * I};
        } else {
            lw.mlp_gate_up = load_linear_bf16(l0_, st, {lp + ".feed_forward.w1", lp + ".feed_forward.w3"}, H, 2 * I,
                                              false, {I, I});
        }
        if (xl && try_load_xf(xl->mlp_down, lp + ".feed_forward.w2")) {
            lw.mlp_down = {nullptr, I, H};
        } else {
            lw.mlp_down = load_linear_bf16(l0_, st, {lp + ".feed_forward.w2"}, I, H);
        }
    }

    int attn_layers = 0;
    for (const auto& lw : layers_) attn_layers += lw.is_attention ? 1 : 0;
    const size_t kv_one = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2;
    l0_.check_vram_budget((size_t)attn_layers * 2ULL * kv_one + (320ULL << 20), "LFM3 (attention KV + scratch)");
    l0_.sync();
    st.close_all();
}

void Lfm3Engine::alloc_scratch_and_kv() {
    const size_t M = (size_t)max_batch_;
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t I = (size_t)cfg_.intermediate_size;
    const size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t q_n = (size_t)cfg_.num_heads * cfg_.head_dim;
    const size_t kv_bytes = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (lw.is_attention) {
            lw.k_cache = l0_.alloc_device(kv_bytes, 64);
            lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        } else {
            const size_t cs = 32ULL * H * sizeof(uint16_t);
            lw.conv_state = l0_.alloc_device(cs, 64);
            l0_.memset_zero(lw.conv_state, cs);
        }
    }
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkv_       = l0_.alloc_device(M * qkv_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * 32 * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * 32 * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);
    d_attn_gate_ = l0_.alloc_device(M * 32 * 2, 64);
    d_conv_bcx_  = l0_.alloc_device(M * 3 * H * 2, 64);
    d_conv_y_    = l0_.alloc_device(M * H * 2, 64);
    if (use_int8_prefill_) {
        const size_t max_k = std::max(H, I);
        pre_wi8_bytes_ = std::max<size_t>(8ULL << 20, 256ULL * max_k);
        d_pre_ai8_ = l0_.alloc_device(M * max_k, 64);
        d_pre_sx_  = l0_.alloc_device(M * sizeof(float), 64);
        d_pre_wi8_ = l0_.alloc_device(pre_wi8_bytes_, 64);
        d_pre_wsc_ = l0_.alloc_device(std::max<size_t>(16384, 2 * I) * sizeof(float), 64);
    }
    if (xefitq_) {
        const size_t max_k = std::max({H, I, q_n});
        xefitq_->scratch.alloc(l0_, M, max_k);
    }

    num_lm_wg_ = (cfg_.vocab_size + 1023) / 1024;
    const int max_lm_wg = std::max(num_lm_wg_, (cfg_.vocab_size + 127) / 128);
    d_wg_max_val_ = l0_.alloc_device((size_t)max_logits_rows_ * max_lm_wg * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * max_lm_wg * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_logits_rows_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device((size_t)max_logits_rows_ * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_          = l0_.alloc_device((size_t)max_logits_rows_ * 2 * sizeof(float), 64);
    d_logits_        = l0_.alloc_device((size_t)max_logits_rows_ * cfg_.vocab_size * sizeof(float), 64);

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)std::max(max_batch_, max_logits_rows_) * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 2 * sizeof(float), 64));
    l0_.sync();
}

void Lfm3Engine::reset_state() {
    l0_.sync();
    imm_dirty_ = false;
    graph_topk64_valid_ = false;
    graph_topk64_rows_ = 0;
    if (drafter_) drafter_->reset_state();
}

void Lfm3Engine::enable_aux_taps(const std::vector<int>& layer_ids) {
    if (layer_ids.empty()) throw std::runtime_error("LFM3 aux tap list is empty");
    for (int id : layer_ids) {
        if (id < 0 || id >= cfg_.num_layers) throw std::runtime_error("LFM3 aux tap layer out of range");
    }
    if (aux_tap_layers_ == layer_ids) return;
    aux_tap_layers_ = layer_ids;
    d_aux_taps_ = l0_.alloc_device((size_t)max_batch_ * layer_ids.size() * cfg_.hidden_size * 2, 64);
}

void Lfm3Engine::launch_embed(void* d_tok_ids, void* d_out, int M) {
    const int H = cfg_.hidden_size;
    if (xefitq_ && xefitq_->zipf.loaded) {
        const auto& z = xefitq_->zipf;
        const auto& zh = z.gpu.index.hdr;
        xefitq_v4_launch_zipf_embed(
            l0_, xefitq_->kernels, d_tok_ids, z.gpu.d_row_tier, z.gpu.d_block_prefix,
            z.d_tier_bpw_n16, z.d_tier_payload_off, z.d_payload_all,
            z.gpu.d_row_scale, z.gpu.d_row_offset, z.gpu.d_suh_bit1, d_out,
            M, (int)zh.vocab_size, (int)zh.hidden_size, (int)zh.k_pad, (int)zh.num_tiers, z.z_flags);
        return;
    }
    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids, d_out, H, 1.0f);
}

void Lfm3Engine::launch_dense_linear(const Lfm3Linear& lin, void* x, void* out, int M) {
    static const bool m16_fast = [] {
        const char* v = std::getenv("XE_LFM3_M16_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (M <= 16 && m16_fast) {
        // 64N x 128-thread XMX tile: 2x the active work-groups/threads of the 128N x 64-thread PLE tile for
        // M <= 16 decode/verify, same k-ascending BF16 DPAS order (M-invariant across M=1..16).
        l0_.launch(k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
        return;
    }
    if (M <= 16) {
        // One XMX reduction shape for every serial/verify row count: this is the M-invariance contract.
        l0_.launch(k_linear_m16_, (uint32_t)((lin.N + 127) / 128), (uint32_t)((M + 15) / 16), 1,
                   64u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K, 1.0f);
        return;
    }
    if (use_int8_prefill_ && M >= 128 && lin.N > 512 && (lin.K % 64) == 0 && d_pre_ai8_ != nullptr) {
        l0_.launch(k_bf16_actq_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                   x, d_pre_ai8_, d_pre_sx_, M, lin.K);
        int strip_n = (int)(pre_wi8_bytes_ / (size_t)lin.K) & ~255;
        if (strip_n < 256) strip_n = 256;
        const uint32_t gy = (uint32_t)((M + 255) / 256);
        for (int n_begin = 0; n_begin < lin.N; n_begin += strip_n) {
            const int n_cnt = std::min(strip_n, lin.N - n_begin);
            l0_.launch(k_bf16_w_strip_i8_, (uint32_t)n_cnt, 1u, 1u, 128u, 1u, 1u,
                       lin.bf16_w, d_pre_wi8_, d_pre_wsc_, n_begin, n_cnt, lin.K);
            l0_.launch(k_i8_gemm_s8s8_, (uint32_t)((n_cnt + 127) / 128), gy, 1u, 512u, 1u, 1u,
                       d_pre_ai8_, d_pre_sx_, d_pre_wi8_, d_pre_wsc_, out, M, n_cnt, lin.K, lin.N, n_begin);
        }
        return;
    }
    if (k_bf16_gemm_v2_ != nullptr && M >= 128 && lin.N > 512) {
        l0_.launch(k_bf16_gemm_v2_, (uint32_t)((lin.N + 255) / 256), (uint32_t)((M + 255) / 256), 1,
                   512u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K, 8);
    } else {
        l0_.launch(k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
    }
}

void Lfm3Engine::launch_lm_head(void* norm_in, void* logits_out, int lm_M) {
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    if (use_int8_lmh_) {
        const uint32_t nwg = (uint32_t)((V + 127) / 128);
        for (int r0 = 0; r0 < lm_M; r0 += 8) {
            const int rm = std::min(8, lm_M - r0);
            void* x_r = static_cast<uint16_t*>(norm_in) + (size_t)r0 * H;
            void* lg_r = static_cast<float*>(logits_out) + (size_t)r0 * V;
            void* mv_r = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * nwg;
            void* mi_r = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * nwg;
            l0_.launch(k_lm_head_i8_row_, nwg, 1, 1, 128, 1, 1,
                       x_r, lm_head_i8_w_, lm_head_i8_sc_, lg_r, mv_r, mi_r, rm, V, H);
        }
        return;
    }
    if (xefitq_ && xefitq_->use_zipf_lmh && xefitq_->zipf.loaded) {
        const auto& z = xefitq_->zipf;
        const auto& zh = z.gpu.index.hdr;
        const bool can_batch = (lm_M > 1 && lm_M <= 16) &&
                               ((z.z_flags & (1u << 5)) != 0u) && ((z.z_flags & (1u << 3)) == 0u) &&
                               !env_flag_on("XE_LFM3_NO_ZIPF_BATCH");
        if (can_batch) {
            const auto* base = static_cast<const uint16_t*>(z.d_payload_all);
            const auto& bpw = z.gpu.index.tier_bpw_n16;
            const auto& offs = z.gpu.index.tier_offsets;
            for (size_t t = 0; t < bpw.size(); ++t) {
                const uint32_t row0 = offs[t];
                const int rows = static_cast<int>(offs[t + 1u] - row0);
                if (rows <= 0) continue;
                const uint32_t n16 = bpw[t];
                const void* tp = base + z.tier_payload_off[t];
                ze_kernel_handle_t bk = (n16 == 64u) ? k_zipf_lmh_k4_m16_
                                      : (n16 == 56u) ? k_zipf_lmh_k3p5_m16_
                                      : (n16 == 96u) ? k_zipf_lmh_k6_m16_ : nullptr;
                if (bk != nullptr) {
                    const uint32_t gx = static_cast<uint32_t>((rows + 31) / 32);
                    l0_.launch(bk, gx, 1u, 1u, 64u, 1u, 1u,
                               norm_in, tp, z.gpu.d_row_scale, z.gpu.d_suh_bit1,
                               z.gpu.d_inv_perm, logits_out,
                               row0, rows, lm_M, V, (int)zh.hidden_size, (int)zh.k_pad, z.z_flags);
                } else {
                    const uint32_t gx = static_cast<uint32_t>((rows + 63) / 64);
                    for (int r0 = 0; r0 < lm_M; ++r0) {
                        void* x_r = static_cast<uint16_t*>(norm_in) + (size_t)r0 * H;
                        void* lg_r = static_cast<float*>(logits_out) + (size_t)r0 * V;
                        l0_.launch(xefitq_->kernels.k_zipf_lmh_generic, gx, 1u, 1u, 256u, 1u, 1u,
                                   x_r, tp, z.gpu.d_row_scale, z.gpu.d_row_offset, z.gpu.d_suh_bit1,
                                   z.gpu.d_inv_perm, lg_r,
                                   row0, rows, (int)zh.hidden_size, (int)zh.k_pad, n16, z.z_flags);
                    }
                }
            }
            return;
        }
        for (int r0 = 0; r0 < lm_M; ++r0) {
            void* x_r = static_cast<uint16_t*>(norm_in) + (size_t)r0 * H;
            void* lg_r = static_cast<float*>(logits_out) + (size_t)r0 * V;
            xefitq_v4_launch_zipf_lmhead(
                l0_, xefitq_->kernels, x_r, z.d_payload_all,
                z.gpu.index.tier_bpw_n16, z.gpu.index.tier_offsets, z.tier_payload_off,
                z.gpu.d_row_scale, z.gpu.d_row_offset, z.gpu.d_suh_bit1, z.gpu.d_inv_perm,
                lg_r, (int)zh.hidden_size, (int)zh.k_pad, z.z_flags);
        }
        return;
    }
    l0_.launch(k_lm_head_xmx_, (uint32_t)((V + 127) / 128), (uint32_t)((lm_M + 15) / 16), 1,
               64u, 1, 1, norm_in, lm_head_, logits_out, lm_M, V, H, 0.0f);
}

void Lfm3Engine::enqueue_step_body(int M, bool compute_lm_head, void* logits_ptr, bool want_topk) {
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int qn = Hq * D;
    const int kvn = Hkv * D;
    const int qkv_n = qn + 2 * kvn;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);

    launch_embed(d_tok_ids_, d_hidden_, M);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_hidden_, layers_[0].operator_norm, d_norm_, H, cfg_.rms_norm_eps);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[(size_t)l];
        const auto* xl = xefitq_ ? &xefitq_->layers[(size_t)l] : nullptr;
        auto project_bytes = [&](const char* name, size_t bytes, auto launch) {
            l0_.ts_project(M, l, name, [&] { return bytes; }, launch);
        };
        auto slot_or_bf16_bytes = [&](const Lfm3XeFitqSlot* slot, const Lfm3Linear& lin) -> size_t {
            if (xefitq_ && slot && slot->valid()) return slot->w.total_vram_bytes();
            return (size_t)lin.N * (size_t)lin.K * 2;
        };
        auto launch_slot_or_bf16 = [&](const Lfm3XeFitqSlot* slot, const Lfm3Linear& lin, void* x, void* out) {
            if (xefitq_ && slot && slot->valid()) {
                launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, *slot, x, out,
                                          M, lin.N, 0,
                                          xefitq_->prefill_policy, xefitq_->core.env);
            } else {
                launch_dense_linear(lin, x, out, M);
            }
        };
        if (lw.is_attention) {
            size_t qkv_bytes = (size_t)lw.qkv_proj.N * (size_t)lw.qkv_proj.K * 2;
            if (xl && xl->qkv_proj.valid()) qkv_bytes = xl->qkv_proj.w.total_vram_bytes();
            else if (xl && xl->q_proj.valid() && xl->k_proj.valid() && xl->v_proj.valid())
                qkv_bytes = xl->q_proj.w.total_vram_bytes() + xl->k_proj.w.total_vram_bytes() + xl->v_proj.w.total_vram_bytes();
            project_bytes("qkv_proj", qkv_bytes, [&] {
                if (xl && xl->qkv_proj.valid()) {
                    launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->qkv_proj,
                                              d_norm_, d_qkv_, M, qkv_n, 0,
                                              xefitq_->prefill_policy, xefitq_->core.env);
                } else if (xl && xl->q_proj.valid() && xl->k_proj.valid() && xl->v_proj.valid()) {
                    const bool same_suh = (xl->q_proj.suh_hash == xl->k_proj.suh_hash) &&
                                          (xl->q_proj.suh_hash == xl->v_proj.suh_hash);
                    const bool same_hin = xl->q_proj.w.h_in == xl->k_proj.w.h_in &&
                                          xl->q_proj.w.h_in == xl->v_proj.w.h_in;
                    const bool can_triple = (M == 1) && same_suh && same_hin &&
                                            !xefitq_->core.env.no_fuse &&
                                            xefitq_->kernels.k_triple_qkv != nullptr &&
                                            xl->q_proj.w.hdr.state_bits == 16u && xl->k_proj.w.hdr.state_bits == 16u && xl->v_proj.w.hdr.state_bits == 16u &&
                                            xl->q_proj.w.hdr.n16 == 64u && xl->k_proj.w.hdr.n16 == 64u && xl->v_proj.w.hdr.n16 == 64u &&
                                            xl->q_proj.w.hdr.n_out == xl->q_proj.w.hdr.n_pad &&
                                            xl->k_proj.w.hdr.n_out == xl->k_proj.w.hdr.n_pad &&
                                            xl->v_proj.w.hdr.n_out == xl->v_proj.w.hdr.n_pad &&
                                            xl->k_proj.w.hdr.n_pad == xl->v_proj.w.hdr.n_pad &&
                                            xl->q_proj.w.hdr.n_pad >= xl->k_proj.w.hdr.n_pad &&
                                            !xl->q_proj.w.hdr.use_h128_out() && !xl->k_proj.w.hdr.use_h128_out() && !xl->v_proj.w.hdr.use_h128_out();
                    if (can_triple) {
                        const int h_in_mode = (xl->q_proj.w.h_in == XeFitqV4HMode::H128) ? 2
                                            : (xl->q_proj.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
                        int use_suh = 0;
                        const void* d_suh = lfm3_slot_suh_ptr(xl->q_proj, use_suh);
                        xefitq_v4_rotate_m1_cached(
                            l0_, xefitq_->kernels, xefitq_->scratch.rot_cache,
                            d_norm_, d_suh, xefitq_->scratch.d_a_f16,
                            static_cast<int>(xl->q_proj.w.hdr.k_pad),
                            use_suh, h_in_mode);
                        auto* q_out = static_cast<uint16_t*>(d_qkv_);
                        auto* k_out = q_out + qn;
                        auto* v_out = k_out + kvn;
                        xefitq_v4_launch_triple_qkv(
                            l0_, xefitq_->kernels, xl->q_proj.w, xl->k_proj.w, xl->v_proj.w,
                            xefitq_->scratch.d_a_f16, nullptr, q_out, k_out, v_out,
                            /*apply_in_h16=*/0,
                            (xl->q_proj.w.h_out == XeFitqV4HMode::H16 ? 1 : 0),
                            xefitq_->core.env);
                    } else {
                        const bool reuse_kv = (M > 1) && same_suh && same_hin &&
                            (xl->q_proj.w.hdr.k_pad == xl->k_proj.w.hdr.k_pad) &&
                            (xl->q_proj.w.hdr.k_pad == xl->v_proj.w.hdr.k_pad) &&
                            (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->q_proj.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env))) &&
                            (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->k_proj.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env))) &&
                            (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->v_proj.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env)));
                        launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->q_proj,
                                                  d_norm_, d_qkv_, M, qkv_n, 0,
                                                  xefitq_->prefill_policy, xefitq_->core.env);
                        launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->k_proj,
                                                  d_norm_, d_qkv_, M, qkv_n, qn,
                                                  xefitq_->prefill_policy, xefitq_->core.env, reuse_kv);
                        launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->v_proj,
                                                  d_norm_, d_qkv_, M, qkv_n, qn + kvn,
                                                  xefitq_->prefill_policy, xefitq_->core.env, reuse_kv);
                    }
                } else {
                    launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M);
                }
            });
            project_bytes("attn_gate", slot_or_bf16_bytes(xl ? &xl->attn_gate : nullptr, lw.attn_gate), [&] {
                launch_slot_or_bf16(xl ? &xl->attn_gate : nullptr, lw.attn_gate, d_norm_, d_attn_gate_);
            });
            void* invf = lw.is_sliding ? d_inv_freq_sliding_ : d_inv_freq_full_;
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, invf, lw.q_norm, lw.k_norm,
                       d_q_, lw.k_cache, lw.v_cache, Hq, Hkv, D, 1, cfg_.rms_norm_eps);
            const int sw = lw.is_sliding ? cfg_.sliding_window : 0;
            if (M > max_decode_batch_) {
                if (k_attn_pre_gqa4_xmx_ != nullptr && gqa == 4 && D == 128 &&
                    !env_flag_on("XE_LFM3_NO_GQA4_XMX")) {
                    l0_.launch(k_attn_pre_gqa4_xmx_, (uint32_t)((M + 31) / 32), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_, M, Hq, Hkv, sw, attn_scale);
                } else if (!lw.is_sliding) {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                } else {
                    l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                               M, Hq, Hkv, D, sw, 0, attn_scale);
                }
            } else {
                // Fixed split geometry: full attention always 32, sliding attention always 1.
                const int ns = lw.is_sliding ? 1 : 32;
                l0_.launch(k_attn_dec_, (uint32_t)ns, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(std::max(8, gqa) * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, ns, sw, max_seq_, attn_scale);
                if (ns > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, (uint32_t)D, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns);
                }
            }
            if (k_attn_gate_mul_vec_ != nullptr && Hq == 16 && D == 128) {
                l0_.launch(k_attn_gate_mul_vec_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_attn_out_, d_attn_gate_, d_attn_out_);
            } else {
                l0_.launch(k_attn_gate_mul_, (uint32_t)((qn + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                           d_attn_out_, d_attn_gate_, d_attn_out_, Hq, D);
            }
            project_bytes("o_proj", slot_or_bf16_bytes(xl ? &xl->o_proj : nullptr, lw.o_proj), [&] {
                launch_slot_or_bf16(xl ? &xl->o_proj : nullptr, lw.o_proj, d_attn_out_, d_o_out_);
            });
        } else {
            project_bytes("conv_in", slot_or_bf16_bytes(xl ? &xl->conv_in : nullptr, lw.conv_in), [&] {
                launch_slot_or_bf16(xl ? &xl->conv_in : nullptr, lw.conv_in, d_norm_, d_conv_bcx_);
            });
            const bool fast_conv = (cfg_.conv_kernel_size == 7) && (lw.conv_w_lh != nullptr) &&
                                   !env_flag_on("XE_LFM3_NO_FAST_CONV");
            if (fast_conv && M <= 25 && k_conv_fused_small_l7_ != nullptr) {
                l0_.launch(k_conv_fused_small_l7_, (uint32_t)((H + 63) / 64), 1, 1, 64, 1, 1,
                           d_conv_bcx_, lw.conv_w_lh, lw.conv_state, d_positions_, d_conv_y_, M, H);
            } else if (fast_conv && k_conv_prefill_tiled_l7_ != nullptr) {
                l0_.launch(k_conv_prefill_tiled_l7_, (uint32_t)((H + 63) / 64), (uint32_t)((M + 31) / 32), 1, 64, 1, 1,
                           d_conv_bcx_, lw.conv_w_lh, lw.conv_state, d_positions_, d_conv_y_, M, H);
                l0_.launch(k_conv_state_update_, (uint32_t)((H + 255) / 256), 1, 1, 256, 1, 1,
                           d_conv_bcx_, lw.conv_state, d_positions_, M, H, cfg_.conv_kernel_size, cfg_.conv_kernel_size - 1);
            } else {
                l0_.launch(k_conv_prefill_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                           d_conv_bcx_, lw.conv_w, lw.conv_state, d_positions_, d_conv_y_,
                           M, H, cfg_.conv_kernel_size, cfg_.conv_kernel_size - 1);
                l0_.launch(k_conv_state_update_, (uint32_t)((H + 255) / 256), 1, 1, 256, 1, 1,
                           d_conv_bcx_, lw.conv_state, d_positions_, M, H, cfg_.conv_kernel_size, cfg_.conv_kernel_size - 1);
            }
            project_bytes("conv_out", slot_or_bf16_bytes(xl ? &xl->conv_out : nullptr, lw.conv_out), [&] {
                launch_slot_or_bf16(xl ? &xl->conv_out : nullptr, lw.conv_out, d_conv_y_, d_o_out_);
            });
        }

        l0_.launch(k_sandwich_fused_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_o_out_, lw.post_operator_norm, d_hidden_, lw.ffn_norm, d_norm_, H, cfg_.rms_norm_eps);
        bool mlp_fused_silu = false;
        size_t mlp_gu_bytes = (size_t)lw.mlp_gate_up.N * (size_t)lw.mlp_gate_up.K * 2;
        if (xl && xl->mlp_gate_up.valid()) mlp_gu_bytes = xl->mlp_gate_up.w.total_vram_bytes();
        else if (xl && xl->w1.valid() && xl->w3.valid())
            mlp_gu_bytes = xl->w1.w.total_vram_bytes() + xl->w3.w.total_vram_bytes();
        project_bytes("mlp_gate_up", mlp_gu_bytes, [&] {
            if (xl && xl->mlp_gate_up.valid()) {
                launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->mlp_gate_up,
                                          d_norm_, d_mlp_gu_, M, 2 * I, 0,
                                          xefitq_->prefill_policy, xefitq_->core.env);
            } else if (xl && xl->w1.valid() && xl->w3.valid()) {
                const bool same_gu = (xl->w1.suh_hash == xl->w3.suh_hash) &&
                                     xl->w1.w.h_in == xl->w3.w.h_in;
                const bool can_pair = (M == 1) && same_gu &&
                                      !xl->w1.w.hdr.use_h128_out() && !xl->w3.w.hdr.use_h128_out() &&
                                      xefitq_v4_can_pair_gateup_silu(xl->w1.w, xl->w3.w, /*has_down_lora=*/false, xefitq_->core.env);
                if (can_pair) {
                    const int h_in_mode = (xl->w1.w.h_in == XeFitqV4HMode::H128) ? 2
                                        : (xl->w1.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
                    int use_suh = 0;
                    const void* d_suh = lfm3_slot_suh_ptr(xl->w1, use_suh);
                    xefitq_v4_rotate_m1_cached(
                        l0_, xefitq_->kernels, xefitq_->scratch.rot_cache,
                        d_norm_, d_suh, xefitq_->scratch.d_a_f16,
                        static_cast<int>(xl->w1.w.hdr.k_pad),
                        use_suh, h_in_mode);
                    xefitq_v4_launch_pair_gateup_silu(
                        l0_, xefitq_->kernels, xl->w1.w, xl->w3.w,
                        xefitq_->scratch.d_a_f16, nullptr, d_mlp_act_,
                        /*apply_in_h16=*/0,
                        (xl->w1.w.h_out == XeFitqV4HMode::H16 ? 1 : 0));
                    mlp_fused_silu = true;
                } else {
                    const bool reuse_w3 = (M > 1) && same_gu &&
                        (xl->w1.w.hdr.k_pad == xl->w3.w.hdr.k_pad) &&
                        (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->w1.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env))) &&
                        (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->w3.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env)));
                    launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->w1,
                                              d_norm_, d_mlp_gu_, M, 2 * I, 0,
                                              xefitq_->prefill_policy, xefitq_->core.env);
                    launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->w3,
                                              d_norm_, d_mlp_gu_, M, 2 * I, I,
                                              xefitq_->prefill_policy, xefitq_->core.env, reuse_w3);
                }
            } else {
                launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M);
            }
        });
        const bool can_fuse_silu_actq = !mlp_fused_silu && (M > 1) &&
            xefitq_ && xl && xl->mlp_down.valid() &&
            (M <= xefitq_->scratch.max_rows) &&
            (xefitq_->kernels.k_silu_mul_actq != nullptr) &&
            (xl->mlp_down.w.h_in == XeFitqV4HMode::H128 || xl->mlp_down.w.h_in == XeFitqV4HMode::H16) &&
            (static_cast<int>(xl->mlp_down.w.hdr.k_pad) == I) && ((I & 127) == 0) &&
            (!xefitq_v4_route_is_fp16(select_xefitq_v4_route(M, xl->mlp_down.w.hdr, xefitq_->prefill_policy, false, xefitq_->core.env)));
        if (can_fuse_silu_actq) {
            project_bytes("mlp_down", xl->mlp_down.w.total_vram_bytes(), [&] {
                int use_suh = 0;
                const void* d_suh = lfm3_slot_suh_ptr(xl->mlp_down, use_suh);
                const int use_h128 = (xl->mlp_down.w.h_in == XeFitqV4HMode::H128) ? 1 : 0;
                const auto* gu_base = static_cast<const uint16_t*>(d_mlp_gu_);
                xefitq_v4_launch_prefill_silu_mul_actq(
                    l0_, xefitq_->kernels, gu_base, gu_base + I, d_suh,
                    xefitq_->scratch.d_a_i8, xefitq_->scratch.d_sx, M, I, 2 * I, use_suh, use_h128);
                launch_lfm3_xefitq_linear(l0_, xefitq_->kernels, xefitq_->scratch, xl->mlp_down,
                                          d_mlp_act_, d_mlp_out_, M, lw.mlp_down.N, 0,
                                          xefitq_->prefill_policy, xefitq_->core.env, /*actq_prepped=*/true);
            });
        } else {
            if (!mlp_fused_silu) {
                l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                           d_mlp_gu_, d_mlp_act_, I);
            }
            project_bytes("mlp_down", slot_or_bf16_bytes(xl ? &xl->mlp_down : nullptr, lw.mlp_down), [&] {
                launch_slot_or_bf16(xl ? &xl->mlp_down : nullptr, lw.mlp_down, d_mlp_act_, d_mlp_out_);
            });
        }
        void* next_norm = (l + 1 < cfg_.num_layers) ? layers_[(size_t)l + 1].operator_norm : final_norm_;
        l0_.launch(k_sandwich_fused_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_mlp_out_, lw.post_ffn_norm, d_hidden_, next_norm, d_norm_, H, cfg_.rms_norm_eps);

        if (!aux_tap_layers_.empty()) {
            for (size_t ti = 0; ti < aux_tap_layers_.size(); ++ti) {
                if (aux_tap_layers_[ti] == l) {
                    l0_.launch(k_copy_taps_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               d_hidden_, d_aux_taps_, H, (int)ti, (int)aux_tap_layers_.size());
                }
            }
        }
    }

    if (!compute_lm_head) return;
    const int lm_M = (M <= max_decode_batch_) ? M : 1;
    const int row0 = (M <= max_decode_batch_) ? 0 : (M - 1);
    void* lm_norm = static_cast<uint16_t*>(d_norm_) + (size_t)row0 * H;
    void* lm_out = logits_ptr ? logits_ptr : d_logits_;
    const size_t head_begin = l0_.ts_cursor_;
    launch_lm_head(lm_norm, lm_out, lm_M);
    if (M == 1 && l0_.ts_mbu_active()) {
        const size_t bytes = use_int8_lmh_
            ? size_t(cfg_.vocab_size) * (size_t(H) + sizeof(float))
            : (xefitq_ && xefitq_->use_zipf_lmh
                ? (xefitq_->zipf.payload_all_bytes + xefitq_->zipf.gpu.row_scale_bytes +
                   xefitq_->zipf.gpu.inv_perm_bytes)
                : size_t(cfg_.vocab_size) * (size_t)H * 2);
        l0_.ts_mbu_.push_back({head_begin, l0_.ts_cursor_, "lm_head", bytes});
    }
    if (!use_int8_lmh_) {
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
                   lm_out, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
    }
    const int argmax_wg = use_int8_lmh_ ? ((cfg_.vocab_size + 127) / 128) : num_lm_wg_;
    l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, argmax_wg);
    if (want_topk) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)lm_M, 1, 256, 1, 1,
                   lm_out, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
    }
}

ze_command_list_handle_t Lfm3Engine::get_or_record_graph(int M, bool topk) {
    ze_command_list_handle_t& slot = topk ? graph_verify_topk_[M] : graph_verify_[M];
    if (slot) return slot;
    auto cl = l0_.begin_record();
    try {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
        enqueue_step_body(M, true, d_logits_, topk);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
        if (topk) {
            l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
            l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
        }
        l0_.end_record(cl);
    } catch (...) {
        l0_.abort_record();
        try { l0_.destroy_recorded(cl); } catch (...) {}
        throw;
    }
    slot = cl;
    return cl;
}

ze_command_list_handle_t Lfm3Engine::get_or_record_mass_graph(int M, float temperature) {
    if (graph_mass_temp_ != temperature) {
        for (auto& cl : graph_verify_mass_) {
            if (cl) { l0_.destroy_recorded(cl); cl = nullptr; }
        }
        graph_mass_temp_ = temperature;
        graph_mass_ready_ = false;
        graph_mass_rows_ = 0;
    }
    ze_command_list_handle_t& slot = graph_verify_mass_[M];
    if (slot) return slot;
    auto cl = l0_.begin_record();
    try {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
        enqueue_step_body(M, true, d_logits_, true);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
        constexpr int K = 64, num_wg = GpuTop64Mass::kMassWorkGroups;
        for (int r = 0; r < M; ++r) {
            void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * cfg_.vocab_size;
            void* top_row = static_cast<float*>(d_topk_val_) + (size_t)r * K;
            void* mpart_row = static_cast<float*>(d_mass_part_) + (size_t)r * (2 * num_wg);
            void* mass_row = static_cast<float*>(d_mass_) + (size_t)r * 2;
            l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
            l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1, mpart_row, mass_row, num_wg);
        }
        l0_.d2h(h_mass_, d_mass_, (size_t)M * 2 * sizeof(float));
        l0_.end_record(cl);
    } catch (...) {
        l0_.abort_record();
        try { l0_.destroy_recorded(cl); } catch (...) {}
        throw;
    }
    slot = cl;
    return cl;
}

void Lfm3Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                               int* out_next_tokens, bool compute_lm_head,
                               float* dump_last_logits, bool want_topk, float verify_mass_temp) {
    graph_topk64_valid_ = false;
    graph_topk64_rows_ = 0;
    graph_mass_ready_ = false;
    graph_mass_rows_ = 0;
    if (M < 1 || M > max_batch_) throw std::runtime_error("LFM3 forward M out of range");
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) throw std::runtime_error("LFM3 token id out of range");
        if (positions[i] < 0 || positions[i] >= max_seq_) throw std::runtime_error("LFM3 position out of range");
        if (i && positions[i] != positions[i - 1] + 1) throw std::runtime_error("LFM3 positions must be contiguous");
    }

    if (use_graph_replay_ && !l0_.ts_enabled_ && M <= max_decode_batch_ && compute_lm_head) {
        l0_.sync_before_recorded_replay(imm_dirty_);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        const bool use_mass_graph = want_topk && verify_mass_temp > 0.0f &&
                                    !xe2::env_flag_on("XE_LFM3_NO_MASS_GRAPH");
        ze_command_list_handle_t cl = use_mass_graph ? get_or_record_mass_graph(M, verify_mass_temp)
                                                     : get_or_record_graph(M, want_topk);
        l0_.execute_recorded(cl);
        if (use_mass_graph) {
            graph_mass_ready_ = true;
            graph_mass_rows_ = M;
            graph_mass_temp_ = verify_mass_temp;
            graph_topk64_valid_ = true;
            graph_topk64_rows_ = M;
        } else {
            graph_topk64_valid_ = want_topk;
            graph_topk64_rows_ = want_topk ? M : 0;
        }
        if (out_next_tokens) for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        if (dump_last_logits) {
            l0_.d2h(dump_last_logits, static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    auto t_ts0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) l0_.ts_begin();
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) { ht[i] = tok_ids[i]; hp[i] = positions[i]; }
    l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));
    imm_dirty_ = true;
    enqueue_step_body(M, compute_lm_head, compute_lm_head ? d_logits_ : nullptr, want_topk);
    if (!compute_lm_head) {
        if (l0_.ts_enabled_) {
            l0_.sync();
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
            char tag[64];
            std::snprintf(tag, sizeof(tag), "lfm3 M=%d pos0=%d", M, positions[0]);
            l0_.ts_dump(tag, wms);
        }
        return;
    }
    const int lm_M = (M <= max_decode_batch_) ? M : 1;
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (want_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)lm_M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)lm_M * 64 * sizeof(int));
    }
    if (dump_last_logits) {
        l0_.d2h(dump_last_logits, static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (l0_.ts_enabled_) {
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "lfm3 M=%d pos0=%d", M, positions[0]);
        l0_.ts_dump(tag, wms);
    }
    graph_topk64_valid_ = want_topk;
    graph_topk64_rows_ = want_topk ? lm_M : 0;
    if (out_next_tokens) {
        if (M <= max_decode_batch_) for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        else out_next_tokens[M - 1] = h_out_tok_[0];
    }
}

void Lfm3Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_logits_rows_ || K < 1 || K > 64) throw std::runtime_error("LFM3 read_topk invalid rows/K");
    if (!graph_topk64_valid_ || rows > graph_topk64_rows_) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)rows, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)rows, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
        l0_.sync();
    }
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            out_val[(size_t)r * K + k] = h_topk_val_[(size_t)r * 64 + k];
            out_idx[(size_t)r * K + k] = h_topk_idx_[(size_t)r * 64 + k];
        }
    }
}

void Lfm3Engine::read_logits_row(int row, float* dst) {
    if (row < 0 || row >= max_logits_rows_) throw std::runtime_error("LFM3 read_logits_row out of range");
    l0_.d2h(dst, static_cast<const float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size,
            (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
}

void Lfm3Engine::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    if (rows < 1 || rows > max_logits_rows_) throw std::runtime_error("LFM3 top64 rows out of range");
    constexpr int K = 64;
    if (graph_mass_ready_ && rows <= graph_mass_rows_ && temperature == graph_mass_temp_) {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
            std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
            out[r].mass = h_mass_[(size_t)r * 2];
            out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
        }
        return;
    }
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool topk_cached = graph_topk64_valid_ && rows <= graph_topk64_rows_;
    if (!topk_cached) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)rows, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)rows, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
    }
    for (int r = 0; r < rows; ++r) {
        void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * cfg_.vocab_size;
        void* top_row = static_cast<float*>(d_topk_val_) + (size_t)r * K;
        void* mpart_row = static_cast<float*>(d_mass_part_) + (size_t)r * (2 * num_wg);
        void* mass_row = static_cast<float*>(d_mass_) + (size_t)r * 2;
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
        l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1,
                   mpart_row, mass_row, num_wg);
    }
    if (!topk_cached) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * K * sizeof(int));
    }
    l0_.d2h(h_mass_, d_mass_, (size_t)rows * 2 * sizeof(float));
    l0_.sync();
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            out[r].val[k] = h_topk_val_[(size_t)r * K + k];
            out[r].idx[k] = h_topk_idx_[(size_t)r * K + k];
        }
        out[r].mass = h_mass_[(size_t)r * 2];
        out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
    }
}

void Lfm3Engine::read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out) {
    if (row != 0) throw std::runtime_error("LFM3 row-wise top64 reads are row 0 only in the serial engine");
    read_top64_and_mass_batch(1, temperature, &out);
}

void Lfm3Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    read_top64_and_mass_row(0, temperature, out);
}

} // namespace xe2
