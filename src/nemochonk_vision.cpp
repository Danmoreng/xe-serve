// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemochonk_vision.hpp"
#include "env_flag.hpp"
#include "exl3_dense_prefill_plan.hpp"
#include "nemochonk_exl3.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include "webp_dynload.hpp"
#include "vision_sidecar.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace xe2 {

namespace {

constexpr const char* kPatchConvKey = "vision_encoder.patch_conv.weight";

constexpr const char* kHfPatchConvKey = "model.vision_tower.patch_conv.weight";

constexpr int kVisionBits2 = 12; // EXL3 stores twice the bits per weight.
enum ProjectionId { kQ, kK, kV, kO, kW1, kW3, kW2, kNumProjections };

struct Projection {
    const char* native;
    const char* hf;
    int k, n;
    size_t weight = 0, suh = 0, svh = 0;
};

// Byte offsets within a single layer. The order also makes QKV and W1/W3
// contiguous when the BF16 path issues a single GEMM for each group.
struct LayerLayout {
    bool packed;
    size_t attn_norm = 0, ffn_norm, bytes;
    std::array<Projection, kNumProjections> parts;
    explicit LayerLayout(const NcVisionConfig& c, bool pack = false) : packed(c.exl3 && pack) {
        const int D = c.hidden_size, I = c.intermediate_size;
        parts = {{{"attention.wq", "attention.q_proj", D, D},
                  {"attention.wk", "attention.k_proj", D, D},
                  {"attention.wv", "attention.v_proj", D, D},
                  {"attention.wo", "attention.o_proj", D, D},
                  {"feed_forward.w1", "feed_forward.w1", D, I},
                  {"feed_forward.w3", "feed_forward.w3", D, I},
                  {"feed_forward.w2", "feed_forward.w2", I, D}}};
        ffn_norm = 2 * (size_t)D;
        bytes = 2 * ffn_norm;
        for (auto& p : parts) {
            p.weight = bytes;
            if (packed) {
                p.suh = p.weight + sizeof(uint32_t) * exl3_supertile_words(p.k, p.n, kVisionBits2);
                p.svh = p.suh + sizeof(uint16_t) * p.k;
                bytes += exl3_weight_bytes(p.k, p.n, kVisionBits2);
                if (bytes % alignof(uint32_t) || p.svh + sizeof(uint16_t) * p.n > bytes)
                    throw std::runtime_error("NemoChonkVision: invalid packed projection layout");
            } else {
                bytes += 2 * (size_t)p.k * p.n;
            }
        }
    }
    bool prefetch_requested() const { return packed && !env_flag_on("XE_NC_VISION_SYNC"); }
};

// All virtual tensors are lazy. Validate the entire tower before deciding
// whether to keep it packed. Mixed-bit towers still use the CPU expansion.
bool add_exl3_vision(SafetensorsStore& st, const NcVisionConfig& c, bool resident) {
    const LayerLayout lay(c);
    bool six_bit = true;
    const int D = c.hidden_size, P = c.patch_size, T = c.text_dim;
    auto plain = [&](const std::string& name, const std::string& hf, const std::vector<int64_t>& shape) {
        if (c.consolidated_exl3) {
            const auto& t = st.get(name);
            if (t.dtype != "BF16" || t.shape != shape) nc_exl3_fail("unexpected shape or dtype for " + name);
            return;
        }
        if (st.get(hf).shape != shape) nc_exl3_fail("unexpected shape for " + hf);
        nc_exl3_add_plain(st, name, hf, shape);
    };
    plain(kPatchConvKey, kHfPatchConvKey, {D, 3, P, P});
    plain("vision_encoder.ln_pre.weight", "model.vision_tower.ln_pre.weight", {D});
    const std::string proj = c.consolidated_exl3 ? "vision_language_adapter." : "model.multi_modal_projector.";
    plain("pre_mm_projector_norm.weight", proj + "pre_mm_projector_norm.weight", {D});
    plain("patch_merger.merging_layer.weight", proj + "patch_merger.weight", {D, 4 * D});
    nc_exl3_add_linear(st, "vision_language_adapter.w_in", proj + "w_in", T, D);
    nc_exl3_add_linear(st, "vision_language_adapter.w_out", proj + "w_out", T, T);
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const auto suffix = std::to_string(l) + ".";
        const auto src = "model.vision_tower.layers." + suffix;
        const auto dst = "vision_encoder.transformer.layers." + suffix;
        for (const auto* norm : {"attention_norm.weight", "ffn_norm.weight"}) plain(dst + norm, src + norm, {D});
        for (const auto& p : lay.parts) {
            const auto hf = c.consolidated_exl3 ? dst + p.native : src + p.hf;
            nc_exl3_add_linear(st, dst + p.native, hf, p.n, p.k);
            six_bit &= st.get(hf + ".trellis").shape[2] == 8 * kVisionBits2 && exl3_dp_shape_ok(p.n, p.k);
        }
    }
    // A resident tower does not pay for PCIe transfers. Keep its BF16
    // throughput unless the user chooses the smaller representation.
    const bool pack = std::getenv("XE_NC_VISION_EXL3") ? env_flag_on("XE_NC_VISION_EXL3") : !resident;
    return six_bit && pack;
}

uint32_t cdiv(int64_t a, int64_t b) { return (uint32_t)((a + b - 1) / b); }

size_t num_elems(const TensorView& tv) {
    size_t n = 1;
    for (int64_t d : tv.shape) n *= (size_t)d;
    return n;
}

struct DevBuf {
    L0Runtime* rt = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf(L0Runtime& r, size_t nbytes) : rt(&r), bytes(std::max<size_t>(nbytes, 64)) { ptr = rt->alloc_device(bytes, 64); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void* at(size_t offset) const { return static_cast<uint8_t*>(ptr) + offset; }
    ~DevBuf() {
        if (rt && ptr) {
            try {
                // free_device drains CCS and both copy lists even on a failed
                // forward. Never release scratch directly with zeMemFree here.
                rt->free_device(ptr, bytes);
            } catch (...) {
            }
        }
    }
};

// The SwiGLU FFN runs over row chunks; peak scratch grows with the patch count only through the
// [N, 3D] QKV and [N, D] buffers.
constexpr size_t kFfnRows = 2048;

// One device allocation per image. Keep the planner and the actual byte
// offsets together, including RoPE and the optional EXL3 scratch.
struct ScratchPlan {
    size_t bytes = 0;
    size_t a, b, x, h, t, cos, sin;
    size_t reserve(size_t nbytes) {
        const size_t off = bytes;
        bytes += (nbytes + 63) & ~size_t{63};
        return off;
    }
    ScratchPlan(const NcVisionConfig& c, size_t n, bool packed) {
        const size_t D = (size_t)c.hidden_size, I = (size_t)c.intermediate_size, T = (size_t)c.text_dim;
        const size_t rows = std::min(n, kFfnRows);
        const size_t nt = n / 4;
        // A holds the patches only until the stem GEMM reads them. For the
        // tower, A covers both QKV and W1/W3, B covers attention and SwiGLU.
        // Each buffer can also serve as scratch for one projection when
        // the other holds activations. Units below are 16-bit elements.
        const size_t weight = packed ? D * std::max(D, I) : 0;
        a = reserve(2 * std::max({weight, n * (size_t)c.pad_patch_k(), n * 3 * D, rows * 2 * I, nt * 4 * D, nt * T}));
        b = reserve(2 * std::max({weight, n * D, rows * I, nt * T}));
        x = reserve(2 * n * D);
        h = reserve(2 * n * D);
        t = reserve(2 * n * D);
        const size_t rope = sizeof(float) * n * (c.head_dim() / 2);
        cos = reserve(rope);
        sin = reserve(rope);
    }
};

// Host copy of nc_bf16_transpose_t's exact [N/16, K/16, 8, 16] uint32 VNNI permutation.
void vnni_transpose_bf16_host(const uint16_t* src, uint16_t* dst, int N, int K) {
    if (N % 16 != 0 || K % 32 != 0) throw std::runtime_error("NemoChonkVision: weight shape not XMX aligned");
    const int k16_tot = K >> 4;
    const int kw_tot = K >> 1;
    for (int nt = 0; nt < (N >> 4); ++nt) {
        for (int k16 = 0; k16 < k16_tot; ++k16) {
            for (int lane = 0; lane < 16; ++lane) {
                const int n = nt * 16 + lane;
                for (int j = 0; j < 8; ++j) {
                    uint32_t v = 0;
                    const size_t si = (size_t)n * (size_t)kw_tot + (size_t)k16 * 8u + (size_t)j;
                    const size_t di = ((size_t)nt * (size_t)k16_tot + (size_t)k16) * 128u + (size_t)j * 16u + (size_t)lane;
                    std::memcpy(&v, src + si * 2u, sizeof(v));
                    std::memcpy(dst + di * 2u, &v, sizeof(v));
                }
            }
        }
    }
}

void vnni_transpose_inplace(uint16_t* w, int N, int K, std::vector<uint16_t>& scratch) {
    const size_t n = (size_t)N * (size_t)K;
    scratch.assign(w, w + n);
    vnni_transpose_bf16_host(scratch.data(), w, N, K);
}

} // namespace

struct NemoChonkVisionEncoder::Impl {
    L0Runtime* rt = nullptr;
    NcVisionConfig cfg;
    bool resident = false;
    LayerLayout lay{NcVisionConfig{}};
    ze_kernel_handle_t k_strip = nullptr, k_unpack = nullptr;

    ze_module_handle_t mod_nc = nullptr;
    ze_module_handle_t mod_v = nullptr;
    ze_kernel_handle_t k_gemm = nullptr;
    ze_kernel_handle_t k_rms = nullptr, k_rope = nullptr, k_attn_scalar = nullptr, k_attn_xmx = nullptr,
                       k_swiglu = nullptr, k_add = nullptr, k_merge = nullptr, k_gelu = nullptr;
    bool scalar_attn = false;

    // Always-resident stem / projector weights.
    std::vector<std::pair<void*, size_t>> dev_allocs;
    uint64_t dev_weight_bytes = 0;
    void* w_patch = nullptr;  // [D, pad_k]
    void* w_ln_pre = nullptr; // [D]
    void* w_pre_mm = nullptr; // [D]
    void* w_merge = nullptr;  // [D, 4D]
    void* w_in = nullptr;     // [T, D]
    void* w_out = nullptr;    // [T, T]
    // Resident weights or one/two staging slots fed from pinned host memory.
    uint8_t* layers_dev = nullptr;
    uint8_t* layers_host = nullptr;
    // Private events, distinct from the MoE tier on this runtime. Pair i
    // connects the copy of layer i with its final use on the compute queue.
    L0Runtime::EventPoolHandle transfers;
    ze_event_handle_t ready(int layer) const { return transfers.at(2 * layer); }
    ze_event_handle_t consumed(int layer) const { return transfers.at(2 * layer + 1); }
    uint64_t host_bytes = 0;

    std::mutex gpu_mu;
    Qwen4ImageCache cache;

    explicit Impl(size_t cache_bytes) : cache(cache_bytes) { dev_allocs.reserve(7); }

    ~Impl() {
        if (!rt || !rt->try_drain_for_teardown()) return;
        rt->destroy_event_pool(transfers);
        for (auto it = dev_allocs.rbegin(); it != dev_allocs.rend(); ++it) {
            try {
                rt->free_device(it->first, it->second);
            } catch (...) {
            }
        }
        if (layers_host) {
            try {
                rt->free_host(layers_host);
            } catch (...) {
            }
        }
    }

    void* dev_alloc(size_t bytes) {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(sz, 64);
        dev_allocs.emplace_back(p, sz);
        dev_weight_bytes += sz;
        return p;
    }

    const TensorView& tensor(const SafetensorsStore& st, const std::string& name, std::initializer_list<int64_t> shape) {
        if (!st.has(name)) throw std::runtime_error("NemoChonkVision: missing tensor '" + name + "'");
        const TensorView& tv = st.get(name);
        if (tv.dtype != "BF16") throw std::runtime_error("NemoChonkVision: '" + name + "' is " + tv.dtype + ", expected BF16");
        if (!std::equal(tv.shape.begin(), tv.shape.end(), shape.begin(), shape.end())) {
            throw std::runtime_error("NemoChonkVision: shape mismatch for '" + name + "'");
        }
        return tv;
    }

    void upload_host(void* dev, const std::vector<uint16_t>& host) {
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->h2d(dev, host.data(), host.size() * sizeof(uint16_t));
        rt->sync();
    }

    void* load_resident(const SafetensorsStore& st, const std::string& name, std::initializer_list<int64_t> shape) {
        const TensorView& tv = tensor(st, name, shape);
        std::vector<uint16_t> host(num_elems(tv));
        st.read_tensor(tv, host.data());
        void* dev = dev_alloc(host.size() * sizeof(uint16_t));
        upload_host(dev, host);
        return dev;
    }

    void* load_resident_vnni(const SafetensorsStore& st, const std::string& name, int N, int K) {
        const TensorView& tv = tensor(st, name, {N, K});
        std::vector<uint16_t> host(num_elems(tv));
        st.read_tensor(tv, host.data());
        std::vector<uint16_t> scratch;
        vnni_transpose_inplace(host.data(), N, K, scratch);
        void* dev = dev_alloc(host.size() * sizeof(uint16_t));
        upload_host(dev, host);
        return dev;
    }

    void read_layer(const SafetensorsStore& st, int l, uint8_t* dst) {
        const int D = cfg.hidden_size;
        const std::string suffix = std::to_string(l) + ".";
        const std::string native = "vision_encoder.transformer.layers." + suffix;
        const std::string src = "model.vision_tower.layers." + suffix;
        st.read_tensor(tensor(st, native + "attention_norm.weight", {D}), dst + lay.attn_norm);
        st.read_tensor(tensor(st, native + "ffn_norm.weight", {D}), dst + lay.ffn_norm);
        std::vector<uint16_t> scratch;
        for (const auto& p : lay.parts) {
            if (!lay.packed) {
                // VNNI tiles span 16 output rows, so adjacent aligned Q/K/V
                // and W1/W3 tiles can still be consumed as a single matrix.
                const TensorView& tv = tensor(st, native + p.native + ".weight", {p.n, p.k});
                scratch.resize(num_elems(tv));
                st.read_tensor(tv, scratch.data());
                vnni_transpose_bf16_host(scratch.data(), reinterpret_cast<uint16_t*>(dst + p.weight), p.n, p.k);
                continue;
            }
            const auto v = nc_exl3_linear(st, cfg.consolidated_exl3 ? native + p.native : src + p.hf, p.k, p.n);
            exl3_pack_supertile_into(v.trellis, v.K, v.N, v.bits2, reinterpret_cast<uint32_t*>(dst + p.weight), 4);
            std::memcpy(dst + p.suh, v.suh, sizeof(uint16_t) * p.k);
            std::memcpy(dst + p.svh, v.svh, sizeof(uint16_t) * p.n);
        }
    }

    // Packed matrices reconstruct one at a time. The existing GEMM writes
    // each result directly to its columns of QKV or W1/W3.
    void project(uint8_t* base, void* scratch, ProjectionId first, int count,
                 void* input, void* output, int rows) {
        const auto& group = lay.parts[first];
        const int ldc = count * group.n;
        if (!lay.packed) {
            gemm(input, base + group.weight, output, rows, ldc, group.k);
            return;
        }
        for (int i = 0; i < count; ++i) {
            const auto& p = lay.parts[first + i];
            const int per = kExl3DpBlocksPerItem;
            rt->launch(k_strip, p.n / 128, cdiv(p.k / 128, per), 1, 128, 1, 1,
                       base + p.weight, scratch, p.n, 0, p.n, p.k, per);
            rt->launch(k_unpack, p.n / 128, p.k / 128, 1, 512, 1, 1, scratch,
                       base + p.suh, base + p.svh, p.k);
            gemm(input, scratch, output, rows, p.n, p.k, ldc, i * p.n);
        }
    }

    // BF16 C[M, N] = A[M, K] @ W[N, K]^T, with weights in VNNI layout.
    void gemm(void* A, void* Wt, void* C, int M, int N, int K, int stride = 0, int col = 0) {
        if (N % 16 != 0 || K % 32 != 0) throw std::runtime_error("NemoChonkVision: GEMM shape not XMX aligned");
        rt->launch(k_gemm, cdiv(N, 128), cdiv(M, 256), 1, 512, 1, 1, A, Wt, C, M, N, K, K, stride ? stride : N, col);
    }

    void rms(void* x, void* w, void* out, int N, int D) {
        rt->launch(k_rms, (uint32_t)N, 1, 1, 256, 1, 1, x, w, out, N, D, cfg.norm_eps);
    }

    void add(void* x, void* y, size_t count) {
        rt->launch(k_add, cdiv((int64_t)count, 256), 1, 1, 256, 1, 1, x, y, (int)count);
    }

    void forward(const ncv::NcPreprocessed& pp, std::vector<uint16_t>& out) {
        const int D = cfg.hidden_size, I = cfg.intermediate_size, T = cfg.text_dim, H = cfg.num_attention_heads;
        const int HD = cfg.head_dim(), PK = cfg.pad_patch_k();
        const int N = pp.gh * pp.gw, Nt = pp.rows * pp.cols;
        const ScratchPlan sp(cfg, (size_t)N, lay.packed);
        DevBuf scratch(*rt, sp.bytes);
        void *bufA = scratch.at(sp.a), *bufB = scratch.at(sp.b), *dx = scratch.at(sp.x);
        void *dh = scratch.at(sp.h), *dt = scratch.at(sp.t);
        void *dcos = scratch.at(sp.cos), *dsin = scratch.at(sp.sin);
        std::vector<float> cos_t, sin_t;
        ncv::rope_tables(pp.gh, pp.gw, HD, cfg.rope_theta, cos_t, sin_t);
        if (transfers.valid()) {
            // Complete prior copies before reuse, including on an earlier
            // aborted encode. The upload sync below orders the device resets
            // before either queue can observe events from the previous image.
            rt->sync_bcs();
            for (auto ev : transfers.events) rt->ccs_reset_event(ev);
        }
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(bufA, pp.patches_bf16.data(), pp.patches_bf16.size() * 2);
            rt->h2d(dcos, cos_t.data(), cos_t.size() * 4);
            rt->h2d(dsin, sin_t.data(), sin_t.size() * 4);
            rt->sync(); // pageable sources: complete the copies before anything can unwind them
        }

        // In-order CCS: QKV and W1/W3 write A while B is free for weights.
        // Attention and SwiGLU read A and write B, leaving A free for O/W2.
        auto prefetch = [&](int l) {
            // Every wait refers to a signal already submitted. This also
            // keeps both lists drainable if a later launch throws.
            ze_event_handle_t reuse = l >= 2 ? consumed(l - 2) : nullptr;
            rt->h2d_bcs2(layers_dev + (l % 2) * lay.bytes, layers_host + l * lay.bytes, lay.bytes,
                         ready(l), reuse ? 1 : 0, reuse ? &reuse : nullptr);
        };
        if (transfers.valid()) prefetch(0);

        // Stem: patch conv (GEMM over [N, pad_k] patches) -> ln_pre.
        gemm(bufA, w_patch, dt, N, D, PK);
        rms(dt, w_ln_pre, dx, N, D);

        const float scale = 1.0f / std::sqrt((float)HD);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            uint8_t* base = layers_dev;
            if (resident) {
                base += l * lay.bytes;
            } else if (transfers.valid()) {
                base += (l % 2) * lay.bytes;
                rt->ccs_wait(ready(l));
                if (l + 1 < cfg.num_hidden_layers) prefetch(l + 1);
            } else {
                rt->h2d(base, layers_host + l * lay.bytes, lay.bytes); // in-order after the last layer
            }
            // Attention block
            rms(dx, base + lay.attn_norm, dh, N, D);
            project(base, bufB, kQ, 3, dh, bufA, N);
            rt->launch(k_rope, cdiv(H * HD / 2, 128), (uint32_t)N, 1, 128, 1, 1,
                       bufA, dcos, dsin, N, H, HD, 3 * D, D);
            if (scalar_attn || !k_attn_xmx) {
                rt->launch(k_attn_scalar, cdiv(N, 32), (uint32_t)H, 1, 128, 1, 1,
                           bufA, bufB, N, H, 3 * D, D, 2 * D, scale);
            } else {
                rt->launch(k_attn_xmx, cdiv(N, 128), (uint32_t)H, 1, 256, 1, 1,
                           bufA, bufB, N, H, 3 * D, D, 2 * D, scale);
            }
            project(base, bufA, kO, 1, bufB, dt, N);
            add(dx, dt, (size_t)N * D);
            // SwiGLU FFN over row chunks
            rms(dx, base + lay.ffn_norm, dh, N, D);
            for (int r0 = 0; r0 < N; r0 += (int)kFfnRows) {
                const int rows = std::min((int)kFfnRows, N - r0);
                project(base, bufB, kW1, 2, static_cast<uint16_t*>(dh) + (size_t)r0 * D, bufA, rows);
                rt->launch(k_swiglu, cdiv(I, 128), (uint32_t)rows, 1, 128, 1, 1, bufA, bufB, rows, I);
                project(base, bufA, kW2, 1, bufB, static_cast<uint16_t*>(dt) + (size_t)r0 * D, rows);
            }
            if (transfers.valid() && l + 2 < cfg.num_hidden_layers) rt->ccs_barrier_signal(consumed(l));
            add(dx, dt, (size_t)N * D);
        }

        // Projector: pre_mm RMSNorm -> 2x2 patch merge -> merging_layer -> w_in -> GELU(tanh) -> w_out.
        void* feat = dx;
        if (cfg.pre_mm_projector_norm) {
            rms(dx, w_pre_mm, dh, N, D);
            feat = dh;
        }
        rt->launch(k_merge, cdiv(D, 128), (uint32_t)Nt, 1, 128, 1, 1, feat, bufA, pp.gh, pp.gw, D);
        gemm(bufA, w_merge, dt, Nt, D, 4 * D);
        gemm(dt, w_in, bufB, Nt, T, D);
        if (cfg.gelu_tanh) {
            rt->launch(k_gelu, cdiv((int64_t)Nt * T, 256), 1, 1, 256, 1, 1, bufB, Nt * T);
        } else {
            throw std::runtime_error("NemoChonkVision: exact-erf GELU adapter is not implemented");
        }
        gemm(bufB, w_out, bufA, Nt, T, T);

        out.resize((size_t)Nt * T);
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->d2h(out.data(), bufA, out.size() * 2);
        rt->sync();
    }
};

bool NemoChonkVisionEncoder::has_vision_weights(const std::string& model_dir) {
    JsonVal config, idx;
    bool exl3;
    if (!NcVisionConfig::read_config(model_dir, config, exl3)) return false;
    const auto* key = exl3 ? kHfPatchConvKey : kPatchConvKey;
    if (NcVisionConfig::read_json(model_dir + (exl3 ? "/model.safetensors.index.json" : "/consolidated.safetensors.index.json"), idx) && idx.has("weight_map")) {
        return idx.at("weight_map").has(key);
    }
    try {
        SafetensorsStore st;
        st.open_dir(model_dir);
        return st.has(key);
    } catch (...) {
        return false;
    }
}

bool NemoChonkVisionEncoder::validate_exl3(const std::string& model_dir, const NcVisionConfig& cfg, bool resident) {
    SafetensorsStore st;
    st.open_dir(model_dir);
    return add_exl3_vision(st, cfg, resident);
}

bool NemoChonkVisionEncoder::kernels_present(const std::string& kernel_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const char* f : {"nemochonk_vision.spv", "nemochonk_vision_bmg_g21.bin", "nemochonk_vision_bmg_g31.bin"}) {
        if (fs::exists(fs::path(kernel_dir) / f, ec)) return true;
    }
    return false;
}

uint64_t NemoChonkVisionEncoder::planned_vram_bytes(const NcVisionConfig& c, bool resident_weights, bool packed) {
    const LayerLayout lay(c, packed);
    const uint64_t D = (uint64_t)c.hidden_size, T = (uint64_t)c.text_dim;
    const uint64_t stem = 2 * (D * (uint64_t)c.pad_patch_k() + D + (c.pre_mm_projector_norm ? D : 0) +
                               4 * D * D + T * D + T * T);
    const int buffers = resident_weights ? c.num_hidden_layers : (lay.prefetch_requested() ? 2 : 1);
    const uint64_t layers = lay.bytes * buffers;
    const ScratchPlan sp(c, (size_t)c.max_patches(), lay.packed);
    return stem + layers + sp.bytes + (16ULL << 20);
}

NemoChonkVisionEncoder::NemoChonkVisionEncoder(L0Runtime& rt, const std::string& kernel_dir,
                                               const std::string& model_dir, bool resident_weights, size_t cache_bytes)
    : impl_(std::make_unique<Impl>(cache_bytes)) {
    Impl& d = *impl_;
    d.rt = &rt;
    d.cfg = NcVisionConfig::from_dir(model_dir);
    d.resident = resident_weights;
    const NcVisionConfig& c = d.cfg;
    SafetensorsStore st;
    st.open_dir(model_dir);
    d.lay = LayerLayout(c, c.exl3 && add_exl3_vision(st, c, resident_weights));

    d.mod_nc = rt.load_module(kernel_dir, "nemochonk_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.mod_v = rt.load_module(kernel_dir, "nemochonk_vision",
                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.scalar_attn = env_flag_on("XE_NCV_SCALAR_ATTN");
    d.k_gemm = rt.get_kernel(d.mod_nc, "nc_bf16_xmx_gemm_nt");
    d.k_rms = rt.get_kernel(d.mod_v, "ncv_rmsnorm_bf16");
    d.k_rope = rt.get_kernel(d.mod_v, "ncv_rope2d_bf16");
    d.k_attn_scalar = rt.get_kernel(d.mod_v, "ncv_attn_d128_bf16");
    d.k_attn_xmx = rt.try_get_kernel(d.mod_v, "ncv_attn_d128_xmx_bf16");
    d.k_swiglu = rt.get_kernel(d.mod_v, "ncv_swiglu_bf16");
    d.k_add = rt.get_kernel(d.mod_v, "ncv_add_bf16");
    d.k_merge = rt.get_kernel(d.mod_v, "ncv_patch_merge_bf16");
    d.k_gelu = rt.get_kernel(d.mod_v, "ncv_gelu_tanh_bf16");
    if (d.lay.packed) {
        d.k_unpack = rt.try_get_kernel(d.mod_v, "ncv_unpack_bf16");
        if (!d.k_unpack) nc_exl3_fail("rebuild nemochonk_vision for packed Pixtral or set XE_NC_VISION_EXL3=0");
        const auto mod = rt.load_module(kernel_dir, "exl3_dense_prefill_l2",
                                        "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        // The kernel suffix is bits2, so 6 bits per weight select b12.
        d.k_strip = rt.get_kernel(mod, "exl3_dp_strip_f16_b" + std::to_string(kVisionBits2));
    }

    const int64_t D = c.hidden_size, T = c.text_dim, P = c.patch_size;

    // Patch conv [D, 3, P, P] -> zero-padded [D, pad_k] for the XMX GEMM.
    {
        const TensorView& tv = d.tensor(st, kPatchConvKey, {D, 3, P, P});
        std::vector<uint16_t> raw(num_elems(tv));
        st.read_tensor(tv, raw.data());
        const int rk = c.raw_patch_k(), pk = c.pad_patch_k();
        std::vector<uint16_t> pad((size_t)D * pk, 0);
        for (int64_t r = 0; r < D; ++r) std::memcpy(&pad[(size_t)r * pk], &raw[(size_t)r * rk], (size_t)rk * 2);
        std::vector<uint16_t> scratch;
        vnni_transpose_inplace(pad.data(), (int)D, pk, scratch);
        d.w_patch = d.dev_alloc(pad.size() * 2);
        d.upload_host(d.w_patch, pad);
    }
    d.w_ln_pre = d.load_resident(st, "vision_encoder.ln_pre.weight", {D});
    if (c.pre_mm_projector_norm) d.w_pre_mm = d.load_resident(st, "pre_mm_projector_norm.weight", {D});
    d.w_merge = d.load_resident_vnni(st, "patch_merger.merging_layer.weight", (int)D, (int)(4 * D));
    d.w_in = d.load_resident_vnni(st, "vision_language_adapter.w_in.weight", (int)T, (int)D);
    d.w_out = d.load_resident_vnni(st, "vision_language_adapter.w_out.weight", (int)T, (int)T);

    const size_t bytes = d.lay.bytes;
    if (resident_weights) {
        d.layers_dev = static_cast<uint8_t*>(d.dev_alloc(bytes * c.num_hidden_layers));
        // The packer writes words. The initial norm pair and every projection
        // end on a word boundary, including the stride between layers.
        std::vector<uint32_t> host((bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
        for (int l = 0; l < c.num_hidden_layers; ++l) {
            d.read_layer(st, l, reinterpret_cast<uint8_t*>(host.data()));
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(d.layers_dev + l * bytes, host.data(), bytes);
            rt.sync();
        }
    } else {
        if (d.lay.prefetch_requested() && (rt.has_copy_engine() || rt.init_copy_engine(8))) {
            d.transfers = rt.create_event_pool(2 * c.num_hidden_layers);
        }
        d.host_bytes = bytes * c.num_hidden_layers;
        d.layers_host = static_cast<uint8_t*>(rt.alloc_host(d.host_bytes, 4096));
        for (int l = 0; l < c.num_hidden_layers; ++l) d.read_layer(st, l, d.layers_host + l * bytes);
        d.layers_dev = static_cast<uint8_t*>(d.dev_alloc(bytes * (d.transfers.valid() ? 2 : 1)));
    }
    st.drop_pages();
}

NemoChonkVisionEncoder::~NemoChonkVisionEncoder() = default;

const NcVisionConfig& NemoChonkVisionEncoder::config() const { return impl_->cfg; }
bool NemoChonkVisionEncoder::resident_weights() const { return impl_->resident; }
bool NemoChonkVisionEncoder::packed_weights() const { return impl_->lay.packed; }
bool NemoChonkVisionEncoder::async_prefetch() const { return impl_->transfers.valid(); }
uint64_t NemoChonkVisionEncoder::host_weight_bytes() const { return impl_->host_bytes; }
uint64_t NemoChonkVisionEncoder::device_weight_bytes() const { return impl_->dev_weight_bytes; }

namespace {

bool image_dims(const uint8_t* bytes, size_t len, int& w, int& h, std::string& err) {
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
        err = "Empty or oversized image buffer";
        return false;
    }
    bool handled = false;
    if (webp::probe_webp_info_if_magic(bytes, len, w, h, handled, err)) return true;
    if (handled) return false;
    int comp = 0;
    if (!stbi_info_from_memory(bytes, (int)len, &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
        return false;
    }
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || (int64_t)w * (int64_t)h > 64LL * 1024LL * 1024LL) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    return true;
}

// Decodes to RGB float [h, w, 3] (0..255) with alpha composited over white, as mistral-common does.
void decode_rgb_over_white(const uint8_t* bytes, size_t len, int& w, int& h, std::vector<float>& rgb) {
    std::vector<uint8_t> rgba;
    bool handled = false;
    std::string err;
    if (webp::decode_webp_if_magic(bytes, len, 4, w, h, rgba, handled, err)) {
        ncv::rgba_over_white(rgba.data(), (size_t)w * h, rgb);
        return;
    }
    if (handled) throw std::runtime_error("NemoChonkVision: " + err);
    int comp = 0;
    unsigned char* px = stbi_load_from_memory(bytes, (int)len, &w, &h, &comp, 4);
    if (!px) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("NemoChonkVision: failed to decode image: ") + (reason ? reason : "unknown"));
    }
    ncv::rgba_over_white(px, (size_t)w * h, rgb);
    stbi_image_free(px);
}

} // namespace

static VisionSidecar::ImageSpec nemo_sidecar_spec(const NcVisionConfig& cfg) {
    VisionSidecar::ImageSpec spec;
    spec.model = VisionSidecar::ImageSpec::Model::Nemo;
    spec.patch_size = cfg.patch_size;
    spec.merge_size = cfg.spatial_merge_size;
    spec.max_image_size = cfg.max_image_size;
    return spec;
}

bool NemoChonkVisionEncoder::probe_image(const uint8_t* bytes, size_t len, int& grid_h, int& grid_w, int& num_tokens,
                                         std::string& err) const {
    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::ProbeResult probe;
        std::string serr;
        if (!sidecar->probe(bytes, len, nemo_sidecar_spec(impl_->cfg), probe, serr)) {
            err = "Vision sidecar: " + serr;
            return false;
        }
        grid_h = probe.grid_h;
        grid_w = probe.grid_w;
        num_tokens = probe.num_tokens;
        return true;
    }
    int w = 0, h = 0;
    if (!image_dims(bytes, len, w, h, err)) return false;
    ncv::request_grid(w, h, impl_->cfg, grid_h, grid_w, num_tokens);
    return true;
}

Qwen4ImageCache::Stats NemoChonkVisionEncoder::image_cache_stats() const {
    return impl_->cache.stats();
}

NcImageEmbeds NemoChonkVisionEncoder::encode_image(const uint8_t* bytes, size_t len) {
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) throw std::runtime_error("NemoChonkVision: empty image buffer");
    const auto digest = sha256_bytes({bytes, len});
    auto reuse = [&](Qwen4ImageCache::Embeddings embeds) {
        int w = 0, h = 0;
        std::string err;
        if (!image_dims(bytes, len, w, h, err)) throw std::runtime_error("NemoChonkVision: " + err);
        const auto [cols, rows] = ncv::image_token_grid(w, h, impl_->cfg);
        if (embeds->size() != (size_t)rows * cols * impl_->cfg.text_dim) {
            throw std::runtime_error("NemoChonkVision: inconsistent cached image geometry");
        }
        return NcImageEmbeds{cols, rows, std::move(embeds)};
    };
    if (auto hit = impl_->cache.find(digest)) return reuse(std::move(hit));

    // Recheck under the encoder lock: another request may have finished the
    // same image. Shared ownership keeps overrides valid across LRU eviction.
    std::lock_guard<std::mutex> lk(impl_->gpu_mu);
    if (auto hit = impl_->cache.recheck(digest)) return reuse(std::move(hit));
    ncv::NcPreprocessed pp;
    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::PreprocessResult pre;
        std::string serr;
        if (!sidecar->preprocess(bytes, len, nemo_sidecar_spec(impl_->cfg), pre, serr))
            throw std::runtime_error("NemoChonkVision: " + serr);
        pp.gh = pre.grid_h;
        pp.gw = pre.grid_w;
        pp.cols = pre.grid_w / std::max(1, impl_->cfg.spatial_merge_size);
        pp.rows = pre.grid_h / std::max(1, impl_->cfg.spatial_merge_size);
        pp.patches_bf16 = std::move(pre.patches_bf16);
    } else {
        int w = 0, h = 0;
        std::vector<float> rgb;
        decode_rgb_over_white(bytes, len, w, h, rgb);
        pp = ncv::preprocess_rgb(rgb, w, h, impl_->cfg);
    }
    auto embeds = std::make_shared<std::vector<uint16_t>>();
    impl_->forward(pp, *embeds);
    impl_->cache.remember(digest, embeds);
    return {pp.cols, pp.rows, std::move(embeds)};
}

} // namespace xe2
