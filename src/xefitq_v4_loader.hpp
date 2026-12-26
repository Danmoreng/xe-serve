// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "safetensors.hpp"
#include "xefitq_v4_format.hpp"
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

enum class XeFitqV4ShardAxis : uint8_t {
    None = 0,
    RowN = 1, // Output-row shard (--tp 2 Q/K/V/Gate/Up; aligned to 128 if H_128_out else 16)
    ColK = 2, // Input-col shard (--tp 2 O/Down; aligned to 256 = 1 trellis tile)
};

struct XeFitqV4ShardSpec {
    XeFitqV4ShardAxis axis = XeFitqV4ShardAxis::None;
    int rank = 0;
    int world = 1;
};

struct XeFitqV4SlicePlan {
    uint32_t full_n_pad = 0;
    uint32_t full_k_pad = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t col_begin = 0;
    uint32_t col_count = 0;
    uint32_t full_k_tiles = 0;
    uint32_t local_k_tiles = 0;
    uint32_t words_per_tile = 0;
    size_t local_payload_bytes = 0;
    bool sharded = false;
};

inline bool plan_xefitq_v4_shard_slice(const XeFitqV4Header& hdr, const XeFitqV4ShardSpec& shard,
                                       XeFitqV4SlicePlan& out, std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (shard.world <= 0 || shard.rank < 0 || shard.rank >= shard.world) {
        return fail("XeFITQ shard rank/world out of range");
    }
    if ((hdr.n_pad % 16u) != 0u || (hdr.k_pad % 256u) != 0u) {
        return fail("XeFITQ header dims not aligned to tile boundaries (N%16, K%256)");
    }
    out = {};
    out.full_n_pad = hdr.n_pad;
    out.full_k_pad = hdr.k_pad;
    out.full_k_tiles = hdr.k_pad / static_cast<uint32_t>(kXeFitqV4TileLen);
    out.words_per_tile = hdr.words_per_tile;
    out.row_begin = 0;
    out.row_count = hdr.n_pad;
    out.col_begin = 0;
    out.col_count = hdr.k_pad;

    if (shard.world == 1 || shard.axis == XeFitqV4ShardAxis::None) {
        out.local_k_tiles = out.full_k_tiles;
        out.local_payload_bytes = static_cast<size_t>(out.row_count) * out.local_k_tiles * out.words_per_tile * 2u;
        out.sharded = false;
        return true;
    }

    if (shard.axis == XeFitqV4ShardAxis::RowN) {
        const uint32_t align = hdr.use_h128_out() ? 128u : 16u;
        if ((hdr.n_pad % align) != 0u) return fail("XeFITQ RowN shard: n_pad not divisible by row tile alignment");
        const uint32_t total_blocks = hdr.n_pad / align;
        if (total_blocks < static_cast<uint32_t>(shard.world)) {
            return fail("XeFITQ RowN shard: fewer aligned row blocks than TP ranks");
        }
        const uint32_t base = total_blocks / static_cast<uint32_t>(shard.world);
        const uint32_t rem = total_blocks % static_cast<uint32_t>(shard.world);
        const uint32_t r = static_cast<uint32_t>(shard.rank);
        const uint32_t blk_begin = r * base + std::min(r, rem);
        const uint32_t blk_cnt = base + (r < rem ? 1u : 0u);
        out.row_begin = blk_begin * align;
        out.row_count = blk_cnt * align;
        out.local_k_tiles = out.full_k_tiles;
    } else {
        const uint32_t align = 256u;
        const uint32_t total_tiles = hdr.k_pad / align;
        if (total_tiles < static_cast<uint32_t>(shard.world)) {
            return fail("XeFITQ ColK shard: fewer 256-col tiles than TP ranks");
        }
        const uint32_t base = total_tiles / static_cast<uint32_t>(shard.world);
        const uint32_t rem = total_tiles % static_cast<uint32_t>(shard.world);
        const uint32_t r = static_cast<uint32_t>(shard.rank);
        const uint32_t t_begin = r * base + std::min(r, rem);
        const uint32_t t_cnt = base + (r < rem ? 1u : 0u);
        out.col_begin = t_begin * align;
        out.col_count = t_cnt * align;
        out.local_k_tiles = t_cnt;
    }
    out.local_payload_bytes = static_cast<size_t>(out.row_count) * out.local_k_tiles * out.words_per_tile * 2u;
    out.sharded = true;
    return true;
}

inline bool slice_xefitq_v4_payload_host(std::span<const uint16_t> full_payload, const XeFitqV4SlicePlan& plan,
                                         std::span<uint16_t> out_payload) noexcept {
    const size_t full_words = static_cast<size_t>(plan.full_n_pad) * plan.full_k_tiles * plan.words_per_tile;
    const size_t local_words = static_cast<size_t>(plan.row_count) * plan.local_k_tiles * plan.words_per_tile;
    if (full_payload.size() < full_words || out_payload.size() < local_words) return false;
    const size_t k_tile_begin = plan.col_begin / static_cast<uint32_t>(kXeFitqV4TileLen);
    const size_t full_row_stride = static_cast<size_t>(plan.full_k_tiles) * plan.words_per_tile;
    const size_t local_row_words = static_cast<size_t>(plan.local_k_tiles) * plan.words_per_tile;
    for (size_t r = 0; r < plan.row_count; ++r) {
        const size_t src_off = (static_cast<size_t>(plan.row_begin) + r) * full_row_stride +
                               k_tile_begin * plan.words_per_tile;
        std::copy_n(full_payload.begin() + static_cast<ptrdiff_t>(src_off), local_row_words,
                    out_payload.begin() + static_cast<ptrdiff_t>(r * local_row_words));
    }
    return true;
}

inline std::string find_kroq_linear_header_key(const SafetensorsStore& st, const std::string& prefix) {
    static constexpr const char* kSuffixes[] = {
        ".kroq_v1.header",
        ".kroq.header",
        ".xefitq_v4p1.header",
        ".xefitq_v4.header",
        ".xefitq.header",
    };
    for (const char* suf : kSuffixes) {
        const std::string key = prefix + suf;
        if (st.has(key)) return key;
    }
    return {};
}

#ifndef XE_SAFETENSORS_CPU_ONLY

// Move-only RAII GPU weight container for one XeFITQ v4.0/v4.1 linear projection.
// Partial-allocation safety: any exception during load() releases all already-allocated device buffers.
struct XeFitqV4Linear {
    L0Runtime* l0 = nullptr;
    XeFitqV4Header hdr{};
    XeFitqV4SlicePlan slice{};
    void* d_payload = nullptr;
    size_t payload_bytes = 0;
    void* d_suh_bit1 = nullptr;
    size_t suh_bit1_bytes = 0;
    void* d_suh_f16 = nullptr;
    size_t suh_f16_bytes = 0;
    void* d_svh_f16 = nullptr;
    size_t svh_f16_bytes = 0;
    void* d_s_row = nullptr;
    size_t s_row_bytes = 0;
    void* d_warped_lut_s8 = nullptr; // nullptr (0 B) when FLAG_ZEROSLM_3600 is set
    size_t warped_lut_bytes = 0;
    float g_scale = 1.0f;
    XeFitqV4HMode h_in = XeFitqV4HMode::H16;
    XeFitqV4HMode h_out = XeFitqV4HMode::H16;

    XeFitqV4Linear() = default;
    ~XeFitqV4Linear() noexcept { release(); }
    XeFitqV4Linear(const XeFitqV4Linear&) = delete;
    XeFitqV4Linear& operator=(const XeFitqV4Linear&) = delete;

    XeFitqV4Linear(XeFitqV4Linear&& o) noexcept { move_from(std::move(o)); }
    XeFitqV4Linear& operator=(XeFitqV4Linear&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    bool valid() const noexcept { return d_payload != nullptr && d_svh_f16 != nullptr; }
    size_t total_vram_bytes() const noexcept {
        return payload_bytes + suh_bit1_bytes + suh_f16_bytes + svh_f16_bytes + s_row_bytes + warped_lut_bytes;
    }

    void release() noexcept {
        if (!l0) return;
        auto free_buf = [&](void*& p, size_t& sz) noexcept {
            if (p != nullptr) {
                try { l0->free_device(p, sz); } catch (...) {}
                p = nullptr;
                sz = 0;
            }
        };
        free_buf(d_payload, payload_bytes);
        free_buf(d_suh_bit1, suh_bit1_bytes);
        free_buf(d_suh_f16, suh_f16_bytes);
        free_buf(d_svh_f16, svh_f16_bytes);
        free_buf(d_s_row, s_row_bytes);
        free_buf(d_warped_lut_s8, warped_lut_bytes);
        l0 = nullptr;
    }

    static std::string find_header_key(const SafetensorsStore& st, const std::string& prefix) {
        static constexpr const char* kSuffixes[] = {
            ".kroq_v1.header",
            ".kroq.header",
            ".xefitq_v4p1.header",
            ".xefitq_v4.header",
            ".xefitq.header",
        };
        for (const char* suf : kSuffixes) {
            const std::string key = prefix + suf;
            if (st.has(key)) return key;
        }
        return {};
    }

    static bool has_layer(const SafetensorsStore& st, const std::string& prefix) {
        return !find_header_key(st, prefix).empty();
    }

    void load(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
              const std::string& prefix, const XeFitqV4ShardSpec& shard = {},
              XeFitqV4HMode h_in_mode = XeFitqV4HMode::H16) {
        const std::string hdr_key = find_header_key(st, prefix);
        if (hdr_key.empty()) {
            throw std::runtime_error("KroQLinear::load: missing header tensor for '" + prefix + "'");
        }
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        const TensorView& tv_hdr = st.get(hdr_key);
        if (tv_hdr.nbytes != kXeFitqV4HeaderWords * sizeof(uint32_t)) {
            throw std::runtime_error("KroQLinear::load: header byte count != 48 for '" + hdr_key + "'");
        }
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        st.read_tensor(tv_hdr, raw_hdr.data());

        XeFitqV4Header parsed{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, parsed, &err)) {
            throw std::runtime_error("KroQLinear::load: invalid header '" + hdr_key + "': " + err);
        }
        XeFitqV4SlicePlan plan{};
        if (!plan_xefitq_v4_shard_slice(parsed, shard, plan, &err)) {
            throw std::runtime_error("KroQLinear::load: shard slice error for '" + prefix + "': " + err);
        }

        std::string payload_key;
        for (const char* psuf : {".stream", ".packed", ".payload", ".trellis"}) {
            if (st.has(stem + psuf)) {
                payload_key = stem + psuf;
                break;
            }
        }
        if (payload_key.empty()) {
            throw std::runtime_error("KroQLinear::load: missing payload tensor for '" + prefix + "'");
        }
        const TensorView& tv_payload = st.get(payload_key);
        if (tv_payload.nbytes != parsed.payload_bytes()) {
            throw std::runtime_error("KroQLinear::load: payload size mismatch for '" + payload_key + "'");
        }

        const std::string svh_key = stem + ".svh";
        if (!st.has(svh_key)) {
            throw std::runtime_error("KroQLinear::load: missing svh tensor '" + svh_key + "'");
        }
        const TensorView& tv_svh = st.get(svh_key);
        if (tv_svh.nbytes != static_cast<size_t>(parsed.n_pad) * sizeof(uint16_t)) {
            throw std::runtime_error("KroQLinear::load: svh byte size mismatch for '" + svh_key + "'");
        }

        const bool fp16_suh = parsed.suh_is_fp16();
        const std::string suh_key = fp16_suh
            ? (st.has(stem + ".suh_f16") ? (stem + ".suh_f16") : (stem + ".suh"))
            : (st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1") : (stem + ".suh"));
        if (!st.has(suh_key)) {
            throw std::runtime_error("KroQLinear::load: missing suh tensor '" + suh_key + "'");
        }
        const TensorView& tv_suh = st.get(suh_key);
        const size_t expect_suh_bytes = fp16_suh
            ? (static_cast<size_t>(parsed.k_pad) * sizeof(uint16_t))
            : (static_cast<size_t>(parsed.k_pad) / 8u);
        if (tv_suh.nbytes != expect_suh_bytes) {
            throw std::runtime_error("KroQLinear::load: suh byte size mismatch for '" + suh_key + "'");
        }

        XeFitqV4Linear tmp;
        tmp.l0 = &rt;
        tmp.hdr = parsed;
        tmp.hdr.n_pad = plan.row_count;
        tmp.hdr.k_pad = plan.col_count;
        tmp.hdr.n_out = std::min(parsed.n_out, plan.row_count);
        tmp.hdr.k_in = std::min(parsed.k_in, plan.col_count);
        tmp.hdr.n_tiles = static_cast<uint32_t>((static_cast<uint64_t>(plan.row_count) * plan.col_count) / kXeFitqV4TileLen);
        tmp.slice = plan;
        tmp.h_in = h_in_mode;
        tmp.h_out = parsed.use_h128_out() ? XeFitqV4HMode::H128 : XeFitqV4HMode::H16;

        try {
            // 1. Upload payload (streaming H2D when unsharded, exact tile-sliced host staging when sharded).
            tmp.payload_bytes = plan.local_payload_bytes;
            tmp.d_payload = rt.alloc_device(tmp.payload_bytes, 64);
            if (!plan.sharded) {
                if (stream != nullptr) stream->upload(st, tv_payload, tmp.d_payload);
                else st.h2d_from_tensor(rt, tv_payload, tmp.d_payload);
            } else {
                std::vector<uint16_t> full_w(tv_payload.nbytes / 2u);
                st.read_tensor(tv_payload, full_w.data());
                std::vector<uint16_t> local_w(tmp.payload_bytes / 2u);
                if (!slice_xefitq_v4_payload_host(full_w, plan, local_w)) {
                    throw std::runtime_error("KroQLinear::load: payload tile slice failed");
                }
                rt.h2d(tmp.d_payload, local_w.data(), tmp.payload_bytes);
                rt.sync();
            }

            // 2. Upload svh (sliced identically on RowN).
            {
                std::vector<uint16_t> full_svh(parsed.n_pad);
                st.read_tensor(tv_svh, full_svh.data());
                std::vector<uint16_t> local_svh(full_svh.begin() + plan.row_begin,
                                                full_svh.begin() + plan.row_begin + plan.row_count);
                tmp.svh_f16_bytes = local_svh.size() * sizeof(uint16_t);
                tmp.d_svh_f16 = rt.alloc_device(tmp.svh_f16_bytes, 64);
                rt.h2d(tmp.d_svh_f16, local_svh.data(), tmp.svh_f16_bytes);
                rt.sync();
            }

            // 3. Upload suh (sliced identically on ColK).
            if (fp16_suh) {
                std::vector<uint16_t> full_suh(parsed.k_pad);
                st.read_tensor(tv_suh, full_suh.data());
                std::vector<uint16_t> local_suh(full_suh.begin() + plan.col_begin,
                                                full_suh.begin() + plan.col_begin + plan.col_count);
                tmp.suh_f16_bytes = local_suh.size() * sizeof(uint16_t);
                tmp.d_suh_f16 = rt.alloc_device(tmp.suh_f16_bytes, 64);
                rt.h2d(tmp.d_suh_f16, local_suh.data(), tmp.suh_f16_bytes);
                rt.sync();
            } else {
                std::vector<uint8_t> full_suh(parsed.k_pad / 8u);
                st.read_tensor(tv_suh, full_suh.data());
                const size_t b0 = plan.col_begin / 8u;
                const size_t bc = plan.col_count / 8u;
                std::vector<uint8_t> local_suh(full_suh.begin() + static_cast<ptrdiff_t>(b0),
                                               full_suh.begin() + static_cast<ptrdiff_t>(b0 + bc));
                tmp.suh_bit1_bytes = local_suh.size();
                tmp.d_suh_bit1 = rt.alloc_device(tmp.suh_bit1_bytes, 64);
                rt.h2d(tmp.d_suh_bit1, local_suh.data(), tmp.suh_bit1_bytes);
                rt.sync();
            }

            // 4. Optional per-row FP32 s_row.
            if (parsed.has_s_row()) {
                const std::string sr_key = stem + ".s_row";
                if (!st.has(sr_key)) {
                    throw std::runtime_error("XeFitqV4Linear::load: FLAG_HAS_S_ROW set but missing '" + sr_key + "'");
                }
                const TensorView& tv_sr = st.get(sr_key);
                if (tv_sr.nbytes != static_cast<size_t>(parsed.n_out) * sizeof(float)) {
                    throw std::runtime_error("XeFitqV4Linear::load: s_row size mismatch for '" + sr_key + "'");
                }
                std::vector<float> full_sr(parsed.n_out);
                st.read_tensor(tv_sr, full_sr.data());
                std::vector<float> local_sr(plan.row_count, 1.0f);
                for (uint32_t r = 0; r < plan.row_count; ++r) {
                    const uint32_t gr = plan.row_begin + r;
                    if (gr < parsed.n_out) local_sr[r] = full_sr[gr];
                }
                tmp.s_row_bytes = local_sr.size() * sizeof(float);
                tmp.d_s_row = rt.alloc_device(tmp.s_row_bytes, 64);
                rt.h2d(tmp.d_s_row, local_sr.data(), tmp.s_row_bytes);
                rt.sync();
            }

            // 5. Optional scalar g_scale.
            if (parsed.has_g_scale()) {
                const std::string gs_key = stem + ".g_scale";
                if (!st.has(gs_key)) {
                    throw std::runtime_error("XeFitqV4Linear::load: FLAG_HAS_G_SCALE set but missing '" + gs_key + "'");
                }
                const TensorView& tv_gs = st.get(gs_key);
                if (tv_gs.nbytes != sizeof(float)) {
                    throw std::runtime_error("XeFitqV4Linear::load: g_scale must be 4 bytes for '" + gs_key + "'");
                }
                st.read_tensor(tv_gs, &tmp.g_scale);
            }

            // 6. Optional legacy 256 B warped_lut_s8 (0 B allocated when FLAG_ZEROSLM_3600 is set!).
            const std::string lut_key = stem + ".warped_lut_s8";
            if (!parsed.zeroslm_3600() && st.has(lut_key)) {
                const TensorView& tv_lut = st.get(lut_key);
                if (tv_lut.nbytes != 256u) {
                    throw std::runtime_error("XeFitqV4Linear::load: warped_lut_s8 must be 256 B for '" + lut_key + "'");
                }
                std::vector<uint8_t> lut(256u);
                st.read_tensor(tv_lut, lut.data());
                tmp.warped_lut_bytes = 256u;
                tmp.d_warped_lut_s8 = rt.alloc_device(256u, 64);
                rt.h2d(tmp.d_warped_lut_s8, lut.data(), 256u);
                rt.sync();
            }
        } catch (...) {
            tmp.release();
            throw;
        }

        *this = std::move(tmp);
    }

private:
    void move_from(XeFitqV4Linear&& o) noexcept {
        l0 = std::exchange(o.l0, nullptr);
        hdr = o.hdr;
        slice = o.slice;
        d_payload = std::exchange(o.d_payload, nullptr);
        payload_bytes = std::exchange(o.payload_bytes, 0);
        d_suh_bit1 = std::exchange(o.d_suh_bit1, nullptr);
        suh_bit1_bytes = std::exchange(o.suh_bit1_bytes, 0);
        d_suh_f16 = std::exchange(o.d_suh_f16, nullptr);
        suh_f16_bytes = std::exchange(o.suh_f16_bytes, 0);
        d_svh_f16 = std::exchange(o.d_svh_f16, nullptr);
        svh_f16_bytes = std::exchange(o.svh_f16_bytes, 0);
        d_s_row = std::exchange(o.d_s_row, nullptr);
        s_row_bytes = std::exchange(o.s_row_bytes, 0);
        d_warped_lut_s8 = std::exchange(o.d_warped_lut_s8, nullptr);
        warped_lut_bytes = std::exchange(o.warped_lut_bytes, 0);
        g_scale = o.g_scale;
        h_in = o.h_in;
        h_out = o.h_out;
    }
};

struct XeFitqV4LayerParts {
    XeFitqV4Linear q_proj;
    XeFitqV4Linear k_proj;
    XeFitqV4Linear v_proj;
    XeFitqV4Linear o_proj;
    XeFitqV4Linear attn_gate_proj;
    XeFitqV4Linear mlp_gate_proj;
    XeFitqV4Linear mlp_up_proj;
    XeFitqV4Linear mlp_down_proj;

    size_t total_vram_bytes() const noexcept {
        return q_proj.total_vram_bytes() + k_proj.total_vram_bytes() + v_proj.total_vram_bytes() +
               o_proj.total_vram_bytes() + attn_gate_proj.total_vram_bytes() +
               mlp_gate_proj.total_vram_bytes() + mlp_up_proj.total_vram_bytes() + mlp_down_proj.total_vram_bytes();
    }
};

struct XeFitqV4ModelInfo {
    XeFitqDetectResult detect{};
    int num_layers = 0;
    int layer_start = 0;
    int layer_end = 0;
    int tp_rank = 0;
    int tp_world = 1;
    int pp_rank = 0;
    int pp_world = 1;
    size_t total_vram_bytes = 0;
};

struct XeFitqV4EngineState {
    XeFitqV4ModelInfo info{};
    XeFitqV4EnvFlags env{};
    std::vector<XeFitqV4LayerParts> layers;
};

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
