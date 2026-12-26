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
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr uint32_t kXez4HeaderWords = 8u;
inline constexpr uint32_t kXez4DefaultBlockSize = 256u;
inline constexpr uint32_t kXez4FlagHasRowOffset  = (1u << 0);
inline constexpr uint32_t kXez4FlagNibbleRowTier = (1u << 1);
inline constexpr uint32_t kXez4FlagUseH128       = (1u << 2);
inline constexpr uint32_t kXez4FlagSuhFp16       = (1u << 3);

struct XeFitqZipfHeader {
    uint32_t magic = kXeFitqV4MagicXez4;
    uint32_t wire_ver_u32 = kXeFitqV4WireVer41;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t k_pad = 0;
    uint32_t num_tiers = 0;
    uint32_t block_size = kXez4DefaultBlockSize;
    uint32_t flags = 0;

    bool has_row_offset() const noexcept  { return (flags & kXez4FlagHasRowOffset) != 0u; }
    bool nibble_row_tier() const noexcept { return (flags & kXez4FlagNibbleRowTier) != 0u; }
    bool use_h128() const noexcept        { return (flags & kXez4FlagUseH128) != 0u; }
    bool suh_fp16() const noexcept        { return (flags & kXez4FlagSuhFp16) != 0u; }
    uint32_t num_blocks() const noexcept  { return block_size ? ((vocab_size + block_size - 1u) / block_size) : 0u; }
    size_t row_tier_bytes() const noexcept {
        return nibble_row_tier() ? ((static_cast<size_t>(vocab_size) + 1u) / 2u) : static_cast<size_t>(vocab_size);
    }
};

inline bool parse_xefitq_zipf_header(std::span<const uint32_t> raw, XeFitqZipfHeader& out,
                                     std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool { if (err) *err = msg; return false; };
    if (raw.size() < kXez4HeaderWords) return fail("XEZ4 header truncated (<8 uint32 words)");
    if (raw[0] != kXeFitqV4MagicXez4) return fail("XEZ4 header bad magic");
    uint32_t wver = 0;
    if (raw[1] == kXeFitqV4WireVer40Raw || raw[1] == kXeFitqV4WireVer40) wver = kXeFitqV4WireVer40;
    else if (raw[1] == kXeFitqV4WireVer41) wver = kXeFitqV4WireVer41;
    else return fail("XEZ4 header unsupported wire_ver");
    if (raw[2] == 0u || raw[3] == 0u || raw[4] < raw[3] || (raw[4] % 256u) != 0u) {
        return fail("XEZ4 invalid vocab_size/hidden_size/k_pad");
    }
    if (raw[5] == 0u || raw[5] > 64u) return fail("XEZ4 num_tiers out of range [1, 64]");
    if (raw[6] < 16u || (raw[6] & (raw[6] - 1u)) != 0u) return fail("XEZ4 block_size must be power of two >= 16");
    if ((raw[7] & kXez4FlagNibbleRowTier) != 0u && raw[5] > 16u) {
        return fail("XEZ4 nibble_row_tier requires num_tiers <= 16");
    }
    out.magic = raw[0];
    out.wire_ver_u32 = wver;
    out.vocab_size = raw[2];
    out.hidden_size = raw[3];
    out.k_pad = raw[4];
    out.num_tiers = raw[5];
    out.block_size = raw[6];
    out.flags = raw[7];
    return true;
}

inline std::array<uint32_t, kXez4HeaderWords> make_xefitq_zipf_header_words(const XeFitqZipfHeader& h) noexcept {
    return {kXeFitqV4MagicXez4, h.wire_ver_u32, h.vocab_size, h.hidden_size, h.k_pad, h.num_tiers, h.block_size, h.flags};
}

struct XeFitqZipfRowLoc {
    uint8_t tier = 0;
    uint32_t local_row = 0;  // row index inside tier_<t>.payload
    uint32_t sorted_row = 0; // tier_offsets[tier] + local_row (global tier-grouped index)
};

// Pure-CPU Zipf-MCKP index for O(1) random embed_tokens gather and in-RAM inv_perm lm_head permutation.
struct XeFitqZipfIndex {
    XeFitqZipfHeader hdr{};
    std::vector<uint16_t> tier_bpw_n16;          // [T], each in [24, 96]
    std::vector<uint32_t> tier_offsets;          // [T + 1], monotonic, [0]==0, [T]==V
    std::vector<uint8_t>  row_tier;              // packed 4-bit nibbles (T<=16) or uint8[V]
    std::vector<uint32_t> row_tier_block_prefix; // [ceil(V / block_size) * T]
    std::vector<uint32_t> inv_perm;              // [V]: sorted_row -> original vocab token_id

    uint8_t get_row_tier(uint32_t token_id) const noexcept {
        if (hdr.nibble_row_tier()) {
            const uint8_t b = row_tier[token_id >> 1];
            return static_cast<uint8_t>((token_id & 1u) ? (b >> 4) : (b & 0x0Fu));
        }
        return row_tier[token_id];
    }

    // Strict O(1) lookup: 1 prefix table load + at most (block_size - 1) nibble inspections.
    XeFitqZipfRowLoc lookup_row(uint32_t token_id) const {
        if (token_id >= hdr.vocab_size) {
            throw std::out_of_range("XeFitqZipfIndex::lookup_row: token_id out of vocab range");
        }
        const uint8_t t = get_row_tier(token_id);
        const uint32_t blk = token_id / hdr.block_size;
        const uint32_t blk_start = blk * hdr.block_size;
        uint32_t local = row_tier_block_prefix[static_cast<size_t>(blk) * hdr.num_tiers + t];
        for (uint32_t i = blk_start; i < token_id; ++i) {
            if (get_row_tier(i) == t) ++local;
        }
        return {t, local, tier_offsets[t] + local};
    }

    uint32_t tier_row_count(uint32_t t) const noexcept {
        return (t < hdr.num_tiers) ? (tier_offsets[t + 1u] - tier_offsets[t]) : 0u;
    }

    size_t tier_payload_bytes(uint32_t t) const noexcept {
        if (t >= hdr.num_tiers) return 0u;
        const size_t tiles_per_row = static_cast<size_t>(hdr.k_pad) / static_cast<size_t>(kXeFitqV4TileLen);
        return static_cast<size_t>(tier_row_count(t)) * tiles_per_row * tier_bpw_n16[t] * 2u;
    }

    void build_ram_inv_perm() {
        inv_perm.assign(hdr.vocab_size, 0u);
        std::vector<uint32_t> cursor(tier_offsets.begin(), tier_offsets.begin() + static_cast<ptrdiff_t>(hdr.num_tiers));
        for (uint32_t tok = 0; tok < hdr.vocab_size; ++tok) {
            const uint8_t t = get_row_tier(tok);
            const uint32_t sorted_r = cursor[t]++;
            inv_perm[sorted_r] = tok;
        }
    }

    bool init_from_tables(const XeFitqZipfHeader& h, std::span<const uint16_t> bpw_n16,
                          std::span<const uint32_t> offsets, std::span<const uint8_t> rt,
                          std::span<const uint32_t> blk_prefix, std::string* err = nullptr) {
        auto fail = [&](const char* msg) -> bool { if (err) *err = msg; return false; };
        if (bpw_n16.size() != h.num_tiers) return fail("XEZ4 tier_bpw_n16 length != num_tiers");
        for (uint16_t n16 : bpw_n16) {
            if (!xefitq_v4_valid_n16_v41(n16)) return fail("XEZ4 invalid tier n16 outside [24, 96]");
        }
        if (offsets.size() != static_cast<size_t>(h.num_tiers) + 1u) return fail("XEZ4 tier_offsets size != T+1");
        if (offsets[0] != 0u || offsets[h.num_tiers] != h.vocab_size) return fail("XEZ4 tier_offsets endpoints invalid");
        for (uint32_t t = 0; t < h.num_tiers; ++t) {
            if (offsets[t + 1u] < offsets[t]) return fail("XEZ4 tier_offsets not monotonic");
        }
        if (rt.size() != h.row_tier_bytes()) return fail("XEZ4 row_tier byte length mismatch");
        const size_t expect_prefix = static_cast<size_t>(h.num_blocks()) * h.num_tiers;
        if (blk_prefix.size() != expect_prefix) return fail("XEZ4 row_tier_block_prefix length mismatch");

        // Verify block prefixes and total per-tier counts against tier_offsets fail-closed.
        std::vector<uint32_t> running(h.num_tiers, 0u);
        for (uint32_t blk = 0; blk < h.num_blocks(); ++blk) {
            for (uint32_t t = 0; t < h.num_tiers; ++t) {
                if (blk_prefix[static_cast<size_t>(blk) * h.num_tiers + t] != running[t]) {
                    return fail("XEZ4 row_tier_block_prefix mismatch");
                }
            }
            const uint32_t end = std::min(h.vocab_size, (blk + 1u) * h.block_size);
            for (uint32_t tok = blk * h.block_size; tok < end; ++tok) {
                const uint8_t t = h.nibble_row_tier()
                    ? static_cast<uint8_t>((tok & 1u) ? (rt[tok >> 1] >> 4) : (rt[tok >> 1] & 0x0Fu))
                    : rt[tok];
                if (t >= h.num_tiers) return fail("XEZ4 row_tier entry >= num_tiers");
                ++running[t];
            }
        }
        for (uint32_t t = 0; t < h.num_tiers; ++t) {
            if (running[t] != offsets[t + 1u] - offsets[t]) return fail("XEZ4 tier count != tier_offsets span");
        }

        hdr = h;
        tier_bpw_n16.assign(bpw_n16.begin(), bpw_n16.end());
        tier_offsets.assign(offsets.begin(), offsets.end());
        row_tier.assign(rt.begin(), rt.end());
        row_tier_block_prefix.assign(blk_prefix.begin(), blk_prefix.end());
        build_ram_inv_perm();
        return true;
    }

    static XeFitqZipfIndex build_from_assignments(uint32_t vocab_size, uint32_t hidden_size, uint32_t k_pad,
                                                  std::span<const uint16_t> bpw_n16,
                                                  std::span<const uint8_t> vocab_tiers,
                                                  uint32_t flags = kXez4FlagNibbleRowTier,
                                                  uint32_t block_size = kXez4DefaultBlockSize) {
        if (vocab_tiers.size() != vocab_size || bpw_n16.empty() || bpw_n16.size() > 64u) {
            throw std::invalid_argument("XeFitqZipfIndex::build_from_assignments: bad dimensions");
        }
        XeFitqZipfHeader h{};
        h.vocab_size = vocab_size;
        h.hidden_size = hidden_size;
        h.k_pad = k_pad;
        h.num_tiers = static_cast<uint32_t>(bpw_n16.size());
        h.block_size = block_size;
        h.flags = flags;
        if (h.num_tiers > 16u) h.flags &= ~kXez4FlagNibbleRowTier;

        std::vector<uint8_t> rt(h.row_tier_bytes(), 0u);
        std::vector<uint32_t> counts(h.num_tiers, 0u);
        std::vector<uint32_t> prefix(static_cast<size_t>(h.num_blocks()) * h.num_tiers, 0u);

        for (uint32_t blk = 0; blk < h.num_blocks(); ++blk) {
            for (uint32_t t = 0; t < h.num_tiers; ++t) {
                prefix[static_cast<size_t>(blk) * h.num_tiers + t] = counts[t];
            }
            const uint32_t end = std::min(vocab_size, (blk + 1u) * block_size);
            for (uint32_t tok = blk * block_size; tok < end; ++tok) {
                const uint8_t t = vocab_tiers[tok];
                if (t >= h.num_tiers) throw std::invalid_argument("XeFitqZipfIndex: tier out of range");
                if (h.nibble_row_tier()) {
                    if (tok & 1u) rt[tok >> 1] = static_cast<uint8_t>((rt[tok >> 1] & 0x0Fu) | ((t & 0x0Fu) << 4));
                    else rt[tok >> 1] = static_cast<uint8_t>((rt[tok >> 1] & 0xF0u) | (t & 0x0Fu));
                } else {
                    rt[tok] = t;
                }
                ++counts[t];
            }
        }
        std::vector<uint32_t> offsets(h.num_tiers + 1u, 0u);
        for (uint32_t t = 0; t < h.num_tiers; ++t) offsets[t + 1u] = offsets[t] + counts[t];

        XeFitqZipfIndex idx;
        std::string err;
        if (!idx.init_from_tables(h, bpw_n16, offsets, rt, prefix, &err)) {
            throw std::runtime_error("XeFitqZipfIndex::build_from_assignments: " + err);
        }
        return idx;
    }

    // Pure-CPU O(1) tied embedding row decode: unpacks one token row, applies H_in, suh, row_scale, optional row_offset.
    bool decode_embed_row_f32(uint32_t token_id, std::span<const uint16_t> tier_payload_u16,
                              std::span<const uint16_t> row_scale_f16, std::span<const uint16_t> row_offset_f16,
                              std::span<const uint8_t> suh_bit1, std::span<float> out_f32) const {
        if (token_id >= hdr.vocab_size || out_f32.size() < hdr.k_pad || row_scale_f16.size() < hdr.vocab_size) return false;
        const XeFitqZipfRowLoc loc = lookup_row(token_id);
        const uint32_t n16 = tier_bpw_n16[loc.tier];
        const size_t tiles = static_cast<size_t>(hdr.k_pad) / static_cast<size_t>(kXeFitqV4TileLen);
        const size_t row_off = static_cast<size_t>(loc.local_row) * tiles * n16;
        if (tier_payload_u16.size() < row_off + tiles * n16) return false;

        for (size_t ti = 0; ti < tiles; ++ti) {
            auto dst = out_f32.subspan(ti * static_cast<size_t>(kXeFitqV4TileLen), static_cast<size_t>(kXeFitqV4TileLen));
            if (!xefitq_v4_unpack_tile_n16(tier_payload_u16.subspan(row_off + ti * n16, n16), 16, n16, false, {}, {}, dst, {})) {
                return false;
            }
        }
        xefitq_v4_fwht_inplace_f32(out_f32.subspan(0, hdr.k_pad), hdr.use_h128() ? 128 : 16);
        if (!suh_bit1.empty()) xefitq_v4_apply_suh_bit1_f32(out_f32.subspan(0, hdr.k_pad), suh_bit1);
        const float sc = xefitq_v4_fp16_to_f32(row_scale_f16[token_id]);
        const float off = (hdr.has_row_offset() && token_id < row_offset_f16.size())
                        ? xefitq_v4_fp16_to_f32(row_offset_f16[token_id]) : 0.0f;
        for (uint32_t k = 0; k < hdr.hidden_size; ++k) out_f32[k] = out_f32[k] * sc + off;
        return true;
    }
};

#ifndef XE_SAFETENSORS_CPU_ONLY

// Move-only RAII GPU storage for XEZ4 Zipf-MCKP tied embed_tokens / lm_head.
struct XeFitqZipfLmHeadGpu {
    L0Runtime* l0 = nullptr;
    XeFitqZipfIndex index{};
    std::vector<void*> d_tier_payloads;
    std::vector<size_t> tier_payload_sizes;
    void *d_row_scale = nullptr, *d_row_offset = nullptr, *d_suh_bit1 = nullptr;
    void *d_row_tier = nullptr, *d_block_prefix = nullptr, *d_inv_perm = nullptr;
    size_t row_scale_bytes = 0, row_offset_bytes = 0, suh_bit1_bytes = 0;
    size_t row_tier_bytes = 0, block_prefix_bytes = 0, inv_perm_bytes = 0;

    XeFitqZipfLmHeadGpu() = default;
    ~XeFitqZipfLmHeadGpu() noexcept { release(); }
    XeFitqZipfLmHeadGpu(const XeFitqZipfLmHeadGpu&) = delete;
    XeFitqZipfLmHeadGpu& operator=(const XeFitqZipfLmHeadGpu&) = delete;
    XeFitqZipfLmHeadGpu(XeFitqZipfLmHeadGpu&& o) noexcept { move_from(std::move(o)); }
    XeFitqZipfLmHeadGpu& operator=(XeFitqZipfLmHeadGpu&& o) noexcept {
        if (this != &o) { release(); move_from(std::move(o)); }
        return *this;
    }

    void release() noexcept {
        if (!l0) return;
        auto free_buf = [&](void*& p, size_t& sz) noexcept {
            if (p != nullptr) { try { l0->free_device(p, sz); } catch (...) {} p = nullptr; sz = 0; }
        };
        for (size_t t = 0; t < d_tier_payloads.size(); ++t) {
            if (d_tier_payloads[t]) { try { l0->free_device(d_tier_payloads[t], tier_payload_sizes[t]); } catch (...) {} }
        }
        d_tier_payloads.clear(); tier_payload_sizes.clear();
        free_buf(d_row_scale, row_scale_bytes); free_buf(d_row_offset, row_offset_bytes);
        free_buf(d_suh_bit1, suh_bit1_bytes);   free_buf(d_row_tier, row_tier_bytes);
        free_buf(d_block_prefix, block_prefix_bytes); free_buf(d_inv_perm, inv_perm_bytes);
        l0 = nullptr;
    }

    void upload_index_tables(L0Runtime& rt, XeFitqZipfIndex idx,
                             std::span<const uint16_t> row_scale_f16,
                             std::span<const uint16_t> row_offset_f16,
                             std::span<const uint8_t> suh_bit1) {
        XeFitqZipfLmHeadGpu tmp;
        tmp.l0 = &rt;
        tmp.index = std::move(idx);
        try {
            auto upload_vec = [&](const void* src, size_t bytes, void*& dst, size_t& dst_sz) {
                if (bytes == 0) return;
                dst = rt.alloc_device(bytes, 64);
                dst_sz = bytes;
                rt.h2d(dst, src, bytes);
                rt.sync();
            };
            upload_vec(row_scale_f16.data(), row_scale_f16.size_bytes(), tmp.d_row_scale, tmp.row_scale_bytes);
            if (tmp.index.hdr.has_row_offset()) {
                upload_vec(row_offset_f16.data(), row_offset_f16.size_bytes(), tmp.d_row_offset, tmp.row_offset_bytes);
            }
            if (!suh_bit1.empty()) {
                upload_vec(suh_bit1.data(), suh_bit1.size_bytes(), tmp.d_suh_bit1, tmp.suh_bit1_bytes);
            }
            upload_vec(tmp.index.row_tier.data(), tmp.index.row_tier.size(), tmp.d_row_tier, tmp.row_tier_bytes);
            upload_vec(tmp.index.row_tier_block_prefix.data(), tmp.index.row_tier_block_prefix.size() * sizeof(uint32_t),
                       tmp.d_block_prefix, tmp.block_prefix_bytes);
            upload_vec(tmp.index.inv_perm.data(), tmp.index.inv_perm.size() * sizeof(uint32_t),
                       tmp.d_inv_perm, tmp.inv_perm_bytes);
        } catch (...) {
            tmp.release();
            throw;
        }
        *this = std::move(tmp);
    }

private:
    void move_from(XeFitqZipfLmHeadGpu&& o) noexcept {
        l0 = std::exchange(o.l0, nullptr); index = std::move(o.index);
        d_tier_payloads = std::move(o.d_tier_payloads); tier_payload_sizes = std::move(o.tier_payload_sizes);
        d_row_scale = std::exchange(o.d_row_scale, nullptr); row_scale_bytes = std::exchange(o.row_scale_bytes, 0);
        d_row_offset = std::exchange(o.d_row_offset, nullptr); row_offset_bytes = std::exchange(o.row_offset_bytes, 0);
        d_suh_bit1 = std::exchange(o.d_suh_bit1, nullptr); suh_bit1_bytes = std::exchange(o.suh_bit1_bytes, 0);
        d_row_tier = std::exchange(o.d_row_tier, nullptr); row_tier_bytes = std::exchange(o.row_tier_bytes, 0);
        d_block_prefix = std::exchange(o.d_block_prefix, nullptr); block_prefix_bytes = std::exchange(o.block_prefix_bytes, 0);
        d_inv_perm = std::exchange(o.d_inv_perm, nullptr); inv_perm_bytes = std::exchange(o.inv_perm_bytes, 0);
    }
};

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2
