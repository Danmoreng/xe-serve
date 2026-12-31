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
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr uint32_t kXez4HeaderWords = 8u;
inline constexpr uint32_t kKrz1HeaderWords = 12u;
inline constexpr uint32_t kXez4DefaultBlockSize = 64u;
inline constexpr uint32_t kKrz1DefaultBlockSize = 64u;
inline constexpr uint32_t kXez4FlagHasRowOffset  = (1u << 0);
inline constexpr uint32_t kXez4FlagNibbleRowTier = (1u << 1);
inline constexpr uint32_t kXez4FlagUseH128       = (1u << 2);
inline constexpr uint32_t kXez4FlagSuhFp16       = (1u << 3);
inline constexpr uint32_t kXez4FlagZeroSlm3600   = (1u << 4);
inline constexpr uint32_t kXez4FlagRealTrellis   = (1u << 5);

// Canonical 12-word KRZ1 z_flags (wire_ver=1: KroQ v1.0 SPEC §2.2).
inline constexpr uint32_t kKrz1V1FlagBit1Suh       = (1u << 0);
inline constexpr uint32_t kKrz1V1FlagTiedEmbedLmh  = (1u << 1);
inline constexpr uint32_t kKrz1V1FlagZeroSlm3600   = (1u << 2);
inline constexpr uint32_t kKrz1V1FlagNibbleRowTier = (1u << 3);
inline constexpr uint32_t kKrz1V1FlagHasRowOffset  = (1u << 4);
inline constexpr uint32_t kKrz1V1FlagRealTrellis   = (1u << 5);

// Transitional 12-word KRZ1/XEZ4 z_flags (wire_ver=41 exporter).
inline constexpr uint32_t kKrz1V41FlagTiedEmbedLmh  = (1u << 0);
inline constexpr uint32_t kKrz1V41FlagZeroSlm3600   = (1u << 1);
inline constexpr uint32_t kKrz1V41FlagNibbleRowTier = (1u << 2);
inline constexpr uint32_t kKrz1V41FlagHasRowOffset  = (1u << 3);
inline constexpr uint32_t kKrz1V41FlagBit1Suh       = (1u << 4);
inline constexpr uint32_t kKrz1V41FlagRealTrellis   = (1u << 5);

struct XeFitqZipfHeader {
    uint32_t magic = kKroqMagicKrz1;
    uint32_t wire_ver_u32 = kXeFitqV4WireVer41;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t k_pad = 0;
    uint32_t num_tiers = 0;
    uint32_t block_size = kXez4DefaultBlockSize;
    uint32_t flags = 0;
    uint32_t state_bits = 16;
    uint64_t total_payload_bytes = 0;

    bool is_canonical_kroq() const noexcept { return magic == kKroqMagicKrz1; }
    const char* magic_name() const noexcept { return kroq_magic_name(magic); }
    bool has_row_offset() const noexcept  { return (flags & kXez4FlagHasRowOffset) != 0u; }
    bool nibble_row_tier() const noexcept { return (flags & kXez4FlagNibbleRowTier) != 0u; }
    bool use_h128() const noexcept        { return (flags & kXez4FlagUseH128) != 0u; }
    bool suh_fp16() const noexcept        { return (flags & kXez4FlagSuhFp16) != 0u; }
    bool zeroslm_3600() const noexcept    { return (flags & kXez4FlagZeroSlm3600) != 0u; }
    bool real_trellis() const noexcept    { return (flags & kXez4FlagRealTrellis) != 0u; }
    uint32_t num_blocks() const noexcept {
        return block_size ? (vocab_size == 0u ? 0u : (1u + (vocab_size - 1u) / block_size)) : 0u;
    }
    size_t row_tier_bytes() const noexcept {
        return nibble_row_tier() ? ((static_cast<size_t>(vocab_size) + 1u) / 2u) : static_cast<size_t>(vocab_size);
    }
};

inline bool parse_xefitq_zipf_header(std::span<const uint32_t> raw, XeFitqZipfHeader& out,
                                     std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool { if (err) *err = msg; return false; };
    if (raw.size() < kXez4HeaderWords) return fail("KroQ Zipf header truncated (<8 uint32 words)");
    if (!is_kroq_zipf_magic(raw[0])) return fail("KroQ Zipf header bad magic (expected KRZ1 or legacy XEZ4)");
    uint32_t wver = 0;
    if (raw[1] == kKroqWireVer1 || raw[1] == kXeFitqV4WireVer41) wver = kXeFitqV4WireVer41;
    else if (raw[0] == kXeFitqV4MagicXez4 && (raw[1] == kXeFitqV4WireVer40Raw || raw[1] == kXeFitqV4WireVer40)) {
        wver = kXeFitqV4WireVer40;
    } else {
        return fail("KroQ Zipf header unsupported wire_ver");
    }
    if (raw[2] == 0u || raw[3] == 0u || raw[4] < raw[3] || (raw[4] % 256u) != 0u) {
        return fail("KroQ Zipf invalid vocab_size/hidden_size/k_pad");
    }
    if (raw[5] == 0u || raw[5] > 64u) return fail("KroQ Zipf num_tiers out of range [1, 64]");

    if (raw.size() >= kKrz1HeaderWords) {
        // Canonical 12-word KRZ1 (wire_ver=1 or 41) / 12-word XEZ4 (wire_ver=41) header.
        const uint32_t sb = raw[6];
        const uint32_t zf = raw[7];
        const uint32_t tile_len = raw[8];
        if (sb != 16u && sb != 18u) return fail("KroQ KRZ1 state_bits must be 16 or 18");
        if (tile_len != static_cast<uint32_t>(kXeFitqV4TileLen)) return fail("KroQ KRZ1 tile_len must be 256");
        const uint64_t expect_tiles = (static_cast<uint64_t>(raw[2]) * raw[4]) / static_cast<uint64_t>(kXeFitqV4TileLen);
        if (static_cast<uint64_t>(raw[10]) != expect_tiles) return fail("KroQ KRZ1 total_tiles mismatch");
        uint32_t norm_flags = 0u;
        if (raw[1] == kKroqWireVer1) {
            if ((zf & kKrz1V1FlagHasRowOffset) != 0u) norm_flags |= kXez4FlagHasRowOffset;
            if ((zf & kKrz1V1FlagNibbleRowTier) != 0u) norm_flags |= kXez4FlagNibbleRowTier;
            if ((zf & kKrz1V1FlagBit1Suh) == 0u) norm_flags |= kXez4FlagSuhFp16;
            if ((zf & kKrz1V1FlagZeroSlm3600) != 0u) norm_flags |= kXez4FlagZeroSlm3600;
            if ((zf & kKrz1V1FlagRealTrellis) != 0u) norm_flags |= kXez4FlagRealTrellis;
        } else {
            if ((zf & kKrz1V41FlagHasRowOffset) != 0u) norm_flags |= kXez4FlagHasRowOffset;
            if ((zf & kKrz1V41FlagNibbleRowTier) != 0u) norm_flags |= kXez4FlagNibbleRowTier;
            if ((zf & kKrz1V41FlagBit1Suh) == 0u) norm_flags |= kXez4FlagSuhFp16;
            if ((zf & kKrz1V41FlagZeroSlm3600) != 0u) norm_flags |= kXez4FlagZeroSlm3600;
            if ((zf & kKrz1V41FlagRealTrellis) != 0u) norm_flags |= kXez4FlagRealTrellis;
        }
        if ((norm_flags & kXez4FlagNibbleRowTier) != 0u && raw[5] > 16u) {
            return fail("KroQ KRZ1 nibble_row_tier requires num_tiers <= 16");
        }
        out.magic = raw[0];
        out.wire_ver_u32 = wver;
        out.vocab_size = raw[2];
        out.hidden_size = raw[3];
        out.k_pad = raw[4];
        out.num_tiers = raw[5];
        out.block_size = kKrz1DefaultBlockSize;
        out.flags = norm_flags;
        out.state_bits = sb;
        out.total_payload_bytes = static_cast<uint64_t>(raw[9]) | (static_cast<uint64_t>(raw[11]) << 32);
        return true;
    }

    // Compact 8-word XEZ4 / KRZ1 header.
    if (raw[6] < 16u || (raw[6] & (raw[6] - 1u)) != 0u) return fail("KroQ Zipf block_size must be power of two >= 16");
    if ((raw[7] & kXez4FlagNibbleRowTier) != 0u && raw[5] > 16u) {
        return fail("KroQ Zipf nibble_row_tier requires num_tiers <= 16");
    }
    out.magic = raw[0];
    out.wire_ver_u32 = wver;
    out.vocab_size = raw[2];
    out.hidden_size = raw[3];
    out.k_pad = raw[4];
    out.num_tiers = raw[5];
    out.block_size = raw[6];
    out.flags = raw[7];
    out.state_bits = 16u;
    out.total_payload_bytes = 0u;
    return true;
}

inline bool parse_xefitq_zipf_header(const uint32_t* raw, size_t nwords, XeFitqZipfHeader& out,
                                     std::string* err = nullptr) {
    return parse_xefitq_zipf_header(std::span<const uint32_t>{raw, nwords}, out, err);
}

inline std::array<uint32_t, kKrz1HeaderWords> make_kroq_zipf_header_words(const XeFitqZipfHeader& h) noexcept {
    const uint32_t ver = (h.wire_ver_u32 == kXeFitqV4WireVer41) ? kXeFitqV4WireVer41 : kKroqWireVer1;
    uint32_t zf = 0u;
    if (ver == kKroqWireVer1) {
        if (h.zeroslm_3600() || h.flags == 0u) zf |= kKrz1V1FlagZeroSlm3600;
        if (!h.suh_fp16()) zf |= kKrz1V1FlagBit1Suh;
        if (h.nibble_row_tier()) zf |= kKrz1V1FlagNibbleRowTier;
        if (h.has_row_offset()) zf |= kKrz1V1FlagHasRowOffset;
        if (h.real_trellis()) zf |= kKrz1V1FlagRealTrellis;
    } else {
        if (h.zeroslm_3600() || h.flags == 0u) zf |= kKrz1V41FlagZeroSlm3600;
        if (!h.suh_fp16()) zf |= kKrz1V41FlagBit1Suh;
        if (h.nibble_row_tier()) zf |= kKrz1V41FlagNibbleRowTier;
        if (h.has_row_offset()) zf |= kKrz1V41FlagHasRowOffset;
        if (h.real_trellis()) zf |= kKrz1V41FlagRealTrellis;
    }
    const uint32_t total_tiles =
        static_cast<uint32_t>((static_cast<uint64_t>(h.vocab_size) * h.k_pad) / static_cast<uint64_t>(kXeFitqV4TileLen));
    return {kKroqMagicKrz1,
            ver,
            h.vocab_size,
            h.hidden_size,
            h.k_pad,
            h.num_tiers,
            h.state_bits ? h.state_bits : 16u,
            zf,
            static_cast<uint32_t>(kXeFitqV4TileLen),
            static_cast<uint32_t>(h.total_payload_bytes & 0xFFFFFFFFULL),
            total_tiles,
            static_cast<uint32_t>(h.total_payload_bytes >> 32)};
}

inline std::array<uint32_t, kXez4HeaderWords> make_xefitq_zipf_header_words(const XeFitqZipfHeader& h) noexcept {
    const uint32_t magic = is_kroq_zipf_magic(h.magic) ? h.magic : kXeFitqV4MagicXez4;
    return {magic, h.wire_ver_u32, h.vocab_size, h.hidden_size, h.k_pad, h.num_tiers, h.block_size, h.flags};
}

inline std::string find_kroq_zipf_header_key(const SafetensorsStore& st, const std::string& prefix) {
    static constexpr const char* kSuffixes[] = {
        ".kroq_v1_zipf.header",
        ".kroq_zipf.header",
        ".kroq.zipf.header",
        ".krz1.header",
        ".xefitq_v4p1_zipf.header",
        ".xefitq_zipf.header",
        ".xez4.header",
    };
    for (const char* suf : kSuffixes) {
        const std::string key = prefix + suf;
        if (st.has(key)) return key;
    }
    return {};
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

struct XeFitqZipfHostData {
    XeFitqZipfIndex index{};
    std::vector<uint64_t> tier_payload_off; // [T] uint16 offset inside payload_all
    std::vector<uint16_t> payload_all;      // concatenated tier payloads (uint16)
    std::vector<uint16_t> row_scale;        // [V] FP16 per-row scale
    std::vector<uint16_t> row_offset;       // [V] optional FP16 per-row offset
    std::vector<uint8_t>  suh_bit1;         // [k_pad / 8] optional bit-1 suh signs
    std::vector<uint16_t> suh_f16;          // [k_pad] optional FP16 suh signs
};

inline uint32_t build_xefitq_zipf_kernel_flags(const XeFitqZipfHeader& zh, bool has_row_offset,
                                               bool has_suh_bit1) noexcept {
    uint32_t zf = 0u;
    if (zh.nibble_row_tier()) zf |= (1u << 2); // V4_ZIPF_FLAG_ROW_TIER_NIBBLE4
    if (has_row_offset)       zf |= (1u << 3); // V4_ZIPF_FLAG_HAS_ROW_OFFSET
    if (has_suh_bit1)         zf |= (1u << 4); // V4_ZIPF_FLAG_BIT1_SUH (bit==1 => -1.0f)
    if (zh.real_trellis() || !zh.is_canonical_kroq()) zf |= (1u << 5); // V4_ZIPF_FLAG_REAL_TRELLIS
    if (!zh.use_h128())       zf |= (1u << 6); // V4_ZIPF_FLAG_USE_H16
    return zf;
}

// Strict, fail-closed Safetensors loader for KRZ1 / legacy XEZ4 Zipf tables & payloads.
// Validates dtype and exact tv.nbytes BEFORE every st.read_tensor() call (zero heap overflow risk)
// and accepts both canonical uint32[T+1] and uint64[T+1] cumulative row tier_offsets.
inline bool load_xefitq_zipf_from_store(const SafetensorsStore& st, const std::string& prefix,
                                        int expect_vocab, int expect_hidden,
                                        XeFitqZipfHostData& out, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    const std::string hdr_key = find_kroq_zipf_header_key(st, prefix);
    if (hdr_key.empty()) return fail("KroQ Zipf: missing header for '" + prefix + "'");
    const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));

    const TensorView& tv_hdr = st.get(hdr_key);
    const size_t hdr_bytes_8 = static_cast<size_t>(kXez4HeaderWords) * sizeof(uint32_t);
    const size_t hdr_bytes_12 = static_cast<size_t>(kKrz1HeaderWords) * sizeof(uint32_t);
    if ((tv_hdr.dtype != "U32" && tv_hdr.dtype != "I32") ||
        (tv_hdr.nbytes != hdr_bytes_8 && tv_hdr.nbytes != hdr_bytes_12)) {
        return fail("KroQ Zipf: invalid header dtype/size for '" + hdr_key + "'");
    }
    std::vector<uint32_t> raw_hdr(tv_hdr.nbytes / sizeof(uint32_t));
    st.read_tensor(tv_hdr, raw_hdr.data());

    XeFitqZipfHeader zh{};
    std::string parse_err;
    if (!parse_xefitq_zipf_header(raw_hdr, zh, &parse_err)) {
        return fail("KroQ Zipf: invalid header '" + hdr_key + "': " + parse_err);
    }
    if (expect_vocab > 0 && static_cast<int>(zh.vocab_size) != expect_vocab) {
        return fail("KroQ Zipf: vocab_size mismatch for '" + prefix + "'");
    }
    if (expect_hidden > 0 && static_cast<int>(zh.hidden_size) != expect_hidden) {
        return fail("KroQ Zipf: hidden_size mismatch for '" + prefix + "'");
    }

    auto require_tensor = [&](const std::string& k) -> const TensorView* {
        if (!st.has(k)) {
            fail("KroQ Zipf: missing required tensor '" + k + "'");
            return nullptr;
        }
        return &st.get(k);
    };

    // 1. tier_bpw_n16: uint16[T]
    const TensorView* tv_bpw = require_tensor(stem + ".tier_bpw_n16");
    if (!tv_bpw) return false;
    const size_t expect_bpw_bytes = static_cast<size_t>(zh.num_tiers) * sizeof(uint16_t);
    if ((tv_bpw->dtype != "U16" && tv_bpw->dtype != "I16") || tv_bpw->nbytes != expect_bpw_bytes) {
        return fail("KroQ Zipf: tier_bpw_n16 dtype/size mismatch for '" + stem + ".tier_bpw_n16'");
    }
    std::vector<uint16_t> bpw_n16(zh.num_tiers);
    st.read_tensor(*tv_bpw, bpw_n16.data());

    // 2. tier_offsets: canonical uint32[T+1] OR uint64[T+1] cumulative row offsets
    const TensorView* tv_off = require_tensor(stem + ".tier_offsets");
    if (!tv_off) return false;
    const size_t off_count = static_cast<size_t>(zh.num_tiers) + 1u;
    std::vector<uint32_t> offsets(off_count, 0u);
    if ((tv_off->dtype == "U32" || tv_off->dtype == "I32") && tv_off->nbytes == off_count * sizeof(uint32_t)) {
        st.read_tensor(*tv_off, offsets.data());
    } else if ((tv_off->dtype == "U64" || tv_off->dtype == "I64") && tv_off->nbytes == off_count * sizeof(uint64_t)) {
        std::vector<uint64_t> off64(off_count, 0u);
        st.read_tensor(*tv_off, off64.data());
        for (size_t i = 0; i < off_count; ++i) {
            if (off64[i] > 0xFFFFFFFFULL) {
                return fail("KroQ Zipf: uint64 tier_offsets entry exceeds uint32 range");
            }
            offsets[i] = static_cast<uint32_t>(off64[i]);
        }
    } else {
        return fail("KroQ Zipf: tier_offsets must be U32[T+1] or U64[T+1] for '" + stem + ".tier_offsets'");
    }

    // 3. row_tier: uint8[row_tier_bytes()]
    const TensorView* tv_rt = require_tensor(stem + ".row_tier");
    if (!tv_rt) return false;
    const size_t expect_rt_bytes = zh.row_tier_bytes();
    if ((tv_rt->dtype != "U8" && tv_rt->dtype != "I8") || tv_rt->nbytes != expect_rt_bytes) {
        return fail("KroQ Zipf: row_tier dtype/size mismatch for '" + stem + ".row_tier'");
    }
    std::vector<uint8_t> row_tier(expect_rt_bytes);
    st.read_tensor(*tv_rt, row_tier.data());

    // 4. row_tier_block_prefix: uint32[ceil(V / block_size) * T]
    const TensorView* tv_pref = require_tensor(stem + ".row_tier_block_prefix");
    if (!tv_pref) return false;
    const uint64_t expect_pref_elems = static_cast<uint64_t>(zh.num_blocks()) * static_cast<uint64_t>(zh.num_tiers);
    const uint64_t expect_pref_bytes = expect_pref_elems * sizeof(uint32_t);
    if ((tv_pref->dtype != "U32" && tv_pref->dtype != "I32") || tv_pref->nbytes != expect_pref_bytes) {
        return fail("KroQ Zipf: row_tier_block_prefix dtype/size mismatch (expected ceil(V/block_size)*T*4 bytes)");
    }
    std::vector<uint32_t> blk_prefix(static_cast<size_t>(expect_pref_elems));
    st.read_tensor(*tv_pref, blk_prefix.data());

    XeFitqZipfHostData tmp{};
    if (!tmp.index.init_from_tables(zh, bpw_n16, offsets, row_tier, blk_prefix, &parse_err)) {
        return fail("KroQ Zipf: index validation failed for '" + prefix + "': " + parse_err);
    }

    auto read_f16_vec = [&](const std::string& key, size_t n, std::vector<uint16_t>& dst) -> bool {
        const TensorView* tv = require_tensor(key);
        if (!tv) return false;
        dst.assign(n, 0u);
        if ((tv->dtype == "F16" || tv->dtype == "U16") && tv->nbytes == n * sizeof(uint16_t)) {
            st.read_tensor(*tv, dst.data());
            return true;
        }
        if (tv->dtype == "F32" && tv->nbytes == n * sizeof(float)) {
            std::vector<float> f32(n, 0.0f);
            st.read_tensor(*tv, f32.data());
            for (size_t i = 0; i < n; ++i) dst[i] = xefitq_v4_f32_to_fp16_rne(f32[i]);
            return true;
        }
        return fail("KroQ Zipf: unexpected dtype/size for '" + key + "'");
    };

    // 5. row_scale & optional row_offset
    if (!read_f16_vec(stem + ".row_scale", zh.vocab_size, tmp.row_scale)) return false;
    if (zh.has_row_offset() || st.has(stem + ".row_offset")) {
        if (!read_f16_vec(stem + ".row_offset", zh.vocab_size, tmp.row_offset)) return false;
    }

    // 6. optional suh (bit-1 or FP16)
    if (!zh.suh_fp16()) {
        const std::string sk = st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1")
                             : (st.has(stem + ".suh") ? (stem + ".suh") : std::string{});
        if (!sk.empty()) {
            const TensorView& tv_s = st.get(sk);
            const size_t expect_sb = static_cast<size_t>(zh.k_pad) / 8u;
            if ((tv_s.dtype != "U8" && tv_s.dtype != "I8") || tv_s.nbytes != expect_sb) {
                return fail("KroQ Zipf: suh_bit1 dtype/size mismatch for '" + sk + "'");
            }
            tmp.suh_bit1.resize(expect_sb, 0u);
            st.read_tensor(tv_s, tmp.suh_bit1.data());
        }
    } else {
        const std::string sk = st.has(stem + ".suh_f16") ? (stem + ".suh_f16")
                             : (st.has(stem + ".suh") ? (stem + ".suh") : std::string{});
        if (!sk.empty()) {
            if (!read_f16_vec(sk, zh.k_pad, tmp.suh_f16)) return false;
        }
    }

    // 7. tier payloads: concatenated (.payload_all / .payload) or per-tier (.tier_<t>.{stream,payload})
    tmp.tier_payload_off.assign(zh.num_tiers, 0u);
    uint64_t total_u16 = 0u;
    for (uint32_t t = 0; t < zh.num_tiers; ++t) {
        tmp.tier_payload_off[t] = total_u16;
        const uint64_t tier_u16 = static_cast<uint64_t>(tmp.index.tier_payload_bytes(t)) / sizeof(uint16_t);
        if (total_u16 > std::numeric_limits<uint64_t>::max() - tier_u16) {
            return fail("KroQ Zipf: total payload size overflows uint64_t");
        }
        total_u16 += tier_u16;
    }
    if (total_u16 > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)) {
        return fail("KroQ Zipf: total payload byte count overflows uint64_t");
    }
    const uint64_t total_bytes = total_u16 * sizeof(uint16_t);
    const std::string cat_key = st.has(stem + ".payload_all") ? (stem + ".payload_all")
                              : (st.has(stem + ".payload") ? (stem + ".payload") : std::string{});
    if (!cat_key.empty()) {
        const TensorView& tv_p = st.get(cat_key);
        if ((tv_p.dtype != "U16" && tv_p.dtype != "I16" && tv_p.dtype != "U8") || tv_p.nbytes != total_bytes) {
            return fail("KroQ Zipf: concatenated payload dtype/size mismatch for '" + cat_key + "'");
        }
        tmp.payload_all.resize(static_cast<size_t>(total_u16), 0u);
        if (total_bytes > 0u) st.read_tensor(tv_p, tmp.payload_all.data());
    } else {
        tmp.payload_all.resize(static_cast<size_t>(total_u16), 0u);
        for (uint32_t t = 0; t < zh.num_tiers; ++t) {
            const std::string base_t = stem + ".tier_" + std::to_string(t);
            const std::string tk = st.has(base_t + ".stream") ? (base_t + ".stream") : (base_t + ".payload");
            const TensorView* tv_t = require_tensor(tk);
            if (!tv_t) return false;
            const size_t expect_tb = tmp.index.tier_payload_bytes(t);
            if ((tv_t->dtype != "U16" && tv_t->dtype != "I16" && tv_t->dtype != "U8") || tv_t->nbytes != expect_tb) {
                return fail("KroQ Zipf: tier payload dtype/size mismatch for '" + tk + "'");
            }
            if (expect_tb > 0u) {
                st.read_tensor(*tv_t, tmp.payload_all.data() + tmp.tier_payload_off[t]);
            }
        }
    }

    out = std::move(tmp);
    return true;
}

inline XeFitqZipfHostData load_xefitq_zipf_from_store_or_throw(const SafetensorsStore& st, const std::string& prefix,
                                                               int expect_vocab, int expect_hidden) {
    XeFitqZipfHostData data;
    std::string err;
    if (!load_xefitq_zipf_from_store(st, prefix, expect_vocab, expect_hidden, data, &err)) {
        throw std::runtime_error(err);
    }
    return data;
}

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
