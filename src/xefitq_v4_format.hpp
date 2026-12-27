// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_flag.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>

namespace xe2 {

// Canonical KroQ v1.0 wire constants (KRQ1 / KRZ1, little-endian FourCC)
// plus legacy XeFITQ v4.0 / v4.1 compatibility magics (XEV4 / XEZ4).
inline constexpr uint32_t kKroqMagicKrq1          = 0x3151524Bu; // "KRQ1" LE (canonical linear)
inline constexpr uint32_t kKroqMagicKrz1          = 0x315A524Bu; // "KRZ1" LE (canonical Zipf vocab/lm_head)
inline constexpr uint32_t kKroqWireVer1           = 1u;
inline constexpr uint32_t kKroqForbiddenMagic4Vex = 0x34564558u; // "4VEX" (explicitly rejected fail-closed)
inline constexpr uint32_t kXeFitqV4MagicXev4      = 0x58455634u; // "XEV4" (legacy linear compat)
inline constexpr uint32_t kXeFitqV4MagicXez4      = 0x58455A34u; // "XEZ4" (legacy Zipf compat)
inline constexpr uint32_t kXeFitqV4MagicXftq      = 0x58465451u; // "XFTQ"
inline constexpr uint32_t kXeFitqV4HeaderWords    = 12u;
inline constexpr uint32_t kXeFitqV4WireVer40Raw   = 4u;
inline constexpr uint32_t kXeFitqV4WireVer40      = 40u;
inline constexpr uint32_t kXeFitqV4WireVer41      = 41u;
inline constexpr int      kXeFitqV4TileLen        = 256;
inline constexpr int      kXeFitqV4Had16          = 16;
inline constexpr int      kXeFitqV4Had128         = 128;

inline constexpr bool is_kroq_linear_magic(uint32_t magic) noexcept {
    return magic == kKroqMagicKrq1 || magic == kXeFitqV4MagicXev4;
}

inline constexpr bool is_kroq_zipf_magic(uint32_t magic) noexcept {
    return magic == kKroqMagicKrz1 || magic == kXeFitqV4MagicXez4;
}

inline constexpr const char* kroq_magic_name(uint32_t magic) noexcept {
    if (magic == kKroqMagicKrq1) return "KRQ1";
    if (magic == kKroqMagicKrz1) return "KRZ1";
    if (magic == kXeFitqV4MagicXev4) return "XEV4";
    if (magic == kXeFitqV4MagicXez4) return "XEZ4";
    return "unknown";
}

inline constexpr uint32_t kXeFitqV4MinN16 = 24u;        // 1.500 bpw
inline constexpr uint32_t kXeFitqV4MaxN16 = 96u;        // 6.000 bpw
inline constexpr uint32_t kXeFitqV4InlineMaxN16 = 87u;  // 5.4375 bpw (6-bit inline encoding)
inline constexpr uint32_t kXeFitqV4SentinelN16 = 0xFFu; // hdr[9] bits [23:16] sentinel for n16 in [88, 96]
inline constexpr uint32_t kXeFitqV4PairMaxN16 = 36u;    // 2.250 bpw gate for codebook_id=3
inline constexpr uint32_t kXeFitqV4B18MinN16 = 48u;     // 3.000 bpw gate for state_bits=18

// Codebook & transcoding constants (exact IEEE-754 binary16 bit encodings).
inline constexpr uint32_t kXeFitqV4Mul1Mult = 0x83DCD12Du;
inline constexpr uint16_t kXeFitqV4BsumBiasBits = 0x6400u; // 1024.0h
inline constexpr uint16_t kXeFitqV4CHBits = 0x1EEEu;       // +0.00676727294921875h
inline constexpr uint16_t kXeFitqV4DHBits = 0xC931u;       // -10.3828125h
inline constexpr uint16_t kXeFitqV4CubicC0Bits = 0x3B95u;  // +0.94775390625h
inline constexpr uint16_t kXeFitqV4CubicC1Bits = 0x24D9u;  // +0.0189361572265625h
inline constexpr uint16_t kXeFitqV4C0_3600Bits = 0x1F6Cu;  // +7.2479248046875e-3h
inline constexpr uint16_t kXeFitqV4C1_3600Bits = 0x08BFu;  // +1.4483928680419922e-4h
inline constexpr uint16_t kXeFitqV4Bias3600Bits = 0x3600u; // 0.375h = 1536 * 2^-12
inline constexpr float    kXeFitqV4Scale3600 = 0.031926673228f;
inline constexpr float    kXeFitqV4Fp32MagicBias = 12582912.0f; // 0x4B400000 = 1.5 * 2^23
inline constexpr float    kXeFitqV4InvSqrt16 = 0.25f;
inline constexpr float    kXeFitqV4InvSqrt128 = 0.08838834764831845f;

// Canonical KRQ1 (wire_ver=1/41) header flags (hdr[9] bits [15:0]):
//   bit 0  (0x0001): USED_FP16_SQ
//   bit 1  (0x0002): HAS_S_ROW
//   bit 2  (0x0004): HAS_DEAD_ROWS
//   bit 3  (0x0008): USE_H128_OUT
//   bit 4  (0x0010): HAS_G_SCALE
//   bit 5  (0x0020): MOE_4K_SLAB (legacy XEV4 compat: bit 5 was ZEROSLM_3600)
//   bit 6  (0x0040): ZEROSLM_3600
//   bit 7  (0x0080): LEVER_F_OPT
//   bit 8  (0x0100): A8_BIAS_CAL
//   bit 9  (0x0200): MOE_ROUTER_MCKP
//   bit 10 (0x0400): SUH_IS_FP16
//   bit 11 (0x0800): FRAC_BRESENHAM
inline constexpr uint32_t kXeFitqV4FlagUsedFp16Sq    = (1u << 0);
inline constexpr uint32_t kXeFitqV4FlagHasSRow       = (1u << 1);
inline constexpr uint32_t kXeFitqV4FlagHasDeadRow    = (1u << 2);
inline constexpr uint32_t kXeFitqV4FlagUseH128Out    = (1u << 3);
inline constexpr uint32_t kXeFitqV4FlagHasGScale     = (1u << 4);
inline constexpr uint32_t kXeFitqV4FlagMoe4kSlab     = (1u << 5);
inline constexpr uint32_t kXeFitqV4FlagZeroSlm3600   = (1u << 5);  // Legacy XEV4 compat only
inline constexpr uint32_t kXeFitqV4FlagZeroSlm3600V1 = (1u << 6);  // Canonical KRQ1 ZEROSLM_3600
inline constexpr uint32_t kXeFitqV4FlagLeverFOpt     = (1u << 7);
inline constexpr uint32_t kXeFitqV4FlagA8BiasCal     = (1u << 8);
inline constexpr uint32_t kXeFitqV4FlagMoeRouterMckp = (1u << 9);
inline constexpr uint32_t kXeFitqV4FlagSuhIsFp16     = (1u << 10); // Exact FP16 su_eff input scales
inline constexpr uint32_t kXeFitqV4FlagFracBresenham = (1u << 11);

enum class XeFitqV4Codebook : uint8_t {
    Exl3_3InstLegacy = 0,
    XeTrellisV4B16   = 1,
    XeTrellisV4B18   = 2,
    XePairV4         = 3,
};

enum class XeFitqV4HMode : int {
    Identity = 0,
    H16      = 1,
    H128     = 2,
};

struct XeFitqV4EnvFlags {
    bool no_fuse = false;        // XE_KROQ_NO_FUSE=1 / XE_XEFITQ_NO_FUSE=1
    bool no_verify_xmx = false;  // XE_KROQ_NO_VERIFY_XMX=1 / XE_XEFITQ_NO_VERIFY_XMX=1
    bool no_batch_xmx = false;   // XE_KROQ_NO_BATCH_XMX=1 / XE_XEFITQ_NO_BATCH_XMX=1
    bool prefill_fp16 = false;   // XE_KROQ_PREFILL_FP16=1 / XE_XEFITQ_PREFILL_FP16=1
    bool lora_no_double = false; // XE_KROQ_LORA_NO_DOUBLE=1 / XE_XEFITQ_LORA_NO_DOUBLE=1
};

inline XeFitqV4EnvFlags read_xefitq_v4_env_flags() {
    XeFitqV4EnvFlags f;
    f.no_fuse        = env_flag_on("XE_KROQ_NO_FUSE")        || env_flag_on("XE_XEFITQ_NO_FUSE");
    f.no_verify_xmx  = env_flag_on("XE_KROQ_NO_VERIFY_XMX")  || env_flag_on("XE_XEFITQ_NO_VERIFY_XMX");
    f.no_batch_xmx   = env_flag_on("XE_KROQ_NO_BATCH_XMX")   || env_flag_on("XE_XEFITQ_NO_BATCH_XMX");
    f.prefill_fp16   = env_flag_on("XE_KROQ_PREFILL_FP16")   || env_flag_on("XE_XEFITQ_PREFILL_FP16");
    f.lora_no_double = env_flag_on("XE_KROQ_LORA_NO_DOUBLE") || env_flag_on("XE_XEFITQ_LORA_NO_DOUBLE");
    return f;
}

struct XeFitqV4Header {
    uint32_t magic = 0;
    uint32_t wire_ver_raw = 0;   // 1 (KRQ1), or 4 / 40 / 41 on disk
    uint32_t wire_ver_u32 = 0;   // normalized: 40 or 41
    uint32_t n_out = 0;
    uint32_t k_in = 0;
    uint32_t n_pad = 0;
    uint32_t k_pad = 0;
    uint32_t state_bits = 16;    // 16 or 18
    uint32_t ka = 0;             // floor(n16 / 16)
    uint32_t frac = 0;           // 0..1 (v4.0) or p_extra in 0..15 (KRQ1 / v4.1)
    uint32_t flags = 0;
    uint32_t words_per_tile = 0; // n16 in [24, 96]
    uint32_t n_tiles = 0;
    uint32_t n16 = 0;            // bpw * 16
    uint32_t p_extra = 0;        // n16 % 16 in [0, 15]
    uint16_t mask16 = 0;         // Bresenham 16-step bitmask
    XeFitqV4Codebook codebook = XeFitqV4Codebook::XeTrellisV4B16;

    bool is_canonical_kroq() const noexcept { return magic == kKroqMagicKrq1; }
    const char* magic_name() const noexcept { return kroq_magic_name(magic); }
    bool used_fp16_sq() const noexcept    { return (flags & kXeFitqV4FlagUsedFp16Sq) != 0u; }
    bool suh_is_fp16() const noexcept     { return (flags & (kXeFitqV4FlagUsedFp16Sq | kXeFitqV4FlagSuhIsFp16)) != 0u; }
    bool has_s_row() const noexcept       { return (flags & kXeFitqV4FlagHasSRow) != 0u; }
    bool has_dead_row() const noexcept    { return (flags & kXeFitqV4FlagHasDeadRow) != 0u; }
    bool use_h128_out() const noexcept    { return (flags & kXeFitqV4FlagUseH128Out) != 0u; }
    bool has_g_scale() const noexcept     { return (flags & kXeFitqV4FlagHasGScale) != 0u; }
    bool moe_4k_slab() const noexcept     { return is_canonical_kroq() && (flags & kXeFitqV4FlagMoe4kSlab) != 0u; }
    bool zeroslm_3600() const noexcept {
        if (magic == kXeFitqV4MagicXev4) {
            return (flags & (kXeFitqV4FlagZeroSlm3600 | kXeFitqV4FlagZeroSlm3600V1)) != 0u;
        }
        return (flags & kXeFitqV4FlagZeroSlm3600V1) != 0u;
    }
    bool lever_f_opt() const noexcept     { return (flags & kXeFitqV4FlagLeverFOpt) != 0u; }
    bool a8_bias_cal() const noexcept     { return (flags & kXeFitqV4FlagA8BiasCal) != 0u; }
    bool moe_router_mckp() const noexcept { return (flags & kXeFitqV4FlagMoeRouterMckp) != 0u; }
    bool frac_bresenham() const noexcept  { return (flags & kXeFitqV4FlagFracBresenham) != 0u; }
    double bpw() const noexcept           { return static_cast<double>(n16) / 16.0; }
    size_t payload_bytes() const noexcept { return static_cast<size_t>(n_tiles) * words_per_tile * 2u; }
};

// Bresenham 1/8 & 1/16 fractional schedule helpers.
inline constexpr uint32_t xefitq_v4_bresenham_extra(uint32_t p, uint32_t j) noexcept {
    return (((j + 1u) * p) >> 4) - ((j * p) >> 4);
}

inline constexpr uint16_t xefitq_v4_bresenham_mask16(uint32_t p) noexcept {
    uint16_t m = 0u;
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (xefitq_v4_bresenham_extra(p & 15u, j) != 0u) m = static_cast<uint16_t>(m | (1u << j));
    }
    return m;
}

inline constexpr bool xefitq_v4_valid_n16_v41(uint32_t n16) noexcept {
    return n16 >= kXeFitqV4MinN16 && n16 <= kXeFitqV4MaxN16;
}

inline constexpr bool xefitq_v4_is_eighth_grid(uint32_t n16) noexcept {
    return xefitq_v4_valid_n16_v41(n16) && ((n16 & 1u) == 0u);
}

inline constexpr int xefitq_v4_step_bits_n16(uint32_t n16, int t) noexcept {
    const uint32_t ka = n16 >> 4;
    const uint16_t m = xefitq_v4_bresenham_mask16(n16 & 15u);
    return static_cast<int>(ka + (((m >> (static_cast<uint32_t>(t) & 15u)) & 1u) != 0u ? 1u : 0u));
}

inline constexpr int xefitq_v4_end_bit_at_n16(uint32_t n16, int t) noexcept {
    const uint32_t ka = n16 >> 4;
    const uint32_t p  = n16 & 15u;
    const uint32_t prefix_full = static_cast<uint32_t>(t) >> 4;
    const uint32_t rem = static_cast<uint32_t>(t) & 15u;
    const uint32_t extra = prefix_full * p + (((rem + 1u) * p) >> 4);
    return static_cast<int>(static_cast<uint32_t>(t + 1) * ka + extra);
}

// 1-byte wire descriptor bijection: 4 x 64 = 256 lossless pairs for n16 in [24, 87].
inline bool xefitq_v4_encode_xftq_byte(XeFitqV4Codebook cb, uint32_t n16, uint8_t& out) noexcept {
    const uint32_t cid = static_cast<uint32_t>(cb);
    if (cid > 3u || n16 < kXeFitqV4MinN16 || n16 > kXeFitqV4InlineMaxN16) return false;
    if (cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16) return false;
    out = static_cast<uint8_t>((cid & 0x3u) | ((n16 - kXeFitqV4MinN16) << 2));
    return true;
}

inline bool xefitq_v4_decode_xftq_byte(uint8_t byte, XeFitqV4Codebook& out_cb, uint32_t& out_n16) noexcept {
    const uint32_t cid = static_cast<uint32_t>(byte & 0x3u);
    const uint32_t n16 = kXeFitqV4MinN16 + static_cast<uint32_t>(byte >> 2);
    if (cid > 3u || n16 > kXeFitqV4InlineMaxN16) return false;
    out_cb = static_cast<XeFitqV4Codebook>(cid);
    out_n16 = n16;
    return !(out_cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16);
}

// Canonical KRQ1 flags packing: hdr[9] bits [23:16] = 1-byte descriptor (or 0xFF sentinel for 88..96).
inline uint32_t kroq_pack_v1_flags(uint32_t low_flags, XeFitqV4Codebook cb, uint32_t n16) noexcept {
    uint8_t desc = static_cast<uint8_t>(kXeFitqV4SentinelN16);
    if (n16 <= kXeFitqV4InlineMaxN16) {
        if (!xefitq_v4_encode_xftq_byte(cb, n16, desc)) {
            desc = static_cast<uint8_t>((static_cast<uint32_t>(cb) & 0x3u) | ((n16 - kXeFitqV4MinN16) << 2));
        }
    }
    return (low_flags & 0xFFFFu) | (static_cast<uint32_t>(desc) << 16);
}

// Legacy XEV4 v4.1 flags packing: bits [25:24]=codebook_id and [23:16]=n16-24 (or 0xFF sentinel for 88..96).
inline uint32_t xefitq_v4_pack_v41_flags(uint32_t low_flags, XeFitqV4Codebook cb, uint32_t n16) noexcept {
    const uint32_t enc = (n16 <= kXeFitqV4InlineMaxN16) ? (n16 - kXeFitqV4MinN16) : kXeFitqV4SentinelN16;
    return (low_flags & 0xFFFFu) | ((enc & 0xFFu) << 16) | ((static_cast<uint32_t>(cb) & 0x3u) << 24);
}

inline bool parse_xefitq_v4_header(std::span<const uint32_t> raw, XeFitqV4Header& out,
                                   std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (raw.size() < kXeFitqV4HeaderWords) return fail("KroQ header truncated (<12 uint32 words)");
    if (raw[0] == kKroqForbiddenMagic4Vex) {
        return fail("KroQ header forbidden magic 0x34564558 ('4VEX'); expected KRQ1 or legacy XEV4");
    }
    if (!is_kroq_linear_magic(raw[0])) {
        return fail("KroQ header bad magic (expected KRQ1 or legacy XEV4)");
    }
    const bool is_krq1 = (raw[0] == kKroqMagicKrq1);
    uint32_t wver = 0u;
    if (is_krq1) {
        if (raw[1] == kKroqWireVer1 || raw[1] == kXeFitqV4WireVer41) wver = kXeFitqV4WireVer41;
        else return fail("KroQ KRQ1 header unsupported wire_ver (expected 1 or 41)");
    } else {
        if (raw[1] == kXeFitqV4WireVer40Raw || raw[1] == kXeFitqV4WireVer40) wver = kXeFitqV4WireVer40;
        else if (raw[1] == kXeFitqV4WireVer41) wver = kXeFitqV4WireVer41;
        else return fail("KroQ/XEV4 header unsupported wire_ver (expected 4, 40, or 41)");
    }

    const uint32_t n_out = raw[2], k_in = raw[3], n_pad = raw[4], k_pad = raw[5];
    const uint32_t state_bits = raw[6], ka = raw[7], frac = raw[8], flags = raw[9];
    const uint32_t words_per_tile = raw[10], n_tiles = raw[11];

    if (n_out == 0u || k_in == 0u || n_pad < n_out || k_pad < k_in) return fail("KroQ invalid matrix dims");
    if ((n_pad % 16u) != 0u || (k_pad % 256u) != 0u) return fail("KroQ unaligned n_pad (%16) or k_pad (%256)");
    if (state_bits != 16u && state_bits != 18u) return fail("KroQ state_bits must be 16 or 18");
    const uint64_t expect_tiles = (static_cast<uint64_t>(n_pad) * k_pad) / static_cast<uint64_t>(kXeFitqV4TileLen);
    if (expect_tiles != static_cast<uint64_t>(n_tiles)) return fail("KroQ n_tiles mismatch");

    uint32_t n16 = 0u, p_extra = 0u;
    XeFitqV4Codebook cb = (state_bits == 18u) ? XeFitqV4Codebook::XeTrellisV4B18 : XeFitqV4Codebook::XeTrellisV4B16;
    if (wver == kXeFitqV4WireVer40) {
        if ((frac != 0u && frac != 1u) || ka < 2u || ka > 5u || (ka == 5u && frac != 0u)) {
            return fail("KroQ/XEV4 v4.0 bitrate out of range (2.0..5.0 in 0.5 steps)");
        }
        p_extra = frac ? 8u : 0u;
        n16 = ka * 16u + p_extra;
        if (words_per_tile != n16) return fail("KroQ/XEV4 v4.0 words_per_tile mismatch");
        if ((flags >> 16) != 0u) return fail("KroQ/XEV4 v4.0 non-zero reserved upper flag bits");
    } else {
        if (frac > 15u) return fail("KroQ p_extra out of range (0..15)");
        n16 = ka * 16u + frac;
        if (!xefitq_v4_valid_n16_v41(n16)) return fail("KroQ n16 out of range [24, 96]");
        if (words_per_tile != n16) return fail("KroQ words_per_tile != n16");
        if ((flags >> 26) != 0u) return fail("KroQ reserved flag bits [31:26] non-zero");

        const uint32_t byte16 = (flags >> 16) & 0xFFu;
        const uint32_t hi2 = (flags >> 24) & 0x3u;
        const uint32_t expect_enc = (n16 <= kXeFitqV4InlineMaxN16) ? (n16 - kXeFitqV4MinN16) : kXeFitqV4SentinelN16;

        if (hi2 == 0u) {
            if (n16 <= kXeFitqV4InlineMaxN16) {
                XeFitqV4Codebook desc_cb{};
                uint32_t desc_n16 = 0u;
                if (xefitq_v4_decode_xftq_byte(static_cast<uint8_t>(byte16), desc_cb, desc_n16) && desc_n16 == n16) {
                    cb = desc_cb;
                } else if (!is_krq1 && byte16 == expect_enc) {
                    cb = XeFitqV4Codebook::Exl3_3InstLegacy;
                } else {
                    return fail("KroQ hdr[9] bits [23:16] wire descriptor/n16 mismatch");
                }
            } else {
                if (byte16 != kXeFitqV4SentinelN16) {
                    return fail("KroQ hdr[9] bits [23:16] expected 0xFF sentinel for extended n16");
                }
                cb = (state_bits == 18u) ? XeFitqV4Codebook::XeTrellisV4B18 : XeFitqV4Codebook::XeTrellisV4B16;
            }
        } else {
            if (is_krq1 && raw[1] == kKroqWireVer1) {
                return fail("KroQ KRQ1 wire_ver=1 reserved flag bits [31:24] non-zero");
            }
            if (byte16 != expect_enc) return fail("KroQ hdr[9] bits [23:16] n16/sentinel mismatch");
            cb = static_cast<XeFitqV4Codebook>(hi2);
        }

        if (cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16) {
            return fail("KroQ codebook_id=3 (Pair) forbidden for bpw > 2.25");
        }
        if (cb == XeFitqV4Codebook::XeTrellisV4B18 && state_bits != 18u) {
            return fail("KroQ codebook_id=2 requires state_bits=18");
        }
        p_extra = frac;
    }
    if (state_bits == 18u && n16 < kXeFitqV4B18MinN16) {
        return fail("KroQ state_bits=18 requires bpw >= 3.0");
    }

    out.magic = raw[0];
    out.wire_ver_raw = raw[1];
    out.wire_ver_u32 = wver;
    out.n_out = n_out;
    out.k_in = k_in;
    out.n_pad = n_pad;
    out.k_pad = k_pad;
    out.state_bits = state_bits;
    out.ka = ka;
    out.frac = frac;
    out.flags = flags;
    out.words_per_tile = words_per_tile;
    out.n_tiles = n_tiles;
    out.n16 = n16;
    out.p_extra = p_extra;
    out.mask16 = xefitq_v4_bresenham_mask16(p_extra);
    out.codebook = cb;
    return true;
}

inline std::array<uint32_t, kXeFitqV4HeaderWords> make_kroq_v1_header_words(const XeFitqV4Header& h) noexcept {
    const uint32_t raw_ver = (h.wire_ver_raw == kKroqWireVer1 || h.wire_ver_raw == kXeFitqV4WireVer41)
                           ? h.wire_ver_raw : kKroqWireVer1;
    const uint32_t flags = kroq_pack_v1_flags(h.flags, h.codebook, h.n16);
    return {kKroqMagicKrq1, raw_ver, h.n_out, h.k_in, h.n_pad, h.k_pad,
            h.state_bits, h.n16 >> 4, h.n16 & 15u, flags, h.n16,
            static_cast<uint32_t>((static_cast<uint64_t>(h.n_pad) * h.k_pad) / kXeFitqV4TileLen)};
}

inline std::array<uint32_t, kXeFitqV4HeaderWords> make_xefitq_v4_header_words(const XeFitqV4Header& h) noexcept {
    if (h.magic == kKroqMagicKrq1) return make_kroq_v1_header_words(h);
    const uint32_t raw_ver = (h.wire_ver_raw != 0u) ? h.wire_ver_raw
                           : (h.wire_ver_u32 == kXeFitqV4WireVer41 ? kXeFitqV4WireVer41 : kXeFitqV4WireVer40Raw);
    const uint32_t flags = (raw_ver == kXeFitqV4WireVer41)
                         ? xefitq_v4_pack_v41_flags(h.flags, h.codebook, h.n16)
                         : (h.flags & 0xFFFFu);
    const uint32_t frac = (raw_ver == kXeFitqV4WireVer41) ? (h.n16 & 15u) : ((h.n16 & 15u) == 8u ? 1u : 0u);
    return {kXeFitqV4MagicXev4, raw_ver, h.n_out, h.k_in, h.n_pad, h.k_pad,
            h.state_bits, h.n16 >> 4, frac, flags, h.n16,
            static_cast<uint32_t>((static_cast<uint64_t>(h.n_pad) * h.k_pad) / kXeFitqV4TileLen)};
}

// Pure-integer IEEE-754 binary16 RNE arithmetic (0-ULP parity across compilers/flags).
namespace xefitq_detail {
inline float u32_as_f32(uint32_t u) noexcept { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f32_as_u32(float f) noexcept { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline int msb64(uint64_t x) noexcept {
    int r = 0;
    if (x & 0xFFFFFFFF00000000ULL) { x >>= 32; r += 32; }
    if (x & 0x00000000FFFF0000ULL) { x >>= 16; r += 16; }
    if (x & 0x000000000000FF00ULL) { x >>= 8;  r += 8;  }
    if (x & 0x00000000000000F0ULL) { x >>= 4;  r += 4;  }
    if (x & 0x000000000000000CULL) { x >>= 2;  r += 2;  }
    if (x & 0x0000000000000002ULL) { r += 1; }
    return r;
}

inline uint16_t pack_fp16_rne(uint16_t sign, uint64_t mag, int exp2) noexcept {
    if (mag == 0ULL) return sign;
    const int msb = msb64(mag);
    int unb = exp2 + msb;
    if (unb > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unb < -25) return sign;
    const int target_lsb = (unb >= -14) ? (unb - 10) : -24;
    const int sh = target_lsb - exp2;
    uint64_t q = 0;
    if (sh <= 0) q = mag << (-sh);
    else if (sh >= 64) return sign;
    else {
        const uint64_t rem = mag & ((1ULL << sh) - 1ULL);
        const uint64_t half = 1ULL << (sh - 1);
        q = mag >> sh;
        if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) ++q;
    }
    if (unb < -14) return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
    if (q >= 0x0800ULL) {
        q >>= 1;
        if (++unb > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(unb + 15) << 10) | static_cast<uint16_t>(q & 0x03FFu));
}
} // namespace xefitq_detail

inline float xefitq_v4_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    uint32_t frac = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) u = sign;
        else {
            int e = -14;
            while ((frac & 0x0400u) == 0u) { frac <<= 1; --e; }
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | ((frac & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (frac << 13) | (frac ? 0x00400000u : 0u);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return xefitq_detail::u32_as_f32(u);
}

inline uint16_t xefitq_v4_f32_to_fp16_rne(float f) noexcept {
    const uint32_t u = xefitq_detail::f32_as_u32(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu);
    const uint32_t frac = u & 0x007FFFFFu;
    if (exp == 255) return static_cast<uint16_t>(sign | (frac ? 0x7E00u : 0x7C00u));
    if (exp == 0) return sign;
    int32_t he = exp - 112;
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (he <= 0) {
        const int sh = 1 - he;
        if (sh > 11) return sign;
        const uint32_t mant = frac | 0x00800000u;
        const uint32_t tsh = static_cast<uint32_t>(13 + sh);
        uint32_t q = mant >> tsh;
        const uint32_t rem = mant & ((1u << tsh) - 1u), half = 1u << (tsh - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t q = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        if (++q == 0x0400u) { q = 0u; if (++he >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | q);
}

inline uint16_t xefitq_v4_fp16_mul_rne(uint16_t a, uint16_t b) noexcept {
    const uint16_t sa = a & 0x8000u, ea = (a >> 10) & 0x1Fu, fa = a & 0x03FFu;
    const uint16_t sb = b & 0x8000u, eb = (b >> 10) & 0x1Fu, fb = b & 0x03FFu;
    const uint16_t sign = sa ^ sb;
    const bool a_nan = ea == 31u && fa != 0u, b_nan = eb == 31u && fb != 0u;
    const bool a_inf = ea == 31u && fa == 0u, b_inf = eb == 31u && fb == 0u;
    const bool a_z   = ea == 0u  && fa == 0u, b_z   = eb == 0u  && fb == 0u;
    if (a_nan || b_nan || (a_inf && b_z) || (b_inf && a_z)) return 0x7E00u;
    if (a_inf || b_inf) return static_cast<uint16_t>(sign | 0x7C00u);
    if (a_z || b_z) return sign;
    const uint64_t ma = ea ? (fa | 0x0400u) : fa, mb = eb ? (fb | 0x0400u) : fb;
    const int exp_a = ea ? (static_cast<int>(ea) - 25) : -24;
    const int exp_b = eb ? (static_cast<int>(eb) - 25) : -24;
    return xefitq_detail::pack_fp16_rne(sign, ma * mb, exp_a + exp_b);
}

inline uint16_t xefitq_v4_fp16_fma_rne(uint16_t a, uint16_t b, uint16_t c) noexcept {
    const uint16_t sa = a & 0x8000u, ea = (a >> 10) & 0x1Fu, fa = a & 0x03FFu;
    const uint16_t sb = b & 0x8000u, eb = (b >> 10) & 0x1Fu, fb = b & 0x03FFu;
    const uint16_t sc = c & 0x8000u, ec = (c >> 10) & 0x1Fu, fc = c & 0x03FFu;
    const uint16_t sp = sa ^ sb;
    const bool a_nan = ea == 31u && fa != 0u, b_nan = eb == 31u && fb != 0u, c_nan = ec == 31u && fc != 0u;
    const bool a_inf = ea == 31u && fa == 0u, b_inf = eb == 31u && fb == 0u, c_inf = ec == 31u && fc == 0u;
    const bool a_z = ea == 0u && fa == 0u, b_z = eb == 0u && fb == 0u, c_z = ec == 0u && fc == 0u;
    if (a_nan || b_nan || c_nan || (a_inf && b_z) || (b_inf && a_z)) return 0x7E00u;
    if (a_inf || b_inf) return (c_inf && sc != sp) ? 0x7E00u : static_cast<uint16_t>(sp | 0x7C00u);
    if (c_inf) return static_cast<uint16_t>(sc | 0x7C00u);
    if ((a_z || b_z) && c_z) return (sp == sc) ? sp : 0x0000u;
    if (a_z || b_z) return c;
    const uint64_t ma = ea ? (fa | 0x0400u) : fa, mb = eb ? (fb | 0x0400u) : fb;
    const uint64_t pm = ma * mb;
    const int pe = (ea ? (static_cast<int>(ea) - 25) : -24) + (eb ? (static_cast<int>(eb) - 25) : -24);
    if (c_z) return xefitq_detail::pack_fp16_rne(sp, pm, pe);
    const uint64_t cm = ec ? (fc | 0x0400u) : fc;
    const int ce = ec ? (static_cast<int>(ec) - 25) : -24;
    const int p_msb = xefitq_detail::msb64(pm), c_msb = xefitq_detail::msb64(cm);
    const int p_unb = pe + p_msb, c_unb = ce + c_msb;
    const uint64_t pn = pm << (61 - p_msb), cn = cm << (61 - c_msb);
    const bool p_hi = (p_unb > c_unb) || (p_unb == c_unb && pn >= cn);
    const uint16_t hi_s = p_hi ? sp : sc, lo_s = p_hi ? sc : sp;
    const uint64_t hi_m = p_hi ? pn : cn, lo_m = p_hi ? cn : pn;
    const int hi_unb = p_hi ? p_unb : c_unb, diff = hi_unb - (p_hi ? c_unb : p_unb);
    uint64_t lo_al = 1ULL;
    if (diff == 0) lo_al = lo_m;
    else if (diff < 64) lo_al = (lo_m >> diff) | ((lo_m & ((1ULL << diff) - 1ULL)) ? 1ULL : 0ULL);
    if (hi_s == lo_s) return xefitq_detail::pack_fp16_rne(hi_s, hi_m + lo_al, hi_unb - 61);
    const uint64_t mag = hi_m - lo_al;
    return mag == 0ULL ? 0x0000u : xefitq_detail::pack_fp16_rne(hi_s, mag, hi_unb - 61);
}

// Codebook evaluation (0-ULP parity with SPEC_v4 §5–§6).
inline uint32_t xefitq_v4_bsum(uint32_t state, int state_bits) noexcept {
    const uint32_t p = (state & ((1u << state_bits) - 1u)) * kXeFitqV4Mul1Mult;
    return (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
}

inline uint16_t xefitq_v4_eval_3inst_f16bits(uint32_t state, int state_bits) noexcept {
    const uint16_t b = static_cast<uint16_t>(kXeFitqV4BsumBiasBits + xefitq_v4_bsum(state, state_bits));
    return xefitq_v4_fp16_fma_rne(b, kXeFitqV4CHBits, kXeFitqV4DHBits);
}

inline uint16_t xefitq_v4_eval_cubic02_f16bits(uint32_t state, int state_bits) noexcept {
    const uint16_t t = xefitq_v4_eval_3inst_f16bits(state, state_bits);
    const uint16_t t2 = xefitq_v4_fp16_mul_rne(t, t);
    const uint16_t inner = xefitq_v4_fp16_fma_rne(kXeFitqV4CubicC1Bits, t2, kXeFitqV4CubicC0Bits);
    return xefitq_v4_fp16_mul_rne(t, inner);
}

inline uint16_t xefitq_v4_bsum_to_3600_f16bits(uint32_t bsum) noexcept {
    const uint16_t b = static_cast<uint16_t>(kXeFitqV4BsumBiasBits + bsum);
    const uint16_t t = xefitq_v4_fp16_fma_rne(b, kXeFitqV4CHBits, kXeFitqV4DHBits);
    const uint16_t t2 = xefitq_v4_fp16_mul_rne(t, t);
    const uint16_t poly = xefitq_v4_fp16_fma_rne(kXeFitqV4C1_3600Bits, t2, kXeFitqV4C0_3600Bits);
    return xefitq_v4_fp16_fma_rne(t, poly, kXeFitqV4Bias3600Bits);
}

inline int8_t xefitq_v4_eval_3600_i8(uint32_t state, int state_bits) noexcept {
    return static_cast<int8_t>(static_cast<uint8_t>(xefitq_v4_bsum_to_3600_f16bits(xefitq_v4_bsum(state, state_bits)) & 0xFFu));
}

// MSB-first circular trellis ring pack / unpack for any n16 in [24, 96].
inline uint32_t xefitq_v4_extract_state_at_n16(std::span<const uint16_t> pw, uint32_t n16,
                                               int state_bits, int t) noexcept {
    const int total_bits = static_cast<int>(16u * n16);
    int start_bit = xefitq_v4_end_bit_at_n16(n16, t) - state_bits;
    if (start_bit < 0) start_bit += total_bits;
    uint32_t cur = 0u;
    for (int i = 0; i < state_bits; ++i) {
        int bp = start_bit + i;
        if (bp >= total_bits) bp -= total_bits;
        cur = (cur << 1) | ((static_cast<uint32_t>(pw[static_cast<size_t>(bp >> 4)]) >> (15 - (bp & 15))) & 1u);
    }
    return cur & ((1u << state_bits) - 1u);
}

inline bool xefitq_v4_pack_tile_n16(std::span<const uint32_t> states_in, uint32_t n16,
                                    std::span<uint16_t> packed_out) noexcept {
    if (!xefitq_v4_valid_n16_v41(n16) || states_in.size() < static_cast<size_t>(kXeFitqV4TileLen) ||
        packed_out.size() < n16) return false;
    std::fill(packed_out.begin(), packed_out.begin() + static_cast<ptrdiff_t>(n16), static_cast<uint16_t>(0u));
    int bit_pos = 0;
    for (int t = 0; t < kXeFitqV4TileLen; ++t) {
        const int kt = xefitq_v4_step_bits_n16(n16, t);
        const uint32_t u = states_in[static_cast<size_t>(t)] & ((1u << kt) - 1u);
        for (int b = kt - 1; b >= 0; --b) {
            if (((u >> b) & 1u) != 0u) {
                packed_out[static_cast<size_t>(bit_pos >> 4)] = static_cast<uint16_t>(
                    packed_out[static_cast<size_t>(bit_pos >> 4)] | (1u << (15 - (bit_pos & 15))));
            }
            ++bit_pos;
        }
    }
    return true;
}

inline bool xefitq_v4_unpack_tile_n16(std::span<const uint16_t> pw, int state_bits, uint32_t n16,
                                      bool use_3inst, std::span<uint32_t> out_states,
                                      std::span<uint16_t> out_f16, std::span<float> out_f32,
                                      std::span<int8_t> out_i8) noexcept {
    if (!xefitq_v4_valid_n16_v41(n16) || (state_bits != 16 && state_bits != 18) || pw.size() < n16) return false;
    for (int t = 0; t < kXeFitqV4TileLen; ++t) {
        const uint32_t s = xefitq_v4_extract_state_at_n16(pw, n16, state_bits, t);
        if (out_states.size() >= static_cast<size_t>(kXeFitqV4TileLen)) out_states[static_cast<size_t>(t)] = s;
        if (out_f16.size() >= static_cast<size_t>(kXeFitqV4TileLen) ||
            out_f32.size() >= static_cast<size_t>(kXeFitqV4TileLen)) {
            const uint16_t h = use_3inst ? xefitq_v4_eval_3inst_f16bits(s, state_bits)
                                         : xefitq_v4_eval_cubic02_f16bits(s, state_bits);
            if (out_f16.size() >= static_cast<size_t>(kXeFitqV4TileLen)) out_f16[static_cast<size_t>(t)] = h;
            if (out_f32.size() >= static_cast<size_t>(kXeFitqV4TileLen)) out_f32[static_cast<size_t>(t)] = xefitq_v4_fp16_to_f32(h);
        }
        if (out_i8.size() >= static_cast<size_t>(kXeFitqV4TileLen)) {
            out_i8[static_cast<size_t>(t)] = xefitq_v4_eval_3600_i8(s, state_bits);
        }
    }
    return true;
}

// Orthonormal Walsh-Hadamard (H_16 / H_128), suh scaling, and 0x4B400000 A8 quantization.
inline void xefitq_v4_fwht_inplace_f32(std::span<float> x, int block_dim) noexcept {
    if (block_dim != 16 && block_dim != 128) return;
    const float scale = (block_dim == 16) ? kXeFitqV4InvSqrt16 : kXeFitqV4InvSqrt128;
    for (size_t off = 0; off + static_cast<size_t>(block_dim) <= x.size(); off += static_cast<size_t>(block_dim)) {
        for (int len = 1; len < block_dim; len <<= 1) {
            const int step = len << 1;
            for (int i = 0; i < block_dim; i += step) {
                for (int j = 0; j < len; ++j) {
                    const float u = x[off + static_cast<size_t>(i + j)];
                    const float v = x[off + static_cast<size_t>(i + j + len)];
                    x[off + static_cast<size_t>(i + j)] = u + v;
                    x[off + static_cast<size_t>(i + j + len)] = u - v;
                }
            }
        }
        for (int i = 0; i < block_dim; ++i) x[off + static_cast<size_t>(i)] *= scale;
    }
}

inline void xefitq_v4_apply_suh_bit1_f32(std::span<float> x, std::span<const uint8_t> suh_bits) noexcept {
    for (size_t k = 0; k < x.size() && (k >> 3) < suh_bits.size(); ++k) {
        if (((suh_bits[k >> 3] >> (k & 7u)) & 1u) != 0u) x[k] = -x[k];
    }
}

inline void xefitq_v4_quantize_a8_row_f32(std::span<const float> x, std::span<int8_t> out_a8, float& out_scale) noexcept {
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const float sc = std::max(amax / 127.0f, 1e-8f);
    const float inv_sc = 1.0f / sc;
    const size_t n = std::min(x.size(), out_a8.size());
    for (size_t k = 0; k < n; ++k) {
        const float scaled = std::clamp(x[k] * inv_sc, -127.0f, 127.0f);
        const uint32_t bits = xefitq_detail::f32_as_u32(scaled + kXeFitqV4Fp32MagicBias);
        const int32_t s = std::clamp(static_cast<int32_t>(bits) - static_cast<int32_t>(0x4B400000u), -127, 127);
        out_a8[k] = static_cast<int8_t>(s);
    }
    out_scale = sc;
}

// Canonical EXL3/KroQ 16x16 tensor-core tile permutation:
// Maps trellis step idx = t*8 + j (t in 0..31, j in 0..7) to flat row-major offset r*16 + c
// inside the [16, 16] (k_local, n_local) tile, matching kroq_export_safetensors.py:_tensor_core_perm().
inline constexpr std::array<uint16_t, kXeFitqV4TileLen> xefitq_v4_tensor_core_perm_a() noexcept {
    std::array<uint16_t, kXeFitqV4TileLen> perm{};
    for (uint16_t t = 0u; t < 32u; ++t) {
        const uint16_t r0 = static_cast<uint16_t>((t & 3u) * 2u);
        const uint16_t r1 = static_cast<uint16_t>(r0 + 1u);
        const uint16_t r2 = static_cast<uint16_t>(r0 + 8u);
        const uint16_t r3 = static_cast<uint16_t>(r0 + 9u);
        const uint16_t c0 = static_cast<uint16_t>(t >> 2);
        const uint16_t c1 = static_cast<uint16_t>(c0 + 8u);
        const size_t base = static_cast<size_t>(t) * 8u;
        perm[base + 0u] = static_cast<uint16_t>(r0 * 16u + c0);
        perm[base + 1u] = static_cast<uint16_t>(r1 * 16u + c0);
        perm[base + 2u] = static_cast<uint16_t>(r2 * 16u + c0);
        perm[base + 3u] = static_cast<uint16_t>(r3 * 16u + c0);
        perm[base + 4u] = static_cast<uint16_t>(r0 * 16u + c1);
        perm[base + 5u] = static_cast<uint16_t>(r1 * 16u + c1);
        perm[base + 6u] = static_cast<uint16_t>(r2 * 16u + c1);
        perm[base + 7u] = static_cast<uint16_t>(r3 * 16u + c1);
    }
    return perm;
}

inline bool xefitq_v4_decode_linear_matvec_f32(
    std::span<const uint16_t> packed_w, size_t n_pad, size_t k_pad, int state_bits, uint32_t n16,
    std::span<const float> x_in, std::span<float> work_x,
    std::span<const uint8_t> suh_bits, std::span<const uint16_t> suh_f16,
    XeFitqV4HMode h_in, XeFitqV4HMode h_out,
    std::span<const uint16_t> svh_f16, std::span<const float> s_row_f32,
    size_t n_out, float g_scale, bool use_3600_i8, std::span<float> y_out) noexcept {
    if (!xefitq_v4_valid_n16_v41(n16) || (n_pad % 16u) != 0u || (k_pad % 16u) != 0u ||
        x_in.size() < k_pad || work_x.size() < k_pad || y_out.size() < n_pad) return false;
    const size_t tiles_k = k_pad / 16u;
    const size_t tiles_n = n_pad / 16u;
    if (packed_w.size() < tiles_k * tiles_n * n16) return false;
    std::copy_n(x_in.begin(), k_pad, work_x.begin());
    if (!suh_bits.empty()) xefitq_v4_apply_suh_bit1_f32(work_x.subspan(0, k_pad), suh_bits);
    else if (!suh_f16.empty()) {
        for (size_t k = 0; k < k_pad && k < suh_f16.size(); ++k) work_x[k] *= xefitq_v4_fp16_to_f32(suh_f16[k]);
    }
    if (h_in != XeFitqV4HMode::Identity) xefitq_v4_fwht_inplace_f32(work_x.subspan(0, k_pad), h_in == XeFitqV4HMode::H128 ? 128 : 16);
    std::fill_n(y_out.begin(), n_pad, 0.0f);
    static constexpr auto kPermA = xefitq_v4_tensor_core_perm_a();
    std::array<float, kXeFitqV4TileLen> tf32{};
    std::array<int8_t, kXeFitqV4TileLen> ti8{};
    for (size_t tk = 0; tk < tiles_k; ++tk) {
        const size_t k0 = tk * 16u;
        for (size_t tn = 0; tn < tiles_n; ++tn) {
            const size_t n0 = tn * 16u;
            const auto tile = packed_w.subspan((tk * tiles_n + tn) * n16, n16);
            if (use_3600_i8) {
                if (!xefitq_v4_unpack_tile_n16(tile, state_bits, n16, false, {}, {}, {}, ti8)) return false;
                for (int idx = 0; idx < kXeFitqV4TileLen; ++idx) {
                    const uint16_t p = kPermA[static_cast<size_t>(idx)];
                    const size_t rk = static_cast<size_t>(p >> 4);
                    const size_t cn = static_cast<size_t>(p & 15u);
                    y_out[n0 + cn] += static_cast<float>(ti8[static_cast<size_t>(idx)]) * kXeFitqV4Scale3600 * work_x[k0 + rk];
                }
            } else {
                if (!xefitq_v4_unpack_tile_n16(tile, state_bits, n16, false, {}, {}, tf32, {})) return false;
                for (int idx = 0; idx < kXeFitqV4TileLen; ++idx) {
                    const uint16_t p = kPermA[static_cast<size_t>(idx)];
                    const size_t rk = static_cast<size_t>(p >> 4);
                    const size_t cn = static_cast<size_t>(p & 15u);
                    y_out[n0 + cn] += tf32[static_cast<size_t>(idx)] * work_x[k0 + rk];
                }
            }
        }
    }
    if (h_out != XeFitqV4HMode::Identity) xefitq_v4_fwht_inplace_f32(y_out.subspan(0, n_pad), h_out == XeFitqV4HMode::H128 ? 128 : 16);
    for (size_t n = 0; n < n_pad; ++n) {
        float y = y_out[n];
        if (n < svh_f16.size()) y *= xefitq_v4_fp16_to_f32(svh_f16[n]);
        if (n < n_out && n < s_row_f32.size()) y *= s_row_f32[n];
        y_out[n] = y * g_scale;
    }
    return true;
}

} // namespace xe2
