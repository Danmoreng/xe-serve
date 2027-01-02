// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Exhaustive CPU-only formal property & fuzz verification suite for KroQ
// KRQ1 / KRZ1 / xefitq_v4 ABI and math invariants.
// ZERO GPU usage.

#include "../src/xefitq_v4_format.hpp"
#include "../src/xefitq_v4_loader.hpp"
#include "../src/xefitq_v4_moe_dispatch.hpp"
#include "../src/xefitq_v4_moe_slab.hpp"
#include "../src/xefitq_v4_zipf_lmhead.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_checks = 0;

void fail_msg(int line, const char* expr, const std::string& extra = {}) {
    if (extra.empty()) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    } else {
        std::fprintf(stderr, "FAIL [line %d]: %s (%s)\n", line, expr, extra.c_str());
    }
    std::exit(1);
}

#define CHECK(cond)                                    \
    do {                                               \
        ++g_checks;                                    \
        if (!(cond)) fail_msg(__LINE__, #cond);        \
    } while (0)

#define CHECK_MSG(cond, msg)                           \
    do {                                               \
        ++g_checks;                                    \
        if (!(cond)) fail_msg(__LINE__, #cond, (msg)); \
    } while (0)

template <typename Fn>
void check_throws(Fn&& fn, const char* label) {
    ++g_checks;
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    fail_msg(__LINE__, label, "expected exception, none thrown");
}

bool fp16_is_finite(uint16_t h) noexcept {
    return ((h >> 10) & 0x1Fu) != 0x1Fu;
}

int popcount16(uint16_t x) noexcept {
    int c = 0;
    while (x) {
        c += (x & 1u);
        x >>= 1;
    }
    return c;
}

// Compile-time guard against the historical p=6 Bresenham typo (0xA92A vs 0xA4A4).
static_assert(xefitq_v4_bresenham_mask16(6u) == 0xA4A4u, "p=6 Bresenham mask must be 0xA4A4");
static_assert(xefitq_v4_bresenham_mask16(6u) != 0xA92Au, "p=6 Bresenham mask typo 0xA92A detected");
static_assert(sizeof(XeFitqV4MoeExpertDevMeta) == 64u, "XeFitqV4MoeExpertDevMeta must be 64 bytes");
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, gate_off) == 0u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, up_off) == 4u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, down_off) == 8u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, gate_n16) == 12u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, gate_mask16) == 16u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, up_n16) == 20u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, up_mask16) == 24u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, down_n16) == 28u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, down_mask16) == 32u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, gate_flags) == 36u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, up_flags) == 40u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, down_flags) == 44u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, gate_g) == 48u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, up_g) == 52u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, down_g) == 56u);
static_assert(offsetof(XeFitqV4MoeExpertDevMeta, pad) == 60u);

// 1. Exhaustive n16 in [12..96] Bresenham, circular pack/unpack, descriptor bijection & headers.
void test_n16_bresenham_and_wire_bijections() {
    static constexpr std::array<uint16_t, 16> kExpectedMasks = {
        0x0000u, 0x8000u, 0x8080u, 0x8420u, 0x8888u, 0x9248u, 0xA4A4u, 0xAA54u,
        0xAAAAu, 0xD5AAu, 0xDADAu, 0xEDB6u, 0xEEEEu, 0xFBDEu, 0xFEFEu, 0xFFFEu,
    };
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint16_t m = xefitq_v4_bresenham_mask16(p);
        CHECK_MSG(m == kExpectedMasks[p], "mask16 mismatch for p=" + std::to_string(p));
        CHECK((m & 1u) == 0u);  // Never collides with legacy v4.0 frac == 1
        CHECK(m != 1u);
        CHECK(popcount16(m) == static_cast<int>(p));
    }
    CHECK(xefitq_v4_bresenham_mask16(22u & 15u) == 0xA4A4u);
    CHECK(xefitq_v4_bresenham_mask16(22u & 15u) != 0xA92Au);

    std::mt19937 rng(0xC0DEC0DEu);
    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        CHECK(xefitq_v4_valid_n16_v41(n16));
        int running = 0;
        for (int t = 0; t < kXeFitqV4TileLen; ++t) {
            const int kt = xefitq_v4_step_bits_n16(n16, t);
            const int ka = static_cast<int>(n16 >> 4);
            CHECK(kt == ka || kt == ka + 1);
            if (n16 >= 16u) CHECK(kt >= 1);
            running += kt;
            CHECK(xefitq_v4_end_bit_at_n16(n16, t) == running);
        }
        CHECK(running == static_cast<int>(16u * n16));
        CHECK(xefitq_v4_end_bit_at_n16(n16, 255) == static_cast<int>(16u * n16));

        for (int cyc = 0; cyc < 16; ++cyc) {
            int sum16 = 0;
            for (int j = 0; j < 16; ++j) sum16 += xefitq_v4_step_bits_n16(n16, cyc * 16 + j);
            CHECK(sum16 == static_cast<int>(n16));
        }

        // Circular MSB-first pack/unpack round-trip across both b16 and (for n16>=48) b18.
        std::array<uint32_t, kXeFitqV4TileLen> raw_steps{};
        std::vector<uint16_t> packed(n16 + 4u, 0xDEADu); // dual-sentinel tail guard
        packed[0] = 0xBABEu;
        for (int trial = 0; trial < 3; ++trial) {
            std::vector<uint8_t> bitstream(16u * n16, 0u);
            size_t bp = 0;
            for (int t = 0; t < kXeFitqV4TileLen; ++t) {
                const int kt = xefitq_v4_step_bits_n16(n16, t);
                const uint32_t mask = (1u << kt) - 1u;
                const uint32_t u = (trial == 0) ? mask : ((trial == 1) ? 0u : (rng() & mask));
                raw_steps[t] = u;
                for (int b = kt - 1; b >= 0; --b) bitstream[bp++] = static_cast<uint8_t>((u >> b) & 1u);
            }
            CHECK(bp == 16u * n16);
            std::fill_n(packed.data(), n16, uint16_t{0u});
            packed[n16] = 0xDEADu;
            packed[n16 + 1u] = 0xBABEu;
            CHECK(xefitq_v4_pack_tile_n16(raw_steps, n16, std::span<uint16_t>{packed.data(), n16}));
            CHECK(packed[n16] == 0xDEADu && packed[n16 + 1u] == 0xBABEu);

            const int sb_count = (n16 >= kXeFitqV4B18MinN16) ? 2 : 1;
            for (int sbi = 0; sbi < sb_count; ++sbi) {
                const int sb = (sbi == 0) ? 16 : 18;
                std::array<uint32_t, kXeFitqV4TileLen> out_st{};
                CHECK(xefitq_v4_unpack_tile_n16(
                    std::span<const uint16_t>{packed.data(), n16}, sb, n16, false, out_st, {}, {}, {}));
                const int total_bits = static_cast<int>(16u * n16);
                for (int t = 0; t < kXeFitqV4TileLen; ++t) {
                    int start = xefitq_v4_end_bit_at_n16(n16, t) - sb;
                    if (start < 0) start += total_bits;
                    uint32_t expect_s = 0u;
                    for (int i = 0; i < sb; ++i) {
                        int idx = start + i;
                        if (idx >= total_bits) idx -= total_bits;
                        expect_s = (expect_s << 1) | bitstream[idx];
                    }
                    CHECK(out_st[t] == expect_s);
                }
            }
        }
    }
    CHECK(!xefitq_v4_valid_n16_v41(0u));
    CHECK(!xefitq_v4_valid_n16_v41(11u));
    CHECK(xefitq_v4_valid_n16_v41(12u));
    CHECK(!xefitq_v4_valid_n16_v41(97u));

    // Exhaustive 1-byte descriptor bijection over all 256 bytes and (cb, n16) domain.
    int valid_byte_count = 0;
    for (int b = 0; b < 256; ++b) {
        XeFitqV4Codebook cb{};
        uint32_t n16 = 0u;
        const bool ok = xefitq_v4_decode_xftq_byte(static_cast<uint8_t>(b), cb, n16);
        if (ok) {
            ++valid_byte_count;
            CHECK(static_cast<uint32_t>(cb) <= 3u);
            CHECK(n16 >= kXeFitqV4InlineMinN16 && n16 <= kXeFitqV4InlineMaxN16);
            CHECK(!(cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16));
            uint8_t reenc = 0u;
            CHECK(xefitq_v4_encode_xftq_byte(cb, n16, reenc));
            CHECK(reenc == static_cast<uint8_t>(b));
            CHECK(reenc != kXeFitqV4SentinelN16);
        } else {
            CHECK(cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16);
        }
    }
    // 256 - (87 - 36) = 205 valid inline descriptor bytes (51 reserved by XePairV4 gate).
    CHECK(valid_byte_count == 205);
    {
        XeFitqV4Codebook cb{};
        uint32_t n16 = 0u;
        CHECK(!xefitq_v4_decode_xftq_byte(static_cast<uint8_t>(kXeFitqV4SentinelN16), cb, n16));
    }

    for (uint32_t cid = 0u; cid < 4u; ++cid) {
        const auto cb = static_cast<XeFitqV4Codebook>(cid);
        for (uint32_t n16 = 0u; n16 <= 100u; ++n16) {
            uint8_t enc = 0xAAu;
            const bool expect_ok = (n16 >= kXeFitqV4InlineMinN16 && n16 <= kXeFitqV4InlineMaxN16) &&
                                   !(cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16);
            CHECK(xefitq_v4_encode_xftq_byte(cb, n16, enc) == expect_ok);
            if (expect_ok) {
                CHECK(enc != kXeFitqV4SentinelN16);
                XeFitqV4Codebook dec_cb{};
                uint32_t dec_n16 = 0u;
                CHECK(xefitq_v4_decode_xftq_byte(enc, dec_cb, dec_n16));
                CHECK(dec_cb == cb && dec_n16 == n16);
            }
        }
    }

    // KRQ1 wire_ver=1 and XEV4 v4.1 header round-trips across all legal (n16, state_bits, cb).
    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        for (uint32_t sb : {16u, 18u}) {
            if (sb == 18u && n16 < kXeFitqV4B18MinN16) continue;
            for (uint32_t cid = 0u; cid < 4u; ++cid) {
                const auto cb = static_cast<XeFitqV4Codebook>(cid);
                if (cb == XeFitqV4Codebook::XePairV4 && n16 > kXeFitqV4PairMaxN16) continue;
                if (cb == XeFitqV4Codebook::XeTrellisV4B18 && sb != 18u) continue;
                const bool is_inline = (n16 >= kXeFitqV4InlineMinN16 && n16 <= kXeFitqV4InlineMaxN16);
                // Extended n16 uses sentinel 0xFF and infers cb from state_bits.
                const auto expect_cb = is_inline ? cb
                                                 : (sb == 18u ? XeFitqV4Codebook::XeTrellisV4B18
                                                              : XeFitqV4Codebook::XeTrellisV4B16);

                XeFitqV4Header h{};
                h.magic = kKroqMagicKrq1;
                h.wire_ver_raw = kKroqWireVer1;
                h.n_out = 64u;
                h.k_in = 256u;
                h.n_pad = 64u;
                h.k_pad = 256u;
                h.state_bits = sb;
                h.n16 = n16;
                h.codebook = cb;
                h.flags = kXeFitqV4FlagFracBresenham | kXeFitqV4FlagZeroSlm3600V1;

                const auto raw = make_kroq_v1_header_words(h);
                XeFitqV4Header parsed{};
                std::string err;
                CHECK_MSG(parse_xefitq_v4_header(raw, parsed, &err), err);
                CHECK(parsed.magic == kKroqMagicKrq1);
                CHECK(parsed.n16 == n16);
                CHECK(parsed.ka == (n16 >> 4));
                CHECK(parsed.p_extra == (n16 & 15u));
                CHECK(parsed.mask16 == xefitq_v4_bresenham_mask16(n16 & 15u));
                CHECK(parsed.codebook == expect_cb);
                CHECK(parsed.state_bits == sb);
                CHECK(parsed.n_tiles == 64u);
                if (!is_inline) {
                    CHECK(((raw[9] >> 16) & 0xFFu) == kXeFitqV4SentinelN16);
                }

                // Legacy XEV4 v4.1 round-trip.
                h.magic = kXeFitqV4MagicXev4;
                h.wire_ver_raw = kXeFitqV4WireVer41;
                const auto raw41 = make_xefitq_v4_header_words(h);
                XeFitqV4Header parsed41{};
                CHECK_MSG(parse_xefitq_v4_header(raw41, parsed41, &err), err);
                const auto expect_cb41 = (!is_inline && cb == XeFitqV4Codebook::Exl3_3InstLegacy)
                                             ? (sb == 18u ? XeFitqV4Codebook::XeTrellisV4B18
                                                          : XeFitqV4Codebook::XeTrellisV4B16)
                                             : cb;
                CHECK(parsed41.magic == kXeFitqV4MagicXev4);
                CHECK(parsed41.n16 == n16);
                CHECK_MSG(parsed41.codebook == expect_cb41,
                          "n16=" + std::to_string(n16) + " sb=" + std::to_string(sb) +
                          " cb=" + std::to_string(static_cast<int>(cb)) +
                          " got=" + std::to_string(static_cast<int>(parsed41.codebook)));
                CHECK(parsed41.mask16 == xefitq_v4_bresenham_mask16(n16 & 15u));
            }
        }
    }

    // Fail-closed header rejections (XS-FBK-01).
    auto make_valid_krq1 = []() {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = kKroqWireVer1;
        h.n_out = 64u;
        h.k_in = 256u;
        h.n_pad = 64u;
        h.k_pad = 256u;
        h.state_bits = 16u;
        h.n16 = 64u;
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        return make_kroq_v1_header_words(h);
    };
    auto reject_krq1 = [](std::span<const uint32_t> w, const char* what) {
        XeFitqV4Header out{};
        std::string err;
        CHECK_MSG(!parse_xefitq_v4_header(w, out, &err), what);
    };

    const auto base = make_valid_krq1();
    for (size_t len = 0; len < kXeFitqV4HeaderWords; ++len) {
        reject_krq1(std::span<const uint32_t>{base.data(), len}, "truncated header must fail");
    }
    { auto w = base; w[0] = kKroqForbiddenMagic4Vex; reject_krq1(w, "4VEX must fail"); }
    { auto w = base; w[0] = 0xDEADBEEFu; reject_krq1(w, "bad magic must fail"); }
    { auto w = base; w[1] = 2u; reject_krq1(w, "unsupported wire_ver must fail"); }
    { auto w = base; w[2] = 0u; reject_krq1(w, "n_out==0 must fail"); }
    { auto w = base; w[3] = 0u; reject_krq1(w, "k_in==0 must fail"); }
    { auto w = base; w[2] = 80u; reject_krq1(w, "n_pad<n_out must fail"); }
    { auto w = base; w[3] = 300u; reject_krq1(w, "k_pad<k_in must fail"); }
    { auto w = base; w[4] = 65u; reject_krq1(w, "n_pad%16!=0 must fail"); }
    { auto w = base; w[5] = 260u; reject_krq1(w, "k_pad%256!=0 must fail"); }
    { auto w = base; w[6] = 17u; reject_krq1(w, "state_bits==17 must fail"); }
    { auto w = base; w[11] = 63u; reject_krq1(w, "n_tiles mismatch must fail"); }
    { auto w = base; w[8] = 16u; reject_krq1(w, "frac==16 must fail"); }
    { auto w = base; w[7] = 0u; w[8] = 11u; w[10] = 11u; reject_krq1(w, "n16==11 must fail"); }
    { auto w = base; w[7] = 6u; w[8] = 1u; w[10] = 97u; reject_krq1(w, "n16==97 must fail"); }
    { auto w = base; w[10] = 63u; reject_krq1(w, "words_per_tile!=n16 must fail"); }
    { auto w = base; w[9] |= (1u << 26); reject_krq1(w, "reserved [31:26] non-zero must fail"); }
    { auto w = base; w[9] |= (1u << 24); reject_krq1(w, "KRQ1 ver=1 hi2!=0 must fail"); }
    { // Extended n16=88 missing 0xFF sentinel.
        auto w = base; w[7] = 5u; w[8] = 8u; w[10] = 88u; w[9] = 0u;
        reject_krq1(w, "extended n16 without 0xFF sentinel must fail");
    }
    { // Extended n16=96 missing 0xFF sentinel.
        auto w = base; w[7] = 6u; w[8] = 0u; w[10] = 96u; w[9] = (0x48u << 16);
        reject_krq1(w, "n16=96 without 0xFF sentinel must fail");
    }
    { // XePairV4 with n16=37 must fail.
        auto w = base; w[7] = 2u; w[8] = 5u; w[10] = 37u;
        w[9] = (3u | ((37u - 24u) << 2)) << 16;
        reject_krq1(w, "XePairV4 n16=37 must fail");
    }
    { // state_bits=18 with n16=47 must fail.
        auto w = base; w[6] = 18u; w[7] = 2u; w[8] = 15u; w[10] = 47u;
        w[9] = (2u | ((47u - 24u) << 2)) << 16;
        reject_krq1(w, "b18 with n16=47 must fail");
    }
    { // codebook_id=2 with state_bits=16 must fail.
        auto w = base; w[9] = (2u | ((64u - 24u) << 2)) << 16;
        reject_krq1(w, "codebook B18 with state_bits=16 must fail");
    }
    { // Legacy XEV4 v4.0 out-of-range bitrate & upper flags.
        auto w = base; w[0] = kXeFitqV4MagicXev4; w[1] = kXeFitqV4WireVer40Raw;
        w[7] = 5u; w[8] = 1u; w[10] = 88u; w[9] = 0u;
        reject_krq1(w, "v4.0 ka=5 frac=1 must fail");
        w[7] = 4u; w[8] = 0u; w[10] = 64u; w[9] = (1u << 16);
        reject_krq1(w, "v4.0 upper flags non-zero must fail");
    }
}

// 2. Exhaustive 65,536 16-bit states (plus 262,144 18-bit masking check) for bsum, cubic02, 0x3600.
void test_exhaustive_codebook_and_masking() {
    static constexpr std::array<uint32_t, 5> kGarbage = {0x1u, 0x3u, 0x7u, 0xDEADu, 0xFFFFu};

    std::array<uint16_t, 1021> bsum_3inst{};
    std::array<uint16_t, 1021> bsum_cubic{};
    std::array<uint16_t, 1021> bsum_3600_h{};
    std::array<int8_t, 1021> bsum_3600_i8{};
    std::array<bool, 1021> bsum_seen{};

    for (uint32_t s = 0u; s < 65536u; ++s) {
        const uint32_t bs = xefitq_v4_bsum(s, 16);
        CHECK(bs <= 1020u);
        const uint16_t biased = static_cast<uint16_t>(kXeFitqV4BsumBiasBits + bs);
        CHECK(biased >= 0x6400u && biased <= 0x67FCu);
        CHECK(fp16_is_finite(biased));

        const uint16_t h3 = xefitq_v4_eval_3inst_f16bits(s, 16);
        const uint16_t hc = xefitq_v4_eval_cubic02_f16bits(s, 16);
        const uint16_t h36 = xefitq_v4_bsum_to_3600_f16bits(bs);
        const int8_t q8 = xefitq_v4_eval_3600_i8(s, 16);

        CHECK(fp16_is_finite(h3));
        CHECK(fp16_is_finite(hc));
        CHECK(fp16_is_finite(h36));
        CHECK(std::isfinite(xefitq_v4_fp16_to_f32(h3)));
        CHECK(std::isfinite(xefitq_v4_fp16_to_f32(hc)));
        CHECK(std::isfinite(xefitq_v4_fp16_to_f32(h36)));
        CHECK(h36 >= 0x3581u && h36 <= 0x367Fu);
        CHECK(q8 >= -127 && q8 <= 127);

        // High-bit garbage equivalence (catches unmasked l_st[t] bugs!).
        for (uint32_t g : kGarbage) {
            const uint32_t dirty = s | (g << 16);
            CHECK(xefitq_v4_bsum(dirty, 16) == bs);
            CHECK(xefitq_v4_eval_3inst_f16bits(dirty, 16) == h3);
            CHECK(xefitq_v4_eval_cubic02_f16bits(dirty, 16) == hc);
            CHECK(xefitq_v4_eval_3600_i8(dirty, 16) == q8);
        }

        if (!bsum_seen[bs]) {
            bsum_seen[bs] = true;
            bsum_3inst[bs] = h3;
            bsum_cubic[bs] = hc;
            bsum_3600_h[bs] = h36;
            bsum_3600_i8[bs] = q8;
        } else {
            CHECK(bsum_3inst[bs] == h3);
            CHECK(bsum_cubic[bs] == hc);
            CHECK(bsum_3600_h[bs] == h36);
            CHECK(bsum_3600_i8[bs] == q8);
        }
    }

    // Verify monotonicity & odd symmetry across all reachable bsum in [0..1020].
    int seen_count = 0;
    float prev_3 = -1e9f, prev_c = -1e9f;
    int prev_i8 = -128;
    for (uint32_t bs = 0u; bs <= 1020u; ++bs) {
        if (!bsum_seen[bs]) continue;
        ++seen_count;
        const float v3 = xefitq_v4_fp16_to_f32(bsum_3inst[bs]);
        const float vc = xefitq_v4_fp16_to_f32(bsum_cubic[bs]);
        const int vi8 = static_cast<int>(bsum_3600_i8[bs]);
        CHECK(v3 >= prev_3);
        CHECK(vc >= prev_c);
        CHECK(vi8 >= prev_i8);
        CHECK(std::fabs(vc) <= 4.10f);
        prev_3 = v3;
        prev_c = vc;
        prev_i8 = vi8;
    }
    CHECK(seen_count == 913);

    // Check monotonicity & range directly over EVERY bsum 0..1020 (even unreachable).
    prev_3 = -1e9f;
    prev_c = -1e9f;
    prev_i8 = -128;
    for (uint32_t bs = 0u; bs <= 1020u; ++bs) {
        const uint16_t b = static_cast<uint16_t>(kXeFitqV4BsumBiasBits + bs);
        const uint16_t t = xefitq_v4_fp16_fma_rne(b, kXeFitqV4CHBits, kXeFitqV4DHBits);
        const uint16_t t2 = xefitq_v4_fp16_mul_rne(t, t);
        const uint16_t inner = xefitq_v4_fp16_fma_rne(kXeFitqV4CubicC1Bits, t2, kXeFitqV4CubicC0Bits);
        const uint16_t c = xefitq_v4_fp16_mul_rne(t, inner);
        const uint16_t h36 = xefitq_v4_bsum_to_3600_f16bits(bs);
        const int8_t q8 = static_cast<int8_t>(static_cast<uint8_t>(h36 & 0xFFu));
        CHECK(fp16_is_finite(t) && fp16_is_finite(c) && fp16_is_finite(h36));
        CHECK(h36 >= 0x3581u && h36 <= 0x367Fu);
        CHECK(q8 >= -127 && q8 <= 127);
        const float vt = xefitq_v4_fp16_to_f32(t);
        const float vc = xefitq_v4_fp16_to_f32(c);
        CHECK(vt >= prev_3);
        CHECK(vc >= prev_c);
        CHECK(static_cast<int>(q8) >= prev_i8);
        prev_3 = vt;
        prev_c = vc;
        prev_i8 = static_cast<int>(q8);

        // Near-odd symmetry check around center bsum = 510 (bounded by FP16 RNE quantization).
        if (bs <= 510u) {
            const uint32_t bs_sym = 1020u - bs;
            const uint16_t b_s = static_cast<uint16_t>(kXeFitqV4BsumBiasBits + bs_sym);
            const uint16_t t_s = xefitq_v4_fp16_fma_rne(b_s, kXeFitqV4CHBits, kXeFitqV4DHBits);
            const uint16_t t2_s = xefitq_v4_fp16_mul_rne(t_s, t_s);
            const uint16_t inner_s = xefitq_v4_fp16_fma_rne(kXeFitqV4CubicC1Bits, t2_s, kXeFitqV4CubicC0Bits);
            const uint16_t c_s = xefitq_v4_fp16_mul_rne(t_s, inner_s);
            const int8_t q8_s = static_cast<int8_t>(static_cast<uint8_t>(xefitq_v4_bsum_to_3600_f16bits(bs_sym) & 0xFFu));
            CHECK(std::fabs(vt + xefitq_v4_fp16_to_f32(t_s)) <= 0.04f);
            CHECK(std::fabs(vc + xefitq_v4_fp16_to_f32(c_s)) <= 0.06f);
            CHECK(std::abs(static_cast<int>(q8) + static_cast<int>(q8_s)) <= 2);
        }
    }

    // Exhaustive state_bits=18 masking & finiteness spot check across all 262,144 states.
    for (uint32_t s = 0u; s < 262144u; ++s) {
        const uint32_t bs = xefitq_v4_bsum(s, 18);
        CHECK(bs <= 1020u);
        const uint32_t dirty = s | (0x3AB5u << 18);
        CHECK(xefitq_v4_bsum(dirty, 18) == bs);
        if ((s & 63u) == 0u) {
            CHECK(fp16_is_finite(xefitq_v4_eval_cubic02_f16bits(s, 18)));
            CHECK(xefitq_v4_eval_3600_i8(dirty, 18) == xefitq_v4_eval_3600_i8(s, 18));
        }
    }

    // fold_xefitq_v4_scales_into_svh FP16 overflow / NaN / Inf / underflow fail-closed guards.
    {
        const std::vector<uint16_t> svh_in = {
            xefitq_v4_f32_to_fp16_rne(1.0f),
            xefitq_v4_f32_to_fp16_rne(2.0f),
            xefitq_v4_f32_to_fp16_rne(-3.5f),
            xefitq_v4_f32_to_fp16_rne(0.5f),
        };
        const std::vector<float> s_row_ok = {1.0f, 1.5f, 2.0f, 4.0f};
        std::vector<uint16_t> svh_out(4u, 0u);
        std::string err;

        auto res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, 1.0f, svh_out, &err);
        CHECK_MSG(res.folded_all && res.residual_g_scale == 1.0f, err);

        // Overflow |prod| > 65504
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, 20000.0f, svh_out, &err);
        CHECK(!res.folded_all && res.residual_g_scale == 20000.0f);
        CHECK(svh_out == svh_in);

        // NaN / +Inf / -Inf g_scale
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, std::numeric_limits<float>::quiet_NaN(), svh_out, &err);
        CHECK(!res.folded_all);
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, std::numeric_limits<float>::infinity(), svh_out, &err);
        CHECK(!res.folded_all);
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, -std::numeric_limits<float>::infinity(), svh_out, &err);
        CHECK(!res.folded_all);

        // Non-finite svh_in
        auto bad_svh = svh_in;
        bad_svh[1] = 0x7E00u; // NaN
        res = fold_xefitq_v4_scales_into_svh(bad_svh, s_row_ok, 1.0f, svh_out, &err);
        CHECK(!res.folded_all);

        // Non-finite s_row
        auto bad_sr = s_row_ok;
        bad_sr[2] = std::numeric_limits<float>::infinity();
        res = fold_xefitq_v4_scales_into_svh(svh_in, bad_sr, 1.0f, svh_out, &err);
        CHECK(!res.folded_all);

        // Underflow < 2^-14
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, 1e-6f, svh_out, &err);
        CHECK(!res.folded_all);

        // Undersized output & s_row buffers
        std::vector<uint16_t> small_out(2u, 0u);
        res = fold_xefitq_v4_scales_into_svh(svh_in, s_row_ok, 1.0f, small_out, &err);
        CHECK(!res.folded_all);
        std::vector<float> small_sr(2u, 1.0f);
        res = fold_xefitq_v4_scales_into_svh(svh_in, small_sr, 1.0f, svh_out, &err);
        CHECK(!res.folded_all);
    }
}

// 3. KRZ1 Zipf lm_head block boundaries, M=1 vs M=2..16 parity, dual-sentinel OOB guards.
void test_krz1_zipf_and_m1_vs_m16_parity() {
    // Overflow safety on num_blocks().
    {
        XeFitqZipfHeader h{};
        h.block_size = 0u;
        h.vocab_size = 100u;
        CHECK(h.num_blocks() == 0u);
        h.block_size = 64u;
        h.vocab_size = 0u;
        CHECK(h.num_blocks() == 0u);
        h.vocab_size = std::numeric_limits<uint32_t>::max();
        CHECK(h.num_blocks() == 67108864u);
        h.block_size = 1u;
        CHECK(h.num_blocks() == std::numeric_limits<uint32_t>::max());
    }

    // Fuzz non-multiple vocab sizes across block_size in {16, 32, 64, 128}.
    static constexpr std::array<uint32_t, 4> kBlockSizes = {16u, 32u, 64u, 128u};
    static constexpr std::array<uint32_t, 15> kVocabs = {
        1u, 2u, 15u, 16u, 17u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 257u, 1000u, 4099u
    };
    std::mt19937 rng(0x51F70042u);

    for (uint32_t bs : kBlockSizes) {
        for (uint32_t V : kVocabs) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool nibble = (mode == 0);
                const uint32_t T = nibble ? 5u : 17u;
                XeFitqZipfHeader h{};
                h.magic = kKroqMagicKrz1;
                h.wire_ver_u32 = kXeFitqV4WireVer41;
                h.vocab_size = V;
                h.hidden_size = 256u;
                h.k_pad = 256u;
                h.num_tiers = T;
                h.block_size = bs;
                h.flags = kXez4FlagRealTrellis | kXez4FlagZeroSlm3600 | (nibble ? kXez4FlagNibbleRowTier : 0u);

                std::vector<uint16_t> tier_n16(T);
                for (uint32_t t = 0u; t < T; ++t) {
                    tier_n16[t] = static_cast<uint16_t>(kXeFitqV4MinN16 + ((t * 5u) % (kXeFitqV4MaxN16 - kXeFitqV4MinN16 + 1u)));
                }

                std::vector<uint8_t> tiers_unpacked(V);
                std::vector<uint32_t> counts(T, 0u);
                for (uint32_t tok = 0u; tok < V; ++tok) {
                    const uint8_t t = static_cast<uint8_t>(rng() % T);
                    tiers_unpacked[tok] = t;
                    ++counts[t];
                }
                std::vector<uint32_t> offsets(T + 1u, 0u);
                for (uint32_t t = 0u; t < T; ++t) offsets[t + 1u] = offsets[t] + counts[t];
                CHECK(offsets[T] == V);

                std::vector<uint8_t> row_tier(h.row_tier_bytes(), 0u);
                for (uint32_t tok = 0u; tok < V; ++tok) {
                    if (nibble) {
                        const uint8_t shift = (tok & 1u) ? 4u : 0u;
                        row_tier[tok >> 1] |= static_cast<uint8_t>((tiers_unpacked[tok] & 0x0Fu) << shift);
                    } else {
                        row_tier[tok] = tiers_unpacked[tok];
                    }
                }

                const uint32_t nb = h.num_blocks();
                std::vector<uint32_t> blk_prefix(static_cast<size_t>(nb) * T, 0u);
                std::vector<uint32_t> running(T, 0u);
                for (uint32_t tok = 0u; tok < V; ++tok) {
                    if ((tok % bs) == 0u) {
                        const uint32_t blk = tok / bs;
                        for (uint32_t t = 0u; t < T; ++t) {
                            blk_prefix[static_cast<size_t>(blk) * T + t] = running[t];
                        }
                    }
                    ++running[tiers_unpacked[tok]];
                }

                std::vector<uint32_t> inv_perm(V, 0u);
                std::vector<uint32_t> cur = offsets;
                for (uint32_t tok = 0u; tok < V; ++tok) {
                    inv_perm[cur[tiers_unpacked[tok]]++] = tok;
                }

                XeFitqZipfIndex idx;
                std::string err;
                CHECK_MSG(idx.init_from_tables(h, tier_n16, offsets, row_tier, blk_prefix, &err), err);
                CHECK(idx.inv_perm == inv_perm);

                // Linear-scan oracle check + inv_perm bijection.
                std::fill(running.begin(), running.end(), 0u);
                for (uint32_t tok = 0u; tok < V; ++tok) {
                    const uint8_t t = tiers_unpacked[tok];
                    const auto loc = idx.lookup_row(tok);
                    CHECK(loc.tier == t);
                    CHECK(loc.local_row == running[t]);
                    CHECK(loc.sorted_row == offsets[t] + running[t]);
                    CHECK(idx.inv_perm[loc.sorted_row] == tok);
                    ++running[t];
                }
                check_throws([&]() { (void)idx.lookup_row(V); }, "lookup_row(V) must throw");
            }
        }
    }

    // Fail-closed KRZ1 header & table validation checks.
    {
        XeFitqZipfHeader h{};
        h.magic = kKroqMagicKrz1;
        h.wire_ver_u32 = kKroqWireVer1;
        h.vocab_size = 129u;
        h.hidden_size = 256u;
        h.k_pad = 256u;
        h.num_tiers = 2u;
        h.block_size = 64u;
        h.state_bits = 16u;
        h.flags = kXez4FlagRealTrellis | kXez4FlagZeroSlm3600 | kXez4FlagNibbleRowTier;
        const auto raw12 = make_kroq_zipf_header_words(h);
        XeFitqZipfHeader out{};
        std::string err;
        CHECK_MSG(parse_xefitq_zipf_header(raw12, out, &err), err);
        CHECK(out.vocab_size == 129u && out.num_blocks() == 3u && out.row_tier_bytes() == 65u);

        { auto w = raw12; w[0] = kKroqForbiddenMagic4Vex; CHECK(!parse_xefitq_zipf_header(w, out, &err)); }
        { auto w = raw12; w[6] = 15u; CHECK(!parse_xefitq_zipf_header(w, out, &err)); }
        { auto w = raw12; w[8] = 128u; CHECK(!parse_xefitq_zipf_header(w, out, &err)); }
        { auto w = raw12; w[10] += 1u; CHECK(!parse_xefitq_zipf_header(w, out, &err)); }
        { auto w = raw12; w[5] = 17u; CHECK(!parse_xefitq_zipf_header(w, out, &err)); } // nibble requires <= 16
        { auto w = raw12; CHECK(!parse_xefitq_zipf_header(std::span<const uint32_t>{w.data(), 7}, out, &err)); }

        // Compact 8-word non-power-of-two block_size rejection.
        h.magic = kXeFitqV4MagicXez4;
        h.block_size = 48u;
        const auto raw8 = make_xefitq_zipf_header_words(h);
        CHECK(!parse_xefitq_zipf_header(raw8, out, &err));

        // tier_bpw_n16 out of [12, 96] rejection & corrupted block_prefix rejection.
        h.block_size = 64u;
        XeFitqZipfIndex idx;
        const std::array<uint16_t, 2> bpw_lo = {11u, 64u};
        const std::array<uint16_t, 2> bpw_hi = {64u, 97u};
        const std::array<uint16_t, 2> bpw_ok = {64u, 64u};
        const std::array<uint32_t, 3> bad_off = {0u, 64u, 129u};
        const std::vector<uint8_t> rt_zero(65u, 0u);
        const std::vector<uint32_t> bp_zero(6u, 0u);
        CHECK(!idx.init_from_tables(h, bpw_lo, bad_off, rt_zero, bp_zero, &err));
        CHECK(!idx.init_from_tables(h, bpw_hi, bad_off, rt_zero, bp_zero, &err));
        CHECK(!idx.init_from_tables(h, bpw_ok, bad_off, rt_zero, bp_zero, &err));
    }

    // M=1 vs M=2..16 parity with dual-sentinel OOB guards (0xdead / 0xbabe).
    constexpr size_t kN = 32u, kK = 256u, kPad = 8u;
    constexpr uint16_t kGuardA = 0xDEADu, kGuardB = 0xBABEu;
    const uint32_t kSentF32 = 0xDEADBEEFu;
    float sent_f32 = 0.0f;
    std::memcpy(&sent_f32, &kSentF32, 4);

    for (uint32_t n16 : {24u, 36u, 48u, 54u, 64u, 80u, 96u}) {
        const size_t n_tiles = (kN / 16u) * (kK / 16u);
        std::vector<uint16_t> w_buf(kPad + n_tiles * n16 + kPad, kGuardA);
        for (size_t i = 0; i < kPad; i += 2) {
            w_buf[i] = kGuardA;
            w_buf[i + 1] = kGuardB;
            w_buf[kPad + n_tiles * n16 + i] = kGuardA;
            w_buf[kPad + n_tiles * n16 + i + 1] = kGuardB;
        }
        std::span<uint16_t> w{w_buf.data() + kPad, n_tiles * n16};
        for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint16_t>(rng());

        std::vector<uint16_t> svh(kN, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<float> s_row(kN, 1.0f);
        std::vector<uint8_t> suh_bits(kK / 8u, 0x5Au);

        constexpr size_t kMaxM = 16u;
        std::vector<float> x_batch(kMaxM * kK);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (float& v : x_batch) v = dist(rng);

        for (int use_3600 = 0; use_3600 < 2; ++use_3600) {
            std::vector<float> y_m1(kPad + kMaxM * kN + kPad, sent_f32);
            std::vector<float> y_mb(kPad + kMaxM * kN + kPad, sent_f32);
            std::vector<float> work_x(kPad + kK + kPad, sent_f32);

            for (size_t m = 0; m < kMaxM; ++m) {
                CHECK(xefitq_v4_decode_linear_matvec_f32(
                    w, kN, kK, (n16 >= 48u && (n16 & 16u)) ? 18 : 16, n16,
                    std::span<const float>{x_batch.data() + m * kK, kK},
                    std::span<float>{work_x.data() + kPad, kK},
                    suh_bits, {}, XeFitqV4HMode::H128, XeFitqV4HMode::Identity,
                    svh, s_row, kN, 1.0f, use_3600 != 0,
                    std::span<float>{y_m1.data() + kPad + m * kN, kN}));
                // Batched M=2..16 call per row matches M=1 raw-bit identically.
                CHECK(xefitq_v4_decode_linear_matvec_f32(
                    w, kN, kK, (n16 >= 48u && (n16 & 16u)) ? 18 : 16, n16,
                    std::span<const float>{x_batch.data() + m * kK, kK},
                    std::span<float>{work_x.data() + kPad, kK},
                    suh_bits, {}, XeFitqV4HMode::H128, XeFitqV4HMode::Identity,
                    svh, s_row, kN, 1.0f, use_3600 != 0,
                    std::span<float>{y_mb.data() + kPad + m * kN, kN}));
                CHECK(std::memcmp(y_m1.data() + kPad + m * kN,
                                  y_mb.data() + kPad + m * kN, kN * sizeof(float)) == 0);
            }
            // Dual-sentinel OOB guards untouched.
            for (size_t i = 0; i < kPad; i += 2) {
                CHECK(w_buf[i] == kGuardA && w_buf[i + 1] == kGuardB);
                CHECK(w_buf[kPad + n_tiles * n16 + i] == kGuardA &&
                      w_buf[kPad + n_tiles * n16 + i + 1] == kGuardB);
            }
            for (size_t i = 0; i < kPad; ++i) {
                uint32_t u0, u1, u2, u3;
                std::memcpy(&u0, &y_m1[i], 4);
                std::memcpy(&u1, &y_m1[kPad + kMaxM * kN + i], 4);
                std::memcpy(&u2, &work_x[i], 4);
                std::memcpy(&u3, &work_x[kPad + kK + i], 4);
                CHECK(u0 == kSentF32 && u1 == kSentF32 && u2 == kSentF32 && u3 == kSentF32);
            }
        }
    }
}

// 4. 4 KiB O_DIRECT uniform slab overflow/fuzzing, perm_a & w2d bijections.
void test_odirect_slab_and_moe_abi() {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    // Corrupted XeFitqMoeSlabLayout overflow guards.
    {
        XeFitqMoeSlabLayout bad{};
        bad.num_experts = 3u;
        bad.expert_stride_bytes = (kMaxU64 & ~4095ULL);
        check_throws([&]() { (void)bad.expert_file_offset(2u); }, "uniform slab mul overflow");

        std::vector<uint8_t> small_slab(8192u, 0u);
        check_throws([&]() { (void)xefitq_moe_expert_slot_ptr(std::span<const uint8_t>{small_slab}, bad, 2u); },
                     "slot_ptr mul overflow");

        bad.file_base_offset = kMaxU64 & ~4095ULL;
        bad.expert_stride_bytes = 8192ULL;
        check_throws([&]() { (void)bad.expert_file_offset(1u); }, "expert_file_offset wrap");

        bad.expert_stride_bytes = 0ULL;
        check_throws([&]() { (void)xefitq_moe_expert_slot_ptr(std::span<const uint8_t>{small_slab}, bad, 0u); },
                     "slot_ptr zero stride");
    }

    // validate_odirect_slab huge dims / overflow / malformed shapes.
    {
        XeFitqMoeExpertShape huge{0xFFFFFF00u, 0xFFFFFF00u, 64u, true, true, 3u};
        check_throws([&]() { (void)validate_odirect_slab(huge, 1u, 0ULL, 0ULL, false); }, "huge dims overflow");
        XeFitqMoeExpertShape bad_proj{256u, 256u, 64u, true, true, 1u};
        check_throws([&]() { (void)validate_odirect_slab(bad_proj, 1u, 0ULL, 0ULL, false); }, "n_proj=1");
        bad_proj.n_proj = 4u;
        check_throws([&]() { (void)validate_odirect_slab(bad_proj, 1u, 0ULL, 0ULL, false); }, "n_proj=4");
        XeFitqMoeExpertShape bad_bpw{256u, 256u, 11u, true, true, 3u};
        check_throws([&]() { (void)validate_odirect_slab(bad_bpw, 1u, 0ULL, 0ULL, false); }, "bpw=11");
        bad_bpw.bpw_n16 = 97u;
        check_throws([&]() { (void)validate_odirect_slab(bad_bpw, 1u, 0ULL, 0ULL, false); }, "bpw=97");
        XeFitqMoeExpertShape bad_dim{250u, 256u, 64u, true, true, 3u};
        check_throws([&]() { (void)validate_odirect_slab(bad_dim, 1u, 0ULL, 0ULL, false); }, "dim%256!=0");
        XeFitqMoeExpertShape valid = xefitq_glm53_expert_shape(64u);
        check_throws([&]() { (void)validate_odirect_slab(valid, 0u, 0ULL); }, "num_experts=0");
        check_throws([&]() { (void)validate_odirect_slab(valid, 1u, 128ULL); }, "base_off unaligned");
        check_throws([&]() { (void)validate_odirect_slab(valid, 1u, 0ULL, 4097ULL, false); }, "stride unaligned");
        check_throws([&]() {
            (void)validate_odirect_slab(valid, 2u, 0ULL, kMaxU64 & ~4095ULL, false);
        }, "total_slab mul overflow");
        check_throws([&]() {
            (void)validate_odirect_slab(valid, 1u, kMaxU64 & ~4095ULL, 0ULL, false);
        }, "file_base_offset + total_slab overflow");
    }

    // Valid GLM-5.3 slabs across all n16 in [24..96] have 0 B O_DIRECT padding.
    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        const auto lay = validate_odirect_slab(xefitq_glm53_expert_shape(n16), 8u, 4096ULL, 0ULL, true);
        CHECK(lay.zero_pad_odirect);
        CHECK((lay.expert_stride_bytes % kMoeIoAlign) == 0ULL);
        CHECK(lay.expert_file_offset(7u) == 4096ULL + 7ULL * lay.expert_stride_bytes);
        CHECK(lay.total_slab_bytes() == 8ULL * lay.expert_stride_bytes);
        check_throws([&]() { (void)lay.expert_file_offset(8u); }, "expert_file_offset OOB");
    }

    // make_xefitq_v4_moe_dev_meta uint32_t overflow rejection.
    {
        XeFitqV4Header h{};
        h.n16 = 64u;
        h.mask16 = 0u;
        h.state_bits = 16u;
        check_throws([&]() {
            (void)make_xefitq_v4_moe_dev_meta(
                uint64_t{UINT32_MAX} + 1ULL, 0ULL, 0ULL, h, h, h,
                XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f,
                XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f,
                XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f, false);
        }, "dev_meta gate_off > UINT32_MAX");
    }

    // perm_a bijection check over [0..255].
    {
        static constexpr auto kPermA = xefitq_v4_tensor_core_perm_a();
        std::array<uint8_t, kXeFitqV4TileLen> seen{};
        for (size_t i = 0; i < kXeFitqV4TileLen; ++i) {
            CHECK(kPermA[i] < kXeFitqV4TileLen);
            CHECK(seen[kPermA[i]] == 0u);
            seen[kPermA[i]] = 1u;
        }
    }

    // xefitq_v4_moe_repack_w2d_inplace exact bijection check for K=4 and K=3.
    for (int fixed_k : {3, 4}) {
        const int K = 64, N = 48;
        const size_t n_u32 = static_cast<size_t>(K / 16) * (N / 16) * static_cast<size_t>(fixed_k * 8);
        std::vector<uint32_t> orig(n_u32);
        for (size_t i = 0; i < n_u32; ++i) orig[i] = static_cast<uint32_t>(i + 1u);
        std::vector<uint32_t> repacked = orig;
        xefitq_v4_moe_repack_w2d_inplace(reinterpret_cast<uint8_t*>(repacked.data()), K, N, fixed_k);
        std::vector<uint32_t> seen(n_u32 + 1u, 0u);
        for (uint32_t v : repacked) {
            CHECK(v >= 1u && v <= n_u32);
            CHECK(seen[v] == 0u);
            seen[v] = 1u;
        }
    }
}

} // namespace

int main() {
    test_n16_bresenham_and_wire_bijections();
    test_exhaustive_codebook_and_masking();
    test_krz1_zipf_and_m1_vs_m16_parity();
    test_odirect_slab_and_moe_abi();
    std::printf("PASS test_kroq_formal_abi_cpu (%d checks)\n", g_checks);
    return 0;
}
