// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "json_mini.hpp"
#include "prefill_precision.hpp"
#include "safetensors.hpp"
#include "sha256.hpp"
#include "xefitq_v4_moe_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_lora.hpp"
#include "xefitq_v4_moe_slab.hpp"
#include "xefitq_v4_zipf_dispatch.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

uint64_t xorshift64(uint64_t& s) {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

template <typename Fn>
bool throws_any(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (...) {
        return true;
    }
}

// Write a minimal valid safetensors file to disk from (name, dtype, shape, raw_bytes).
struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

void write_safetensors_file(const std::filesystem::path& p, const std::vector<StEntry>& entries,
                            const std::string& metadata_json = "") {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata_json.empty()) {
        hdr << "\"__metadata__\":" << metadata_json;
        first = false;
    }
    uint64_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!first) hdr << ",";
        first = false;
        const auto& e = entries[i];
        const uint64_t end = off + e.data.size();
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    const uint64_t hlen = hstr.size();

    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(f), "open temp safetensors for write");
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& e : entries) {
        if (!e.data.empty()) {
            f.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
        }
    }
    f.close();
}

template <typename T>
std::vector<uint8_t> to_bytes(const T* ptr, size_t count) {
    std::vector<uint8_t> out(count * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), ptr, out.size());
    return out;
}

void test_fp16_and_0x3600_range() {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t h16 = static_cast<uint16_t>(h);
        const float f = xefitq_v4_fp16_to_f32(h16);
        const uint16_t rt = xefitq_v4_f32_to_fp16_rne(f);
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t frac = h & 0x03FFu;
        if (exp == 31u && frac != 0u) {
            check(((rt >> 10) & 0x1Fu) == 31u && (rt & 0x03FFu) != 0u, "fp16 NaN roundtrip");
        } else {
            if (rt != h16) {
                std::fprintf(stderr, "[FAIL] fp16 roundtrip h=0x%04X rt=0x%04X\n", h, rt);
                ++g_fails;
                break;
            }
        }
    }
    check(xefitq_v4_f32_to_fp16_rne(1.0f + 1.0f / 2048.0f) == 0x3C00u, "RNE tie-to-even 1+2^-11");
    check(xefitq_v4_f32_to_fp16_rne(1.0f + 3.0f / 2048.0f) == 0x3C02u, "RNE tie-to-even 1+3*2^-11");
    check(xefitq_v4_fp16_fma_rne(0x3C01u, 0x3C03u, 0xBC00u) == 0x1C01u, "FMA single-rounding exactness");
    check(xefitq_v4_fp16_mul_rne(0x3C01u, 0x3C03u) == 0x3C04u, "FP16 mul exactness");
    check(xefitq_v4_fp16_fma_rne(0x7C00u, 0x3C00u, 0xFC00u) == 0x7E00u, "FMA Inf-Inf NaN");

    uint16_t lo = 0xFFFFu, hi = 0x0000u;
    for (uint32_t bsum = 0; bsum <= 1020u; ++bsum) {
        const uint16_t raw = xefitq_v4_bsum_to_3600_f16bits(bsum);
        lo = std::min(lo, raw);
        hi = std::max(hi, raw);
        check(raw >= 0x3581u && raw <= 0x367Fu, "0x3600 fp16 bits stay inside [0x3581, 0x367F]");
    }
    check(lo == 0x3581u && hi == 0x367Fu, "0x3600 exact extrema [0x3581, 0x367F] over 1021 bsums");
}

void test_golden_lut_sha256(const std::string& golden_json_path) {
    struct LutDigests {
        std::string cubic02_f16;
        std::string cubic02_f32;
        std::string i3_f16;
        std::string i3_f32;
        std::string i8_3600;
    };
    auto compute_luts = [](int state_bits) -> LutDigests {
        const size_t n = size_t(1u) << state_bits;
        std::vector<uint16_t> c_f16(n), t_f16(n);
        std::vector<float> c_f32(n), t_f32(n);
        std::vector<int8_t> i8(n);
        for (size_t s = 0; s < n; ++s) {
            const uint32_t st = static_cast<uint32_t>(s);
            c_f16[s] = xefitq_v4_eval_cubic02_f16bits(st, state_bits);
            c_f32[s] = xefitq_v4_fp16_to_f32(c_f16[s]);
            t_f16[s] = xefitq_v4_eval_3inst_f16bits(st, state_bits);
            t_f32[s] = xefitq_v4_fp16_to_f32(t_f16[s]);
            i8[s] = xefitq_v4_eval_3600_i8(st, state_bits);
        }
        auto hex_of = [](const void* ptr, size_t nbytes) -> std::string {
            return sha256_hex(sha256_bytes(std::span<const uint8_t>{
                reinterpret_cast<const uint8_t*>(ptr), nbytes}));
        };
        return {
            hex_of(c_f16.data(), c_f16.size() * 2u),
            hex_of(c_f32.data(), c_f32.size() * 4u),
            hex_of(t_f16.data(), t_f16.size() * 2u),
            hex_of(t_f32.data(), t_f32.size() * 4u),
            hex_of(i8.data(), i8.size()),
        };
    };

    const LutDigests b16 = compute_luts(16);
    const LutDigests b18 = compute_luts(18);

    // Normative SPEC_v4 Rev 2.3 SHA-256 LUT digests (0-ULP across all 65,536 B=16 + 262,144 B=18 states).
    check(b16.cubic02_f16 == "3650bc324b0d1c044db53221618de242abc993f8a562f40544ee1d5752fdd77d", "B=16 cubic02 f16 SHA-256");
    check(b16.cubic02_f32 == "992745a4a9e1e027d7018ad8d6991be1a20e5a7cc08a028d133bfca1534f8fe4", "B=16 cubic02 f32 SHA-256");
    check(b16.i3_f16      == "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8", "B=16 3inst f16 SHA-256");
    check(b16.i3_f32      == "533d7e19d43a60ddfee2a5e77279a3fdb33b652337f0768f84f441250e777e52", "B=16 3inst f32 SHA-256");
    check(b16.i8_3600     == "2b65ec5f85bdb6668a71e6e041cec54d87f896702a6898d87ad22618ad6ac3dd", "B=16 0x3600 i8 SHA-256");

    check(b18.cubic02_f16 == "4edba57d7641ce14ee0166354a61fb1ae8ff4ce1be98566b867fafe0ea096a72", "B=18 cubic02 f16 SHA-256");
    check(b18.cubic02_f32 == "28ba33e0658167868e2174309e7767fbefd6aaf3e1777783e66731e230649acc", "B=18 cubic02 f32 SHA-256");
    check(b18.i3_f16      == "1d6b330590a68634682d5d598fc5dbfb44172f33d6800bc73477bed8e7a3a4d9", "B=18 3inst f16 SHA-256");
    check(b18.i3_f32      == "0f5da8b4bc8ffbb19408620277ddab48279f5cae6e8372c62a8fa419221d397c", "B=18 3inst f32 SHA-256");
    check(b18.i8_3600     == "353f83bf9b40ae957dd040fe8eab398cbf6dc9bea217f40ea5e39af65679ec36", "B=18 0x3600 i8 SHA-256");

    if (!golden_json_path.empty()) {
        std::ifstream f(golden_json_path);
        check(static_cast<bool>(f), "open --golden-json file");
        if (!f) return;
        std::stringstream ss;
        ss << f.rdbuf();
        const auto root = JsonParser::parse(ss.str());
        const auto& luts = root.at("lut_sha256");
        check(luts.at("b16_cubic02_f16_le").as_str() == b16.cubic02_f16, "golden JSON b16_cubic02_f16_le");
        check(luts.at("b16_cubic02_f32_le").as_str() == b16.cubic02_f32, "golden JSON b16_cubic02_f32_le");
        check(luts.at("b16_3inst_f16_le").as_str()   == b16.i3_f16,      "golden JSON b16_3inst_f16_le");
        check(luts.at("b16_3inst_f32_le").as_str()   == b16.i3_f32,      "golden JSON b16_3inst_f32_le");
        check(luts.at("b16_0x3600_i8").as_str()      == b16.i8_3600,     "golden JSON b16_0x3600_i8");
        check(luts.at("b18_cubic02_f16_le").as_str() == b18.cubic02_f16, "golden JSON b18_cubic02_f16_le");
        check(luts.at("b18_cubic02_f32_le").as_str() == b18.cubic02_f32, "golden JSON b18_cubic02_f32_le");
        check(luts.at("b18_3inst_f16_le").as_str()   == b18.i3_f16,      "golden JSON b18_3inst_f16_le");
        check(luts.at("b18_3inst_f32_le").as_str()   == b18.i3_f32,      "golden JSON b18_3inst_f32_le");
        check(luts.at("b18_0x3600_i8").as_str()      == b18.i8_3600,     "golden JSON b18_0x3600_i8");

        // Cross-check K2.5 tile3_first8_states -> exact 0-ULP f16 hex and 0x3600 i8 against JSON!
        const auto& k25_b16 = root.at("rungs").at("K2.5").at("variants").at("B16");
        const auto& st_arr = k25_b16.at("tile3_first8_states").arr;
        const auto& f16_arr = k25_b16.at("tile3_first8_f16_hex").arr;
        const auto& i8_arr = k25_b16.at("tile3_first8_i8_3600").arr;
        check(st_arr.size() == 8 && f16_arr.size() == 8 && i8_arr.size() == 8, "golden JSON K2.5 tile3 arrays");
        for (size_t i = 0; i < 8; ++i) {
            const uint32_t st = static_cast<uint32_t>(st_arr[i].as_int());
            const uint16_t f16 = xefitq_v4_eval_cubic02_f16bits(st, 16);
            const int8_t q8 = xefitq_v4_eval_3600_i8(st, 16);
            const uint32_t expect_f16 = static_cast<uint32_t>(std::strtoul(f16_arr[i].as_str().c_str(), nullptr, 16));
            check(f16 == static_cast<uint16_t>(expect_f16), "golden JSON K2.5 tile3 cubic02 f16 0-ULP");
            check(static_cast<int>(q8) == static_cast<int>(i8_arr[i].as_int()), "golden JSON K2.5 tile3 0x3600 i8 0-ULP");
        }
        std::printf("[PASS] Live --golden-json verification succeeded against %s\n", golden_json_path.c_str());
    }
}

void test_all_37_eighth_rungs_and_headers() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint32_t eighth_count = 0;
    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        const bool is_eighth = xefitq_v4_is_eighth_grid(n16);
        if (is_eighth) ++eighth_count;

        // Bit conservation across all 256 steps of a tile.
        int sum_bits = 0;
        for (int t = 0; t < kXeFitqV4TileLen; ++t) {
            const int kt = xefitq_v4_step_bits_n16(n16, t);
            sum_bits += kt;
            check(xefitq_v4_end_bit_at_n16(n16, t) == sum_bits, "Bresenham prefix end_bit matches cumulative sum");
        }
        check(sum_bits == static_cast<int>(16u * n16), "Bresenham exact bit conservation 16*n16");

        // Half-integer rungs must match v4.0 alternating 0xAAAA mask!
        if ((n16 & 15u) == 8u) {
            check(xefitq_v4_bresenham_mask16(8u) == 0xAAAAu, "half-integer mask16 == 0xAAAA");
        }

        // Pack -> extract -> verify 0-bit roundtrip on B=16 and (where allowed) B=18.
        std::vector<uint32_t> inputs(kXeFitqV4TileLen, 0u);
        std::vector<uint16_t> packed(n16, 0u);
        for (int t = 0; t < kXeFitqV4TileLen; ++t) {
            const int kt = xefitq_v4_step_bits_n16(n16, t);
            inputs[static_cast<size_t>(t)] = static_cast<uint32_t>(xorshift64(rng)) & ((1u << kt) - 1u);
        }
        check(xefitq_v4_pack_tile_n16(inputs, n16, packed), "pack_tile_n16 succeeds");

        auto check_ring = [&](int state_bits) {
            const uint32_t mask = (1u << state_bits) - 1u;
            // Compute ground-truth circular ring states directly from packed bits.
            uint32_t cur = 0u;
            // Warm up with full pass so circular wrap matches t=0.
            for (int pass = 0; pass < 2; ++pass) {
                for (int t = 0; t < kXeFitqV4TileLen; ++t) {
                    const int kt = xefitq_v4_step_bits_n16(n16, t);
                    cur = ((cur << kt) | inputs[static_cast<size_t>(t)]) & mask;
                    if (pass == 1) {
                        const uint32_t got = xefitq_v4_extract_state_at_n16(packed, n16, state_bits, t);
                        check(got == cur, "random-access state extraction matches circular ring");
                    }
                }
            }
            std::vector<uint32_t> states(kXeFitqV4TileLen);
            std::vector<uint16_t> f16(kXeFitqV4TileLen);
            std::vector<float> f32(kXeFitqV4TileLen);
            std::vector<int8_t> i8(kXeFitqV4TileLen);
            check(xefitq_v4_unpack_tile_n16(packed, state_bits, n16, false, states, f16, f32, i8),
                  "unpack_tile_n16 succeeds");
            for (int t = 0; t < kXeFitqV4TileLen; ++t) {
                check(f16[static_cast<size_t>(t)] == xefitq_v4_eval_cubic02_f16bits(states[static_cast<size_t>(t)], state_bits),
                      "unpack f16 matches eval_cubic02");
                check(i8[static_cast<size_t>(t)] == xefitq_v4_eval_3600_i8(states[static_cast<size_t>(t)], state_bits),
                      "unpack i8 matches eval_3600");
            }
        };
        check_ring(16);
        if (n16 >= kXeFitqV4B18MinN16) check_ring(18);

        // XEV4 v4.1 header roundtrip including 0xFF sentinel for n16 in [12, 23] and [88, 96].
        XeFitqV4Header h{};
        h.wire_ver_raw = kXeFitqV4WireVer41;
        h.wire_ver_u32 = kXeFitqV4WireVer41;
        h.n_out = 128; h.k_in = 256; h.n_pad = 128; h.k_pad = 256;
        h.state_bits = 16; h.n16 = n16;
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagZeroSlm3600;
        const auto words = make_xefitq_v4_header_words(h);
        const uint32_t enc = (words[9] >> 16) & 0xFFu;
        if (n16 >= kXeFitqV4InlineMinN16 && n16 <= kXeFitqV4InlineMaxN16) {
            check(enc == n16 - kXeFitqV4InlineMinN16, "hdr[9] inline n16-24 encoding");
        } else {
            check(enc == kXeFitqV4SentinelN16, "hdr[9] 0xFF sentinel for n16 in [12,23] or [88,96]");
        }
        XeFitqV4Header parsed{};
        std::string err;
        check(parse_xefitq_v4_header(words, parsed, &err), "v4.1 header roundtrip parse");
        check(parsed.n16 == n16 && parsed.p_extra == (n16 & 15u), "v4.1 parsed n16/p_extra exact");
    }
    check(eighth_count == 43u, "exactly 43 1/8-bpw rungs in [0.750, 6.000]");

    // XFTQ 1-byte bijection across all 256 byte values.
    for (uint32_t b = 0; b < 256u; ++b) {
        XeFitqV4Codebook cb{};
        uint32_t n16 = 0;
        const bool ok = xefitq_v4_decode_xftq_byte(static_cast<uint8_t>(b), cb, n16);
        const bool expect_ok = !((b & 3u) == 3u && (kXeFitqV4InlineMinN16 + (b >> 2)) > kXeFitqV4PairMaxN16);
        check(ok == expect_ok, "XFTQ byte decode codebook_id=3 <= 2.25 bpw gate");
        if (ok) {
            uint8_t re = 0;
            check(xefitq_v4_encode_xftq_byte(cb, n16, re) && re == static_cast<uint8_t>(b), "XFTQ 1-byte bijection");
        }
    }
}

void test_zipf_lmhead() {
    auto run_case = [&](uint32_t vocab, uint32_t num_tiers, bool nibble4) {
        std::vector<uint8_t> tiers(vocab);
        for (uint32_t v = 0; v < vocab; ++v) {
            tiers[v] = static_cast<uint8_t>((v * 7u + (v >> 4)) % num_tiers);
        }
        std::vector<uint16_t> bpw(num_tiers);
        for (uint32_t t = 0; t < num_tiers; ++t) bpw[t] = static_cast<uint16_t>(24u + 2u * (t % 16u));

        XeFitqZipfHeader hdr{};
        hdr.wire_ver_u32 = kXeFitqV4WireVer41;
        hdr.vocab_size = vocab;
        hdr.hidden_size = 240;
        hdr.k_pad = 256;
        hdr.num_tiers = num_tiers;
        hdr.block_size = 64;
        hdr.flags = (nibble4 ? kXez4FlagNibbleRowTier : 0u) | kXez4FlagHasRowOffset;

        const auto hwords = make_xefitq_zipf_header_words(hdr);
        XeFitqZipfHeader parsed{};
        std::string err;
        check(parse_xefitq_zipf_header(hwords, parsed, &err), "XEZ4 header roundtrip");

        const auto idx = XeFitqZipfIndex::build_from_assignments(
            parsed.vocab_size, parsed.hidden_size, parsed.k_pad, bpw, tiers, parsed.flags, parsed.block_size);
        check(idx.row_tier.size() == parsed.row_tier_bytes(), "XEZ4 row_tier packed byte size");
        check(idx.inv_perm.size() == vocab, "XEZ4 inv_perm size == vocab");
        check(idx.tier_offsets.back() == vocab, "XEZ4 tier_offsets[T] == vocab");

        // Verify O(1) lookup_row and inv_perm bijection on every single token across block boundaries!
        std::vector<uint8_t> seen(vocab, 0u);
        for (uint32_t tok = 0; tok < vocab; ++tok) {
            const auto loc = idx.lookup_row(tok);
            check(loc.tier == tiers[tok], "XEZ4 lookup_row tier matches");
            check(idx.inv_perm[loc.sorted_row] == tok, "XEZ4 inv_perm[sorted_row] == token_id");
            seen[loc.sorted_row] = 1u;
        }
        for (uint32_t s = 0; s < vocab; ++s) check(seen[s] == 1u, "XEZ4 sorted_row bijection");

        // Verify decode_embed_row_f32 runs cleanly on a packed tier payload.
        const uint32_t probe_tok = vocab - 13u;
        const auto loc = idx.lookup_row(probe_tok);
        const uint32_t n16 = idx.tier_bpw_n16[loc.tier];
        const uint32_t tier_rows = idx.tier_offsets[loc.tier + 1u] - idx.tier_offsets[loc.tier];
        std::vector<uint16_t> payload(size_t(tier_rows) * n16, 0x5A3Cu);
        std::vector<uint16_t> rscale(vocab, 0x3C00u);  // 1.0f
        std::vector<uint16_t> roff(vocab, 0x3800u);    // 0.5f
        std::vector<uint8_t> suh((hdr.k_pad + 7u) / 8u, 0xAAu);
        std::vector<float> out(hdr.k_pad, 0.0f);
        check(idx.decode_embed_row_f32(probe_tok, payload, rscale, roff, suh, out), "XEZ4 decode_embed_row_f32");
        bool finite_all = true;
        for (uint32_t k = 0; k < hdr.hidden_size; ++k) finite_all &= std::isfinite(out[k]);
        check(finite_all, "XEZ4 decoded embedding row finite");

        // Fail-closed corrupt prefix check.
        auto bad_prefix = idx.row_tier_block_prefix;
        bad_prefix[num_tiers] += 1u;
        std::string v_err;
        XeFitqZipfIndex bad_idx{};
        check(!bad_idx.init_from_tables(parsed, bpw, idx.tier_offsets, idx.row_tier, bad_prefix, &v_err),
              "XEZ4 rejects corrupt row_tier_block_prefix");
    };

    run_case(600u, 8u, true);   // 4-bit nibble row_tier (T <= 16)
    run_case(300u, 20u, false); // uint8 row_tier (T > 16)

    // Fail-closed: nibble flag with T > 16 must be rejected.
    XeFitqZipfHeader bad_h{};
    bad_h.vocab_size = 256; bad_h.hidden_size = 256; bad_h.k_pad = 256;
    bad_h.num_tiers = 17; bad_h.block_size = 256; bad_h.flags = kXez4FlagNibbleRowTier;
    XeFitqZipfHeader out_h{};
    std::string err;
    check(!parse_xefitq_zipf_header(make_xefitq_zipf_header_words(bad_h), out_h, &err),
          "XEZ4 rejects nibble_row_tier when num_tiers > 16");
}

void test_glm53_moe_slab_and_budget() {
    // Prove 0 B O_DIRECT pad for ALL 37 1/8-bpw rungs (and every 1/16 rung) on GLM-5.3!
    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        const auto shape = xefitq_glm53_expert_shape(n16);
        check(shape.total_tiles() == 98304ULL, "GLM-5.3 expert has 98,304 tiles");
        check(shape.raw_payload_bytes() == 48ULL * 4096ULL * n16, "GLM-5.3 raw_payload == 48 * 4096 * n16");
        check(xefitq_odirect_pad_bytes(shape.raw_payload_bytes()) == 0ULL, "GLM-5.3 0 B O_DIRECT pad");

        const auto layout = validate_odirect_slab(shape, 288u, 4096ULL * 16ULL);
        check(layout.zero_pad_odirect, "GLM-5.3 validate_odirect_slab zero_pad_odirect");
        check((layout.expert_file_offset(287u) % 4096ULL) == 0ULL, "GLM-5.3 expert 287 4 KiB aligned");
    }

    // Inline metadata breaks 4 KiB alignment (36,972 % 4096 == 108 => 3,988 B pad waste/expert).
    check(xefitq_odirect_pad_bytes(36972ULL) == 3988ULL, "Inline metadata wastes 3,988 B/expert");

    // Fail-closed misaligned offset, misaligned stride, and non-zero pad rejection!
    const auto s4 = xefitq_glm53_expert_shape(64u);
    check(throws_any([&] { (void)validate_odirect_slab(s4, 16u, 512ULL); }), "Rejects misaligned file_base_offset");
    check(throws_any([&] { (void)validate_odirect_slab(s4, 16u, 4096ULL, s4.raw_payload_bytes() + 512ULL); }),
          "Rejects misaligned expert_stride_bytes");
    check(throws_any([&] { (void)validate_odirect_slab(s4, 16u, 4096ULL, s4.raw_payload_bytes() + 4096ULL, true); }),
          "Rejects non-zero inter-expert padding when require_zero_pad=true");

    // Non-4KiB-multiple raw payload fails closed under require_zero_pad=true (256x256 => 3*256=768 tiles => 768*2*25=38400 % 4096 != 0).
    const XeFitqMoeExpertShape unaligned_shape{256u, 256u, 25u, true, true};
    check(xefitq_odirect_pad_bytes(unaligned_shape.raw_payload_bytes()) != 0ULL, "unaligned_shape has non-zero pad");
    check(throws_any([&] { (void)validate_odirect_slab(unaligned_shape, 4u, 4096ULL, 0ULL, true); }),
          "Rejects raw_payload % 4096 != 0 under require_zero_pad=true");

    // Separate RAM metadata arena roundtrip.
    XeFitqMoeMetaArena arena;
    arena.init(s4, 8u);
    XeFitqV4Header eh{};
    eh.n_out = 2048; eh.k_in = 4096; eh.n_pad = 2048; eh.k_pad = 4096; eh.n16 = 64;
    std::vector<uint8_t> suh_gu(4096u / 8u, 0x5Au), suh_dn(2048u / 8u, 0xA5u);
    std::vector<uint16_t> svh_g(2048u, 0x3C00u), svh_u(2048u, 0x3E00u), svh_d(4096u, 0x3A00u);
    arena.set_expert_meta(3u, eh, eh, eh, suh_gu, suh_dn, svh_g, svh_u, svh_d);
    check(arena.suh_gu_bytes(3u)[0] == 0x5Au && arena.suh_down_bytes(3u)[0] == 0xA5u, "RAM metadata arena roundtrip");

    // <= 2 GiB chunk planner + HostPinBudget + MoeHostTier guard.
    const uint64_t stride = s4.raw_payload_bytes(); // 12 MiB/expert at 4.0 bpw
    const auto chunks = plan_xefitq_pinned_slab_chunks(512u, stride); // 6 GiB -> 4 chunks <= 2 GiB
    check(chunks.size() >= 3u, "6 GiB slab splits into multiple <= 2 GiB chunks");
    uint32_t sum_slots = 0;
    for (const auto& c : chunks) {
        check(c.bytes <= kXeFitqMaxPinnedChunkBytes, "Every pinned chunk <= 2 GiB");
        check((c.bytes % 4096ULL) == 0ULL, "Every pinned chunk 4 KiB aligned");
        sum_slots += c.num_slots;
    }
    check(sum_slots == 512u, "Chunk planner covers all requested slots");

    HostPinBudget budget(128ULL << 20, 32ULL << 20, true); // 96 MiB usable
    {
        XeFitqMoeSlabBudgetGuard guard(budget, 64, 16u, stride, 0ULL, 32ULL << 20);
        check(guard.pinned_bytes() > 0 && guard.pinned_bytes() <= (96ULL << 20), "Budget guard respects HostPinBudget");
        check(guard.tier().slots() > 0, "Budget guard initializes MoeHostTier");
    }
    check(budget.used() == 0ULL, "RAII budget guard releases all pinned bytes on destruction");
}

void test_lora_involution_and_guards() {
    auto run_hdim = [&](uint32_t h_in, uint32_t h_out) {
        uint64_t rng = 0x1122334455667788ULL ^ (uint64_t(h_in) << 8) ^ h_out;
        auto randf = [&]() -> float {
            return static_cast<float>(static_cast<int32_t>(xorshift64(rng) & 0xFFFFu) - 32768) / 32768.0f;
        };
        const uint32_t K = 256u, N = 256u, R = 8u;
        const float alpha = 0.75f, lora_scale = 1.25f;

        std::vector<float> x(K), svh(N), A(R * K), B(N * R), base_rot(N);
        std::vector<uint8_t> suh_bit1(K / 8u, 0u);
        for (uint32_t k = 0; k < K; ++k) {
            x[k] = randf();
            if ((xorshift64(rng) & 1u) != 0u) suh_bit1[k >> 3] |= static_cast<uint8_t>(1u << (k & 7u));
        }
        for (uint32_t n = 0; n < N; ++n) {
            svh[n] = (randf() >= 0.0f ? 1.0f : -1.0f) * (0.5f + std::fabs(randf()));
            base_rot[n] = randf();
        }
        for (auto& v : A) v = randf();
        for (auto& v : B) v = randf();

        // x_rot = H_in(suh * x)
        std::vector<float> x_rot = x;
        xefitq_v4_apply_suh_bit1_f32(x_rot, suh_bit1);
        xefitq_v4_fwht_inplace_f32(x_rot, static_cast<int>(h_in));

        // base_final = svh * H_out(base_rot)
        std::vector<float> base_final = base_rot;
        xefitq_v4_fwht_inplace_f32(base_final, static_cast<int>(h_out));
        for (uint32_t n = 0; n < N; ++n) base_final[n] *= svh[n];

        // Unrotated ground truth: base_final + lora_scale * B @ (alpha * A @ x)
        std::vector<float> h_ref(R, 0.0f);
        for (uint32_t r = 0; r < R; ++r) {
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) s += double(A[r * K + k]) * double(x[k]);
            h_ref[r] = static_cast<float>(alpha * s);
        }
        std::vector<float> y_ref(N, 0.0f);
        for (uint32_t n = 0; n < N; ++n) {
            double s = base_final[n];
            for (uint32_t r = 0; r < R; ++r) s += double(lora_scale) * double(B[n * R + r]) * double(h_ref[r]);
            y_ref[n] = static_cast<float>(s);
        }

        const auto a_rot = precompute_xefitq_lora_a_rot_bit1(A, R, K, alpha, h_in, suh_bit1);
        const auto b_rot = precompute_xefitq_lora_b_rot(B, N, R, h_out, svh);

        // Mode 1: Input-only fusion (XE_XEFITQ_LORA_NO_DOUBLE=1, h_mode=0)
        const auto y_in = eval_xefitq_lora_merge_f32(base_final, x_rot, a_rot, B, svh, N, K, R, lora_scale, 0);
        // Mode 2: Double-fusion (default ON, h_mode=1 for H_16 or 2 for H_128)
        const int hm = (h_out == 16u) ? 1 : 2;
        const auto y_dbl = eval_xefitq_lora_merge_f32(base_rot, x_rot, a_rot, b_rot, svh, N, K, R, lora_scale, hm);

        float max_err_in = 0.0f, max_err_dbl = 0.0f;
        for (uint32_t n = 0; n < N; ++n) {
            max_err_in = std::max(max_err_in, std::fabs(y_in[n] - y_ref[n]));
            max_err_dbl = std::max(max_err_dbl, std::fabs(y_dbl[n] - y_ref[n]));
        }
        check(max_err_in < 1e-4f, "LoRA input-only involution parity (<1e-4)");
        check(max_err_dbl < 1e-4f, "LoRA double-fusion involution parity (<1e-4)");

        // Bit-exact scale == 0 short-circuit (ndiff = 0).
        const auto y_zero = eval_xefitq_lora_merge_f32(base_final, x_rot, a_rot, B, svh, N, K, R, 0.0f, 0);
        check(std::memcmp(y_zero.data(), base_final.data(), N * sizeof(float)) == 0,
              "LoRA lora_scale==0 bit-exact ndiff=0");
    };

    run_hdim(16u, 16u);
    run_hdim(128u, 128u);
    run_hdim(16u, 128u);

    // !has_down_lora guard and env flag routing.
    XeFitqV4EnvFlags env_def{};
    check(xefitq_can_fuse_silu_down(false, env_def), "can fuse SiLU*down without down LoRA");
    check(!xefitq_can_fuse_silu_down(true, env_def), "must NOT fuse SiLU*down when has_down_lora=true");
    XeFitqV4EnvFlags env_nf{}; env_nf.no_fuse = true;
    check(!xefitq_can_fuse_silu_down(false, env_nf), "XE_XEFITQ_NO_FUSE=1 disables SiLU*down fusion");

    XeFitqV4EnvFlags env_nodbl{}; env_nodbl.lora_no_double = true;
    check(select_xefitq_lora_mode(8u, 1.0f, 16u, false, env_def) == XeFitqLoraMode::DoubleFused, "default double-fusion");
    check(select_xefitq_lora_mode(8u, 1.0f, 16u, false, env_nodbl) == XeFitqLoraMode::InputOnly, "XE_XEFITQ_LORA_NO_DOUBLE=1");
    check(select_xefitq_lora_mode(8u, 0.0f, 16u, false, env_def) == XeFitqLoraMode::Disabled, "scale=0 disables LoRA");
}

void test_fail_closed_safetensors_detector() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_test_xefitq_v4_detect";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    auto make_hdr = [](uint32_t ver, uint32_t n16, uint32_t state_bits, XeFitqV4Codebook cb) {
        XeFitqV4Header h{};
        h.wire_ver_raw = ver;
        h.wire_ver_u32 = (ver == 4u) ? 40u : ver;
        h.n_out = 16; h.k_in = 256; h.n_pad = 16; h.k_pad = 256;
        h.state_bits = state_bits; h.n16 = n16; h.codebook = cb;
        return make_xefitq_v4_header_words(h);
    };

    auto run_detect = [&](const std::string& sub, const std::vector<StEntry>& entries,
                          const std::string& meta_json = "") -> XeFitqDetectResult {
        const auto d = tmp_dir / sub;
        std::filesystem::create_directories(d);
        write_safetensors_file(d / "model.safetensors", entries, meta_json);
        SafetensorsStore st;
        st.open_dir(d.string());
        return detect_xefitq_format(st);
    };

    // 1. Valid v4.0 checkpoint.
    {
        const auto hw = make_hdr(4u, 64u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        std::vector<uint16_t> pay(16u * 64u, 0u);
        const auto r = run_detect("valid_v40", {
            {"layers.0.q_proj.xefitq_v4.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.0.q_proj.xefitq_v4.payload", "U16", {16, 64}, to_bytes(pay.data(), pay.size())},
        });
        check(r.ok() && r.tag == QuantFormatTag::XeFitqV4 && r.wire_ver_u32 == 40u, "Detect valid v4.0");
    }

    // 2. Valid v4.1 checkpoint with 1/8 bpw + XEZ4 + 256-byte warped_lut_s8.
    {
        const auto hw = make_hdr(41u, 50u, 16u, XeFitqV4Codebook::XeTrellisV4B16); // 3.125 bpw
        std::vector<uint16_t> pay(16u * 50u, 0u);
        std::vector<int8_t> lut(256u, 0);
        XeFitqZipfHeader zh{};
        zh.wire_ver_u32 = 41u; zh.vocab_size = 64u; zh.hidden_size = 256u;
        zh.k_pad = 256u; zh.num_tiers = 4u; zh.block_size = 64u; zh.flags = kXez4FlagNibbleRowTier;
        const auto zw = make_xefitq_zipf_header_words(zh);
        const auto r = run_detect("valid_v41", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.0.q_proj.xefitq_v4p1.payload", "U16", {16, 50}, to_bytes(pay.data(), pay.size())},
            {"layers.0.q_proj.xefitq_v4.warped_lut_s8", "I8", {256}, to_bytes(lut.data(), lut.size())},
            {"embed_tokens.xefitq_v4p1_zipf.header", "U32", {8}, to_bytes(zw.data(), zw.size())},
        });
        check(r.ok() && r.tag == QuantFormatTag::XeFitqV4p1 && r.wire_ver_u32 == 41u &&
              r.has_zipf_lmhead && !r.zeroslm_3600, "Detect valid v4.1 + XEZ4 + warped_lut_s8");
    }

    // 3. Fail-closed: bad magic.
    {
        auto hw = make_hdr(41u, 64u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        hw[0] = 0xDEADBEEFu;
        const auto r = run_detect("bad_magic", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
        });
        check(!r.ok() && r.tag == QuantFormatTag::Unknown, "Fail-closed bad magic");
    }

    // 4. Fail-closed: unsupported wire version.
    {
        auto hw = make_hdr(41u, 64u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        hw[1] = 99u;
        const auto r = run_detect("bad_ver", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
        });
        check(!r.ok(), "Fail-closed unsupported wire_ver=99");
    }

    // 5. Fail-closed: mixed v4.0 + v4.1 in one checkpoint.
    {
        const auto hw0 = make_hdr(4u, 64u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        const auto hw1 = make_hdr(41u, 50u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        const auto r = run_detect("mixed_ver", {
            {"layers.0.q_proj.xefitq_v4.header", "U32", {12}, to_bytes(hw0.data(), hw0.size())},
            {"layers.0.k_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw1.data(), hw1.size())},
        });
        check(!r.ok(), "Fail-closed mixed wire_ver 40 vs 41");
    }

    // 6. Fail-closed: metadata claims XeFITQ without any header tensor.
    {
        std::vector<uint16_t> pay(16u * 64u, 0u);
        const auto r = run_detect("missing_hdr", {
            {"layers.0.q_proj.xefitq_v4.payload", "U16", {16, 64}, to_bytes(pay.data(), pay.size())},
        }, R"({"quant_method":"xefitq_v4p1"})");
        check(!r.ok(), "Fail-closed missing header tensor");
    }

    // 7. Fail-closed: legacy scalar *.packed_words.
    {
        std::vector<uint32_t> legacy(64u, 0u);
        const auto r = run_detect("legacy_packed_words", {
            {"layers.0.q_proj.packed_words", "U32", {64}, to_bytes(legacy.data(), legacy.size())},
        });
        check(!r.ok(), "Fail-closed legacy scalar packed_words rejection");
    }

    // 8. Fail-closed: codebook_id=3 at bpw > 2.25 & state_bits=18 at bpw < 3.0.
    {
        const auto hw_pair = make_hdr(41u, 48u, 16u, XeFitqV4Codebook::XePairV4);
        const auto r1 = run_detect("bad_pair_gate", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw_pair.data(), hw_pair.size())},
        });
        check(!r1.ok(), "Fail-closed codebook_id=3 forbidden at bpw > 2.25");

        const auto hw_b18 = make_hdr(41u, 40u, 18u, XeFitqV4Codebook::XeTrellisV4B18);
        const auto r2 = run_detect("bad_b18_gate", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw_b18.data(), hw_b18.size())},
        });
        check(!r2.ok(), "Fail-closed state_bits=18 forbidden at bpw < 3.0");
    }

    // 9. Fail-closed: bad warped_lut_s8 size & conflicting metadata quant_method.
    {
        const auto hw = make_hdr(41u, 64u, 16u, XeFitqV4Codebook::XeTrellisV4B16);
        std::vector<int8_t> bad_lut(1024u, 0);
        const auto r1 = run_detect("bad_lut_sz", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.0.q_proj.xefitq_v4.warped_lut_s8", "I8", {1024}, to_bytes(bad_lut.data(), bad_lut.size())},
        });
        check(!r1.ok(), "Fail-closed bad warped_lut_s8 byte size");

        const auto r2 = run_detect("bad_qmethod", {
            {"layers.0.q_proj.xefitq_v4p1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
        }, R"({"quant_method":"awq"})");
        check(!r2.ok(), "Fail-closed conflicting metadata quant_method");
    }

    std::filesystem::remove_all(tmp_dir);
}

void test_tp_slicing_and_routing() {
    XeFitqV4Header h{};
    h.magic = kKroqMagicKrq1;
    h.wire_ver_raw = 41u; h.wire_ver_u32 = 41u;
    h.n_out = 256u; h.k_in = 512u; h.n_pad = 256u; h.k_pad = 512u;
    h.state_bits = 16u; h.n16 = 64u; h.words_per_tile = 64u; h.n_tiles = 512u;
    h.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagZeroSlm3600V1;

    XeFitqV4SlicePlan row_r0{}, row_r1{}, col_r0{}, col_r1{};
    check(plan_xefitq_v4_shard_slice(h, {XeFitqV4ShardAxis::RowN, 0, 2}, row_r0), "plan RowN rank 0");
    check(plan_xefitq_v4_shard_slice(h, {XeFitqV4ShardAxis::RowN, 1, 2}, row_r1), "plan RowN rank 1");
    check(row_r0.row_begin == 0u && row_r0.row_count == 128u && row_r1.row_begin == 128u && row_r1.row_count == 128u,
          "TP RowN H_128 128-aligned split");

    check(plan_xefitq_v4_shard_slice(h, {XeFitqV4ShardAxis::ColK, 0, 2}, col_r0), "plan ColK rank 0");
    check(plan_xefitq_v4_shard_slice(h, {XeFitqV4ShardAxis::ColK, 1, 2}, col_r1), "plan ColK rank 1");
    check(col_r0.col_begin == 0u && col_r0.col_count == 256u && col_r1.col_begin == 256u && col_r1.col_count == 256u,
          "TP ColK 256-aligned split");

    std::vector<uint16_t> full_payload(size_t(h.n_tiles) * h.n16);
    for (size_t i = 0; i < full_payload.size(); ++i) full_payload[i] = static_cast<uint16_t>(i * 131u + 7u);
    std::vector<uint16_t> s0(col_r0.local_payload_bytes / 2u), s1(col_r1.local_payload_bytes / 2u);
    check(slice_xefitq_v4_payload_host(full_payload, col_r0, s0), "slice ColK rank 0");
    check(slice_xefitq_v4_payload_host(full_payload, col_r1, s1), "slice ColK rank 1");
    check(s0.size() + s1.size() == full_payload.size(), "TP ColK sliced payloads partition full payload");

    // Gemma-4 12B exact FP16 fallback under Auto, plus M-regime routing & env rollbacks.
    XeFitqV4EnvFlags env{};
    check(!xefitq_prefill_uses_int8(Exl3PrefillDtype::Auto, true), "Gemma-4 12B Auto -> exact FP16");
    check(xefitq_prefill_uses_int8(Exl3PrefillDtype::Auto, false), "Non-Gemma-4-12B Auto -> INT8");
    check(select_xefitq_v4_route(1, h, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DecodeM1, "M=1 -> DecodeM1");
    check(select_xefitq_v4_route(8, h, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DirectRegBatchXmx,
          "M=8 with H128Out k4 (default) -> fast DirectRegBatchXmx");
    check(select_xefitq_v4_route(24, h, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DirectRegBatchXmx,
          "M=24 with H128Out -> DirectRegBatchXmx");
    XeFitqV4EnvFlags env_nofuse{}; env_nofuse.no_fuse = true;
    check(select_xefitq_v4_route(8, h, Exl3PrefillDtype::Auto, false, env_nofuse) == XeFitqV4Route::DirectRegBatchXmx,
          "XE_KROQ_NO_FUSE=1 rolls back M=8 H128Out k4 -> DirectRegBatchXmx");
    for (int m_test : {2, 4, 8, 12, 16, 17, 24, 32}) {
        for (uint32_t n16_t : {28u, 32u, 42u, 48u, 56u, 64u, 72u, 80u}) {
            XeFitqV4Header hf = h;
            hf.n16 = n16_t;
            hf.ka = n16_t >> 4;
            hf.p_extra = n16_t & 15u;
            hf.mask16 = xefitq_v4_bresenham_mask16(hf.p_extra);
            hf.words_per_tile = n16_t;
            hf.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagZeroSlm3600V1;
            check(select_xefitq_v4_route(m_test, hf, Exl3PrefillDtype::Auto, false, env) ==
                  XeFitqV4Route::DirectRegBatchXmx,
                  "M=2..32 with H128Out routes default to fast DirectRegBatchXmx");
            check(select_xefitq_v4_route(m_test, hf, Exl3PrefillDtype::Auto, false, env_nofuse) ==
                  XeFitqV4Route::DirectRegBatchXmx,
                  "XE_KROQ_NO_FUSE=1 routes all H128Out M=2..32 to DirectRegBatchXmx");
        }
    }
    // KroQ v3 analytical FP16 cubic02 tensors (FLAG_ZEROSLM_3600=0) MUST route M in [2..32] to
    // DirectRegBatchXmxF16 and M > 32 to ExactFp16 (never s8 0x3600 LUT!).
    XeFitqV4Header h_f16_cubic = h;
    h_f16_cubic.flags = kXeFitqV4FlagUseH128Out;
    check(select_xefitq_v4_route(1, h_f16_cubic, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DecodeM1,
          "KRQ1 zeroslm_3600=0 M=1 -> DecodeM1");
    for (int m_f16 : {2, 4, 8, 16, 24, 32}) {
        for (uint32_t n16_f : {64u, 80u, 88u, 96u, 51u, 12u}) {
            XeFitqV4Header hfc = h_f16_cubic;
            hfc.n16 = n16_f;
            hfc.ka = n16_f >> 4;
            hfc.p_extra = n16_f & 15u;
            hfc.mask16 = xefitq_v4_bresenham_mask16(hfc.p_extra);
            hfc.words_per_tile = n16_f;
            const auto r = select_xefitq_v4_route(m_f16, hfc, Exl3PrefillDtype::Auto, false, env);
            check(r == XeFitqV4Route::DirectRegBatchXmxF16 && xefitq_v4_route_is_fp16(r),
                  "KRQ1 zeroslm_3600=0 M=2..32 B=16 -> DirectRegBatchXmxF16");
        }
    }
    for (int m_f16 : {33, 128, 512, 2048}) {
        const auto r = select_xefitq_v4_route(m_f16, h_f16_cubic, Exl3PrefillDtype::Auto, false, env);
        check(r == XeFitqV4Route::ExactFp16 && xefitq_v4_route_is_fp16(r),
              "KRQ1 zeroslm_3600=0 M>32 -> ExactFp16 (never s8 0x3600 LUT)");
    }
    XeFitqV4Header h_f16_b18 = h_f16_cubic;
    h_f16_b18.state_bits = 18u;
    check(select_xefitq_v4_route(8, h_f16_b18, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::ExactFp16,
          "KRQ1 zeroslm_3600=0 B=18 M=8 -> ExactFp16 (fail-closed)");
    check(select_xefitq_v4_route(8, h, Exl3PrefillDtype::Auto, true, env) == XeFitqV4Route::DirectRegBatchXmxF16,
          "Gemma-4 12B Auto M=8 -> DirectRegBatchXmxF16");
    {
        XeFitqV4EnvFlags env_nob_f16{}; env_nob_f16.no_batch_xmx = true;
        check(select_xefitq_v4_route(8, h_f16_cubic, Exl3PrefillDtype::Auto, false, env_nob_f16) == XeFitqV4Route::ExactFp16,
              "XE_XEFITQ_NO_BATCH_XMX=1 bypasses DirectRegBatchXmxF16 -> ExactFp16");
    }
    check(!xefitq_v4_route_is_fp16(XeFitqV4Route::DirectRegBatchXmx) &&
          !xefitq_v4_route_is_fp16(XeFitqV4Route::L2StripS8S8) &&
          xefitq_v4_route_is_fp16(XeFitqV4Route::ExactFp16) &&
          xefitq_v4_route_is_fp16(XeFitqV4Route::DirectRegBatchXmxF16),
          "xefitq_v4_route_is_fp16 predicate");
    check(xefitq_v4_l2_strip_n_f16(8192, 2048, 32, 16u << 20) == 4096,
          "B70 FP16 L2 strip width for N=8192 K=2048 at 16 MiB == 4096 (2 balanced strips)");
    check(xefitq_v4_l2_strip_n_f16(4096, 2048, 32, 16u << 20) == 4096,
          "B70 FP16 L2 strip width for N=4096 K=2048 at 16 MiB == 4096 (1 strip)");
    check(xefitq_v4_l2_strip_n_f16(8192, 2048, 20, 8u << 20) == 2048,
          "B580 FP16 L2 strip width for N=8192 K=2048 at 8 MiB == 2048 (4 balanced strips)");
    for (uint32_t n16_hi : {82u, 88u, 96u}) {
        XeFitqV4Header h_hi = h;
        h_hi.n16 = n16_hi;
        h_hi.ka = n16_hi >> 4;
        h_hi.p_extra = n16_hi & 15u;
        h_hi.mask16 = xefitq_v4_bresenham_mask16(h_hi.p_extra);
        h_hi.words_per_tile = n16_hi;
        check(select_xefitq_v4_route(8, h_hi, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DirectRegBatchXmx,
              "even n16 in [82..96] -> DirectRegBatchXmx");
    }
    XeFitqV4Header h_odd_hi = h;
    h_odd_hi.n16 = 81u;
    h_odd_hi.words_per_tile = 81u;
    check(select_xefitq_v4_route(8, h_odd_hi, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::L2StripS8S8,
          "odd n16=81 (>80) falls back to L2StripS8S8");
    XeFitqV4Header h_high = h;
    h_high.n16 = 98u;
    h_high.words_per_tile = 98u;
    check(select_xefitq_v4_route(8, h_high, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::L2StripS8S8,
          "even n16=98 (>96) falls back to L2StripS8S8");
    XeFitqV4Header h_b18 = h;
    h_b18.state_bits = 18u;
    check(select_xefitq_v4_route(8, h_b18, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::L2StripS8S8,
          "state_bits=18 falls back to L2StripS8S8");

    XeFitqV4Header h_no_h128 = h;
    h_no_h128.flags = kXeFitqV4FlagZeroSlm3600V1;
    check(select_xefitq_v4_route(8, h_no_h128, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::VerifyXmxM2_16,
          "M=8 without H128Out -> VerifyXmxM2_16");
    check(select_xefitq_v4_route(24, h_no_h128, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DirectRegBatchXmx,
          "M=24 without H128Out -> DirectRegBatchXmx");
    XeFitqV4Header h_k3_no_h128 = h_no_h128;
    h_k3_no_h128.n16 = 48u; h_k3_no_h128.ka = 3u; h_k3_no_h128.p_extra = 0u; h_k3_no_h128.mask16 = 0u; h_k3_no_h128.words_per_tile = 48u;
    check(select_xefitq_v4_route(8, h_k3_no_h128, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::VerifyXmxM2_16,
          "M=8 k3 without H128Out (M6 default-ON) -> VerifyXmxM2_16");
    check(select_xefitq_v4_route(8, h_k3_no_h128, Exl3PrefillDtype::Auto, false, env_nofuse) == XeFitqV4Route::DirectRegBatchXmx,
          "XE_KROQ_NO_FUSE=1 rolls back M=8 k3 without H128Out -> DirectRegBatchXmx");
    XeFitqV4Header h_padded = h_no_h128;
    h_padded.n_out = 32u;
    check(select_xefitq_v4_route(8, h_padded, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::DirectRegBatchXmx,
          "M=8 with n_out < n_pad -> DirectRegBatchXmx");
    check(select_xefitq_v4_route(128, h, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::L2StripS8S8, "M=128 -> L2StripS8S8");
    check(select_xefitq_v4_route(33, h, Exl3PrefillDtype::Auto, false, env) == XeFitqV4Route::L2StripS8S8, "M=33 -> L2StripS8S8");
    check(select_xefitq_v4_route(128, h, Exl3PrefillDtype::Auto, true, env) == XeFitqV4Route::ExactFp16, "Gemma-4 12B M=128 -> ExactFp16");

    XeFitqV4EnvFlags env_fp16{}; env_fp16.prefill_fp16 = true;
    check(select_xefitq_v4_route(128, h, Exl3PrefillDtype::Auto, false, env_fp16) == XeFitqV4Route::ExactFp16,
          "XE_XEFITQ_PREFILL_FP16=1 -> ExactFp16");
    XeFitqV4EnvFlags env_nob{}; env_nob.no_batch_xmx = true;
    check(select_xefitq_v4_route(8, h, Exl3PrefillDtype::Auto, false, env_nob) == XeFitqV4Route::VerifyXmxM2_16,
          "XE_XEFITQ_NO_BATCH_XMX=1 still routes M=8 H128Out k4 to VerifyXmxM2_16");
    check(select_xefitq_v4_route(24, h, Exl3PrefillDtype::Auto, false, env_nob) == XeFitqV4Route::L2StripS8S8,
          "XE_XEFITQ_NO_BATCH_XMX=1 bypasses DirectRegBatchXmx (M=24 H128Out -> L2StripS8S8)");
    check(select_xefitq_v4_route(24, h_no_h128, Exl3PrefillDtype::Auto, false, env_nob) == XeFitqV4Route::DirectRegM16_32,
          "XE_XEFITQ_NO_BATCH_XMX=1 M=24 without H128Out -> DirectRegM16_32");
    check(select_xefitq_v4_route(8, h_padded, Exl3PrefillDtype::Auto, false, env_nob) == XeFitqV4Route::L2StripS8S8,
          "XE_XEFITQ_NO_BATCH_XMX=1 M=8 with n_out < n_pad -> L2StripS8S8");
    XeFitqV4EnvFlags env_nov{}; env_nov.no_verify_xmx = true; env_nov.no_batch_xmx = true;
    check(select_xefitq_v4_route(8, h_no_h128, Exl3PrefillDtype::Auto, false, env_nov) == XeFitqV4Route::DirectRegM16_32,
          "XE_XEFITQ_NO_VERIFY_XMX=1 + NO_BATCH_XMX=1 -> DirectRegM16_32");
    XeFitqV4EnvFlags env_nov_only{}; env_nov_only.no_verify_xmx = true;
    check(select_xefitq_v4_route(8, h_no_h128, Exl3PrefillDtype::Auto, false, env_nov_only) == XeFitqV4Route::DirectRegBatchXmx,
          "XE_XEFITQ_NO_VERIFY_XMX=1 routes to DirectRegBatchXmx");
    check(select_xefitq_v4_route(8, h, Exl3PrefillDtype::Auto, false, env_nov_only) == XeFitqV4Route::DirectRegBatchXmx,
          "XE_XEFITQ_NO_VERIFY_XMX=1 routes H128Out M=8 to DirectRegBatchXmx");
}

void test_kroq_canonical_krq1_krz1_and_env_aliases() {
    // 1. Canonical KRQ1 endianness & forbidden reversed-magic rejection ("4VEX" == 0x34564558).
    check(kKroqMagicKrq1 == 0x3151524Bu, "KRQ1 magic == 0x3151524B LE");
    check(kKroqMagicKrz1 == 0x315A524Bu, "KRZ1 magic == 0x315A524B LE");
    check(kXeFitqV4MagicXev4 == 0x58455634u, "XEV4 legacy magic constant");
    check(is_kroq_linear_magic(kKroqMagicKrq1) && is_kroq_linear_magic(kXeFitqV4MagicXev4),
          "Dual linear magic accepts KRQ1 + legacy XEV4");
    check(!is_kroq_linear_magic(kKroqForbiddenMagic4Vex),
          "Fail-closed rejects forbidden 0x34564558 (4VEX) magic");
    check(is_kroq_zipf_magic(kKroqMagicKrz1) && is_kroq_zipf_magic(kXeFitqV4MagicXez4),
          "Dual Zipf magic accepts KRZ1 + legacy XEZ4");

    // 2. Canonical KRQ1 header roundtrip across ALL 37 1/8-bpw rungs (wire_ver=1 and compat wire_ver=41),
    //    including 0xFF extended sentinel for n16 in [88, 96] and FLAG_SUH_IS_FP16.
    for (uint32_t ver : {kKroqWireVer1, kXeFitqV4WireVer41}) {
        for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; n16 += 2u) {
            XeFitqV4Header h{};
            h.magic = kKroqMagicKrq1;
            h.wire_ver_raw = ver;
            h.wire_ver_u32 = ver;
            h.n_out = 128; h.k_in = 256; h.n_pad = 128; h.k_pad = 256;
            h.state_bits = 16; h.n16 = n16;
            h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
            h.flags = kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
            const auto words = make_kroq_v1_header_words(h);
            check(words[0] == kKroqMagicKrq1 && words[1] == ver, "KRQ1 header magic & wire_ver");
            XeFitqV4Header parsed{};
            std::string err;
            check(parse_xefitq_v4_header(words, parsed, &err), "KRQ1 header parse roundtrip");
            check(parsed.is_canonical_kroq() && std::strcmp(parsed.magic_name(), "KRQ1") == 0,
                  "KRQ1 parsed is_canonical_kroq & magic_name");
            check(parsed.n16 == n16 && parsed.p_extra == (n16 & 15u), "KRQ1 parsed 1/8-bpw n16 exact");
            check(parsed.zeroslm_3600(), "KRQ1 bit-6 zero-SLM 0x3600 flag decoded");
            check(parsed.suh_is_fp16(), "KRQ1 FLAG_SUH_IS_FP16 decoded");
        }
    }

    // Forbidden 0x34564558 header must fail closed.
    {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1; h.wire_ver_raw = 1u; h.wire_ver_u32 = 1u;
        h.n_out = 16; h.k_in = 256; h.n_pad = 16; h.k_pad = 256;
        h.state_bits = 16; h.n16 = 64; h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        auto bad = make_kroq_v1_header_words(h);
        bad[0] = kKroqForbiddenMagic4Vex;
        XeFitqV4Header out{};
        std::string err;
        check(!parse_xefitq_v4_header(bad, out, &err), "parse_xefitq_v4_header rejects 0x34564558");
    }

    // 3. Canonical KRZ1 12-word (48 B) headers (wire_ver=1 & wire_ver=41) + 8-word compact KRZ1.
    for (uint32_t ver : {kKroqWireVer1, kXeFitqV4WireVer41}) {
        XeFitqZipfHeader zh{};
        zh.magic = kKroqMagicKrz1;
        zh.wire_ver_u32 = ver;
        zh.vocab_size = 512u;
        zh.hidden_size = 240u;
        zh.k_pad = 256u;
        zh.num_tiers = 8u;
        zh.block_size = 64u;
        zh.state_bits = 16u;
        zh.flags = kXez4FlagNibbleRowTier | kXez4FlagHasRowOffset | kXez4FlagZeroSlm3600 | kXez4FlagRealTrellis;
        const auto w12 = make_kroq_zipf_header_words(zh);
        check(w12[0] == kKroqMagicKrz1 && w12[1] == ver, "KRZ1 12-word magic & wire_ver");

        XeFitqZipfHeader parsed{};
        std::string err;
        check(parse_xefitq_zipf_header(w12.data(), w12.size(), parsed, &err), "KRZ1 12-word parse");
        check(parsed.is_canonical_kroq() && std::strcmp(parsed.magic_name(), "KRZ1") == 0, "KRZ1 canonical flags");
        check(parsed.nibble_row_tier() && parsed.has_row_offset() && parsed.zeroslm_3600() && parsed.real_trellis(),
              "KRZ1 normalized flags incl. REAL_TRELLIS");

        // O(1) Zipf index & bijection using the parsed KRZ1 header.
        std::vector<uint8_t> tiers(zh.vocab_size);
        for (uint32_t v = 0; v < zh.vocab_size; ++v) tiers[v] = static_cast<uint8_t>((v * 5u + (v >> 3)) % zh.num_tiers);
        std::vector<uint16_t> bpw = {48, 44, 40, 36, 32, 30, 28, 24};
        const auto idx = XeFitqZipfIndex::build_from_assignments(
            parsed.vocab_size, parsed.hidden_size, parsed.k_pad, bpw, tiers, parsed.flags, parsed.block_size);
        for (uint32_t tok = 0; tok < zh.vocab_size; ++tok) {
            const auto loc = idx.lookup_row(tok);
            check(loc.tier == tiers[tok] && idx.inv_perm[loc.sorted_row] == tok, "KRZ1 O(1) lookup bijection");
        }
    }
    // 8-word compact KRZ1 also parses cleanly.
    {
        XeFitqZipfHeader zh{};
        zh.magic = kKroqMagicKrz1; zh.wire_ver_u32 = kKroqWireVer1;
        zh.vocab_size = 256u; zh.hidden_size = 256u; zh.k_pad = 256u;
        zh.num_tiers = 4u; zh.block_size = 64u; zh.flags = kXez4FlagNibbleRowTier;
        const auto w8 = make_xefitq_zipf_header_words(zh);
        XeFitqZipfHeader parsed{};
        std::string err;
        check(parse_xefitq_zipf_header(w8, parsed, &err) && parsed.is_canonical_kroq(), "KRZ1 8-word compact parse");
    }

    // 4. Safetensors detector on canonical .kroq_v1.* + KRQ1 + 12-word KRZ1 + kroq_version metadata.
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_test_kroq_krq1_detect";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);

        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1; h.wire_ver_raw = kKroqWireVer1; h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = 16; h.k_in = 256; h.n_pad = 16; h.k_pad = 256;
        h.state_bits = 16; h.n16 = 50; // 3.125 bpw (1/8 grid)
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagZeroSlm3600V1;
        const auto hw = make_kroq_v1_header_words(h);
        std::vector<uint16_t> stream(16u * 50u, 0u);

        XeFitqZipfHeader zh{};
        zh.magic = kKroqMagicKrz1; zh.wire_ver_u32 = kKroqWireVer1;
        zh.vocab_size = 64u; zh.hidden_size = 256u; zh.k_pad = 256u;
        zh.num_tiers = 4u; zh.block_size = 64u; zh.flags = kXez4FlagNibbleRowTier | kXez4FlagZeroSlm3600;
        const auto zw = make_kroq_zipf_header_words(zh);

        write_safetensors_file(tmp_dir / "model.safetensors", {
            {"layers.0.q_proj.kroq_v1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.0.q_proj.kroq_v1.stream", "U16", {16, 50}, to_bytes(stream.data(), stream.size())},
            {"embed_tokens.kroq_v1_zipf.header", "U32", {12}, to_bytes(zw.data(), zw.size())},
        }, R"({"kroq_version":"1.0","quant_method":"kroq","format":"kroq_v1"})");

        SafetensorsStore st;
        st.open_dir(tmp_dir.string());
        const auto det = detect_xefitq_format(st);
        check(det.ok() && det.tag == QuantFormatTag::XeFitqV4p1 && det.is_canonical_kroq,
              "Detect canonical KroQ KRQ1+KRZ1 checkpoint");
        check(det.has_zipf_lmhead && det.zeroslm_3600 && det.wire_magic == "KRQ1",
              "Canonical KroQ detection sets has_zipf_lmhead, zeroslm_3600, wire_magic=KRQ1");
        check(std::string(quant_format_display_name(det)) == "KroQ (KRQ1+KRZ1)",
              "quant_format_display_name returns KroQ (KRQ1+KRZ1)");
        check(find_kroq_linear_header_key(st, "layers.0.q_proj") == "layers.0.q_proj.kroq_v1.header",
              "find_kroq_linear_header_key finds .kroq_v1.header");
        check(find_kroq_zipf_header_key(st, "embed_tokens") == "embed_tokens.kroq_v1_zipf.header",
              "find_kroq_zipf_header_key finds .kroq_v1_zipf.header");
        std::filesystem::remove_all(tmp_dir);
    }

    // 5. Clean XE_KROQ_* env aliases alongside legacy XE_XEFITQ_* env vars.
    {
        auto clear_all = []() {
            for (const char* k : {"XE_KROQ_NO_FUSE", "XE_XEFITQ_NO_FUSE",
                                  "XE_KROQ_NO_VERIFY_XMX", "XE_XEFITQ_NO_VERIFY_XMX",
                                  "XE_KROQ_PREFILL_FP16", "XE_XEFITQ_PREFILL_FP16",
                                  "XE_KROQ_LORA_NO_DOUBLE", "XE_XEFITQ_LORA_NO_DOUBLE"}) {
                ::unsetenv(k);
            }
        };
        clear_all();
        ::setenv("XE_KROQ_NO_FUSE", "1", 1);
        ::setenv("XE_KROQ_PREFILL_FP16", "1", 1);
        const auto f1 = read_xefitq_v4_env_flags();
        check(f1.no_fuse && f1.prefill_fp16 && !f1.no_verify_xmx && !f1.lora_no_double,
              "XE_KROQ_* aliases activate rollback flags");

        clear_all();
        ::setenv("XE_XEFITQ_NO_VERIFY_XMX", "1", 1);
        ::setenv("XE_XEFITQ_LORA_NO_DOUBLE", "1", 1);
        const auto f2 = read_xefitq_v4_env_flags();
        check(!f2.no_fuse && !f2.prefill_fp16 && f2.no_verify_xmx && f2.lora_no_double,
              "Legacy XE_XEFITQ_* env vars still work");
        clear_all();
    }
}

void test_kroq_wire_contract_and_scale_folding() {
    // 1. Canonical KRQ1 flags bits 0..11 separation:
    //    - bit 5 (MOE_4K_SLAB) must NOT trigger zeroslm_3600() on KRQ1 (only bit 6 does);
    //    - legacy XEV4 retains bit-5 compat for zeroslm_3600();
    //    - FLAG_SUH_IS_FP16=1 with FLAG_USED_FP16_SQ=0 sets suh_is_fp16() without used_fp16_sq().
    {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1; h.wire_ver_raw = kKroqWireVer1; h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = 16; h.k_in = 256; h.n_pad = 16; h.k_pad = 256;
        h.state_bits = 16; h.n16 = 64; h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagMoe4kSlab | kXeFitqV4FlagSuhIsFp16 | kXeFitqV4FlagLeverFOpt |
                  kXeFitqV4FlagA8BiasCal | kXeFitqV4FlagMoeRouterMckp | kXeFitqV4FlagFracBresenham;
        const auto w = make_kroq_v1_header_words(h);
        XeFitqV4Header p{};
        std::string err;
        check(parse_xefitq_v4_header(w, p, &err), "KRQ1 canonical flags parse");
        check(p.moe_4k_slab() && !p.zeroslm_3600(), "KRQ1 bit-5 MOE_4K_SLAB does NOT alias zeroslm_3600");
        check(p.suh_is_fp16() && !p.used_fp16_sq(), "FLAG_SUH_IS_FP16=1 && FLAG_USED_FP16_SQ=0 -> suh_is_fp16()");
        check(p.lever_f_opt() && p.a8_bias_cal() && p.moe_router_mckp() && p.frac_bresenham(),
              "KRQ1 canonical flag bits 7,8,9,11 decode cleanly");

        // Legacy XEV4 bit-5 compat.
        XeFitqV4Header leg = h;
        leg.magic = kXeFitqV4MagicXev4;
        leg.wire_ver_raw = kXeFitqV4WireVer41;
        leg.wire_ver_u32 = kXeFitqV4WireVer41;
        leg.flags = kXeFitqV4FlagZeroSlm3600;
        const auto wl = make_xefitq_v4_header_words(leg);
        XeFitqV4Header pl{};
        check(parse_xefitq_v4_header(wl, pl, &err) && pl.zeroslm_3600(),
              "Legacy XEV4 bit-5 still triggers zeroslm_3600() for backward compat");
    }

    // 2. g_scale (= 0.25f) & non-unit s_row folding into svh_f16 (single-application parity + FP16 overflow/underflow).
    {
        constexpr uint32_t N = 16u;
        constexpr uint32_t K = 256u;
        constexpr uint32_t n16 = 64u; // 4.0 bpw
        constexpr float g_scale = 0.25f;
        const uint32_t n_tiles = N * (K / 256u);

        uint64_t rng = 0x51A1EF01D2026ULL;
        std::vector<uint16_t> payload(size_t(n_tiles) * n16);
        for (auto& w16 : payload) w16 = static_cast<uint16_t>(xorshift64(rng) & 0xFFFFu);
        std::vector<uint8_t> suh_bit1(K / 8u);
        for (auto& b : suh_bit1) b = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);

        std::vector<uint16_t> raw_svh(N);
        std::vector<float> s_row_f32(N);
        for (uint32_t r = 0; r < N; ++r) {
            const float sign = ((r & 1u) != 0u) ? -1.0f : 1.0f;
            raw_svh[r] = xefitq_v4_f32_to_fp16_rne(sign * (0.75f + 0.05f * static_cast<float>(r)));
            s_row_f32[r] = 0.5f + 0.125f * static_cast<float>(r % 7u);
        }

        std::vector<uint16_t> folded_svh(N, 0u);
        std::string ferr;
        const auto fold_res = fold_xefitq_v4_scales_into_svh(raw_svh, s_row_f32, g_scale, folded_svh, &ferr);
        check(fold_res.folded_all && fold_res.residual_g_scale == 1.0f,
              "fold_xefitq_v4_scales_into_svh succeeds for g_scale=0.25 + non-unit s_row");

        std::vector<float> x(K);
        for (uint32_t k = 0; k < K; ++k) {
            x[k] = static_cast<float>(static_cast<int>(xorshift64(rng) % 201u) - 100) * 0.02f;
        }
        std::vector<float> work_x(K, 0.0f);
        std::vector<float> y_ref(N, 0.0f);
        std::vector<float> y_folded(N, 0.0f);
        check(xefitq_v4_decode_linear_matvec_f32(
                  payload, N, K, 16, n16, x, work_x, suh_bit1, {},
                  XeFitqV4HMode::H128, XeFitqV4HMode::Identity, raw_svh, s_row_f32,
                  N, g_scale, /*use_3600_i8=*/true, y_ref),
              "reference matvec with g_scale=0.25 + non-unit s_row");
        check(xefitq_v4_decode_linear_matvec_f32(
                  payload, N, K, 16, n16, x, work_x, suh_bit1, {},
                  XeFitqV4HMode::H128, XeFitqV4HMode::Identity, folded_svh, {},
                  N, /*g_scale=*/1.0f, /*use_3600_i8=*/true, y_folded),
              "folded matvec with g_scale=1.0 + empty s_row");

        float max_diff = 0.0f;
        float max_ref = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            max_diff = std::max(max_diff, std::fabs(y_ref[r] - y_folded[r]));
            max_ref = std::max(max_ref, std::fabs(y_ref[r]));
        }
        check(max_ref > 1e-3f && max_diff <= std::max(1e-3f, 2e-3f * max_ref),
              "Folded svh (g_scale=1, s_row={}) matches reference (g_scale=0.25, non-unit s_row) within FP16 tol");

        // Fail-closed FP16 overflow & underflow guards.
        std::vector<uint16_t> ov_svh(N, 0u);
        const auto ov = fold_xefitq_v4_scales_into_svh(raw_svh, s_row_f32, 100000.0f, ov_svh, &ferr);
        check(!ov.folded_all, "fold_xefitq_v4_scales_into_svh fails closed on FP16 overflow");
        std::vector<uint16_t> uf_svh(N, 0u);
        const auto uf = fold_xefitq_v4_scales_into_svh(raw_svh, s_row_f32, 1e-6f, uf_svh, &ferr);
        check(!uf.folded_all, "fold_xefitq_v4_scales_into_svh fails closed on FP16 underflow");
    }

    // 3. Bit-1 suh polarity (bit==1 => -1.0f, bit==0 => +1.0f) & FP16 suh -> BF16 materialization.
    {
        const std::vector<uint8_t> bits = {0xAAu, 0x55u, 0x0Fu, 0xF0u}; // 32 bits
        const auto bf16 = materialize_xefitq_suh_bf16_from_bit1(bits, 32u);
        check(bf16.size() == 32u, "materialize_xefitq_suh_bf16_from_bit1 length");
        for (uint32_t k = 0; k < 32u; ++k) {
            const bool is_neg = (((bits[k >> 3] >> (k & 7u)) & 1u) != 0u);
            const uint16_t expect = is_neg ? 0xBF80u : 0x3F80u;
            check(bf16[k] == expect, "bit-1 suh BF16 polarity: bit==1 => -1.0f (0xBF80), bit==0 => +1.0f (0x3F80)");
        }

        const std::vector<uint16_t> suh_f16 = {
            xefitq_v4_f32_to_fp16_rne(1.5f),
            xefitq_v4_f32_to_fp16_rne(-0.75f),
            xefitq_v4_f32_to_fp16_rne(2.25f),
            xefitq_v4_f32_to_fp16_rne(-3.5f),
        };
        const auto bf16_f = materialize_xefitq_suh_bf16_from_fp16(suh_f16);
        check(bf16_f.size() == 4u &&
              bf16_f[0] == xefitq_v4_f32_to_bf16_rne(1.5f) &&
              bf16_f[1] == xefitq_v4_f32_to_bf16_rne(-0.75f) &&
              bf16_f[2] == xefitq_v4_f32_to_bf16_rne(2.25f) &&
              bf16_f[3] == xefitq_v4_f32_to_bf16_rne(-3.5f),
              "materialize_xefitq_suh_bf16_from_fp16 exact BF16 RNE conversion");
    }

    // 4. KRZ1 Zipf loader: block_size=64, U32 & U64 tier_offsets, REAL_TRELLIS, strict tv.nbytes bounds checks.
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_test_kroq_krz1_bounds";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);

        constexpr uint32_t V = 128u;
        constexpr uint32_t H = 256u;
        constexpr uint32_t T = 4u;
        const std::vector<uint16_t> bpw = {48u, 40u, 32u, 24u};
        std::vector<uint8_t> tiers(V);
        for (uint32_t v = 0; v < V; ++v) tiers[v] = static_cast<uint8_t>((v * 3u + (v >> 2)) % T);

        const uint32_t zflags = kXez4FlagZeroSlm3600 | kXez4FlagNibbleRowTier | kXez4FlagRealTrellis;
        const auto idx = XeFitqZipfIndex::build_from_assignments(V, H, H, bpw, tiers, zflags, /*block_size=*/64u);
        XeFitqZipfHeader zh = idx.hdr;
        zh.magic = kKroqMagicKrz1;
        zh.wire_ver_u32 = kKroqWireVer1;
        const auto zw = make_kroq_zipf_header_words(zh);

        std::vector<uint16_t> row_scale(V, xefitq_v4_f32_to_fp16_rne(1.25f));
        std::vector<uint8_t> suh_bit1(H / 8u, 0xA5u);
        uint64_t rng = 0x9988776655443322ULL;
        std::vector<std::vector<uint16_t>> tier_streams(T);
        for (uint32_t t = 0; t < T; ++t) {
            tier_streams[t].resize(idx.tier_payload_bytes(t) / sizeof(uint16_t));
            for (auto& w16 : tier_streams[t]) w16 = static_cast<uint16_t>(xorshift64(rng) & 0xFFFFu);
        }

        auto make_entries = [&](bool use_u64_offsets,
                                const std::vector<uint32_t>* override_prefix = nullptr,
                                const std::vector<uint8_t>* override_row_tier = nullptr) {
            std::vector<StEntry> es;
            es.push_back({"embed_tokens.kroq_v1_zipf.header", "U32", {12}, to_bytes(zw.data(), zw.size())});
            es.push_back({"embed_tokens.kroq_v1_zipf.tier_bpw_n16", "U16", {T}, to_bytes(bpw.data(), bpw.size())});
            if (use_u64_offsets) {
                std::vector<uint64_t> off64(idx.tier_offsets.begin(), idx.tier_offsets.end());
                es.push_back({"embed_tokens.kroq_v1_zipf.tier_offsets", "U64", {T + 1u},
                              to_bytes(off64.data(), off64.size())});
            } else {
                es.push_back({"embed_tokens.kroq_v1_zipf.tier_offsets", "U32", {T + 1u},
                              to_bytes(idx.tier_offsets.data(), idx.tier_offsets.size())});
            }
            const auto& rt = override_row_tier ? *override_row_tier : idx.row_tier;
            es.push_back({"embed_tokens.kroq_v1_zipf.row_tier", "U8", {rt.size()},
                          to_bytes(rt.data(), rt.size())});
            const auto& bp = override_prefix ? *override_prefix : idx.row_tier_block_prefix;
            es.push_back({"embed_tokens.kroq_v1_zipf.row_tier_block_prefix", "U32", {bp.size()},
                          to_bytes(bp.data(), bp.size())});
            es.push_back({"embed_tokens.kroq_v1_zipf.row_scale", "F16", {V}, to_bytes(row_scale.data(), row_scale.size())});
            es.push_back({"embed_tokens.kroq_v1_zipf.suh_bit1", "U8", {H / 8u}, to_bytes(suh_bit1.data(), suh_bit1.size())});
            for (uint32_t t = 0; t < T; ++t) {
                es.push_back({"embed_tokens.kroq_v1_zipf.tier_" + std::to_string(t) + ".stream", "U16",
                              {tier_streams[t].size()},
                              to_bytes(tier_streams[t].data(), tier_streams[t].size())});
            }
            return es;
        };

        auto load_case = [&](const std::string& name, const std::vector<StEntry>& es,
                             XeFitqZipfHostData& out, std::string& err) -> bool {
            const auto d = tmp_dir / name;
            std::filesystem::create_directories(d);
            write_safetensors_file(d / "model.safetensors", es, R"({"kroq_version":"1.0","quant_method":"kroq"})");
            SafetensorsStore st;
            st.open_dir(d.string());
            return load_xefitq_zipf_from_store(
                st, "embed_tokens", static_cast<int>(V), static_cast<int>(H), out, &err);
        };

        // 4a. Valid U32 tier_offsets + Valid U64 tier_offsets produce bit-identical decoded rows.
        XeFitqZipfHostData z32{}, z64{};
        std::string err32, err64;
        check(load_case("ok_u32", make_entries(false), z32, err32), "KRZ1 load with U32 tier_offsets succeeds");
        check(load_case("ok_u64", make_entries(true), z64, err64), "KRZ1 load with U64 tier_offsets succeeds");
        check(z32.index.hdr.block_size == 64u && z32.index.hdr.real_trellis() &&
                  z64.index.hdr.block_size == 64u && z64.index.hdr.real_trellis(),
              "KRZ1 loaded block_size==64 and real_trellis==true");
        std::vector<float> r32(H), r64(H);
        for (uint32_t tok = 0; tok < V; ++tok) {
            const uint8_t t = z32.index.get_row_tier(tok);
            const size_t tw = z32.index.tier_payload_bytes(t) / sizeof(uint16_t);
            check(z32.index.decode_embed_row_f32(tok, std::span<const uint16_t>(z32.payload_all.data() + z32.tier_payload_off[t], tw),
                                                 z32.row_scale, z32.row_offset, z32.suh_bit1, r32),
                  "KRZ1 U32 decode row");
            check(z64.index.decode_embed_row_f32(tok, std::span<const uint16_t>(z64.payload_all.data() + z64.tier_payload_off[t], tw),
                                                 z64.row_scale, z64.row_offset, z64.suh_bit1, r64),
                  "KRZ1 U64 decode row");
            check(r32 == r64, "KRZ1 U32 and U64 tier_offsets decode bit-identically");
        }

        // 4b. Fail-closed bounds checks (must reject BEFORE read_tensor — zero ASan heap OOB).
        {
            // Undersized block_prefix (e.g., block=256 table against block=64 header).
            std::vector<uint32_t> small_bp(T, 0u);
            XeFitqZipfHostData bad{};
            std::string berr;
            check(!load_case("bad_bp_small", make_entries(false, &small_bp), bad, berr),
                  "Fail-closed rejects undersized row_tier_block_prefix (block=256 vs block=64)");

            // Oversized block_prefix (previously caused heap buffer overflow!).
            std::vector<uint32_t> big_bp(idx.row_tier_block_prefix.size() * 4u, 0u);
            check(!load_case("bad_bp_big", make_entries(false, &big_bp), bad, berr),
                  "Fail-closed rejects oversized row_tier_block_prefix without heap OOB");

            // Oversized row_tier.
            std::vector<uint8_t> big_rt(idx.row_tier.size() * 2u, 0u);
            check(!load_case("bad_rt_big", make_entries(false, nullptr, &big_rt), bad, berr),
                  "Fail-closed rejects oversized row_tier without heap OOB");
        }

        std::filesystem::remove_all(tmp_dir);
    }
}

struct CpuMockXeFitqV4View {
    XeFitqV4Header hdr{};
    XeFitqV4SlicePlan slice{};
    void* d_payload = nullptr;
    size_t payload_bytes = 0;
    void* d_suh_bit1 = nullptr;
    size_t suh_bit1_bytes = 0;
    void* d_suh_f16 = nullptr;
    size_t suh_f16_bytes = 0;
    void* d_suh_bf16 = nullptr;
    size_t suh_bf16_bytes = 0;
    void* d_svh_f16 = nullptr;
    size_t svh_f16_bytes = 0;
    void* d_s_row = nullptr;
    size_t s_row_bytes = 0;
    void* d_warped_lut_s8 = nullptr;
    size_t warped_lut_bytes = 0;
    float g_scale = 1.0f;
    float raw_g_scale = 1.0f;
    bool scales_folded_into_svh = false;
    XeFitqV4HMode h_in = XeFitqV4HMode::H16;
    XeFitqV4HMode h_out = XeFitqV4HMode::H16;
};

void test_glm5_slab_kroq_promotion_and_view_binding() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_test_glm5_kroq_slab_view";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 256u;
    constexpr uint32_t n16 = 50u; // 3.125 bpw (1/8-bpw grid)
    constexpr uint32_t n_tiles = N * (K / 256u);
    constexpr float g_scale = 0.25f;

    uint64_t rng = 0x61A551AB2026ULL;
    std::vector<uint16_t> payload(size_t(n_tiles) * n16);
    for (auto& w16 : payload) w16 = static_cast<uint16_t>(xorshift64(rng) & 0xFFFFu);
    std::vector<uint8_t> suh_bit1(K / 8u);
    for (auto& b : suh_bit1) b = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
    std::vector<uint16_t> suh_f16(K);
    for (uint32_t k = 0; k < K; ++k) {
        const float v = ((k & 1u) ? -1.0f : 1.0f) * (0.5f + 0.0625f * static_cast<float>(k % 17u));
        suh_f16[k] = xefitq_v4_f32_to_fp16_rne(v);
    }
    std::vector<uint16_t> raw_svh(N);
    std::vector<float> s_row(N);
    for (uint32_t r = 0; r < N; ++r) {
        const float sign = ((r & 1u) != 0u) ? -1.0f : 1.0f;
        raw_svh[r] = xefitq_v4_f32_to_fp16_rne(sign * (0.75f + 0.01f * static_cast<float>(r % 13u)));
        s_row[r] = 0.5f + 0.125f * static_cast<float>(r % 7u);
    }

    // 1. Canonical KRQ1 (wire_ver=1, bit-1 suh, H_128 out, s_row + g_scale=0.25) cold-slot promotion.
    {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = kKroqWireVer1;
        h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = N; h.k_in = K; h.n_pad = N; h.k_pad = K;
        h.state_bits = 16u; h.n16 = n16;
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagMoe4kSlab | kXeFitqV4FlagZeroSlm3600V1 |
                  kXeFitqV4FlagUseH128Out | kXeFitqV4FlagHasSRow | kXeFitqV4FlagHasGScale;
        const auto hw = make_kroq_v1_header_words(h);

        const auto d = tmp_dir / "bit1_folded";
        std::filesystem::create_directories(d);
        write_safetensors_file(d / "model.safetensors", {
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.stream", "U16", {n_tiles, n16}, to_bytes(payload.data(), payload.size())},
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.suh_bit1", "U8", {K / 8u}, to_bytes(suh_bit1.data(), suh_bit1.size())},
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.svh", "F16", {N}, to_bytes(raw_svh.data(), raw_svh.size())},
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.s_row", "F32", {N}, to_bytes(s_row.data(), s_row.size())},
            {"layers.3.mlp.experts.7.gate_proj.kroq_v1.g_scale", "F32", {1}, to_bytes(&g_scale, 1u)},
        }, R"({"kroq_version":"1.0","quant_method":"kroq","format":"kroq_v1"})");

        SafetensorsStore st;
        st.open_dir(d.string());
        const uint64_t max_w = 65536u;
        const uint64_t max_aux = 4096u;
        auto prep = prepare_xefitq_v4_slab_proj_meta(
            st, "layers.3.mlp.experts.7.gate_proj", N, K, max_w, max_aux, XeFitqV4HMode::H16);
        check(prep.meta.hdr.magic == kKroqMagicKrq1 && prep.meta.hdr.wire_ver_raw == kKroqWireVer1,
              "GLM-5 slab prep populates KRQ1 magic and wire_ver=1");
        check(prep.meta.hdr.n_pad == N && prep.meta.hdr.k_pad == K && prep.meta.hdr.n16 == n16,
              "GLM-5 slab prep populates n_pad, k_pad, n16");
        check(prep.meta.hdr.use_h128_out() && prep.meta.hdr.zeroslm_3600() && !prep.meta.hdr.suh_is_fp16(),
              "GLM-5 slab prep populates header flags");
        check(prep.meta.h_in == XeFitqV4HMode::H16 && prep.meta.h_out == XeFitqV4HMode::H128,
              "GLM-5 slab prep populates h_in=H16 and h_out=H128");
        check(prep.meta.raw_g_scale == g_scale && prep.s_row.size() == N && !prep.meta.scales_folded_into_svh,
              "GLM-5 slab prep reads raw_g_scale and s_row prior to finalize");

        // Stage into a single contiguous slab slot buffer matching GLM-5 expert_slab layout.
        const uint64_t off_w = 0u;
        const uint64_t off_aux = off_w + max_w;
        const uint64_t off_svh = off_aux + max_aux;
        const uint64_t off_suh_bf16 = off_svh + 4096u;
        const uint64_t slot_bytes = off_suh_bf16 + 4096u;
        std::vector<uint8_t> slot_buf(slot_bytes, 0xCCu);
        st.read_tensor(*prep.tv_payload, slot_buf.data() + off_w);
        st.read_tensor(*prep.tv_suh, slot_buf.data() + off_aux);
        st.read_tensor(*prep.tv_svh, slot_buf.data() + off_svh);

        // Fail-closed: binding before finalize must throw.
        bool threw_unfinalized = false;
        try {
            CpuMockXeFitqV4View bad_v{};
            bind_xefitq_v4_slab_view_fields(bad_v, slot_buf.data(), off_w, off_aux, off_suh_bf16, off_svh, prep.meta);
        } catch (const std::exception&) {
            threw_unfinalized = true;
        }
        check(threw_unfinalized, "bind_xefitq_v4_slab_view_fields fails closed on unfinalized meta");

        finalize_xefitq_v4_slab_proj_host(
            prep.meta, prep.s_row,
            slot_buf.data() + off_aux,
            reinterpret_cast<uint16_t*>(slot_buf.data() + off_suh_bf16),
            reinterpret_cast<uint16_t*>(slot_buf.data() + off_svh));
        check(prep.meta.scales_folded_into_svh && prep.meta.g_scale == 1.0f && prep.meta.raw_g_scale == g_scale,
              "GLM-5 slab finalize marks scales_folded_into_svh and sets residual g_scale=1.0");

        CpuMockXeFitqV4View view{};
        bind_xefitq_v4_slab_view_fields(view, slot_buf.data(), off_w, off_aux, off_suh_bf16, off_svh, prep.meta);
        check(view.hdr.magic == kKroqMagicKrq1 && view.hdr.wire_ver_raw == kKroqWireVer1 &&
              view.hdr.n_pad == N && view.hdr.k_pad == K && view.hdr.n16 == n16 &&
              view.hdr.n_tiles == n_tiles && view.hdr.flags == hw[9] && (view.hdr.flags & 0xFFFFu) == h.flags,
              "GLM-5 slab bound view carries full parsed KRQ1 header");
        check(view.d_payload == slot_buf.data() + off_w && view.payload_bytes == payload.size() * 2u,
              "GLM-5 slab bound view points to payload");
        check(view.d_suh_bit1 == slot_buf.data() + off_aux && view.suh_bit1_bytes == K / 8u &&
              view.d_suh_f16 == nullptr && view.suh_f16_bytes == 0u,
              "GLM-5 slab bound view binds d_suh_bit1 and nulls d_suh_f16");
        check(view.d_suh_bf16 == slot_buf.data() + off_suh_bf16 && view.suh_bf16_bytes == K * 2u,
              "GLM-5 slab bound view materializes and binds d_suh_bf16");
        check(view.d_svh_f16 == slot_buf.data() + off_svh && view.svh_f16_bytes == N * 2u &&
              view.g_scale == 1.0f && view.raw_g_scale == g_scale && view.scales_folded_into_svh,
              "GLM-5 slab bound view binds folded d_svh_f16 and scale metadata");

        // Verify exact bit==1 => -1.0f (0xBF80), bit==0 => +1.0f (0x3F80) in materialized d_suh_bf16.
        const auto* got_suh_bf16 = reinterpret_cast<const uint16_t*>(view.d_suh_bf16);
        bool suh_ok = true;
        for (uint32_t k = 0; k < K; ++k) {
            const bool is_neg = (((suh_bit1[k >> 3] >> (k & 7u)) & 1u) != 0u);
            const uint16_t expect = is_neg ? 0xBF80u : 0x3F80u;
            if (got_suh_bf16[k] != expect) { suh_ok = false; break; }
        }
        check(suh_ok, "GLM-5 slab d_suh_bf16 matches canonical bit==1 => -1.0f polarity");

        // Verify folded svh in the slab buffer matches reference matvec with raw_svh + s_row + g_scale.
        std::vector<uint16_t> slab_svh(N);
        std::memcpy(slab_svh.data(), view.d_svh_f16, N * sizeof(uint16_t));
        std::vector<float> x(K);
        for (uint32_t k = 0; k < K; ++k) {
            x[k] = static_cast<float>(static_cast<int>(xorshift64(rng) % 201u) - 100) * 0.02f;
        }
        std::vector<float> work_x(K, 0.0f), y_ref(N, 0.0f), y_slab(N, 0.0f);
        check(xefitq_v4_decode_linear_matvec_f32(
                  payload, N, K, 16u, n16, x, work_x, suh_bit1, {},
                  XeFitqV4HMode::H16, XeFitqV4HMode::H128, raw_svh, s_row,
                  N, g_scale, /*use_3600_i8=*/true, y_ref),
              "GLM-5 slab reference matvec");
        check(xefitq_v4_decode_linear_matvec_f32(
                  payload, N, K, 16u, n16, x, work_x, suh_bit1, {},
                  view.h_in, view.h_out, slab_svh, {},
                  N, view.g_scale, view.hdr.zeroslm_3600(), y_slab),
              "GLM-5 slab folded matvec");
        float max_diff = 0.0f, max_ref = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            max_diff = std::max(max_diff, std::fabs(y_ref[r] - y_slab[r]));
            max_ref = std::max(max_ref, std::fabs(y_ref[r]));
        }
        check(max_ref > 1e-3f && max_diff <= std::max(1e-3f, 2e-3f * max_ref),
              "GLM-5 slab folded svh matvec matches reference (g_scale=0.25 + s_row)");
    }

    // 2. FLAG_SUH_IS_FP16 slab promotion: d_suh_f16 bound, d_suh_bit1 nullptr, d_suh_bf16 RNE-converted.
    {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = kKroqWireVer1;
        h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = N; h.k_in = K; h.n_pad = N; h.k_pad = K;
        h.state_bits = 16u; h.n16 = n16;
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagMoe4kSlab | kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
        const auto hw = make_kroq_v1_header_words(h);

        const auto d = tmp_dir / "fp16_suh";
        std::filesystem::create_directories(d);
        write_safetensors_file(d / "model.safetensors", {
            {"layers.3.mlp.experts.8.down_proj.kroq_v1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"layers.3.mlp.experts.8.down_proj.kroq_v1.stream", "U16", {n_tiles, n16}, to_bytes(payload.data(), payload.size())},
            {"layers.3.mlp.experts.8.down_proj.kroq_v1.suh_f16", "F16", {K}, to_bytes(suh_f16.data(), suh_f16.size())},
            {"layers.3.mlp.experts.8.down_proj.kroq_v1.svh", "F16", {N}, to_bytes(raw_svh.data(), raw_svh.size())},
        }, R"({"kroq_version":"1.0","quant_method":"kroq","format":"kroq_v1"})");

        SafetensorsStore st;
        st.open_dir(d.string());
        auto prep = prepare_xefitq_v4_slab_proj_meta(
            st, "layers.3.mlp.experts.8.down_proj", N, K, 65536u, 4096u, XeFitqV4HMode::H16);
        std::vector<uint8_t> slot_buf(65536u + 16384u, 0u);
        const uint64_t off_w = 0u, off_aux = 65536u, off_svh = 65536u + 4096u, off_suh_bf16 = 65536u + 8192u;
        st.read_tensor(*prep.tv_payload, slot_buf.data() + off_w);
        st.read_tensor(*prep.tv_suh, slot_buf.data() + off_aux);
        st.read_tensor(*prep.tv_svh, slot_buf.data() + off_svh);

        finalize_xefitq_v4_slab_proj_host(
            prep.meta, prep.s_row,
            slot_buf.data() + off_aux,
            reinterpret_cast<uint16_t*>(slot_buf.data() + off_suh_bf16),
            reinterpret_cast<uint16_t*>(slot_buf.data() + off_svh));

        CpuMockXeFitqV4View view{};
        bind_xefitq_v4_slab_view_fields(view, slot_buf.data(), off_w, off_aux, off_suh_bf16, off_svh, prep.meta);
        check(view.d_suh_f16 == slot_buf.data() + off_aux && view.suh_f16_bytes == K * 2u &&
              view.d_suh_bit1 == nullptr && view.suh_bit1_bytes == 0u &&
              view.h_out == XeFitqV4HMode::Identity,
              "GLM-5 slab FP16 suh view binds d_suh_f16, nulls d_suh_bit1, sets h_out=Identity");
        // Phase B3 P0-2: default preserve_fp16_suh=true preserves exact FP16 suh bits (no BF16 truncation).
        const auto* got_f16 = reinterpret_cast<const uint16_t*>(view.d_suh_bf16);
        bool fp16_exact_ok = true;
        for (uint32_t k = 0; k < K; ++k) {
            if (got_f16[k] != suh_f16[k]) { fp16_exact_ok = false; break; }
        }
        check(fp16_exact_ok, "GLM-5 slab default preserve_fp16_suh=true preserves exact FP16 suh bits");
        // Explicit preserve_fp16_suh=false still performs exact FP16->BF16 RNE conversion.
        std::vector<uint16_t> legacy_bf16(K, 0u), legacy_svh(N, 0u);
        std::memcpy(legacy_svh.data(), slot_buf.data() + off_svh, N * sizeof(uint16_t));
        auto prep_legacy = prepare_xefitq_v4_slab_proj_meta(
            st, "layers.3.mlp.experts.8.down_proj", N, K, 65536u, 4096u, XeFitqV4HMode::H16);
        finalize_xefitq_v4_slab_proj_host(
            prep_legacy.meta, prep_legacy.s_row, slot_buf.data() + off_aux,
            legacy_bf16.data(), legacy_svh.data(), /*preserve_fp16_suh=*/false);
        const auto expect_bf16 = materialize_xefitq_suh_bf16_from_fp16(suh_f16);
        bool fp16_suh_ok = true;
        for (uint32_t k = 0; k < K; ++k) {
            if (legacy_bf16[k] != expect_bf16[k]) { fp16_suh_ok = false; break; }
        }
        check(fp16_suh_ok, "GLM-5 slab explicit preserve_fp16_suh=false matches exact FP16->BF16 RNE conversion");

        // Fail-closed: payload & suh slot-capacity overflow must throw.
        bool threw_w = false, threw_aux = false;
        try {
            (void)prepare_xefitq_v4_slab_proj_meta(st, "layers.3.mlp.experts.8.down_proj", N, K, 16u, 4096u);
        } catch (const std::exception&) { threw_w = true; }
        try {
            (void)prepare_xefitq_v4_slab_proj_meta(st, "layers.3.mlp.experts.8.down_proj", N, K, 65536u, 16u);
        } catch (const std::exception&) { threw_aux = true; }
        check(threw_w && threw_aux, "GLM-5 slab prep fails closed on payload/aux capacity overflow");
    }

    // 3. Fail-closed: missing s_row when FLAG_HAS_S_ROW set & FP16 overflow on g_scale.
    {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1; h.wire_ver_raw = kKroqWireVer1; h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = N; h.k_in = K; h.n_pad = N; h.k_pad = K;
        h.state_bits = 16u; h.n16 = n16; h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        h.flags = kXeFitqV4FlagHasSRow;
        const auto hw = make_kroq_v1_header_words(h);

        const auto d = tmp_dir / "missing_srow";
        std::filesystem::create_directories(d);
        write_safetensors_file(d / "model.safetensors", {
            {"e.kroq_v1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
            {"e.kroq_v1.stream", "U16", {n_tiles, n16}, to_bytes(payload.data(), payload.size())},
            {"e.kroq_v1.suh_bit1", "U8", {K / 8u}, to_bytes(suh_bit1.data(), suh_bit1.size())},
            {"e.kroq_v1.svh", "F16", {N}, to_bytes(raw_svh.data(), raw_svh.size())},
        }, R"({"kroq_version":"1.0","quant_method":"kroq"})");
        SafetensorsStore st;
        st.open_dir(d.string());
        bool threw_missing_sr = false;
        try {
            (void)prepare_xefitq_v4_slab_proj_meta(st, "e", N, K, 65536u, 4096u);
        } catch (const std::exception&) { threw_missing_sr = true; }
        check(threw_missing_sr, "GLM-5 slab prep fails closed when FLAG_HAS_S_ROW is set but s_row is missing");

        // FP16 overflow in finalize_xefitq_v4_slab_proj_host.
        XeFitqV4SlabProjMeta ov_meta{};
        ov_meta.hdr = h;
        ov_meta.hdr.flags = 0u;
        ov_meta.raw_g_scale = 100000.0f;
        ov_meta.g_scale = 100000.0f;
        std::vector<uint16_t> dst_suh_bf16(K, 0u);
        std::vector<uint16_t> io_svh = raw_svh;
        bool threw_ov = false;
        try {
            finalize_xefitq_v4_slab_proj_host(ov_meta, {}, suh_bit1.data(), dst_suh_bf16.data(), io_svh.data());
        } catch (const std::exception&) { threw_ov = true; }
        check(threw_ov, "GLM-5 slab finalize fails closed on FP16 g_scale overflow");
    }

    std::filesystem::remove_all(tmp_dir);
}

uint32_t cpu_bresenham_mask16(uint32_t p) {
    uint32_t mask = 0u;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t d = (((j + 1u) * p) >> 4) - ((j * p) >> 4);
        mask |= (d << j);
    }
    return mask;
}

uint16_t cpu_extract_u16_endbit(const uint16_t* tw16, uint32_t end_bit, uint32_t total_bits, uint32_t total_u16) {
    const int sb = static_cast<int>(end_bit) - 16;
    const uint32_t start_bit = static_cast<uint32_t>(sb < 0 ? sb + static_cast<int>(total_bits) : sb);
    const uint32_t u16_idx = start_bit >> 4;
    const uint32_t bit_in = start_bit & 15u;
    const uint32_t u16_nxt = (u16_idx + 1u == total_u16) ? 0u : (u16_idx + 1u);
    const uint32_t pair = (static_cast<uint32_t>(tw16[u16_idx]) << 16) | static_cast<uint32_t>(tw16[u16_nxt]);
    return static_cast<uint16_t>(pair >> (16u - bit_in));
}

void test_slm_and_specialized_n16_horner_parity() {
    const uint32_t specialized[] = {
        24u, 26u, 28u, 30u, 32u, 34u, 36u, 38u, 40u, 42u, 44u,
        46u, 48u, 50u, 52u, 54u, 56u, 58u, 60u, 62u, 64u,
        66u, 68u, 70u, 72u, 74u, 76u, 78u, 80u,
        82u, 84u, 86u, 88u, 90u, 92u, 94u, 96u
    };
    for (uint32_t n16 : specialized) {
        check(xefitq_v4_has_m1_specialized_n16(n16), "dispatch lists every specialized M=1 n16 rung");
    }
    check(!xefitq_v4_has_m1_specialized_n16(25u), "odd 1/16-grid n16 stays on generic Horner");
    check(!xefitq_v4_has_m1_specialized_n16(83u), "odd 1/16-grid n16 above 5.0 stays on generic Horner");
    check(!xefitq_v4_has_m1_specialized_n16(98u), "n16 above 6.0 stays on generic Horner");

    for (uint32_t n16 = kXeFitqV4MinN16; n16 <= kXeFitqV4MaxN16; ++n16) {
        uint64_t rng = 0xC0FFEEULL ^ (uint64_t(n16) << 17);
        std::vector<uint32_t> states(256u);
        for (int t = 0; t < 256; ++t) {
            const int kt = xefitq_v4_step_bits_n16(n16, t);
            states[static_cast<size_t>(t)] = static_cast<uint32_t>(xorshift64(rng) & ((1u << kt) - 1u));
        }
        std::vector<uint16_t> packed(n16, 0u);
        check(xefitq_v4_pack_tile_n16(states, n16, packed), "pack tile for SLM Horner");

        const uint32_t ka = n16 >> 4;
        const uint32_t frac_mask16 = cpu_bresenham_mask16(n16 & 15u);
        const uint32_t total_bits = n16 << 4;
        const uint32_t cycle_bits = ka * 16u + static_cast<uint32_t>(__builtin_popcount(frac_mask16));
        uint32_t lane0_ends[16]{};
        for (int t = 0; t < 16; ++t) {
            lane0_ends[t] = static_cast<uint32_t>(xefitq_v4_end_bit_at_n16(n16, t));
        }
        for (int lane = 0; lane < 16; ++lane) {
            const uint32_t base_cyc = static_cast<uint32_t>(lane) * cycle_bits;
            uint32_t bit_off = 0u;
            for (int i = 0; i < 8; ++i) {
                const uint32_t rem0 = static_cast<uint32_t>(i * 2);
                const uint32_t rem1 = rem0 + 1u;
                bit_off += ka + ((frac_mask16 >> rem0) & 1u);
                const uint32_t end0 = base_cyc + bit_off;
                bit_off += ka + ((frac_mask16 >> rem1) & 1u);
                const uint32_t end1 = base_cyc + bit_off;
                const int t0 = lane * 16 + i * 2;
                const int t1 = t0 + 1;
                const uint16_t slm0 = cpu_extract_u16_endbit(packed.data(), end0, total_bits, n16);
                const uint16_t slm1 = cpu_extract_u16_endbit(packed.data(), end1, total_bits, n16);
                const uint32_t ref0 = xefitq_v4_extract_state_at_n16(packed, n16, 16, t0);
                const uint32_t ref1 = xefitq_v4_extract_state_at_n16(packed, n16, 16, t1);
                check(slm0 == static_cast<uint16_t>(ref0), "SLM Horner bit-parity vs format extract");
                check(slm1 == static_cast<uint16_t>(ref1), "SLM Horner bit-parity vs format extract (odd)");
                check(static_cast<uint32_t>(xefitq_v4_end_bit_at_n16(n16, t0)) == end0,
                      "Horner end_bit schedule matches format end_bit");
                check(static_cast<uint32_t>(xefitq_v4_end_bit_at_n16(n16, t1)) == end1,
                      "Horner end_bit schedule matches format end_bit (odd)");
                if (xefitq_v4_has_m1_specialized_n16(n16) && n16 != 32u && n16 != 48u &&
                    n16 != 64u && n16 != 80u) {
                    const uint32_t spec0 = static_cast<uint32_t>(lane) * n16 + lane0_ends[rem0];
                    const uint32_t spec1 = static_cast<uint32_t>(lane) * n16 + lane0_ends[rem1];
                    check(spec0 == end0 && spec1 == end1,
                          "specialized compile-time end offsets match Horner schedule");
                    const uint16_t c0 = cpu_extract_u16_endbit(packed.data(), spec0, total_bits, n16);
                    const uint16_t c1 = cpu_extract_u16_endbit(packed.data(), spec1, total_bits, n16);
                    check(c0 == slm0 && c1 == slm1, "specialized compile-time extract matches SLM extract");
                }
            }
        }
    }

    const XeFitqV4HMode h_modes[] = {
        XeFitqV4HMode::Identity, XeFitqV4HMode::H16, XeFitqV4HMode::H128
    };
    for (uint32_t n16 : specialized) {
        constexpr uint32_t N = 128u;
        constexpr uint32_t K = 256u;
        uint64_t rng = 0x51A1E000ULL ^ (uint64_t(n16) << 9);
        std::vector<uint16_t> payload(size_t(N) * n16);
        for (auto& w16 : payload) w16 = static_cast<uint16_t>(xorshift64(rng) & 0xFFFFu);
        std::vector<float> x(K);
        for (uint32_t k = 0; k < K; ++k) {
            x[k] = static_cast<float>(static_cast<int>(xorshift64(rng) % 201u) - 100) * 0.02f;
        }
        std::vector<uint8_t> suh_bit1(K / 8u);
        for (auto& b : suh_bit1) b = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
        std::vector<uint16_t> suh_f16(K);
        for (uint32_t k = 0; k < K; ++k) {
            const float v = ((k & 1u) ? -1.0f : 1.0f) * (0.5f + 0.0625f * static_cast<float>(k % 17u));
            suh_f16[k] = xefitq_v4_f32_to_fp16_rne(v);
        }
        std::vector<uint16_t> svh(N);
        for (uint32_t r = 0; r < N; ++r) {
            const float sign = ((r & 1u) != 0u) ? -1.0f : 1.0f;
            svh[r] = xefitq_v4_f32_to_fp16_rne(sign * (0.75f + 0.01f * static_cast<float>(r % 13u)));
        }
        std::vector<float> work(K, 0.0f);
        std::vector<float> y_bit1(N, 0.0f);
        std::vector<float> y_fp16(N, 0.0f);
        std::vector<float> y_i8(N, 0.0f);
        for (XeFitqV4HMode h : h_modes) {
            check(xefitq_v4_decode_linear_matvec_f32(
                      payload, N, K, 16, n16, x, work, suh_bit1, {},
                      XeFitqV4HMode::H16, h, svh, {}, N, 1.0f, /*use_3600_i8=*/false, y_bit1),
                  "specialized n16 CPU matvec bit1 suh + cubic02");
            check(xefitq_v4_decode_linear_matvec_f32(
                      payload, N, K, 16, n16, x, work, {}, suh_f16,
                      XeFitqV4HMode::H16, h, svh, {}, N, 1.0f, /*use_3600_i8=*/false, y_fp16),
                  "specialized n16 CPU matvec fp16_inscale suh + cubic02");
            check(xefitq_v4_decode_linear_matvec_f32(
                      payload, N, K, 16, n16, x, work, suh_bit1, {},
                      XeFitqV4HMode::H16, h, svh, {}, N, 1.0f, /*use_3600_i8=*/true, y_i8),
                  "specialized n16 CPU matvec zeroslm_3600 bias");
            float n_bit1 = 0.0f, n_fp16 = 0.0f, n_i8 = 0.0f;
            for (uint32_t r = 0; r < N; ++r) {
                n_bit1 += std::fabs(y_bit1[r]);
                n_fp16 += std::fabs(y_fp16[r]);
                n_i8 += std::fabs(y_i8[r]);
            }
            check(n_bit1 > 1e-3f && n_fp16 > 1e-3f && n_i8 > 1e-3f,
                  "specialized n16 h_mode matvec produces a non-trivial output");
        }
    }
}

void test_kroq_v4p1_acceptance_and_moe_slabs() {
    check(is_kroq_format_tag(QuantFormatTag::XeFitqV4), "XeFitqV4 is a KroQ format tag");
    check(is_kroq_format_tag(QuantFormatTag::XeFitqV4p1), "XeFitqV4p1 (KRQ1) is a KroQ format tag");
    check(!is_kroq_format_tag(QuantFormatTag::Exl3Mul1), "EXL3 is not a KroQ format tag");

    const auto tmp_dir = std::filesystem::temp_directory_path() / "xe_test_kroq_v4p1_accept";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    XeFitqV4Header h{};
    h.magic = kKroqMagicKrq1;
    h.wire_ver_raw = kKroqWireVer1;
    h.wire_ver_u32 = kKroqWireVer1;
    h.n_out = 16; h.k_in = 256; h.n_pad = 16; h.k_pad = 256;
    h.state_bits = 16; h.n16 = 64;
    h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
    h.flags = kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
    const auto hw = make_kroq_v1_header_words(h);
    std::vector<uint16_t> stream(16u * 64u, 0u);
    write_safetensors_file(tmp_dir / "model.safetensors", {
        {"layers.0.q_proj.kroq_v1.header", "U32", {12}, to_bytes(hw.data(), hw.size())},
        {"layers.0.q_proj.kroq_v1.stream", "U16", {16, 64}, to_bytes(stream.data(), stream.size())},
    }, R"({"kroq_version":"1.0","quant_method":"kroq","format":"kroq_v1"})");
    SafetensorsStore st;
    st.open_dir(tmp_dir.string());
    const auto det = detect_xefitq_format(st);
    check(det.ok() && det.tag == QuantFormatTag::XeFitqV4p1, "canonical KRQ1 detects as XeFitqV4p1");
    check(is_kroq_format_tag(det.tag), "Qwen4/engine KroQ gate accepts XeFitqV4p1");
    XeFitqV4Header parsed{};
    std::string err;
    check(parse_xefitq_v4_header(hw, parsed, &err), "KRQ1 header parse for suh_is_fp16");
    check(parsed.suh_is_fp16(), "KRQ1 FLAG_SUH_IS_FP16 sets suh_is_fp16");
    check(!(!parsed.suh_is_fp16()), "Qwen4 bit1_suh is false when KRQ1 suh is FP16");
    std::filesystem::remove_all(tmp_dir);

    for (uint32_t n16 : {48u, 56u, 64u}) {
        const auto q4 = xefitq_qwen4_35b_expert_shape(n16, false);
        check(q4.n_proj == 3u && q4.hidden_size == 2048u && q4.moe_inter == 512u,
              "Qwen4-35B KroQ expert is 3-proj 2048x512");
        check(q4.up_tiles() == q4.gate_tiles(), "Qwen4 3-proj keeps up tiles");
        const auto lay = validate_odirect_slab(q4, 256u, 0u);
        check((lay.expert_stride_bytes % 4096ULL) == 0ULL, "Qwen4 KroQ expert stride 4 KiB aligned");
        check(lay.up_off == q4.gate_payload_bytes(), "Qwen4 slab packs gate then up");
        check(lay.down_off == q4.gate_payload_bytes() + q4.up_payload_bytes(), "Qwen4 slab packs down after up");
    }
    {
        const auto q4 = xefitq_qwen4_35b_expert_shape(64u, false);
        check(q4.raw_payload_bytes() == 1572864ULL, "Qwen4 4.0 bpw raw payload 1,572,864 B");
        check(xefitq_odirect_pad_bytes(q4.raw_payload_bytes()) == 0ULL, "Qwen4 4.0 bpw 0 B O_DIRECT pad");
    }

    for (uint32_t n16 : {40u, 48u}) {
        const auto nc = xefitq_nemochonk_nano_2proj_shape(n16, false);
        check(nc.n_proj == 2u && nc.hidden_size == 768u && nc.moe_inter == 4096u,
              "NemoChonk-Nano KroQ expert is 2-proj 768x4096");
        check(nc.up_tiles() == 0ULL, "NemoChonk 2-proj has no up tiles");
        check(nc.total_tiles() == 2ULL * nc.gate_tiles(), "NemoChonk 2-proj is w1+w2");
        const auto lay = validate_odirect_slab(nc, 512u, 0u);
        check(lay.zero_pad_odirect, "NemoChonk 2-proj zero-pad O_DIRECT");
        check((lay.expert_stride_bytes % 4096ULL) == 0ULL, "NemoChonk 2-proj stride 4 KiB aligned");
        check(lay.up_off == lay.down_off, "NemoChonk 2-proj empty up slot");
        std::vector<uint8_t> w1(static_cast<size_t>(nc.gate_payload_bytes()), 0x11u);
        std::vector<uint8_t> w2(static_cast<size_t>(nc.down_payload_bytes()), 0x22u);
        std::vector<uint8_t> slot(static_cast<size_t>(lay.expert_stride_bytes), 0u);
        pack_xefitq_moe_expert_payload(lay, w1, {}, w2, slot);
        check(slot[0] == 0x11u && slot[static_cast<size_t>(lay.down_off)] == 0x22u,
              "NemoChonk 2-proj packs w1 then w2");
        check(throws_any([&] {
                  pack_xefitq_moe_expert_payload(lay, w1, w1, w2, slot);
              }),
              "NemoChonk 2-proj rejects an up payload");
    }
    {
        const auto nc30 = xefitq_nemochonk_nano_2proj_shape(48u, false);
        check(nc30.raw_payload_bytes() == 2359296ULL, "NemoChonk 3.0 bpw 2-proj raw payload 2,359,296 B");
        const auto nc25 = xefitq_nemochonk_nano_2proj_shape(40u, false);
        check(nc25.raw_payload_bytes() == 1966080ULL, "NemoChonk 2.5 bpw 2-proj raw payload 1,966,080 B");
    }

    XeFitqMoeExpertShape bad = xefitq_nemochonk_nano_2proj_shape(48u, false);
    bad.n_proj = 4u;
    check(throws_any([&] { (void)validate_odirect_slab(bad, 8u, 0u); }),
          "validate_odirect_slab rejects n_proj not in {2,3}");
}

void fill_kroq_payload(std::vector<uint8_t>& payload, uint32_t n_pad, uint32_t k_pad, uint32_t n16, uint64_t seed) {
    const uint32_t tiles = (n_pad * k_pad) / 256u;
    payload.assign(static_cast<size_t>(tiles) * n16 * 2u, 0);
    auto* words = reinterpret_cast<uint16_t*>(payload.data());
    uint64_t rng = seed;
    std::vector<uint32_t> states(256u);
    std::vector<uint16_t> packed(n16, 0u);
    for (uint32_t t = 0; t < tiles; ++t) {
        for (int i = 0; i < 256; ++i) {
            const int kt = xefitq_v4_step_bits_n16(n16, i);
            states[static_cast<size_t>(i)] = static_cast<uint32_t>(xorshift64(rng) & ((1u << kt) - 1u));
        }
        check(xefitq_v4_pack_tile_n16(states, n16, packed), "pack KRQ1 tile for slab dequant");
        std::memcpy(words + static_cast<size_t>(t) * n16, packed.data(), n16 * sizeof(uint16_t));
    }
}

XeFitqV4Header make_parsed_kroq_header(uint32_t n_pad, uint32_t k_pad, uint32_t n16, bool fp16_suh) {
    XeFitqV4Header h{};
    h.magic = kKroqMagicKrq1;
    h.wire_ver_raw = kKroqWireVer1;
    h.n_out = n_pad;
    h.k_in = k_pad;
    h.n_pad = n_pad;
    h.k_pad = k_pad;
    h.state_bits = 16;
    h.n16 = n16;
    h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
    h.flags = kXeFitqV4FlagZeroSlm3600V1 | (fp16_suh ? kXeFitqV4FlagSuhIsFp16 : 0u);
    const auto words = make_kroq_v1_header_words(h);
    XeFitqV4Header parsed{};
    std::string err;
    check(parse_xefitq_v4_header(words, parsed, &err), "parse synthetic KRQ1 header");
    return parsed;
}

void check_packed_proj_dequant(std::span<const uint8_t> packed, std::span<const uint8_t> unpacked,
                               const XeFitqV4Header& hdr, bool fp16_suh, const char* tag) {
    check(packed.size() == unpacked.size(), tag);
    check(std::memcmp(packed.data(), unpacked.data(), packed.size()) == 0, tag);
    const size_t K = hdr.k_pad, N = hdr.n_pad;
    std::vector<float> x(K), work(K), y_a(N), y_b(N);
    for (size_t k = 0; k < K; ++k) x[k] = 0.01f * static_cast<float>((k % 17) - 8);
    std::vector<uint8_t> suh_bits;
    std::vector<uint16_t> suh_f16;
    if (fp16_suh) {
        suh_f16.assign(K, xefitq_v4_f32_to_fp16_rne(1.0f));
    } else {
        suh_bits.assign(K / 8u, 0xA5u);
    }
    std::vector<uint16_t> svh(N, xefitq_v4_f32_to_fp16_rne(1.0f));
    const bool ok_a = xefitq_moe_dequant_packed_proj_matvec_f32(
        packed, hdr, x, work, suh_bits, suh_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
        svh, {}, hdr.n_out, 1.0f, true, y_a);
    const auto* uw = reinterpret_cast<const uint16_t*>(unpacked.data());
    const bool ok_b = xefitq_v4_decode_linear_matvec_f32(
        std::span<const uint16_t>(uw, unpacked.size() / 2u),
        hdr.n_pad, hdr.k_pad, 16, hdr.n16, x, work, suh_bits, suh_f16,
        XeFitqV4HMode::H16, XeFitqV4HMode::H16, svh, {}, hdr.n_out, 1.0f, true, y_b);
    check(ok_a && ok_b, tag);
    float max_abs = 0.0f;
    for (size_t n = 0; n < N; ++n) max_abs = std::max(max_abs, std::fabs(y_a[n] - y_b[n]));
    check(max_abs == 0.0f, tag);
}

void test_qwen4_nemochonk_kroq_slab_dequant_parity() {
    {
        XeFitqMoeExpertShape shape{256u, 256u, 64u, false, true, 3u};
        const auto lay = validate_odirect_slab(shape, 2u, 0u, 0u, /*require_zero_pad=*/false);
        check((lay.expert_stride_bytes % 4096ULL) == 0ULL, "Qwen4 3-proj test stride 4 KiB aligned");
        check(lay.up_off == shape.gate_payload_bytes(), "Qwen4 3-proj gate|up offset");
        check(lay.down_off == shape.gate_payload_bytes() + shape.up_payload_bytes(), "Qwen4 3-proj down offset");
        const auto hdr_g = make_parsed_kroq_header(256u, 256u, 64u, true);
        const auto hdr_u = make_parsed_kroq_header(256u, 256u, 64u, true);
        const auto hdr_d = make_parsed_kroq_header(256u, 256u, 64u, true);
        check(hdr_g.suh_is_fp16() && !(!hdr_g.suh_is_fp16()), "Qwen4 KRQ1 FLAG_SUH_IS_FP16 clears bit1_suh");
        std::vector<uint8_t> g, u, d;
        fill_kroq_payload(g, 256u, 256u, 64u, 0x1111u);
        fill_kroq_payload(u, 256u, 256u, 64u, 0x2222u);
        fill_kroq_payload(d, 256u, 256u, 64u, 0x3333u);
        std::vector<uint8_t> slab(static_cast<size_t>(lay.total_slab_bytes()), 0);
        pack_xefitq_moe_expert_payload(lay, g, u, d, std::span<uint8_t>(slab.data(), (size_t)lay.expert_stride_bytes));
        pack_xefitq_moe_expert_payload(
            lay, g, u, d,
            std::span<uint8_t>(slab.data() + (size_t)lay.expert_stride_bytes, (size_t)lay.expert_stride_bytes));
        const auto pg = xefitq_moe_proj_payload(slab, lay, 0u, XeFitqMoeProj::GateOrW1);
        const auto pu = xefitq_moe_proj_payload(slab, lay, 0u, XeFitqMoeProj::Up);
        const auto pd = xefitq_moe_proj_payload(slab, lay, 1u, XeFitqMoeProj::DownOrW2);
        check_packed_proj_dequant(pg, g, hdr_g, true, "Qwen4 3-proj gate packed-slab dequant parity");
        check_packed_proj_dequant(pu, u, hdr_u, true, "Qwen4 3-proj up packed-slab dequant parity");
        check_packed_proj_dequant(pd, d, hdr_d, true, "Qwen4 3-proj down packed-slab dequant parity");
        check(throws_any([&] { (void)xefitq_moe_proj_payload(slab, lay, 2u, XeFitqMoeProj::GateOrW1); }),
              "Qwen4 slab rejects expert_idx out of range");
        XeFitqMoeSlabLayout bad = lay;
        bad.expert_stride_bytes = lay.expert_stride_bytes + 1;
        check(throws_any([&] { (void)xefitq_moe_proj_offset(bad, XeFitqMoeProj::GateOrW1); }),
              "Qwen4 slab rejects unaligned expert stride");
    }
    {
        XeFitqMoeExpertShape shape{256u, 256u, 48u, true, false, 2u};
        const auto lay = validate_odirect_slab(shape, 2u, 0u, 0u, /*require_zero_pad=*/false);
        check(lay.up_off == lay.down_off, "NemoChonk 2-proj empty up slot");
        check((lay.expert_stride_bytes % 4096ULL) == 0ULL, "NemoChonk 2-proj test stride 4 KiB aligned");
        const auto hdr_w1 = make_parsed_kroq_header(256u, 256u, 48u, false);
        const auto hdr_w2 = make_parsed_kroq_header(256u, 256u, 48u, false);
        check(!hdr_w1.suh_is_fp16(), "NemoChonk KRQ1 bit1 suh when FLAG_SUH_IS_FP16 is clear");
        std::vector<uint8_t> w1, w2;
        fill_kroq_payload(w1, 256u, 256u, 48u, 0x4444u);
        fill_kroq_payload(w2, 256u, 256u, 48u, 0x5555u);
        std::vector<uint8_t> slot(static_cast<size_t>(lay.expert_stride_bytes), 0);
        pack_xefitq_moe_expert_payload(lay, w1, {}, w2, slot);
        const auto p1 = xefitq_moe_proj_payload(slot, lay, 0u, XeFitqMoeProj::GateOrW1);
        const auto p2 = xefitq_moe_proj_payload(slot, lay, 0u, XeFitqMoeProj::DownOrW2);
        check_packed_proj_dequant(p1, w1, hdr_w1, false, "NemoChonk 2-proj w1 packed-slab dequant parity");
        check_packed_proj_dequant(p2, w2, hdr_w2, false, "NemoChonk 2-proj w2 packed-slab dequant parity");
        check(throws_any([&] { (void)xefitq_moe_proj_payload(slot, lay, 0u, XeFitqMoeProj::Up); }),
              "NemoChonk 2-proj rejects up payload span");
        check(throws_any([&] { pack_xefitq_moe_expert_payload(lay, w1, w1, w2, slot); }),
              "NemoChonk 2-proj pack still rejects an up payload");
    }
}

void test_kroq_multigpu_slab_sharding_and_allreduce_parity() {
    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    auto relu2 = [](float v) {
        const float r = std::max(0.0f, v);
        return r * r;
    };

    // 1. NemoChonk 2-proj EP=2 (and TP=2 EP-sharded): odd E=5 -> r0:{0,2,4}, r1:{1,3}, 4 KiB stride.
    {
        const uint32_t E = 5u, H = 256u, I = 256u, n16 = 48u;
        const XeFitqMoeExpertShape shape{H, I, n16, true, false, 2u};
        const auto lay1 = validate_odirect_slab(shape, E, 0u, 0u, /*require_zero_pad=*/false);
        const auto ep0 = plan_xefitq_moe_ep(shape, E, 0, 2, 0u, 0u, /*require_zero_pad=*/false);
        const auto ep1 = plan_xefitq_moe_ep(shape, E, 1, 2, 0u, 0u, /*require_zero_pad=*/false);
        check(ep0.local_experts == 3u && ep1.local_experts == 2u, "NemoChonk EP=2 odd E=5 counts");
        check((ep0.layout.expert_stride_bytes % 4096ULL) == 0ULL &&
              (ep1.layout.expert_stride_bytes % 4096ULL) == 0ULL, "NemoChonk EP=2 4 KiB stride");
        for (int ge = 0; ge < (int)E; ++ge) {
            const bool o0 = ep0.owns(ge), o1 = ep1.owns(ge);
            check(o0 != o1, "NemoChonk EP=2 disjoint ownership");
            const auto& ep = o0 ? ep0 : ep1;
            const int le = ep.local_expert_id(ge);
            check(le == ge / 2 && ep.global_expert_id((uint32_t)le) == ge, "NemoChonk EP=2 dense local map");
        }
        const auto hdr_w1 = make_parsed_kroq_header(I, H, n16, false);
        const auto hdr_w2 = make_parsed_kroq_header(H, I, n16, false);
        std::vector<uint8_t> suh_h(H / 8u, 0xA5u), suh_i(I / 8u, 0x5Au);
        std::vector<uint16_t> svh_i(I, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint16_t> svh_h(H, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint8_t> slab1((size_t)lay1.total_slab_bytes(), 0);
        std::vector<uint8_t> slab_r0((size_t)ep0.layout.total_slab_bytes(), 0);
        std::vector<uint8_t> slab_r1((size_t)ep1.layout.total_slab_bytes(), 0);
        for (uint32_t ge = 0; ge < E; ++ge) {
            std::vector<uint8_t> w1, w2;
            fill_kroq_payload(w1, I, H, n16, (uint16_t)(0x1000u + ge * 0x111u));
            fill_kroq_payload(w2, H, I, n16, (uint16_t)(0x2000u + ge * 0x111u));
            pack_xefitq_moe_expert_payload(
                lay1, w1, {}, w2,
                std::span<uint8_t>(slab1.data() + (size_t)ge * (size_t)lay1.expert_stride_bytes,
                                   (size_t)lay1.expert_stride_bytes));
            const auto& ep = ep0.owns((int)ge) ? ep0 : ep1;
            auto& dst = ep0.owns((int)ge) ? slab_r0 : slab_r1;
            const uint32_t le = (uint32_t)ep.local_expert_id((int)ge);
            pack_xefitq_moe_expert_payload(
                ep.layout, w1, {}, w2,
                std::span<uint8_t>(dst.data() + (size_t)le * (size_t)ep.layout.expert_stride_bytes,
                                   (size_t)ep.layout.expert_stride_bytes));
        }
        auto eval_2proj = [&](std::span<const uint8_t> slab, const XeFitqMoeSlabLayout& lay,
                              uint32_t slot_e, const std::vector<float>& x, std::vector<float>& out) {
            std::vector<float> work_h(H), work_i(I), h(I);
            const auto p1 = xefitq_moe_proj_payload(slab, lay, slot_e, XeFitqMoeProj::GateOrW1);
            const auto p2 = xefitq_moe_proj_payload(slab, lay, slot_e, XeFitqMoeProj::DownOrW2);
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      p1, hdr_w1, x, work_h, suh_h, {}, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_i, {}, I, 1.0f, true, h),
                  "NemoChonk EP=2 w1 dequant");
            for (float& v : h) v = relu2(v);
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      p2, hdr_w2, h, work_i, suh_i, {}, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_h, {}, H, 1.0f, true, out),
                  "NemoChonk EP=2 w2 dequant");
        };
        auto mul_ieee = [](float a, float b) noexcept -> float {
            // Prevent asymmetric FMA contraction of `ref[d] += w1 * tmp[d]` vs separate `p0[d] + p1[d]`.
            volatile float prod = a * b;
            return prod;
        };
        // Two tokens: tok0 hits mixed {0, 3}, tok1 hits even-only {2, 4} (rank 1 owns 0 experts for tok1).
        const int tok_e[2][2] = {{0, 3}, {2, 4}};
        const float tok_w[2][2] = {{0.65f, 0.35f}, {0.4f, 0.6f}};
        for (int t = 0; t < 2; ++t) {
            std::vector<float> x(H), ref(H, 0.0f), p0(H, 0.0f), p1(H, 0.0f), tmp(H);
            for (size_t k = 0; k < H; ++k) x[k] = 0.01f * float(((k + t * 7) % 19) - 9);
            for (int j = 0; j < 2; ++j) {
                const int ge = tok_e[t][j];
                eval_2proj(slab1, lay1, (uint32_t)ge, x, tmp);
                for (size_t d = 0; d < H; ++d) ref[d] += mul_ieee(tok_w[t][j], tmp[d]);
                if (ep0.owns(ge)) {
                    eval_2proj(slab_r0, ep0.layout, (uint32_t)ep0.local_expert_id(ge), x, tmp);
                    for (size_t d = 0; d < H; ++d) p0[d] += mul_ieee(tok_w[t][j], tmp[d]);
                } else {
                    eval_2proj(slab_r1, ep1.layout, (uint32_t)ep1.local_expert_id(ge), x, tmp);
                    for (size_t d = 0; d < H; ++d) p1[d] += mul_ieee(tok_w[t][j], tmp[d]);
                }
            }
            float max_abs = 0.0f;
            for (size_t d = 0; d < H; ++d) max_abs = std::max(max_abs, std::fabs((p0[d] + p1[d]) - ref[d]));
            check(max_abs == 0.0f, "NemoChonk EP=2 allreduce exact parity vs 1-rank");
        }
    }

    // 2. Qwen4 3-proj EP=2: odd E=5, 4 KiB stride, dequant + weighted reduce + allreduce parity.
    {
        const uint32_t E = 5u, H = 256u, I = 256u, n16 = 64u;
        const XeFitqMoeExpertShape shape{H, I, n16, false, true, 3u};
        const auto lay1 = validate_odirect_slab(shape, E, 0u, 0u, /*require_zero_pad=*/false);
        const auto ep0 = plan_xefitq_moe_ep(shape, E, 0, 2, 0u, 0u, /*require_zero_pad=*/false);
        const auto ep1 = plan_xefitq_moe_ep(shape, E, 1, 2, 0u, 0u, /*require_zero_pad=*/false);
        const auto hdr_g = make_parsed_kroq_header(I, H, n16, true);
        const auto hdr_u = make_parsed_kroq_header(I, H, n16, true);
        const auto hdr_d = make_parsed_kroq_header(H, I, n16, true);
        std::vector<uint16_t> suh_h(H, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint16_t> suh_i(I, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint16_t> svh_i(I, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint16_t> svh_h(H, xefitq_v4_f32_to_fp16_rne(1.0f));
        std::vector<uint8_t> slab1((size_t)lay1.total_slab_bytes(), 0);
        std::vector<uint8_t> slab_r0((size_t)ep0.layout.total_slab_bytes(), 0);
        std::vector<uint8_t> slab_r1((size_t)ep1.layout.total_slab_bytes(), 0);
        for (uint32_t ge = 0; ge < E; ++ge) {
            std::vector<uint8_t> g, u, d;
            fill_kroq_payload(g, I, H, n16, (uint16_t)(0x3000u + ge * 0x55u));
            fill_kroq_payload(u, I, H, n16, (uint16_t)(0x4000u + ge * 0x55u));
            fill_kroq_payload(d, H, I, n16, (uint16_t)(0x5000u + ge * 0x55u));
            pack_xefitq_moe_expert_payload(
                lay1, g, u, d,
                std::span<uint8_t>(slab1.data() + (size_t)ge * (size_t)lay1.expert_stride_bytes,
                                   (size_t)lay1.expert_stride_bytes));
            const auto& ep = ep0.owns((int)ge) ? ep0 : ep1;
            auto& dst = ep0.owns((int)ge) ? slab_r0 : slab_r1;
            const uint32_t le = (uint32_t)ep.local_expert_id((int)ge);
            pack_xefitq_moe_expert_payload(
                ep.layout, g, u, d,
                std::span<uint8_t>(dst.data() + (size_t)le * (size_t)ep.layout.expert_stride_bytes,
                                   (size_t)ep.layout.expert_stride_bytes));
        }
        auto eval_3proj = [&](std::span<const uint8_t> slab, const XeFitqMoeSlabLayout& lay,
                              uint32_t slot_e, const std::vector<float>& x, std::vector<float>& out) {
            std::vector<float> wh(H), wi(I), g(I), u(I), act(I);
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab, lay, slot_e, XeFitqMoeProj::GateOrW1),
                      hdr_g, x, wh, {}, suh_h, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_i, {}, I, 1.0f, true, g), "Qwen4 EP=2 gate dequant");
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab, lay, slot_e, XeFitqMoeProj::Up),
                      hdr_u, x, wh, {}, suh_h, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_i, {}, I, 1.0f, true, u), "Qwen4 EP=2 up dequant");
            for (size_t i = 0; i < I; ++i) act[i] = silu(g[i]) * u[i];
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab, lay, slot_e, XeFitqMoeProj::DownOrW2),
                      hdr_d, act, wi, {}, suh_i, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_h, {}, H, 1.0f, true, out), "Qwen4 EP=2 down dequant");
        };
        auto mul_ieee = [](float a, float b) noexcept -> float {
            volatile float prod = a * b;
            return prod;
        };
        std::vector<float> x(H), ref(H, 0.0f), p0(H, 0.0f), p1(H, 0.0f), tmp(H);
        for (size_t k = 0; k < H; ++k) x[k] = 0.01f * float((k % 15) - 7);
        const int picked[2] = {1, 4};
        const float wts[2] = {0.3f, 0.7f};
        for (int j = 0; j < 2; ++j) {
            const int ge = picked[j];
            eval_3proj(slab1, lay1, (uint32_t)ge, x, tmp);
            for (size_t d = 0; d < H; ++d) ref[d] += mul_ieee(wts[j], tmp[d]);
            if (ep0.owns(ge)) {
                eval_3proj(slab_r0, ep0.layout, (uint32_t)ep0.local_expert_id(ge), x, tmp);
                for (size_t d = 0; d < H; ++d) p0[d] += mul_ieee(wts[j], tmp[d]);
            } else {
                eval_3proj(slab_r1, ep1.layout, (uint32_t)ep1.local_expert_id(ge), x, tmp);
                for (size_t d = 0; d < H; ++d) p1[d] += mul_ieee(wts[j], tmp[d]);
            }
        }
        float max_abs = 0.0f;
        for (size_t d = 0; d < H; ++d) max_abs = std::max(max_abs, std::fabs((p0[d] + p1[d]) - ref[d]));
        check(max_abs == 0.0f, "Qwen4 EP=2 allreduce exact parity vs 1-rank");
    }

    // 3. Qwen4 3-proj TP=2 (RowN gate/up + ColK down with align_override=256):
    //    test both even I=512 (256+256) and uneven 256-aligned I=768 (512+256).
    for (uint32_t I_full : {512u, 768u}) {
        const uint32_t H = 256u, n16 = 64u;
        const bool fp16_suh = (I_full == 512u);
        const XeFitqMoeExpertShape full_shape{H, I_full, n16, !fp16_suh, true, 3u};
        const auto lay_full = validate_odirect_slab(full_shape, 1u, 0u, 0u, /*require_zero_pad=*/false);
        const auto hdr_g_full = make_parsed_kroq_header(I_full, H, n16, fp16_suh);
        const auto hdr_u_full = make_parsed_kroq_header(I_full, H, n16, fp16_suh);
        const auto hdr_d_full = make_parsed_kroq_header(H, I_full, n16, fp16_suh);

        std::vector<uint8_t> g_full, u_full, d_full;
        fill_kroq_payload(g_full, I_full, H, n16, 0x1234u);
        fill_kroq_payload(u_full, I_full, H, n16, 0x2345u);
        fill_kroq_payload(d_full, H, I_full, n16, 0x3456u);
        std::vector<uint8_t> slab_full((size_t)lay_full.total_slab_bytes(), 0);
        pack_xefitq_moe_expert_payload(lay_full, g_full, u_full, d_full, slab_full);

        std::vector<uint8_t> suh_h_bits, suh_i_bits;
        std::vector<uint16_t> suh_h_f16, suh_i_f16;
        if (fp16_suh) {
            suh_h_f16.resize(H);
            suh_i_f16.resize(I_full);
            for (uint32_t k = 0; k < H; ++k) suh_h_f16[k] = xefitq_v4_f32_to_fp16_rne((k & 1u) ? -1.0f : 1.0f);
            for (uint32_t k = 0; k < I_full; ++k) suh_i_f16[k] = xefitq_v4_f32_to_fp16_rne((k % 3u) ? 1.0f : -1.0f);
        } else {
            suh_h_bits.assign(H / 8u, 0xA5u);
            suh_i_bits.assign(I_full / 8u, 0x5Au);
        }
        std::vector<uint16_t> svh_g_full(I_full), svh_u_full(I_full), svh_d_full(H);
        std::vector<float> srow_g_full(I_full), srow_u_full(I_full), srow_d_full(H);
        for (uint32_t r = 0; r < I_full; ++r) {
            svh_g_full[r] = xefitq_v4_f32_to_fp16_rne(0.75f + 0.001f * float(r % 13u));
            svh_u_full[r] = xefitq_v4_f32_to_fp16_rne(0.85f + 0.001f * float(r % 11u));
            srow_g_full[r] = 1.0f + 0.01f * float(r % 5u);
            srow_u_full[r] = 1.0f + 0.01f * float(r % 7u);
        }
        for (uint32_t r = 0; r < H; ++r) {
            svh_d_full[r] = xefitq_v4_f32_to_fp16_rne(0.9f + 0.001f * float(r % 9u));
            srow_d_full[r] = 1.0f + 0.01f * float(r % 3u);
        }

        std::vector<float> x(H), ref_g(I_full), ref_u(I_full), ref_act(I_full), ref_out(H), wh(H), wi(I_full);
        for (uint32_t k = 0; k < H; ++k) x[k] = 0.01f * float((k % 17u) - 8);
        check(xefitq_moe_dequant_packed_proj_matvec_f32(
                  xefitq_moe_proj_payload(slab_full, lay_full, 0u, XeFitqMoeProj::GateOrW1),
                  hdr_g_full, x, wh, suh_h_bits, suh_h_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                  svh_g_full, srow_g_full, I_full, 1.0f, true, ref_g), "Qwen4 TP=2 full gate");
        check(xefitq_moe_dequant_packed_proj_matvec_f32(
                  xefitq_moe_proj_payload(slab_full, lay_full, 0u, XeFitqMoeProj::Up),
                  hdr_u_full, x, wh, suh_h_bits, suh_h_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                  svh_u_full, srow_u_full, I_full, 1.0f, true, ref_u), "Qwen4 TP=2 full up");
        for (uint32_t i = 0; i < I_full; ++i) ref_act[i] = silu(ref_g[i]) * ref_u[i];
        check(xefitq_moe_dequant_packed_proj_matvec_f32(
                  xefitq_moe_proj_payload(slab_full, lay_full, 0u, XeFitqMoeProj::DownOrW2),
                  hdr_d_full, ref_act, wi, suh_i_bits, suh_i_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                  svh_d_full, srow_d_full, H, 1.0f, true, ref_out), "Qwen4 TP=2 full down");

        std::vector<float> ar_sum(H, 0.0f);
        uint32_t covered = 0;
        for (int rk = 0; rk < 2; ++rk) {
            const auto tp = plan_xefitq_moe_tp_3proj(full_shape, 1u, rk, 2, 0u, 0u, /*require_zero_pad=*/false);
            check((tp.layout.expert_stride_bytes % 4096ULL) == 0ULL, "Qwen4 TP=2 4 KiB stride");
            check(tp.inter_begin == covered, "Qwen4 TP=2 contiguous inter slice");
            covered += tp.local_inter;
            if (I_full == 768u) {
                check(tp.local_inter == (rk == 0 ? 512u : 256u), "Qwen4 TP=2 I=768 splits 512+256");
            }
            XeFitqV4SlicePlan pg_plan{}, pu_plan{}, pd_plan{};
            std::string serr;
            check(plan_xefitq_v4_shard_slice(hdr_g_full, {XeFitqV4ShardAxis::RowN, rk, 2, 256u}, pg_plan, &serr),
                  "Qwen4 TP=2 gate RowN 256-aligned slice");
            check(plan_xefitq_v4_shard_slice(hdr_u_full, {XeFitqV4ShardAxis::RowN, rk, 2, 256u}, pu_plan, &serr),
                  "Qwen4 TP=2 up RowN 256-aligned slice");
            check(plan_xefitq_v4_shard_slice(hdr_d_full, {XeFitqV4ShardAxis::ColK, rk, 2, 256u}, pd_plan, &serr),
                  "Qwen4 TP=2 down ColK 256-aligned slice");
            check(pg_plan.row_begin == tp.inter_begin && pg_plan.row_count == tp.local_inter &&
                  pu_plan.row_begin == tp.inter_begin && pu_plan.row_count == tp.local_inter &&
                  pd_plan.col_begin == tp.inter_begin && pd_plan.col_count == tp.local_inter,
                  "Qwen4 TP=2 RowN gate/up and ColK down slice lockstep");

            std::vector<uint8_t> g_loc(pg_plan.local_payload_bytes), u_loc(pu_plan.local_payload_bytes),
                d_loc(pd_plan.local_payload_bytes);
            auto slice_bytes = [](const std::vector<uint8_t>& full, const XeFitqV4SlicePlan& pl,
                                  std::vector<uint8_t>& loc) {
                return slice_xefitq_v4_payload_host(
                    std::span<const uint16_t>(reinterpret_cast<const uint16_t*>(full.data()), full.size() / 2u),
                    pl, std::span<uint16_t>(reinterpret_cast<uint16_t*>(loc.data()), loc.size() / 2u));
            };
            check(slice_bytes(g_full, pg_plan, g_loc) && slice_bytes(u_full, pu_plan, u_loc) &&
                  slice_bytes(d_full, pd_plan, d_loc), "Qwen4 TP=2 payload slices succeed");

            std::vector<uint8_t> slab_rk((size_t)tp.layout.total_slab_bytes(), 0);
            pack_xefitq_moe_expert_payload(tp.layout, g_loc, u_loc, d_loc, slab_rk);

            const auto hdr_g_loc = make_parsed_kroq_header(tp.local_inter, H, n16, fp16_suh);
            const auto hdr_u_loc = make_parsed_kroq_header(tp.local_inter, H, n16, fp16_suh);
            const auto hdr_d_loc = make_parsed_kroq_header(H, tp.local_inter, n16, fp16_suh);
            std::vector<uint16_t> svh_g_loc(svh_g_full.begin() + tp.inter_begin,
                                              svh_g_full.begin() + tp.inter_begin + tp.local_inter);
            std::vector<uint16_t> svh_u_loc(svh_u_full.begin() + tp.inter_begin,
                                              svh_u_full.begin() + tp.inter_begin + tp.local_inter);
            std::vector<float> srow_g_loc(srow_g_full.begin() + tp.inter_begin,
                                          srow_g_full.begin() + tp.inter_begin + tp.local_inter);
            std::vector<float> srow_u_loc(srow_u_full.begin() + tp.inter_begin,
                                          srow_u_full.begin() + tp.inter_begin + tp.local_inter);
            std::vector<uint8_t> suh_i_loc_bits;
            std::vector<uint16_t> suh_i_loc_f16;
            if (fp16_suh) {
                suh_i_loc_f16.assign(suh_i_f16.begin() + tp.inter_begin,
                                     suh_i_f16.begin() + tp.inter_begin + tp.local_inter);
            } else {
                suh_i_loc_bits.assign(suh_i_bits.begin() + tp.inter_begin / 8u,
                                      suh_i_bits.begin() + (tp.inter_begin + tp.local_inter) / 8u);
            }
            std::vector<float> lg(tp.local_inter), lu(tp.local_inter), lact(tp.local_inter),
                lout(H), wi_loc(tp.local_inter);
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab_rk, tp.layout, 0u, XeFitqMoeProj::GateOrW1),
                      hdr_g_loc, x, wh, suh_h_bits, suh_h_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_g_loc, srow_g_loc, tp.local_inter, 1.0f, true, lg), "Qwen4 TP=2 local gate");
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab_rk, tp.layout, 0u, XeFitqMoeProj::Up),
                      hdr_u_loc, x, wh, suh_h_bits, suh_h_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_u_loc, srow_u_loc, tp.local_inter, 1.0f, true, lu), "Qwen4 TP=2 local up");
            for (uint32_t i = 0; i < tp.local_inter; ++i) lact[i] = silu(lg[i]) * lu[i];
            check(xefitq_moe_dequant_packed_proj_matvec_f32(
                      xefitq_moe_proj_payload(slab_rk, tp.layout, 0u, XeFitqMoeProj::DownOrW2),
                      hdr_d_loc, lact, wi_loc, suh_i_loc_bits, suh_i_loc_f16, XeFitqV4HMode::H16, XeFitqV4HMode::H16,
                      svh_d_full, srow_d_full, H, 1.0f, true, lout), "Qwen4 TP=2 local down");
            for (uint32_t d = 0; d < H; ++d) ar_sum[d] += lout[d];
        }
        check(covered == I_full, "Qwen4 TP=2 covers full intermediate dim");
        float max_abs = 0.0f, max_ref = 0.0f;
        for (uint32_t d = 0; d < H; ++d) {
            max_abs = std::max(max_abs, std::fabs(ar_sum[d] - ref_out[d]));
            max_ref = std::max(max_ref, std::fabs(ref_out[d]));
        }
        if (!(max_abs <= 1e-4f * std::max(1.0f, max_ref))) {
            std::fprintf(stderr, "  TP=2 I=%u: max_abs=%g max_ref=%g\n", I_full, max_abs, max_ref);
        }
        check(max_abs <= 1e-4f * std::max(1.0f, max_ref), "Qwen4 TP=2 allreduce parity vs 1-rank");
    }

    // 4. Fail-closed guards for unsupported/unaligned multi-GPU geometries.
    {
        const XeFitqMoeExpertShape s3{256u, 512u, 64u, false, true, 3u};
        const XeFitqMoeExpertShape s2{256u, 256u, 48u, true, false, 2u};
        check(throws_any([&] { (void)plan_xefitq_moe_ep(s3, 4u, 0, 3); }), "EP rejects ep_size=3");
        check(throws_any([&] { (void)plan_xefitq_moe_ep(s3, 4u, 2, 2); }), "EP rejects ep_rank=2");
        check(throws_any([&] { (void)plan_xefitq_moe_ep(s3, 1u, 1, 2); }), "EP rejects 0-expert rank");
        check(throws_any([&] { (void)plan_xefitq_moe_tp_3proj({256u, 640u, 64u, false, true, 3u}, 2u, 0, 2); }),
              "TP 3-proj rejects I=640");
        check(throws_any([&] { (void)plan_xefitq_moe_tp_3proj({256u, 256u, 64u, false, true, 3u}, 2u, 0, 2); }),
              "TP 3-proj rejects I=256 tp=2");
        check(throws_any([&] { (void)plan_xefitq_moe_tp_3proj({256u, 384u, 64u, false, true, 3u}, 2u, 0, 2); }),
              "TP 3-proj rejects I=384");
        check(throws_any([&] { (void)plan_xefitq_moe_tp_3proj({384u, 512u, 64u, false, true, 3u}, 2u, 0, 2); }),
              "TP 3-proj rejects H=384");
        check(throws_any([&] { (void)plan_xefitq_moe_tp_3proj(s2, 2u, 0, 2); }),
              "TP 3-proj rejects 2-proj NemoChonk shape");
        const auto h512 = make_parsed_kroq_header(512u, 256u, 64u, true);
        XeFitqV4SlicePlan bad_pl{};
        std::string bad_err;
        check(!plan_xefitq_v4_shard_slice(h512, {XeFitqV4ShardAxis::RowN, 0, 2, 192u}, bad_pl, &bad_err),
              "shard slice rejects non-multiple align_override=192");
    }
}

void test_canonical_16x16_perm_a_h128_matvec() {
    // Independent verification of KroQ v1 canonical [tiles_k, tiles_n, n16] + EXL3 16x16 perm_a
    // + suh-before-H_128_in + H_128_out + svh*s_row*g_scale across fractional & integer rungs.
    auto fwht128_inplace = [](std::vector<double>& v, size_t off) {
        for (size_t h = 1; h < 128; h <<= 1) {
            for (size_t i = 0; i < 128; i += (h << 1)) {
                for (size_t j = 0; j < h; ++j) {
                    const double a = v[off + i + j];
                    const double b = v[off + i + j + h];
                    v[off + i + j]     = a + b;
                    v[off + i + j + h] = a - b;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(128.0);
        for (size_t i = 0; i < 128; ++i) v[off + i] *= inv;
    };

    const uint32_t rungs[3] = {28u, 32u, 48u};
    const uint32_t N = 128u;
    const uint32_t K = 256u;
    const uint32_t tiles_k = K / 16u;
    const uint32_t tiles_n = N / 16u;
    const float g_scale = 0.75f;

    for (uint32_t ri = 0; ri < 3; ++ri) {
        const uint32_t n16 = rungs[ri];
        uint64_t rng = 0x5A17C0DE00000001ULL + ri * 997ULL;
        std::vector<uint16_t> payload(static_cast<size_t>(tiles_k) * tiles_n * n16);
        for (auto& w : payload) w = static_cast<uint16_t>(xorshift64(rng));

        std::vector<float> x_in(K), work(K), s_row_f32(N);
        std::vector<uint16_t> suh_f16(K), svh_f16(N);
        for (uint32_t k = 0; k < K; ++k) {
            x_in[k]    = static_cast<float>(static_cast<int32_t>(xorshift64(rng) % 2001ULL) - 1000) * 0.001f;
            suh_f16[k] = xefitq_v4_f32_to_fp16_rne((xorshift64(rng) & 1ULL) ? 1.25f : -0.875f);
        }
        for (uint32_t n = 0; n < N; ++n) {
            svh_f16[n]   = xefitq_v4_f32_to_fp16_rne((xorshift64(rng) & 1ULL) ? 1.125f : -0.75f);
            s_row_f32[n] = 0.5f + 0.002f * static_cast<float>(n);
        }

        // Independent dense reconstruction of W_q[n, k] matching canonical perm_a:
        // perm_a[t*8 + 0..7] for t in 0..31:
        //   r0 = (t % 4) * 2; r1 = r0 + 1; r2 = r0 + 8; r3 = r0 + 9; c0 = t / 4; c1 = c0 + 8
        //   [r0*16+c0, r1*16+c0, r2*16+c0, r3*16+c0, r0*16+c1, r1*16+c1, r2*16+c1, r3*16+c1]
        std::vector<double> qt(static_cast<size_t>(K) * N, 0.0); // [K, N]
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const auto tw = std::span<const uint16_t>(
                    payload.data() + (static_cast<size_t>(tk) * tiles_n + tn) * n16, n16);
                for (int t = 0; t < 32; ++t) {
                    const uint32_t r0 = static_cast<uint32_t>((t & 3) * 2);
                    const uint32_t r1 = r0 + 1u;
                    const uint32_t r2 = r0 + 8u;
                    const uint32_t r3 = r0 + 9u;
                    const uint32_t c0 = static_cast<uint32_t>(t >> 2);
                    const uint32_t c1 = c0 + 8u;
                    const uint32_t coords[8][2] = {
                        {r0, c0}, {r1, c0}, {r2, c0}, {r3, c0},
                        {r0, c1}, {r1, c1}, {r2, c1}, {r3, c1},
                    };
                    for (int j = 0; j < 8; ++j) {
                        const int step = t * 8 + j;
                        const uint32_t st = xefitq_v4_extract_state_at_n16(tw, n16, 16, step);
                        const double w = static_cast<double>(xefitq_v4_fp16_to_f32(
                            xefitq_v4_eval_cubic02_f16bits(st, 16)));
                        const uint32_t kr = tk * 16u + coords[j][0];
                        const uint32_t nc = tn * 16u + coords[j][1];
                        qt[static_cast<size_t>(kr) * N + nc] = w;
                    }
                }
            }
        }
        // Apply y_ref = (svh * s_row * g_scale) * H_128( qt^T @ H_128(suh * x_in) )
        std::vector<double> x_rot(K, 0.0);
        for (uint32_t k = 0; k < K; ++k) {
            x_rot[k] = static_cast<double>(xefitq_v4_fp16_to_f32(suh_f16[k])) * static_cast<double>(x_in[k]);
        }
        for (uint32_t kb = 0; kb < K; kb += 128u) fwht128_inplace(x_rot, kb);

        std::vector<double> y_ref(N, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += qt[static_cast<size_t>(k) * N + n] * x_rot[k];
            y_ref[n] = acc;
        }
        fwht128_inplace(y_ref, 0u);
        for (uint32_t n = 0; n < N; ++n) {
            y_ref[n] *= static_cast<double>(xefitq_v4_fp16_to_f32(svh_f16[n]))
                      * static_cast<double>(s_row_f32[n])
                      * static_cast<double>(g_scale);
        }

        std::vector<float> y_got(N, 0.0f);
        const bool ok = xefitq_v4_decode_linear_matvec_f32(
            std::span<const uint16_t>(payload),
            N, K, 16, n16,
            x_in, work,
            std::span<const uint8_t>{},
            suh_f16,
            XeFitqV4HMode::H128,
            XeFitqV4HMode::H128,
            svh_f16,
            s_row_f32,
            N, g_scale,
            /*use_3600_i8=*/false,
            y_got);
        check(ok, "canonical 16x16 perm_a H128 matvec succeeds");

        double max_abs = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_got[n]) - y_ref[n]));
        }
        check(max_abs < 1e-4, "canonical 16x16 perm_a H128 matvec parity < 1e-4");
    }
}

void test_k1_prefill_humo_planners() {
    // 1. Default & 5-field aggregate init backward compatibility for XeFitqV4RowScratch::max_rows.
    check(xefitq_v4_row_chunk_cap(0) == 256, "row_chunk_cap(0) defaults to 256");
    check(xefitq_v4_row_chunk_cap(-1) == 256, "row_chunk_cap(-1) defaults to 256");
    check(xefitq_v4_row_chunk_cap(256) == 256, "row_chunk_cap(256) == 256");
    check(xefitq_v4_row_chunk_cap(2048) == 2048, "row_chunk_cap(2048) == 2048");
    check(xefitq_v4_row_chunk_cap(4096) == 4096, "row_chunk_cap(4096) == 4096");

    // 2. strip_n_for_sku invariants across SKUs and memory budgets.
    for (int xe : {16, 20, 32}) {
        for (size_t cap : {size_t(4) << 20, size_t(16) << 20, size_t(20) << 20}) {
            for (int k : {2048, 4096, 7680, 8192}) {
                for (int n : {128, 512, 2048, 7680}) {
                    const int sn = xefitq_v4_strip_n_for_sku(n, k, xe, cap);
                    check(sn > 0 && sn <= n, "strip_n in (0, n]");
                    if (sn < n) check((sn % 128) == 0, "partial strip_n is multiple of 128");
                    const size_t by_mem = std::max<size_t>(128u, ((cap / static_cast<size_t>(k)) / 128u) * 128u);
                    check(static_cast<size_t>(sn) <= by_mem, "strip_n respects strip_cap_bytes");
                    const int unpacks = xefitq_v4_strip_unpack_count(n, k, xe, cap);
                    check(unpacks == (n + sn - 1) / sn, "strip_unpack_count == ceil(n / strip_n)");
                }
            }
        }
    }
    check(xefitq_v4_strip_n_for_sku(0, 2048, 32, 16u << 20) == 0, "strip_n(0, ...) == 0");
    check(xefitq_v4_strip_n_for_sku(2048, 0, 32, 16u << 20) == 0, "strip_n(..., 0) == 0");
    check(xefitq_v4_strip_n_for_sku(7680, 2048, 32, 16u << 20) == 2048, "B70 32 Xe-cores uses strip_n=2048");
    check(xefitq_v4_strip_n_for_sku(7680, 2048, 20, 16u << 20) == 512, "B580 20 Xe-cores uses strip_n=512");

    // 3. Hoisted strip-then-rows invariant: strip_s8 ALWAYS runs exactly once per N-strip regardless of m_rows.
    auto verify_plan = [&](int m_rows, int max_rows, int n_tot, int strip_n) {
        int strip_calls = 0;
        int cur_n_begin = -1;
        int cur_n_cnt = 0;
        int cur_rows_sum = 0;
        int total_n_cnt = 0;
        int max_seen_rows = 0;
        int chunk_calls = 0;

        auto flush_strip = [&]() {
            if (cur_n_begin >= 0) {
                check(cur_rows_sum == m_rows, "hoisted strip covered all m_rows before next strip");
                total_n_cnt += cur_n_cnt;
            }
        };

        xefitq_v4_for_each_strip_rows(
            m_rows, max_rows, n_tot, strip_n,
            [&](int n_begin, int n_cnt) {
                flush_strip();
                check(n_begin == total_n_cnt, "strips contiguous in N");
                cur_n_begin = n_begin;
                cur_n_cnt = n_cnt;
                cur_rows_sum = 0;
                ++strip_calls;
            },
            [&](int n_begin, int n_cnt, int r0, int rows) {
                check(n_begin == cur_n_begin && n_cnt == cur_n_cnt, "row chunk belongs to active hoisted strip");
                check(r0 == cur_rows_sum, "row chunks contiguous within strip");
                check(rows > 0 && rows <= xefitq_v4_row_chunk_cap(max_rows), "row chunk <= max_rows");
                cur_rows_sum += rows;
                max_seen_rows = std::max(max_seen_rows, rows);
                ++chunk_calls;
            });
        flush_strip();

        const int expect_strips = (m_rows > 0 && n_tot > 0 && strip_n > 0) ? ((n_tot + strip_n - 1) / strip_n) : 0;
        const int eff_cap = xefitq_v4_row_chunk_cap(max_rows);
        const int expect_row_chunks = (m_rows > 0 && n_tot > 0 && strip_n > 0) ? ((m_rows + eff_cap - 1) / eff_cap) : 0;
        check(strip_calls == expect_strips, "strip unpack count == ceil(n_tot / strip_n), independent of m_rows");
        check(chunk_calls == expect_strips * expect_row_chunks, "row chunk count exact");
        check(total_n_cnt == ((m_rows > 0 && strip_n > 0) ? n_tot : 0), "all N columns covered");
        if (m_rows > 0 && n_tot > 0) check(max_seen_rows <= eff_cap, "max seen chunk rows respected");
    };

    verify_plan(2048, 256, 7680, 1024); // 8 strips (NOT 64!)
    verify_plan(4096, 256, 7680, 2048); // 4 strips (NOT 64!)
    verify_plan(4096, 2048, 7680, 2048);
    verify_plan(2048, 4096, 7680, 1024);
    verify_plan(513, 256, 300, 128);    // tail rows=1 & tail cols=44
    verify_plan(0, 256, 7680, 1024);
    verify_plan(2048, 256, 0, 1024);
    verify_plan(2048, 0, 2048, 1024);
}

static void test_kroq_k4a_moe_dev_meta() {
    static_assert(sizeof(XeFitqV4MoeExpertDevMeta) == 64u, "XeFitqV4MoeExpertDevMeta must stay 64 bytes");
    check(sizeof(XeFitqV4MoeExpertDevMeta) == 64u, "XeFitqV4MoeExpertDevMeta ABI size == 64");

    auto make_hdr = [](uint32_t n16, uint16_t mask16, uint16_t state_bits) {
        XeFitqV4Header h{};
        h.n16 = n16;
        h.mask16 = mask16;
        h.state_bits = state_bits;
        return h;
    };

    // Flag packing invariants.
    {
        const uint32_t f_b16 = pack_xefitq_v4_moe_proj_flags(
            make_hdr(32u, 0u, 16u), XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, true);
        check((f_b16 & kXeFitqMoeFlagIsB18) == 0u, "pack flags b16");
        check(((f_b16 >> kXeFitqMoeFlagHInShift) & 3u) == 2u, "pack flags h_in");
        check(((f_b16 >> kXeFitqMoeFlagHOutShift) & 3u) == 2u, "pack flags h_out");
        check(((f_b16 >> kXeFitqMoeFlagUseSuhShift) & 3u) == 1u, "pack flags use_suh");
        check((f_b16 & kXeFitqMoeFlagShareGuSuh) != 0u, "pack flags share_gu_suh");

        const uint32_t f_b18 = pack_xefitq_v4_moe_proj_flags(
            make_hdr(48u, 0u, 18u), XeFitqV4HMode::H16, XeFitqV4HMode::Identity, 0u, false);
        check((f_b18 & kXeFitqMoeFlagIsB18) != 0u, "pack flags b18");
        check(((f_b18 >> kXeFitqMoeFlagHInShift) & 3u) == 1u, "pack flags h_in=1");
        check(((f_b18 >> kXeFitqMoeFlagHOutShift) & 3u) == 0u, "pack flags h_out=0");
        check(((f_b18 >> kXeFitqMoeFlagUseSuhShift) & 3u) == 0u, "pack flags use_suh=0");
        check((f_b18 & kXeFitqMoeFlagShareGuSuh) == 0u, "pack flags share_gu_suh=0");
    }

    // Matching gate/up h_in & use_suh preserves share_gu_suh on gate_flags only.
    {
        const auto gh = make_hdr(42u, xefitq_v4_bresenham_mask16(10u), 16u);
        const auto uh = make_hdr(32u, 0u, 16u);
        const auto dh = make_hdr(64u, 0u, 18u);
        const XeFitqV4MoeExpertDevMeta dm = make_xefitq_v4_moe_dev_meta(
            4096u, 8192u, 12288u, gh, uh, dh,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 0.5f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 0.25f,
            true);
        check(dm.gate_off == 4096u && dm.up_off == 8192u && dm.down_off == 12288u, "dev meta offsets");
        check(dm.gate_n16 == 42u && dm.up_n16 == 32u && dm.down_n16 == 64u, "dev meta n16");
        check(dm.gate_mask16 == xefitq_v4_bresenham_mask16(10u) && dm.up_mask16 == 0u && dm.down_mask16 == 0u, "dev meta mask16");
        check((dm.gate_flags & kXeFitqMoeFlagShareGuSuh) != 0u && (dm.up_flags & kXeFitqMoeFlagShareGuSuh) == 0u,
              "dev meta sets share_gu_suh on gate_flags when gate/up h_in & use_suh match");
        check((dm.down_flags & kXeFitqMoeFlagIsB18) != 0u, "dev meta marks down B=18");
        check(dm.gate_g == 0.5f && dm.up_g == 1.0f && dm.down_g == 0.25f, "dev meta scales");
    }

    // Mismatched gate/up h_in or use_suh clears share_gu_suh.
    {
        const auto h = make_hdr(32u, 0u, 16u);
        const auto dm1 = make_xefitq_v4_moe_dev_meta(
            0u, 4096u, 8192u, h, h, h,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::Identity, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            true);
        const auto dm2 = make_xefitq_v4_moe_dev_meta(
            0u, 4096u, 8192u, h, h, h,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 0u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            true);
        check((dm1.gate_flags & kXeFitqMoeFlagShareGuSuh) == 0u,
              "dev meta clears share_gu_suh on h_in mismatch");
        check((dm2.gate_flags & kXeFitqMoeFlagShareGuSuh) == 0u,
              "dev meta clears share_gu_suh on use_suh mismatch");
    }

    // Fail-closed overflow guard for uint32_t offsets.
    {
        const auto h = make_hdr(32u, 0u, 16u);
        bool threw = false;
        try {
            (void)make_xefitq_v4_moe_dev_meta(
                0u, 0x100000000ULL, 8192u, h, h, h,
                XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
                XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
                XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
                true);
        } catch (const std::overflow_error&) {
            threw = true;
        }
        check(threw, "make_xefitq_v4_moe_dev_meta throws overflow_error on >4GiB expert offset");
    }
}

void test_wave3b_5to6bpw_and_zipf_adjoint() {
    for (uint32_t n16 = 82u; n16 <= 96u; ++n16) {
        const bool expected = ((n16 & 1u) == 0u);
        check(xefitq_v4_has_m1_specialized_n16(n16) == expected,
              "n16=82..96 M=1 specialized predicate");
    }
    uint64_t rng = 0x51A7F00DCAFE1234ULL;
    const size_t k_in = 224u, k_pad = 256u;
    std::vector<float> x(k_pad, 0.0f), q(k_pad, 0.0f);
    std::vector<uint8_t> suh(k_pad / 8u, 0u);
    for (size_t i = 0; i < k_in; ++i) x[i] = static_cast<float>(int64_t(xorshift64(rng) % 2001u) - 1000) * 0.003f;
    for (size_t i = 0; i < k_pad; ++i) q[i] = static_cast<float>(int64_t(xorshift64(rng) % 2001u) - 1000) * 0.002f;
    for (size_t i = 0; i < suh.size(); ++i) suh[i] = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);

    for (int block_dim : {16, 128}) {
        std::vector<float> w_row = q;
        xefitq_v4_fwht_inplace_f32(w_row, block_dim);
        xefitq_v4_apply_suh_bit1_f32(w_row, suh);
        float lhs = 0.0f;
        for (size_t i = 0; i < k_in; ++i) lhs += x[i] * w_row[i];

        std::vector<float> x_rot = x;
        xefitq_v4_apply_suh_bit1_f32(x_rot, suh);
        xefitq_v4_fwht_inplace_f32(x_rot, block_dim);
        float rhs = 0.0f;
        for (size_t i = 0; i < k_pad; ++i) rhs += x_rot[i] * q[i];

        check(std::fabs(lhs - rhs) < 1e-4f, "Zipf lm_head FWHT+suh adjoint identity");
    }
}

void test_phase_b1_sub1bpw_and_variable_4bucket_slab() {
    // 1. Sub-1.0 bpw (n16 in [12..23]) header round-trip via 0xFF sentinel + fail-closed out-of-range bounds.
    for (uint32_t ver : {kKroqWireVer1, kXeFitqV4WireVer41}) {
        for (uint32_t n16 = 12u; n16 <= 23u; ++n16) {
            XeFitqV4Header h{};
            h.magic = kKroqMagicKrq1;
            h.wire_ver_raw = ver;
            h.wire_ver_u32 = ver;
            h.n_out = 128; h.k_in = 256; h.n_pad = 128; h.k_pad = 256;
            h.state_bits = 16; h.n16 = n16;
            h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
            h.flags = kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
            const auto words = make_kroq_v1_header_words(h);
            check(((words[9] >> 16) & 0xFFu) == kXeFitqV4SentinelN16,
                  "Phase B1 sub-1.5bpw uses 0xFF sentinel in hdr[9]");
            XeFitqV4Header parsed{};
            std::string err;
            check(parse_xefitq_v4_header(words, parsed, &err), "Phase B1 sub-1.5bpw KRQ1 parse");
            check(parsed.n16 == n16 && parsed.ka == (n16 >> 4) && parsed.p_extra == (n16 & 15u),
                  "Phase B1 sub-1.5bpw parsed ka/p_extra/n16 exact");
            if (n16 < 16u) {
                check(parsed.ka == 0u, "Phase B1 sub-1.0bpw has ka == 0");
            }
        }
    }
    // Fail-closed: n16=10 (<12) and n16=98 (>96) must be rejected.
    for (uint32_t bad_n16 : {10u, 11u, 97u, 98u}) {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = kKroqWireVer1;
        h.wire_ver_u32 = kKroqWireVer1;
        h.n_out = 128; h.k_in = 256; h.n_pad = 128; h.k_pad = 256;
        h.state_bits = 16; h.n16 = bad_n16;
        h.codebook = XeFitqV4Codebook::XeTrellisV4B16;
        auto words = make_kroq_v1_header_words(h);
        XeFitqV4Header parsed{};
        std::string err;
        check(!parse_xefitq_v4_header(words, parsed, &err), "Fail-closed rejects n16 outside [12, 96]");
    }

    // 2. Variable 4-bucket Router-Zipf MoE slab (zero-ABI-change kernel_expert_stride_bytes == 0ULL + absolute dev_meta offsets).
    // Simulate 8 experts across 4 buckets: n16 = 12 (0.75bpw), 32 (2.0bpw), 48 (3.0bpw), 64 (4.0bpw).
    // Dimensions: H=2048, I=512 -> 4096 tiles per proj (gate/up/down), each tile = 2 * n16 bytes.
    constexpr uint32_t kTiles = (512u / 16u) * (2048u / 16u); // 4096
    const std::array<uint32_t, 8> exp_n16 = {64u, 48u, 32u, 12u, 64u, 12u, 32u, 48u};
    std::vector<uint64_t> raw_sizes(8, 0ULL);
    for (size_t e = 0; e < 8; ++e) {
        const uint64_t proj_bytes = static_cast<uint64_t>(kTiles) * static_cast<uint64_t>(exp_n16[e]) * 2ULL;
        raw_sizes[e] = 3ULL * proj_bytes;
    }
    const XeFitqMoeSlabLayout var_lay = build_variable_odirect_slab(raw_sizes);
    check(var_lay.variable_bucket_slab, "variable 4-bucket slab sets variable_bucket_slab=true");
    check(var_lay.kernel_expert_stride_bytes() == 0ULL, "variable 4-bucket slab passes stride=0 to kernels");
    check(var_lay.num_experts == 8u, "variable 4-bucket slab num_experts=8");
    const uint64_t max_proj = static_cast<uint64_t>(kTiles) * 64ULL * 2ULL;
    const XeFitqMoeExpertShape uni_shape{2048u, 512u, 64u, true, true, 3u};
    const XeFitqMoeSlabLayout uni_lay = validate_odirect_slab(uni_shape, 8u, 0ULL, moe_align_up(3ULL * max_proj));
    check(!uni_lay.variable_bucket_slab, "uniform slab keeps variable_bucket_slab=false");
    check(uni_lay.kernel_expert_stride_bytes() == uni_lay.expert_stride_bytes,
          "uniform slab passes uniform expert_stride_bytes to kernels");
    check(var_lay.total_slab_bytes() < uni_lay.total_slab_bytes(),
          "4-bucket variable slab strictly saves VRAM vs uniform max-bucket slab");

    std::vector<uint8_t> fake_slab(static_cast<size_t>(var_lay.total_slab_bytes()), 0u);
    uint64_t expect_off = 0ULL;
    for (uint32_t e = 0; e < 8u; ++e) {
        const uint64_t off = var_lay.expert_slab_offset(e);
        const uint64_t stride = var_lay.expert_slot_stride(e);
        check(off == expect_off && (off % 4096ULL) == 0ULL, "4-bucket expert_slab_offset is 4KiB aligned & monotonic");
        check((stride % 4096ULL) == 0ULL && stride >= raw_sizes[e], "4-bucket expert_slot_stride covers raw payload");
        const uint8_t* ptr = xefitq_moe_expert_slot_ptr(std::span<const uint8_t>(fake_slab), var_lay, e);
        check(ptr == fake_slab.data() + off, "xefitq_moe_expert_slot_ptr resolves variable offset");
        const uint64_t proj_b = static_cast<uint64_t>(kTiles) * static_cast<uint64_t>(exp_n16[e]) * 2ULL;
        XeFitqV4Header eh{};
        eh.n16 = exp_n16[e];
        eh.ka = exp_n16[e] >> 4;
        eh.p_extra = exp_n16[e] & 15u;
        eh.mask16 = xefitq_v4_bresenham_mask16(eh.p_extra);
        eh.state_bits = 16u;
        const auto dm = make_xefitq_v4_moe_dev_meta(
            off, off + proj_b, off + 2ULL * proj_b, eh, eh, eh,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            true);
        check(dm.gate_off == static_cast<uint32_t>(off) &&
              dm.up_off == static_cast<uint32_t>(off + proj_b) &&
              dm.down_off == static_cast<uint32_t>(off + 2ULL * proj_b),
              "4-bucket dev_meta stores exact absolute offsets for zero-ABI stride=0 kernels");
        check(dm.gate_n16 == exp_n16[e], "4-bucket dev_meta preserves per-expert n16");
        expect_off += stride;
    }
    check(expect_off == var_lay.total_slab_bytes(), "4-bucket strides sum exactly to total_slab_bytes");
}

void test_wave4c2_zipf_lmhead_turbo_m1_and_m16() {
    // 1. Dispatch selector contract: all even n16 in [16..96], fallbacks on odd/out-of-range/unaligned/mid-rise/row_offset.
    constexpr uint32_t kFlagBit1Suh     = 1u << 1;
    constexpr uint32_t kFlagHasRowOff   = 1u << 3;
    constexpr uint32_t kFlagRealTrellis = 1u << 5;
    const uint32_t fast_flags = kFlagRealTrellis | kFlagBit1Suh;

    for (uint32_t n16 = 16u; n16 <= 96u; n16 += 2u) {
        const auto m1 = select_xefitq_v4_zipf_lmhead_kernel(n16, 0ULL, fast_flags, false);
        const auto m16 = select_xefitq_v4_zipf_lmhead_kernel(n16, 2ULL, fast_flags, true);
        XeFitqZipfLmhKernelKind exp_m1 = XeFitqZipfLmhKernelKind::GenEvenM1;
        XeFitqZipfLmhKernelKind exp_m16 = XeFitqZipfLmhKernelKind::GenEvenM16;
        if (n16 == 56u) { exp_m1 = XeFitqZipfLmhKernelKind::K3p5M1; exp_m16 = XeFitqZipfLmhKernelKind::K3p5M16; }
        else if (n16 == 64u) { exp_m1 = XeFitqZipfLmhKernelKind::K4M1; exp_m16 = XeFitqZipfLmhKernelKind::K4M16; }
        else if (n16 == 72u) { exp_m1 = XeFitqZipfLmhKernelKind::K4p5M1; exp_m16 = XeFitqZipfLmhKernelKind::K4p5M16; }
        else if (n16 == 80u) { exp_m1 = XeFitqZipfLmhKernelKind::K5M1; exp_m16 = XeFitqZipfLmhKernelKind::K5M16; }
        else if (n16 == 96u) { exp_m1 = XeFitqZipfLmhKernelKind::K6M1; exp_m16 = XeFitqZipfLmhKernelKind::K6M16; }
        check(m1 == exp_m1, "Zipf lm_head M=1 dispatch route exact for even n16 in [16..96]");
        check(m16 == exp_m16, "Zipf lm_head M=16 dispatch route exact for even n16 in [16..96]");
    }
    for (bool batched : {false, true}) {
        check(select_xefitq_v4_zipf_lmhead_kernel(33u, 0ULL, fast_flags, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 on odd n16");
        check(select_xefitq_v4_zipf_lmhead_kernel(14u, 0ULL, fast_flags, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 on n16 < 16");
        check(select_xefitq_v4_zipf_lmhead_kernel(98u, 0ULL, fast_flags, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 on n16 > 96");
        check(select_xefitq_v4_zipf_lmhead_kernel(64u, 1ULL, fast_flags, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 on odd uint16 tier_payload_off");
        check(select_xefitq_v4_zipf_lmhead_kernel(64u, 0ULL, 0u, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 on mid-rise (non-trellis)");
        check(select_xefitq_v4_zipf_lmhead_kernel(64u, 0ULL, fast_flags | kFlagHasRowOff, batched) == XeFitqZipfLmhKernelKind::GenericM1,
              "Zipf lm_head falls back to GenericM1 when has_row_offset is set");
    }

    // Helpers mirroring OpenCL xefitq_v4_decode.cl bit ops, BF16 RNE, and cubic02 dequant.
    auto rotl32 = [](uint32_t v, uint32_t s) noexcept -> uint32_t {
        return (v << s) | (v >> (32u - s));
    };
    auto ext_64_to_16 = [](uint32_t hi, uint32_t lo, uint32_t shift) noexcept -> uint16_t {
        const uint64_t u = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        return static_cast<uint16_t>((u >> shift) & 0xFFFFu);
    };
    auto f32_to_bf16_rne = [](float x) noexcept -> uint16_t {
        uint32_t bits = 0u;
        std::memcpy(&bits, &x, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) noexcept -> float {
        const uint32_t bits = static_cast<uint32_t>(b) << 16;
        float x = 0.0f;
        std::memcpy(&x, &bits, sizeof(x));
        return x;
    };
    auto cubic02_f32 = [](uint16_t st) noexcept -> float {
        return xefitq_v4_fp16_to_f32(xefitq_v4_eval_cubic02_f16bits(st, 16));
    };

    // Exact model of OpenCL kernel state extraction for a 256-element tile (16 lanes x 16 states).
    auto extract_tile_gen_even = [&](const uint32_t* tw, uint32_t n16, uint16_t out_s[256]) {
        const uint32_t n32 = n16 >> 1;
        const uint32_t ka = n16 >> 4;
        const uint32_t mask16 = cpu_bresenham_mask16(n16 & 15u);
        const bool need4 = (n16 > 48u);
        const bool need5 = (n16 > 80u);
        for (uint32_t lane = 0u; lane < 16u; ++lane) {
            const uint32_t sb = (lane == 0u) ? ((n16 << 4) - 16u) : (lane * n16 - 16u);
            const uint32_t u0_i = sb >> 5;
            const uint32_t u1_i = (u0_i + 1u == n32) ? 0u : (u0_i + 1u);
            const uint32_t u2_i = (u1_i + 1u == n32) ? 0u : (u1_i + 1u);
            const uint32_t u3_i = (u2_i + 1u == n32) ? 0u : (u2_i + 1u);
            const uint32_t u4_i = (u3_i + 1u == n32) ? 0u : (u3_i + 1u);
            const uint32_t boff = sb & 31u;
            const uint32_t rsh = (32u - boff) & 31u;
            const uint32_t nz = boff != 0u ? 0xFFFFFFFFu : 0u;
            const uint32_t a0 = rotl32(tw[u0_i], 16u);
            const uint32_t a1 = rotl32(tw[u1_i], 16u);
            const uint32_t a2 = rotl32(tw[u2_i], 16u);
            const uint32_t a3 = need4 ? rotl32(tw[u3_i], 16u) : 0u;
            const uint32_t a4 = need5 ? rotl32(tw[u4_i], 16u) : 0u;
            uint32_t w0 = (a0 << boff) | ((a1 >> rsh) & nz);
            uint32_t w1 = (a1 << boff) | ((a2 >> rsh) & nz);
            uint32_t w2 = need4 ? ((a2 << boff) | ((a3 >> rsh) & nz)) : (a2 << boff);
            uint32_t w3 = need5 ? ((a3 << boff) | ((a4 >> rsh) & nz)) : 0u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t st = ka + ((mask16 >> j) & 1u);
                const uint32_t rs = 32u - st;
                w0 = (w0 << st) | (w1 >> rs);
                w1 = (w1 << st) | (w2 >> rs);
                w2 = (w2 << st) | (w3 >> rs);
                w3 = (w3 << st);
                out_s[lane * 16u + j] = static_cast<uint16_t>(w0 >> 16);
            }
        }
    };

    auto extract_tile_specialized = [&](const uint32_t* tw, uint32_t n16, uint16_t out_s[256]) {
        if (n16 == 64u) {
            uint32_t w0_arr[16], w1_arr[16];
            for (uint32_t lane = 0u; lane < 16u; ++lane) {
                w0_arr[lane] = rotl32(tw[lane * 2u + 0u], 16u);
                w1_arr[lane] = rotl32(tw[lane * 2u + 1u], 16u);
            }
            for (uint32_t lane = 0u; lane < 16u; ++lane) {
                const uint32_t w0 = w0_arr[lane], w1 = w1_arr[lane];
                const uint32_t p0 = w1_arr[(lane + 15u) & 15u];
                const uint32_t sh[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
                for (uint32_t j = 0u; j < 8u; ++j) {
                    out_s[lane * 16u + j] = ext_64_to_16(p0, w0, sh[j]);
                    out_s[lane * 16u + 8u + j] = ext_64_to_16(w0, w1, sh[j]);
                }
            }
            return;
        }
        if (n16 == 96u) {
            uint32_t w0_arr[16], w1_arr[16], w2_arr[16];
            for (uint32_t lane = 0u; lane < 16u; ++lane) {
                w0_arr[lane] = rotl32(tw[lane * 3u + 0u], 16u);
                w1_arr[lane] = rotl32(tw[lane * 3u + 1u], 16u);
                w2_arr[lane] = rotl32(tw[lane * 3u + 2u], 16u);
            }
            for (uint32_t lane = 0u; lane < 16u; ++lane) {
                const uint32_t w0 = w0_arr[lane], w1 = w1_arr[lane], w2 = w2_arr[lane];
                const uint32_t p0 = w2_arr[(lane + 15u) & 15u];
                uint16_t* o = out_s + lane * 16u;
                o[0]  = static_cast<uint16_t>((p0 <<  6) | (w0 >> 26));
                o[1]  = static_cast<uint16_t>((p0 << 12) | (w0 >> 20));
                o[2]  = static_cast<uint16_t>(w0 >> 14);
                o[3]  = static_cast<uint16_t>(w0 >>  8);
                o[4]  = static_cast<uint16_t>(w0 >>  2);
                o[5]  = static_cast<uint16_t>((w0 <<  4) | (w1 >> 28));
                o[6]  = static_cast<uint16_t>((w0 << 10) | (w1 >> 22));
                o[7]  = static_cast<uint16_t>(w1 >> 16);
                o[8]  = static_cast<uint16_t>(w1 >> 10);
                o[9]  = static_cast<uint16_t>(w1 >>  4);
                o[10] = static_cast<uint16_t>((w1 <<  2) | (w2 >> 30));
                o[11] = static_cast<uint16_t>((w1 <<  8) | (w2 >> 24));
                o[12] = static_cast<uint16_t>((w1 << 14) | (w2 >> 18));
                o[13] = static_cast<uint16_t>(w2 >> 12);
                o[14] = static_cast<uint16_t>(w2 >>  6);
                o[15] = static_cast<uint16_t>(w2 >>  0);
            }
            return;
        }
        if (n16 == 56u || n16 == 72u || n16 == 80u) {
            const uint32_t n32 = n16 >> 1;
            for (uint32_t lane = 0u; lane < 16u; ++lane) {
                const uint32_t sb = (lane == 0u) ? (n16 * 16u - 16u) : (lane * n16 - 16u);
                const uint32_t u0_i = sb >> 5;
                const uint32_t u1_i = (u0_i + 1u) % n32;
                const uint32_t u2_i = (u0_i + 2u) % n32;
                const uint32_t u3_i = (u0_i + 3u) % n32;
                const uint32_t boff = sb & 31u;
                const uint32_t rsh = (32u - boff) & 31u;
                const uint32_t nz = boff != 0u ? 0xFFFFFFFFu : 0u;
                const uint32_t a0 = rotl32(tw[u0_i], 16u), a1 = rotl32(tw[u1_i], 16u);
                const uint32_t a2 = rotl32(tw[u2_i], 16u), a3 = rotl32(tw[u3_i], 16u);
                const uint32_t hi  = (a0 << boff) | ((a1 >> rsh) & nz);
                const uint32_t mid = (a1 << boff) | ((a2 >> rsh) & nz);
                const uint32_t lo  = (a2 << boff) | ((a3 >> rsh) & nz);
                uint16_t* o = out_s + lane * 16u;
                if (n16 == 56u) {
                    const uint32_t s_hm[13] = {45u, 41u, 38u, 34u, 31u, 27u, 24u, 20u, 17u, 13u, 10u, 6u, 3u};
                    for (uint32_t j = 0u; j < 13u; ++j) o[j] = ext_64_to_16(hi, mid, s_hm[j]);
                    o[13] = ext_64_to_16(mid, lo, 31u);
                    o[14] = ext_64_to_16(mid, lo, 28u);
                    o[15] = ext_64_to_16(mid, lo, 24u);
                } else if (n16 == 72u) {
                    const uint32_t s_hm[10] = {44u, 39u, 35u, 30u, 26u, 21u, 17u, 12u, 8u, 3u};
                    const uint32_t s_ml[6]  = {31u, 26u, 22u, 17u, 13u, 8u};
                    for (uint32_t j = 0u; j < 10u; ++j) o[j] = ext_64_to_16(hi, mid, s_hm[j]);
                    for (uint32_t j = 0u; j < 6u; ++j)  o[10u + j] = ext_64_to_16(mid, lo, s_ml[j]);
                } else {
                    const uint32_t s_hm[9] = {43u, 38u, 33u, 28u, 23u, 18u, 13u, 8u, 3u};
                    const uint32_t s_ml[7] = {30u, 25u, 20u, 15u, 10u, 5u, 0u};
                    for (uint32_t j = 0u; j < 9u; ++j) o[j] = ext_64_to_16(hi, mid, s_hm[j]);
                    for (uint32_t j = 0u; j < 7u; ++j) o[9u + j] = ext_64_to_16(mid, lo, s_ml[j]);
                }
            }
            return;
        }
        extract_tile_gen_even(tw, n16, out_s);
    };

    // 2. End-to-end K_in = 2048, M = 1 and M = 16 bit-extraction + dot-product parity vs generic_m1
    //    with BOTH H128 and use_suh active across n16 in {16, 24, 32, 40, 48, 50, 56, 64, 72, 78, 80, 82, 96}.
    constexpr uint32_t K = 2048u;
    constexpr uint32_t n_tiles = K / 256u; // 8 tiles
    constexpr uint32_t M_batch = 16u;
    constexpr uint32_t R_rows = 8u;        // 1 SG worth of vocab rows per tier check
    const uint32_t test_n16s[] = {16u, 24u, 32u, 40u, 48u, 50u, 56u, 64u, 72u, 78u, 80u, 82u, 96u};

    uint64_t rng = 0x4C2F00D5EED12345ULL;
    std::vector<uint8_t> suh_bit1(K / 8u);
    for (auto& b : suh_bit1) b = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);

    std::vector<uint16_t> x_bf16(M_batch * K);
    std::vector<std::vector<float>> x_rot_f32(M_batch, std::vector<float>(K, 0.0f));
    std::vector<std::vector<uint16_t>> x_rot_bf16(M_batch, std::vector<uint16_t>(K, 0u));
    for (uint32_t m = 0u; m < M_batch; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            const float v = static_cast<float>(static_cast<int32_t>(xorshift64(rng) % 2001u) - 1000) * 0.0015f;
            x_bf16[m * K + k] = f32_to_bf16_rne(v);
            x_rot_f32[m][k] = bf16_to_f32(x_bf16[m * K + k]);
        }
        xefitq_v4_apply_suh_bit1_f32(x_rot_f32[m], suh_bit1);
        xefitq_v4_fwht_inplace_f32(x_rot_f32[m], 128); // H128 active
        for (uint32_t k = 0u; k < K; ++k) x_rot_bf16[m][k] = f32_to_bf16_rne(x_rot_f32[m][k]);
    }

    std::vector<uint16_t> row_scale(R_rows);
    std::vector<uint32_t> inv_perm(R_rows);
    for (uint32_t r = 0u; r < R_rows; ++r) {
        row_scale[r] = xefitq_v4_f32_to_fp16_rne(0.25f + 0.07f * static_cast<float>(r));
        inv_perm[r] = R_rows - 1u - r; // non-identity permutation
    }

    for (uint32_t n16 : test_n16s) {
        const uint32_t n32 = n16 >> 1;
        std::vector<uint16_t> payload_u16(static_cast<size_t>(R_rows) * n_tiles * n16);
        for (auto& w : payload_u16) w = static_cast<uint16_t>(xorshift64(rng) & 0xFFFFu);
        // Pack identical raw bytes into uint32_t array (little-endian ushort pair: tw[i] = u16[2i] | (u16[2i+1]<<16)).
        std::vector<uint32_t> payload_u32(static_cast<size_t>(R_rows) * n_tiles * n32);
        std::memcpy(payload_u32.data(), payload_u16.data(), payload_u16.size() * sizeof(uint16_t));

        const uint32_t ka = n16 >> 4;
        const uint32_t mask16 = cpu_bresenham_mask16(n16 & 15u);
        const uint32_t total_bits = n16 << 4;

        std::vector<float> logits_ref(M_batch * R_rows, 0.0f);
        std::vector<float> logits_m1_spec(R_rows, 0.0f);
        std::vector<float> logits_m1_gen(R_rows, 0.0f);
        std::vector<float> logits_m16_spec(M_batch * R_rows, 0.0f);
        std::vector<float> logits_m16_gen(M_batch * R_rows, 0.0f);
        std::vector<float> logits_m16_bf16ref(M_batch * R_rows, 0.0f);

        bool all_states_exact = true;
        for (uint32_t r = 0u; r < R_rows; ++r) {
            float acc_ref[M_batch]{};
            float acc_m1_spec = 0.0f, acc_m1_gen = 0.0f;
            float acc_m16_spec[M_batch]{}, acc_m16_gen[M_batch]{}, acc_m16_bf16ref[M_batch]{};

            for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
                const uint16_t* tpk = payload_u16.data() + (static_cast<size_t>(r) * n_tiles + ti) * n16;
                const uint32_t* tw  = payload_u32.data() + (static_cast<size_t>(r) * n_tiles + ti) * n32;

                // Reference generic_m1 state extraction (scalar v4_extract_u16_endbit).
                uint16_t ref_s[256]{};
                for (uint32_t g16 = 0u; g16 < 16u; ++g16) {
                    uint32_t pref = 0u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint32_t kt = ka + ((mask16 >> j) & 1u);
                        ref_s[g16 * 16u + j] = cpu_extract_u16_endbit(tpk, g16 * n16 + pref + kt, total_bits, n16);
                        pref += kt;
                    }
                }

                // Vectorized specialized & gen_even extractions.
                uint16_t spec_s[256]{}, gen_s[256]{};
                extract_tile_specialized(tw, n16, spec_s);
                extract_tile_gen_even(tw, n16, gen_s);
                for (uint32_t i = 0u; i < 256u; ++i) {
                    if (spec_s[i] != ref_s[i] || gen_s[i] != ref_s[i]) {
                        all_states_exact = false;
                        break;
                    }
                }

                // M=1 FP32 dot parity (lane-wise reduction order matches OpenCL sub_group_reduce_add).
                for (uint32_t k_loc = 0u; k_loc < 256u; ++k_loc) {
                    const uint32_t k_glob = ti * 256u + k_loc;
                    acc_m1_spec += cubic02_f32(spec_s[k_loc]) * x_rot_f32[0][k_glob];
                    acc_m1_gen  += cubic02_f32(gen_s[k_loc])  * x_rot_f32[0][k_glob];
                    for (uint32_t m = 0u; m < M_batch; ++m) {
                        acc_ref[m] += cubic02_f32(ref_s[k_loc]) * x_rot_f32[m][k_glob];
                    }
                }

                // M=16 XMX BF16 DPAS dot (16 k-chunks of 16 BF16xBF16->FP32 MADs).
                for (uint32_t m = 0u; m < M_batch; ++m) {
                    for (uint32_t kc = 0u; kc < 16u; ++kc) {
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const uint32_t k_loc = kc * 16u + j;
                            const float xb = bf16_to_f32(x_rot_bf16[m][ti * 256u + k_loc]);
                            const float wb_ref  = bf16_to_f32(f32_to_bf16_rne(cubic02_f32(ref_s[k_loc])));
                            const float wb_spec = bf16_to_f32(f32_to_bf16_rne(cubic02_f32(spec_s[k_loc])));
                            const float wb_gen  = bf16_to_f32(f32_to_bf16_rne(cubic02_f32(gen_s[k_loc])));
                            acc_m16_bf16ref[m] += wb_ref * xb;
                            acc_m16_spec[m]    += wb_spec * xb;
                            acc_m16_gen[m]     += wb_gen * xb;
                        }
                    }
                }
            }

            const uint32_t orig = inv_perm[r];
            const float sc = xefitq_v4_fp16_to_f32(row_scale[orig]);
            logits_m1_spec[orig] = acc_m1_spec * sc;
            logits_m1_gen[orig]  = acc_m1_gen * sc;
            for (uint32_t m = 0u; m < M_batch; ++m) {
                logits_ref[m * R_rows + orig]         = acc_ref[m] * sc;
                logits_m16_bf16ref[m * R_rows + orig] = acc_m16_bf16ref[m] * sc;
                logits_m16_spec[m * R_rows + orig]    = acc_m16_spec[m] * sc;
                logits_m16_gen[m * R_rows + orig]     = acc_m16_gen[m] * sc;
            }
        }
        check(all_states_exact, "Zipf lm_head vectorized uint state extraction is 100% bit-exact vs generic_m1");

        float max_m1_diff = 0.0f, max_m16_exact_diff = 0.0f, max_m16_fp32_diff = 0.0f, max_ref_abs = 0.0f;
        for (uint32_t r = 0u; r < R_rows; ++r) {
            max_m1_diff = std::max(max_m1_diff, std::fabs(logits_m1_spec[r] - logits_ref[r]));
            max_m1_diff = std::max(max_m1_diff, std::fabs(logits_m1_gen[r] - logits_ref[r]));
            for (uint32_t m = 0u; m < M_batch; ++m) {
                const size_t idx = static_cast<size_t>(m) * R_rows + r;
                max_ref_abs = std::max(max_ref_abs, std::fabs(logits_ref[idx]));
                max_m16_exact_diff = std::max(max_m16_exact_diff, std::fabs(logits_m16_spec[idx] - logits_m16_bf16ref[idx]));
                max_m16_exact_diff = std::max(max_m16_exact_diff, std::fabs(logits_m16_gen[idx] - logits_m16_bf16ref[idx]));
                max_m16_fp32_diff = std::max(max_m16_fp32_diff, std::fabs(logits_m16_spec[idx] - logits_ref[idx]));
            }
        }
        check(max_ref_abs > 1e-3f, "Zipf lm_head K=2048 H128+suh test produces non-trivial logits");
        check(max_m1_diff < 1e-5f, "Zipf lm_head M=1 specialized & gen_even match generic_m1 FP32 (< 1e-5)");
        check(max_m16_exact_diff == 0.0f, "Zipf lm_head M=16 specialized & gen_even match BF16 DPAS reference bit-exact");
        check(max_m16_fp32_diff <= std::max(2e-2f, 2e-2f * max_ref_abs),
              "Zipf lm_head M=16 BF16 DPAS matches FP32 generic_m1 within BF16 rounding tolerance");
    }
}

// Crown v2.2: bit-exact parity verification of K=1.0/1.5/2.0/2.5 (n16=16,24,32,40)
// direct-register VNNI unpack shift formulas against the canonical 16x16 bitstream.
void test_crown22_moe_vnni_unpack_shift_parity() {
    auto rotl16 = [](uint32_t v) -> uint32_t { return (v << 16) | (v >> 16); };
    auto ref_extract_16 = [&](const std::vector<uint32_t>& tw32, uint32_t n16, uint32_t m16, uint32_t lane) {
        const uint32_t n32 = n16 >> 1;
        const uint32_t ka  = n16 >> 4;
        const uint32_t end_b = lane * n16;
        const uint32_t sb = (end_b < 16u) ? (n16 * 16u + end_b - 16u) : (end_b - 16u);
        const uint32_t u0_i = sb >> 5;
        const uint32_t boff = sb & 31u;
        const uint32_t rsh  = (32u - boff) & 31u;
        const uint32_t nz_m = (boff != 0u) ? 0xFFFFFFFFu : 0u;
        auto wrap = [&](uint32_t i) { return (i >= n32) ? (i - n32) : i; };
        const uint32_t a0 = rotl16(tw32[u0_i]);
        const uint32_t a1 = rotl16(tw32[wrap(u0_i + 1u)]);
        const uint32_t a2 = rotl16(tw32[wrap(u0_i + 2u)]);
        const uint32_t a3 = rotl16(tw32[wrap(u0_i + 3u)]);
        uint32_t hi = (a0 << boff) | ((a1 >> rsh) & nz_m);
        uint32_t mi = (a1 << boff) | ((a2 >> rsh) & nz_m);
        uint32_t lo = (a2 << boff) | ((a3 >> rsh) & nz_m);
        std::array<uint16_t, 16> s{};
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t k = ka + ((m16 >> j) & 1u);
            const uint32_t r = 32u - k;
            hi = (hi << k) | (mi >> r);
            mi = (mi << k) | (lo >> r);
            lo = lo << k;
            s[j] = static_cast<uint16_t>(hi >> 16);
        }
        return s;
    };

    uint64_t rng = 0xC0FFEE22DEADBEEFULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    bool ok_k1 = true, ok_k1p5 = true, ok_k2 = true, ok_k2p5 = true;
    for (int trial = 0; trial < 16; ++trial) {
        // K=1.0 (n16=16, m16=0, 8 u32)
        {
            std::vector<uint32_t> tw(8);
            for (auto& v : tw) v = next_u32();
            std::array<uint32_t, 16> cur_arr{};
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t w32 = tw[l >> 1];
                cur_arr[l] = ((l & 1u) != 0u) ? (w32 >> 16) : (w32 & 0xFFFFu);
            }
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t prev = cur_arr[(l + 15u) & 15u];
                const uint32_t m0 = (prev << 16) | cur_arr[l];
                std::array<uint16_t, 16> got{};
                for (uint32_t j = 0; j < 16; ++j) got[j] = static_cast<uint16_t>(m0 >> (15u - j));
                if (got != ref_extract_16(tw, 16u, 0u, l)) ok_k1 = false;
            }
        }
        // K=1.5 (n16=24, m16=0xAAAA, 12 u32)
        {
            std::vector<uint32_t> tw(12);
            for (auto& v : tw) v = next_u32();
            std::array<uint32_t, 16> v0_arr{}, lo16_arr{};
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t sb = l * 24u, u0 = sb >> 5, u1 = (u0 + 1u >= 12u) ? (u0 + 1u - 12u) : (u0 + 1u);
                const uint32_t boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (boff != 0u) ? 0xFFFFFFFFu : 0u;
                v0_arr[l] = (rotl16(tw[u0]) << boff) | ((rotl16(tw[u1]) >> rsh) & nz);
                lo16_arr[l] = (v0_arr[l] >> 8) & 0xFFFFu;
            }
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t prev16 = lo16_arr[(l + 15u) & 15u];
                const uint32_t m0 = (prev16 << 16) | (v0_arr[l] >> 16);
                const uint32_t m1 = ((prev16 & 0xFFu) << 24) | (v0_arr[l] >> 8);
                const std::array<uint16_t, 16> got = {
                    (uint16_t)(m0 >> 15), (uint16_t)(m0 >> 13), (uint16_t)(m0 >> 12), (uint16_t)(m0 >> 10),
                    (uint16_t)(m0 >>  9), (uint16_t)(m0 >>  7), (uint16_t)(m0 >>  6), (uint16_t)(m0 >>  4),
                    (uint16_t)(m0 >>  3), (uint16_t)(m0 >>  1), (uint16_t)(m0),       (uint16_t)(m1 >>  6),
                    (uint16_t)(m1 >>  5), (uint16_t)(m1 >>  3), (uint16_t)(m1 >>  2), (uint16_t)(m1)
                };
                if (got != ref_extract_16(tw, 24u, 0xAAAAu, l)) ok_k1p5 = false;
            }
        }
        // K=2.0 (n16=32, m16=0, 16 u32)
        {
            std::vector<uint32_t> tw(16);
            for (auto& v : tw) v = next_u32();
            std::array<uint32_t, 16> w_arr{};
            for (uint32_t l = 0; l < 16; ++l) w_arr[l] = rotl16(tw[l]);
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t w = w_arr[l], prev = w_arr[(l + 15u) & 15u];
                const uint32_t m0 = (prev << 16) | (w >> 16);
                const std::array<uint16_t, 16> got = {
                    (uint16_t)(m0 >> 14), (uint16_t)(m0 >> 12), (uint16_t)(m0 >> 10), (uint16_t)(m0 >> 8),
                    (uint16_t)(m0 >>  6), (uint16_t)(m0 >>  4), (uint16_t)(m0 >>  2), (uint16_t)(m0),
                    (uint16_t)(w  >> 14), (uint16_t)(w  >> 12), (uint16_t)(w  >> 10), (uint16_t)(w  >> 8),
                    (uint16_t)(w  >>  6), (uint16_t)(w  >>  4), (uint16_t)(w  >>  2), (uint16_t)(w)
                };
                if (got != ref_extract_16(tw, 32u, 0u, l)) ok_k2 = false;
            }
        }
        // K=2.5 (n16=40, m16=0xAAAA, 20 u32)
        {
            std::vector<uint32_t> tw(20);
            for (auto& v : tw) v = next_u32();
            std::array<uint32_t, 16> v0_arr{}, m1_arr{};
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t sb = l * 40u, u0 = sb >> 5, u1 = (u0 + 1u >= 20u) ? (u0 + 1u - 20u) : (u0 + 1u);
                const uint32_t boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (boff != 0u) ? 0xFFFFFFFFu : 0u;
                const uint32_t a0 = rotl16(tw[u0]), a1 = rotl16(tw[u1]);
                const uint32_t v0 = (a0 << boff) | ((a1 >> rsh) & nz);
                const uint32_t v1 = a1 << boff;
                v0_arr[l] = v0;
                m1_arr[l] = (v0 << 16) | (v1 >> 16);
            }
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t v0 = v0_arr[l], m1 = m1_arr[l];
                const uint32_t prev16 = m1_arr[(l + 15u) & 15u] >> 8;
                const uint32_t m0 = (prev16 << 16) | (v0 >> 16);
                const std::array<uint16_t, 16> got = {
                    (uint16_t)(m0 >> 14), (uint16_t)(m0 >> 11), (uint16_t)(m0 >>  9), (uint16_t)(m0 >>  6),
                    (uint16_t)(m0 >>  4), (uint16_t)(m0 >>  1), (uint16_t)(v0 >> 15), (uint16_t)(v0 >> 12),
                    (uint16_t)(v0 >> 10), (uint16_t)(v0 >>  7), (uint16_t)(v0 >>  5), (uint16_t)(v0 >>  2),
                    (uint16_t)(v0),       (uint16_t)(m1 >> 13), (uint16_t)(m1 >> 11), (uint16_t)(m1 >>  8)
                };
                if (got != ref_extract_16(tw, 40u, 0xAAAAu, l)) ok_k2p5 = false;
            }
        }
    }
    check(ok_k1,   "Crown v2.2 xm_unpack_k1_vnni shift parity (n16=16, 16 random tiles)");
    check(ok_k1p5, "Crown v2.2 xm_unpack_k1p5_vnni shift parity (n16=24, 16 random tiles)");
    check(ok_k2,   "Crown v2.2 xm_unpack_k2_vnni shift parity (n16=32, 16 random tiles)");
    check(ok_k2p5, "Crown v2.2 xm_unpack_k2p5_vnni shift parity (n16=40, 16 random tiles)");
}

// Wave 10A: KroQ v4 independent per-projection (gate, up, down) bpw_n16 & zeroslm_3600 MoE slabs + dev meta.
void test_wave10a_per_proj_moe_slab_and_exact_fp16_meta() {
    constexpr uint32_t H = 256u, I = 256u;
    constexpr uint32_t tiles = (H * I) / 256u; // 256 tiles per proj
    struct Spec { uint32_t ng, nu, nd; bool zg, zu, zd; };
    const Spec specs[4] = {
        {48u, 48u, 64u, true,  true,  true },
        {56u, 56u, 72u, true,  true,  false},
        {40u, 48u, 80u, true,  true,  false},
        {64u, 64u, 72u, true,  true,  false},
    };
    std::vector<XeFitqMoeExpertProjSizes> psizes(4);
    for (size_t e = 0; e < 4; ++e) {
        psizes[e] = {
            uint64_t(tiles) * 2ULL * specs[e].ng,
            uint64_t(tiles) * 2ULL * specs[e].nu,
            uint64_t(tiles) * 2ULL * specs[e].nd,
        };
    }
    const auto lay = build_variable_odirect_slab_per_proj(psizes, 0u);
    check(lay.variable_bucket_slab && lay.num_experts == 4u && lay.kernel_expert_stride_bytes() == 0ULL,
          "KroQ v4 variable per-proj slab sets variable_bucket_slab & kernel_expert_stride==0");
    std::vector<uint8_t> slab(static_cast<size_t>(lay.total_slab_bytes()), 0xCCu);
    XeFitqMoeExpertShape base_shape{H, I, 64u, false, true, 3u};
    XeFitqMoeMetaArena arena;
    arena.init(base_shape, 4u);

    std::vector<uint16_t> suh_gu(H, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<uint16_t> suh_dn(I, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<uint16_t> svh_gu(I, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<uint16_t> svh_dn(H, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<float> x_gu(H, 0.25f), work_gu(H, 0.0f), y_gu(I, 0.0f);
    std::vector<float> x_dn(I, 0.25f), work_dn(I, 0.0f), y_dn(H, 0.0f);

    for (uint32_t e = 0; e < 4u; ++e) {
        check((lay.expert_slab_offset(e) % 4096ULL) == 0ULL, "KroQ v4 per-proj slot offset 4 KiB aligned");
        check((lay.expert_slot_stride(e) % 4096ULL) == 0ULL, "KroQ v4 per-proj slot stride 4 KiB aligned");
        check(lay.expert_proj_rel_offset(e, XeFitqMoeProj::GateOrW1) == 0ULL, "gate rel offset == 0");
        check(lay.expert_proj_rel_offset(e, XeFitqMoeProj::Up) == psizes[e].gate_bytes, "up rel offset == gate_bytes");
        check(lay.expert_proj_rel_offset(e, XeFitqMoeProj::DownOrW2) == psizes[e].gate_bytes + psizes[e].up_bytes,
              "down rel offset == gate_bytes + up_bytes");
        check(lay.expert_proj_abs_offset(e, XeFitqMoeProj::DownOrW2) ==
              lay.expert_slab_offset(e) + psizes[e].gate_bytes + psizes[e].up_bytes, "down abs offset exact");

        std::vector<uint8_t> pg, pu, pd;
        fill_kroq_payload(pg, I, H, specs[e].ng, 0x1000ULL + e * 3u + 0u);
        fill_kroq_payload(pu, I, H, specs[e].nu, 0x1000ULL + e * 3u + 1u);
        fill_kroq_payload(pd, H, I, specs[e].nd, 0x1000ULL + e * 3u + 2u);
        uint8_t* slot = xefitq_moe_expert_slot_ptr(std::span<uint8_t>(slab), lay, e);
        pack_xefitq_moe_expert_payload_at(lay, e, pg, pu, pd,
            std::span<uint8_t>(slot, static_cast<size_t>(lay.expert_slot_stride(e))));

        auto make_hdr = [](uint32_t n, uint32_t k, uint32_t n16, bool z3600) {
            XeFitqV4Header h = make_parsed_kroq_header(n, k, n16, /*fp16_suh=*/true);
            if (!z3600) h.flags &= ~kXeFitqV4FlagZeroSlm3600V1;
            return h;
        };
        const auto hg = make_hdr(I, H, specs[e].ng, specs[e].zg);
        const auto hu = make_hdr(I, H, specs[e].nu, specs[e].zu);
        const auto hd = make_hdr(H, I, specs[e].nd, specs[e].zd);
        arena.set_expert_meta(e, hg, hu, hd,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(suh_gu.data()), suh_gu.size() * 2u),
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(suh_dn.data()), suh_dn.size() * 2u),
            svh_gu, svh_gu, svh_dn);
        const auto& em = arena.expert(e);
        check(em.proj_hdr(XeFitqMoeProj::GateOrW1).n16 == specs[e].ng &&
              em.proj_hdr(XeFitqMoeProj::Up).n16 == specs[e].nu &&
              em.proj_hdr(XeFitqMoeProj::DownOrW2).n16 == specs[e].nd,
              "XeFitqMoeExpertMeta::proj_hdr returns per-projection n16");
        check(em.has_mixed_proj_n16(), "KroQ v4 heterogeneous expert reports has_mixed_proj_n16()");
        check(em.any_proj_exact_fp16() == (!specs[e].zg || !specs[e].zu || !specs[e].zd),
              "XeFitqMoeExpertMeta::any_proj_exact_fp16 matches per-projection zeroslm_3600");

        const auto dm = make_xefitq_v4_moe_dev_meta(
            lay.expert_proj_abs_offset(e, XeFitqMoeProj::GateOrW1),
            lay.expert_proj_abs_offset(e, XeFitqMoeProj::Up),
            lay.expert_proj_abs_offset(e, XeFitqMoeProj::DownOrW2),
            hg, hu, hd,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, 1.0f, true);
        check(dm.gate_n16 == specs[e].ng && dm.up_n16 == specs[e].nu && dm.down_n16 == specs[e].nd,
              "dev_meta carries independent gate/up/down n16");
        check(((dm.gate_flags & kXeFitqMoeFlagExactFp16) != 0u) == !specs[e].zg &&
              ((dm.up_flags   & kXeFitqMoeFlagExactFp16) != 0u) == !specs[e].zu &&
              ((dm.down_flags & kXeFitqMoeFlagExactFp16) != 0u) == !specs[e].zd,
              "dev_meta packs kXeFitqMoeFlagExactFp16 per projection from zeroslm_3600");

        const auto sp_g = xefitq_moe_proj_payload(slab, lay, e, XeFitqMoeProj::GateOrW1);
        const auto sp_d = xefitq_moe_proj_payload(slab, lay, e, XeFitqMoeProj::DownOrW2);
        check(sp_g.size() == pg.size() && std::memcmp(sp_g.data(), pg.data(), pg.size()) == 0,
              "xefitq_moe_proj_payload retrieves exact gate payload on variable per-proj slab");
        check(sp_d.size() == pd.size() && std::memcmp(sp_d.data(), pd.data(), pd.size()) == 0,
              "xefitq_moe_proj_payload retrieves exact down payload on variable per-proj slab");
        check(xefitq_moe_dequant_packed_proj_matvec_f32(
                  sp_g, hg, x_gu, work_gu, {}, suh_gu, XeFitqV4HMode::H128, XeFitqV4HMode::H128,
                  svh_gu, {}, I, 1.0f, hg.zeroslm_3600(), y_gu),
              "variable per-proj gate CPU matvec succeeds");
        check(xefitq_moe_dequant_packed_proj_matvec_f32(
                  sp_d, hd, x_dn, work_dn, {}, suh_dn, XeFitqV4HMode::H128, XeFitqV4HMode::H128,
                  svh_dn, {}, H, 1.0f, hd.zeroslm_3600(), y_dn),
              "variable per-proj down CPU matvec succeeds (including exact FP16 zeroslm_3600=0)");
    }

    // Fail-closed checks
    check(throws_any([&] {
              XeFitqMoeExpertProjSizes bad{0u, 4096u, 4096u};
              (void)build_variable_odirect_slab_per_proj(std::span<const XeFitqMoeExpertProjSizes>(&bad, 1), 0u);
          }),
          "build_variable_odirect_slab_per_proj rejects gate_bytes==0");
    check(throws_any([&] { (void)build_variable_odirect_slab_per_proj(psizes, 128u); }),
          "build_variable_odirect_slab_per_proj rejects unaligned file_base_offset");
    check(throws_any([&] {
              std::vector<uint8_t> wrong(16u, 0u);
              uint8_t* slot = xefitq_moe_expert_slot_ptr(std::span<uint8_t>(slab), lay, 0u);
              pack_xefitq_moe_expert_payload_at(lay, 0u, wrong, wrong, wrong,
                  std::span<uint8_t>(slot, static_cast<size_t>(lay.expert_slot_stride(0u))));
          }),
          "pack_xefitq_moe_expert_payload_at fails closed on mismatched payload sizes");
}

// Wave 10A + Wave 9A Pre-PR #9: bit-exact parity of K=4.5 (n16=72) & even_fast MoE unpackers
// AND INT8 (zeroslm_3600=1) xb_unpack_even_gt48_vnni src10..src15 hi64/lo64 selection across all even n16 in [50..96].
void test_wave10a_k4p5_even_fast_and_int8_even_gt48_parity() {
    auto rotl16 = [](uint32_t v) -> uint32_t { return (v << 16) | (v >> 16); };
    auto ref_extract_16 = [&](const std::vector<uint32_t>& tw32, uint32_t n16, uint32_t m16, uint32_t lane) {
        const uint32_t total_bits = n16 * 16u;
        const uint32_t ka = n16 >> 4;
        const auto* tw16 = reinterpret_cast<const uint16_t*>(tw32.data());
        std::array<uint16_t, 16> out{};
        uint32_t eb = lane * n16;
        for (uint32_t j = 0u; j < 16u; ++j) {
            eb += ka + ((m16 >> j) & 1u);
            out[j] = cpu_extract_u16_endbit(tw16, eb, total_bits, n16);
        }
        return out;
    };
    uint64_t rng = 0x10A9A000CAFEBABEULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    // 1. K=4.5 (n16=72, mask16=0xAAAA) zero-wrap 3-load unpacker
    bool ok_k4p5 = true;
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<uint32_t> tw(36);
        for (auto& v : tw) v = next_u32();
        std::array<uint32_t, 16> v0a{}, v1a{}, m2a{};
        for (uint32_t l = 0; l < 16; ++l) {
            const uint32_t sb = l * 72u, u0 = sb >> 5, boff = sb & 31u, rsh = (32u - boff) & 31u;
            const uint32_t nz = boff ? 0xFFFFFFFFu : 0u;
            const uint32_t a0 = rotl16(tw[u0]), a1 = rotl16(tw[u0 + 1u]), a2 = rotl16(tw[u0 + 2u]);
            v0a[l] = (a0 << boff) | ((a1 >> rsh) & nz);
            v1a[l] = (a1 << boff) | ((a2 >> rsh) & nz);
            const uint32_t v2 = a2 << boff;
            m2a[l] = (v1a[l] << 16) | (v2 >> 16);
        }
        for (uint32_t l = 0; l < 16; ++l) {
            const uint32_t prev16 = m2a[(l + 15u) & 15u] >> 8;
            const uint32_t m0 = (prev16 << 16) | (v0a[l] >> 16);
            const uint32_t m1 = (v0a[l] << 16) | (v1a[l] >> 16);
            const std::array<uint16_t, 16> got = {
                (uint16_t)(m0 >> 12), (uint16_t)(m0 >>  7), (uint16_t)(m0 >>  3), (uint16_t)(v0a[l] >> 14),
                (uint16_t)(v0a[l] >> 10), (uint16_t)(v0a[l] >> 5), (uint16_t)(v0a[l] >> 1), (uint16_t)(m1 >> 12),
                (uint16_t)(m1 >>  8), (uint16_t)(m1 >>  3), (uint16_t)(v1a[l] >> 15), (uint16_t)(v1a[l] >> 10),
                (uint16_t)(v1a[l] >>  6), (uint16_t)(v1a[l] >> 1), (uint16_t)(m2a[l] >> 13), (uint16_t)(m2a[l] >> 8)
            };
            if (got != ref_extract_16(tw, 72u, 0xAAAAu, l)) ok_k4p5 = false;
        }
    }
    check(ok_k4p5, "Wave 10A xm_unpack_k4p5_vnni/f16 shift parity (n16=72, 16 random tiles)");

    // 2. xm_unpack_even_fast_vnni across ALL even n16 in [12..96] (canonical + skewed masks)
    bool ok_even_fast = true;
    for (uint32_t n16 = 12u; n16 <= 96u; n16 += 2u) {
        const uint32_t n32 = n16 >> 1, ka = n16 >> 4, p = n16 & 15u;
        const uint32_t masks[2] = { cpu_bresenham_mask16(p), (p == 0u) ? 0u : ((1u << p) - 1u) };
        std::vector<uint32_t> tw(n32);
        for (auto& v : tw) v = next_u32();
        auto wrap = [&](uint32_t i) { return (i >= n32) ? (i - n32) : i; };
        for (uint32_t m16 : masks) {
            uint32_t sh[4] = {0, 0, 0, 0}, lo_m = 0u, pos = 0u;
            const uint32_t hi_base = (n16 > 80u) ? 96u : 80u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                pos += ka + ((m16 >> j) & 1u);
                uint32_t s = 0u;
                if (pos <= 48u) { s = 48u - pos; lo_m |= (1u << j); }
                else { s = hi_base - pos; }
                sh[j >> 2] |= (s << ((j & 3u) << 3));
            }
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t end_b = l * n16;
                const uint32_t sb = (end_b < 16u) ? (n16 * 16u + end_b - 16u) : (end_b - 16u);
                const uint32_t u0 = sb >> 5, u1 = wrap(u0 + 1u), u2 = wrap(u1 + 1u), u3 = wrap(u2 + 1u), u4 = wrap(u3 + 1u);
                const uint32_t boff = sb & 31u, rsh = (32u - boff) & 31u, nz = boff ? 0xFFFFFFFFu : 0u;
                const uint32_t a0 = rotl16(tw[u0]), a1 = rotl16(tw[u1]), a2 = rotl16(tw[u2]);
                const uint32_t a3 = (n16 > 48u) ? rotl16(tw[u3]) : 0u;
                const uint32_t a4 = (n16 > 80u) ? rotl16(tw[u4]) : 0u;
                const uint32_t d0 = (a0 << boff) | ((a1 >> rsh) & nz);
                const uint32_t d1 = (a1 << boff) | ((a2 >> rsh) & nz);
                const uint32_t d2 = (n16 > 48u) ? ((a2 << boff) | ((a3 >> rsh) & nz)) : 0u;
                const uint32_t d3 = (n16 > 80u) ? ((a3 << boff) | ((a4 >> rsh) & nz)) : 0u;
                const uint64_t w_lo = (uint64_t(d0) << 32) | uint64_t(d1);
                const uint64_t w_hi = (n16 > 80u)
                    ? ((uint64_t(d1 & 0xFFFFu) << 48) | (uint64_t(d2) << 16) | uint64_t(d3 >> 16))
                    : ((uint64_t(d1) << 32) | uint64_t(d2));
                std::array<uint16_t, 16> got{};
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint64_t src = ((lo_m >> j) & 1u) ? w_lo : w_hi;
                    got[j] = static_cast<uint16_t>(src >> ((sh[j >> 2] >> ((j & 3u) << 3)) & 0x3Fu));
                }
                if (got != ref_extract_16(tw, n16, m16, l)) ok_even_fast = false;
            }
        }
    }
    check(ok_even_fast, "Wave 10A xm_unpack_even_fast_vnni/f16 parity across ALL even n16 in [12..96]");

    // 3. Wave 9A Pre-PR #9: INT8 (zeroslm_3600=1) xb_unpack_even_gt48_vnni parity across ALL even n16 in [50..94]
    //    (verifies src10..src15 hi64/lo64 selection bug fix on both raw 16-bit states AND 0x3600 INT8 codes).
    bool ok_int8_even_gt48 = true;
    for (uint32_t n16 = 50u; n16 <= 94u; n16 += 2u) {
        const uint32_t n32 = n16 >> 1, ka = n16 >> 4, p = n16 & 15u;
        const uint32_t masks[2] = { cpu_bresenham_mask16(p), (p == 0u) ? 0u : ((1u << p) - 1u) };
        std::vector<uint32_t> tw(n32);
        for (auto& v : tw) v = next_u32();
        const uint32_t gt64 = (n16 > 64u) ? 1u : 0u;
        const uint32_t gt80 = (n16 > 80u) ? 1u : 0u;
        const uint32_t need4 = (n16 > 68u && n16 != 72u && n16 != 80u && n16 != 96u) ? 1u : 0u;
        const uint32_t tsh = gt64 ? (96u - n16) : (64u - n16);
        for (uint32_t m16 : masks) {
            uint32_t sh[4] = {0, 0, 0, 0}, hi_m = 0u, pos = 0u;
            const uint32_t lb = gt80 ? 96u : 80u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                pos += ka + ((m16 >> j) & 1u);
                const uint32_t s = (pos <= 48u) ? (48u - pos) : (lb - pos);
                if (pos <= 48u) hi_m |= (1u << j);
                sh[j >> 2] |= (s << ((j & 3u) << 3));
            }
            std::array<uint32_t, 16> d0a{}, d1a{}, d2a{}, tail16{};
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t sb = l * n16, u0 = sb >> 5;
                const uint32_t u1 = std::min(u0 + 1u, n32 - 1u);
                const uint32_t u2 = std::min(u0 + 2u, n32 - 1u);
                const uint32_t u3 = std::min(u0 + 3u, n32 - 1u);
                const uint32_t boff = sb & 31u, rsh = (32u - boff) & 31u, nz = boff ? 0xFFFFFFFFu : 0u;
                const uint32_t a0 = rotl16(tw[u0]), a1 = rotl16(tw[u1]), a2 = rotl16(tw[u2]);
                const uint32_t a3 = need4 ? rotl16(tw[u3]) : 0u;
                d0a[l] = (a0 << boff) | ((a1 >> rsh) & nz);
                d1a[l] = (a1 << boff) | ((a2 >> rsh) & nz);
                d2a[l] = gt64 ? ((a2 << boff) | ((a3 >> rsh) & nz)) : 0u;
                const uint64_t tpair = gt64 ? ((uint64_t(d1a[l]) << 32) | uint64_t(d2a[l]))
                                            : ((uint64_t(d0a[l]) << 32) | uint64_t(d1a[l]));
                tail16[l] = static_cast<uint32_t>(tpair >> tsh) & 0xFFFFu;
            }
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t prev16 = tail16[(l + 15u) & 15u];
                const uint64_t hi64 = (uint64_t(prev16) << 48) | (uint64_t(d0a[l]) << 16) | uint64_t(d1a[l] >> 16);
                const uint64_t lo64 = gt80
                    ? ((uint64_t(d1a[l]) << 32) | uint64_t(d2a[l]))
                    : ((uint64_t(d0a[l]) << 48) | (uint64_t(d1a[l]) << 16) | uint64_t(d2a[l] >> 16));
                const auto ref = ref_extract_16(tw, n16, m16, l);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint64_t src = (j < 8u || ((hi_m >> j) & 1u)) ? hi64 : lo64;
                    const uint16_t got_s = static_cast<uint16_t>(src >> ((sh[j >> 2] >> ((j & 3u) << 3)) & 0x3Fu));
                    const int8_t got_i8 = xefitq_v4_eval_3600_i8(got_s, 16);
                    const int8_t ref_i8 = xefitq_v4_eval_3600_i8(ref[j], 16);
                    if (got_s != ref[j] || got_i8 != ref_i8) ok_int8_even_gt48 = false;
                }
            }
        }
    }
    check(ok_int8_even_gt48, "Wave 9A Pre-PR #9: INT8 (zeroslm_3600=1) xb_unpack_even_gt48_vnni src10..15 parity across even n16 in [50..94]");
}

void test_h2_moe_m1_and_rotl4_invariants() {
    auto make_hdr = [](uint32_t n16, uint32_t m16, uint32_t sb = 16u) {
        XeFitqV4Header h{};
        h.n16 = n16; h.mask16 = m16; h.state_bits = sb;
        return h;
    };
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(40u, 0xAAAAu)), "H2 MoE M=1 accepts k2p5 (40, 0xAAAA)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(48u, 0u)),      "H2 MoE M=1 accepts k3 (48, 0)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(56u, 0xAAAAu)), "H2 MoE M=1 accepts k3p5 (56, 0xAAAA)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(64u, 0u)),      "H2 MoE M=1 accepts k4 (64, 0)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(68u, 0x8888u)), "H2 MoE M=1 accepts k4p25 (68, 0x8888)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(70u, 0xA4A4u)), "H2 MoE M=1 accepts k4p375 (70, 0xA4A4)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(72u, 0xAAAAu)), "H2 MoE M=1 accepts k4p5 (72, 0xAAAA)");
    check(xefitq_v4_moe_proj_h2_m1_ok(make_hdr(80u, 0u)),      "H2 MoE M=1 accepts k5 (80, 0)");
    check(!xefitq_v4_moe_proj_h2_m1_ok(make_hdr(64u, 0u, 18u)), "H2 MoE M=1 rejects B=18");
    check(!xefitq_v4_moe_proj_h2_m1_ok(make_hdr(72u, 0x5555u)), "H2 MoE M=1 rejects non-canonical mask16");
    check(!xefitq_v4_moe_proj_h2_m1_ok(make_hdr(96u, 0u)),       "H2 MoE M=1 rejects unsupported n16=96");

    // Verify in-register rotl4 column un-permutation used in 2-barrier H2 batch XMX kernels:
    // lane l holds column col(l) = (l >> 1) | ((l & 1) << 3); reading from src(c) = ((c & 7) << 1) | (c >> 3)
    // must recover natural column c for every c in [0..15].
    bool ok_bijection = true;
    for (int c = 0; c < 16; ++c) {
        const int src_lane = ((c & 7) << 1) | (c >> 3);
        const int col_at_src = (src_lane >> 1) | ((src_lane & 1) << 3);
        if (col_at_src != c) ok_bijection = false;
    }
    check(ok_bijection, "H2 2-barrier batch XMX rotl4 un-permutation exact bijection [0..15]");
}

} // namespace

int main(int argc, char** argv) {
    std::string golden_json;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--golden-json") == 0) golden_json = argv[i + 1];
    }

    test_fp16_and_0x3600_range();
    test_golden_lut_sha256(golden_json);
    test_all_37_eighth_rungs_and_headers();
    test_zipf_lmhead();
    test_glm53_moe_slab_and_budget();
    test_lora_involution_and_guards();
    test_fail_closed_safetensors_detector();
    test_tp_slicing_and_routing();
    test_k1_prefill_humo_planners();
    test_kroq_canonical_krq1_krz1_and_env_aliases();
    test_kroq_wire_contract_and_scale_folding();
    test_glm5_slab_kroq_promotion_and_view_binding();
    test_slm_and_specialized_n16_horner_parity();
    test_kroq_v4p1_acceptance_and_moe_slabs();
    test_qwen4_nemochonk_kroq_slab_dequant_parity();
    test_kroq_multigpu_slab_sharding_and_allreduce_parity();
    test_canonical_16x16_perm_a_h128_matvec();
    test_kroq_k4a_moe_dev_meta();
    test_wave3b_5to6bpw_and_zipf_adjoint();
    test_phase_b1_sub1bpw_and_variable_4bucket_slab();
    test_wave4c2_zipf_lmhead_turbo_m1_and_m16();
    test_crown22_moe_vnni_unpack_shift_parity();
    test_wave10a_per_proj_moe_slab_and_exact_fp16_meta();
    test_wave10a_k4p5_even_fast_and_int8_even_gt48_parity();
    test_h2_moe_m1_and_rotl4_invariants();

    if (g_fails != 0) {
        std::fprintf(stderr, "test_xefitq_v4_cpu: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("test_xefitq_v4_cpu: ALL PASS\n");
    return 0;
}
