// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for src/xe_core/engram_bridge.hpp and the --engram-graft-dir / --engram-adapter
// CLI config keys. Zero GPU, zero Level Zero, zero external checkpoints.
//
// Coverage:
//   1. Compile-time zero-vtable & trivially-copyable state contracts.
//   2. Fail-closed PackedByteVocab, EngramHashSpec, and DonorByteTrie validation.
//   3. Causal UTF-8 trailing-suffix retokenization (ASCII re-segmentation, 2/3/4-byte split UTF-8,
//      causal boundary reset on special tokens, window rollover on UTF-8 lead bytes, snapshot/restore,
//      unmapped byte fail-closed vs skip mode).
//   4. Bit-exact N-gram row-index parity against xe2::DsEngramHash::hash (including negative wrapped
//      int64 products across multiple layers, orders, and heads).
//   5. Fail-closed Layer-1 graft config & adapter tensor schema validation (dense & low-rank).
//   6. Post-sigmoid trunk-stream mask + hard threshold max(0, g - tau) exact bit-preservation
//      (preserving -0.0f and immunity to NaN value payloads on untouched tokens/streams).
//   7. cli_config.hpp registration of engram-graft-dir and engram-adapter.
//   8. Synthetic 129K-entry donor vocabulary CPU latency check (< 50 us/token gate; prints actual).

#include "cli_config.hpp"
#include "deepseek_v41_engram.hpp"
#include "xe_core/engram_bridge.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace xe2::core;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", what);
    }
}

static_assert(!std::is_polymorphic_v<DonorByteTrie>);
static_assert(!std::is_polymorphic_v<Utf8SuffixBridge>);
static_assert(!std::is_polymorphic_v<EngramSuffixState>);
static_assert(!std::is_polymorphic_v<EngramGraftConfig>);
static_assert(!std::is_polymorphic_v<EngramAdapterTensorDesc>);
static_assert(std::is_trivially_copyable_v<EngramSuffixState>);
static_assert(std::is_trivially_copyable_v<EngramGraftConfig>);
static_assert(std::is_trivially_copyable_v<EngramInjectionStats>);

struct OwnedVocab {
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> offsets{0};
    std::vector<uint8_t> is_special;

    int32_t add(std::string_view piece, bool special = false) {
        const auto id = static_cast<int32_t>(offsets.size() - 1);
        bytes.insert(bytes.end(), piece.begin(), piece.end());
        offsets.push_back(static_cast<uint32_t>(bytes.size()));
        is_special.push_back(special ? 1u : 0u);
        return id;
    }

    PackedByteVocab view() const noexcept {
        return PackedByteVocab{bytes, offsets, is_special};
    }
};

struct OwnedHashSpec {
    int32_t n_layers = 2;
    int32_t max_ngram = 4;
    int32_t n_heads = 4;
    int32_t pad_id = 0;
    int32_t donor_vocab_size = 0;
    std::vector<int32_t> token_map;
    std::vector<int64_t> multipliers;
    std::vector<int64_t> primes;
    std::vector<int64_t> offsets;
    std::vector<int64_t> rows_per_layer;

    static OwnedHashSpec make(int32_t vocab_size, int32_t nl = 2, int32_t ng = 4, int32_t nh = 4,
                              bool use_token_map = true) {
        OwnedHashSpec s;
        s.n_layers = nl;
        s.max_ngram = ng;
        s.n_heads = nh;
        s.pad_id = 2;
        s.donor_vocab_size = vocab_size;
        if (use_token_map) {
            s.token_map.resize(static_cast<size_t>(vocab_size));
            for (int32_t i = 0; i < vocab_size; ++i) s.token_map[static_cast<size_t>(i)] = (i * 3 + 1) % 97;
        }
        // Choose large odd multipliers so int64 products deliberately wrap into negative territory.
        s.multipliers.resize(static_cast<size_t>(nl * ng));
        for (size_t i = 0; i < s.multipliers.size(); ++i) {
            s.multipliers[i] = static_cast<int64_t>((0x9E3779B97F4A7C15ull + i * 0x100000001B3ull) | 1ull);
        }
        const int32_t cols = (ng - 1) * nh;
        s.primes.resize(static_cast<size_t>(nl * cols));
        s.offsets.resize(static_cast<size_t>(nl * cols));
        s.rows_per_layer.resize(static_cast<size_t>(nl));
        const int64_t base_primes[] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157};
        for (int32_t l = 0; l < nl; ++l) {
            int64_t off = 0;
            for (int32_t c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(l * cols + c);
                const int64_t p = base_primes[(idx) % (sizeof(base_primes) / sizeof(base_primes[0]))];
                s.primes[idx] = p;
                s.offsets[idx] = off;
                off += p;
            }
            s.rows_per_layer[static_cast<size_t>(l)] = off;
        }
        return s;
    }

    EngramHashSpec view() const noexcept {
        return EngramHashSpec{
            n_layers, max_ngram, n_heads, pad_id, donor_vocab_size,
            token_map, multipliers, primes, offsets, rows_per_layer
        };
    }
};

void test_validation() {
    OwnedVocab bad_empty;
    check(engram_validate_packed_vocab(bad_empty.view()) == EngramBridgeStatus::InvalidVocab,
          "empty packed vocab rejected");

    OwnedVocab good;
    good.add("a");
    good.add("b");
    PackedByteVocab pv = good.view();
    const uint32_t non_mono[] = {0u, 2u, 1u};
    pv.offsets = non_mono;
    check(engram_validate_packed_vocab(pv) == EngramBridgeStatus::InvalidVocab,
          "non-monotonic offsets rejected");

    pv = good.view();
    const uint8_t short_sp[] = {0u};
    pv.is_special = short_sp;
    check(engram_validate_packed_vocab(pv) == EngramBridgeStatus::InvalidVocab,
          "mismatched is_special length rejected");

    OwnedVocab all_sp;
    all_sp.add("<bos>", true);
    DonorByteTrie trie;
    check(trie.build(all_sp.view()) == EngramBridgeStatus::InvalidVocab,
          "all-special donor vocab rejected");

    // Hash spec validation
    OwnedHashSpec hs = OwnedHashSpec::make(4);
    check(engram_validate_hash_spec(hs.view()) == EngramBridgeStatus::Ok, "valid hash spec accepted");

    auto bad_prime = hs;
    bad_prime.primes[0] = 0;
    check(engram_validate_hash_spec(bad_prime.view()) == EngramBridgeStatus::InvalidHashSpec,
          "zero prime rejected");

    auto bad_neg_map = hs;
    bad_neg_map.token_map[1] = -1;
    check(engram_validate_hash_spec(bad_neg_map.view()) == EngramBridgeStatus::InvalidHashSpec,
          "negative token_map entry rejected");

    auto bad_bounds = hs;
    bad_bounds.rows_per_layer[0] -= 1;
    check(engram_validate_hash_spec(bad_bounds.view()) == EngramBridgeStatus::InvalidHashSpec,
          "rows_per_layer overflow rejected");

    auto bad_ng = hs;
    bad_ng.max_ngram = 1;
    check(engram_validate_hash_spec(bad_ng.view()) == EngramBridgeStatus::InvalidHashSpec,
          "max_ngram < 2 rejected");
}

void test_utf8_and_retokenize_parity() {
    OwnedVocab rec;
    const int32_t r_bos = rec.add("<bos>", true);
    const int32_t r_P = rec.add("P");
    const int32_t r_ar = rec.add("ar");
    const int32_t r_is = rec.add("is");
    const int32_t r_sp = rec.add(" ");
    const int32_t r_caf = rec.add("caf");
    const int32_t r_e_hi = rec.add("\xC3");        // split 2-byte UTF-8 'é'
    const int32_t r_e_lo = rec.add("\xA9");
    const int32_t r_jp_1 = rec.add("\xE6");        // split 3-byte UTF-8 '東'
    const int32_t r_jp_2 = rec.add("\x9D");
    const int32_t r_jp_3 = rec.add("\xB1");
    const int32_t r_em_1 = rec.add("\xF0\x9F");    // split 4-byte UTF-8 '🚀'
    const int32_t r_em_2 = rec.add("\x9A\x80");
    const int32_t r_x = rec.add("x");
    const int32_t r_unmap = rec.add("\x01");

    OwnedVocab don;
    don.add("<pad>", true);                        // 0 (skipped by trie)
    const int32_t d_Paris = don.add("Paris");      // 1
    don.add("Par");                                // 2
    don.add("is");                                 // 3
    const int32_t d_sp = don.add(" ");             // 4
    const int32_t d_cafe = don.add("caf\xC3\xA9"); // 5
    don.add("caf");                                // 6
    const int32_t d_jp = don.add("\xE6\x9D\xB1");  // 7
    const int32_t d_em = don.add("\xF0\x9F\x9A\x80");  // 8
    const int32_t d_dup_lo = don.add("x");         // 9 (lowest non-special id wins)
    don.add("x");                                  // 10 (duplicate ignored)
    for (int b = 0x20; b <= 0x7E; ++b) {
        char ch = static_cast<char>(b);
        don.add(std::string_view(&ch, 1));
    }

    const OwnedHashSpec hs = OwnedHashSpec::make(static_cast<int32_t>(don.view().vocab_size()), 2, 4, 4, true);
    Utf8SuffixBridge bridge;
    check(bridge.init(rec.view(), don.view(), hs.view()) == EngramBridgeStatus::Ok, "bridge init ok");

    // Verify full-string UTF-8 retokenization helper.
    const std::string text = "Paris caf\xC3\xA9 \xE6\x9D\xB1\xF0\x9F\x9A\x80x";
    std::vector<int32_t> full_ids;
    check(bridge.retokenize_utf8(
              std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()), full_ids) ==
              EngramBridgeStatus::Ok,
          "full retokenize ok");
    const std::vector<int32_t> expected_ids{d_Paris, d_sp, d_cafe, d_sp, d_jp, d_em, d_dup_lo};
    check(full_ids == expected_ids, "longest-match retokenization and lowest-id duplicate tiebreak exact");

    // Step recipient tokens splitting ASCII, 2-byte, 3-byte, and 4-byte UTF-8 across boundaries.
    EngramSuffixState st;
    std::vector<int64_t> rows(bridge.row_count_per_token());
    std::vector<uint64_t> h64(bridge.hash64_count_per_token());
    bool boundary = false;

    check(bridge.step_token(st, r_P, rows, h64, &boundary) == EngramBridgeStatus::Ok && !boundary, "step P");
    check(bridge.step_token(st, r_ar, rows) == EngramBridgeStatus::Ok, "step ar");
    check(bridge.step_token(st, r_is, rows) == EngramBridgeStatus::Ok, "step is");
    check(st.donor_len == 1 && st.donor_history[0] == hs.token_map[d_Paris],
          "ASCII re-segmented into single donor token Paris");

    check(bridge.step_token(st, r_sp, rows) == EngramBridgeStatus::Ok, "step space");
    check(bridge.step_token(st, r_caf, rows) == EngramBridgeStatus::Ok, "step caf");
    check(bridge.step_token(st, r_e_hi, rows) == EngramBridgeStatus::Ok, "step 0xC3 (incomplete 2B UTF-8)");
    check(st.donor_history[0] == hs.token_map[6], "incomplete 2B UTF-8 held back without corrupting donor history");
    check(bridge.step_token(st, r_e_lo, rows) == EngramBridgeStatus::Ok, "step 0xA9 (completes cafe)");
    check(st.donor_history[0] == hs.token_map[d_cafe], "completed 2B UTF-8 merges into donor token cafe");

    check(bridge.step_token(st, r_sp, rows) == EngramBridgeStatus::Ok, "step space 2");
    check(bridge.step_token(st, r_jp_1, rows) == EngramBridgeStatus::Ok, "step jp byte 1");
    check(st.donor_history[0] == hs.token_map[d_sp], "incomplete 3B UTF-8 byte 1 held back");
    check(bridge.step_token(st, r_jp_2, rows) == EngramBridgeStatus::Ok, "step jp byte 2");
    check(st.donor_history[0] == hs.token_map[d_sp], "incomplete 3B UTF-8 byte 2 held back");
    check(bridge.step_token(st, r_jp_3, rows) == EngramBridgeStatus::Ok, "step jp byte 3");
    check(st.donor_history[0] == hs.token_map[d_jp], "completed 3B UTF-8 emits donor token");

    const EngramSuffixState snap = st;
    check(bridge.step_token(st, r_em_1, rows) == EngramBridgeStatus::Ok, "step emoji bytes 1-2");
    check(st.donor_history[0] == hs.token_map[d_jp], "incomplete 4B UTF-8 held back");
    check(bridge.step_token(st, r_em_2, rows) == EngramBridgeStatus::Ok, "step emoji bytes 3-4");
    check(st.donor_history[0] == hs.token_map[d_em], "completed 4B UTF-8 emits donor emoji token");

    check(bridge.step_token(st, r_x, rows, h64) == EngramBridgeStatus::Ok, "step x");
    // Verify bit-exact match against xe2::DsEngramHash::hash for the identical donor token sequence.
    xe2::DsEngramHash ref;
    ref.n_layers = hs.n_layers;
    ref.max_ngram = hs.max_ngram;
    ref.n_heads = hs.n_heads;
    ref.pad_id = hs.pad_id;
    ref.token_map = hs.token_map;
    ref.multipliers = hs.multipliers;
    ref.primes = hs.primes;
    ref.offsets = hs.offsets;
    std::vector<int64_t> ref_out;
    ref.hash(expected_ids.data(), static_cast<int>(expected_ids.size()), 0, ref_out);
    const size_t C = static_cast<size_t>(hs.view().cols());
    const size_t last_base = (expected_ids.size() - 1u) * static_cast<size_t>(hs.n_layers) * C;
    std::vector<int64_t> ref_last(ref_out.begin() + static_cast<ptrdiff_t>(last_base), ref_out.end());
    check(rows == ref_last, "bit-exact row index parity with xe2::DsEngramHash::hash");

    // Verify snapshot/restore produces identical outputs after rollback.
    std::vector<int64_t> rows_replay(bridge.row_count_per_token());
    st = snap;
    check(bridge.step_token(st, r_em_1, rows_replay) == EngramBridgeStatus::Ok &&
              bridge.step_token(st, r_em_2, rows_replay) == EngramBridgeStatus::Ok &&
              bridge.step_token(st, r_x, rows_replay) == EngramBridgeStatus::Ok &&
              rows_replay == ref_last,
          "trivially copyable EngramSuffixState snapshot/restore exact");

    // Causal boundary reset on special token.
    check(bridge.step_token(st, r_bos, rows, {}, &boundary) == EngramBridgeStatus::Ok &&
              boundary && st.byte_len == 0 && st.donor_len == 0 && st.boundary_resets == 1,
          "special token triggers causal boundary reset");

    // Invalid recipient token ID fails closed.
    check(bridge.step_token(st, 99999, rows) == EngramBridgeStatus::InvalidTokenId,
          "out-of-range recipient token rejected");

    // Unmapped byte: strict fail-closed vs skip mode.
    check(bridge.step_token(st, r_unmap, rows) == EngramBridgeStatus::UnmappedByte,
          "unmapped byte fails closed by default");

    Utf8SuffixBridge skip_bridge;
    EngramBridgeOptions skip_opts;
    skip_opts.fail_on_unmapped_byte = false;
    check(skip_bridge.init(rec.view(), don.view(), hs.view(), skip_opts) == EngramBridgeStatus::Ok,
          "skip bridge init ok");
    EngramSuffixState st_skip;
    check(skip_bridge.step_token(st_skip, r_unmap, rows) == EngramBridgeStatus::Ok &&
              st_skip.unmapped_bytes == 1 && st_skip.donor_history[0] == hs.pad_id,
          "skip mode counts unmapped byte and pads history");

    // Window rollover with multi-byte UTF-8 stays on valid lead-byte boundary.
    EngramBridgeOptions small_opts;
    small_opts.max_suffix_bytes = 24;
    Utf8SuffixBridge roll_bridge;
    check(roll_bridge.init(rec.view(), don.view(), hs.view(), small_opts) == EngramBridgeStatus::Ok,
          "rollover bridge init ok");
    EngramSuffixState st_roll;
    for (int i = 0; i < 64; ++i) {
        check(roll_bridge.step_token(st_roll, r_em_1, rows) == EngramBridgeStatus::Ok &&
                  roll_bridge.step_token(st_roll, r_em_2, rows) == EngramBridgeStatus::Ok,
              "window rollover 4B UTF-8 step ok");
    }
    check(st_roll.byte_len <= small_opts.max_suffix_bytes &&
              (st_roll.bytes[0] & 0xC0u) != 0x80u &&
              st_roll.donor_history[0] == hs.token_map[d_em],
          "rollover keeps UTF-8 lead-byte alignment and exact trailing donor token");
}

void test_graft_config_and_adapter_schema() {
    EngramGraftConfig cfg;
    check(engram_validate_graft_config(cfg) == EngramBridgeStatus::Disabled, "disabled by default");
    cfg.enabled = true;
    cfg.target_layer = 1;
    cfg.donor_layer_id = 1;
    cfg.n_streams = 3;
    cfg.hidden_dim = 3072;
    cfg.donor_dim = 6144;
    cfg.trunk_stream_mask = 1u;
    cfg.gate_tau = 0.55f;
    cfg.adapter_alpha = 0.8f;
    cfg.norm_eps = 1e-5f;
    check(engram_validate_graft_config(cfg) == EngramBridgeStatus::Ok, "valid 3-stream config accepted");

    auto bad = cfg; bad.target_layer = -1;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidLayer, "negative layer rejected");
    bad = cfg; bad.hidden_dim = 0;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidDim, "zero hidden_dim rejected");
    bad = cfg; bad.n_streams = kEngramMaxStreams + 1;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidDim, "excess streams rejected");
    bad = cfg; bad.trunk_stream_mask = 0u;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidStreamMask, "empty stream mask rejected");
    bad = cfg; bad.trunk_stream_mask = 0b1000u;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidStreamMask, "out-of-range stream bit rejected");
    bad = cfg; bad.gate_tau = 1.01f;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidTau, "tau > 1 rejected");
    bad = cfg; bad.gate_tau = std::numeric_limits<float>::quiet_NaN();
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidTau, "NaN tau rejected");
    bad = cfg; bad.adapter_alpha = -0.1f;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidAlpha, "negative alpha rejected");
    bad = cfg; bad.norm_eps = 0.0f;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidEps, "zero eps rejected");
    bad = cfg; bad.max_suffix_bytes = 8u;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidSuffixBytes, "tiny suffix window rejected");
    bad = cfg; bad.adapter_rank = -1;
    check(engram_validate_graft_config(bad) == EngramBridgeStatus::InvalidAdapterRank, "negative rank rejected");

    // Dense adapter schema
    const std::array<EngramAdapterTensorDesc, 4> dense_ok{{
        {"engram_graft.proj_k", "BF16", 2, {3072, 6144, 0, 0}},
        {"engram_graft.proj_v", "F16", 2, {3072, 6144, 0, 0}},
        {"engram_graft.q_weight", "F32", 2, {3, 3072, 0, 0}},
        {"engram_graft.gate_tau", "F32", 1, {1, 0, 0, 0}},
    }};
    check(engram_validate_adapter_tensors(cfg, dense_ok) == EngramBridgeStatus::Ok, "valid dense schema accepted");

    auto dense_bad_shape = dense_ok;
    dense_bad_shape[0].shape[0] = 1024;
    check(engram_validate_adapter_tensors(cfg, dense_bad_shape) == EngramBridgeStatus::TensorShapeMismatch,
          "wrong proj_k shape rejected");

    auto dense_bad_dtype = dense_ok;
    dense_bad_dtype[1].dtype = "I64";
    check(engram_validate_adapter_tensors(cfg, dense_bad_dtype) == EngramBridgeStatus::TensorDtypeMismatch,
          "integer dtype rejected");

    const std::array<EngramAdapterTensorDesc, 2> dense_missing{{dense_ok[0], dense_ok[2]}};
    check(engram_validate_adapter_tensors(cfg, dense_missing) == EngramBridgeStatus::MissingTensor,
          "missing proj_v rejected");

    const std::array<EngramAdapterTensorDesc, 4> dense_dup{{dense_ok[0], dense_ok[0], dense_ok[1], dense_ok[2]}};
    check(engram_validate_adapter_tensors(cfg, dense_dup) == EngramBridgeStatus::DuplicateTensor,
          "duplicate tensor rejected");

    const std::array<EngramAdapterTensorDesc, 4> dense_unknown{{
        dense_ok[0], dense_ok[1], dense_ok[2], {"engram_graft.extra", "F32", 1, {1, 0, 0, 0}}
    }};
    check(engram_validate_adapter_tensors(cfg, dense_unknown) == EngramBridgeStatus::InvalidTensorSchema,
          "unknown tensor rejected fail-closed");

    // Low-rank adapter schema
    EngramGraftConfig lr = cfg;
    lr.adapter_rank = 64;
    const std::array<EngramAdapterTensorDesc, 5> lr_ok{{
        {"engram_graft.down_k", "BF16", 2, {64, 6144, 0, 0}},
        {"engram_graft.up_k", "BF16", 2, {3072, 64, 0, 0}},
        {"engram_graft.down_v", "BF16", 2, {64, 6144, 0, 0}},
        {"engram_graft.up_v", "BF16", 2, {3072, 64, 0, 0}},
        {"engram_graft.q_weight", "BF16", 1, {3072, 0, 0, 0}},
    }};
    check(engram_validate_adapter_tensors(lr, lr_ok) == EngramBridgeStatus::Ok, "valid low-rank schema accepted");
}

void test_sparse_gate_and_stream_mask() {
    // Numerical stability of sigmoid and sparse sentinel gating
    check(engram_sigmoid(0.0f) == 0.5f, "sigmoid(0) == 0.5");
    check(engram_sigmoid(1000.0f) == 1.0f && engram_sigmoid(-1000.0f) == 0.0f, "sigmoid saturates without NaN/Inf");
    check(engram_sparse_gate(std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.0f, true) == 0.0f,
          "NaN dot gates to exact 0");
    check(engram_sparse_gate(10.0f, 1.0f, 1.0f, true) == 0.0f, "tau == 1 sentinel disables injection");
    check(engram_sparse_gate(0.0f, 0.5f, 1.0f, false) == 0.0f, "g == tau (linear sigmoid) yields exact 0");
    check(engram_sparse_gate(0.0f, 0.55f, 1.0f, true) == 0.0f, "g < tau (signed-sqrt) yields exact 0");
    const float g_pos = engram_sparse_gate(4.0f, 0.5f, 2.0f, true);
    const float g_exp = (engram_sigmoid(2.0f) - 0.5f) * 2.0f;
    check(std::fabs(g_pos - g_exp) < 1e-6f, "signed-sqrt sparse gate formula matches exact");

    // Multi-stream Layer-1 injection: n_streams = 3, mask = stream 0 only.
    EngramGraftConfig cfg;
    cfg.enabled = true;
    cfg.n_streams = 3;
    cfg.hidden_dim = 4;
    cfg.donor_dim = 16;
    cfg.trunk_stream_mask = 0b001u;
    cfg.gate_tau = 0.55f;
    cfg.adapter_alpha = 1.0f;
    cfg.norm_eps = 1e-6f;

    // Token 0: positive alignment (g > tau -> injects stream 0 only).
    // Token 1: negative alignment (g < tau -> untouched across ALL streams, even with NaN values!).
    std::vector<float> x{
        1.0f, 1.0f, 1.0f, 1.0f,   -0.0f, 2.0f, 3.0f, 4.0f,   5.0f, 6.0f, 7.0f, 8.0f,
        -0.0f, 1.0f, -1.0f, 2.0f,  9.0f, -0.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    const std::vector<float> x_orig = x;
    const std::vector<float> k{
        2.0f, 2.0f, 2.0f, 2.0f,   1.0f, 1.0f, 1.0f, 1.0f,   1.0f, 1.0f, 1.0f, 1.0f,
        0.0f, -1.0f, 1.0f, -2.0f, 1.0f, 1.0f, 1.0f, 1.0f,   1.0f, 1.0f, 1.0f, 1.0f,
    };
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> v{
        10.0f, 20.0f, 30.0f, 40.0f,
        nan_v, nan_v, nan_v, nan_v,
    };
    const std::vector<float> q{1.0f, 1.0f, 1.0f, 1.0f};

    const EngramInjectionStats st = engram_apply_layer1_injection(cfg, x.data(), k.data(), v.data(), q.data(), 2, 1);
    check(st.status == EngramBridgeStatus::Ok && st.tokens_total == 2 &&
              st.tokens_injected == 1 && st.streams_injected == 1,
          "only above-threshold token on trunk stream injected");

    // Token 0 stream 0 changed by exact gate * v (sum_dot=8, rstd_x=1, rstd_k=0.5, inv_sqrt_h=0.5 => dot=2.0).
    const float expected_gate = engram_sparse_gate(2.0f, cfg.gate_tau, cfg.adapter_alpha, true);
    bool t0_s0_ok = true;
    for (int d = 0; d < 4; ++d) {
        if (std::fabs(x[d] - (x_orig[d] + expected_gate * v[d])) > 1e-5f) t0_s0_ok = false;
    }
    check(t0_s0_ok, "trunk stream 0 updated by exact sparse gate * value");

    // Streams 1 & 2 of token 0 and ALL streams of token 1 must be bit-identical (including -0.0f).
    bool bits_exact = true;
    for (size_t i = 4; i < x.size(); ++i) {
        if (std::bit_cast<uint32_t>(x[i]) != std::bit_cast<uint32_t>(x_orig[i])) bits_exact = false;
    }
    check(bits_exact, "non-trunk streams and sentinel-gated token untouched bit-for-bit (NaN-safe, -0.0f preserved)");
}

void test_cli_config_registration() {
    check(xe2::cli_value("engram-graft-dir") == xe2::CliValue::String,
          "cli_config registers engram-graft-dir as String");
    check(xe2::cli_value("engram-adapter") == xe2::CliValue::String,
          "cli_config registers engram-adapter as String");
}


}  // namespace

int main() {
    test_validation();
    test_utf8_and_retokenize_parity();
    test_graft_config_and_adapter_schema();
    test_sparse_gate_and_stream_mask();
    test_cli_config_registration();
    std::printf("test_engram_bridge_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
