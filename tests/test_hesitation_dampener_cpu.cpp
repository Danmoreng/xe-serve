// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::HesitationDampener, parse_hesitation_config,
// resolve_hesitation_bias_ids, SpiralMonitor integration, and ThinkingBudget sentinel flow.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_hesitation_dampener_cpu.cpp -o /tmp/test_hesitation_dampener_cpu && /tmp/test_hesitation_dampener_cpu

#include "hesitation_dampener.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

struct FakeTokenizer {
    std::map<std::string, std::vector<int32_t>> table;
    std::vector<int32_t> encode(const std::string& s, bool) const {
        auto it = table.find(s);
        if (it != table.end()) return it->second;
        return {};
    }
};

static ::JsonVal parse_json_ok(const char* s) {
    ::JsonVal v;
    const bool ok = JsonParser::try_parse_strict(s, v);
    check(ok, "JsonParser::try_parse_strict helper succeeded");
    return v;
}

static xe2::ThinkingBudget make_tb(xe2::ThinkingBudget::Phase initial_phase,
                                   int budget = xe2::kHesitationSentinelBudget) {
    return xe2::ThinkingBudget(budget,
                               initial_phase == xe2::ThinkingBudget::Phase::InThink,
                               151667, 151668, -1, {198, 200, 201});
}

// Feed `text` to a fresh dampener built from `cfg`, in `chunk`-byte token pieces (0 = one piece).
// The matcher is chunk-boundary invariant, so every chunking must give the same hit count.
static int feed_count(const xe2::HesitationConfig& cfg, std::string_view text, size_t chunk = 0) {
    xe2::HesitationDampener hd(cfg);
    if (chunk == 0) {
        hd.observe_token(1, text, true);
        return hd.count();
    }
    for (size_t i = 0; i < text.size(); i += chunk) {
        hd.observe_token(1, text.substr(i, std::min(chunk, text.size() - i)), true);
    }
    return hd.count();
}

int main() {
    using namespace xe2;

    // 1. Default-OFF zero-overhead bypass contract.
    {
        HesitationConfig cfg;
        check(!cfg.enabled(), "default config is disabled");
        check(!cfg.needs_think_tracking(), "default config needs no think tracking");
        check(!cfg.needs_close_trigger(), "default config needs no close trigger");
        check(!cfg.has_soft_bias(), "default config has no soft bias");
        std::string err;
        check(cfg.validate(err), "default config validates");

        HesitationDampener hd(cfg);
        check(!hd.enabled(), "default dampener is disabled");
        check(!hd.dampening_active(true), "disabled dampener never active in think");
        check(!hd.observe_token(1, "Hmm Hmm Hmm ", true), "disabled dampener never trips");
        check(hd.count() == 0, "disabled dampener count stays 0");
        check(hd.bias_steps() == 0, "disabled dampener bias_steps stays 0");
    }

    // 2. Dynamic single-token bias ID resolution: Qwen4 (1-tok) vs Muse (2-tok "H"+"mm").
    {
        FakeTokenizer qwen_tok;
        qwen_tok.table["Hmm"] = {8023};
        qwen_tok.table[" Hmm"] = {87148};
        qwen_tok.table["hmm"] = {11223};
        qwen_tok.table[" hmm"] = {99123};
        qwen_tok.table["Actually"] = {12345};
        qwen_tok.table[" Actually"] = {54321};
        const auto qids = resolve_hesitation_bias_ids(qwen_tok, hesitation_preset_words("default"));
        check(qids.size() == 6, "Qwen4 resolves all 6 single-token encodings");
        check(qids.front() == 8023 && qids.back() == 99123, "resolved IDs are sorted");

        // Muse tokenizer: "Hmm" splits into 2 tokens [52, 5520] — MUST NOT bias prefix 52 ("H")!
        FakeTokenizer muse_tok;
        muse_tok.table["Hmm"] = {52, 5520};
        muse_tok.table[" Hmm"] = {465, 5520};
        muse_tok.table["hmm"] = {327, 5520};
        muse_tok.table[" hmm"] = {327, 5520};
        muse_tok.table["Actually"] = {8888};
        muse_tok.table[" Actually"] = {9999};
        muse_tok.table["Wait"] = {7777};
        muse_tok.table[" Wait"] = {7778};
        const auto mids = resolve_hesitation_bias_ids(muse_tok, hesitation_preset_words("extended"));
        check(mids.size() == 4, "Muse only resolves single-token words, skipping 2-token Hmm");
        for (int32_t id : mids) {
            check(id != 52 && id != 465 && id != 327 && id != 5520, "Muse never biases subword prefix/suffix");
        }
        // Duplicate IDs deduplicate cleanly.
        FakeTokenizer dup_tok;
        dup_tok.table["Hmm"] = {42};
        dup_tok.table[" Hmm"] = {42};
        const auto dids = resolve_hesitation_bias_ids(dup_tok, {"Hmm"});
        check(dids.size() == 1 && dids[0] == 42, "duplicate bias IDs deduplicated");
    }

    // 3. Causal streaming word-boundary matcher & chunk-boundary invariance (1-byte splits, 2-token Muse).
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 4;
        cfg.words = hesitation_preset_words("default");
        cfg.bias_ids = {8023, 87148};

        const std::string text =
            "Hmm, let me check. Hmmming is not a hit, myHmm neither, hmm_var neither! "
            "Actually, hmm: wait. Hmm. Actually? ";
        // Expected hits: "Hmm", "Actually", "hmm", "Hmm", "Actually" = 5 hits.

        // (a) Single chunk
        HesitationDampener hd_one(cfg);
        hd_one.observe_token(1, text, true);
        check(hd_one.count() == 5, "word-boundary matcher counts exact 5 words, ignores substrings");
        check(hd_one.close_tripped(), "close_at=4 tripped on single chunk");

        // (b) 1-byte chunks
        HesitationDampener hd_byte(cfg);
        int trip_idx = -1;
        for (size_t i = 0; i < text.size(); ++i) {
            if (hd_byte.observe_token(1, std::string_view(text.data() + i, 1), true) && trip_idx < 0) {
                trip_idx = static_cast<int>(i);
            }
        }
        check(hd_byte.count() == hd_one.count(), "1-byte split matches single-chunk count exactly");
        check(hd_byte.close_tripped(), "1-byte split trips close_at");
        check(trip_idx > 0, "1-byte split records exact trip boundary");

        // (c) Muse 2-token split: "H" + "mm" + ","
        HesitationDampener hd_muse(cfg);
        check(!hd_muse.observe_token(52, "H", true), "Muse part 1 'H' does not count");
        check(!hd_muse.observe_token(5520, "mm", true), "Muse part 2 'mm' waits for delimiter");
        check(hd_muse.count() == 0, "word not flushed mid-word");
        hd_muse.observe_token(11, ",", true);
        check(hd_muse.count() == 1, "Muse 2-token 'H'+'mm'+',' counts as 1 hit");
        check(!hd_muse.dampening_active(true), "count 1 < dampen_at 2");
        hd_muse.observe_token(465, " H", true);
        hd_muse.observe_token(5520, "mm ", true);
        check(hd_muse.count() == 2, "Muse 2-token ' H'+'mm ' counts as 2nd hit");
        check(hd_muse.dampening_active(true), "count 2 >= dampen_at 2 inside <think>");
        check(!hd_muse.dampening_active(false), "dampening inactive outside <think>");

        // (d) Overlong token (> kMaxHesitationWordLen) never false-matches its tail.
        HesitationDampener hd_long(cfg);
        const std::string overlong = std::string(kMaxHesitationWordLen + 5, 'a') + "Hmm ";
        hd_long.observe_token(1, overlong, true);
        check(hd_long.count() == 0, "overflowed word ending in Hmm does not false-match");
        hd_long.observe_token(1, "Hmm ", true);
        check(hd_long.count() == 1, "matcher recovers cleanly after overflowed word");

        // (e) High-bit UTF-8 bytes do not cause UB in std::isalnum/isspace and act as word delimiters.
        HesitationDampener hd_utf8(cfg);
        hd_utf8.observe_token(1, "Hmm\xE2\x80\x99s ", true);
        check(hd_utf8.count() == 1, "UTF-8 smart apostrophe cleanly terminates Hmm");
    }

    // 4. Token-ID-only mode (word_match = false).
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.close_at = 3;
        cfg.word_match = false;
        cfg.bias_ids = {8023, 87148};
        HesitationDampener hd(cfg);
        check(!hd.observe_token(999, "Hmm Hmm Hmm ", true), "word_match=false ignores text pieces");
        check(hd.count() == 0, "word_match=false count stays 0 on non-matching ID");
        check(!hd.observe_token(8023, "x", true), "token-ID hit 1");
        check(!hd.observe_token(87148, "y", true), "token-ID hit 2");
        check(hd.dampening_active(true), "token-ID mode activates soft bias at count 2");
        check(hd.observe_token(8023, "z", true), "token-ID hit 3 trips close_at");
    }

    // 5. apply_bias_to_logits preserves -inf/+inf/NaN and leaves unrelated tokens untouched.
    {
        HesitationConfig cfg;
        cfg.dampen_at = 1;
        cfg.dampen_bias = -4.0f;
        cfg.bias_ids = {1, 2, 3, 4, 999}; // 999 out of bounds, must be ignored safely
        HesitationDampener hd(cfg);
        std::vector<float> logits = {
            1.5f,
            3.0f,
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            7.25f,
        };
        hd.apply_bias_to_logits(logits.data(), static_cast<int>(logits.size()));
        check(logits[0] == 1.5f, "unrelated token 0 untouched");
        check(logits[1] == -1.0f, "finite bias token 1 shifted by -4.0");
        check(std::isinf(logits[2]) && logits[2] < 0.0f, "-inf preserved");
        check(std::isinf(logits[3]) && logits[3] > 0.0f, "+inf preserved");
        check(std::isnan(logits[4]), "NaN preserved");
        check(logits[5] == 7.25f, "unrelated token 5 untouched");
        check(hd.bias_steps() == 1, "bias_steps incremented");

        // Null/empty vocab must be safe no-op.
        hd.apply_bias_to_logits(nullptr, 10);
        hd.apply_bias_to_logits(logits.data(), 0);
        check(hd.bias_steps() == 1, "null/empty apply_bias_to_logits is no-op");
    }

    // 6. Strict in_think scoping & ThinkingBudget sentinel trigger_spiral() integration.
    {
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 3;
        cfg.words = hesitation_preset_words("default");
        cfg.bias_ids = {8023};
        HesitationDampener hd(cfg);

        // Before <think> opens, nothing counts or trips.
        auto tb = make_tb(ThinkingBudget::Phase::BeforeThink);
        hd.observe_and_apply(8023, "Hmm Hmm Hmm ", tb);
        check(hd.count() == 0 && !hd.close_tripped(), "BeforeThink ignores hesitation words");
        check(!tb.must_force_close(), "BeforeThink does not force close");

        // Enter <think> via open_id.
        tb.on_token(151667);
        check(tb.phase() == ThinkingBudget::Phase::InThink, "entered InThink");
        hd.observe_and_apply(8023, "Hmm, ", tb);
        hd.observe_and_apply(8023, "Actually, ", tb);
        check(hd.count() == 2 && hd.dampening_active(true), "count 2 activates dampening inside <think>");
        check(!tb.must_force_close(), "not forcing close yet at count 2");

        // 3rd hit trips trigger_spiral() even under sentinel budget 1<<20!
        hd.observe_and_apply(8023, "hmm. ", tb);
        check(hd.close_tripped(), "close_tripped set at count 3");
        check(tb.must_force_close(), "ThinkingBudget sentinel enters force-close after trigger_spiral()");
        const int close_tok1 = tb.apply_step(8023);
        check(close_tok1 == 198, "first forced wrap-up token emitted");

        // After phase transitions past InThink (Closed), dampening stops immediately.
        while (tb.must_force_close()) (void)tb.apply_step(8023);
        check(tb.phase() == ThinkingBudget::Phase::Closed, "sentinel budget closes cleanly");
        check(!hd.dampening_active(tb.phase() == ThinkingBudget::Phase::InThink), "dampening stops once Closed");
        hd.observe_and_apply(8023, "Hmm Hmm ", tb);
        check(hd.count() == 3, "Closed phase no longer increments count");

        // Verify Disabled ThinkingBudget (budget=-1) would NOT fire trigger_spiral().
        ThinkingBudget tb_off(-1, true, 151667, 151668);
        tb_off.trigger_spiral();
        check(!tb_off.must_force_close(), "disabled ThinkingBudget ignores trigger_spiral (why sentinel exists)");

        // Verify reset() clears all counters and flags cleanly.
        hd.reset();
        check(hd.count() == 0 && !hd.close_tripped() && !hd.spiral_tripped() && hd.bias_steps() == 0,
              "reset() clears runtime state cleanly");
    }

    // 7. SpiralMonitor integration inside HesitationDampener.
    {
        HesitationConfig cfg;
        cfg.spiral_monitor = true;
        HesitationDampener hd(cfg);
        auto tb = make_tb(ThinkingBudget::Phase::InThink);
        const std::string_view windows[] = {
            "First I should inspect src/worker.cpp and trace compute_loss with batch_size returning 0x70000001 during step execution now. ",
            "Wait, actually maybe compute_loss in src/worker.cpp fails with 0x70000001 because batch_size was not reset properly yet here. ",
            "Hmm, on second thought I ought to check src/worker.cpp again: compute_loss keeps producing 0x70000001 for the same batch_size. ",
            "Alternatively let me re-check compute_loss inside src/worker.cpp and see if batch_size still causes error 0x70000001 right now. ",
            "Checking src/worker.cpp again because compute_loss and batch_size still produce 0x70000001 on every retry step right now. ",
            "Still stuck on src/worker.cpp where compute_loss with batch_size outputs 0x70000001 repeatedly without any change at all. ",
        };
        for (int rep = 0; rep < 2; ++rep) {
            for (auto w : windows) hd.observe_and_apply(10, w, tb);
        }
        check(hd.spiral_tripped(), "SpiralMonitor trips via HesitationDampener");
        check(tb.must_force_close(), "SpiralMonitor triggers ThinkingBudget force-close");
    }

    // 8. Fail-closed parse_hesitation_config tests.
    {
        HesitationConfig defs, out;
        std::string err;

        check(parse_hesitation_config(parse_json_ok(R"({})"), defs, out, err), "empty object ok");
        check(!out.enabled(), "empty object stays disabled");

        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":-4.0,"hesitation_close_at":10,"hesitation_phrases":"extended","spiral_monitor":false})"),
            defs, out, err), "valid full override ok");
        check(out.dampen_at == 6 && out.close_at == 10 && out.dampen_bias == -4.0f, "parsed values exact");
        check(out.words.size() == 4, "extended preset populates 4 words");

        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":"Hmm,Wait,Maybe"})"),
            defs, out, err), "valid CSV override ok");
        check(out.words.size() == 3 && out.words[2] == "Maybe", "CSV entries parsed");

        // Reject invalid types, ranges, positive bias, bad CSV.
        const char* bad_inputs[] = {
            R"({"hesitation_dampen_at":-1})",
            R"({"hesitation_dampen_at":10001})",
            R"({"hesitation_dampen_at":2.5})",
            R"({"hesitation_dampen_at":"6"})",
            R"({"hesitation_dampen_at":true})",
            R"({"hesitation_close_at":-5})",
            R"({"hesitation_close_at":true})",
            R"({"hesitation_dampen_at":6,"hesitation_close_at":4})",
            R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":0.0})",
            R"({"hesitation_dampen_at":6,"hesitation_dampen_bias":-0.0})",
            R"({"hesitation_dampen_at":6,"hesitation_phrases":"none"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"off"})",
            R"({"hesitation_dampen_bias":0.5})",
            R"({"hesitation_dampen_bias":-51.0})",
            R"({"hesitation_dampen_bias":"-4"})",
            R"({"spiral_monitor":1})",
            R"({"hesitation_word_match":"yes"})",
            R"({"hesitation_word_match":1})",
            R"({"hesitation_phrases":123})",
            R"({"hesitation_phrases":"Hmm,123"})",
            R"({"hesitation_phrases":"Hmm,"})",
            R"({"hesitation_phrases":"a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q"})",
            R"({"hesitation_dampen_at":100000})",
        };
        for (const char* bad : bad_inputs) {
            err.clear();
            const bool ok = parse_hesitation_config(parse_json_ok(bad), defs, out, err);
            check(!ok && !err.empty(), bad);
        }

        // Whitespace-padded preset resolves cleanly as preset, not literal CSV word.
        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":" extended "})"),
            defs, out, err), "whitespace-padded preset ok");
        check(out.words.size() == 4 && out.words[3] == "Wait", "whitespace-padded preset resolves to 4 words");

        // phrases="none" is valid when only spiral_monitor is active.
        check(parse_hesitation_config(
            parse_json_ok(R"({"spiral_monitor":true,"hesitation_phrases":"none"})"),
            defs, out, err), "phrases=none allowed when only spiral_monitor is active");

        // Non-finite dampen_bias rejected directly by validate().
        HesitationConfig nan_cfg;
        nan_cfg.dampen_at = 1;
        nan_cfg.dampen_bias = std::numeric_limits<float>::quiet_NaN();
        check(!nan_cfg.validate(err), "NaN dampen_bias rejected");
        nan_cfg.dampen_bias = -std::numeric_limits<float>::infinity();
        check(!nan_cfg.validate(err), "-inf dampen_bias rejected");

        // Null overrides leave defaults intact.
        HesitationConfig d2;
        d2.dampen_at = 6;
        d2.close_at = 10;
        check(parse_hesitation_config(
            parse_json_ok(R"({"hesitation_dampen_at":null,"hesitation_close_at":null,"hesitation_dampen_bias":null,"hesitation_phrases":null})"),
            d2, out, err), "null overrides accepted");
        check(out.dampen_at == 6 && out.close_at == 10, "null overrides preserve defaults");

        // Explicit phrases override clears stale pre-resolved bias_ids.
        HesitationConfig d3;
        d3.dampen_at = 6;
        d3.bias_ids = {123, 456};
        d3.words = {"Old"};
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_phrases":"extended"})"), d3, out, err),
              "phrases override succeeds");
        check(out.bias_ids.empty() && out.words.size() == 4, "phrases override forces re-resolution");

        // Cap at kMaxHesitationBiasIds (16) and ignore negative token IDs.
        FakeTokenizer big_tok;
        std::vector<std::string> many_words = {"wa", "wb", "wc", "wd", "we", "wf", "wg", "wh", "wi", "wj"};
        for (size_t i = 0; i < many_words.size(); ++i) {
            big_tok.table[many_words[i]] = {static_cast<int32_t>(100 + i)};
            big_tok.table[" " + many_words[i]] = {static_cast<int32_t>(200 + i)};
        }
        big_tok.table["neg"] = {-5};
        many_words.push_back("neg");
        const auto capped = resolve_hesitation_bias_ids(big_tok, many_words);
        check(capped.size() == kMaxHesitationBiasIds, "bias_ids capped at kMaxHesitationBiasIds");
        for (int32_t id : capped) check(id >= 0, "negative token IDs ignored");

        // needs_token_text() returns false in token-ID-only mode without spiral_monitor.
        HesitationConfig id_only;
        id_only.dampen_at = 2;
        id_only.word_match = false;
        id_only.bias_ids = {8023};
        HesitationDampener hd_id(id_only);
        check(!hd_id.needs_token_text(), "needs_token_text false when word_match=false and spiral=false");

        // configure() reuse switches spiral_monitor from true -> false cleanly.
        HesitationConfig sp_on;
        sp_on.spiral_monitor = true;
        hd_id.configure(sp_on);
        check(hd_id.spiral_enabled() && hd_id.needs_token_text(), "configure enables spiral_monitor");
        hd_id.configure(id_only);
        check(!hd_id.spiral_enabled() && !hd_id.needs_token_text(), "configure disables spiral_monitor");

        // Zero bias apply_bias_to_logits is a safe no-op.
        std::vector<float> lbuf = {1.0f, 2.0f};
        HesitationConfig zb;
        zb.dampen_at = 1;
        zb.dampen_bias = 0.0f;
        zb.bias_ids = {0};
        HesitationDampener hd_zb(zb);
        hd_zb.apply_bias_to_logits(lbuf.data(), static_cast<int>(lbuf.size()));
        check(lbuf[0] == 1.0f && hd_zb.bias_steps() == 0, "zero dampen_bias is no-op");

        // Transition guard: <think> open token must not be counted when caller checks was_in_think.
        HesitationConfig tr_cfg;
        tr_cfg.close_at = 1;
        tr_cfg.words = {"think"};
        HesitationDampener hd_tr(tr_cfg);
        auto tb_tr = make_tb(ThinkingBudget::Phase::BeforeThink);
        const bool was_in = (tb_tr.phase() == ThinkingBudget::Phase::InThink);
        tb_tr.on_token(151667);
        if (was_in) hd_tr.observe_and_apply(151667, "<think>", tb_tr);
        check(hd_tr.count() == 0 && !hd_tr.close_tripped(), "open <think> transition skipped when guarded by was_in_think");

        // Case-sensitivity verification on default preset {"Hmm", "hmm", "Actually"}.
        HesitationConfig cs_cfg;
        cs_cfg.dampen_at = 1;
        cs_cfg.words = hesitation_preset_words("default");
        HesitationDampener hd_cs(cs_cfg);
        hd_cs.observe_token(1, "actually HMM ACTUALLY Hmm ", true);
        check(hd_cs.count() == 1, "default preset matching is explicitly case-sensitive");

        // kMaxHesitationWords (16 since v4.1) truncation check on direct hesitation_preset_words CSV.
        const auto capped_words = hesitation_preset_words(
            "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s,t");
        check(capped_words.size() == kMaxHesitationWords, "hesitation_preset_words truncates at kMaxHesitationWords");
        check(kMaxHesitationWords == 16, "v4.1 raised the entry cap from 8 to 16 for the multilingual preset");
    }

    // 9. Inline observe_spec_token tests (exact serial parity & close_id/tool_id ordering).
    {
        // (a) Stops inline when dampen_at activates (soft bias) without tripping close_at.
        HesitationConfig cfg;
        cfg.dampen_at = 2;
        cfg.dampen_bias = -4.0f;
        cfg.close_at = 4;
        cfg.words = {"Hmm"};
        cfg.bias_ids = {8023};
        HesitationDampener hd(cfg);
        auto phase = ThinkingBudget::Phase::InThink;
        auto o1 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, false);
        check(!o1.stop_here && !o1.trip_spiral && hd.count() == 1, "spec hit 1 does not stop");
        auto o2 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, false);
        check(o2.stop_here && !o2.trip_spiral && hd.count() == 2, "spec hit 2 stops inline when dampen_at activates");

        // (b) Once dampening is already active, does not stop again until close_at.
        auto o3 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, true);
        check(!o3.stop_here && !o3.trip_spiral && hd.count() == 3, "spec hit 3 continues while dampen already active");
        auto o4 = hd.observe_spec_token(8023, "Hmm ", phase, 151667, 151668, 151657, false, true);
        check(o4.stop_here && o4.trip_spiral && hd.close_tripped(), "spec hit 4 stops inline and trips spiral");

        // (c) close_id (</think>) checked BEFORE observe_token -> never falsely trips on </think>.
        HesitationConfig ccfg;
        ccfg.close_at = 1;
        ccfg.words = {"think"};
        HesitationDampener hdc(ccfg);
        auto p2 = ThinkingBudget::Phase::InThink;
        auto oc = hdc.observe_spec_token(151668, "</think>", p2, 151667, 151668, 151657, false, false);
        check(!oc.stop_here && !oc.trip_spiral && hdc.count() == 0 && p2 == ThinkingBudget::Phase::Closed,
              "close_id closes phase before observe_token and never trips");

        // (d) tool_id (<tool_call>) also closes phase without tripping.
        HesitationDampener hdt(ccfg);
        auto p3 = ThinkingBudget::Phase::InThink;
        auto ot = hdt.observe_spec_token(151657, "think ", p3, 151667, 151668, 151657, false, false);
        check(!ot.stop_here && !ot.trip_spiral && hdt.count() == 0 && p3 == ThinkingBudget::Phase::Closed,
              "tool_id closes phase before observe_token and never trips");

        // (e) open_id transitions BeforeThink -> InThink without counting itself, then next token counts.
        HesitationDampener hdo(ccfg);
        auto p4 = ThinkingBudget::Phase::BeforeThink;
        auto oo = hdo.observe_spec_token(151667, "<think>", p4, 151667, 151668, 151657, false, false);
        check(!oo.stop_here && !oo.trip_spiral && hdo.count() == 0 && p4 == ThinkingBudget::Phase::InThink,
              "open_id opens InThink without counting itself");
        auto on = hdo.observe_spec_token(99, "think ", p4, 151667, 151668, 151657, false, false);
        check(on.stop_here && on.trip_spiral && hdo.count() == 1,
              "token immediately after open_id is observed inside InThink");
    }

    // 10. v4.1 multilingual preset, entry parser, folding tables and fail-closed validator.
    {
        const auto ml = hesitation_preset_words("multilingual");
        check(ml.size() == 10, "multilingual preset has 10 entries (3 EN exact + 7 ES)");
        check(ml[0] == "Hmm" && ml[1] == "hmm" && ml[2] == "Actually",
              "multilingual keeps the EN default entries first and unchanged");
        check(ml[3] == "Espera," && ml[4] == "Un momento," && ml[5] == "Déjame revisar" &&
              ml[6] == "Déjame verificar" && ml[7] == "En realidad," && ml[8] == "Veamos de nuevo" && ml[9] == "A ver,",
              "multilingual ES entries are exact");
        check(hesitation_preset_words(" Multilingual ").size() == 10, "preset names are lowercased and trimmed");
        check(hesitation_preset_words("en_es").size() == 10, "en_es alias resolves to multilingual");
        const auto df = hesitation_preset_words("default");
        check(df.size() == 3 && df[0] == "Hmm" && df[1] == "hmm" && df[2] == "Actually", "default preset unchanged (v4.0)");

        // Folding tables: Latin-1 letters -> ASCII; the two signs and ASCII are not folded here.
        check(fold_latin1_letter(0xE9) == 'e' && fold_latin1_letter(0xC9) == 'e' && fold_latin1_letter(0xD1) == 'n' &&
              fold_latin1_letter(0xFC) == 'u' && fold_latin1_letter(0xDC) == 'u' && fold_latin1_letter(0xC7) == 'c' &&
              fold_latin1_letter(0xF3) == 'o' && fold_latin1_letter(0xED) == 'i' && fold_latin1_letter(0xE1) == 'a',
              "fold_latin1_letter maps accented Spanish vowels and n to ASCII");
        check(fold_latin1_letter(0xD7) == 0 && fold_latin1_letter(0xF7) == 0 && fold_latin1_letter(0xC6) == 0 &&
              fold_latin1_letter(0x61) == 0 && fold_latin1_letter(0x2019) == 0,
              "fold_latin1_letter refuses signs, ligatures, ASCII and non-Latin-1");
        check(is_latin_letter_cp(0xE9) && is_latin_letter_cp(0xD1) && is_latin_letter_cp(0x151) && is_latin_letter_cp(0x1E00),
              "is_latin_letter_cp accepts Latin-script letters");
        check(!is_latin_letter_cp(0x2019) && !is_latin_letter_cp(0x2026) && !is_latin_letter_cp(0xD7) &&
              !is_latin_letter_cp(0xA1) && !is_latin_letter_cp(0x41) && !is_latin_letter_cp(0x416),
              "is_latin_letter_cp rejects punctuation, signs, ASCII and non-Latin scripts");

        HesitationEntry e;
        auto bytes = [](const HesitationEntry& en) { return std::string(en.bytes.data(), en.len); };
        check(parse_hesitation_entry("Espera,", e) == HesitationEntryError::None && e.anchor && e.fold &&
              e.n_words == 1 && bytes(e) == "espera", "entry 'Espera,' -> anchored folded 'espera'");
        check(parse_hesitation_entry("Un momento,", e) == HesitationEntryError::None && e.anchor && e.fold &&
              e.n_words == 2 && bytes(e) == "un momento", "entry 'Un momento,' -> anchored folded 'un momento'");
        check(parse_hesitation_entry("Déjame revisar", e) == HesitationEntryError::None && !e.anchor && e.fold &&
              e.n_words == 2 && bytes(e) == "dejame revisar", "entry 'Déjame revisar' -> folded unanchored phrase");
        check(parse_hesitation_entry("Hmm", e) == HesitationEntryError::None && !e.fold && !e.anchor &&
              e.n_words == 1 && bytes(e) == "Hmm", "legacy entry stays exact and case-sensitive");
        check(parse_hesitation_entry("Hmm.", e) == HesitationEntryError::None && e.fold && e.anchor &&
              bytes(e) == "hmm", "anchored ASCII entry becomes folded");
        check(parse_hesitation_entry("A ver,", e) == HesitationEntryError::None && bytes(e) == "a ver", "entry 'A ver,' folds");
        check(parse_hesitation_entry("  Wait  ", e) == HesitationEntryError::None && !e.fold && bytes(e) == "Wait",
              "entry is trimmed like v4.0");
        check(hesitation_anchor_marker(',') && hesitation_anchor_marker('.') && hesitation_anchor_marker('!') &&
              !hesitation_anchor_marker(' ') && !hesitation_anchor_marker('a'), "anchor markers are , . ; : ! ? only");

        std::string err;
        for (const char* ok : {"multilingual", "en_es", "Hmm", "Hmm,Wait,Maybe", "Espera.", "Un momento.", "A ver.",
                               "Veamos de nuevo", "Déjame revisar", "Hmm,Espera.,Un momento.,Déjame revisar",
                               "abcdefghijklmnopqrstuvwx", "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p"}) {
            err.clear();
            const bool v = valid_hesitation_preset_or_csv(ok, err);
            if (!v) std::fprintf(stderr, "       (expected ok: %s -> %s)\n", ok, err.c_str());
            check(v, ok);
        }
        struct Bad { const char* s; HesitationEntryError want; const char* name; } bads[] = {
            {"", HesitationEntryError::Empty, "empty entry rejected"},
            {".", HesitationEntryError::Empty, "anchor-only entry rejected"},
            {"Hmm..", HesitationEntryError::BadChar, "double anchor rejected"},
            {"a b c d e", HesitationEntryError::TooManyWords, "5-word entry rejected"},
            {"Hmm  Wait", HesitationEntryError::BadSpace, "double space rejected"},
            {"123", HesitationEntryError::BadChar, "digits rejected"},
            {"Hmm-x", HesitationEntryError::BadChar, "hyphen rejected"},
            {"h_mm", HesitationEntryError::BadChar, "underscore rejected"},
            {"l'idée", HesitationEntryError::BadChar, "apostrophe rejected"},
            {"\xD0\x96\xD0\xB4\xD0\xB8", HesitationEntryError::BadChar, "Cyrillic entry rejected"},
            {"abcdefghijklmnopqrstuvwxyz", HesitationEntryError::TooLong, "25-byte entry rejected"},
        };
        for (const auto& b : bads) {
            check(parse_hesitation_entry(b.s, e) == b.want, b.name);
        }
        for (const char* bad : {"Hmm,", "Hmm,,Wait", "a b c d e", "Hmm  Wait", "123", "Hmm-x", "..", ".",
                                "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q", "abcdefghijklmnopqrstuvwxyz"}) {
            err.clear();
            const bool v = valid_hesitation_preset_or_csv(bad, err);
            if (v) std::fprintf(stderr, "       (expected reject: %s)\n", bad);
            check(!v && !err.empty(), bad);
        }
        HesitationConfig big;
        big.close_at = 4;
        big.phrases = "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p";
        check(big.validate(err), "16-entry CSV at the cap validates");
        big.phrases = "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q";
        check(!big.validate(err) && !err.empty(), "17-entry CSV rejected");
    }

    // 11. v4.1 Spanish triggers: accented/unaccented, case-insensitive, punctuation anchors, prose precision.
    {
        HesitationConfig cfg;
        cfg.close_at = 10;
        cfg.words = hesitation_preset_words("multilingual");
        HesitationDampener probe(cfg);
        check(probe.phrase_match_enabled() && probe.num_entries() == 10, "multilingual preset enables UTF-8 phrase matching");

        struct Case { const char* text; int hits; const char* name; } cases[] = {
            // Anchored interjections count with any sentence punctuation or a line break.
            {"Espera, la cuota no es eso.", 1, "Espera, counts"},
            {"Espera.", 1, "Espera. counts"},
            {"Espera… ", 1, "Espera… (U+2026) counts"},
            {"Espera—no.", 1, "Espera— (U+2014) counts"},
            {"Espera\n", 1, "Espera + newline counts"},
            {"ESPERA, ", 1, "ESPERA, counts (case fold)"},
            {"¡Espera! ", 1, "¡Espera! counts; inverted exclamation is a delimiter"},
            {"pero espera,", 1, "'pero espera,' counts (Pero espera)"},
            {"Un momento,", 1, "Un momento, counts"},
            {"un momento.", 1, "un momento. counts (lowercase)"},
            {"Un momento… ", 1, "Un momento… counts"},
            {"Déjame revisar el cálculo.", 1, "Déjame revisar counts (accented)"},
            {"Dejame revisar. ", 1, "Dejame revisar counts (unaccented)"},
            {"DÉJAME REVISAR, ", 1, "DÉJAME REVISAR counts (uppercase accents fold)"},
            {"déjame verificar. ", 1, "déjame verificar counts"},
            {"Dejame verificar otra vez.", 1, "Dejame verificar counts"},
            {"En realidad,", 1, "En realidad, counts"},
            {"en realidad,", 1, "en realidad, counts (lowercase)"},
            {"Veamos de nuevo.", 1, "Veamos de nuevo counts"},
            {"veamos de nuevo ", 1, "veamos de nuevo counts (lowercase, ASCII multi-word)"},
            {"A ver,", 1, "A ver, counts"},
            {"a ver,", 1, "a ver, counts (lowercase)"},
            {"Vamos a ver, si funciona", 1, "'Vamos a ver,' contains the interjection"},
            {"A ver...", 1, "A ver... counts"},
            // Word-boundary / phrase-prefix precision: ordinary Spanish prose and math never count.
            {"esperado ", 0, "esperado != espera"},
            {"Esperando a que termine ", 0, "Esperando != espera"},
            {"// backpressure: espera a que se libere alguno (o bloqueante)", 0, "verb 'espera a que' never counts"},
            {"El hilo espera y luego continúa ", 0, "verb 'espera' + space never counts"},
            {"momento angular ", 0, "momento angular never counts"},
            {"el momento angular es L = r x p ", 0, "'momento angular' never counts"},
            {"un momento angular ", 0, "'un momento angular' is not the interjection"},
            {"realidad física ", 0, "realidad física never counts"},
            {"la realidad ", 0, "realidad != en realidad,"},
            {"En realidad el coste extra es una copia ", 0, "unanchored 'En realidad el' never counts"},
            {"veamos ", 0, "bare veamos never counts"},
            {"Veamos ahora el caso ", 0, "Veamos ahora != Veamos de nuevo"},
            {"de nuevo ", 0, "de nuevo != Veamos de nuevo"},
            {"a ver si funciona ", 0, "'a ver si' never counts (unanchored)"},
            {"una versión del runtime ", 0, "versión is one word"},
            {"Déjame en paz ", 0, "bare Déjame never counts"},
            {"revisar verificar ", 0, "bare verbs never count"},
            {"momento realidad ", 0, "bare nouns never count"},
            {"Hmm ", 1, "EN 'Hmm' still counts under the multilingual preset"},
            {"Wait ", 0, "no EN 'Wait' in the multilingual preset"},
        };
        for (const auto& c : cases) {
            const int got = feed_count(cfg, c.text);
            if (got != c.hits) std::fprintf(stderr, "       (case '%s' expected %d got %d)\n", c.name, c.hits, got);
            check(got == c.hits, c.name);
        }

        // A legitimate Spanish step-by-step derivation + systems prose accumulates ZERO hits.
        const std::string derivation =
            "Primero calculamos el tipo mensual: r = 0,036 / 12 = 0,003. "
            "La cuota C cumple C = P·r / (1 − (1+r)^−n). El momento angular no interviene; la realidad física "
            "del préstamo es que el capital vivo decrece. Con P = 120000, n = 240: (1,003)^240 = 2,0522. "
            "C = 360 · 2,0522 / 1,0522 = 702,14. El hilo espera a que el DMA termine antes de liberar el búfer.";
        check(feed_count(cfg, derivation) == 0, "legit Spanish derivation + systems prose = 0 hits");

        // Mixed EN + ES in one think block: every interjection counts exactly once.
        check(feed_count(cfg, "Hmm, espera un momento. Actually, déjame revisar.") == 4, "mixed EN+ES interjections count 4");
        check(feed_count(cfg, "Hmm, Espera, Un momento, Déjame revisar, Déjame verificar, En realidad, Veamos de nuevo, "
                             "A ver, hmm Actually.") == 10, "all 10 preset entries fire once each in one block");

        // Overflowed (> 24 bytes) or unfoldable words are barriers: their tail never completes a phrase.
        check(feed_count(cfg, "Déjame aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa revisar ") == 0, "overflowed middle word blocks the phrase");
        check(feed_count(cfg, "Déjame ß revisar ") == 0, "unfoldable Latin-1 letter (ß, U+00DF) blocks the phrase");
        check(feed_count(cfg, "Déjame ł revisar ") == 0, "unfoldable Latin Extended-A letter (ł, U+0142) blocks the phrase");
        check(feed_count(cfg, std::string(30, 'a') + " Espera, ") == 1, "barrier word does not block a later single-word interjection");
        check(feed_count(cfg, std::string(30, 'a') + "Espera, ") == 0, "overlong run glued to Espera is one overflowed word (v4.0 rule)");
        check(feed_count(cfg, "Hmm aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ") == 1, "barrier after Hmm keeps the exact EN hit");

        // Red-team D1/D2 regressions: invalid UTF-8 fail-closed, non-space phrase barriers, NBSP/aborted-UTF-8 non-anchors.
        {
            HesitationEntry bad_e;
            std::string bad_err;
            check(parse_hesitation_entry("\xC3""A", bad_e) == HesitationEntryError::BadChar,
                  "D1: invalid UTF-8 lead 0xC3 + ASCII 'A' rejected by parse_hesitation_entry");
            check(!valid_hesitation_preset_or_csv("\xC3""A", bad_err),
                  "D1: invalid UTF-8 CSV entry rejected by valid_hesitation_preset_or_csv");
            check(feed_count(cfg, "En. realidad, ") == 0, "D2: period breaks 'En. realidad,'");
            check(feed_count(cfg, "En\nrealidad, ") == 0, "D2: newline breaks 'En\\nrealidad,'");
            check(feed_count(cfg, "a = ver, ") == 0, "D2: operator '=' breaks 'a = ver,'");
            check(feed_count(cfg, "if (a) ver, ") == 0, "D2: paren ')' breaks 'if (a) ver,'");
            check(feed_count(cfg, "x[a].ver, ") == 0, "D2: bracket/dot breaks 'x[a].ver,'");
            check(feed_count(cfg, "opcion a:\nver. ") == 0, "D2: colon+newline breaks 'opcion a:\\nver.'");
            check(feed_count(cfg, "un, momento, ") == 0, "D2: comma breaks 'un, momento,'");
            check(feed_count(cfg, "Déjame. revisar ") == 0, "D2: period breaks 'Déjame. revisar'");
            check(feed_count(cfg, "veamos; de: nuevo ") == 0, "D2: semicolons/colons break 'veamos; de: nuevo'");
            check(feed_count(cfg, "espera\xC2\xA0""a que ") == 0, "D2: UTF-8 NBSP (U+00A0) does not anchor 'Espera,'");
            check(feed_count(cfg, "espera\xC3""a ") == 0, "D2: aborted UTF-8 lead byte does not anchor 'Espera,'");
        }
    }

    // 12. English triggers are regression-free inside the multilingual preset (exact v4.0 entries over UTF-8 text).
    {
        const std::string en_text =
            "Hmm, let me check. Hmmming is not a hit, myHmm neither, hmm_var neither! "
            "Actually, hmm: wait. Hmm. Actually? ";
        HesitationConfig legacy;
        legacy.close_at = 4;
        legacy.words = hesitation_preset_words("default");
        HesitationConfig ml = legacy;
        ml.words = hesitation_preset_words("multilingual");
        check(feed_count(legacy, en_text) == 5 && feed_count(ml, en_text) == 5,
              "EN text counts identically under default and multilingual presets");
        check(feed_count(ml, "actually HMM ACTUALLY Hmm ") == 1, "multilingual keeps EN entries case-sensitive (only 'Hmm' counts)");
        check(feed_count(ml, "Wait, wait, WAIT ") == 0, "multilingual adds no EN 'Wait' (v4.0 default parity)");
        check(feed_count(ml, "Hmm\xE2\x80\x99s ") == 1, "multilingual: smart apostrophe still terminates Hmm");
        check(feed_count(ml, "Actually… ") == 1, "multilingual: ellipsis terminates Actually");
        check(feed_count(ml, "Hmm—Actually ") == 2, "multilingual: em dash separates two EN interjections");
        check(feed_count(legacy, "Hmm\xC3\xA9 ") == 1 && feed_count(ml, "Hmm\xC3\xA9 ") == 0,
              "legacy splits at high-bit bytes; multilingual keeps 'Hmmé' one word (documented difference)");
        check(feed_count(ml, "Actually é ") == 1, "multilingual: accented word after a space does not affect Actually");
        // v4.0 rule kept: a word with no following delimiter (end of text) is never flushed, so it never counts.
        check(feed_count(legacy, "Hmm") == 0 && feed_count(ml, "Hmm") == 0 && feed_count(ml, "Dejame revisar") == 0,
              "unterminated final word is never flushed (v4.0 rule)");
        HesitationDampener hd_legacy(legacy);
        HesitationDampener hd_ml(ml);
        check(!hd_legacy.phrase_match_enabled(), "legacy preset does not enable UTF-8 mode");
        check(hd_ml.phrase_match_enabled(), "multilingual preset enables UTF-8 mode");
        // Muse-style 2-token split still works identically for ES words.
        HesitationDampener hd_muse(ml);
        hd_muse.observe_token(5, "Es", true);
        hd_muse.observe_token(6, "pera", true);
        check(hd_muse.count() == 0, "ES word not flushed mid-word");
        hd_muse.observe_token(11, ", ", true);
        check(hd_muse.count() == 1, "ES 2-token 'Es'+'pera'+',' counts as 1 hit");
    }

    // 13. Chunk-boundary invariance with UTF-8 sequences split across token pieces.
    {
        HesitationConfig cfg;
        cfg.close_at = 10;
        cfg.words = hesitation_preset_words("multilingual");
        const std::string text =
            "Hmm, Espera… un momento. D\xC3\x89jame revisar el valor. D\xc3\xa9jame verificar. "
            "En realidad, veamos de nuevo: a ver, 2+2=4. Actually the moment angular espera a que.";
        const int ref = feed_count(cfg, text);
        check(ref == 9, "reference count for the split test text is 9");
        for (size_t chunk : {size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{8}, size_t{13}, size_t{64}}) {
            const int got = feed_count(cfg, text, chunk);
            if (got != ref) std::fprintf(stderr, "       (chunk=%zu got %d want %d)\n", chunk, got, ref);
            check(got == ref, "fixed-size byte chunks (incl. split UTF-8) match the single-chunk count");
        }
        // Trip byte offset is identical for 1-byte chunks: the delimiter right after the 4th hit ("…revisar").
        HesitationConfig cfg4 = cfg;
        cfg4.close_at = 4;
        HesitationDampener hd(cfg4);
        size_t trip_at = std::string::npos;
        for (size_t i = 0; i < text.size(); ++i) {
            if (hd.observe_token(1, std::string_view(text.data() + i, 1), true)) { trip_at = i; break; }
        }
        const size_t want_at = text.find("revisar el") + 7;
        if (trip_at != want_at) std::fprintf(stderr, "       (trip_at=%zu want=%zu)\n", trip_at, want_at);
        check(trip_at == want_at, "1-byte chunks trip exactly at the delimiter after the 4th hit");
        check(hd.count() == 4 && hd.close_tripped(), "trip happens on the 4th hit with close_at=4");
    }

    // 14. Close-only mode (A4_close_only_10) with the multilingual preset: sentinel budget, clean </think> closing.
    {
        HesitationConfig cfg;   // dampen_at == 0: close-only, soft bias never applies
        cfg.close_at = 10;
        cfg.words = hesitation_preset_words("multilingual");
        cfg.bias_ids = {8023, 87148, 11223, 99123, 12345, 54321, 777, 778};
        HesitationDampener hd(cfg);
        check(!hd.dampening_active(true), "close-only: dampening never active even with bias ids resolved");
        auto tb = make_tb(ThinkingBudget::Phase::InThink);
        for (int i = 0; i < 9; ++i) hd.observe_and_apply(1, "Espera, ", tb);
        check(hd.count() == 9 && !hd.close_tripped() && !tb.must_force_close(), "9 ES interjections do not trip close_at=10");
        check(hd.observe_token(1, "A ver, ", true), "10th ES interjection trips");
        tb.trigger_spiral();
        check(tb.must_force_close(), "trigger_spiral arms the sentinel ThinkingBudget");
        check(tb.apply_step(1) == 198, "forced wrap-up emits the first budget-message token");
        int steps = 0;
        while (tb.must_force_close() && steps < 64) { (void)tb.apply_step(1); ++steps; }
        check(tb.phase() == ThinkingBudget::Phase::Closed && steps < 64, "sentinel budget closes cleanly with injected </think>");
        check(hd.bias_steps() == 0, "close-only never applies bias");
        hd.observe_and_apply(1, "Espera, Un momento, ", tb);
        check(hd.count() == 10, "Closed phase no longer counts");
        check(!hd.observe_token(1, "Espera, ", false), "outside <think> never trips");

        // The sentinel budget (1<<20) is not reached by a 4096-token generation on its own.
        auto tb2 = make_tb(ThinkingBudget::Phase::InThink);
        for (int i = 0; i < 8192; ++i) tb2.on_token(1);
        check(!tb2.must_force_close() && tb2.phase() == ThinkingBudget::Phase::InThink,
              "sentinel budget never force-closes by itself within max_seq tokens");

        // observe_spec_token: ES interjection split across spec tokens; </think> is checked before observing.
        HesitationDampener hs(cfg);
        auto phase = ThinkingBudget::Phase::BeforeThink;
        hs.observe_spec_token(151667, "<think>", phase, 151667, 151668, 151657, false, false);
        check(phase == ThinkingBudget::Phase::InThink, "spec: <think> opens InThink");
        for (int i = 0; i < 9; ++i) {
            hs.observe_spec_token(5, "Es", phase, 151667, 151668, 151657, false, false);
            hs.observe_spec_token(6, "pera", phase, 151667, 151668, 151657, false, false);
            const auto o = hs.observe_spec_token(11, ", ", phase, 151667, 151668, 151657, false, false);
            check(!o.stop_here && !o.trip_spiral, "spec: ES interjection below threshold does not stop");
        }
        hs.observe_spec_token(5, "Es", phase, 151667, 151668, 151657, false, false);
        hs.observe_spec_token(6, "pera", phase, 151667, 151668, 151657, false, false);
        const auto last = hs.observe_spec_token(11, ", ", phase, 151667, 151668, 151657, false, false);
        check(last.stop_here && last.trip_spiral && hs.close_tripped() && hs.count() == 10,
              "spec: 10th ES interjection stops inline and trips");

        HesitationDampener hc(cfg);
        auto p = ThinkingBudget::Phase::InThink;
        hc.observe_spec_token(1, "Espera, A ver, ", p, 151667, 151668, 151657, false, false);
        const auto oc = hc.observe_spec_token(151668, "</think>", p, 151667, 151668, 151657, false, false);
        check(!oc.stop_here && !oc.trip_spiral && hc.count() == 2 && p == ThinkingBudget::Phase::Closed,
              "spec: </think> closes before observe_token and never trips");
        check(!hc.close_tripped(), "spec: clean close leaves close_tripped false");

        // reset() clears partial word and UTF-8 decoder state.
        HesitationDampener hr(cfg);
        hr.observe_token(1, "D", true);
        hr.observe_token(1, "\xC3", true);
        hr.reset();
        hr.observe_token(1, "\xA9jame revisar ", true);
        check(hr.count() == 0, "reset clears partial UTF-8/word state (no stale prefix)");
        hr.observe_token(1, "Déjame revisar ", true);
        check(hr.count() == 1, "matcher works normally after reset");
    }

    // 15. v4.1 parse_hesitation_config: multilingual preset, Spanish CSVs, bias-ID resolution.
    {
        HesitationConfig defs, out;
        std::string err;
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_close_at":10,"hesitation_phrases":"multilingual"})"),
                                      defs, out, err), "multilingual preset accepted");
        check(out.words.size() == 10 && out.close_at == 10 && out.dampen_at == 0,
              "multilingual preset resolves 10 entries, close-only");
        check(HesitationDampener(out).phrase_match_enabled(), "parsed multilingual config enables phrase matching");
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":" multilingual "})"),
                                      defs, out, err) && out.words.size() == 10, "padded multilingual preset ok");
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_dampen_at":4,"hesitation_phrases":"Hmm,Espera.,Déjame revisar"})"),
                                      defs, out, err) && out.words.size() == 3, "Spanish CSV accepted");
        HesitationDampener hd_csv(out);
        check(hd_csv.phrase_match_enabled() && hd_csv.num_entries() == 3, "mixed CSV enables phrase matching with 3 entries");
        check(feed_count(out, "Hmm Espera. Dejame revisar ") == 3, "mixed CSV: exact + anchored + folded phrase all count");
        check(feed_count(out, "espera Hmm ") == 1, "mixed CSV: unanchored 'espera' does not count");
        const char* bad[] = {
            R"({"hesitation_close_at":4,"hesitation_phrases":"Hmm  Wait"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"a b c d e"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"123"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"Espera.."})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"Espera,"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q"})",
            R"({"hesitation_close_at":4,"hesitation_phrases":"abcdefghijklmnopqrstuvwxyz"})",
        };
        for (const char* b : bad) {
            err.clear();
            check(!parse_hesitation_config(parse_json_ok(b), defs, out, err) && !err.empty(), b);
        }
        check(parse_hesitation_config(parse_json_ok(R"({"hesitation_close_at":4,"hesitation_phrases":"a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p"})"),
                                      defs, out, err) && out.words.size() == 16, "16-entry CSV accepted at the cap");

        // Bias IDs: only single-token encodings of whole entries are biased; a multi-token phrase never biases its first token.
        FakeTokenizer tok;
        tok.table["Hmm"] = {8023};
        tok.table[" Hmm"] = {87148};
        tok.table["hmm"] = {11223};
        tok.table[" hmm"] = {99123};
        tok.table["Actually"] = {12345};
        tok.table[" Actually"] = {54321};
        tok.table["Espera,"] = {777};
        tok.table[" Espera,"] = {778};
        tok.table["A ver,"] = {1, 2, 3};
        tok.table[" A ver,"] = {1, 4, 5};
        tok.table["Un momento,"] = {9, 10};
        tok.table["Déjame revisar"] = {11, 12};
        tok.table[" Déjame revisar"] = {13, 14};
        const auto ids = resolve_hesitation_bias_ids(tok, hesitation_preset_words("multilingual"));
        check(ids.size() == 8 && std::is_sorted(ids.begin(), ids.end()), "multilingual bias ids: 6 EN + 2 Espera, sorted");
        for (int32_t id : ids) check(id != 1 && id != 9 && id != 11 && id != 13, "never biases the first token of a multi-token phrase");
    }

    std::printf("[hesitation_dampener_cpu] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
