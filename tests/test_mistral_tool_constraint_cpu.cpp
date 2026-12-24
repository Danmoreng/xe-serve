// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "glm5_spec.hpp"
#include "json_mini.hpp"
#include "mistral_tool_constraint.hpp"
#include "nemochonk_slot_rows.hpp"
#include "sampler.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using xe2::MistralToolConstraint;

// A byte-complete Tekken vocabulary with two merged punctuation tokens.
constexpr int byte_base = 8;
constexpr int close_and_comma = byte_base + 256;
constexpr int misplaced_path = byte_base + 257;

void load_fixture(Tokenizer& tok) {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-mistral-tools-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream out(dir / "tekken.json");
    out << R"({"config":{"version":"v15","default_num_special_tokens":8,"default_vocab_size":266},
               "special_tokens":[{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"},
                {"rank":3,"token_str":"[TOOL_CALLS]"},{"rank":4,"token_str":"[ARGS]"},
                {"rank":5,"token_str":"[THINK]"},{"rank":6,"token_str":"[/THINK]"}],"vocab":[)";
    constexpr char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int b = 0; b < 256; ++b) {
        out << R"({"rank":)" << b << R"(,"token_bytes":")" << digits[b >> 2] << digits[(b & 3) << 4] << "==\"},";
    }
    out << R"({"rank":256,"token_bytes":"fV0s"},{"rank":257,"token_bytes":"IiwicGF0aCI="}]})";
    out.close();
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    assert(tok.decode_token_raw(close_and_comma) == "}],");
    assert(tok.decode_token_raw(misplaced_path) == R"(","path")");
}

} // namespace

int main() {
    constexpr auto flag = "XE_NC_TOOL_GRAMMAR";
    unsetenv(flag);
    assert(xe2::mistral_tool_grammar_enabled());
    setenv(flag, "0", 1);
    assert(!xe2::mistral_tool_grammar_enabled());
    setenv(flag, "1", 1);
    assert(xe2::mistral_tool_grammar_enabled());
    unsetenv(flag);

    Tokenizer tok;
    load_fixture(tok);
    const auto vocab = xe2::build_structured_vocabulary(tok);
    const auto tools = JsonParser::parse(R"([
      {"type":"function","function":{"name":"edit","parameters":{
        "type":"object","additionalProperties":false,"required":["path","edits"],"properties":{
          "path":{"type":"string"},"edits":{"type":"array","items":{
            "type":"object","additionalProperties":false,"required":["oldText","newText"],
            "properties":{"oldText":{"type":"string"},"newText":{"type":"string"}}}}}}}},
      {"type":"function","function":{"name":"editor","parameters":{
        "type":"object","required":["text"],"properties":{"text":{"type":"string","pattern":"\\S"}}}}},
      {"type":"function","function":{"name":"fallback","parameters":{
        "type":"object","allOf":[{"properties":{"text":{"type":"string"}}}]}}},
      {"type":"function","function":{"name":"read","parameters":{
        "type":"object","additionalProperties":false,"required":["path"],"properties":{
          "path":{"type":"string"},"limit":{"type":"integer"},"offset":{"type":"integer"}}}}},
      {"type":"function","function":{"name":"map","parameters":{
        "type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}}}
    ])");
    const int open = tok.token_to_id("[TOOL_CALLS]");
    const int args = tok.token_to_id("[ARGS]");
    const int end = tok.token_to_id("</s>");
    const std::set<int> eos{end};
    std::vector<float> logits(tok.vocab_size());
    auto allowed = [&](MistralToolConstraint& c, int id) {
        std::fill(logits.begin(), logits.end(), 0.0f);
        logits.at(id) = 100.0f; // Even the highest-scoring token must obey the constraint.
        auto compact = logits;
        std::vector<int> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0);
        const int n = c.filter_candidates(compact.data(), ids.data(), (int)ids.size(), (int)logits.size(), eos);
        c.mask(logits.data(), (int)logits.size(), eos);
        int kept = 0;
        for (int i = 0; i < (int)logits.size(); ++i) {
            if (!std::isfinite(logits[i])) continue;
            assert(kept < n && ids[kept] == i && compact[kept] == logits[i]);
            ++kept;
        }
        assert(kept == n);
        return std::isfinite(logits.at(id));
    };
    auto feed = [&](MistralToolConstraint& c, const std::string& text, bool controls = false) {
        for (int id : tok.encode(text, false, controls)) {
            assert(allowed(c, id));
            if (c.active()) assert(!allowed(c, end));
            c.accept(id);
        }
    };

    ChatTemplateOptions opt;
    opt.tool_choice_mode = "auto";
    MistralToolConstraint c(tok, vocab, tools, opt);
    assert(c.opener() == open && !c.active());
    feed(c, "Literal [TOOL_CALLS]edit[ARGS]{}");
    assert(!c.active() && allowed(c, end));
    feed(c, "[THINK]plan[TOOL_CALLS]", true);
    assert(c.active() && !allowed(c, args) && !allowed(c, byte_base + 'z'));
    feed(c, "edit");
    assert(allowed(c, args) && allowed(c, byte_base + 'o')); // Shared prefix with "editor".
    feed(c, "[ARGS]", true);
    assert(!allowed(c, open) && !allowed(c, byte_base + '['));
    feed(c, R"({"edits":[{"newText":"[TOOL_CALLS]\n","oldText":"x)");
    assert(!allowed(c, misplaced_path)); // A token that closes the string and adds a field.
    feed(c, "\"");
    assert(!allowed(c, byte_base + ',') && allowed(c, close_and_comma));
    {
        // The rejected peak can uncover an omitted legal continuation. Certification
        // must be repeated after masking, using the original upper bound on the tail.
        struct Row { float val[2]; int idx[2]; int count; float tail_bound; };
        const int wrong = byte_base + ',';
        Row row{{50.f, 1.f}, {wrong, close_and_comma}, 2, 0.f};
        assert(xe2::nc_row_certified(row, 0.005f, 1.f));
        row.count = c.filter_candidates(row.val, row.idx, row.count, (int)logits.size(), eos);
        assert(row.count == 1 && row.idx[0] == close_and_comma);
        assert(!xe2::nc_row_certified(row, 0.005f, 1.f));
        row.tail_bound = -10.f;
        assert(xe2::nc_row_certified(row, 0.005f, 1.f));

        xe2::SamplingParams sp;
        sp.temperature = 1.f;
        sp.min_p = 0.005f;
        const float q = 1.f;
        for (bool full : {false, true}) {
            xe2::Sampler sampler(1337);
            int replacement = -1;
            std::fill(logits.begin(), logits.end(), -100.f);
            logits[wrong] = 50.f;
            logits[close_and_comma] = 1.f;
            c.mask(logits.data(), (int)logits.size(), eos);
            const bool ok = full
                ? sampler.verify_draft_token_dist(logits.data(), (int)logits.size(), wrong, &wrong, &q, 1, sp, replacement)
                : sampler.verify_draft_token_dist_topk(row.val, row.idx, row.count, wrong, &wrong, &q, 1, sp, replacement);
            assert(!ok && replacement == close_and_comma);
        }
    }
    feed(c, "}]");
    assert(!allowed(c, end) && !allowed(c, byte_base + '}')); // Missing root path.
    feed(c, R"(,"path":"a"})");
    assert(!c.active() && allowed(c, end) && allowed(c, open));

    // Reversing the usual field order is legal, including in a nested object.
    feed(c, "[TOOL_CALLS]edit[ARGS]", true);
    feed(c, R"({"path":"p","edits":[{"oldText":"x","newText":"y"}]})");
    feed(c, "[TOOL_CALLS]read[ARGS]", true);
    feed(c, R"({"path":"p",")");
    assert(!allowed(c, byte_base + 'p')); // No duplicate path.
    feed(c, R"(limit":)");
    assert(!allowed(c, byte_base + '"'));
    feed(c, "2}"); // Optional offset omitted.
    assert(!c.active());

    // Unsupported string refinements do not discard the known fields and their types.
    feed(c, "[TOOL_CALLS]editor[ARGS]", true);
    feed(c, "{");
    assert(!allowed(c, byte_base + '}'));
    feed(c, R"("text":)");
    assert(!allowed(c, byte_base + '1'));
    feed(c, R"("ok"})");
    // Omitted additionalProperties is open at every level. An extra nested
    // path is legal but does not satisfy the required path on the outer object.
    auto open_tools = tools;
    auto& edit = open_tools.arr[0].obj.at("function").obj.at("parameters");
    edit.obj.erase("additionalProperties");
    edit.obj.at("properties").obj.at("edits").obj.at("items").obj.erase("additionalProperties");
    MistralToolConstraint extra(tok, vocab, open_tools, opt);
    feed(extra, "[TOOL_CALLS]edit[ARGS]", true);
    feed(extra, R"({"edits":[{"newText":"y","oldText":"x)");
    assert(allowed(extra, misplaced_path));
    extra.accept(misplaced_path);
    feed(extra, R"(:"inner"}])");
    assert(!allowed(extra, end) && !allowed(extra, byte_base + '}'));
    feed(extra, R"(,"path":"outer","other":1})");
    assert(!extra.active() && allowed(extra, end));

    // An unsupported composition degrades only that function to JSON-object mode.
    feed(c, "[TOOL_CALLS]fallback[ARGS]", true);
    assert(c.active() && !allowed(c, byte_base + '['));
    feed(c, R"({"other":1})");
    assert(!c.active());
    feed(c, "[TOOL_CALLS]map[ARGS]", true);
    feed(c, R"({"a":"value","other":1})"); // Explicitly open schemas stay open.
    assert(!c.active());

    // A verified opener can be draft 1 or 2, the replacement for a rejected draft,
    // or the bonus. End the spec loop with just the opener waiting to be forwarded.
    for (bool greedy : {false, true}) for (int at : {0, 1, 2}) for (bool replace : {false, true}) {
        const int word = byte_base + 'w';
        const std::vector<int> prompt{1, word};
        std::vector<int> gen{word};
        struct Mock {
            std::vector<int> kv;
            int vocab, word, open, at;
            bool replace;
            int mtp_propose(const std::vector<int32_t>&, int, int k, std::vector<int32_t>& drafts) {
                assert(k == 2);
                drafts.assign(k, word);
                if (!replace && at < k) drafts[at] = open;
                return k;
            }
            int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* rows, bool all) {
                assert(pos == (int)kv.size() && all && rows && tokens.size() == 3);
                kv.insert(kv.end(), tokens.begin(), tokens.end());
                rows->assign(tokens.size() * vocab, 0.0f);
                for (int i = 0; i < (int)tokens.size(); ++i)
                    (*rows)[i * vocab + (i == at ? open : word)] = 1.0f;
                return word;
            }
            void rollback(int keep) { kv.resize(keep); }
        } mock{prompt, (int)logits.size(), word, open, at, replace};
        xe2::Glm5SpecConfig cfg;
        cfg.plan.mode = xe2::Glm5SoloMode::Off;
        cfg.plan.mtp_k = 2;
        cfg.max_tokens = 20;
        cfg.max_seq = 64;
        cfg.vocab = mock.vocab;
        cfg.greedy = greedy;
        std::set<int> stops{end, c.opener()};
        cfg.eos = &stops;
        bool stop = false;
        int draws = 0;
        auto pick = [&](const float* row) {
            ++draws;
            return (int)(std::max_element(row, row + cfg.vocab) - row);
        };
        auto emit = [&](int id, bool& done) { c.accept(id); done = c.active(); };
        xe2::glm5_spec_decode(mock, mock, pick, emit, cfg, prompt, gen, stop, word);
        assert(stop && c.active() && gen.back() == open && (int)gen.size() == at + 2);
        assert(draws == (greedy ? 0 : at + 1));
        auto committed = prompt;
        committed.insert(committed.end(), gen.begin(), gen.end() - 1);
        assert(mock.kv == committed && !allowed(c, word));
        feed(c, "read[ARGS]", true);
        feed(c, R"({"path":"p"})");
        assert(!c.active());
    }

    opt.tool_choice_mode = "required";
    MistralToolConstraint required(tok, vocab, tools, opt);
    assert(required.active() && !allowed(required, open) && !allowed(required, args));
    feed(required, "edit[ARGS]{", true);
    assert(!allowed(required, byte_base + '}'));

    opt.tool_choice_mode = "function";
    opt.tool_choice_name = "edit";
    MistralToolConstraint named(tok, vocab, tools, opt);
    assert(named.active() && !allowed(named, args));
    feed(named, R"({"edits":[{"newText":"x","oldText":"y")");
    assert(allowed(named, close_and_comma));
    named.accept(close_and_comma);
    feed(named, R"("path":"b"})");
    assert(!named.active() && allowed(named, end));

    // A named choice without a matching declaration cannot start unconstrained.
    opt.tool_choice_name = "missing";
    bool rejected = false;
    try {
        MistralToolConstraint unknown(tok, vocab, tools, opt);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    std::puts("Mistral v15 tool constraint tests passed");
}
