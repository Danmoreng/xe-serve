// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Agentic Turbo jump-forward (W3) and the G1 census, CPU only. Build and run:
//   cmake --build build --target test_agentic_turbo_cpu && build/test_agentic_turbo_cpu
#include "../src/json_mini.hpp"
#include "../src/sampler.hpp"
#include "../src/structured_output.hpp"
#include "../src/structured_speculative.hpp"
#include "../src/thinking_budget.hpp"
#include "../src/tokenizer.hpp"
#include "../tools/g1_grammar_census.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace xe2;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

Tokenizer load_tokenizer(const std::string& json) {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-agentic-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << json;
    Tokenizer tok;
    CHECK(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    return tok;
}

bool same_state(const StructuredOutput::Checkpoint& a, const StructuredOutput::Checkpoint& b) {
    return a.thinking == b.thinking && a.thinking_start == b.thinking_start && a.current == b.current &&
           a.pending == b.pending && a.text == b.text;
}

// |A| as mask() computes it on an all-zeros row: the forced token, -1 when not forced, -2 when mask() throws.
int mask_forced(StructuredOutput& out, int vocab, const std::set<int>& eos) {
    std::vector<float> row((size_t)vocab, 0.0f);
    try {
        out.mask(row.data(), vocab, eos);
    } catch (const std::runtime_error&) {
        return -2;
    }
    int finite = 0, only = -1;
    for (int id = 0; id < vocab; ++id)
        if (std::isfinite(row[(size_t)id])) { ++finite; only = id; }
    return finite == 1 && !eos.contains(only) ? only : -1;
}

int probe_one(StructuredOutput& out, const std::set<int>& eos) {
    const auto run = out.probe_forced_run(1, eos);
    return run.empty() ? -1 : run[0];
}

StructuredConstraintSpec schema(const std::string& inner) { return g1::response_format(inner); }

// A deterministic stand-in for the target model: a row depends only on the position and the previous token, as
// a real model's logits depend only on the prefix. Tokens that contain '"' get a bonus so strings close.
void model_row(std::vector<float>& row, const Tokenizer& tok, int position, int previous, int eos_id) {
    g1::SplitMix64 rng{0x5EEDull * 1000003ull + (uint64_t)position * 7919ull + (uint64_t)(previous + 1)};
    for (size_t id = 0; id < row.size(); ++id) {
        row[id] = (float)(rng.next() % 6000) / 1000.0f - 3.0f;
        if (!tok.is_special_token((int)id) && tok.decode_token_raw((int)id, true).find('"') != std::string::npos)
            row[id] += 2.5f;
    }
    row[(size_t)eos_id] += 4.0f;
}

struct Stream {
    std::vector<int> tokens;
    std::vector<int> tail;  // 8 tokens drawn after the stream from one identical row: equal iff RNG states match
    int forced = 0;
};

enum class Path { Serial, JumpForward, JumpWithoutDraws };

// Generates `total` positions of back-to-back documents of `spec` and returns the emitted stream.
Stream generate(Path path, const SamplingParams& sp, const StructuredConstraintSpec& spec, const Tokenizer& tok,
                const std::shared_ptr<const StructuredVocabulary>& vocab, int eos_id, int total) {
    const std::set<int> eos{eos_id};
    Sampler sampler(sp, {});
    auto out = std::make_unique<StructuredOutput>(spec, tok, vocab, false);
    std::vector<float> row(tok.vocab_size());
    Stream stream;
    while ((int)stream.tokens.size() < total) {
        const int remaining = total - (int)stream.tokens.size();
        if (path != Path::Serial) {
            std::vector<int> run;
            if (path == Path::JumpForward) {
                run = take_forced_run(sampler, sp, *out, eos, remaining);
            } else {
                run = out->probe_forced_run(remaining, eos);
                out->commit_forced_run(run, eos);
            }
            stream.forced += (int)run.size();
            stream.tokens.insert(stream.tokens.end(), run.begin(), run.end());
            if (!run.empty()) continue;
        }
        const int position = (int)stream.tokens.size();
        model_row(row, tok, position, position ? stream.tokens.back() : -1, eos_id);
        const int token = sample_structured_target(sampler, row.data(), (int)row.size(), sp, out.get(), eos);
        stream.tokens.push_back(token);
        if (token == eos_id) out = std::make_unique<StructuredOutput>(spec, tok, vocab, false);
    }
    SamplingParams tail = sp;
    tail.temperature = 1.0f;
    tail.top_p = 1.0f;
    tail.top_k = 0;
    std::vector<float> flat(tok.vocab_size(), 0.0f);
    for (int i = 0; i < 8; ++i) stream.tail.push_back(sampler.sample_one(flat.data(), (int)flat.size(), tail));
    return stream;
}

} // namespace

int main() {
    const Tokenizer tok = load_tokenizer(g1::synthetic_tokenizer_json());
    const auto vocab = build_structured_vocabulary(tok);
    const int eos_id = tok.token_to_id("<|im_end|>");
    const int think_id = tok.token_to_id("<think>"), end_id = tok.token_to_id("</think>");
    CHECK(eos_id >= 0 && think_id >= 0 && end_id >= 0);
    const std::set<int> eos{eos_id};
    const int V = (int)tok.vocab_size();

    // 1. |A| == 1 from probe_forced_run equals a full-vocabulary mask() scan at every position of every document.
    {
        g1::CensusConfig cfg;
        for (const auto& s : g1::kToolSchemas) cfg.schemas.push_back(&s);
        const auto census = g1::run_census(cfg, tok, eos);
        CHECK(census.instances >= 100);
        CHECK(census.mismatches == 0);
        CHECK(census.run_mismatches == 0);
        CHECK(census.all.forced > 0 && census.all.span > 0);  // forced runs longer than one token exist
        // The receipt is deterministic.
        CHECK(g1::census_json(census, cfg, tok.vocab_size(), 1) ==
              g1::census_json(g1::run_census(cfg, tok, eos), cfg, tok.vocab_size(), 1));
    }

    // 2. probe_forced_run leaves the committed state unchanged; commit_forced_run equals token-by-token accept and
    //    fails closed (state untouched) on a token that is not forced. A speculative detour does not change it (H1).
    {
        const auto& weather = g1::kToolSchemas[0];
        const auto spec = g1::response_format(g1::schema_for(weather, g1::Envelope::HermesJson));
        g1::SplitMix64 rng{0xC0FFEE};
        int long_runs = 0;
        for (int k = 0; k < 20; ++k) {
            const auto doc = g1::envelope_for(weather, g1::Envelope::HermesJson,
                                              g1::synth(JsonParser::parse(weather.parameters), "", rng));
            const auto ids = tok.encode(g1::render(doc, g1::kForms[(size_t)k % 3]), false, false);
            StructuredOutput out(spec, tok, vocab, false);
            std::vector<int> prefix;
            for (const int id : ids) {
                const auto before = out.save_state();
                const auto run = out.probe_forced_run(64, eos);
                CHECK(same_state(before, out.save_state()));
                CHECK(run == out.probe_forced_run(64, eos));
                out.accept(id);  // speculative detour, then back
                out.restore_state(before);
                CHECK(run == out.probe_forced_run(64, eos));
                if (run.size() >= 2) {
                    ++long_runs;
                    // Checkpoints belong to the object that saved them: rebuild the prefix in fresh objects.
                    StructuredOutput stepwise(spec, tok, vocab, false), jumped(spec, tok, vocab, false);
                    for (const int t : prefix) {
                        stepwise.accept(t);
                        jumped.accept(t);
                    }
                    for (const int t : run) stepwise.accept(t);
                    jumped.commit_forced_run(run, eos);
                    const auto a = stepwise.save_state(), b = jumped.save_state();
                    CHECK(a.text == b.text && a.pending == b.pending && a.thinking == b.thinking);
                    CHECK(stepwise.probe_forced_run(64, eos) == jumped.probe_forced_run(64, eos));
                    auto wrong = run;
                    wrong.back() = wrong.back() == 0 ? 1 : 0;
                    bool threw = false;
                    try { out.commit_forced_run(wrong, eos); } catch (const std::logic_error&) { threw = true; }
                    CHECK(threw && same_state(before, out.save_state()));
                }
                out.accept(id);
                prefix.push_back(id);
            }
        }
        CHECK(long_runs > 0);
    }

    // 3. RNG stream: jump-forward emits the same 64-token stream as serial decode for a fixed seed and leaves the
    //    sampler in the same state; skipping the forced-row draws diverges (the check has teeth).
    {
        // The weather tool's Hermes envelope with a closed "arguments" object. The stand-in model emits random
        // keys, and a repeated key in an open object leaves a document that cannot be finished: duplicate keys
        // are only rejected at the closing brace. With unbounded whitespace that showed up as endless padding
        // (inside this 64-token window nothing noticed); with bounded whitespace (#297) mask() throws.
        const auto spec = schema(
            R"({"type":"object","properties":{"arguments":{"type":"object","properties":{"city":{"type":"string"},)"
            R"("unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"],"additionalProperties":false},)"
            R"("name":{"const":"get_weather"}},"required":["arguments","name"],"additionalProperties":false})");
        SamplingParams sampled;
        sampled.temperature = 0.8f;
        sampled.top_p = 0.95f;
        sampled.seed = 1234;
        SamplingParams penalised = sampled;
        penalised.repetition_penalty = 1.3f;
        penalised.frequency_penalty = 0.4f;
        SamplingParams greedy;
        for (const SamplingParams& sp : {sampled, penalised, greedy}) {
            const Stream serial = generate(Path::Serial, sp, spec, tok, vocab, eos_id, 64);
            const Stream jumped = generate(Path::JumpForward, sp, spec, tok, vocab, eos_id, 64);
            CHECK(serial.tokens.size() == 64);
            CHECK(jumped.forced > 0);
            CHECK(serial.tokens == jumped.tokens);
            CHECK(serial.tail == jumped.tail);
            if (sp.temperature > 0.0f) {
                const Stream drifted = generate(Path::JumpWithoutDraws, sp, spec, tok, vocab, eos_id, 64);
                CHECK(drifted.forced > 0);
                CHECK(serial.tokens != drifted.tokens || serial.tail != drifted.tail);
            }
        }
    }

    // A small vocabulary without whitespace tokens, so the document {"a":null} is forced from its first byte.
    const Tokenizer tiny = load_tokenizer(R"({
      "model":{"type":"BPE","vocab":{"{":0,"}":1,"\"a\"":2,":":3,"null":4,",":5,"\"b\"":6},"merges":[]},
      "added_tokens":[{"id":7,"content":"<eos>","special":true},{"id":8,"content":"<think>","special":true},
        {"id":9,"content":"</think>","special":true}]
    })");
    const auto tiny_vocab = build_structured_vocabulary(tiny);
    const int TV = (int)tiny.vocab_size();
    const std::set<int> tiny_eos{7};
    const auto only_a = schema(R"({"type":"object","properties":{"a":{"type":"null"}},"required":["a"],)"
                               R"("additionalProperties":false})");
    const std::vector<int> doc_a{0, 2, 3, 4, 1};

    // 4. Thinking boundary: no forced token while reasoning is open or can still open; the whole document is one
    //    forced run once </think> is accepted. A budget still counting reasoning tokens also blocks it.
    {
        StructuredOutput opening(only_a, tiny, tiny_vocab, false, "</think>", 8);
        CHECK(!opening.can_jump_forward(false));
        CHECK(mask_forced(opening, TV, tiny_eos) == -1 && probe_one(opening, tiny_eos) == -1);  // { and <think>
        bool threw = false;
        try { opening.commit_forced_run(std::vector<int>{0}, tiny_eos); } catch (const std::logic_error&) { threw = true; }
        CHECK(threw && !opening.can_jump_forward(false));
        opening.accept(8);
        StructuredOutput open(only_a, tiny, tiny_vocab, true);
        for (StructuredOutput* out : {&opening, &open}) {
            for (const int reasoning : {2, 3, 0, 1}) {
                CHECK(!out->can_jump_forward(false));
                CHECK(out->probe_forced_run(64, tiny_eos).empty());
                out->accept(reasoning);
            }
            out->accept(9);
            CHECK(out->can_jump_forward(false));
            CHECK(out->probe_forced_run(64, tiny_eos) == doc_a);
            out->commit_forced_run(doc_a, tiny_eos);
            CHECK(out->complete() && out->probe_forced_run(64, tiny_eos).empty());
        }
        StructuredOutput plain(only_a, tiny, tiny_vocab, false);
        ThinkingBudget budget(16, true, 8, 9);
        Sampler sampler(7);
        CHECK(take_forced_run(sampler, SamplingParams{}, plain, tiny_eos, 64, &budget).empty());
        budget.on_token(9);
        CHECK(take_forced_run(sampler, SamplingParams{}, plain, tiny_eos, 64, &budget) == doc_a);
    }

    // 5. Logprobs: forced rows would skip their target logits, so jump-forward is off and the sampler refuses.
    {
        StructuredOutput out(only_a, tiny, tiny_vocab, false);
        SamplingParams logprobs;
        logprobs.logprob_top = 0;
        CHECK(out.can_jump_forward(false) && !out.can_jump_forward(true));
        Sampler sampler(7);
        const auto before = out.save_state();
        CHECK(take_forced_run(sampler, logprobs, out, tiny_eos, 64).empty());
        CHECK(same_state(before, out.save_state()));
        bool threw = false;
        try { sampler.advance_forced_draws(doc_a, logprobs); } catch (const std::logic_error&) { threw = true; }
        CHECK(threw);
    }

    // 6. Token-healing edge cases (§7.4).
    {
        // EOS exclusion: a complete document allows EOS, so nothing is forced; a sole candidate that is an EOS id
        // is not forced either (mask() blocks it).
        StructuredOutput done(only_a, tiny, tiny_vocab, false);
        for (const int t : doc_a) done.accept(t);
        CHECK(mask_forced(done, TV, tiny_eos) == -1 && probe_one(done, tiny_eos) == -1);
        StructuredOutput before_close(only_a, tiny, tiny_vocab, false);
        for (const int t : {0, 2, 3, 4}) before_close.accept(t);
        CHECK(probe_one(before_close, tiny_eos) == 1);
        CHECK(mask_forced(before_close, TV, {7, 1}) == -2 && probe_one(before_close, {7, 1}) == -1);

        // Schema checks on the current text:
        // (a) Open-object duplicate key rejection (#421): in the same key-start DFA state after ',',
        //     {"a":null, blocks "a" at key-close time (forcing "b"), while {"b":null, forces "a".
        const auto nulls = schema(R"({"type":"object","additionalProperties":{"type":"null"}})");
        StructuredOutput dup(nulls, tiny, tiny_vocab, false);
        for (const int t : {0, 2, 3, 4}) dup.accept(t);
        CHECK(mask_forced(dup, TV, tiny_eos) == -1 && probe_one(dup, tiny_eos) == -1);
        dup.accept(5);
        CHECK(mask_forced(dup, TV, tiny_eos) == 6 && probe_one(dup, tiny_eos) == 6);
        bool dup_threw = false;
        try { dup.accept(2); } catch (const std::runtime_error&) { dup_threw = true; }
        CHECK(dup_threw);
        StructuredOutput swap(nulls, tiny, tiny_vocab, false);
        for (const int t : {0, 6, 3, 4, 5}) swap.accept(t);
        CHECK(mask_forced(swap, TV, tiny_eos) == 2 && probe_one(swap, tiny_eos) == 2);
        StructuredOutput other(nulls, tiny, tiny_vocab, false);
        for (const int t : {0, 2, 3, 4, 5, 6, 3, 4}) other.accept(t);
        CHECK(mask_forced(other, TV, tiny_eos) == -1 && probe_one(other, tiny_eos) == -1);

        // (b) Whole-document schema check at '}' (status 2): under oneOf, '}' closes {"a":null} and {"b":null}
        //     (matching 1 branch) but not {"a":null,"b":null} (matching both branches), so ',' becomes forced.
        //     The per-state summary must not cache that verdict.
        const auto one_of = schema(
            R"({"oneOf":[{"type":"object","required":["a"],"additionalProperties":{"type":"null"}},)"
            R"({"type":"object","required":["b"],"additionalProperties":{"type":"null"}}]})");
        StructuredOutput one_ok(one_of, tiny, tiny_vocab, false);
        for (const int t : {0, 2, 3, 4}) one_ok.accept(t);
        CHECK(mask_forced(one_ok, TV, tiny_eos) == -1 && probe_one(one_ok, tiny_eos) == -1);
        for (const int t : {5, 6, 3, 4}) one_ok.accept(t);
        CHECK(mask_forced(one_ok, TV, tiny_eos) == 5 && probe_one(one_ok, tiny_eos) == 5);
        StructuredOutput one_other(one_of, tiny, tiny_vocab, false);
        for (const int t : {0, 6, 3, 4}) one_other.accept(t);
        CHECK(mask_forced(one_other, TV, tiny_eos) == -1 && probe_one(one_other, tiny_eos) == -1);

        // Escapes, 2/3/4-byte UTF-8 and partial keys, on the synthetic BPE vocabulary: every position agrees
        // with mask(), and forced runs follow the document's own tokens.
        std::vector<float> row((size_t)V);
        const std::string literal = "Z\xC3\xBCrich \\\"q\\\" \\\\ \xE6\x9D\xB1 \xF0\x9F\x8F\xA8 \\u00e9 \\t";
        // The grammar admits a const only in its canonical json_stringify form (\u00e9 becomes raw UTF-8).
        const std::string canonical = json_stringify(JsonParser::parse("\"" + literal + "\""));
        for (const auto& [inner, text] : std::vector<std::pair<std::string, std::string>>{
                 {"{\"const\":\"" + literal + "\"}", canonical},
                 {"{\"enum\":[\"celsius\",\"fahrenheit\",\"cel\"]}", "\"celsius\""},
                 {g1::kToolSchemas[0].parameters, "{\"city\":\"S\xC3\xA3o \\\"Paulo\\\"\",\"unit\":\"fahrenheit\"}"},
                 {g1::kToolSchemas[3].parameters,
                  "{\n  \"breakfast\": true,\n  \"guests\": [],\n  \"hotel\": \"\xE5\xB1\xB1\",\n  \"max_price\": 1.5,\n"
                  "  \"nights\": 3,\n  \"promo_code\": \"\"\n}"}}) {
            const auto r = g1::replay(schema(inner), tok, vocab, tok.encode(text, false, false), eos, row);
            CHECK(r.mismatches == 0 && r.run_mismatches == 0);
        }
        // Jumping over every forced run and accepting the document's tokens elsewhere rebuilds it exactly.
        const auto spec = schema("{\"const\":\"" + literal + "\"}");
        const auto ids = tok.encode(canonical, false, false);
        StructuredOutput walk(spec, tok, vocab, false);
        int jumped = 0;
        for (size_t i = 0; i < ids.size();) {
            const auto run = walk.probe_forced_run(64, eos);
            CHECK(std::equal(run.begin(), run.end(), ids.begin() + (std::ptrdiff_t)i));
            walk.commit_forced_run(run, eos);
            jumped += (int)run.size();
            i += run.size();
            if (i < ids.size()) walk.accept(ids[i++]);
        }
        CHECK(jumped > 0 && walk.complete());
    }

    std::puts("test_agentic_turbo_cpu: PASS");
    return 0;
}
