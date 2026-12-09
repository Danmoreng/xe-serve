// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Parity of grammar-constrained speculative verify with serial structured decode (CPU only).
//
// The "target model" is a pure function of the token history, so verify row i of a speculative step holds exactly
// the logits serial decode sees at that position. Any difference in the output stream is a host-side bug.

#include "../src/json_mini.hpp"
#include "../src/structured_speculative.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using namespace xe2;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

struct Vocab {
    Tokenizer tok;
    std::shared_ptr<const StructuredVocabulary> structured;
    std::map<std::string, int> ids;
    std::vector<std::string> text;
    std::set<int> eos;
    int size = 0;

    int id(const std::string& s) const { return ids.at(s); }

    void load() {
        for (char c = 0x20; c < 0x7f; ++c) text.emplace_back(1, c);
        for (const char* s : {"\n", "{\"", "\":", "\",", "true", "false", "null", "name", "mode", "tags", "meta",
                              "count", "ratio", "ok", "none", "fast", "safe", "},", "]}", "}}", "garbage"})
            text.emplace_back(s);
        const int regular = (int)text.size();
        for (const char* s : {"<eos>", "<think>", "</think>"}) text.emplace_back(s);
        size = (int)text.size();

        std::string json = R"({"model":{"type":"BPE","merges":[],"vocab":{)";
        for (int i = 0; i < regular; ++i) json += (i ? "," : "") + json_escape(text[i]) + ":" + std::to_string(i);
        json += R"(}},"added_tokens":[)";
        for (int i = regular; i < size; ++i)
            json += std::string(i > regular ? "," : "") + "{\"id\":" + std::to_string(i) +
                    ",\"content\":" + json_escape(text[i]) + ",\"special\":true}";
        json += "]}";

        const auto dir = std::filesystem::temp_directory_path() / ("xe-structured-spec-" + std::to_string(getpid()));
        std::filesystem::create_directory(dir);
        std::ofstream(dir / "tokenizer.json") << json;
        CHECK(tok.load(dir.string()));
        std::filesystem::remove_all(dir);
        for (int i = 0; i < size; ++i) {
            ids[text[i]] = i;
            CHECK(tok.decode_token_raw(i, false) == text[i]);
        }
        structured = build_structured_vocabulary(tok);
        eos = {id("<eos>")};
    }
};

StructuredConstraintSpec json_object() {
    return parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
}

StructuredConstraintSpec strict_schema() {
    return parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_schema","json_schema":{
        "name":"case","strict":true,"schema":{
          "type":"object","properties":{
            "mode":{"enum":["fast","safe"]},
            "name":{"type":"string"},
            "tags":{"type":"array","items":{"type":"string"}},
            "meta":{"type":"object","properties":{
                "count":{"type":"integer"},"ratio":{"type":"number"},"ok":{"type":"boolean"},"none":{"type":"null"}
              },"required":["count","ratio","ok","none"],"additionalProperties":false}
          },"required":["mode","name","tags","meta"],"additionalProperties":false}}}})"));
}

std::vector<float> target_logits(const Vocab& v, const std::vector<int>& history, uint64_t seed) {
    uint64_t h = 1469598103934665603ULL ^ seed;
    for (int t : history) h = (h ^ (uint64_t)(uint32_t)t) * 1099511628211ULL;
    std::mt19937_64 gen(h);
    std::vector<float> row((size_t)v.size);
    for (float& x : row) x = (float)(gen() % 8000) / 1000.0f;
    // Bias toward closing the document and away from whitespace, so most documents finish.
    for (const char* s : {"\"", "}", "]"}) row[(size_t)v.id(s)] += 4.0f;
    row[(size_t)v.id("<eos>")] += 6.0f;
    row[(size_t)v.id("</think>")] += 3.0f;
    for (const char* s : {" ", "\n"}) row[(size_t)v.id(s)] -= 6.0f;
    return row;
}

struct Case {
    StructuredConstraintSpec spec;
    SamplingParams sp;
    uint64_t model_seed = 0;
    bool thinking = false;
    int budget = -1;
    int max_tokens = 160;
};

struct Run {
    std::vector<int> out;
    bool complete = false;
};

struct Request {
    StructuredOutput structured;
    Sampler sampler;
    ThinkingBudget budget;
    Request(const Vocab& v, const Case& c)
        : structured(c.spec, v.tok, v.structured, c.thinking),
          sampler(c.sp, {v.id("{"), v.id("a")}),
          budget(c.thinking ? c.budget : -1, c.thinking, v.id("<think>"), v.id("</think>")) {}
};

// Mirrors the serial decode step of run_qwen4_session.
Run serial(const Vocab& v, const Case& c) {
    Request r(v, c);
    Run run;
    while ((int)run.out.size() < c.max_tokens) {
        auto row = target_logits(v, run.out, c.model_seed);
        int token;
        if (r.budget.must_force_close()) {
            token = r.budget.apply_step(-1);
            r.structured.accept(token);
        } else {
            token = sample_structured_target(r.sampler, row.data(), v.size, c.sp, &r.structured, v.eos);
            r.budget.on_token(token);
        }
        run.out.push_back(token);
        if (v.eos.contains(token)) break;
    }
    run.complete = r.structured.complete();
    return run;
}

enum class Draft { Oracle, Noisy, Random, Invalid };

struct Totals {
    long compared = 0, steps = 0, accepted = 0, full = 0, partial = 0, eos = 0, completed = 0, forced = 0;
};

Run speculative(const Vocab& v, const Case& c, int K, Draft kind, const std::vector<int>& reference, Totals& totals) {
    Request r(v, c);
    Run run;
    std::mt19937 noise((unsigned)(c.model_seed * 31 + (uint64_t)K));
    while ((int)run.out.size() < c.max_tokens) {
        const int k = std::min(K, c.max_tokens - (int)run.out.size() - 1);
        std::vector<int> drafts((size_t)k);
        for (int i = 0; i < k; ++i) {
            const size_t p = run.out.size() + (size_t)i;
            const int truth = p < reference.size() ? reference[p] : v.id("<eos>");
            const int random = (int)(noise() % (unsigned)v.size);
            drafts[(size_t)i] = kind == Draft::Oracle  ? truth
                              : kind == Draft::Noisy   ? (noise() % 4 ? truth : random)
                              : kind == Draft::Random  ? random
                                                       : v.id("garbage");
        }
        std::vector<float> rows;
        auto history = run.out;
        for (int i = 0; i <= k; ++i) {
            const auto row = target_logits(v, history, c.model_seed);
            rows.insert(rows.end(), row.begin(), row.end());
            if (i < k) history.push_back(drafts[(size_t)i]);
        }
        const bool forced_before = r.budget.forced();
        const auto verdict = verify_structured_draft_tokens(r.sampler, rows.data(), v.size, drafts.data(), k, c.sp,
                                                            r.structured, v.eos, &r.budget);
        CHECK(verdict.accepted >= 0 && verdict.accepted <= k);
        run.out.insert(run.out.end(), drafts.begin(), drafts.begin() + verdict.accepted);
        run.out.push_back(verdict.bonus);
        ++totals.steps;
        totals.accepted += verdict.accepted;
        if (k > 0) ++(verdict.accepted == k ? totals.full : totals.partial);
        totals.forced += !forced_before && r.budget.forced();
        if (v.eos.contains(verdict.bonus)) { ++totals.eos; break; }
    }
    run.complete = r.structured.complete();
    return run;
}

void test_parity_matrix(const Vocab& v) {
    SamplingParams greedy;
    SamplingParams sampled;
    sampled.temperature = 0.7f;
    sampled.top_p = 0.9f;
    sampled.top_k = 40;
    sampled.seed = 1234;
    SamplingParams penalized = sampled;
    penalized.top_k = 0;
    penalized.presence_penalty = 0.4f;
    penalized.frequency_penalty = 0.3f;
    penalized.repetition_penalty = 1.2f;

    struct Mode { bool thinking; int budget; };
    Totals totals;
    long cases = 0;
    for (const auto& spec : {json_object(), strict_schema()})
        for (const auto& sp : {greedy, sampled, penalized})
            for (const Mode mode : {Mode{false, -1}, Mode{true, -1}, Mode{true, 0}, Mode{true, 4}})
                for (uint64_t model_seed = 1; model_seed <= 6; ++model_seed) {
                    const Case c{spec, sp, model_seed, mode.thinking, mode.budget};
                    const Run reference = serial(v, c);
                    if (reference.complete) {
                        ++totals.completed;
                        if (!mode.thinking) {
                            std::string text;
                            for (int t : reference.out) text += v.tok.decode_token_raw(t, true);
                            JsonVal parsed;
                            CHECK(JsonParser::try_parse_strict(text, parsed, true));
                        }
                    }
                    for (int K : {1, 3, 7, 15})
                        for (Draft kind : {Draft::Oracle, Draft::Noisy, Draft::Random, Draft::Invalid}) {
                            const Run got = speculative(v, c, K, kind, reference.out, totals);
                            CHECK(got.out == reference.out); // ndiff = 0
                            CHECK(got.complete == reference.complete);
                            totals.compared += (long)got.out.size();
                            ++cases;
                        }
                }
    // The matrix must reach every branch it claims to cover.
    CHECK(totals.full > 0 && totals.partial > 0 && totals.eos > 0 && totals.completed > 0 && totals.forced > 0);
    std::printf("parity: %ld runs, %ld tokens, ndiff=0 (%ld steps, %ld drafts accepted, %ld full, %ld partial, "
                "%ld EOS ends, %ld forced closes)\n",
                cases, totals.compared, totals.steps, totals.accepted, totals.full, totals.partial, totals.eos,
                totals.forced);
}

// Directed steps: a fixed document, so each accept/reject position is chosen by the test.
std::vector<int> document(const Vocab& v) {
    std::vector<int> ids;
    for (const char* s : {"{", "\"", "a", "\"", ":", "[", "1", ",", "true", "]", "}", "<eos>"}) ids.push_back(v.id(s));
    return ids;
}

std::vector<float> rows_preferring(const Vocab& v, const std::vector<int>& want, size_t from, int count) {
    std::vector<float> rows((size_t)count * (size_t)v.size, 0.0f);
    for (int i = 0; i < count; ++i)
        rows[(size_t)i * (size_t)v.size + (size_t)want[std::min(from + (size_t)i, want.size() - 1)]] = 50.0f;
    return rows;
}

std::vector<bool> allowed(const Vocab& v, StructuredOutput& s) {
    std::vector<float> row((size_t)v.size, 0.0f);
    s.mask(row.data(), v.size, v.eos);
    std::vector<bool> out;
    for (float x : row) out.push_back(std::isfinite(x));
    return out;
}

void test_accept_positions(const Vocab& v) {
    const auto doc = document(v);
    constexpr int K = 6;
    for (const float temperature : {0.0f, 0.7f}) {
        SamplingParams sp;
        sp.temperature = temperature;
        for (int reject_at : {0, 1, K - 1, K}) { // K = no rejection
            StructuredOutput s(json_object(), v.tok, v.structured, false), expect(json_object(), v.tok, v.structured, false);
            Sampler sampler(sp, {});
            std::vector<int> drafts(doc.begin(), doc.begin() + K);
            if (reject_at < K) drafts[(size_t)reject_at] = v.id("garbage");
            auto rows = rows_preferring(v, doc, 0, K + 1);
            const auto verdict = verify_structured_draft_tokens(sampler, rows.data(), v.size, drafts.data(), K, sp, s, v.eos);
            CHECK(verdict.accepted == reject_at);
            CHECK(verdict.bonus == doc[(size_t)reject_at]);
            for (int i = 0; i <= reject_at; ++i) expect.accept(doc[(size_t)i]);
            CHECK(allowed(v, s) == allowed(v, expect)); // advanced by the emitted tokens and no further
        }
    }
}

void test_invalid_draft_with_top_raw_logit(const Vocab& v) {
    for (const float temperature : {0.0f, 0.7f}) {
        SamplingParams sp;
        sp.temperature = temperature;
        // Neither "garbage" nor an early EOS can open a JSON object.
        for (const char* bad : {"garbage", "<eos>"}) {
            StructuredOutput s(json_object(), v.tok, v.structured, false);
            Sampler sampler(sp, {});
            std::vector<float> rows((size_t)v.size * 2, 0.0f);
            rows[(size_t)v.id(bad)] = 100.0f;
            rows[(size_t)v.id("{")] = 50.0f;
            const int draft = v.id(bad);
            const auto verdict = verify_structured_draft_tokens(sampler, rows.data(), v.size, &draft, 1, sp, s, v.eos);
            CHECK(verdict.accepted == 0 && verdict.bonus == v.id("{"));
        }
    }
}

void test_eos_ends_the_span(const Vocab& v) {
    const auto doc = document(v);
    const int K = (int)doc.size() + 2;
    StructuredOutput s(json_object(), v.tok, v.structured, false);
    SamplingParams sp;
    Sampler sampler(sp, {});
    std::vector<int> drafts = doc;
    drafts.resize((size_t)K, v.id("<eos>"));
    auto rows = rows_preferring(v, doc, 0, K + 1);
    const auto verdict = verify_structured_draft_tokens(sampler, rows.data(), v.size, drafts.data(), K, sp, s, v.eos);
    CHECK(verdict.accepted == (int)doc.size() - 1); // EOS is the bonus even when it was drafted
    CHECK(verdict.bonus == v.id("<eos>"));
    CHECK(s.complete());
}

void test_checkpoint(const Vocab& v) {
    for (const bool thinking : {false, true}) {
        StructuredOutput s(strict_schema(), v.tok, v.structured, thinking);
        if (thinking) for (const char* c : {"a", "<", "/", "t", "h"}) s.accept(v.id(c)); // half a closing tag
        const auto start = s.save_state();
        const auto start_allowed = allowed(v, s);
        const std::vector<std::string> tail = thinking
            ? std::vector<std::string>{"i", "n", "k", ">", "{\"", "meta"}
            : std::vector<std::string>{"{\"", "meta", "\":", "{\"", "count", "\":", "7"};
        for (const auto& t : tail) s.accept(v.id(t));
        const auto end = s.save_state();
        const auto end_allowed = allowed(v, s);
        CHECK(end_allowed != start_allowed);

        for (int repeat = 0; repeat < 2; ++repeat) {
            s.restore_state(start);
            CHECK(allowed(v, s) == start_allowed && !s.complete());
        }
        for (const auto& t : tail) s.accept(v.id(t)); // replay reaches the same position
        CHECK(allowed(v, s) == end_allowed);
        s.restore_state(start);
        s.restore_state(end);
        CHECK(allowed(v, s) == end_allowed);
    }
}

void test_draft_sampling_leaves_the_rng_alone(const Vocab& v) {
    StructuredOutput s(json_object(), v.tok, v.structured, false);
    SamplingParams sp;
    sp.temperature = 0.9f;
    Sampler drafted(77), untouched(77);
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};
    float probs[4];
    CHECK(drafted.sample_small_logits(scores, 4, structured_draft_sampling(sp, &s).temperature, probs) == 1);
    const std::vector<float> flat(64, 0.0f);
    for (int i = 0; i < 16; ++i)
        CHECK(drafted.sample_one(flat.data(), 64, sp) == untouched.sample_one(flat.data(), 64, sp));
    CHECK(structured_draft_sampling(sp, nullptr).temperature == sp.temperature);
}

void test_kill_switch(const Vocab& v) {
    StructuredOutput s(json_object(), v.tok, v.structured, false);
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
    CHECK(!structured_spec_allowed(&s));
    for (const char* off : {"", "0"}) {
        setenv("XE_STRUCTURED_SPEC", off, 1);
        CHECK(!structured_spec_allowed(&s));
    }
    setenv("XE_STRUCTURED_SPEC", "1", 1);
    CHECK(structured_spec_allowed(&s));
    for (const char* off : {"", "0"}) {
        setenv("XE_NO_STRUCTURED_SPEC", off, 1);
        CHECK(structured_spec_allowed(&s));
    }
    setenv("XE_NO_STRUCTURED_SPEC", "1", 1);
    CHECK(!structured_spec_allowed(&s));
    CHECK(structured_spec_allowed(nullptr)); // unstructured requests are unaffected
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
}

} // namespace

int main() {
    Vocab v;
    v.load();
    test_parity_matrix(v);
    test_accept_positions(v);
    test_invalid_draft_with_top_raw_logit(v);
    test_eos_ends_the_span(v);
    test_checkpoint(v);
    test_draft_sampling_leaves_the_rng_alone(v);
    test_kill_switch(v);
    std::printf("test_structured_speculative_cpu: PASS\n");
}
