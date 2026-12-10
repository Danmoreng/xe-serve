// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Agentic Turbo loop controller CPU test (W3-PR2b, no GPU, no Level Zero).
// Build and run:
//   cmake --build build --target test_agentic_turbo_loop_cpu && build/test_agentic_turbo_loop_cpu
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
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace xe2;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

namespace {

Tokenizer load_tokenizer(const std::string& json) {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-agentic-loop-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << json;
    Tokenizer tok;
    CHECK(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    return tok;
}

// Deterministic stand-in target model: logits at position `pos` depend only on `(pos, tok)`.
void mock_model_row(float* row, int vocab, const Tokenizer& tok, int pos, int tok_id, int eos_id) {
    g1::SplitMix64 rng{0xA11CEULL * 1000003ULL + (uint64_t)pos * 7919ULL + (uint64_t)(tok_id + 1)};
    for (int id = 0; id < vocab; ++id) {
        row[id] = (float)(rng.next() % 6000) / 1000.0f - 3.0f;
        if (!tok.is_special_token(id) && tok.decode_token_raw(id, true).find('"') != std::string::npos) {
            row[id] += 2.5f;
        }
    }
    row[eos_id] += 4.0f;
}

struct MockEngineLog {
    std::vector<std::pair<int, int>> fed; // (tok_id, pos) in exact order fed to the engine
    std::vector<int> batch_sizes;
    std::vector<bool> fetched_logits;
};

struct RunResult {
    std::vector<int> emitted;
    std::vector<int> tail;
    MockEngineLog log;
    int forced_steps = 0;
    int forced_tokens = 0;
    bool hit_eos = false;
    int end_pos = 0;
};

RunResult run_loop(bool turbo, const SamplingParams& sp, const StructuredConstraintSpec& spec,
                   const Tokenizer& tok, const std::shared_ptr<const StructuredVocabulary>& vocab,
                   int eos_id, int prompt_len, int first_tok, int max_tokens, int max_seq,
                   bool stop_on_eos = true, bool starts_thinking = false, int think_start = -1,
                   ThinkingBudget* budget = nullptr) {
    const std::set<int> eos{eos_id};
    const int V = (int)tok.vocab_size();
    Sampler sampler(sp, {});
    StructuredOutput structured(spec, tok, vocab, starts_thinking, "</think>", think_start);
    if (!eos.contains(first_tok)) structured.accept(first_tok);
    if (budget) budget->on_token(first_tok);

    std::vector<float> logits((size_t)V);
    RunResult res;
    res.emitted.push_back(first_tok);
    int cur_tok = first_tok;
    int pos = prompt_len;
    if (stop_on_eos && eos.contains(first_tok)) res.hit_eos = true;

    auto forward_fn = [&](const int* toks, const int* positions, int M, float* out_last_logits) {
        CHECK(M >= 1 && M <= kAgenticTurboMaxBatch);
        res.log.batch_sizes.push_back(M);
        res.log.fetched_logits.push_back(out_last_logits != nullptr);
        for (int i = 0; i < M; ++i) {
            CHECK(positions[i] == pos + i);
            CHECK(positions[i] < max_seq);
            res.log.fed.emplace_back(toks[i], positions[i]);
        }
        if (out_last_logits != nullptr) {
            mock_model_row(out_last_logits, V, tok, positions[M - 1], toks[M - 1], eos_id);
        }
    };

    while (!res.hit_eos && (int)res.emitted.size() < max_tokens && pos < max_seq) {
        const int remaining = max_tokens - (int)res.emitted.size();
        if (turbo) {
            const auto step = step_forced_run(cur_tok, pos, remaining, max_seq, sampler, sp, &structured, eos,
                                              budget, logits.data(), V, forward_fn);
            if (step.active()) {
                res.forced_steps += 1;
                res.forced_tokens += step.forced_count;
                pos += step.batch_size();
                cur_tok = step.next_token();
                for (const int t : step.emitted_tokens) {
                    res.emitted.push_back(t);
                    if (stop_on_eos && eos.contains(t)) {
                        res.hit_eos = true;
                        break;
                    }
                    if ((int)res.emitted.size() >= max_tokens) break;
                }
                continue;
            }
        }
        // Serial fallback step (M = 1).
        forward_fn(&cur_tok, &pos, 1, logits.data());
        int next_tok = verify_structured_draft_tokens(sampler, logits.data(), V, nullptr, 0, sp, structured, eos,
                                                      budget)
                           .bonus;
        pos += 1;
        cur_tok = next_tok;
        res.emitted.push_back(next_tok);
        if (stop_on_eos && eos.contains(next_tok)) res.hit_eos = true;
    }
    res.end_pos = pos;

    // 8 post-stream draws from a flat row to prove exact RNG state identity.
    SamplingParams tail_sp = sp;
    tail_sp.temperature = 1.0f;
    tail_sp.top_p = 1.0f;
    tail_sp.top_k = 0;
    tail_sp.logprob_top = -1;
    std::vector<float> flat((size_t)V, 0.0f);
    for (int i = 0; i < 8; ++i) res.tail.push_back(sampler.sample_one(flat.data(), V, tail_sp));
    return res;
}

void test_env_flag_fail_closed() {
    CHECK(!parse_structured_spec_flag(nullptr));
    CHECK(!parse_structured_spec_flag(""));
    CHECK(!parse_structured_spec_flag("0"));
    CHECK(parse_structured_spec_flag("1"));
    for (const char* bad : {"2", "-1", "true", "false", "yes", "no", "on", " 1", "1 ", "01"}) {
        bool threw = false;
        try {
            (void)parse_structured_spec_flag(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
    CHECK(!structured_spec_env_enabled());
    setenv("XE_STRUCTURED_SPEC", "0", 1);
    CHECK(!structured_spec_env_enabled());
    setenv("XE_STRUCTURED_SPEC", "1", 1);
    CHECK(structured_spec_env_enabled());
    setenv("XE_NO_STRUCTURED_SPEC", "1", 1);
    CHECK(!structured_spec_env_enabled());
    // Invalid XE_STRUCTURED_SPEC must fail closed even when XE_NO_STRUCTURED_SPEC=1.
    setenv("XE_STRUCTURED_SPEC", "bogus", 1);
    bool threw = false;
    try {
        (void)structured_spec_env_enabled();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
}

void test_chunking_and_clamping() {
    // Minimal vocab with no whitespace so a 19-token forced JSON document is deterministic from token 0.
    // Document: {"a":null,"b":null,"c":null,"d":null,"e":null} -> 21 tokens:
    //   0:{ 2:"a" 3:: 4:null 5:, 6:"b" 3:: 4:null 5:, 7:"c" 3:: 4:null 5:, 8:"d" 3:: 4:null 5:, 9:"e" 3:: 4:null 1:}
    // First token emitted from prefill is '{' (id 0), leaving 20 forced tokens followed by EOS (id 10)!
    const Tokenizer tiny = load_tokenizer(R"({
      "model":{"type":"BPE","vocab":{"{":0,"}":1,"\"a\"":2,":":3,"null":4,",":5,"\"b\"":6,"\"c\"":7,"\"d\"":8,"\"e\"":9},"merges":[]},
      "added_tokens":[{"id":10,"content":"<eos>","special":true},{"id":11,"content":"<think>","special":true},{"id":12,"content":"</think>","special":true}]
    })");
    const auto vocab = build_structured_vocabulary(tiny);
    const auto spec = g1::response_format(
        R"({"type":"object","properties":{"a":{"type":"null"},"b":{"type":"null"},"c":{"type":"null"},"d":{"type":"null"},"e":{"type":"null"}},)"
        R"("required":["a","b","c","d","e"],"additionalProperties":false})");
    const int eos_id = 10;

    setenv("XE_STRUCTURED_SPEC", "1", 1);
    unsetenv("XE_NO_STRUCTURED_SPEC");

    // 1. Full 20-token forced run + EOS bonus: chunks must be M=8 (no logits), M=8 (no logits), M=5 (4 forced + EOS bonus).
    {
        SamplingParams sp;
        sp.temperature = 0.7f;
        sp.seed = 42;
        const auto serial = run_loop(false, sp, spec, tiny, vocab, eos_id, 10, 0, 64, 128);
        const auto turbo = run_loop(true, sp, spec, tiny, vocab, eos_id, 10, 0, 64, 128);
        CHECK(serial.hit_eos && turbo.hit_eos);
        CHECK(serial.emitted.size() == 22); // '{' + 20 forced + EOS
        CHECK(serial.emitted == turbo.emitted);
        CHECK(serial.log.fed == turbo.log.fed);
        CHECK(serial.tail == turbo.tail);
        CHECK(serial.end_pos == turbo.end_pos);
        CHECK(turbo.forced_tokens == 20);
        CHECK(turbo.forced_steps == 3);
        CHECK((turbo.log.batch_sizes == std::vector<int>{8, 8, 5}));
        CHECK((turbo.log.fetched_logits == std::vector<bool>{false, false, true}));
    }

    // 2. max_tokens clamping inside forced run: remaining = 3 (max_tokens = 4), remaining = 1 (max_tokens = 2), remaining = 10 (max_tokens = 11).
    for (int max_tok : {2, 4, 9, 11, 21}) {
        SamplingParams sp;
        sp.temperature = 0.8f;
        sp.seed = 99;
        const auto serial = run_loop(false, sp, spec, tiny, vocab, eos_id, 10, 0, max_tok, 128);
        const auto turbo = run_loop(true, sp, spec, tiny, vocab, eos_id, 10, 0, max_tok, 128);
        CHECK((int)turbo.emitted.size() == max_tok);
        CHECK(serial.emitted == turbo.emitted);
        CHECK(serial.log.fed == turbo.log.fed);
        CHECK(serial.tail == turbo.tail);
        CHECK(serial.end_pos == turbo.end_pos);
        for (int b : turbo.log.batch_sizes) CHECK(b >= 1 && b <= 8);
    }

    // 3. max_seq clamping mid-forced-run: prompt_len = 10, max_seq = 15 -> only 5 positions available!
    {
        SamplingParams sp;
        sp.temperature = 0.9f;
        sp.seed = 77;
        const auto serial = run_loop(false, sp, spec, tiny, vocab, eos_id, 10, 0, 64, 15);
        const auto turbo = run_loop(true, sp, spec, tiny, vocab, eos_id, 10, 0, 64, 15);
        CHECK(turbo.end_pos == 15);
        CHECK(serial.emitted == turbo.emitted);
        CHECK(serial.log.fed == turbo.log.fed);
        CHECK(serial.tail == turbo.tail);
        CHECK((turbo.log.batch_sizes == std::vector<int>{5}));
        CHECK((turbo.log.fetched_logits == std::vector<bool>{false}));
    }

    // 4. Reasoning-open guard (StructuredOutput thinking_start / starts_thinking AND ThinkingBudget InThink).
    {
        SamplingParams sp;
        // 4a. starts_thinking = true: stays off until </think> (id 12) is accepted; once closed, jumps immediately.
        Sampler s(13);
        StructuredOutput out(spec, tiny, vocab, true, "</think>", -1);
        std::vector<float> lg(tiny.vocab_size(), 0.0f);
        int fwd_calls = 0;
        auto count_fwd = [&](const int*, const int*, int, float*) { ++fwd_calls; };
        const auto blocked = step_forced_run(11, 10, 32, 128, s, sp, &out, {eos_id}, nullptr, lg.data(),
                                             (int)tiny.vocab_size(), count_fwd);
        CHECK(!blocked.active() && fwd_calls == 0);
        // Accept </think> (id 12), now jump-forward is allowed!
        out.accept(12);
        const auto jumped = step_forced_run(12, 11, 32, 128, s, sp, &out, {eos_id}, nullptr, lg.data(),
                                            (int)tiny.vocab_size(), count_fwd);
        CHECK(jumped.active() && jumped.batch_size() == 8 && fwd_calls == 1);

        // 4b. ThinkingBudget InThink blocks jump-forward even when StructuredOutput itself is not in thinking mode.
        StructuredOutput plain(spec, tiny, vocab, false);
        ThinkingBudget budget(16, true, 11, 12);
        fwd_calls = 0;
        const auto b_blocked = step_forced_run(11, 10, 32, 128, s, sp, &plain, {eos_id}, &budget, lg.data(),
                                               (int)tiny.vocab_size(), count_fwd);
        CHECK(!b_blocked.active() && fwd_calls == 0);
        budget.on_token(12);
        const auto b_jumped = step_forced_run(12, 11, 32, 128, s, sp, &plain, {eos_id}, &budget, lg.data(),
                                              (int)tiny.vocab_size(), count_fwd);
        CHECK(b_jumped.active() && b_jumped.batch_size() == 8 && fwd_calls == 1);
    }

    // 5. Logprobs guard: sp.reports_logprobs() disables jump-forward completely (0 forward_fn calls, state untouched).
    {
        SamplingParams lp;
        lp.logprob_top = 0;
        const auto serial = run_loop(false, lp, spec, tiny, vocab, eos_id, 10, 0, 64, 128);
        const auto turbo = run_loop(true, lp, spec, tiny, vocab, eos_id, 10, 0, 64, 128);
        CHECK(turbo.forced_steps == 0 && turbo.forced_tokens == 0);
        CHECK(serial.emitted == turbo.emitted);
        CHECK(serial.log.fed == turbo.log.fed);
        CHECK(serial.log.batch_sizes == turbo.log.batch_sizes);
    }

    // 6. Default-off guard: when XE_STRUCTURED_SPEC is unset or "0", turbo path is completely inactive.
    {
        unsetenv("XE_STRUCTURED_SPEC");
        SamplingParams sp;
        const auto off = run_loop(true, sp, spec, tiny, vocab, eos_id, 10, 0, 64, 128);
        CHECK(off.forced_steps == 0 && off.forced_tokens == 0);
        for (int b : off.log.batch_sizes) CHECK(b == 1);
    }
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
}

void test_sampled_rng_parity_on_tool_schemas() {
    const Tokenizer tok = load_tokenizer(g1::synthetic_tokenizer_json());
    const auto vocab = build_structured_vocabulary(tok);
    const int eos_id = tok.token_to_id("<|im_end|>");
    CHECK(eos_id >= 0);

    setenv("XE_STRUCTURED_SPEC", "1", 1);
    unsetenv("XE_NO_STRUCTURED_SPEC");

    SamplingParams greedy;
    SamplingParams sampled;
    sampled.temperature = 0.8f;
    sampled.top_p = 0.95f;
    sampled.seed = 2026;
    SamplingParams penalised = sampled;
    penalised.repetition_penalty = 1.25f;
    penalised.frequency_penalty = 0.35f;
    penalised.seed = 7777;

    int total_forced_tokens = 0;
    int total_saved_steps = 0;
    for (int si = 0; si < 3; ++si) {
        const auto spec = g1::response_format(g1::schema_for(g1::kToolSchemas[si], g1::Envelope::HermesJson));
        const int open_brace = tok.token_to_id("{");
        CHECK(open_brace >= 0);
        for (const SamplingParams& sp : {greedy, sampled, penalised}) {
            const auto serial = run_loop(false, sp, spec, tok, vocab, eos_id, 32, open_brace, 64, 256,
                                         /*stop_on_eos=*/true);
            const auto turbo = run_loop(true, sp, spec, tok, vocab, eos_id, 32, open_brace, 64, 256,
                                        /*stop_on_eos=*/true);
            CHECK(serial.emitted == turbo.emitted);
            CHECK(serial.log.fed == turbo.log.fed);
            CHECK(serial.tail == turbo.tail);
            CHECK(serial.hit_eos == turbo.hit_eos);
            CHECK(serial.end_pos == turbo.end_pos);
            for (int b : turbo.log.batch_sizes) CHECK(b >= 1 && b <= kAgenticTurboMaxBatch);
            CHECK(turbo.log.batch_sizes.size() <= serial.log.batch_sizes.size());
            total_forced_tokens += turbo.forced_tokens;
            total_saved_steps += (int)serial.log.batch_sizes.size() - (int)turbo.log.batch_sizes.size();
        }
    }
    CHECK(total_forced_tokens > 0);
    CHECK(total_saved_steps > 0);
    unsetenv("XE_STRUCTURED_SPEC");
    unsetenv("XE_NO_STRUCTURED_SPEC");
}

} // namespace

int main() {
    test_env_flag_fail_closed();
    test_chunking_and_clamping();
    test_sampled_rng_parity_on_tool_schemas();
    std::puts("test_agentic_turbo_loop_cpu: PASS");
    return 0;
}
