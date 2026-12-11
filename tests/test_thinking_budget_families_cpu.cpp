// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression: every serve family honours a request's thinking budget or refuses it.
//
// Before v0.13.1 only the Qwen4 serve path (and NemotronH, with its own copy) applied thinking_token_budget
// (and the Anthropic thinking.budget_tokens that maps to it); Llama, Gemma-4, Qwen3.5 and Inkling ignored it and reasoned
// without limit. Per family, a request goes through the real parser (prepare_openai_request), a scripted
// model that never stops thinking on its own, the session step the engines use (ThinkingBudget::step on
// the request's budget, as make_server_io copies it), and run_generation (decode -> reasoning split). Checked:
//   honoured  - a budget of N leaves N reasoning tokens, then the answer;
//   refused   - a path that does not apply budgets, or a vocabulary with no closable block, is a 400 error;
//   absent    - no budget field leaves the budget disabled and the output unchanged.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_thinking_budget_families_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o test_thinking_budget_families_cpu
//   ./test_thinking_budget_families_cpu
#include "../src/http_server.cpp"

#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    ++(ok ? g_pass : g_fail);
}

// Text tokens of the fixture vocabulary (byte-level: "Ċ" = newline).
constexpr int32_t kA = 0;       // one reasoning token
constexpr int32_t kAnswer = 1;  // "Answer."
constexpr int32_t kThought = 2; // Gemma-4 channel name
constexpr int32_t kNl = 3;      // "\n"
// Control tokens.
constexpr int32_t kThink = 12, kThinkEnd = 13, kChannel = 14, kChannelEnd = 15, kContentThinking = 16, kContentText = 17;

constexpr int kNaturalThought = 6; // reasoning tokens the scripted model writes before it closes on its own

// `gemma_native`: a config.json that makes the Gemma-4 template native-thinking (the model opens its own thought block).
Tokenizer make_tokenizer(bool with_reasoning_tags, bool gemma_native = false) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-budget-families-" + std::to_string(getpid()) + (with_reasoning_tags ? "-tags" : "-plain") +
                      (gemma_native ? "-native" : ""));
    std::filesystem::create_directories(dir);
    if (gemma_native)
        std::ofstream(dir / "config.json")
            << R"({"model_type":"gemma4","text_config":{"model_type":"gemma4_text","hidden_size_per_layer_input":256}})";
    // "thought" is built by merges, so the open tag "<|channel>thought\n" has a 2-token tail as in Gemma-4's own vocabulary.
    std::string json = R"({"model":{"type":"BPE","vocab":{"a":0,"Answer.":1,"thought":2,"Ċ":3,
        "t":20,"h":21,"o":22,"u":23,"g":24,"th":25,"tho":26,"thou":27,"thoug":28,"though":29},
        "merges":["t h","th o","tho u","thou g","thoug h","though t"]},
      "added_tokens":[{"id":10,"content":"<|im_start|>","special":true},{"id":11,"content":"<|im_end|>","special":true})";
    if (with_reasoning_tags) {
        json += R"(,{"id":12,"content":"<think>","special":true},{"id":13,"content":"</think>","special":true},
          {"id":14,"content":"<|channel>","special":true},{"id":15,"content":"<channel|>","special":true},
          {"id":16,"content":"<|content_thinking|>","special":true},{"id":17,"content":"<|content_text|>","special":true},
          {"id":18,"content":"<tool_call>","special":true},{"id":19,"content":"</tool_call>","special":true})";
    }
    json += "]}";
    std::ofstream(dir / "tokenizer.json") << json;
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, std::string("fixture: tokenizer loads (") + (with_reasoning_tags ? "reasoning tags" : "no reasoning tags") + ")");
    return tok;
}

struct Family {
    const char* name;      // HttpServerConfig::model_family
    const char* engine;    // which serve path that family runs on
    std::vector<int32_t> open; // what the model writes to open a block when the prompt has not opened one
    int32_t close;
};

const Family kFamilies[] = {
    {"qwen3", "LlamaDenseEngine (Qwen3 dense)", {kThink}, kThinkEnd},
    {"llama", "LlamaDenseEngine (Llama / Nanbeige with <think>)", {kThink}, kThinkEnd},
    {"qwen3_5", "Qwen3HybridEngine", {kThink}, kThinkEnd},
    {"gemma4", "Gemma4Engine", {kChannel, kThought, kNl}, kChannelEnd},
    {"inkling2_loop", "Inkling2Engine", {kContentThinking}, kContentText},
    {"nemotron_h", "NemotronHEngine", {kThink}, kThinkEnd},
    {"qwen4_moe", "Qwen4 (control: unchanged)", {kThink}, kThinkEnd},
};

struct Outcome {
    bool prepared = false;
    std::string prep_error;
    bool budget_enabled = false;
    int forced = 0;
    GenResult r;
};

// `budget_json` is spliced into the request body (empty = no budget field).
Outcome run(const Tokenizer& tok, const Family& f, bool enforced, bool thinking, const std::string& budget_json) {
    HttpServerConfig cfg;
    cfg.model_family = f.name;
    cfg.max_seq = 1 << 16;
    cfg.thinking_budget_enforced = enforced;
    std::string body = R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":)";
    body += thinking ? "true}" : "false}";
    body += budget_json + "}";
    Outcome o;
    PreparedChat p;
    PrepError e;
    o.prepared = prepare_openai_request(cfg, tok, JsonParser::parse(body), /*is_chat=*/true, /*count_only=*/false, p, e);
    o.prep_error = e.message;
    if (!o.prepared) return o;
    o.budget_enabled = p.greq.thinking_budget.enabled();
    const PromptReasoning prompt_reasoning = p.prompt_reasoning;
    // A model that reasons kNaturalThought tokens, closes, then answers. It opens the block itself when the prompt
    // did not (Inkling, or thinking off).
    GenerateFn gen = [&](const GenerateRequest& req, TokenCallback cb) {
        xe2::ThinkingBudget tb = req.thinking_budget; // the session's copy (make_server_io)
        std::deque<int32_t> plan;
        if (prompt_reasoning != PromptReasoning::Open) plan.insert(plan.end(), f.open.begin(), f.open.end());
        for (int i = 0; i < kNaturalThought; ++i) plan.push_back(kA);
        plan.push_back(f.close);
        plan.push_back(kAnswer);
        GenerateStats st;
        while (!plan.empty()) {
            bool forced = false;
            const int32_t wish = plan.front();
            const int32_t t = tb.enabled() ? tb.step([&] { return wish; }, forced) : wish;
            if (forced) {
                ++o.forced;
                while (plan.front() != f.close) plan.pop_front(); // the model answers after the forced close
            }
            plan.pop_front();
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = "stop";
        return st;
    };
    xe2::HttpMetricsRegistry metrics;
    o.r = run_generation(cfg, tok, gen, p, /*cfd=*/-1, GenSink{}, metrics);
    return o;
}

std::string as(int n) { return std::string((size_t)n, 'a'); }

void test_family(const Tokenizer& tok, const Family& f) {
    const std::string tag = std::string(f.name) + " [" + f.engine + "]: ";

    // Honoured: budget 3 leaves three reasoning tokens, a forced close, then the answer.
    for (const char* field : {R"(,"thinking_token_budget":3)", R"(,"reasoning":{"budget_tokens":3})"}) {
        const Outcome o = run(tok, f, true, true, field);
        check(o.prepared && o.budget_enabled, tag + "budget accepted on an enforcing path " + field + " (" + o.prep_error + ")");
        check(o.forced == 1 && o.r.full_reasoning == as(3) && o.r.full_content == "Answer.",
              tag + "budget 3 stops reasoning at 3 tokens, then answers (reasoning='" + o.r.full_reasoning +
                  "' content='" + o.r.full_content + "')");
    }
    // A budget the model stays under is never forced.
    const Outcome roomy = run(tok, f, true, true, R"(,"thinking_token_budget":64)");
    check(roomy.forced == 0 && roomy.r.full_reasoning == as(kNaturalThought) && roomy.r.full_content == "Answer.",
          tag + "budget 64 leaves a 6-token block unchanged");
    // Budget 0 with thinking on: the block closes before any reasoning token.
    const Outcome zero = run(tok, f, true, true, R"(,"thinking_token_budget":0)");
    check(zero.prepared && zero.r.full_reasoning.empty() && zero.r.full_content == "Answer.",
          tag + "budget 0 gives no reasoning (reasoning='" + zero.r.full_reasoning + "')");

    // Absent: the budget is disabled and the model reasons as far as it wants.
    const Outcome absent = run(tok, f, true, true, "");
    check(absent.prepared && !absent.budget_enabled && absent.forced == 0 &&
              absent.r.full_reasoning == as(kNaturalThought) && absent.r.full_content == "Answer.",
          tag + "no budget field: budget disabled, output unchanged");

    // Refused: a serve path that does not apply budgets answers 400 before any header, never ignores it.
    const Outcome refused = run(tok, f, false, true, R"(,"thinking_token_budget":3)");
    check(!refused.prepared && refused.prep_error.find("not supported by the '" + std::string(f.name) + "' serve path") !=
                                   std::string::npos,
          tag + "non-enforcing path refuses budget 3: " + refused.prep_error);
    check(run(tok, f, false, true, "").prepared && run(tok, f, false, true, R"(,"thinking_token_budget":-1)").prepared,
          tag + "non-enforcing path still serves requests without a budget");
}

void test_thinking_off_gemma_reopen(const Tokenizer& tok) {
    // Gemma-4 thinking off: the prompt holds an empty closed block, and the model may open a new one, which the
    // splitter reports as reasoning. The budget must bound it, and the forced close must not split the open tag.
    const Family& g4 = kFamilies[3];
    const Outcome o = run(tok, g4, true, false, R"(,"thinking_token_budget":2)");
    check(o.prepared && o.budget_enabled, "gemma4 thinking off: budget applies to a block the model opens");
    check(o.forced == 1 && o.r.full_reasoning == as(2) && o.r.full_content == "Answer.",
          "gemma4 thinking off: a reopened block stops at 2 tokens; no tag text leaks (reasoning='" +
              o.r.full_reasoning + "' content='" + o.r.full_content + "')");
}

void test_block_tokens(const Tokenizer& tok, const Tokenizer& plain) {
    const xe2::ReasoningBlock g4 = tok.reasoning_block("gemma4");
    check(g4.open_id == kChannel && g4.open_tail == 2 && g4.close_id == kChannelEnd && g4.reopens,
          "gemma4 block: <|channel> + 2 tail tokens (thought, \\n), <channel|>, reopens");
    const xe2::ReasoningBlock q = tok.reasoning_block("qwen4_moe");
    check(q.open_id == kThink && q.open_tail == 0 && q.close_id == kThinkEnd && !q.reopens, "qwen4 block: <think> / </think>");
    const xe2::ReasoningBlock ink = tok.reasoning_block("inkling2_loop");
    check(ink.open_id == kContentThinking && ink.close_id == kContentText, "inkling block: content_thinking / content_text");
    const xe2::ReasoningBlock l3 = plain.reasoning_block("llama");
    check(l3.open_id == -1 && l3.close_id == -1, "Llama-3 vocabulary: no reasoning block");
}

void test_no_reasoning_vocabulary(const Tokenizer& plain) {
    // A Llama-3 vocabulary has no <think>: the engine applies budgets, but there is no block to close.
    const Family llama3{"llama", "LlamaDenseEngine (Llama-3, no <think>)", {}, -1};
    const Outcome refused = run(plain, llama3, true, true, R"(,"thinking_token_budget":16)");
    check(!refused.prepared && refused.prep_error.find("no reasoning block") != std::string::npos,
          "llama-3: budget 16 refused with 400: " + refused.prep_error);
    for (const char* ok : {"", R"(,"thinking_token_budget":0)", R"(,"thinking_token_budget":-1)"}) {
        HttpServerConfig cfg;
        cfg.model_family = "llama";
        cfg.thinking_budget_enforced = true;
        PreparedChat p;
        PrepError e;
        const std::string body = std::string(R"({"messages":[{"role":"user","content":"Hi"}])") + ok + "}";
        check(prepare_openai_request(cfg, plain, JsonParser::parse(body), true, false, p, e) && !p.greq.thinking_budget.enabled(),
              std::string("llama-3: accepted without a positive budget ") + ok);
    }
}

void test_server_default(const Tokenizer& tok, const Tokenizer& plain) {
    // --thinking-token-budget is every request's default: a value the path cannot apply fails at startup.
    HttpServerConfig cfg;
    cfg.model_family = "gemma4";
    cfg.default_thinking_token_budget = 128;
    bool threw = false;
    try { check_default_thinking_budget(cfg, tok); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "startup: --thinking-token-budget on a path that does not apply budgets is refused");
    cfg.thinking_budget_enforced = true;
    threw = false;
    try { check_default_thinking_budget(cfg, tok); } catch (const std::invalid_argument&) { threw = true; }
    check(!threw, "startup: --thinking-token-budget on an enforcing gemma4 path is accepted");
    cfg.model_family = "llama";
    threw = false;
    try { check_default_thinking_budget(cfg, plain); } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("no reasoning block") != std::string::npos;
    }
    check(threw, "startup: --thinking-token-budget on a Llama-3 vocabulary is refused");
}

// A model that writes `script` token by token through the request's budget (the session step, as make_server_io
// copies it). A forced close replaces the token the model wanted; the model then skips to the answer after its own close.
struct Scripted {
    bool prepared = false;
    std::string error;
    PromptReasoning prompt = PromptReasoning::None;
    std::vector<int32_t> emitted;
    int forced = 0;
    GenResult r;
};

Scripted run_script(const Tokenizer& tok, const std::string& family, bool is_chat, const std::string& body,
                    std::vector<int32_t> script) {
    HttpServerConfig cfg;
    cfg.model_family = family;
    cfg.max_seq = 1 << 16;
    cfg.thinking_budget_enforced = true;
    Scripted s;
    PreparedChat p;
    PrepError e;
    s.prepared = prepare_openai_request(cfg, tok, JsonParser::parse(body), is_chat, /*count_only=*/false, p, e);
    s.error = e.message;
    if (!s.prepared) return s;
    s.prompt = p.prompt_reasoning;
    GenerateFn gen = [&](const GenerateRequest& req, TokenCallback cb) {
        xe2::ThinkingBudget tb = req.thinking_budget;
        GenerateStats st;
        for (size_t i = 0; i < script.size(); ++i) {
            bool forced = false;
            const int32_t t = tb.enabled() ? tb.step([&] { return script[i]; }, forced) : script[i];
            if (forced) {
                ++s.forced;
                for (size_t j = i; j < script.size(); ++j)
                    if (script[j] == t) { i = j; break; }
            }
            s.emitted.push_back(t);
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = "stop";
        return st;
    };
    xe2::HttpMetricsRegistry metrics;
    s.r = run_generation(cfg, tok, gen, p, /*cfd=*/-1, GenSink{}, metrics);
    return s;
}

const char* kToolContinuation = R"({"messages":[{"role":"user","content":"Hi"},
    {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"call_1","content":"{}"}],
  "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{}}}}],
  "chat_template_kwargs":{"enable_thinking":true},"thinking_token_budget":1})";

// The budget starts where the final prompt ids leave the reasoning, not where request flags suggest (review of
// v014/tbudget2-d: each case below accepted a budget and then ignored it, or counted visible text as reasoning).
void test_state_from_prompt_ids(const Tokenizer& tok, const Tokenizer& native) {
    // /v1/completions (and CLI --prompt / --prompt-ids) whose prompt already opened <think>.
    const Scripted comp = run_script(tok, "qwen3", false, R"({"prompt":"<think>","thinking_token_budget":1,"max_tokens":4})",
                                     {kA, kA, kA});
    check(comp.prepared && comp.prompt == PromptReasoning::Open, "completion ending in <think>: prompt state is Open");
    check(comp.forced == 1 && comp.emitted == std::vector<int32_t>{kA, kThinkEnd, kA},
          "completion ending in <think>: budget 1 forces </think> after one reasoning token");
    {
        xe2::ThinkingBudget tb;
        std::string err;
        const std::vector<int32_t> ids{kA, kThink};
        check(request_thinking_budget(tok, "qwen3", tok.prompt_reasoning("qwen3", ids), 1, true, tb, err) &&
                  tb.phase() == xe2::ThinkingBudget::Phase::InThink,
              "CLI --prompt-ids ending in <think>: the budget starts inside the block");
    }

    // Gemma-4 tool continuation, template opens no new thought block: the answer is visible text, never counted.
    const Scripted g_cont = run_script(tok, "gemma4", true, kToolContinuation, {kAnswer, kAnswer});
    check(g_cont.prepared && g_cont.prompt == PromptReasoning::None,
          "gemma4 tool continuation (non-native): prompt state is None (" + g_cont.error + ")");
    check(g_cont.forced == 0 && g_cont.r.full_reasoning.empty() && g_cont.r.full_content == "Answer.Answer.",
          "gemma4 tool continuation (non-native): no stray <channel|>, answer stays content (reasoning='" +
              g_cont.r.full_reasoning + "' content='" + g_cont.r.full_content + "')");

    // Native-thinking Gemma-4 tool continuation: the template ends with <|channel>thought\n, so the budget applies.
    const Scripted g_native = run_script(native, "gemma4", true, kToolContinuation, {kA, kA, kA, kChannelEnd, kAnswer});
    check(g_native.prepared && g_native.prompt == PromptReasoning::Open,
          "gemma4 tool continuation (native): prompt state is Open (" + g_native.error + ")");
    check(g_native.forced == 1 && g_native.r.full_reasoning == "a" && g_native.r.full_content == "Answer.",
          "gemma4 tool continuation (native): budget 1 stops the thought block after one token (reasoning='" +
              g_native.r.full_reasoning + "' content='" + g_native.r.full_content + "')");

    // Gemma-4 one-shot CLI renders with thinking off (an empty closed block), whatever --think says.
    {
        ChatTemplateOptions off;
        off.enable_thinking = false;
        off.effort = ThinkEffort::Off;
        const auto ids = tok.encode_chat("gemma4", {ChatMessage{"user", "Hi", ""}}, off);
        xe2::ThinkingBudget tb;
        std::string err;
        const PromptReasoning pr = tok.prompt_reasoning("gemma4", ids);
        check(pr == PromptReasoning::Closed && request_thinking_budget(tok, "gemma4", pr, 1, true, tb, err) &&
                  tb.phase() == xe2::ThinkingBudget::Phase::BeforeThink,
              "gemma4 CLI thinking off: the budget waits for a block the model opens");
        bool forced = false;
        const int t0 = tb.step([] { return kAnswer; }, forced);
        const int t1 = tb.step([] { return kAnswer; }, forced);
        check(t0 == kAnswer && t1 == kAnswer && !tb.forced() && tb.thinking_tokens() == 0,
              "gemma4 CLI thinking off: answer tokens are not counted and no close is injected");
    }

    // Gemma-4 prompts that stop inside the open tag cannot be followed exactly: a budget is refused.
    {
        const Scripted cut = run_script(tok, "gemma4", false, R"({"prompt":"<|channel>","thinking_token_budget":4})", {kA});
        check(!cut.prepared && cut.error.find("inside the 'gemma4' reasoning open tag") != std::string::npos,
              "gemma4 completion ending in <|channel>: budget refused with 400: " + cut.error);
        const Scripted whole = run_script(tok, "gemma4", false,
                                          R"({"prompt":"<|channel>thought\n","thinking_token_budget":1})", {kA, kA});
        check(whole.prepared && whole.prompt == PromptReasoning::Open && whole.forced == 1,
              "gemma4 completion ending in <|channel>thought\\n: budget applies (" + whole.error + ")");
        check(run_script(tok, "gemma4", false, R"({"prompt":"<|channel>"})", {kA}).prepared,
              "gemma4 completion ending in <|channel>: served without a budget");
    }

    // An empty block is the prompt's own (thinking off) only at the end of the prompt, or before the template's
    // tool-choice prefill; with anything else after it, it is an earlier turn's block (review of 9dc294b5).
    check(tok.prompt_reasoning("qwen4_moe", {kThink, kThinkEnd, kAnswer}) == PromptReasoning::None,
          "<think></think>answer: an earlier turn's empty block, state None");
    check(tok.prompt_reasoning("gemma4", {kChannel, kThought, kNl, kChannelEnd, kA}) == PromptReasoning::None,
          "<|channel>thought\\n<channel|>a: an earlier turn's empty block, state None");
    check(tok.prompt_reasoning("gemma4", {kChannel, kThought, kNl, kChannelEnd, kNl}) == PromptReasoning::Closed &&
              tok.prompt_reasoning("qwen4_moe", {kThink, kThinkEnd, kNl}) == PromptReasoning::Closed,
          "an empty block at the end of the prompt (whitespace after it) is Closed");
    {
        std::string body = kToolContinuation;
        body.replace(body.find(R"("content":"","tool_calls")"), 12, R"("content":"","reasoning_content":" ")");
        body.erase(body.find(R"(,"thinking_token_budget":1)"), 26); // no budget: the splitter alone
        const Scripted g = run_script(tok, "gemma4", true, body, {kChannel, kThought, kNl, kA, kA});
        check(g.prepared && g.prompt == PromptReasoning::None,
              "gemma4 tool continuation after a whitespace-only earlier thought: state None (" + g.error + ")");
        check(g.r.full_reasoning == "aa" && g.r.full_content.empty(),
              "gemma4 tool continuation after a whitespace-only earlier thought: the new thought block is reasoning "
              "(reasoning='" + g.r.full_reasoning + "' content='" + g.r.full_content + "')");
    }
    {
        // Thinking off with a forced tool call: the template renders the prefill right after the empty block.
        const std::string body = R"({"messages":[{"role":"user","content":"Hi"}],
          "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{}}}}],
          "tool_choice":"required","chat_template_kwargs":{"enable_thinking":false}})";
        check(run_script(tok, "qwen4_moe", true, body, {}).prompt == PromptReasoning::Closed,
              "qwen4 thinking off + tool_choice required: the empty block before the prefill is Closed");
        ChatTemplateOptions off;
        off.enable_thinking = false;
        off.effort = ThinkEffort::Off;
        check(tok.prompt_reasoning("gemma4", tok.encode_chat("gemma4", {ChatMessage{"user", "Hi", ""}}, off)) ==
                  PromptReasoning::Closed,
              "gemma4 one-shot thinking off still ends at <channel|>: Closed");
    }

    // gemma4_text checkpoints are the gemma4 family: the channel block, not <think>.
    check(canonical_model_family("gemma4_text") == "gemma4" && canonical_model_family("gemma4_unified") == "gemma4" &&
              canonical_model_family("qwen4_moe") == "qwen4_moe",
          "gemma4_text and gemma4_unified normalise to gemma4");
    const xe2::ReasoningBlock b = tok.reasoning_block(canonical_model_family("gemma4_text"));
    check(b.open_id == kChannel && b.close_id == kChannelEnd && b.open_tail == 2 && b.reopens,
          "gemma4_text: <|channel>thought\\n / <channel|> block");
}

} // namespace

int main() {
    const Tokenizer tok = make_tokenizer(true);
    const Tokenizer plain = make_tokenizer(false);
    test_block_tokens(tok, plain);
    for (const Family& f : kFamilies) test_family(tok, f);
    test_thinking_off_gemma_reopen(tok);
    test_no_reasoning_vocabulary(plain);
    test_server_default(tok, plain);
    test_state_from_prompt_ids(tok, make_tokenizer(true, /*gemma_native=*/true));
    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
