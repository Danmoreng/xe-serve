// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for the prompt reasoning state (Tokenizer::prompt_reasoning) and the
// reasoning/content splitter that the HTTP server and CLI feed generated text through.
//
// Regression (PR #41): with --no-think (or enable_thinking=false / reasoning_effort=off) the qwen3_5
// template already closes an empty block ("<think>\n\n</think>\n\n"). A "<think>" the model emits
// anyway used to open a reasoning block that never closed, so every token went to
// reasoning_content and `content` came back empty.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_reasoning_splitter_cpu.cpp src/tokenizer.cpp -o /tmp/test_reasoning_splitter_cpu
//   /tmp/test_reasoning_splitter_cpu
#include "tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <unistd.h>
#include <vector>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) ++g_pass;                                               \
        else { ++g_fail; std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

struct Run {
    std::string reasoning, content;
    std::vector<ReasoningDelta> deltas; // one per pushed piece, then finish()
};

static Run feed(const std::string& family, PromptReasoning prompt, std::initializer_list<std::string> pieces) {
    Tokenizer::ReasoningSplitter s(family, prompt);
    Run r;
    for (const auto& p : pieces) r.deltas.push_back(s.push(-1, p));
    r.deltas.push_back(s.finish());
    for (const auto& d : r.deltas) {
        r.reasoning += d.reasoning;
        r.content += d.content;
    }
    return r;
}

// Token-level feed: each piece carries its token id (-1 = ordinary text), as the HTTP server passes them.
static Run feed_ids(PromptReasoning prompt, int32_t tool_id, std::initializer_list<std::pair<int32_t, std::string>> pieces) {
    Tokenizer::ReasoningSplitter s("qwen4_moe", prompt);
    s.set_tool_call_token(tool_id);
    Run r;
    for (const auto& [id, p] : pieces) r.deltas.push_back(s.push(id, p));
    r.deltas.push_back(s.finish());
    for (const auto& d : r.deltas) {
        r.reasoning += d.reasoning;
        r.content += d.content;
    }
    return r;
}

static ChatTemplateOptions thinking_opts(bool enable, ThinkEffort effort) {
    ChatTemplateOptions o;
    o.enable_thinking = enable;
    o.effort = effort;
    return o;
}

// A vocabulary with every family's reasoning tags as control tokens, and "thought" + newline as text so the Gemma-4
// "<|channel>thought\n" header encodes and decodes (byte-level: "Ċ" = newline).
static Tokenizer tagged_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-reasoning-tags-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"h":0,"i":1,"Ċ":3,"t":20,"o":22,"u":23,"g":24,"th":25,"tho":26,"thou":27,
        "thoug":28,"though":29,"thought":30},
        "merges":["t h","th o","tho u","thou g","thoug h","though t"]},
      "added_tokens":[{"id":10,"content":"<|im_start|>","special":true},{"id":11,"content":"<|im_end|>","special":true},
        {"id":12,"content":"<think>","special":true},{"id":13,"content":"</think>","special":true},
        {"id":14,"content":"<|channel>","special":true},{"id":15,"content":"<channel|>","special":true},
        {"id":16,"content":"<|content_thinking|>","special":true},{"id":17,"content":"<|content_text|>","special":true}]
    })";
    Tokenizer tok;
    CHECK(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    return tok;
}

// The state a one-message chat prompt rendered with `opt` leaves the model in, read from its token ids.
static PromptReasoning state(const Tokenizer& tok, const std::string& fam, const ChatTemplateOptions& opt) {
    return tok.prompt_reasoning(fam, tok.encode_chat(fam, {{"user", "hi"}}, opt));
}

static void test_no_think_regression() {
    const Tokenizer tok; // built-in templates render without a loaded vocabulary
    const Tokenizer tagged = tagged_tokenizer();
    const ChatTemplateOptions off = thinking_opts(false, ThinkEffort::Off);
    const std::vector<ChatMessage> msgs{{"user", "Say hello"}};
    for (const char* fam : {"qwen3_5", "qwen3_5_text", "qwen3_next"}) {
        CHECK(tok.apply_chat_template(fam, msgs, off).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        CHECK(state(tagged, fam, off) == PromptReasoning::Closed);
    }

    // The reported failure: the model ignores the closed block, opens another one and never closes it
    // (max_tokens ends the turn). Before the fix every piece went to reasoning and content was "".
    const Run unclosed = feed("qwen3_5", PromptReasoning::Closed,
                              {"<think>", "\n", "Thinking Process:", "\n1. Greet", " the user."});
    CHECK(unclosed.reasoning.empty());
    CHECK(unclosed.content == "Thinking Process:\n1. Greet the user.");
    // Same stream when the prompt had no block (the state the splitter used to start in): reasoning.
    const Run old_state = feed("qwen3_5", PromptReasoning::None,
                               {"<think>", "\n", "Thinking Process:", "\n1. Greet", " the user."});
    CHECK(old_state.content.empty() && old_state.reasoning == "\nThinking Process:\n1. Greet the user.");

    // The model repeats the empty block: no "<think>\n\n</think>" prefix in content, no blank reasoning.
    const Run empty_block = feed("qwen3_5", PromptReasoning::Closed, {"<think>", "\n\n", "</think>", "\n\n", "Hello", "!"});
    CHECK(empty_block.content == "Hello!");
    CHECK(empty_block.reasoning.empty());

    // The model opens and closes a real block: it is still reasoning, released once it closes.
    const Run closed = feed("qwen3_5", PromptReasoning::Closed, {"<think>", "\nplan", "\n", "</think>", "\n\n", "Hi"});
    CHECK(closed.reasoning == "\nplan\n" && closed.content == "Hi");
    CHECK(closed.deltas[1].reasoning.empty() && closed.deltas[2].reasoning.empty()); // held until </think>
    CHECK(closed.deltas[3].reasoning == "\nplan\n");

    // A model that follows the template streams content piece by piece, exactly as with no block.
    const Run plain = feed("qwen3_5", PromptReasoning::Closed, {"Hel", "lo", " world"});
    const Run plain_none = feed("qwen3_5", PromptReasoning::None, {"Hel", "lo", " world"});
    CHECK(plain.content == "Hello world" && plain.reasoning.empty());
    CHECK(plain.deltas.size() == plain_none.deltas.size());
    for (size_t i = 0; i < plain.deltas.size() && i < plain_none.deltas.size(); ++i)
        CHECK(plain.deltas[i].content == plain_none.deltas[i].content);
    CHECK(plain.deltas[0].content == "Hel"); // streamed, not held

    // Request-level switches resolve to the same Closed prompt as --no-think.
    CHECK(state(tagged, "qwen3_5", thinking_opts(true, ThinkEffort::Off)) == PromptReasoning::Closed);
    CHECK(state(tagged, "qwen3_5", thinking_opts(false, ThinkEffort::High)) == PromptReasoning::Closed);
}

static void test_thinking_on() {
    CHECK(state(tagged_tokenizer(), "qwen3_5", thinking_opts(true, ThinkEffort::High)) == PromptReasoning::Open);
    // Reasoning streams piece by piece; the answer follows </think> without its leading newlines.
    const Run r = feed("qwen3_5", PromptReasoning::Open, {"Let me", " think.", "</think>", "\n\n", "Answer", "."});
    CHECK(r.reasoning == "Let me think." && r.content == "Answer.");
    CHECK(r.deltas[0].reasoning == "Let me" && r.deltas[1].reasoning == " think.");
    // max_tokens inside the block: what was generated stays reasoning.
    const Run cut = feed("qwen3_5", PromptReasoning::Open, {"Let me", " think"});
    CHECK(cut.reasoning == "Let me think" && cut.content.empty());
}

static void test_tag_edges() {
    // End tag split across pieces, in Open and in held (Closed) blocks.
    const Run open = feed("qwen3_5", PromptReasoning::Open, {"a</th", "ink>b"});
    CHECK(open.reasoning == "a" && open.content == "b");
    const Run held = feed("qwen3_5", PromptReasoning::Closed, {"<thi", "nk>a</", "think", ">b"});
    CHECK(held.reasoning == "a" && held.content == "b");
    // Text before a model-opened block stays content; the unclosed block joins it.
    const Run before = feed("qwen3_5", PromptReasoning::Closed, {"Sure. ", "<think>", "\nmore"});
    CHECK(before.content == "Sure. more" && before.reasoning.empty());
    // After the reasoning phase ends, later tags are plain content (unchanged behaviour).
    const Run after = feed("qwen3_5", PromptReasoning::Closed, {"<think>x</think>", "y <think> z"});
    CHECK(after.reasoning == "x" && after.content == "y <think> z");
    // A partial start tag at the end of the stream is content.
    const Run partial = feed("qwen3_5", PromptReasoning::Closed, {"x <thi"});
    CHECK(partial.content == "x <thi" && partial.reasoning.empty());
    // Empty pieces and an empty stream produce nothing.
    const Run empty = feed("qwen3_5", PromptReasoning::Closed, {"", ""});
    CHECK(empty.content.empty() && empty.reasoning.empty());
    // Other families use their own tags.
    const Run gemma = feed("gemma4", PromptReasoning::Closed, {"<|channel>thought\n", "plan"});
    CHECK(gemma.content == "plan" && gemma.reasoning.empty());
    const Run gemma_closed = feed("gemma4", PromptReasoning::Closed, {"<|channel>thought\nplan<channel|>", "ok"});
    CHECK(gemma_closed.reasoning == "plan" && gemma_closed.content == "ok");

    // Gemma-4 thought-channel markers are structural: repeated blocks are reasoning again, and neither
    // complete nor split control tags leak into content. Qwen/DeepSeek keep the terminal contract above.
    const Run second_block = feed("gemma4", PromptReasoning::Closed,
                                  {"<|channel>thought\nfirst<channel|>", "<|channel>thought\nsecond<channel|>", "done"});
    CHECK(second_block.reasoning == "firstsecond");
    CHECK(second_block.content == "done");
    const Run empty_repeats = feed("gemma4", PromptReasoning::Closed,
                                   {"<|channel>thought\nfirst<channel|>", "<|channel>thought\n<channel|>",
                                    "<|channel>thought\n<channel|>", "done"});
    CHECK(empty_repeats.reasoning == "first");
    CHECK(empty_repeats.content == "done");
    const Run split_repeat = feed("gemma4", PromptReasoning::Closed,
                                  {"<|channel>thought\nfirst<channel|>", "ok", "<|chan", "nel>thought\nsec", "ond<chan", "nel|>", "done"});
    CHECK(split_repeat.reasoning == "firstsecond");
    CHECK(split_repeat.content == "okdone");
    const Run inline_repeat = feed("gemma4", PromptReasoning::Closed,
                                   {"<|channel>thought\nfirst<channel|>", "answer <|channel>thought\nsecond<channel|> done"});
    CHECK(inline_repeat.reasoning == "firstsecond");
    CHECK(inline_repeat.content == "answer  done");
    const Run orphan_close = feed("gemma4", PromptReasoning::Closed, {"answer", "<channel|>", " still answer"});
    CHECK(orphan_close.reasoning.empty());
    CHECK(orphan_close.content == "answer still answer");
    // Control markers are single special tokens, so a held "<" at end of stream is answer text.
    const Run trailing = feed("gemma4", PromptReasoning::Closed, {"operator <"});
    CHECK(trailing.content == "operator <" && trailing.reasoning.empty());
}

// #48: with tools, a <tool_call> token inside the reasoning block ends it,
// and the token is passed on as content so the tool-call parser sees the call.
static void test_tool_call_ends_reasoning() {
    constexpr int32_t TC = 248058;
    const std::string body = "\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n";
    // Open prompt, no </think>: reasoning stops at the call, the call is content.
    const Run open = feed_ids(PromptReasoning::Open, TC, {{-1, "Let me check"}, {-1, " the weather.\n"},
                                                         {TC, "<tool_call>"}, {-1, body}, {-1, "</tool_call>"}});
    CHECK(open.reasoning == "Let me check the weather.\n");
    CHECK(open.content == "<tool_call>" + body + "</tool_call>");
    CHECK(open.deltas[2].reasoning.empty() && open.deltas[2].content == "<tool_call>");
    // Without the tool token (no tools in the request) nothing changes: it all stays reasoning.
    const Run off = feed_ids(PromptReasoning::Open, -1, {{-1, "plan "}, {TC, "<tool_call>"}, {-1, body}});
    CHECK(off.reasoning == "plan <tool_call>" + body && off.content.empty());
    // Only the special token counts: the same text spelled as ordinary tokens stays reasoning.
    const Run text = feed_ids(PromptReasoning::Open, TC, {{-1, "I will emit "}, {-1, "<tool_call>"}, {-1, " next"}});
    CHECK(text.reasoning == "I will emit <tool_call> next" && text.content.empty());
    // A partial end tag held back at the call boundary is reasoning text, not lost.
    const Run partial = feed_ids(PromptReasoning::Open, TC, {{-1, "a</th"}, {TC, "<tool_call>"}});
    CHECK(partial.reasoning == "a</th" && partial.content == "<tool_call>");
    // A </think> the model still emits after the call is dropped; other text after it is content.
    const Run late = feed_ids(PromptReasoning::Open, TC, {{-1, "plan"}, {TC, "<tool_call>"}, {-1, body},
                                                         {-1, "</tool_call>"}, {-1, "</think>"}, {-1, "\n"}});
    CHECK(late.reasoning == "plan" && late.content == "<tool_call>" + body + "</tool_call>\n");
    // The normal order (</think> first) is unchanged.
    const Run normal = feed_ids(PromptReasoning::Open, TC, {{-1, "plan"}, {-1, "</think>"}, {-1, "\n\n"},
                                                           {TC, "<tool_call>"}, {-1, body}});
    CHECK(normal.reasoning == "plan" && normal.content == "<tool_call>" + body);
    // A call straight after the prompt's <think> carries no reasoning.
    const Run direct = feed_ids(PromptReasoning::Open, TC, {{TC, "<tool_call>"}, {-1, body}});
    CHECK(direct.reasoning.empty() && direct.content == "<tool_call>" + body);
    // Closed prompt, model-opened block: the held reasoning is released at the call; a blank block is dropped.
    const Run held = feed_ids(PromptReasoning::Closed, TC, {{-1, "<think>"}, {-1, "\nplan\n"}, {TC, "<tool_call>"}});
    CHECK(held.reasoning == "\nplan\n" && held.content == "<tool_call>");
    const Run blank = feed_ids(PromptReasoning::Closed, TC, {{-1, "<think>"}, {-1, "\n\n"}, {TC, "<tool_call>"}});
    CHECK(blank.reasoning.empty() && blank.content == "<tool_call>");
    // Outside a reasoning block the token is ordinary content.
    const Run none = feed_ids(PromptReasoning::None, TC, {{-1, "Sure. "}, {TC, "<tool_call>"}});
    CHECK(none.reasoning.empty() && none.content == "Sure. <tool_call>");
}

// prompt_reasoning, read from the token ids, must agree with the generation prompt text each template renders.
static void check_family(const Tokenizer& tok, const std::string& fam, bool thinking) {
    const std::vector<ChatMessage> msgs{{"user", "hi"}};
    ChatTemplateOptions opt = thinking_opts(thinking, thinking ? ThinkEffort::High : ThinkEffort::Off);
    ChatTemplateOptions no_gen = opt;
    no_gen.add_generation_prompt = false;
    const std::string full = tok.apply_chat_template(fam, msgs, opt);
    const std::string head = tok.apply_chat_template(fam, msgs, no_gen);
    CHECK(full.starts_with(head));
    const std::string gen = full.substr(head.size());
    const Tokenizer::ReasoningSplitter tags(fam, PromptReasoning::None);
    const size_t open_at = gen.find(tags.start_tag());
    const PromptReasoning got = state(tok, fam, opt);
    PromptReasoning want = PromptReasoning::None;
    if (open_at != std::string::npos)
        want = gen.find(tags.end_tag(), open_at + tags.start_tag().size()) != std::string::npos ? PromptReasoning::Closed
                                                                                               : PromptReasoning::Open;
    if (got != want) std::fprintf(stderr, "  family %s thinking=%d: state %d, prompt says %d\n", fam.c_str(), thinking, (int)got, (int)want);
    CHECK(got == want);
    // Open: only whitespace follows the start tag, so generation begins inside the block.
    CHECK(want != PromptReasoning::Open ||
          gen.find_first_not_of(" \n", open_at + tags.start_tag().size()) == std::string::npos);
    no_gen.enable_thinking = thinking;
    CHECK(state(tok, fam, no_gen) == PromptReasoning::None);
}

static void test_family_matrix() {
    const Tokenizer tagged = tagged_tokenizer();
    for (const char* fam : {"gemma4", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4",
                            "qwen3_5", "qwen3_5_text", "qwen3_next", "inkling2", "inkling2_loop", "llama"})
        for (bool thinking : {true, false}) check_family(tagged, fam, thinking);

    // Generic ChatML depends on the vocabulary: build one with <|im_start|> and <think>.
    const auto dir = std::filesystem::temp_directory_path() / ("xe-reasoning-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"h":0,"i":1},"merges":[]},
      "added_tokens":[{"id":2,"content":"<|im_start|>","special":true},{"id":3,"content":"<|im_end|>","special":true},
        {"id":4,"content":"<think>","special":true},{"id":5,"content":"</think>","special":true}]
    })";
    Tokenizer chatml;
    CHECK(chatml.load(dir.string()));
    std::filesystem::remove_all(dir);
    for (const char* fam : {"qwen3", "qwen2"})
        for (bool thinking : {true, false}) check_family(chatml, fam, thinking);
    CHECK(state(chatml, "qwen3", thinking_opts(false, ThinkEffort::Off)) == PromptReasoning::Closed);
    CHECK(state(chatml, "qwen2", thinking_opts(false, ThinkEffort::Off)) == PromptReasoning::None);
}

static void test_reasoning_tokens_edges() {
    // 1) Empty reasoning blocks must report 0 reasoning tokens (no 0 -> 1 inflation).
    {
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Open);
        std::string r, c;
        auto push = [&](int32_t id, const std::string& p, int u) {
            auto d = s.push(id, p, u);
            r += d.reasoning;
            c += d.content;
        };
        push(13, "</think>", 0);
        push(0, "hi", 1);
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r.empty() && c == "hi" && s.reasoning_tokens() == 0);
    }
    {
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Closed);
        std::string r, c;
        for (const auto& [p, u] : std::initializer_list<std::pair<std::string, int>>{
                 {"<think>", 0}, {"\n\n", 1}, {"</think>", 0}, {"\n\n", 1}, {"hi", 1}}) {
            auto d = s.push(-1, p, u);
            r += d.reasoning;
            c += d.content;
        }
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r.empty() && c == "hi" && s.reasoning_tokens() == 0);
    }
    {
        // Single piece containing empty <think></think> followed by answer.
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::None);
        std::string r, c;
        auto d = s.push(-1, "<think></think>hi", 1);
        auto tail = s.finish();
        r = d.reasoning + tail.reasoning;
        c = d.content + tail.content;
        CHECK(r.empty() && c == "hi" && s.reasoning_tokens() == 0);
    }

    // 2) Single piece spanning </think> ("hello", " world</think>ans"): both pieces carried reasoning.
    {
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Open);
        std::string r, c;
        for (const char* p : {"hello", " world</think>ans"}) {
            auto d = s.push(-1, p, 1);
            r += d.reasoning;
            c += d.content;
        }
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r == "hello world" && c == "ans");
        CHECK(s.reasoning_tokens() == 2);
    }

    // 3) Split partial </think> across pieces ("a</th", "ink>b"): token 0 emitted "a" before the close tag.
    {
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Open);
        std::string r, c;
        for (const char* p : {"a</th", "ink>b"}) {
            auto d = s.push(-1, p, 1);
            r += d.reasoning;
            c += d.content;
        }
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r == "a" && c == "b");
        CHECK(s.reasoning_tokens() == 1);
    }

    // 4) Split partial </think> where second token is purely tag prefix ("<", "</th", "ink>b"): only token 0 is reasoning.
    {
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Open);
        std::string r, c;
        for (const char* p : {"<", "</th", "ink>b"}) {
            auto d = s.push(-1, p, 1);
            r += d.reasoning;
            c += d.content;
        }
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r == "<" && c == "b");
        CHECK(s.reasoning_tokens() == 1);
    }

    // 5) Gemma-4 split <channel|> ("a<chan", "nel|>b") credits token 0 accurately.
    {
        Tokenizer::ReasoningSplitter s("gemma4", PromptReasoning::Open);
        std::string r, c;
        for (const char* p : {"a<chan", "nel|>b"}) {
            auto d = s.push(-1, p, 1);
            r += d.reasoning;
            c += d.content;
        }
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        CHECK(r == "a" && c == "b");
        CHECK(s.reasoning_tokens() == 1);
    }

    // 6) Compare O(1) splitter count against tagged_tokenizer().encode(full_reasoning) on clean tokens and empty reasoning.
    {
        const Tokenizer tok = tagged_tokenizer();
        Tokenizer::ReasoningSplitter s("qwen4", PromptReasoning::Open);
        std::string r, c;
        const std::vector<int32_t> thought_ids = tok.encode("thought", /*add_bos=*/false, /*allow_special=*/false);
        for (int32_t tid : thought_ids) {
            auto d = s.push(tid, tok.decode_token_raw(tid), 1);
            r += d.reasoning;
            c += d.content;
        }
        auto close_d = s.push(13, "</think>", 0);
        r += close_d.reasoning;
        c += close_d.content;
        auto ans_d = s.push(0, "h", 1);
        r += ans_d.reasoning;
        c += ans_d.content;
        auto tail = s.finish();
        r += tail.reasoning;
        c += tail.content;
        const int enc_n = (int)tok.encode(r, /*add_bos=*/false, /*allow_special=*/false).size();
        CHECK(r == "thought" && c == "h");
        CHECK(s.reasoning_tokens() == enc_n && enc_n == (int)thought_ids.size());
    }
}

int main() {
    const struct { const char* name; void (*fn)(); } sections[] = {
        {"--no-think: closed prompt keeps the answer in content", test_no_think_regression},
        {"thinking on: open prompt streams reasoning, then content", test_thinking_on},
        {"tag edges: split tags, text around blocks, other families", test_tag_edges},
        {"tool call inside the reasoning block ends it (#48)", test_tool_call_ends_reasoning},
        {"family matrix: prompt_reasoning matches the rendered prompt", test_family_matrix},
        {"reasoning_tokens O(1) edges: empty, spanning </think>, split close, encode parity", test_reasoning_tokens_edges},
    };
    for (const auto& s : sections) {
        const int before = g_fail;
        s.fn();
        std::printf("%s: %s\n", g_fail == before ? "PASS" : "FAIL", s.name);
    }
    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
