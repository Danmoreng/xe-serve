// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for Issue #46: images inside role="tool" messages.
//
// The chat request goes through the real OpenAI request parser (prepare_openai_request) with a stub
// vision probe, then the rendered prompt is checked against the vision encoder's M-RoPE alignment
// (compute_mrope_positions), which is where the bug surfaced as an HTTP 500:
//   "Provided image count (2) does not match <|image_pad|> spans in prompt (1)".
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_tool_vision_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_tool_vision_cpu
//   /tmp/test_tool_vision_cpu
#include "../src/http_server.cpp"
#include "qwen4_vision.hpp"

#include <cstdio>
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

constexpr int32_t kVisionStart = 248053;
constexpr int32_t kVisionEnd = 248054;
constexpr int32_t kImagePad = 248056;

// Image payloads: the stub probe sizes the grid from the decoded byte count, so each image has a
// distinct <|image_pad|> run length and a misordered image is visible in the prompt.
const char* kImg4 = "data:image/png;base64,AAAA";     // 3 bytes  -> grid 4x4 -> 4 pads
const char* kImg6 = "data:image/png;base64,AAAAAAAA"; // 6 bytes  -> grid 4x6 -> 6 pads
const char* kImg9 = "data:image/png;base64,AAAAAAAAAAAA"; // 9 bytes -> grid 6x6 -> 9 pads

Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-tool-vision-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]},
      "added_tokens":[
        {"id":248044,"content":"<|im_start|>","special":true},{"id":248045,"content":"<|im_end|>","special":true},
        {"id":248053,"content":"<|vision_start|>","special":true},{"id":248054,"content":"<|vision_end|>","special":true},
        {"id":248056,"content":"<|image_pad|>","special":true}]
    })";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok && tok.token_to_id("<|image_pad|>") == kImagePad, "fixture: tokenizer with Qwen4 vision tokens loads");
    return tok;
}

HttpServerConfig make_cfg(const std::string& family) {
    HttpServerConfig cfg;
    cfg.model_family = family;
    cfg.max_seq = 1 << 16;
    cfg.vision = true;
    cfg.vision_probe = [](const uint8_t*, size_t n, int& gh, int& gw, int& nt, std::string&) {
        gh = n == 9 ? 6 : 4;
        gw = n == 3 ? 4 : 6;
        nt = (gh / 2) * (gw / 2);
        return true;
    };
    return cfg;
}

struct Outcome {
    bool ok = false;
    std::string error;
    std::vector<int> pad_runs;    // length of each <|image_pad|> run, in prompt order
    std::vector<int> image_pads;  // num_tokens of each request image, in the order handed to the encoder
    bool mrope_ok = false;
    std::string mrope_error;
};

Outcome run(const Tokenizer& tok, const HttpServerConfig& cfg, const std::string& messages_json) {
    Outcome o;
    PreparedChat p;
    PrepError e;
    const JsonVal body = JsonParser::parse(R"({"enable_thinking":false,"messages":)" + messages_json + "}");
    o.ok = prepare_openai_request(cfg, tok, body, /*is_chat=*/true, /*count_only=*/false, p, e);
    o.error = e.message;
    if (!o.ok) return o;
    const auto& ids = p.greq.prompt_ids;
    for (size_t i = 0; i < ids.size();) {
        if (ids[i] != kImagePad) { ++i; continue; }
        size_t j = i;
        while (j < ids.size() && ids[j] == kImagePad) ++j;
        const bool framed = i > 0 && ids[i - 1] == kVisionStart && j < ids.size() && ids[j] == kVisionEnd;
        o.pad_runs.push_back(framed ? (int)(j - i) : -1);
        i = j;
    }
    std::vector<std::pair<int, int>> grids;
    for (const auto& img : p.greq.images) {
        o.image_pads.push_back(img.num_tokens);
        grids.emplace_back(img.grid_h, img.grid_w);
    }
    xe2::Qwen4MRoPEPlan plan;
    o.mrope_ok = xe2::vision::compute_mrope_positions(ids, grids, plan, o.mrope_error);
    return o;
}

std::string image_part(const char* uri) {
    return std::string(R"({"type":"image_url","image_url":{"url":")") + uri + R"("}})";
}
std::string text_part(const char* t) { return std::string(R"({"type":"text","text":")") + t + R"("})"; }

const char* kCall = R"({"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"shot","arguments":"{}"}}]})";
const char* kCall2 = R"({"role":"assistant","content":"","tool_calls":[)"
                     R"({"id":"call_1","type":"function","function":{"name":"shot","arguments":"{}"}},)"
                     R"({"id":"call_2","type":"function","function":{"name":"shot","arguments":"{}"}}]})";

void test_issue46_cases(const Tokenizer& tok) {
    const auto cfg = make_cfg("qwen4_moe");
    using V = std::vector<int>;

    // Case 1: image in the user message only.
    auto o = run(tok, cfg, "[{\"role\":\"user\",\"content\":[" + image_part(kImg4) + "," + text_part("a") + "]}]");
    check(o.ok && o.pad_runs == V{4} && o.image_pads == V{4} && o.mrope_ok,
          "case 1: user image -> 1 framed <|image_pad|> run, 1 image, M-RoPE aligns");

    // Case 2: user image + tool image (the Issue #46 failure: 2 images, 1 run before the fix).
    o = run(tok, cfg, "[{\"role\":\"user\",\"content\":[" + image_part(kImg4) + "," + text_part("a") + "]}," + kCall +
                          ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[" + image_part(kImg6) + "]}]");
    check(o.ok && o.pad_runs == V{4, 6} && o.image_pads == V{4, 6} && o.mrope_ok,
          "case 2: user + tool image -> 2 runs in order (4, 6), M-RoPE aligns" +
              (o.mrope_ok ? std::string() : " [" + o.mrope_error + "]"));

    // Case 3: image in the tool message only.
    o = run(tok, cfg, std::string("[{\"role\":\"user\",\"content\":\"a\"},") + kCall +
                          ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[" + image_part(kImg6) + "]}]");
    check(o.ok && o.pad_runs == V{6} && o.image_pads == V{6} && o.mrope_ok,
          "case 3: tool-only image -> 1 run, 1 image, M-RoPE aligns" +
              (o.mrope_ok ? std::string() : " [" + o.mrope_error + "]"));

    // Case 4a: text and images interleaved in one tool message, then a second consecutive tool turn.
    o = run(tok, cfg, std::string("[{\"role\":\"user\",\"content\":\"a\"},") + kCall2 +
                          ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[" + text_part("a") + "," +
                          image_part(kImg4) + "," + text_part("b") + "," + image_part(kImg6) + "," + text_part("c") +
                          "]},{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":[" + image_part(kImg9) + "]}]");
    check(o.ok && o.pad_runs == V{4, 6, 9} && o.image_pads == V{4, 6, 9} && o.mrope_ok,
          "case 4a: interleaved tool images + consecutive tool turn -> 3 runs (4, 6, 9), M-RoPE aligns");

    // Case 4b: tool turns sent out of tool_calls order. The template reorders them to match
    // tool_calls[].id; request images must follow, or image N meets image M's pad run.
    o = run(tok, cfg, std::string("[{\"role\":\"user\",\"content\":\"a\"},") + kCall2 +
                          ",{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":[" + image_part(kImg9) + "]}" +
                          ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[" + image_part(kImg4) + "]}]");
    check(o.ok && o.pad_runs == V{4, 9} && o.image_pads == V{4, 9} && o.mrope_ok,
          "case 4b: reordered tool turns -> images follow the rendered order (4, 9), M-RoPE aligns");

    // Case 6a: an image in an assistant message is not rendered by the Qwen4 template -> HTTP 400 text.
    o = run(tok, cfg, "[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":[" + image_part(kImg4) +
                          "]},{\"role\":\"user\",\"content\":\"b\"}]");
    check(!o.ok && o.error == "messages[1]: image content is not supported in 'assistant' messages for model family 'qwen4_moe'",
          "case 6a: assistant image fails closed before the vision encoder (" + o.error + ")");

    // Case 6b: vision disabled -> the parser rejects the image part in a tool message too.
    auto text_cfg = cfg;
    text_cfg.vision = false;
    text_cfg.vision_probe = nullptr;
    o = run(tok, text_cfg, std::string("[{\"role\":\"user\",\"content\":\"a\"},") + kCall +
                               ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[" + image_part(kImg4) + "]}]");
    check(!o.ok && o.error.find("is not supported (this server is text only)") != std::string::npos,
          "case 6b: vision off -> tool image rejected as a client error (" + o.error + ")");
}

ChatMessage image_msg(const std::string& role, int pads) {
    ChatMessage m{role, "x"};
    m.parts = {{ChatContentPart::Kind::Text, "x", 0}, {ChatContentPart::Kind::Image, "", pads}};
    return m;
}

void test_templates(const Tokenizer& tok) {
    // Case 5: a text-only tool message renders byte-identically to the pre-fix template.
    const Tokenizer bare;
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    opt.effort = ThinkEffort::Off;
    ChatMessage tool{"tool", "{\"ok\":true}"};
    tool.tool_call_id = "call_1";
    ChatMessage call{"assistant", ""};
    call.tool_calls = {{"call_1", "shot", "{}"}};
    const std::vector<ChatMessage> text_only{{"user", "hi"}, call, tool};
    check(bare.apply_chat_template("qwen4_moe", text_only, opt) ==
              "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
              "<|im_start|>user\nhi<|im_end|>\n"
              "<|im_start|>assistant\n<think></think><tool_call>\n<function=shot>\n</function>\n</tool_call><|im_end|>\n"
              "<|im_start|>tool\n{\"ok\":true}\n<|im_end|>\n"
              "<|im_start|>assistant\n<think></think>",
          "case 5: text-only qwen4 tool turn is byte-identical to the pre-fix render");
    check(bare.apply_chat_template("qwen3_5", text_only, opt) ==
              "<|im_start|>user\nhi<|im_end|>\n"
              "<|im_start|>assistant\n<tool_call>\n{\"name\":\"shot\",\"arguments\":{}}\n</tool_call><|im_end|>\n"
              "<|im_start|>user\n<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n",
          "case 5: text-only qwen3_5 tool turn is byte-identical to the pre-fix render");

    // Rendered tool turn with images: the vision span sits inside the tool turn, text kept in order.
    ChatMessage img_tool = image_msg("tool", 2);
    img_tool.tool_call_id = "call_1";
    const std::vector<ChatMessage> with_image{{"user", "hi"}, call, img_tool};
    Tokenizer::ChatEncoding prior;
    Tokenizer::ChatReuse capture{nullptr, &prior};
    const auto original = tok.encode_chat("qwen4_moe", with_image, opt, &capture);
    Tokenizer::ChatReuse reuse{&prior};
    auto changed = with_image;
    changed.back().parts.back().num_image_tokens = 6;
    auto matches_full = [&] {
        auto actual = tok.encode_chat("qwen4_moe", changed, opt, &reuse);
        return actual == tok.encode_chat("qwen4_moe", changed, opt) && actual != original;
    };
    check(matches_full() && reuse.reused_tokens > 0 && reuse.reused_tokens < original.size(),
          "a different image pad count ends reuse at the direct span");
    changed = with_image;
    changed[0].content = "abc<|image_pad|>";
    check(matches_full(), "edited user text with a literal control token is re-encoded as plain text");
    changed = with_image;
    changed[1].tool_calls[0].arguments_json = R"({"a":"abc"})";
    check(matches_full(), "changed tool arguments invalidate the suffix");
    check(tok.encode_chat("qwen4_moe", with_image, opt, &reuse) == original &&
              reuse.reused_tokens == original.size(), "branches leave the original encoding intact");

    const std::string rendered = bare.apply_chat_template("qwen4_moe", with_image, opt);
    check(rendered.find("<|im_start|>tool\nx<|vision_start|><|image_pad|><|image_pad|><|vision_end|>\n<|im_end|>\n") !=
              std::string::npos,
          "qwen4 tool turn renders text + <|vision_start|><|image_pad|>x2<|vision_end|> inside the turn");
    for (const char* fam : {"qwen4", "qwen4_exp", "qwen4_moe_text", "qwen4_exp_text"}) {
        const auto ids = tok.encode_chat(fam, with_image, opt);
        check(std::ranges::count(ids, kImagePad) == 2 && std::ranges::count(ids, kVisionStart) == 1,
              std::string("tool image encodes to direct vision tokens for family ") + fam);
    }

    // Case 6c: every family and role whose template does not render images fails closed.
    for (const char* role : {"system", "user", "developer", "tool"}) {
        std::vector<ChatMessage> msgs{{"user", "hi"}};
        if (std::string(role) == "tool") msgs.push_back(call);
        msgs.push_back(image_msg(role, 2));
        if (std::string(role) == "tool") msgs.back().tool_call_id = "call_1";
        bool qwen4_ok = true;
        try { (void)tok.encode_chat("qwen4_moe", msgs, opt); } catch (const std::invalid_argument&) { qwen4_ok = false; }
        check(qwen4_ok, std::string("qwen4_moe renders images in '") + role + "' messages");
        for (const char* fam : {"qwen3_5", "qwen3_5_text", "qwen3_next", "qwen3", "gemma4", "inkling2", "llama"}) {
            if (std::string(role) == "tool" && (std::string(fam) == "inkling2")) continue; // no tool calling at all
            std::string err;
            try { (void)tok.encode_chat(fam, msgs, opt); } catch (const std::invalid_argument& ex) { err = ex.what(); }
            check(err.find("image content is not supported in '" + std::string(role) + "' messages for model family '" +
                           fam + "'") != std::string::npos,
                  std::string("case 6c: ") + fam + " fails closed on an image in a '" + role + "' message");
        }
    }
    std::string err;
    try {
        (void)tok.encode_chat("qwen4_moe", {{"user", "hi"}, image_msg("assistant", 2)}, opt);
    } catch (const std::invalid_argument& ex) { err = ex.what(); }
    check(err == "messages[1]: image content is not supported in 'assistant' messages for model family 'qwen4_moe'",
          "case 6c: qwen4_moe fails closed on an assistant image with the message index");
}

} // namespace

int main() {
    const Tokenizer tok = make_tokenizer();
    test_issue46_cases(tok);
    test_templates(tok);
    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
