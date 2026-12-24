// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/json_mini.hpp"
#include "../src/structured_output.hpp"
#include "../src/sampler.hpp"
#include "../src/tokenizer.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <vector>
#include <unistd.h>

using namespace xe2;

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-structured-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"{":0,"}":1,"garbage":2,"\"x\":":3,"1":4,"-":5,"a":6,"\"":9,"\\u0041":10,"\\q":11,
        "</think>garbage":12,"</think>{":13,"</th":14,"ink>garbage":15,"ink>{":16,"</think> \n":19},"merges":[]},
      "added_tokens":[{"id":7,"content":"</think>","special":true},{"id":8,"content":"<eos>","special":true},
        {"id":17,"content":"<|content_thinking|>","special":true},{"id":18,"content":"<|content_text|>","special":true}]
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    const auto vocab = build_structured_vocabulary(tok);

    const auto object = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    StructuredOutput out(object, tok, vocab, true);
    std::vector<float> logits(tok.vocab_size());
    out.mask(logits.data(), logits.size(), {8});
    assert(std::isfinite(logits[2]) && !std::isfinite(logits[8]));
    out.accept(2);
    out.accept(7);
    out.mask(logits.data(), logits.size(), {8});
    assert(std::isfinite(logits[0]) && !std::isfinite(logits[2]));
    assert(!out.complete());
    out.accept(0);
    out.accept(3);
    out.accept(4);
    out.accept(1);
    assert(out.complete());
    std::ranges::fill(logits, 0.0f);
    out.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[0]) && std::isfinite(logits[8]));

    // A masked distribution without a finite logit must surface an error to the scheduler.
    std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
    Sampler greedy;
    bool no_token = false;
    try {
        sample_structured_target(greedy, logits.data(), (int)logits.size(), SamplingParams{}, &out, {8});
    } catch (const std::runtime_error&) {
        no_token = true;
    }
    assert(no_token);

    StructuredOutput joined(object, tok, vocab, true);
    std::ranges::fill(logits, 0.0f);
    joined.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[12]) && std::isfinite(logits[13]));
    assert(std::isfinite(logits[15]) && std::isfinite(logits[19]));
    joined.accept(13);
    joined.accept(1);
    assert(joined.complete());

    StructuredOutput split(object, tok, vocab, true);
    split.accept(14);
    std::ranges::fill(logits, 0.0f);
    split.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[15]) && std::isfinite(logits[16]));
    split.accept(16);
    split.accept(1);
    assert(split.complete());

    for (const char* family : {"inkling2", "inkling2_loop"}) {
        Tokenizer::ReasoningSplitter splitter(family, PromptReasoning::None);
        const int start = tok.token_to_id(splitter.start_tag());
        const int end = tok.token_to_id(splitter.end_tag());
        assert(start == 17 && end == 18);
        StructuredOutput inkling(object, tok, vocab, false, splitter.end_tag(), start);
        std::ranges::fill(logits, 0.0f);
        inkling.mask(logits.data(), logits.size(), {8});
        assert(std::isfinite(logits[start]) && std::isfinite(logits[0]) && !std::isfinite(logits[2]));
        inkling.accept(start);
        splitter.push(start, splitter.start_tag());
        inkling.accept(2);
        assert(splitter.push(2, "garbage").reasoning == "garbage");
        inkling.accept(end);
        splitter.push(end, splitter.end_tag());
        std::ranges::fill(logits, 0.0f);
        inkling.mask(logits.data(), logits.size(), {8});
        assert(!std::isfinite(logits[start]) && !std::isfinite(logits[2]) && std::isfinite(logits[0]));
        inkling.accept(0);
        inkling.accept(1);
        assert(inkling.complete() && splitter.push(1, "{}").content == "{}");
    }

    StructuredOutput syntax(object, tok, vocab, false);
    for (const char* good : {"{", " {\"value\": [true, null, -1.2e+3]}", R"({"key":"ü \uD83D\uDE02 \" \\"})"})
        assert(syntax.prefix_is_valid(good));
    for (const char* bad : {"[]", "{\"x\":01}", "{\"x\":1.}", "{\"x\":true,}", "{\"x\":\"\xff\"}"})
        assert(!syntax.prefix_is_valid(bad));

    const auto schema = [](std::string inner) {
        return parse_response_format(JsonParser::parse(
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"case","strict":true,"schema":)" +
            inner + "}}}"));
    };
    const auto strict = schema(R"({
        "type":"object","properties":{
            "a":{"$ref":"#/$defs/data"},"b":{"const":false},"c":{"oneOf":[{"type":"number"},{"type":"null"}]}
        },
        "required":["a","b","c"],"additionalProperties":false,
        "$defs":{"data":{"type":"array","items":{"anyOf":[{"enum":["a","b"]},{"type":"integer"}]}}}
    })");
    StructuredOutput nested(strict, tok, vocab, false);
    assert(nested.prefix_is_valid(R"({"a":["a",-3],"b":false,"c":0.5})"));
    assert(nested.prefix_is_valid(R"({"a":[],"b":false,"c":null})"));
    for (const char* bad : {R"({"a":[false],"b":false,"c":0})", R"({"a":[],"c":null})",
                            R"({"a":[],"b":true,"c":null})", R"({"a":[],"b":false,"c":null,"x":1})"})
        assert(!nested.prefix_is_valid(bad));
    const auto extra = schema(R"({"type":"object","additionalProperties":{"type":["string","null"]}})");
    StructuredOutput extra_out(extra, tok, vocab, false);
    assert(extra_out.prefix_is_valid(R"({"abc":null,"xyz":"word"})"));
    assert(!extra_out.prefix_is_valid(R"({"abc":23})"));
    assert(!extra_out.prefix_is_valid(R"({"abc":null,"abc":"second"})"));

    const auto free_then_close = schema(R"({"type":"string"})");
    StructuredOutput free_string(free_then_close, tok, vocab, false);
    free_string.accept(9);
    std::ranges::fill(logits, 0.0f);
    free_string.mask(logits.data(), logits.size(), {8});
    for (int id = 0; id < (int)tok.vocab_size(); ++id) {
        if (!tok.is_special_token(id))
            assert(std::isfinite(logits[id]) == free_string.prefix_is_valid(tok.decode_token_raw(id, true)));
    }
    assert(std::isfinite(logits[10]) && !std::isfinite(logits[11]));

    const auto exclusive = schema(R"({"oneOf":[{"enum":["a","x"]},{"enum":["b","x"]}]})");
    StructuredOutput exclusive_out(exclusive, tok, vocab, false);
    assert(exclusive_out.prefix_is_valid(R"("a")"));
    assert(!exclusive_out.prefix_is_valid(R"("x")"));
    assert(!exclusive_out.prefix_is_valid(R"("x)"));

    const auto nested_exclusive = schema(R"({
        "type":"object","properties":{
            "x":{"oneOf":[{"$ref":"#/$defs/left"},{"enum":["b","shared"]}]}
        },"required":["x"],"additionalProperties":false,
        "$defs":{"left":{"enum":["a","shared"]}}
    })");
    StructuredOutput nested_choice(nested_exclusive, tok, vocab, false);
    assert(nested_choice.prefix_is_valid(R"({"x":"b"})"));
    assert(!nested_choice.prefix_is_valid(R"({"x":"shared)"));

    for (const char* invalid : {R"({"pattern":"x"})", R"({"$ref":"https://example.test/x"})",
                                R"({"$defs":{"x":{"$ref":"#/$defs/x"}},"$ref":"#/$defs/x"})",
                                R"({"type":3})", R"({"oneOf":[{"const":"duplicate"},{"const":"duplicate"}]})", "false"}) {
        bool rejected = false;
        try { schema(invalid); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    // Issue #297: bounded JSON whitespace prevents infinite ws* loops while keeping compact and
    // pretty-printed JSON valid.
    const auto ws_schema = schema(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"],"additionalProperties":false})");
    StructuredOutput ws_out(ws_schema, tok, vocab, false);
    assert(ws_out.prefix_is_valid(R"({"a":1,"b":"hi"})"));
    assert(ws_out.prefix_is_valid(R"({"a": 1, "b": "hi"})"));
    assert(ws_out.prefix_is_valid("{\n  \"a\": 1,\n    \"b\": \"hi\"\n}"));
    assert(ws_out.prefix_is_valid("{\n                \"a\": 1, \"b\": \"hi\"}"));   // 16 spaces after newline: OK
    assert(!ws_out.prefix_is_valid("{\n                 \"a\": 1, \"b\": \"hi\"}")); // 17 spaces after newline: blocked
    assert(!ws_out.prefix_is_valid(R"({"a":  1})"));                  // 2+ inline spaces: blocked
    assert(!ws_out.prefix_is_valid("{\n\n\"a\": 1}"));                // repeated blank lines: blocked
    assert(ws_out.prefix_is_valid(R"({"a" : 1 ,"b" : "hi"})"));       // one space around ':' and before ',': OK
    assert(!ws_out.prefix_is_valid("{\"a\":\n1"));                    // line break after ':': blocked
    assert(!ws_out.prefix_is_valid("{\"a\"\n:"));                     // line break before ':': blocked
    assert(!ws_out.prefix_is_valid("{\"a\":1\n,"));                   // line break before ',': blocked

    // Bounded whitespace must not cost wide schemas their state budget: a pretty-printed document under a
    // 400-property schema completes, as it did with unbounded ws*. Driven token by token because the DFA
    // states are created by mask().
    {
        const auto wide_dir = std::filesystem::temp_directory_path() / ("xe-structured-wide-" + std::to_string(getpid()));
        std::filesystem::create_directory(wide_dir);
        std::ofstream(wide_dir / "tokenizer.json") << R"({
          "model":{"type":"BPE","vocab":{"{":0,"}":1,",":2,"\"f":3,"\":":4,"0":5,"1":6,"2":7,"3":8,"4":9,"5":10,
            "6":11,"7":12,"8":13,"9":14,"true":15," ":16,"\n":17,"  ":18},"merges":[]},
          "added_tokens":[{"id":19,"content":"<eos>","special":true}]
        })";
        Tokenizer wide_tok;
        assert(wide_tok.load(wide_dir.string()));
        std::filesystem::remove_all(wide_dir);
        std::string props, required;
        std::vector<int> document{0};
        for (int i = 0; i < 400; ++i) {
            const std::string key = "\"f" + std::to_string(i / 100) + std::to_string(i / 10 % 10) + std::to_string(i % 10) + "\"";
            props += (i ? "," : "") + key + R"(:{"type":"boolean"})";
            required += (i ? "," : "") + key;
            if (i) document.push_back(2);
            for (const int token : {17, 18, 3, 5 + i / 100, 5 + i / 10 % 10, 5 + i % 10, 4, 16, 15}) document.push_back(token);
        }
        document.push_back(17);
        document.push_back(1);
        const auto wide_schema = schema(R"({"type":"object","properties":{)" + props + R"(},"required":[)" + required +
                                        R"(],"additionalProperties":false})");
        StructuredOutput wide(wide_schema, wide_tok, build_structured_vocabulary(wide_tok), false);
        std::vector<float> row(wide_tok.vocab_size());
        for (const int token : document) {
            std::ranges::fill(row, 0.0f);
            wide.mask(row.data(), row.size(), {19});
            assert(std::isfinite(row[token]));
            wide.accept(token);
        }
        assert(wide.complete());
    }
}
