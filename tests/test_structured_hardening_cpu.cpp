// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// CPU-only regression: strict JSON Schema hardening (maxLength up to 1024, exact arbitrary-length
// integers, cyclic $ref/depth safety) plus tool argument fidelity through JSON round-trips.
#include "../src/json_mini.hpp"
#include "../src/structured_output.hpp"
#include "../src/tokenizer.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

namespace {

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

void test_exact_integers() {
    const std::string big = "1234567890123456789012345678901234567890";
    JsonVal v = JsonParser::parse(R"({"id":)" + big + R"(,"neg":-9007199254740993})");
    check(v.at("id").type == JsonVal::Number && v.at("id").is_int, "big integer parsed as integer");
    check(v.at("id").num_raw == big, "big integer keeps raw digits");
    check(json_stringify(v) == R"({"id":)" + big + R"(,"neg":-9007199254740993})", "stringify preserves exact big integer");
    check(json_stringify_py(v) == R"({"id": )" + big + R"(, "neg": -9007199254740993})", "python stringify preserves exact big integer");
    check(json_number_py(v.at("id")) == big, "python integer formatting exact");
    const JsonVal again = JsonParser::parse(json_stringify(v));
    check(again.at("id").num_raw == big, "round-trip of big integer is exact");

    // Strict accessors fail closed outside int64 instead of returning the saturated strtoll value.
    const JsonVal maxv = JsonParser::parse("9223372036854775807");
    const JsonVal minv = JsonParser::parse("-9223372036854775808");
    check(maxv.is_integral_number() && maxv.req_int("max") == std::numeric_limits<int64_t>::max(),
          "int64 max is a strict integer");
    check(minv.is_integral_number() && minv.req_int("min") == std::numeric_limits<int64_t>::min(),
          "int64 min is a strict integer");
    for (const char* raw : {"9223372036854775808", "-9223372036854775809", "123456789012345678901234567890"}) {
        const JsonVal over = JsonParser::parse(raw);
        check(!over.is_integral_number(), "integer token beyond int64 is not a strict integer");
        bool threw = false;
        try { (void)over.req_int("id"); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "req_int rejects integer token beyond int64");
    }
    check(!JsonParser::parse("1e19").is_integral_number(), "integral double beyond int64 is rejected");
    check(!JsonParser::parse("12.5").is_integral_number(), "fractional double is rejected");
    JsonVal built;
    built.type = JsonVal::Number;
    built.is_int = true;
    built.i64 = 7;
    check(built.is_integral_number() && built.req_int("built") == 7, "programmatic integer is accepted");
}

void test_max_length_grammar() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-schema-hardening-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"\"":1,"{":2,"}":3,":":4,"id":5,"abcd":6},"merges":[]},"added_tokens":[{"id":7,"content":"<eos>","special":true}]})";
    Tokenizer tok;
    check(tok.load(dir.string()), "load synthetic tokenizer");
    std::filesystem::remove_all(dir);
    const auto vocab = build_structured_vocabulary(tok);

    auto parse_schema = [](const std::string& inner) {
        return parse_response_format(JsonParser::parse(
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"case","strict":true,"schema":)" + inner + "}}}"));
    };
    auto maxlen = parse_schema(R"({"type":"string","maxLength":1024})");
    StructuredOutput out(maxlen, tok, vocab, false);
    std::string ok_str = "\"" + std::string(1024, 'a') + "\"";
    std::string too_long = "\"" + std::string(1025, 'a') + "\"";
    check(out.prefix_is_valid(ok_str), "maxLength 1024 accepts exactly 1024 chars");
    check(!out.prefix_is_valid(too_long), "maxLength 1024 rejects 1025 chars");
    check(out.prefix_is_valid("\"\""), "maxLength accepts empty string");

    // maxLength is enforced by the JSON schema matcher on completed documents as well.
    auto tool_schema = parse_schema(R"({"type":"object","properties":{"id":{"type":"integer","const":1234567890123456789012345678901234567890},"name":{"type":"string","maxLength":3}},"required":["id","name"],"additionalProperties":false})");
    StructuredOutput tool_out(tool_schema, tok, vocab, false);
    const std::string big = "1234567890123456789012345678901234567890";
    check(tool_out.prefix_is_valid(R"({"id":)" + big + R"(,"name":"abc"})"), "arbitrary integer const matches exactly");
    check(!tool_out.prefix_is_valid(R"({"id":1234567890123456789012345678901234567891,"name":"abc"})"), "different big integer rejected");
    check(!tool_out.prefix_is_valid(R"({"id":)" + big + R"(,"name":"abcd"})"), "maxLength rejects long tool argument");
    check(tool_out.prefix_is_valid(R"({"id":)" + big + R"(,"name":"a\"b"})"), "escapes count as one character");

    // String length counts Unicode code points, not UTF-8 bytes.
    auto u_schema = parse_schema(R"({"type":"string","maxLength":2})");
    StructuredOutput u_out(u_schema, tok, vocab, false);
    check(u_out.prefix_is_valid("\"\xC3\xA9\xC3\xA9\""), "maxLength counts two 2-byte code points as 2");
    check(!u_out.prefix_is_valid("\"\xC3\xA9\xC3\xA9\xC3\xA9\""), "maxLength rejects three code points");

    for (const char* invalid : {R"({"type":"string","maxLength":-1})", R"({"type":"string","maxLength":"3"})",
                                R"({"type":"string","maxLength":9000})"}) {
        bool threw = false;
        try { parse_schema(invalid); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid maxLength is rejected");
    }
}

void test_cycles_and_depth() {
    auto parse_schema = [](const std::string& inner) {
        return parse_response_format(JsonParser::parse(
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"case","strict":true,"schema":)" + inner + "}}}"));
    };
    for (const char* bad : {
             R"({"type":"object","properties":{"x":{"$ref":"#/$defs/loop"}},"$defs":{"loop":{"$ref":"#/$defs/loop"}}})",
             R"({"type":"object","properties":{"x":{"$ref":"#/$defs/a"}},"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}})",
             R"({"$ref":"#/$defs/missing"})"}) {
        bool threw = false;
        try { parse_schema(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "cyclic/unresolved $ref schema is rejected");
        threw = false;
        try { validate_json_schema_safety(JsonParser::parse(bad)); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "safety validator rejects cyclic/unresolved $ref too");
    }
    // Build a nested schema exactly at depth 64 (accepted) and 65 (rejected).
    auto nested = [](int depth) {
        std::string s;
        for (int i = 0; i < depth; ++i) s += R"({"type":"object","properties":{"x":)";
        s += R"({"type":"string"})";
        for (int i = 0; i < depth; ++i) s += "}}";
        return s;
    };
    bool depth64_ok = true;
    try { (void)parse_schema(nested(64)); } catch (const std::invalid_argument&) { depth64_ok = false; }
    check(depth64_ok, "schema nesting depth 64 is accepted");
    bool depth65_threw = false;
    try { (void)parse_schema(nested(65)); } catch (const std::invalid_argument&) { depth65_threw = true; }
    check(depth65_threw, "schema nesting depth 65 is rejected");
    bool safety65 = false;
    try { validate_json_schema_safety(JsonParser::parse(nested(65))); } catch (const std::invalid_argument&) { safety65 = true; }
    check(safety65, "schema safety validator rejects nesting depth 65");
}

} // namespace

int main() {
    test_exact_integers();
    test_max_length_grammar();
    test_cycles_and_depth();
    std::puts("test_structured_hardening_cpu: PASS");
    return 0;
}
