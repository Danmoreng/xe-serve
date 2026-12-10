// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// G1 forced-token grammar census (W0-G1). CPU only: no GPU, no weights.
//
// Question: over tool-call JSON that a real tool schema admits, what fraction of decode positions have exactly
// one grammar-legal token (|A| == 1, EOS not in A), and how long are the runs of such positions?
//
// tests/test_tool_calling.py holds no recorded completions, so the corpus is synthesised from its tool schemas
// with a fixed seed and rendered in three textual forms. Each instance is tokenized and replayed through
// StructuredOutput exactly as the server builds it (parse_response_format -> build_structured_vocabulary ->
// StructuredOutput(spec, tok, vocab, false)). At every position the reference |A| comes from a full mask() of an
// all-zeros row; the jump-forward answer comes from probe_forced_run(); any disagreement is a mismatch.
//
// Used by tools/g1_grammar_census.cpp (the probe) and tests/test_agentic_turbo_cpu.cpp (CI, synthetic BPE).

#include "json_mini.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2::g1 {

struct ToolSchema {
    const char* key;
    const char* tool;
    const char* parameters;  // the tool's "parameters", json.dumps(..., separators=(",", ":"))
};

// Copied verbatim from tests/test_tool_calling.py (WEATHER_TOOL, TIME_TOOL, SERVER_TIME_TOOL, BOOKING_TOOL and the
// evil_tool of t9_anti_injection). Regenerate with the ast snippet in the G1 trace if that file changes.
inline constexpr std::array<ToolSchema, 5> kToolSchemas{{
    {"weather", "get_weather",
     R"({"type":"object","properties":{"city":{"type":"string","description":"City name"},)"
     R"("unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]})"},
    {"time", "get_time", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"},
    {"server_time", "get_server_time", R"({"type":"object","properties":{}})"},
    {"booking", "create_booking",
     R"({"type":"object","properties":{"hotel":{"type":"string"},"nights":{"type":"integer"},)"
     R"("max_price":{"type":"number"},"breakfast":{"type":"boolean"},"guests":{"type":"array","items":{"type":"string"}},)"
     R"("promo_code":{"type":"string"}},"required":["hotel","nights","max_price","breakfast","guests","promo_code"]})"},
    {"evil", "ping", R"({"type":"object","properties":{}})"},
}};

enum class Form { Compact, Spaced, Pretty };            // {"k":v} | {"k": v} (json.dumps) | indent=2
enum class Envelope { Arguments, HermesJson };          // arguments body | {"arguments":{..},"name":"tool"}
inline constexpr std::array<Form, 3> kForms{Form::Compact, Form::Spaced, Form::Pretty};
inline constexpr std::array<Envelope, 2> kEnvelopes{Envelope::Arguments, Envelope::HermesJson};
inline const char* name(Form f) { return f == Form::Compact ? "compact" : f == Form::Spaced ? "spaced" : "pretty"; }
inline const char* name(Envelope e) { return e == Envelope::Arguments ? "arguments" : "hermes_json"; }

// Platform-independent generator: std::uniform_int_distribution differs across standard libraries, and the
// corpus must be byte-identical on re-run and across machines.
struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)(next() % (uint64_t)n); }
    bool coin() { return next() & 1; }
};

struct Node {
    enum Kind { Scalar, Object, Array } kind = Scalar;
    std::string text;                                  // JSON text of a scalar
    std::vector<std::pair<std::string, Node>> members;
    std::vector<Node> items;
};

// String pools exercise escapes (\" \\ \t) and 2-, 3- and 4-byte UTF-8.
inline Node synth_string(std::string_view hint, SplitMix64& rng) {
    static constexpr std::array cities{"Paris", "Tokyo", "Seville", "Z\xC3\xBCrich", "S\xC3\xA3o Paulo", "New York",
                                       "Reykjav\xC3\xADk", "\xE6\x9D\xB1\xE4\xBA\xAC", "Krak\xC3\xB3w", "Cape Town"};
    static constexpr std::array hotels{"Hotel Alfonso XIII", "The \"Grand\" Inn", "Casa Azul", "Back\\slash Lodge",
                                       "Ryokan \xE5\xB1\xB1\xE7\x94\xB0", "Inn \xF0\x9F\x8F\xA8"};
    static constexpr std::array codes{"SUMMER25", "", "WELCOME-10", "VIP\tTAB"};
    static constexpr std::array names{"Ana", "Bj\xC3\xB8rn", "Chlo\xC3\xA9", "Dmitri", "\xE6\x9D\x8E\xE9\x9B\xB7"};
    static constexpr std::array words{"alpha", "beta", "gamma"};
    const auto pick = [&](const auto& pool) { return std::string(pool[(size_t)rng.below((int)pool.size())]); };
    std::string value = hint == "city" ? pick(cities) : hint == "hotel" ? pick(hotels)
                      : hint == "promo_code" ? pick(codes) : hint == "guests" ? pick(names) : pick(words);
    return {Node::Scalar, json_escape(value), {}, {}};
}

inline Node synth(const JsonVal& schema, std::string_view hint, SplitMix64& rng) {
    if (schema.has("enum")) {
        const auto& options = schema.at("enum").arr;
        return {Node::Scalar, json_stringify(options[(size_t)rng.below((int)options.size())]), {}, {}};
    }
    if (schema.has("const")) return {Node::Scalar, json_stringify(schema.at("const")), {}, {}};
    const std::string type = schema.has("type") ? schema.at("type").str : schema.has("properties") ? "object" : "string";
    if (type == "string") return synth_string(hint, rng);
    if (type == "integer") return {Node::Scalar, std::to_string(1 + rng.below(14)), {}, {}};
    if (type == "number") {
        const int whole = 40 + rng.below(960);
        return {Node::Scalar, rng.coin() ? std::to_string(whole)
                                         : std::to_string(whole) + "." + std::to_string(10 + rng.below(90)), {}, {}};
    }
    if (type == "boolean") return {Node::Scalar, rng.coin() ? "true" : "false", {}, {}};
    if (type == "null") return {Node::Scalar, "null", {}, {}};
    if (type == "array") {
        Node out{Node::Array, {}, {}, {}};
        for (int n = rng.below(4); n > 0; --n) out.items.push_back(synth(schema.at("items"), hint, rng));
        return out;
    }
    if (type != "object") throw std::invalid_argument("G1 synthesiser: unsupported type " + type);
    // The grammar fixes declared properties in byte order (std::map in JsonGrammar::compile_type), and so does
    // JsonVal::obj: valid output lists them in this order. Optional properties appear with probability 1/2.
    Node out{Node::Object, {}, {}, {}};
    std::set<std::string> required;
    if (schema.has("required")) for (const auto& key : schema.at("required").arr) required.insert(key.str);
    if (schema.has("properties"))
        for (const auto& [key, sub] : schema.at("properties").obj)
            if (required.contains(key) || rng.coin()) out.members.emplace_back(key, synth(sub, key, rng));
    return out;
}

inline std::string render(const Node& node, Form form, int indent = 0) {
    if (node.kind == Node::Scalar) return node.text;
    const bool object = node.kind == Node::Object;
    const size_t n = object ? node.members.size() : node.items.size();
    std::string out(1, object ? '{' : '[');
    const std::string inner(form == Form::Pretty ? (size_t)indent + 2 : 0, ' ');
    for (size_t i = 0; i < n; ++i) {
        if (i) out += form == Form::Compact ? "," : form == Form::Spaced ? ", " : ",";
        if (form == Form::Pretty) out += "\n" + inner;
        if (object) {
            out += json_escape(node.members[i].first);
            out += form == Form::Compact ? ":" : ": ";
        }
        out += render(object ? node.members[i].second : node.items[i], form, indent + 2);
    }
    if (form == Form::Pretty && n) out += "\n" + std::string((size_t)indent, ' ');
    out += object ? '}' : ']';
    return out;
}

inline std::string schema_for(const ToolSchema& tool, Envelope envelope) {
    if (envelope == Envelope::Arguments) return tool.parameters;
    return std::string(R"({"type":"object","properties":{"arguments":)") + tool.parameters +
           R"(,"name":{"const":)" + json_escape(tool.tool) +
           R"(}},"required":["arguments","name"],"additionalProperties":false})";
}

inline Node envelope_for(const ToolSchema& tool, Envelope envelope, Node arguments) {
    if (envelope == Envelope::Arguments) return arguments;
    Node out{Node::Object, {}, {}, {}};
    out.members.emplace_back("arguments", std::move(arguments));
    out.members.emplace_back("name", Node{Node::Scalar, json_escape(tool.tool), {}, {}});
    return out;
}

inline StructuredConstraintSpec response_format(const std::string& schema) {
    return parse_response_format(JsonParser::parse(
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"g1","strict":true,"schema":)" + schema +
        "}}}"));
}

// The longest byte string every grammar-valid continuation starts with (stops at a free choice or where the
// document may end). Informative only: unlike |A| == 1 it says nothing about which tokenization the model picks.
inline std::string forced_bytes(StructuredOutput& out, size_t max_len = 256) {
    std::string forced;
    while (forced.size() < max_len) {
        int only = -1;
        for (int b = 0; b < 256; ++b) {
            if (!out.prefix_is_valid(forced + (char)b)) continue;
            if (only >= 0) return forced;
            only = b;
        }
        if (only < 0) return forced;
        forced += (char)only;
    }
    return forced;
}

struct Replay {
    std::vector<uint8_t> forced;  // per position, from the reference mask(); last position is the EOS step
    int mismatches = 0;           // positions where probe_forced_run(1) disagrees with mask()
    int run_mismatches = 0;       // run starts where probe_forced_run(64) differs from the reference run
    // Grammar-only drafting (not |A| == 1, verified by the target, so exact under verify): each step drafts the
    // canonical encoding of forced_bytes() and keeps the prefix that matches the document, plus one bonus token.
    long draft_steps = 0, draft_accepted = 0;
};

// Replays one tokenized document. Positions are the ids plus the final step, where EOS is legal (never forced).
inline Replay replay(const StructuredConstraintSpec& spec, const Tokenizer& tok,
                     const std::shared_ptr<const StructuredVocabulary>& vocab, const std::vector<int32_t>& ids,
                     const std::set<int>& eos, std::vector<float>& row) {
    constexpr int kMaxRun = 64;
    StructuredOutput out(spec, tok, vocab, /*starts_in_thinking=*/false);
    Replay result;
    std::vector<std::vector<int>> probes;
    size_t next_step = 0;
    for (size_t i = 0; i <= ids.size(); ++i) {
        if (i == next_step) {
            const auto draft = tok.encode(forced_bytes(out), /*add_bos=*/false, /*allow_special=*/false);
            size_t hit = 0;
            while (hit < draft.size() && i + hit < ids.size() && draft[hit] == ids[i + hit]) ++hit;
            ++result.draft_steps;
            result.draft_accepted += (long)hit;
            next_step = i + hit + 1;
        }
        std::fill(row.begin(), row.end(), 0.0f);
        out.mask(row.data(), (int)row.size(), eos);
        int finite = 0, only = -1;
        for (int id = 0; id < (int)row.size(); ++id)
            if (std::isfinite(row[(size_t)id])) { ++finite; only = id; }
        const bool forced = finite == 1 && !eos.contains(only);
        auto probe = out.probe_forced_run(kMaxRun, eos);
        if (forced != !probe.empty() || (forced && probe[0] != only)) ++result.mismatches;
        result.forced.push_back(forced);
        probes.push_back(std::move(probe));
        if (i == ids.size()) {
            if (!out.complete() || std::ranges::none_of(eos, [&](int id) { return std::isfinite(row[(size_t)id]); }))
                throw std::runtime_error("G1 replay: document is incomplete at its end");
            break;
        }
        if (!std::isfinite(row[(size_t)ids[i]])) throw std::runtime_error("G1 replay: instance token is masked");
        out.accept(ids[i]);
    }
    for (size_t i = 0; i < probes.size(); ++i) {
        if (!result.forced[i] || (i && result.forced[i - 1])) continue;
        size_t len = 0;
        while (i + len < result.forced.size() && result.forced[i + len]) ++len;
        const size_t want = std::min(len, (size_t)kMaxRun);
        const auto& run = probes[i];
        bool same = run.size() == want;
        for (size_t j = 0; same && j < want; ++j) same = run[j] == ids[i + j];
        result.run_mismatches += !same;
    }
    return result;
}

struct Tally {
    long positions = 0, forced = 0, span = 0, draft_steps = 0, draft_accepted = 0;
    std::map<int, long> runs;  // run length -> count
    void add(const Replay& r) {
        draft_steps += r.draft_steps;
        draft_accepted += r.draft_accepted;
        const auto& flags = r.forced;
        positions += (long)flags.size();
        for (size_t i = 0; i < flags.size();) {
            if (!flags[i]) { ++i; continue; }
            int len = 0;
            while (i < flags.size() && flags[i]) { ++len; ++i; }
            forced += len;
            span += len - 1;
            ++runs[len];
        }
    }
    double phi() const { return positions ? (double)forced / (double)positions : 0.0; }
    double phi_span() const { return positions ? (double)span / (double)positions : 0.0; }
    double draft_tokens_per_step() const { return draft_steps ? (double)positions / (double)draft_steps : 0.0; }
    // Lower median of the run lengths (0 when there are no runs).
    int median_run() const {
        long total = 0;
        for (const auto& [len, n] : runs) total += n;
        long seen = 0;
        for (const auto& [len, n] : runs)
            if ((seen += n) > (total - 1) / 2) return len;
        return 0;
    }
};

struct Census {
    long instances = 0;
    int mismatches = 0, run_mismatches = 0;
    Tally all;
    std::map<std::string, Tally> per_schema, per_form, per_envelope;
};

struct CensusConfig {
    std::vector<const ToolSchema*> schemas;
    std::vector<Form> forms{kForms.begin(), kForms.end()};
    std::vector<Envelope> envelopes{kEnvelopes.begin(), kEnvelopes.end()};
    int instances = 40;
    uint64_t seed = 0xC0FFEE;
};

// Instance k of a schema is drawn once and rendered in every form and envelope, so the per-form numbers compare
// the same documents.
inline Census run_census(const CensusConfig& cfg, const Tokenizer& tok, const std::set<int>& eos) {
    const auto vocab = build_structured_vocabulary(tok);
    std::vector<float> row(tok.vocab_size());
    Census census;
    SplitMix64 rng{cfg.seed};
    for (const ToolSchema* tool : cfg.schemas) {
        const JsonVal params = JsonParser::parse(tool->parameters);
        std::vector<StructuredConstraintSpec> specs;
        for (const Envelope e : cfg.envelopes) specs.push_back(response_format(schema_for(*tool, e)));
        for (int k = 0; k < cfg.instances; ++k) {
            const Node arguments = synth(params, "", rng);
            for (size_t e = 0; e < cfg.envelopes.size(); ++e) {
                const Node doc = envelope_for(*tool, cfg.envelopes[e], arguments);
                for (const Form form : cfg.forms) {
                    const auto ids = tok.encode(render(doc, form), /*add_bos=*/false, /*allow_special=*/false);
                    const Replay r = replay(specs[e], tok, vocab, ids, eos, row);
                    ++census.instances;
                    census.mismatches += r.mismatches;
                    census.run_mismatches += r.run_mismatches;
                    census.all.add(r);
                    census.per_schema[tool->key].add(r);
                    census.per_form[name(form)].add(r);
                    census.per_envelope[name(cfg.envelopes[e])].add(r);
                }
            }
        }
    }
    return census;
}

// Section 2.2.3 of the Wave-0 spec: KILL below 0.10, PASS at 0.15 with a median run of at least 3.
inline const char* verdict(const Tally& t) {
    if (t.phi() < 0.10) return "KILL";
    return t.phi() >= 0.15 && t.median_run() >= 3 ? "PASS" : "PARTIAL";
}

inline std::string fixed6(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

inline std::string tally_json(const Tally& t) {
    std::string out = "{\"positions\":" + std::to_string(t.positions) + ",\"forced\":" + std::to_string(t.forced) +
                      ",\"phi\":" + fixed6(t.phi()) + ",\"phi_span\":" + fixed6(t.phi_span()) +
                      ",\"median_run\":" + std::to_string(t.median_run()) +
                      ",\"grammar_draft\":{\"steps\":" + std::to_string(t.draft_steps) + ",\"accepted\":" +
                      std::to_string(t.draft_accepted) + ",\"tokens_per_step\":" + fixed6(t.draft_tokens_per_step()) +
                      "},\"runs\":{";
    bool first = true;
    for (const auto& [len, n] : t.runs) {
        out += (first ? "\"" : ",\"") + std::to_string(len) + "\":" + std::to_string(n);
        first = false;
    }
    return out + "}}";
}

// Deterministic receipt: no clock, no host path. The tokenizer is identified by size and content hash.
inline std::string census_json(const Census& c, const CensusConfig& cfg, size_t vocab_size, uint64_t tokenizer_fnv) {
    char seed[32], fnv[32];
    std::snprintf(seed, sizeof seed, "0x%llX", (unsigned long long)cfg.seed);
    std::snprintf(fnv, sizeof fnv, "%016llx", (unsigned long long)tokenizer_fnv);
    std::string out = "{\"probe\":\"G1\",\"seed\":\"" + std::string(seed) + "\",\"tokenizer\":{\"vocab_size\":" +
                      std::to_string(vocab_size) + ",\"fnv1a64\":\"" + fnv + "\"},\"instances_per_schema\":" +
                      std::to_string(cfg.instances) + ",\"documents\":" + std::to_string(c.instances) +
                      ",\"probe_mismatches\":" + std::to_string(c.mismatches) +
                      ",\"run_mismatches\":" + std::to_string(c.run_mismatches) + ",\"verdict\":\"" + verdict(c.all) +
                      "\",\"all\":" + tally_json(c.all);
    for (const auto& [label, group] : {std::pair{"per_schema", &c.per_schema}, std::pair{"per_form", &c.per_form},
                                       std::pair{"per_envelope", &c.per_envelope}}) {
        out += ",\"" + std::string(label) + "\":{";
        bool first = true;
        for (const auto& [key, t] : *group) {
            out += (first ? "\"" : ",\"") + key + "\":" + tally_json(t);
            first = false;
        }
        out += "}";
    }
    return out + "}\n";
}

inline uint64_t fnv1a64(std::string_view bytes) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char b : bytes) h = (h ^ b) * 0x100000001b3ull;
    return h;
}

// A small byte-level BPE tokenizer (Qwen2 pre-tokenizer, all 256 bytes plus merged JSON pieces), so CI exercises
// the same multi-tokenization ambiguity a real vocabulary has without shipping one. Specials: <|im_end|> (EOS),
// <think>, </think>.
inline std::string synthetic_tokenizer_json() {
    std::array<std::string, 256> sym;
    {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::set<int> direct(bs.begin(), bs.end());
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct.contains(b) ? (uint32_t)b : 256u + (uint32_t)extra++;
            json_append_utf8(sym[(size_t)b], cp);
        }
    }
    const auto encode = [&](std::string_view raw) {
        std::string out;
        for (const unsigned char b : raw) out += sym[b];
        return out;
    };
    std::vector<std::string> vocab(sym.begin(), sym.end());
    std::set<std::string> known(vocab.begin(), vocab.end());
    std::vector<std::pair<std::string, std::string>> merges;
    static constexpr std::array pieces{
        "{\"", "\":", "\":\"", "\",", "\",\"", "\"}", "\"]", "[\"", "\": ", "\": \"", "\", \"", "},", "{}", "[]",
        "city", "unit", "celsius", "fahrenheit", "hotel", "nights", "max", "_price", "breakfast", "guests",
        "promo", "_code", "arguments", "name", "get", "_weather", "_time", "server", "create", "_booking",
        "true", "false", "null", "Paris", "Tokyo", "Sev", "ille", "Hotel", "Inn", "Grand", "SUMMER", "WELCOME",
        "\n ", "\n  ", "\n   ", "\n    ", "  ", " \"", "\\\"", "\\\\", "\\t", "\xC3\xBC", "\xC3\xA9", "\xE6\x9D"};
    for (const std::string_view piece : pieces) {
        for (size_t len = 2; len <= piece.size(); ++len) {
            const std::string whole = encode(piece.substr(0, len));
            if (!known.insert(whole).second) continue;
            merges.emplace_back(encode(piece.substr(0, len - 1)), encode(piece.substr(len - 1, 1)));
            vocab.push_back(whole);
        }
    }
    std::string json = "{\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (size_t id = 0; id < vocab.size(); ++id)
        json += (id ? "," : "") + json_escape(vocab[id]) + ":" + std::to_string(id);
    json += "},\"merges\":[";
    for (size_t i = 0; i < merges.size(); ++i)
        json += (i ? "," : "") + json_escape(merges[i].first + " " + merges[i].second);
    const size_t n = vocab.size();
    json += "]},\"added_tokens\":[";
    const std::array specials{"<|im_end|>", "<think>", "</think>"};
    for (size_t i = 0; i < specials.size(); ++i)
        json += std::string(i ? "," : "") + "{\"id\":" + std::to_string(n + i) + ",\"content\":\"" + specials[i] +
                "\",\"special\":true}";
    return json + "]}";
}

} // namespace xe2::g1
