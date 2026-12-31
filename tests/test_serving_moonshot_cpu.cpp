// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Comprehensive CPU regression, parity, concurrency, and fail-closed contract suite for
// serving-layer optimizations:
//   1. JSON Schema / Grammar wait-free FastChunk DFA, bounded_string fast path,
//      pre-packed bitmask parity, multi-vocab ABA safety, and HTTP 400 guards.
//   2. 3-way ILP CRC32C parity, Q4PrefixCache CRC index + COW dedup, and XEP3 v1
//      NvmePrefixStore (both <16 MiB in-buffer and >16 MiB pwrite header paths, O(1) LRU,
//      hash-index consistency, and corruption rejection).
//   3. Tokenizer decode_token_bytes_view / StreamDecoder UTF-8 parity and bulk-scan
//      json_escape_append / zero-temp-alloc HttpSsePrefix::format_*_delta_raw parity.

#include "crc32c.hpp"
#include "http_sse.hpp"
#include "json_mini.hpp"
#include "qwen4_nvme_prefix_cache.hpp"
#include "qwen4_prefix_cache.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static std::atomic<int> g_pass{0};
static std::atomic<int> g_fail{0};
static int g_section = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            g_pass.fetch_add(1, std::memory_order_relaxed);               \
        } else {                                                          \
            g_fail.fetch_add(1, std::memory_order_relaxed);               \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define SECTION(name, fn)                                                  \
    do {                                                                   \
        const int p0 = g_pass.load(), f0 = g_fail.load();                  \
        ++g_section;                                                       \
        fn();                                                              \
        std::printf("PASS %d: %s (%d checks%s)\n", g_section, name,        \
                    g_pass.load() - p0,                                    \
                    g_fail.load() == f0 ? "" : ", WITH FAILURES");         \
    } while (0)

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        static std::atomic<int> seq{0};
        path = fs::temp_directory_path() /
               ("xe_serving_moonshot_" + std::string(tag) + "_" +
                std::to_string(::getpid()) + "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

static std::string gpt2_byte_to_utf8(uint8_t b) {
    uint32_t cp = b;
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
    if (!direct) {
        int n = 0;
        for (int i = 0; i < b; ++i) {
            const bool d = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
            if (!d) ++n;
        }
        cp = 256u + static_cast<uint32_t>(n);
    }
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

static std::string encode_bl(std::string_view raw) {
    std::string out;
    for (unsigned char c : raw) out += gpt2_byte_to_utf8(c);
    return out;
}

static void write_synthetic_tokenizer(const fs::path& dir, bool alt_variant,
                                      int& out_eos, int& out_think_start) {
    fs::create_directories(dir);
    std::vector<std::string> tokens;
    std::unordered_set<std::string> seen;
    auto add = [&](std::string_view raw) {
        std::string bl = encode_bl(raw);
        if (seen.insert(bl).second) tokens.push_back(std::move(bl));
    };

    if (alt_variant) {
        // Shift IDs by adding extra tokens first to ensure different vocab layout & size.
        add("alt_prefix_token");
        add("long_enum_value");
    }
    for (int b = 0; b < 256; ++b) {
        const char c = static_cast<char>(b);
        add(std::string_view(&c, 1));
    }
    const char* extras[] = {
        "{\"", "\":", "\",", "\"}", "\"]", "\", \"", "\": \"", "\": ", ", \"", "},", "]}",
        "true", "false", "null", "  ", "\n  ",
        "action", "path", "short", "bounded", "enum_or_short", "open", "items", "flag",
        "edit", "read", "write", "long_enum_value", "alpha", "beta", "gamma",
        "ab", "abc", "abcd", "abcde", "abcdef", "1234567890",
        "a\"", "ab\"", "abc\"", "abcd\"", "abcde\"", "a\",", "ab\"}", "abc\", \"",
        "\\\"", "\\\\", "\\n", "\\u0041", "\\u00e9",
        "\xc3\xa9", "\xe2\x82\xac", "\xf0\x9f\x98\x80", // é (2B), € (3B), 😀 (4B)
        "\xc3\xa9\"", "\xe2\x82\xac\"", "\xf0\x9f\x98\x80\"",
        "a\xc3\xa9" "b", "a\xe2\x82\xac\"",
        "</think>{", "hi</think>{\"a\":", "bad</think>!!!",
        "\"k1\":", "\"k2\":", "k1\"", "k2\"",
    };
    for (const char* s : extras) add(s);
    for (int i = 0; i < (alt_variant ? 240 : 180); ++i) {
        add("tok_" + std::to_string(i));
        add("t" + std::to_string(i) + "\"");
        add("t" + std::to_string(i) + "\"}");
    }

    out_eos = static_cast<int>(tokens.size());
    tokens.push_back("<|im_end|>");
    out_think_start = static_cast<int>(tokens.size());
    tokens.push_back("<think>");
    tokens.push_back("</think>");

    std::ofstream out(dir / "tokenizer.json", std::ios::binary);
    out << "{\"version\":\"1.0\",\"added_tokens\":["
        << "{\"id\":" << out_eos << ",\"content\":\"<|im_end|>\",\"special\":true},"
        << "{\"id\":" << out_think_start << ",\"content\":\"<think>\",\"special\":true},"
        << "{\"id\":" << (out_think_start + 1) << ",\"content\":\"</think>\",\"special\":true}"
        << "],\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false},"
        << "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},"
        << "\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) out << ',';
        out << json_escape(tokens[i]) << ':' << i;
    }
    out << "},\"merges\":[]}}\n";
}

// Verify bit-for-bit parity between prepare_gpu_bitmask() and mask() at current state.
static void verify_mask_parity(StructuredOutput& so, int V, const std::set<int>& eos, int suppressed) {
    std::vector<float> logits(static_cast<size_t>(V), 0.0f);
    if (suppressed >= 0 && suppressed < V) {
        logits[static_cast<size_t>(suppressed)] = -std::numeric_limits<float>::infinity();
    }
    bool mask_threw = false;
    try {
        so.mask(logits.data(), V, eos);
    } catch (const std::exception&) {
        mask_threw = true;
    }

    bool gpu_threw = false;
    GrammarGpuMaskView mv{};
    try {
        mv = so.prepare_gpu_bitmask(eos, suppressed, V);
    } catch (const std::exception&) {
        gpu_threw = true;
    }

    CHECK(mask_threw == gpu_threw);
    if (mask_threw || gpu_threw) return;

    int finite_count = 0;
    int finite_first = -1;
    int mismatches = 0;
    for (int i = 0; i < V; ++i) {
        const bool ref_allow = std::isfinite(logits[static_cast<size_t>(i)]);
        if (ref_allow) {
            ++finite_count;
            if (finite_first < 0) finite_first = i;
        }
        bool gpu_allow = false;
        if (mv.kind == GrammarGpuMaskView::Kind::Passthrough) {
            gpu_allow = (i != mv.suppressed_token_id);
        } else if (mv.kind == GrammarGpuMaskView::Kind::ForcedSingle) {
            gpu_allow = (i == mv.forced_token_id);
        } else {
            gpu_allow = mv.bitmask_words != nullptr &&
                        ((mv.bitmask_words[i >> 5] & (1u << (i & 31))) != 0u);
        }
        if (ref_allow != gpu_allow) {
            if (mismatches < 5) {
                std::printf("  mask parity mismatch at tok=%d: ref=%d gpu=%d kind=%d suppressed=%d\n",
                            i, (int)ref_allow, (int)gpu_allow, (int)mv.kind, suppressed);
            }
            ++mismatches;
        }
    }
    CHECK(mismatches == 0);
    if (finite_count == 1 && !so.is_thinking()) {
        CHECK(mv.kind == GrammarGpuMaskView::Kind::ForcedSingle);
        CHECK(mv.forced_token_id == finite_first);
    }
}

static std::vector<int> encode_greedy_by_vocab(const Tokenizer& tok, std::string_view text) {
    // Encode using single-byte tokens when multi-byte merges aren't present, or exact longest-match
    // from raw decoded tokens so multi-byte closing/UTF-8 tokens are exercised directly.
    const int V = static_cast<int>(tok.vocab_size());
    std::vector<std::string_view> views(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) views[static_cast<size_t>(i)] = tok.decode_token_bytes_view(i, true);

    std::vector<int> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        int best_id = -1;
        size_t best_len = 0;
        for (int i = 0; i < V; ++i) {
            const std::string_view sv = views[static_cast<size_t>(i)];
            if (sv.empty() || sv.size() <= best_len || pos + sv.size() > text.size()) continue;
            if (text.substr(pos, sv.size()) == sv) {
                best_id = i;
                best_len = sv.size();
            }
        }
        CHECK(best_id >= 0);
        if (best_id < 0) break;
        ids.push_back(best_id);
        pos += best_len;
    }
    return ids;
}

static void test_grammar_parity_and_guards() {
    TempDir td("tok");
    int eos_id = -1, think_start = -1;
    write_synthetic_tokenizer(td.path / "v1", false, eos_id, think_start);
    Tokenizer tok;
    CHECK(tok.load((td.path / "v1").string()));
    auto vocab = build_structured_vocabulary(tok);
    const int V = static_cast<int>(tok.vocab_size());
    const std::set<int> eos{eos_id};

    // 1. Complex schema exercising bounded_string (maxLength 0,1,2,4,64), FreeString,
    //    enum+bounded anyOf sibling, open object duplicate-key tracker, numbers, booleans.
    const std::string schema_json = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "moonshot_parity",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "empty": { "type": "string", "maxLength": 0 },
                        "short": { "type": "string", "maxLength": 4 },
                        "bounded": { "type": "string", "maxLength": 64 },
                        "enum_or_short": {
                            "anyOf": [
                                { "type": "string", "maxLength": 3 },
                                { "enum": ["long_enum_value"] }
                            ]
                        },
                        "open": { "type": "object", "additionalProperties": true },
                        "flag": { "type": "boolean" }
                    },
                    "required": ["empty", "short", "bounded", "enum_or_short", "open", "flag"],
                    "additionalProperties": false
                }
            }
        }
    })";
    const auto spec = parse_response_format(JsonParser::parse(schema_json));
    CHECK(spec.grammar != nullptr);

    // Trajectory 1: UTF-8 multi-byte + escape sequences inside maxLength=4 and long_enum_value sibling.
    // JsonGrammar compiles schema properties in std::map key order (alphabetical).
    const std::string doc1 =
        "{\"bounded\":\"\\u0041\\n\xf0\x9f\x98\x80 alpha\","
        "\"empty\":\"\","
        "\"enum_or_short\":\"long_enum_value\","
        "\"flag\":true,"
        "\"open\":{\"k1\":1,\"k2\":2},"
        "\"short\":\"a\\\"\xc3\xa9\xe2\x82\xac\"}";
    // Trajectory 2: short branch of anyOf + empty open object.
    const std::string doc2 =
        "{\"bounded\":\"abc\","
        "\"empty\":\"\","
        "\"enum_or_short\":\"abc\","
        "\"flag\":false,"
        "\"open\":{},"
        "\"short\":\"ab\"}";

    for (const std::string& doc : {doc1, doc2}) {
        const auto toks = encode_greedy_by_vocab(tok, doc);
        CHECK(!toks.empty());
        StructuredOutput so(spec, tok, vocab, false);
        for (size_t step = 0; step < toks.size(); ++step) {
            // Check without suppression, with suppressed = next token (collides with allowed set!),
            // and with suppressed = eos_id.
            verify_mask_parity(so, V, eos, -1);
            verify_mask_parity(so, V, eos, toks[step]);
            verify_mask_parity(so, V, eos, eos_id);
            // Repeat call at same state to test s.pinned_fast_mask reuse path.
            verify_mask_parity(so, V, eos, -1);
            if (step == 3) {
                const auto cp = so.save_state();
                so.accept(toks[step]);
                verify_mask_parity(so, V, eos, -1);
                so.restore_state(cp);
                verify_mask_parity(so, V, eos, -1);
            }
            so.accept(toks[step]);
        }
        CHECK(so.complete());
        verify_mask_parity(so, V, eos, -1);
        verify_mask_parity(so, V, eos, eos_id);
    }

    // 2. Thinking + thinking_start token parity.
    {
        StructuredOutput so(spec, tok, vocab, true, "</think>", think_start);
        verify_mask_parity(so, V, eos, -1);
        const int bad_think = static_cast<int>(encode_greedy_by_vocab(tok, "hi")[0]);
        so.accept(bad_think);
        verify_mask_parity(so, V, eos, -1);
    }

    // 3. Strict fail-closed HTTP 400 guards (XS-WIRE-01 / XS-TOOL-01).
    auto expect_invalid_arg = [](const std::string& body_str) {
        bool threw = false;
        try {
            (void)parse_response_format(JsonParser::parse(body_str));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };
    // maxLength > 8192 must reject.
    expect_invalid_arg(R"({"response_format":{"type":"json_schema","json_schema":{"name":"big","schema":{"type":"string","maxLength":8193}}}})");
    // negative maxLength must reject.
    expect_invalid_arg(R"({"response_format":{"type":"json_schema","json_schema":{"name":"neg","schema":{"type":"string","maxLength":-1}}}})");
    // cyclic $ref must reject.
    const std::string cyclic_schema = R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})";
    expect_invalid_arg(std::string(R"({"response_format":{"type":"json_schema","json_schema":{"name":"cyc","schema":)") + cyclic_schema + "}}}");
    {
        bool safety_threw = false;
        try {
            validate_json_schema_safety(JsonParser::parse(cyclic_schema));
        } catch (const std::invalid_argument&) {
            safety_threw = true;
        }
        CHECK(safety_threw);
    }
    // Nesting depth > 64 must reject.
    std::string deep;
    for (int i = 0; i < 66; ++i) deep += "{\"type\":\"object\",\"properties\":{\"x\":";
    deep += "{\"type\":\"integer\"}";
    for (int i = 0; i < 66; ++i) deep += "}}";
    expect_invalid_arg(std::string(R"({"response_format":{"type":"json_schema","json_schema":{"name":"deep","schema":)") + deep + "}}}");
    {
        bool safety_threw = false;
        try {
            validate_json_schema_safety(JsonParser::parse(deep));
        } catch (const std::invalid_argument&) {
            safety_threw = true;
        }
        CHECK(safety_threw);
    }
}

static void test_grammar_concurrency_and_multivocab() {
    TempDir td("conc");
    int eos1 = -1, ts1 = -1, eos2 = -1, ts2 = -1;
    write_synthetic_tokenizer(td.path / "v1", false, eos1, ts1);
    write_synthetic_tokenizer(td.path / "v2", true, eos2, ts2);
    Tokenizer tok1, tok2;
    CHECK(tok1.load((td.path / "v1").string()));
    CHECK(tok2.load((td.path / "v2").string()));
    auto vocab1 = build_structured_vocabulary(tok1);
    auto vocab2 = build_structured_vocabulary(tok2);
    const int V1 = static_cast<int>(tok1.vocab_size());
    const int V2 = static_cast<int>(tok2.vocab_size());
    CHECK(V1 != V2);

    const std::string schema_json = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "conc_schema",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "action": { "enum": ["edit", "read", "write"] },
                        "path": { "type": "string", "maxLength": 64 },
                        "reason": { "type": "string" },
                        "flag": { "type": "boolean" }
                    },
                    "required": ["action", "path", "reason", "flag"],
                    "additionalProperties": false
                }
            }
        }
    })";
    const auto spec = parse_response_format(JsonParser::parse(schema_json));
    const std::string doc = "{\"action\":\"edit\",\"flag\":true,\"path\":\"alpha\",\"reason\":\"tok_1 tok_2\"}";
    const auto ids1 = encode_greedy_by_vocab(tok1, doc);
    const auto ids2 = encode_greedy_by_vocab(tok2, doc);
    const std::set<int> eos_set1{eos1};
    const std::set<int> eos_set2{eos2};

    auto run_digest = [&](const Tokenizer& tk, const std::shared_ptr<const StructuredVocabulary>& vc,
                          const std::vector<int>& ids, const std::set<int>& eos_s, int V) -> uint64_t {
        StructuredOutput so(spec, tk, vc, false);
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int tid : ids) {
            const auto mv = so.prepare_gpu_bitmask(eos_s, -1, V);
            h ^= static_cast<uint64_t>(mv.kind) + 0x9E3779B97F4A7C15ULL;
            h *= 0x100000001B3ULL;
            if (mv.kind == GrammarGpuMaskView::Kind::ForcedSingle) {
                h ^= static_cast<uint64_t>(mv.forced_token_id);
                h *= 0x100000001B3ULL;
            } else if (mv.bitmask_words) {
                h ^= xe_crc32c(reinterpret_cast<const uint8_t*>(mv.bitmask_words),
                               static_cast<size_t>(mv.num_words) * sizeof(uint32_t), 0);
                h *= 0x100000001B3ULL;
            }
            so.accept(tid);
        }
        CHECK(so.complete());
        return h;
    };

    // Cold-to-warm C=16 race: 12 threads on vocab1 + 4 threads on vocab2 concurrently sharing ONE JsonGrammar.
    constexpr int kThreads = 16;
    std::vector<uint64_t> results(kThreads, 0);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}
            const bool use_v2 = (t >= 12);
            uint64_t last = 0;
            for (int iter = 0; iter < 8; ++iter) {
                last = use_v2 ? run_digest(tok2, vocab2, ids2, eos_set2, V2)
                              : run_digest(tok1, vocab1, ids1, eos_set1, V1);
            }
            results[static_cast<size_t>(t)] = last;
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {}
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();

    const uint64_t ref1 = run_digest(tok1, vocab1, ids1, eos_set1, V1);
    const uint64_t ref2 = run_digest(tok2, vocab2, ids2, eos_set2, V2);
    CHECK(ref1 != ref2);
    for (int t = 0; t < 12; ++t) CHECK(results[static_cast<size_t>(t)] == ref1);
    for (int t = 12; t < kThreads; ++t) CHECK(results[static_cast<size_t>(t)] == ref2);

    const auto stats = grammar_cache_stats(spec);
    CHECK(stats.dfa_states > 0);
    CHECK(stats.cached_masks > 0);
    CHECK(stats.mask_hits > 0);
    CHECK(stats.mask_misses > 0);
}

static std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed ^ 0x9E3779B9u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return out;
}

static std::shared_ptr<Q4PrefixEntry> make_prefix_entry(
    const std::vector<int32_t>& tokens, size_t kv_bytes_per_layer, uint32_t seed) {
    auto e = std::make_shared<Q4PrefixEntry>();
    e->tokens = tokens;
    e->gdn_state_dtype = GdnStateDtype::F32;
    e->ranks.resize(1);
    auto& rk = e->ranks[0];
    rk.len = static_cast<int>(tokens.size());
    rk.gdn_state_dtype = GdnStateDtype::F32;
    rk.S_state = {make_pattern(1024, seed + 1), {}};
    rk.conv_ring = {make_pattern(256, seed + 2), {}};
    rk.k_cache.resize(2);
    rk.v_cache.resize(2);
    const size_t blk = 4096;
    const auto kraw = make_pattern(kv_bytes_per_layer, seed + 3);
    const auto vraw = make_pattern(kv_bytes_per_layer, seed + 4);
    rk.k_cache[1].assign_flat(kraw.data(), kraw.size(), blk);
    rk.v_cache[1].assign_flat(vraw.data(), vraw.size(), blk);
    return e;
}

static std::vector<uint8_t> flatten_cow_buf(const Q4CowBuf& cb) {
    std::vector<uint8_t> out;
    out.reserve(cb.total_bytes);
    for (const auto& b : cb.blocks) {
        if (b) out.insert(out.end(), b->begin(), b->end());
    }
    return out;
}

static void test_crc32c_and_prefix_caches() {
    // 1. 3-way ILP CRC32C exact bit-parity vs scalar software reference.
    const size_t max_len = 131104;
    const auto buf = make_pattern(max_len + 32, 0xC0FFEEu);
    for (size_t len = 0; len <= 512; ++len) {
        CHECK(xe_crc32c(buf.data(), len, 0) == crc32c_detail::crc32c_software(buf.data(), len, 0));
    }
    const size_t special_lens[] = {
        767, 768, 769, 1023, 1024, 1025, 3071, 3072, 3073, 4095, 4096, 4097,
        32767, 32768, 32769, 98303, 98304, 98305, 131071, 131072, 131099
    };
    for (size_t len : special_lens) {
        for (size_t off : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{15}}) {
            const uint32_t init = static_cast<uint32_t>(len * 2654435761u + off);
            CHECK(xe_crc32c(buf.data() + off, len, init) ==
                  crc32c_detail::crc32c_software(buf.data() + off, len, init));
        }
    }
    // Streaming chained CRC32C parity.
    uint32_t stream_crc = 0x12345678u;
    size_t pos = 0;
    const size_t chunks[] = {13, 771, 3079, 98311, 28930};
    for (size_t ch : chunks) {
        stream_crc = xe_crc32c(buf.data() + pos, ch, stream_crc);
        pos += ch;
    }
    CHECK(stream_crc == crc32c_detail::crc32c_software(buf.data(), pos, 0x12345678u));

    // 2. Q4PrefixCache CRC32C index + COW dedup + longest prefix matching.
    {
        Q4PrefixCache cache(true, 64, 16ULL << 30);
        std::vector<int32_t> shared(512);
        for (int i = 0; i < 512; ++i) shared[static_cast<size_t>(i)] = 100 + i;

        for (int idx = 0; idx < 32; ++idx) {
            std::vector<int32_t> toks = shared;
            for (int j = 0; j < 16 + idx * 4; ++j) toks.push_back(10000 + idx * 1000 + j);
            auto e = make_prefix_entry(toks, 16384, static_cast<uint32_t>(idx + 1));
            cache.put(e);
        }
        // Query exact prefix match for entry 20 + extra tail tokens.
        std::vector<int32_t> query = shared;
        for (int j = 0; j < 16 + 20 * 4; ++j) query.push_back(10000 + 20 * 1000 + j);
        query.push_back(999999);
        const auto m = cache.find_best(query, false, false, 0, {}, GdnStateDtype::F32);
        CHECK(m != nullptr);
        if (m) CHECK(m->tokens.size() == shared.size() + 16 + 20 * 4);

        // Query miss (disjoint prefix).
        std::vector<int32_t> miss(300, 777777);
        const auto mm = cache.find_best(miss, false, false, 0, {}, GdnStateDtype::F32);
        CHECK(mm == nullptr);
    }

    // 3. NvmePrefixStore XEP3 v1: <16 MiB in-buffer header path AND >16 MiB pwrite header path,
    //    4096 alignment, corruption rejection, O(1) LRU eviction, and hash-index consistency.
    {
        TempDir td("xep3");
        NvmePrefixConfig cfg;
        cfg.dir = td.str();
        cfg.max_bytes = 64ull * 1024ull * 1024ull;
        cfg.model_identity_hash = 0x1122334455667788ULL;
        cfg.kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
        cfg.fsync_writes = false;

        NvmePrefixStore store(cfg);

        // 3a. Small (<16 MiB) spill + byte-exact reload.
        std::vector<int32_t> t_small(64);
        for (int i = 0; i < 64; ++i) t_small[static_cast<size_t>(i)] = 1000 + i;
        auto e_small = make_prefix_entry(t_small, 32768, 11);
        CHECK(store.spill_sync(e_small));

        // 3b. Large (>16 MiB) spill exercising the 4096-aligned pwrite header patch path!
        std::vector<int32_t> t_large(96);
        for (int i = 0; i < 96; ++i) t_large[static_cast<size_t>(i)] = 2000 + i;
        // 2 tensors (k_cache[1], v_cache[1]) x 9 MiB = 18 MiB > kXep3IoChunk (16 MiB).
        auto e_large = make_prefix_entry(t_large, 9u * 1024u * 1024u, 22);
        CHECK(store.spill_sync(e_large));

        // Verify all .xep3 files are 4096-byte aligned and start with XEP3 magic.
        int xep3_files = 0;
        fs::path small_file;
        for (const auto& de : fs::directory_iterator(store.config().dir)) {
            if (de.path().extension() != ".xep3") continue;
            ++xep3_files;
            const auto sz = fs::file_size(de.path());
            CHECK(sz >= kXep3Align && (sz % kXep3Align) == 0);
            if (sz < 2u * 1024u * 1024u) small_file = de.path();
            std::ifstream in(de.path(), std::ios::binary);
            char magic[4] = {};
            in.read(magic, 4);
            CHECK(std::memcmp(magic, "XEP3", 4) == 0);
        }
        CHECK(xep3_files == 2);

        // Reload both and verify byte-exact equality.
        auto q_small = t_small;
        q_small.push_back(42);
        auto loaded_small = store.find_and_load(q_small, false, false, 0, {}, GdnStateDtype::F32, 0);
        CHECK(loaded_small != nullptr);
        if (loaded_small) {
            CHECK(loaded_small->tokens.size() == 64);
            CHECK(flatten_cow_buf(loaded_small->ranks[0].k_cache[1]) ==
                  flatten_cow_buf(e_small->ranks[0].k_cache[1]));
            CHECK(flatten_cow_buf(loaded_small->ranks[0].v_cache[1]) ==
                  flatten_cow_buf(e_small->ranks[0].v_cache[1]));
        }

        auto q_large = t_large;
        q_large.push_back(99);
        auto loaded_large = store.find_and_load(q_large, false, false, 0, {}, GdnStateDtype::F32, 0);
        CHECK(loaded_large != nullptr);
        if (loaded_large) {
            CHECK(loaded_large->tokens.size() == 96);
            CHECK(flatten_cow_buf(loaded_large->ranks[0].k_cache[1]) ==
                  flatten_cow_buf(e_large->ranks[0].k_cache[1]));
            CHECK(flatten_cow_buf(loaded_large->ranks[0].v_cache[1]) ==
                  flatten_cow_buf(e_large->ranks[0].v_cache[1]));
        }

        // Fast miss lookup via sorted active_len_counts_ + by_tok_hash_.
        std::vector<int32_t> q_miss(128, 88888);
        auto loaded_miss = store.find_and_load(q_miss, false, false, 0, {}, GdnStateDtype::F32, 0);
        CHECK(loaded_miss == nullptr);

        // Corruption rejection (flip 1 bit in payload of small_file -> must fail closed!).
        CHECK(!small_file.empty());
        {
            std::fstream f(small_file, std::ios::binary | std::ios::in | std::ios::out);
            f.seekg(static_cast<std::streamoff>(kXep3Align + 64));
            char b = 0;
            f.read(&b, 1);
            b ^= 0x01;
            f.seekp(static_cast<std::streamoff>(kXep3Align + 64));
            f.write(&b, 1);
            f.flush();
        }
        auto loaded_corrupt = store.find_and_load(q_small, false, false, 0, {}, GdnStateDtype::F32, 0);
        CHECK(loaded_corrupt == nullptr);
    }

    // 3c. O(1) LRU eviction order & index consistency.
    {
        TempDir td("lru");
        NvmePrefixConfig cfg;
        cfg.dir = td.str();
        // Each entry ~264 KiB on disk; cap at 600 KiB so at most 2 entries fit.
        cfg.max_bytes = 600ull * 1024ull;
        cfg.model_identity_hash = 0x2233445566778899ULL;
        cfg.kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
        cfg.fsync_writes = false;

        NvmePrefixStore store(cfg);
        auto make_toks = [](int base) {
            std::vector<int32_t> t(48);
            for (int i = 0; i < 48; ++i) t[static_cast<size_t>(i)] = base + i;
            return t;
        };
        const auto tA = make_toks(100);
        const auto tB = make_toks(200);
        const auto tC = make_toks(300);
        CHECK(store.spill_sync(make_prefix_entry(tA, 128 * 1024, 1)));
        CHECK(store.spill_sync(make_prefix_entry(tB, 128 * 1024, 2)));
        // Touch A so B becomes the LRU entry!
        auto qA = tA;
        qA.push_back(1);
        CHECK(store.find_and_load(qA, false, false, 0, {}, GdnStateDtype::F32, 0) != nullptr);
        // Spill C -> must evict B, keeping A and C!
        CHECK(store.spill_sync(make_prefix_entry(tC, 128 * 1024, 3)));

        auto qB = tB;
        qB.push_back(1);
        auto qC = tC;
        qC.push_back(1);
        CHECK(store.find_and_load(qA, false, false, 0, {}, GdnStateDtype::F32, 0) != nullptr);
        CHECK(store.find_and_load(qB, false, false, 0, {}, GdnStateDtype::F32, 0) == nullptr);
        CHECK(store.find_and_load(qC, false, false, 0, {}, GdnStateDtype::F32, 0) != nullptr);
    }
}

static void test_tokenizer_and_sse_parity() {
    TempDir td("tok_sse");
    int eos_id = -1, ts_id = -1;
    write_synthetic_tokenizer(td.path / "t", false, eos_id, ts_id);
    Tokenizer tok;
    CHECK(tok.load((td.path / "t").string()));
    const int V = static_cast<int>(tok.vocab_size());

    // 1. decode_token_bytes_view exact parity vs decode_token_raw for all IDs + out-of-range.
    for (int id = -2; id <= V + 2; ++id) {
        for (bool skip : {false, true}) {
            CHECK(tok.decode_token_bytes_view(id, skip) == tok.decode_token_raw(id, skip));
        }
    }

    // 2. StreamDecoder::push parity across ASCII, multi-byte UTF-8, split UTF-8 bytes, and invalid UTF-8.
    {
        // Split 4-byte emoji (F0 9F 98 80) across individual byte tokens!
        const int b0 = encode_greedy_by_vocab(tok, std::string_view("\xf0", 1))[0];
        const int b1 = encode_greedy_by_vocab(tok, std::string_view("\x9f", 1))[0];
        const int b2 = encode_greedy_by_vocab(tok, std::string_view("\x98", 1))[0];
        const int b3 = encode_greedy_by_vocab(tok, std::string_view("\x80", 1))[0];
        const int b_bad = encode_greedy_by_vocab(tok, std::string_view("\xff", 1))[0];

        Tokenizer::StreamDecoder sd(tok, true, false);
        std::string streamed;
        streamed += sd.push(b0);
        CHECK(streamed.empty());
        streamed += sd.push(b1);
        CHECK(streamed.empty());
        streamed += sd.push(b2);
        CHECK(streamed.empty());
        streamed += sd.push(b3);
        CHECK(streamed == "\xf0\x9f\x98\x80");
        // Invalid byte emits replacement char U+FFFD cleanly.
        const std::string bad_out = sd.push(b_bad);
        CHECK(bad_out == "\xef\xbf\xbd");
    }

    // 3. json_escape_append & HttpSsePrefix::format_*_delta_raw exact parity across all 256 byte values.
    {
        std::string all_bytes(256, '\0');
        for (int i = 0; i < 256; ++i) all_bytes[static_cast<size_t>(i)] = static_cast<char>(i);

        const std::vector<std::string> samples = {
            "",
            "plain ascii token without any escaping required at all 0123456789 abcdefghijklmnopqrstuvwxyz",
            "\"quotes\" and \\backslashes\\ and \n\r\t\b\f controls",
            all_bytes,
            "utf8 \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80 end",
        };
        const auto prefix = HttpSsePrefix::make(json_escape("chatcmpl-test-123"), 1700000000LL,
                                                json_escape("qwen4-test"));
        std::string ref_out;
        std::string reusable;
        for (const auto& s : samples) {
            std::string appended;
            json_escape_append(appended, s);
            const std::string ref_esc = json_escape(s);
            CHECK(appended == ref_esc);

            prefix.format_chat_field_delta(ref_out, "\"content\":", ref_esc, "");
            prefix.format_chat_field_delta_raw(reusable, "\"content\":", s, "");
            CHECK(reusable == ref_out);

            prefix.format_chat_field_delta(ref_out, "\"reasoning_content\":", ref_esc, "");
            prefix.format_chat_field_delta_raw(reusable, "\"reasoning_content\":", s, "");
            CHECK(reusable == ref_out);

            prefix.format_text_delta(ref_out, ref_esc, "");
            prefix.format_text_delta_raw(reusable, s, "");
            CHECK(reusable == ref_out);
        }
    }
}

int main() {
    SECTION("Grammar wait-free parity, maxLength & HTTP 400 guards", test_grammar_parity_and_guards);
    SECTION("Grammar C=16 concurrency & multi-vocab ABA safety", test_grammar_concurrency_and_multivocab);
    SECTION("3-way CRC32C, Q4PrefixCache index & XEP3 v1 NvmePrefixStore", test_crc32c_and_prefix_caches);
    SECTION("Tokenizer decode view, StreamDecoder & zero-alloc SSE parity", test_tokenizer_and_sse_parity);

    std::printf("\nTotal: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail.load() == 0 ? 0 : 1;
}
