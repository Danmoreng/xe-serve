// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "structured_output.hpp"

#include "json_mini.hpp"
#include "live_repo_bitmask.hpp"
#include "mistral_tool_constraint.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <filesystem>
#include <functional>
#include <optional>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {
namespace {

using Rule = std::vector<int>;
using Rules = std::vector<Rule>;
using Stacks = std::vector<Rule>;

[[noreturn]] void bad_schema(const std::string& reason) {
    throw std::invalid_argument("response_format JSON schema: " + reason);
}

bool is_type(const JsonVal& value, std::string_view type) {
    if (type == "object") return value.type == JsonVal::Object;
    if (type == "array") return value.type == JsonVal::Array;
    if (type == "string") return value.type == JsonVal::String;
    if (type == "integer") return value.type == JsonVal::Number &&
                                  (value.is_int || (std::isfinite(value.num) && std::trunc(value.num) == value.num));
    if (type == "number") return value.type == JsonVal::Number;
    if (type == "boolean") return value.type == JsonVal::Bool;
    return type == "null" && value.type == JsonVal::Null;
}

std::string canonical_integer_text(const JsonVal& v) {
    std::string s = !v.num_raw.empty() ? v.num_raw : std::to_string(v.i64);
    bool neg = false;
    size_t i = 0;
    if (i < s.size() && s[i] == '-') { neg = true; ++i; }
    while (i + 1 < s.size() && s[i] == '0') ++i;
    s = s.substr(i);
    if (s.empty() || s == "0") return "0";
    return neg ? "-" + s : s;
}

bool json_equal(const JsonVal& a, const JsonVal& b) {
    if (a.type != b.type) return false;
    switch (a.type) {
        case JsonVal::Null: return true;
        case JsonVal::Bool: return a.b == b.b;
        case JsonVal::Number:
            if (a.is_int && b.is_int) return canonical_integer_text(a) == canonical_integer_text(b);
            return a.num == b.num;
        case JsonVal::String: return a.str == b.str;
        case JsonVal::Array: return std::ranges::equal(a.arr, b.arr, json_equal);
        case JsonVal::Object:
            return std::ranges::equal(a.obj, b.obj, [](const auto& x, const auto& y) {
                return x.first == y.first && json_equal(x.second, y.second);
            });
    }
    return false;
}

size_t json_string_codepoints(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s)
        if ((c & 0xC0u) != 0x80u) ++n;
    return n;
}

constexpr int64_t kMaxSchemaStringLength = 8192;

const JsonVal& resolve(const JsonVal& root, const std::string& ref) {
    if (!ref.starts_with("#/")) bad_schema("only nonrecursive local JSON Pointer references are supported");
    const JsonVal* node = &root;
    for (size_t start = 2; start <= ref.size();) {
        const size_t end = ref.find('/', start);
        const auto key = std::string_view(ref).substr(start, end - start);
        std::string decoded;
        for (size_t i = 0; i < key.size(); ++i) {
            if (key[i] != '~') decoded += key[i];
            else if (++i == key.size() || (key[i] != '0' && key[i] != '1')) bad_schema("invalid $ref escape");
            else decoded += key[i] == '0' ? '~' : '/';
        }
        if (!node->has(decoded)) bad_schema("unresolved $ref " + ref);
        node = &node->at(decoded);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return *node;
}

bool matches(const JsonVal& value, const JsonVal& schema, const JsonVal& root, int depth = 0) {
    if (depth > 64) return false;
    if (schema.type == JsonVal::Bool) return schema.b;
    if (schema.has("$ref") && !matches(value, resolve(root, schema.at("$ref").str), root, depth + 1)) return false;
    if (schema.has("type")) {
        const auto& type = schema.at("type");
        if (type.type == JsonVal::String) {
            if (!is_type(value, type.str)) return false;
        } else if (std::ranges::none_of(type.arr, [&](const JsonVal& t) { return is_type(value, t.str); })) {
            return false;
        }
    }
    if (schema.has("const") && !json_equal(value, schema.at("const"))) return false;
    if (schema.has("enum") && std::ranges::none_of(schema.at("enum").arr, [&](const JsonVal& v) {
            return json_equal(value, v);
        })) return false;
    for (const char* keyword : {"anyOf", "oneOf"}) {
        if (!schema.has(keyword)) continue;
        const auto n = std::ranges::count_if(schema.at(keyword).arr, [&](const JsonVal& alt) {
            return matches(value, alt, root, depth + 1);
        });
        if (n == 0 || (std::string_view(keyword) == "oneOf" && n != 1)) return false;
    }
    if (value.type == JsonVal::Object) {
        if (schema.has("required")) {
            for (const auto& key : schema.at("required").arr)
                if (!value.has(key.str)) return false;
        }
        for (const auto& [key, val] : value.obj) {
            if (schema.has("properties") && schema.at("properties").has(key)) {
                if (!matches(val, schema.at("properties").at(key), root, depth + 1)) return false;
            } else if (schema.has("additionalProperties") &&
                       !matches(val, schema.at("additionalProperties"), root, depth + 1)) return false;
        }
    }
    if (value.type == JsonVal::Array && schema.has("items")) {
        for (const auto& val : value.arr)
            if (!matches(val, schema.at("items"), root, depth + 1)) return false;
    }
    if (value.type == JsonVal::String && schema.has("maxLength")) {
        const auto& ml = schema.at("maxLength");
        if (!ml.is_integral_number() || ml.i64 < 0 || json_string_codepoints(value.str) > (size_t)ml.i64) return false;
    }
    return true;
}

// Collect a finite superset of the values before filtering them through the whole
// schema. This keeps ambiguous oneOf literals out of the grammar even when the
// choice sits inside an object or array and its closing delimiter is still ahead.
bool collect_literals(const JsonVal& spec, const JsonVal& root, std::vector<const JsonVal*>& values,
                      size_t& remaining_work, int depth = 0) {
    if (depth > 64) bad_schema("schema nesting depth exceeds 64");
    if (remaining_work == 0) return false;
    --remaining_work;
    if (spec.type == JsonVal::Bool) return !spec.b;
    if (spec.has("const")) {
        values.push_back(&spec.at("const"));
        return true;
    }
    if (spec.has("enum")) {
        const auto& options = spec.at("enum").arr;
        if (options.size() > remaining_work) return false;
        remaining_work -= options.size();
        for (const auto& value : options) values.push_back(&value);
        return true;
    }
    if (spec.has("$ref"))
        return collect_literals(resolve(root, spec.at("$ref").str), root, values, remaining_work, depth + 1);
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!spec.has(key)) continue;
        for (const auto& alt : spec.at(key).arr) {
            if (!collect_literals(alt, root, values, remaining_work, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

void check_schema(const JsonVal& schema, const JsonVal& root, std::set<const JsonVal*>& active,
                  std::set<const JsonVal*>& checked, int depth = 0) {
    if (depth > 64) bad_schema("schema nesting depth exceeds 64");
    if (checked.contains(&schema)) return;
    if (schema.type == JsonVal::Bool) return;
    if (schema.type != JsonVal::Object) bad_schema("each subschema must be an object or boolean");
    if (!active.insert(&schema).second) bad_schema("recursive or cyclic $ref schema is not supported");
    if (checked.size() > 1024) bad_schema("schema is too large");
    const auto visit = [&](const JsonVal& child) { check_schema(child, root, active, checked, depth + 1); };
    const auto check_type = [](const JsonVal& t) {
        static constexpr std::array types{"object", "array", "string", "integer", "number", "boolean", "null"};
        if (t.type != JsonVal::String || std::ranges::find(types, t.str) == types.end())
            bad_schema("unsupported type");
    };
    for (const auto& [key, val] : schema.obj) {
        if (key == "title" || key == "description" || key == "$schema" || key == "$comment" ||
            key == "default" || key == "examples" || key == "const") continue;
        if (key == "x-xe-live-path" || key == "x-xe-live-substring" || key == "x-xe-require-unique-close") {
            if (val.type != JsonVal::Bool) bad_schema(key + " must be boolean");
            continue;
        }
        if (key == "x-xe-line-window") {
            if (val.type != JsonVal::Array || val.arr.size() != 2 ||
                !val.arr[0].is_integral_number() || !val.arr[1].is_integral_number())
                bad_schema("x-xe-line-window must be [start_line,end_line]");
            continue;
        }
        if (key == "maxLength") {
            if (val.type != JsonVal::Number || !val.is_integral_number() || val.num < 0)
                bad_schema("maxLength must be a nonnegative integer");
            if (val.i64 > kMaxSchemaStringLength)
                bad_schema("maxLength exceeds supported bound (8192)");
            continue;
        }
        if (key == "type") {
            if (val.type == JsonVal::Array && !val.arr.empty()) {
                for (const auto& t : val.arr) check_type(t);
            } else check_type(val);
        } else if (key == "properties" || key == "$defs" || key == "definitions") {
            if (val.type != JsonVal::Object) bad_schema(key + " must be an object");
            for (const auto& [_, child] : val.obj) visit(child);
        } else if (key == "items" || key == "additionalProperties") {
            visit(val);
        } else if (key == "required") {
            if (val.type != JsonVal::Array) bad_schema("required must be an array of unique strings");
            std::set<std::string> names;
            for (const auto& name : val.arr)
                if (name.type != JsonVal::String || !names.insert(name.str).second)
                    bad_schema("required must be an array of unique strings");
        } else if (key == "$ref") {
            if (val.type != JsonVal::String) bad_schema("$ref must be a string");
            visit(resolve(root, val.str));
        } else if (key == "anyOf" || key == "oneOf" || key == "enum") {
            if (val.type != JsonVal::Array || val.arr.empty() || val.arr.size() > 64)
                bad_schema(key + " must contain between 1 and 64 entries");
            if (key != "enum") for (const auto& child : val.arr) visit(child);
        } else bad_schema("unsupported keyword " + key);
    }
    active.erase(&schema);
    checked.insert(&schema);
}

// Starting in a free JSON string, classify a token as invalid, still in that string,
// or closing it at the returned byte offset. Also count exact JSON string characters
// (plain ASCII, escape, \uXXXX, or UTF-8 codepoint) started before end or closing '"'.
int string_token_end_and_chars(std::string_view bytes, int& chars) {
    chars = 0;
    for (size_t i = 0; i < bytes.size();) {
        const auto c = (unsigned char)bytes[i++];
        if (c == '"') return (int)i;
        if (c < 0x20) return -1;
        ++chars;
        if (c == '\\') {
            if (i == bytes.size()) return 0;
            const auto escape = bytes[i++];
            if (escape == 'u') {
                for (int digit = 0; digit < 4 && i < bytes.size(); ++digit, ++i) {
                    const char h = bytes[i];
                    if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return -1;
                }
            } else if (std::string_view("\"\\/bfnrt").find(escape) == std::string_view::npos) return -1;
        } else if (c >= 0x80) {
            int trailing;
            if (c >= 0xc2 && c <= 0xdf) trailing = 1;
            else if (c >= 0xe0 && c <= 0xef) trailing = 2;
            else if (c >= 0xf0 && c <= 0xf4) trailing = 3;
            else return -1;
            for (int j = 0; j < trailing && i < bytes.size(); ++j) {
                const auto b = (unsigned char)bytes[i++];
                const auto lo = j == 0 && c == 0xe0 ? 0xa0 : j == 0 && c == 0xf0 ? 0x90 : 0x80;
                const auto hi = j == 0 && c == 0xed ? 0x9f : j == 0 && c == 0xf4 ? 0x8f : 0xbf;
                if (b < lo || b > hi) return -1;
            }
        }
    }
    return 0;
}

struct ByteMask {
    std::array<uint64_t, 4> w{};
    void set(unsigned char b) noexcept { w[b >> 6] |= 1ull << (b & 63); }
    bool test(unsigned char b) const noexcept { return ((w[b >> 6] >> (b & 63)) & 1ull) != 0; }
    void or_with(const ByteMask& o) noexcept {
        w[0] |= o.w[0];
        w[1] |= o.w[1];
        w[2] |= o.w[2];
        w[3] |= o.w[3];
    }
    uint16_t count() const noexcept {
        return static_cast<uint16_t>(std::popcount(w[0]) + std::popcount(w[1]) +
                                     std::popcount(w[2]) + std::popcount(w[3]));
    }
};

struct RuleHash {
    size_t operator()(const Rule& r) const noexcept {
        uint64_t h = 14695981039346656037ull ^ (static_cast<uint64_t>(r.size()) * 0x9e3779b97f4a7c15ull);
        for (int v : r) {
            h ^= static_cast<uint32_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct StacksHash {
    size_t operator()(const Stacks& s) const noexcept {
        RuleHash rh;
        uint64_t h = 14695981039346656037ull ^ (static_cast<uint64_t>(s.size()) * 0x517cc1b727220a95ull);
        for (const auto& r : s) {
            h ^= static_cast<uint64_t>(rh(r)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

} // namespace

class JsonGrammar {
public:
    struct DfaState {
        Stacks stacks;
        std::array<int, 256> transitions;
        ByteMask accept_mask{};
        uint16_t accept_count = 0;
        bool accepting = false;
        bool single_stack = false;
        bool is_key_close = false;
        DfaState(Stacks s, const std::vector<ByteMask>& terms, bool has_open_object)
            : stacks(std::move(s)) {
            transitions.fill(-1);
            accepting = !stacks.empty() && stacks.front().empty();
            single_stack = stacks.size() == 1;
            for (const Rule& path : stacks) {
                if (!path.empty()) accept_mask.or_with(terms[-path.back() - 1]);
            }
            accept_count = accept_mask.count();
            is_key_close = has_open_object && accept_mask.test(':') && !accept_mask.test('a');
        }
    };
    struct StateFlags {
        bool accepting = false;
        bool single_stack = false;
    };
    struct CachedMask {
        enum class Kind : uint8_t { Sparse, FreeString, Dense };
        Kind kind = Kind::Sparse;
        // Sparse: all allowed (token, status). FreeString: allowed closing_strings (token, status).
        std::vector<std::pair<int, uint8_t>> entries;
        // Dense: full vocabulary status mask (only for non-free-string states with >kSparseLimit allowed).
        std::vector<uint8_t> dense;
        std::vector<uint32_t> packed;
        std::vector<int> conditional;
        int packed_vocab_n = 0;
        int packed_count = 0;
        int packed_first = -1;
        bool has_packed = false;
        bool has_conditional = false;
    };
    static constexpr size_t kSparseLimit = 4096;
    static constexpr size_t kMaxCompactMasks = 4096;
    static constexpr size_t kMaxPackedCompactMasks = 512;
    static constexpr size_t kMaxDenseMasks = 64;
    static constexpr size_t kForcedTopK = 64;
    struct ForcedSummary {
        int plain = 0;                             // status-1 candidates: allowed unless they are EOS
        bool wide = false;                         // more than kForcedTopK candidates
        std::vector<std::pair<int, uint8_t>> few;  // every candidate when !wide
    };

    JsonVal schema;
    bool object_only;
    bool tool_fields = false;
    bool ril_mode = false;
    int start;
    int string_body;
    int string_plain;
    std::vector<Rules> rules;
    std::vector<ByteMask> terms;

    struct RilSpec {
        bool ascii_delimiters = false; // false: «...» (FlashCUA default), true: <...>
        int max_actions = 1;           // 1..16 actions per turn
    };

    JsonGrammar(JsonVal s, bool object, bool tool = false);
    explicit JsonGrammar(RilSpec ril);
    bool documents_match(std::string_view text) const {
        if (object_only || ril_mode) return true;
        JsonVal value;
        return JsonParser::try_parse_strict(text, value, /*unique_fields=*/true) && matches(value, schema, schema);
    }

    int initial_state() const { return initial_state_; }
    bool has_open_object() const { return has_open_object_; }
    StateFlags state_flags(int state) const;
    int consume(int state, std::string_view bytes) const;
    std::shared_ptr<const CachedMask> candidates(const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const;
    std::pair<StateFlags, const CachedMask*> fast_flags_and_raw_mask(
        const StructuredVocabulary& vocab, int state) const noexcept;
    std::shared_ptr<const ForcedSummary> forced_summary(const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const;
    StructuredGrammarStats cache_stats() const;

private:
    static constexpr size_t kFastChunkShift = 6;
    static constexpr size_t kFastChunkSize = 1u << kFastChunkShift;
    static constexpr size_t kFastMaxChunks = 320; // 20,480 states (matches intern_locked cap)
    static constexpr uint8_t kFastAccepting = 1u << 0;
    static constexpr uint8_t kFastSingleStack = 1u << 1;
    static constexpr uint8_t kFastEmpty = 1u << 2;

    struct FastState {
        uint8_t flags = 0;
        std::atomic<const CachedMask*> primary_mask{nullptr};
        std::array<std::atomic<int32_t>, 256> next{};
    };
    struct FastChunk {
        std::array<FastState, kFastChunkSize> slots{};
    };
    struct alignas(64) PaddedCounter {
        std::atomic<uint64_t> value{0};
    };

    struct VocabMaskCache {
        std::weak_ptr<const StructuredVocabulary> vocab;
        std::unordered_map<int, std::shared_ptr<const CachedMask>> mask_cache;
        size_t dense_mask_count = 0;
        size_t packed_compact_count = 0;
        std::unordered_map<int, std::shared_ptr<const ForcedSummary>> forced_summaries;
    };

    int any_, string_, number_, integer_, generic_object_, generic_array_, ws_, sp_;
    int initial_state_ = 0;
    bool has_open_object_ = false;
    std::array<int, 256> chars_{};
    std::map<const JsonVal*, int> compiled_;
    // Maps chain[k-1] -> {k, chain[k]} for compile_bounded_string(maxLength) fast path.
    std::unordered_map<int, std::pair<int, int>> bounded_string_info_;

    mutable std::shared_mutex cache_mu_;
    mutable std::unordered_map<Stacks, int, StacksHash> state_ids_;
    mutable std::vector<DfaState> dfa_;
    mutable std::vector<VocabMaskCache> vocab_caches_;
    mutable std::array<std::atomic<FastChunk*>, kFastMaxChunks> fast_chunks_{};
    mutable std::vector<std::unique_ptr<FastChunk>> owned_fast_chunks_;
    mutable std::atomic<int> fast_state_count_{0};
    mutable std::atomic<uint64_t> primary_vocab_id_{0};
    mutable std::vector<std::shared_ptr<const CachedMask>> fast_pinned_masks_;
    mutable size_t fast_pinned_dense_count_ = 0;
    mutable std::array<PaddedCounter, 16> mask_hit_stripes_{};
    mutable std::atomic<uint64_t> mask_misses_{0};

    void record_mask_hit() const noexcept {
        static std::atomic<uint32_t> next_stripe{0};
        static thread_local const size_t stripe = next_stripe.fetch_add(1, std::memory_order_relaxed) & 15u;
        mask_hit_stripes_[stripe].value.fetch_add(1, std::memory_order_relaxed);
    }

    void publish_fast_state_locked(int id, const DfaState& st) const {
        if (id < 0 || static_cast<size_t>(id) >= kFastMaxChunks * kFastChunkSize) return;
        const size_t chunk_idx = static_cast<size_t>(id) >> kFastChunkShift;
        FastChunk* chunk = fast_chunks_[chunk_idx].load(std::memory_order_relaxed);
        if (!chunk) {
            auto owned = std::make_unique<FastChunk>();
            chunk = owned.get();
            owned_fast_chunks_.push_back(std::move(owned));
            fast_chunks_[chunk_idx].store(chunk, std::memory_order_release);
        }
        auto& slot = chunk->slots[static_cast<size_t>(id) & (kFastChunkSize - 1)];
        slot.flags = static_cast<uint8_t>((st.accepting ? kFastAccepting : 0u) |
                                          (st.single_stack ? kFastSingleStack : 0u) |
                                          (st.stacks.empty() ? kFastEmpty : 0u));
        slot.primary_mask.store(nullptr, std::memory_order_relaxed);
        for (int b = 0; b < 256; ++b) {
            slot.next[b].store(st.accept_mask.test(static_cast<unsigned char>(b)) ? -2 : 0,
                               std::memory_order_relaxed);
        }
        fast_state_count_.store(id + 1, std::memory_order_release);
    }

    void publish_fast_mask_locked(uint64_t vocab_id, int state, const std::shared_ptr<const CachedMask>& cm) const {
        if (!cm || state < 0 || state >= fast_state_count_.load(std::memory_order_relaxed)) return;
        uint64_t primary = primary_vocab_id_.load(std::memory_order_relaxed);
        if (primary == 0) {
            primary_vocab_id_.store(vocab_id, std::memory_order_release);
            primary = vocab_id;
        }
        if (vocab_id != primary) return;
        FastChunk* chunk = fast_chunks_[static_cast<size_t>(state) >> kFastChunkShift].load(std::memory_order_relaxed);
        if (!chunk) return;
        auto& slot = chunk->slots[static_cast<size_t>(state) & (kFastChunkSize - 1)];
        if (slot.primary_mask.load(std::memory_order_relaxed) != nullptr) return;
        if (cm->kind == CachedMask::Kind::Dense) {
            if (fast_pinned_dense_count_ >= kMaxDenseMasks) return;
            ++fast_pinned_dense_count_;
        } else if (fast_pinned_masks_.size() >= kMaxPackedCompactMasks) {
            return;
        }
        fast_pinned_masks_.push_back(cm);
        slot.primary_mask.store(cm.get(), std::memory_order_release);
    }

    int term(std::initializer_list<std::pair<int, int>> ranges) {
        auto& bytes = terms.emplace_back();
        for (const auto& [low, high] : ranges) for (int i = low; i <= high; ++i) bytes.set(static_cast<unsigned char>(i));
        return -(int)terms.size();
    }
    int ch(unsigned char c) {
        if (!chars_[c]) chars_[c] = term({{c, c}});
        return chars_[c];
    }
    int node(Rules alternatives = {}) {
        if (rules.size() >= 32768) bad_schema("compiled grammar is too large");
        rules.push_back(std::move(alternatives));
        return (int)rules.size() - 1;
    }
    int literal(std::string_view str) {
        if (str.size() > 2048) bad_schema("literal is too long");
        Rule rule;
        for (unsigned char c : str) rule.push_back(ch(c));
        return node({std::move(rule)});
    }
    int with_space(int value) { return node({{ws_, value}}); }
    int list(int item, int close) {
        const int tail = node();
        rules[tail] = {{ws_, close}, {sp_, ch(','), ws_, item, tail}};
        return node({{ws_, close}, {ws_, item, tail}});
    }
    int compile(const JsonVal& spec);
    int compile_type(std::string_view type, const JsonVal& spec);
    int compile_bounded_string(int max_len);

    int intern_locked(Stacks pending_stacks) const;
    int transit_locked(int state, unsigned char byte) const;
    bool accepting_locked(int state) const {
        return dfa_[state].accepting;
    }
    bool is_key_close_state_locked(int state) const {
        return dfa_[state].is_key_close;
    }
    int consume_locked(int state, std::string_view bytes) const;
    bool free_string_locked(int state) const;
    int bounded_string_locked(int state) const;
    const VocabMaskCache* find_vocab_cache_shared(const std::shared_ptr<const StructuredVocabulary>& vocab) const;
    VocabMaskCache& vocab_cache_locked(const std::shared_ptr<const StructuredVocabulary>& vocab) const;
    std::shared_ptr<const CachedMask> candidates_locked(VocabMaskCache& vc, const StructuredVocabulary& vocab, int state) const;
};

JsonGrammar::JsonGrammar(JsonVal s, bool object, bool tool)
    : schema(std::move(s)), object_only(object), tool_fields(tool) {
    // Bounded JSON whitespace (#297): allows compact JSON (""), a single inline space (" "),
    // or a newline (\n / \r\n) followed by up to 16 spaces/tabs for pretty-printed output.
    // Prevents unbounded ws* self-loops under response_format: json_schema.
    // That full class (ws_) is used after '{' '[' ',' and before '}' ']', where pretty-printers break
    // lines. Around ':' and before ',' only "" or " " is allowed (sp_): each bounded whitespace position
    // adds DFA states, and with the full class at all five positions of a member a pretty-printed
    // document under a ~130-property schema ran into the state cap in intern_locked().
    const int sp = ch(' ');
    sp_ = node({{}, {sp}});
    const int indent_ch = term({{9, 9}, {32, 32}});
    int indent = node({{}});
    for (int i = 0; i < 16; ++i) indent = node({{}, {indent_ch, indent}});
    const int nl = node({{ch('\n')}, {ch('\r'), ch('\n')}});
    ws_ = node({{}, {sp}, {sp_, nl, indent}});
    const int hex = term({{'0', '9'}, {'a', 'f'}, {'A', 'F'}});
    const int cont = term({{0x80, 0xbf}});
    string_plain = term({{32, 33}, {35, 91}, {93, 127}});
    string_body = node();
    rules[string_body] = {{ch('"')}, {string_plain, string_body},
        {ch('\\'), term({{'"', '"'}, {'/', '/'}, {'\\', '\\'}, {'b', 'b'}, {'f', 'f'},
                        {'n', 'n'}, {'r', 'r'}, {'t', 't'}}), string_body},
        {ch('\\'), ch('u'), hex, hex, hex, hex, string_body},
        {term({{0xc2, 0xdf}}), cont, string_body},
        {ch(0xe0), term({{0xa0, 0xbf}}), cont, string_body},
        {term({{0xe1, 0xec}, {0xee, 0xef}}), cont, cont, string_body},
        {ch(0xed), term({{0x80, 0x9f}}), cont, string_body},
        {ch(0xf0), term({{0x90, 0xbf}}), cont, cont, string_body},
        {term({{0xf1, 0xf3}}), cont, cont, cont, string_body},
        {ch(0xf4), term({{0x80, 0x8f}}), cont, cont, string_body}};
    string_ = node({{ch('"'), string_body}});

    const int digit = term({{'0', '9'}}), nonzero = term({{'1', '9'}});
    const int digits = node();
    rules[digits] = {{}, {digit, digits}};
    const int minus = node({{}, {ch('-')}});
    integer_ = node({{minus, ch('0')}, {minus, nonzero, digits}});
    const int frac = node({{}, {ch('.'), digit, digits}});
    const int expsign = node({{}, {ch('+')}, {ch('-')}});
    const int exp = node({{}, {term({{'e', 'e'}, {'E', 'E'}}), expsign, digit, digits}});
    number_ = node({{integer_, frac, exp}});

    any_ = node();
    int member = node({{string_, sp_, ch(':'), sp_, any_}});
    generic_object_ = node({{ch('{'), list(member, ch('}'))}});
    generic_array_ = node({{ch('['), list(any_, ch(']'))}});
    rules[any_] = {{generic_object_}, {generic_array_}, {string_}, {number_},
                   {literal("true")}, {literal("false")}, {literal("null")}};
    int root = generic_object_;
    if (!object) {
        std::set<const JsonVal*> active, checked;
        check_schema(schema, schema, active, checked);
        root = compile(schema);
    }
    start = with_space(root);
    std::vector<bool> productive(rules.size(), false);
    bool changed;
    do {
        changed = false;
        for (size_t i = 0; i < rules.size(); ++i) {
            if (productive[i]) continue;
            if (std::ranges::any_of(rules[i], [&](const Rule& alt) {
                return std::ranges::all_of(alt, [&](int sym) { return sym < 0 || productive[sym]; });
            })) {
                productive[i] = true;
                changed = true;
            }
        }
    } while (changed);
    if (!productive[start]) bad_schema("schema has no valid production");
    for (auto& alts : rules) {
        std::erase_if(alts, [&](const Rule& alt) {
            return std::ranges::any_of(alt, [&](int sym) { return sym >= 0 && !productive[sym]; });
        });
    }
    intern_locked({});
    initial_state_ = intern_locked({{start}});
    if (!initial_state_) bad_schema("schema has no valid initial production");
}

JsonGrammar::JsonGrammar(RilSpec ril) : object_only(false), ril_mode(true) {
    // Shared UTF-8 JSON-escaped string production (enables FreeString fast-path GPU bitmask for «type!"..."»).
    const int hex = term({{'0', '9'}, {'a', 'f'}, {'A', 'F'}});
    const int cont = term({{0x80, 0xbf}});
    string_plain = term({{32, 33}, {35, 91}, {93, 127}});
    string_body = node();
    rules[string_body] = {{ch('"')}, {string_plain, string_body},
        {ch('\\'), term({{'"', '"'}, {'/', '/'}, {'\\', '\\'}, {'b', 'b'}, {'f', 'f'},
                        {'n', 'n'}, {'r', 'r'}, {'t', 't'}}), string_body},
        {ch('\\'), ch('u'), hex, hex, hex, hex, string_body},
        {term({{0xc2, 0xdf}}), cont, string_body},
        {ch(0xe0), term({{0xa0, 0xbf}}), cont, string_body},
        {term({{0xe1, 0xec}, {0xee, 0xef}}), cont, cont, string_body},
        {ch(0xed), term({{0x80, 0x9f}}), cont, string_body},
        {ch(0xf0), term({{0x90, 0xbf}}), cont, cont, string_body},
        {term({{0xf1, 0xf3}}), cont, cont, cont, string_body},
        {ch(0xf4), term({{0x80, 0x8f}}), cont, cont, string_body}};
    string_ = node({{ch('"'), string_body}});

    // Bounded non-negative coordinate 0..9999 (no leading zeros except 0) and signed delta -9999..9999.
    const int digit = term({{'0', '9'}});
    const int nonzero = term({{'1', '9'}});
    const int d1_3 = node({{}, {digit}, {digit, digit}, {digit, digit, digit}});
    const int ucoord = node({{ch('0')}, {nonzero, d1_3}});
    const int opt_minus = node({{}, {ch('-')}});
    const int scoord = node({{ch('0')}, {opt_minus, nonzero, d1_3}});

    const int open = ril.ascii_delimiters ? literal("<") : literal("\xc2\xab");  // «
    const int close = ril.ascii_delimiters ? literal(">") : literal("\xc2\xbb"); // »
    const int bang = ch('!');
    const int comma = ch(',');

    const int xy_verb = node({
        {literal("click")}, {literal("double_click")}, {literal("right_click")},
        {literal("middle_click")}, {literal("move")}, {literal("down")}, {literal("up")}
    });
    const int str_verb = node({
        {literal("type")}, {literal("key")}, {literal("hotkey")}, {literal("press")}, {literal("fail")}
    });
    const int opt_str = node({{}, {string_}});

    const int body = node({
        {xy_verb, bang, ucoord, comma, ucoord},
        {literal("drag"), bang, ucoord, comma, ucoord, comma, ucoord, comma, ucoord},
        {literal("scroll"), bang, ucoord, comma, ucoord, comma, scoord},
        {str_verb, bang, string_},
        {literal("wait"), bang, ucoord},
        {literal("noop"), bang},
        {literal("done"), bang, opt_str},
    });

    const int max_n = std::clamp(ril.max_actions, 1, 16);
    // Guillemet mode supports both FlashCUA-style '>' inline chaining («click!x,y>type!"hi">key!"Return"»)
    // and separate «...» blocks up to max_actions; ASCII mode uses separate <...> blocks to avoid '>' ambiguity.
    int action = 0;
    if (!ril.ascii_delimiters && max_n > 1) {
        int chain_tail = node({{}});
        const int chain_sep = ch('>');
        for (int i = 1; i < max_n; ++i) {
            chain_tail = node({{}, {chain_sep, body, chain_tail}});
        }
        action = node({{open, body, chain_tail, close}});
    } else {
        action = node({{open, body, close}});
    }

    const int sep = node({{}, {ch(' ')}, {ch('\n')}});
    int tail = node({{}});
    for (int i = 1; i < max_n; ++i) {
        tail = node({{}, {sep, action, tail}});
    }
    start = node({{action, tail}});

    intern_locked({});
    initial_state_ = intern_locked({{start}});
    if (!initial_state_) bad_schema("RIL grammar has no valid initial production");
}

int JsonGrammar::compile_bounded_string(int max_len) {
    if (max_len < 0 || max_len > kMaxSchemaStringLength)
        bad_schema("maxLength exceeds supported bound");
    if (rules.size() + (size_t)max_len + 4 >= 32768) bad_schema("compiled grammar is too large");
    const int hex = term({{'0', '9'}, {'a', 'f'}, {'A', 'F'}});
    const int cont = term({{0x80, 0xbf}});
    const int esc = term({{'"', '"'}, {'/', '/'}, {'\\', '\\'}, {'b', 'b'}, {'f', 'f'},
                          {'n', 'n'}, {'r', 'r'}, {'t', 't'}});
    const int u2 = term({{0xc2, 0xdf}});
    const int u3a = term({{0xa0, 0xbf}});
    const int u3b = term({{0xe1, 0xec}, {0xee, 0xef}});
    const int u3c = term({{0x80, 0x9f}});
    const int u4a = term({{0x90, 0xbf}});
    const int u4b = term({{0xf1, 0xf3}});
    const int u4c = term({{0x80, 0x8f}});
    std::vector<int> chain((size_t)max_len + 1u);
    for (int i = 0; i <= max_len; ++i) chain[(size_t)i] = node();
    for (int k = 0; k <= max_len; ++k) {
        Rules alts;
        alts.push_back({ch('"')});
        if (k > 0) {
            const int next = chain[(size_t)(k - 1)];
            bounded_string_info_.emplace(next, std::make_pair(k, chain[(size_t)k]));
            alts.push_back({string_plain, next});
            alts.push_back({ch('\\'), esc, next});
            alts.push_back({ch('\\'), ch('u'), hex, hex, hex, hex, next});
            alts.push_back({u2, cont, next});
            alts.push_back({ch(0xe0), u3a, cont, next});
            alts.push_back({u3b, cont, cont, next});
            alts.push_back({ch(0xed), u3c, cont, next});
            alts.push_back({ch(0xf0), u4a, cont, cont, next});
            alts.push_back({u4b, cont, cont, cont, next});
            alts.push_back({ch(0xf4), u4c, cont, cont, next});
        }
        rules[(size_t)chain[(size_t)k]] = std::move(alts);
    }
    return node({{ch('"'), chain[(size_t)max_len]}});
}

int JsonGrammar::compile_type(std::string_view type, const JsonVal& spec) {
    if (type == "string") {
        if (spec.has("maxLength")) return compile_bounded_string((int)spec.at("maxLength").i64);
        return string_;
    }
    if (type == "integer") return integer_;
    if (type == "number") return number_;
    if (type == "boolean") return node({{literal("true")}, {literal("false")}});
    if (type == "null") return literal("null");
    if (type == "array") {
        if (spec.has("items")) return node({{ch('['), list(compile(spec.at("items")), ch(']'))}});
        has_open_object_ = true;
        return generic_array_;
    }
    const JsonVal* additional = spec.has("additionalProperties") ? &spec.at("additionalProperties") : nullptr;
    int empty = node({{ws_, ch('}')}});
    int nonempty = empty;
    if (!additional || additional->type != JsonVal::Bool || additional->b) {
        has_open_object_ = true;
        const int val = additional ? compile(*additional) : any_;
        const int member = node({{string_, sp_, ch(':'), sp_, val}});
        empty = list(member, ch('}'));
        nonempty = node();
        rules[nonempty] = {{ws_, ch('}')}, {sp_, ch(','), ws_, member, nonempty}};
    }
    std::map<std::string, const JsonVal*> keys;
    if (spec.has("properties"))
        for (const auto& [key, sub] : spec.at("properties").obj) keys.emplace(key, &sub);
    std::set<std::string> required;
    if (spec.has("required"))
        for (const auto& val : spec.at("required").arr) {
            required.insert(val.str);
            keys.try_emplace(val.str, additional);
        }
    // Small closed tool records often start with the path, even when it sorts last.
    // Share one tail per subset of remaining fields (at most 16). Each transition
    // removes a field, so neither reordering nor optional fields can admit duplicates.
    if (tool_fields && additional && additional->type == JsonVal::Bool && !additional->b &&
        !keys.empty() && keys.size() <= 4) {
        std::vector<int> members;
        int needed = 0;
        for (const auto& [key, sub] : keys) {
            if (required.contains(key)) needed |= 1 << members.size();
            members.push_back(node({{literal(json_escape(key)), ws_, ch(':'), ws_, compile(*sub)}}));
        }
        const int all = (1 << members.size()) - 1;
        std::vector<int> tail(all + 1);
        for (int left = 0; left <= all; ++left) {
            Rules choices;
            if (!(needed & left)) choices.push_back({ws_, ch('}')});
            for (int i = 0; i < (int)members.size(); ++i) {
                if (!(left & (1 << i))) continue;
                Rule rule = left == all ? Rule{ws_} : Rule{ws_, ch(','), ws_};
                rule.push_back(members[i]);
                rule.push_back(tail[left ^ (1 << i)]);
                choices.push_back(std::move(rule));
            }
            tail[left] = node(std::move(choices));
        }
        return node({{ch('{'), tail.back()}});
    }
    // A stable order keeps the grammar linear in the number of schema properties.
    for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        const auto& [key, sub] = *it;
        const int value = sub ? compile(*sub) : any_;
        int member = node({{literal(json_escape(key)), sp_, ch(':'), sp_, value, nonempty}});
        Rules first_rules{{ws_, member}};
        Rules next_rules{{sp_, ch(','), ws_, member}};
        if (!required.contains(key)) {
            first_rules.push_back({empty});
            next_rules.push_back({nonempty});
        }
        empty = node(std::move(first_rules));
        nonempty = node(std::move(next_rules));
    }
    return node({{ch('{'), empty}});
}

int JsonGrammar::compile(const JsonVal& spec) {
    if (spec.type == JsonVal::Bool) {
        if (spec.b) has_open_object_ = true;
        return spec.b ? any_ : node();
    }
    if (const auto it = compiled_.find(&spec); it != compiled_.end()) return it->second;
    Rules alts;
    std::vector<const JsonVal*> literals;
    size_t literal_budget = 256;
    if (collect_literals(spec, schema, literals, literal_budget)) {
        std::set<std::string> seen;
        for (const auto* value : literals) {
            if (!matches(*value, spec, schema)) continue;
            const auto repr = json_stringify(*value);
            if (seen.insert(repr).second) alts.push_back({literal(repr)});
        }
    } else if (spec.has("$ref")) {
        alts.push_back({compile(resolve(schema, spec.at("$ref").str))});
    } else if (spec.has("anyOf") || spec.has("oneOf")) {
        for (const auto& child : spec.at(spec.has("anyOf") ? "anyOf" : "oneOf").arr)
            alts.push_back({compile(child)});
    } else if (spec.has("type")) {
        const auto& type = spec.at("type");
        if (type.type == JsonVal::String) alts.push_back({compile_type(type.str, spec)});
        else for (const auto& t : type.arr) alts.push_back({compile_type(t.str, spec)});
    } else {
        const bool has_object_keywords = spec.has("properties") || spec.has("required") ||
                                         spec.has("additionalProperties");
        if (!has_object_keywords || !spec.has("items")) has_open_object_ = true;
        const int generic_string = spec.has("maxLength") ? compile_bounded_string((int)spec.at("maxLength").i64) : string_;
        alts = {{has_object_keywords ? compile_type("object", spec) : generic_object_},
                {spec.has("items") ? compile_type("array", spec) : generic_array_},
                {generic_string}, {number_}, {literal("true")}, {literal("false")}, {literal("null")}};
    }
    const int result = node(std::move(alts));
    compiled_.emplace(&spec, result);
    return result;
}

std::string_view trim_json_ws_right(std::string_view sv) {
    while (!sv.empty()) {
        const char c = sv.back();
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') sv.remove_suffix(1);
        else break;
    }
    return sv;
}

class StructuredVocabulary {
public:
    struct Node {
        uint32_t edge_start = 0;
        uint32_t edge_end = 0;
        uint32_t tok_start = 0;
        uint32_t tok_end = 0;
        int32_t dense_table_idx = -1;
    };
    struct ClosingString {
        int token = 0;
        uint16_t prefix_chars = 0;
        std::string tail;
    };
    uint64_t vocab_id = 0;
    std::vector<Node> nodes;
    std::vector<uint8_t> edge_bytes;
    std::vector<int32_t> edge_next;
    std::vector<int> trie_tokens;
    std::vector<std::array<int32_t, 256>> dense_tables;
    std::vector<std::string> raw_tokens;
    std::vector<uint8_t> string_body_mask;
    std::vector<uint16_t> string_body_chars;
    std::vector<std::vector<int>> string_body_by_chars;
    std::vector<uint32_t> string_body_words;
    int string_body_count = 0;
    int string_body_first = -1;
    uint16_t max_string_body_chars = 0;
    std::vector<int> non_string_body_ids;
    std::vector<ClosingString> closing_strings;
    std::vector<std::pair<int, std::string>> reasoning_tails;
    std::unordered_map<int, std::string_view> reasoning_tail_by_id;

    explicit StructuredVocabulary(const Tokenizer& tok)
        : vocab_id([]() {
              static std::atomic<uint64_t> next_id{1};
              return next_id.fetch_add(1, std::memory_order_relaxed);
          }()),
          raw_tokens(tok.vocab_size()), string_body_mask(tok.vocab_size()),
          string_body_chars(tok.vocab_size(), 0),
          string_body_words((tok.vocab_size() + 31) / 32, 0) {
        const int vocab_n = static_cast<int>(tok.vocab_size());
        non_string_body_ids.reserve(tok.vocab_size() / 4);
        struct SortItem {
            std::string_view sv;
            int id;
        };
        std::array<std::vector<SortItem>, 256> buckets;
        size_t total_trie_tokens = 0;
        for (int i = 0; i < vocab_n; ++i) {
            if (tok.is_special_token(i)) {
                non_string_body_ids.push_back(i);
                continue;
            }
            const std::string_view bv = tok.decode_token_bytes_view(i, true);
            if (bv.empty()) {
                non_string_body_ids.push_back(i);
                continue;
            }
            raw_tokens[i].assign(bv.data(), bv.size());
            const std::string_view stored(raw_tokens[i]);
            // All supported reasoning end tags close with '>'. Only tokens with
            // bytes after that character can include an invalid JSON suffix.
            if (stored.find('>') < stored.size() - 1) reasoning_tails.emplace_back(i, raw_tokens[i]);
            int chars = 0;
            const int end_of_string = string_token_end_and_chars(stored, chars);
            const uint16_t clamped_chars = static_cast<uint16_t>(std::min<int>(chars, 65535));
            if (end_of_string == 0) {
                string_body_mask[i] = 1;
                string_body_chars[i] = clamped_chars;
                string_body_words[i >> 5] |= 1u << (i & 31);
                ++string_body_count;
                if (string_body_first < 0) string_body_first = i;
                if (clamped_chars > max_string_body_chars) max_string_body_chars = clamped_chars;
            } else {
                non_string_body_ids.push_back(i);
                if (end_of_string > 0) {
                    closing_strings.push_back({i, clamped_chars, raw_tokens[i].substr(static_cast<size_t>(end_of_string))});
                }
            }
            buckets[static_cast<unsigned char>(stored[0])].push_back({stored, i});
            ++total_trie_tokens;
        }
        // Build char-length buckets for O(|matching|) bounded-string masks.
        string_body_by_chars.resize(static_cast<size_t>(max_string_body_chars) + 1u);
        std::vector<size_t> char_counts(static_cast<size_t>(max_string_body_chars) + 1u, 0);
        for (int i = 0; i < vocab_n; ++i) {
            if (string_body_mask[i]) ++char_counts[string_body_chars[i]];
        }
        for (size_t c = 0; c < char_counts.size(); ++c) {
            string_body_by_chars[c].reserve(char_counts[c]);
        }
        for (int i = 0; i < vocab_n; ++i) {
            if (string_body_mask[i]) string_body_by_chars[string_body_chars[i]].push_back(i);
        }
        std::sort(closing_strings.begin(), closing_strings.end(), [](const ClosingString& a, const ClosingString& b) {
            if (a.prefix_chars != b.prefix_chars) return a.prefix_chars < b.prefix_chars;
            return a.token < b.token;
        });

        // Sort 256 first-byte buckets and build flat CSR trie in one iterative pass.
        std::vector<SortItem> items;
        items.reserve(total_trie_tokens);
        for (auto& bucket : buckets) {
            if (bucket.empty()) continue;
            std::sort(bucket.begin(), bucket.end(), [](const SortItem& a, const SortItem& b) {
                if (a.sv != b.sv) return a.sv < b.sv;
                return a.id < b.id;
            });
            items.insert(items.end(), bucket.begin(), bucket.end());
            bucket.clear();
            bucket.shrink_to_fit();
        }

        nodes.reserve(total_trie_tokens * 2 + 1);
        edge_bytes.reserve(total_trie_tokens * 2);
        edge_next.reserve(total_trie_tokens * 2);
        trie_tokens.reserve(total_trie_tokens);
        nodes.emplace_back(); // root node 0

        struct BuildFrame {
            int node;
            size_t lo;
            size_t hi;
            size_t depth;
        };
        struct Run {
            uint8_t byte;
            size_t lo;
            size_t hi;
            int child;
        };
        std::vector<BuildFrame> stack;
        stack.reserve(256);
        stack.push_back({0, 0, items.size(), 0});
        std::vector<Run> runs;
        runs.reserve(256);

        while (!stack.empty()) {
            const BuildFrame f = stack.back();
            stack.pop_back();
            size_t cur = f.lo;
            const uint32_t tok_start = static_cast<uint32_t>(trie_tokens.size());
            while (cur < f.hi && items[cur].sv.size() == f.depth) {
                trie_tokens.push_back(items[cur].id);
                ++cur;
            }
            const uint32_t tok_end = static_cast<uint32_t>(trie_tokens.size());
            nodes[f.node].tok_start = tok_start;
            nodes[f.node].tok_end = tok_end;
            if (cur == f.hi) continue;

            runs.clear();
            while (cur < f.hi) {
                const uint8_t b = static_cast<uint8_t>(items[cur].sv[f.depth]);
                const size_t run_lo = cur++;
                while (cur < f.hi && static_cast<uint8_t>(items[cur].sv[f.depth]) == b) ++cur;
                runs.push_back({b, run_lo, cur, -1});
            }

            const uint32_t edge_start = static_cast<uint32_t>(edge_bytes.size());
            for (auto& run : runs) {
                run.child = static_cast<int>(nodes.size());
                nodes.emplace_back();
                edge_bytes.push_back(run.byte);
                edge_next.push_back(run.child);
            }
            const uint32_t edge_end = static_cast<uint32_t>(edge_bytes.size());
            nodes[f.node].edge_start = edge_start;
            nodes[f.node].edge_end = edge_end;
            if (runs.size() >= 16) {
                const int32_t dt_idx = static_cast<int32_t>(dense_tables.size());
                auto& tbl = dense_tables.emplace_back();
                tbl.fill(-1);
                for (const auto& run : runs) tbl[run.byte] = run.child;
                nodes[f.node].dense_table_idx = dt_idx;
            }
            for (size_t r = runs.size(); r-- > 0;) {
                stack.push_back({runs[r].child, runs[r].lo, runs[r].hi, f.depth + 1});
            }
        }

        reasoning_tail_by_id.reserve(reasoning_tails.size() * 2 + 1);
        for (const auto& [id, bytes] : reasoning_tails) {
            reasoning_tail_by_id.emplace(id, std::string_view(bytes));
        }
    }
};

int JsonGrammar::intern_locked(Stacks pending_stacks) const {
    std::vector<Rule> ready;
    ready.reserve(pending_stacks.size() + 8);
    std::unordered_set<Rule, RuleHash> visited;
    visited.reserve(pending_stacks.size() * 2 + 16);
    while (!pending_stacks.empty()) {
        Rule path = std::move(pending_stacks.back());
        pending_stacks.pop_back();
        if (path.size() > 4096 || visited.size() > 4096) bad_schema("grammar state is too complex");
        if (path.empty() || path.back() < 0) {
            ready.push_back(std::move(path));
            continue;
        }
        if (!visited.insert(path).second) continue;
        const int rule = path.back();
        path.pop_back();
        for (const auto& alt : rules[rule]) {
            Rule next = path;
            next.insert(next.end(), alt.rbegin(), alt.rend());
            pending_stacks.push_back(std::move(next));
        }
    }
    std::sort(ready.begin(), ready.end());
    ready.erase(std::unique(ready.begin(), ready.end()), ready.end());
    const auto existing = state_ids_.find(ready);
    if (existing != state_ids_.end()) return existing->second;
    // 20480 (8192 before whitespace was bounded): pretty-printed output takes about 2x the states it
    // did with unbounded ws*, and this keeps a ~400-property schema within the cap.
    if (dfa_.size() >= 20480) bad_schema("too many grammar states");
    const int id = (int)dfa_.size();
    state_ids_.emplace(ready, id);
    dfa_.emplace_back(std::move(ready), terms, has_open_object_);
    publish_fast_state_locked(id, dfa_.back());
    return id;
}

int JsonGrammar::transit_locked(int state, unsigned char byte) const {
    if (!dfa_[state].accept_mask.test(byte)) return 0;
    int result = dfa_[state].transitions[byte];
    if (result >= 0) return result;
    Stacks next;
    for (const Rule& path : dfa_[state].stacks) {
        if (!path.empty() && terms[-path.back() - 1].test(byte)) {
            Rule rest = path;
            rest.pop_back();
            next.push_back(std::move(rest));
        }
    }
    result = intern_locked(std::move(next));
    dfa_[state].transitions[byte] = result;
    if (state >= 0 && static_cast<size_t>(state) < kFastMaxChunks * kFastChunkSize) {
        if (FastChunk* chunk = fast_chunks_[static_cast<size_t>(state) >> kFastChunkShift].load(std::memory_order_relaxed)) {
            chunk->slots[static_cast<size_t>(state) & (kFastChunkSize - 1)].next[byte].store(
                result, std::memory_order_release);
        }
    }
    return result;
}

int JsonGrammar::consume_locked(int s, std::string_view bytes) const {
    if (dfa_[s].stacks.empty()) return -1;
    for (const unsigned char byte : bytes) {
        s = transit_locked(s, byte);
        if (dfa_[s].stacks.empty()) return -1;
    }
    return s;
}

bool JsonGrammar::free_string_locked(int state) const {
    for (const Rule& path : dfa_[state].stacks) {
        if (path.size() < 2 || path.back() != string_plain ||
            path[path.size() - 2] != string_body) continue;
        Rule body = path;
        body.pop_back();
        // The same closure proves there are no other active alternatives (e.g. an enum).
        return intern_locked({std::move(body)}) == state;
    }
    return false;
}

int JsonGrammar::bounded_string_locked(int state) const {
    if (bounded_string_info_.empty()) return 0;
    for (const Rule& path : dfa_[state].stacks) {
        if (path.size() < 2 || path.back() != string_plain) continue;
        const auto it = bounded_string_info_.find(path[path.size() - 2]);
        if (it == bounded_string_info_.end()) continue;
        Rule body = path;
        body.pop_back();
        body.back() = it->second.second; // chain[k]
        // Exact closure equality proves no other active alternatives (e.g., enum/oneOf sibling).
        return intern_locked({std::move(body)}) == state ? it->second.first : 0;
    }
    return 0;
}

JsonGrammar::StateFlags JsonGrammar::state_flags(int state) const {
    if (state >= 0 && state < fast_state_count_.load(std::memory_order_acquire)) {
        const FastChunk* chunk =
            fast_chunks_[static_cast<size_t>(state) >> kFastChunkShift].load(std::memory_order_acquire);
        const uint8_t f = chunk->slots[static_cast<size_t>(state) & (kFastChunkSize - 1)].flags;
        return {(f & kFastAccepting) != 0, (f & kFastSingleStack) != 0};
    }
    std::shared_lock<std::shared_mutex> lock(cache_mu_);
    const auto& st = dfa_[state];
    return {st.accepting, st.single_stack};
}

int JsonGrammar::consume(int state, std::string_view bytes) const {
    if (state >= 0 && state < fast_state_count_.load(std::memory_order_acquire)) {
        int s = state;
        const FastChunk* chunk =
            fast_chunks_[static_cast<size_t>(s) >> kFastChunkShift].load(std::memory_order_acquire);
        const FastState* slot = &chunk->slots[static_cast<size_t>(s) & (kFastChunkSize - 1)];
        if (slot->flags & kFastEmpty) return -1;
        bool miss = false;
        for (const unsigned char byte : bytes) {
            const int32_t next = slot->next[byte].load(std::memory_order_acquire);
            if (next == 0) return -1;
            if (next < 0) {
                miss = true;
                break;
            }
            s = next;
            chunk = fast_chunks_[static_cast<size_t>(s) >> kFastChunkShift].load(std::memory_order_acquire);
            slot = &chunk->slots[static_cast<size_t>(s) & (kFastChunkSize - 1)];
            if (slot->flags & kFastEmpty) return -1;
        }
        if (!miss) return s;
    }
    std::unique_lock<std::shared_mutex> lock(cache_mu_);
    return consume_locked(state, bytes);
}

const JsonGrammar::VocabMaskCache* JsonGrammar::find_vocab_cache_shared(
    const std::shared_ptr<const StructuredVocabulary>& vocab) const {
    for (const auto& entry : vocab_caches_) {
        if (!entry.vocab.owner_before(vocab) && !vocab.owner_before(entry.vocab)) return &entry;
    }
    return nullptr;
}

JsonGrammar::VocabMaskCache& JsonGrammar::vocab_cache_locked(
    const std::shared_ptr<const StructuredVocabulary>& vocab) const {
    for (auto& entry : vocab_caches_) {
        if (!entry.vocab.owner_before(vocab) && !vocab.owner_before(entry.vocab)) return entry;
    }
    std::erase_if(vocab_caches_, [](const VocabMaskCache& entry) { return entry.vocab.expired(); });
    auto& created = vocab_caches_.emplace_back();
    created.vocab = vocab;
    return created;
}

// Only the syntax-derived mask is cached. Schema equality and oneOf checks use the per-request text.
std::shared_ptr<const JsonGrammar::CachedMask> JsonGrammar::candidates_locked(
    VocabMaskCache& vc, const StructuredVocabulary& vocabulary, int state) const {
    if (const auto found = vc.mask_cache.find(state); found != vc.mask_cache.end()) {
        record_mask_hit();
        publish_fast_mask_locked(vocabulary.vocab_id, state, found->second);
        return found->second;
    }
    mask_misses_.fetch_add(1, std::memory_order_relaxed);
    if (vc.mask_cache.size() >= kMaxCompactMasks) {
        vc.mask_cache.clear();
        vc.dense_mask_count = 0;
        vc.packed_compact_count = 0;
    }
    auto entry = std::make_shared<CachedMask>();
    const int vocab_n = static_cast<int>(vocabulary.string_body_mask.size());
    const size_t words = (static_cast<size_t>(vocab_n) + 31) / 32;
    const auto store_and_publish = [&](std::shared_ptr<CachedMask> created) -> std::shared_ptr<const CachedMask> {
        auto stored = vc.mask_cache.emplace(state, std::move(created)).first->second;
        publish_fast_mask_locked(vocabulary.vocab_id, state, stored);
        return stored;
    };
    const auto mark = [&](int s, bool saw_key_close) -> uint8_t {
        if (!object_only && accepting_locked(s) && dfa_[s].single_stack) return 2;
        if (has_open_object_ && saw_key_close) return 3;
        return 1;
    };
    const auto pack_compact = [&](CachedMask& e, bool base_string_body) {
        if (vc.packed_compact_count >= kMaxPackedCompactMasks) return;
        int pcount = 0;
        int pfirst = -1;
        if (base_string_body) {
            e.packed = vocabulary.string_body_words;
            pcount = vocabulary.string_body_count;
            pfirst = vocabulary.string_body_first;
        } else {
            e.packed.assign(words, 0);
        }
        bool cond = false;
        for (const auto& [tok_id, st] : e.entries) {
            if (st == 1) {
                const uint32_t bit = 1u << (tok_id & 31);
                if (!(e.packed[tok_id >> 5] & bit)) {
                    e.packed[tok_id >> 5] |= bit;
                    ++pcount;
                    if (pfirst < 0 || tok_id < pfirst) pfirst = tok_id;
                }
            } else {
                cond = true;
            }
        }
        if ((vocab_n & 31) && !e.packed.empty()) e.packed.back() &= (1u << (vocab_n & 31)) - 1u;
        e.packed_vocab_n = vocab_n;
        e.packed_count = pcount;
        e.packed_first = pfirst;
        e.has_packed = true;
        e.has_conditional = cond;
        ++vc.packed_compact_count;
    };
    const auto evict_dense_if_needed = [&]() {
        size_t dense_total = 0;
        for (const auto& cache : vocab_caches_) dense_total += cache.dense_mask_count;
        if (dense_total >= kMaxDenseMasks) {
            for (auto& cache : vocab_caches_) {
                for (auto it = cache.mask_cache.begin(); it != cache.mask_cache.end();) {
                    if (it->second->kind == CachedMask::Kind::Dense) it = cache.mask_cache.erase(it);
                    else ++it;
                }
                cache.dense_mask_count = 0;
            }
        }
    };
    const auto collect_closing = [&](int closing, bool closing_is_key, int max_prefix_chars,
                                     std::vector<std::pair<int, uint8_t>>& out) {
        if (dfa_[closing].stacks.empty()) return;
        out.reserve(vocabulary.closing_strings.size());
        for (const auto& cs : vocabulary.closing_strings) {
            if (max_prefix_chars >= 0 && static_cast<int>(cs.prefix_chars) > max_prefix_chars) break;
            bool saw_key_close = closing_is_key;
            int next = closing;
            for (const unsigned char byte : cs.tail) {
                next = transit_locked(next, byte);
                if (dfa_[next].stacks.empty()) {
                    next = -1;
                    break;
                }
                if (!saw_key_close && byte == '"' && is_key_close_state_locked(next)) {
                    saw_key_close = true;
                }
            }
            if (next >= 0) out.emplace_back(cs.token, mark(next, saw_key_close));
        }
    };

    if (free_string_locked(state)) {
        entry->kind = CachedMask::Kind::FreeString;
        const int closing = transit_locked(state, '"');
        const bool closing_is_key = is_key_close_state_locked(closing);
        collect_closing(closing, closing_is_key, -1, entry->entries);
        pack_compact(*entry, /*base_string_body=*/true);
        return store_and_publish(std::move(entry));
    }

    if (const int max_rem = bounded_string_locked(state); max_rem > 0) {
        const int closing = transit_locked(state, '"');
        const bool closing_is_key = is_key_close_state_locked(closing);
        if (max_rem >= static_cast<int>(vocabulary.max_string_body_chars)) {
            entry->kind = CachedMask::Kind::FreeString;
            collect_closing(closing, closing_is_key, max_rem, entry->entries);
            pack_compact(*entry, /*base_string_body=*/true);
            return store_and_publish(std::move(entry));
        }
        std::vector<std::pair<int, uint8_t>> closing_allowed;
        collect_closing(closing, closing_is_key, max_rem, closing_allowed);
        size_t body_total = 0;
        const int lim = std::min<int>(max_rem, static_cast<int>(vocabulary.string_body_by_chars.size()) - 1);
        for (int c = 1; c <= lim; ++c) body_total += vocabulary.string_body_by_chars[c].size();
        if (body_total + closing_allowed.size() <= kSparseLimit) {
            entry->kind = CachedMask::Kind::Sparse;
            entry->entries.reserve(body_total + closing_allowed.size());
            for (int c = 1; c <= lim; ++c) {
                for (int tok : vocabulary.string_body_by_chars[c]) entry->entries.emplace_back(tok, uint8_t{1});
            }
            entry->entries.insert(entry->entries.end(), closing_allowed.begin(), closing_allowed.end());
            pack_compact(*entry, /*base_string_body=*/false);
            return store_and_publish(std::move(entry));
        }
        evict_dense_if_needed();
        entry->kind = CachedMask::Kind::Dense;
        entry->dense.assign(static_cast<size_t>(vocab_n), 0);
        entry->packed.assign(words, 0);
        int pcount = 0;
        int pfirst = -1;
        for (int c = 1; c <= lim; ++c) {
            for (int tok : vocabulary.string_body_by_chars[c]) {
                entry->dense[tok] = 1;
                entry->packed[tok >> 5] |= 1u << (tok & 31);
                ++pcount;
                if (pfirst < 0 || tok < pfirst) pfirst = tok;
            }
        }
        for (const auto& [tok, st] : closing_allowed) {
            entry->dense[tok] = st;
            if (st == 1) {
                const uint32_t bit = 1u << (tok & 31);
                if (!(entry->packed[tok >> 5] & bit)) {
                    entry->packed[tok >> 5] |= bit;
                    ++pcount;
                    if (pfirst < 0 || tok < pfirst) pfirst = tok;
                }
            } else {
                entry->conditional.push_back(tok);
            }
        }
        if ((vocab_n & 31) && !entry->packed.empty()) entry->packed.back() &= (1u << (vocab_n & 31)) - 1u;
        entry->packed_vocab_n = vocab_n;
        entry->packed_count = pcount;
        entry->packed_first = pfirst;
        entry->has_packed = true;
        entry->has_conditional = !entry->conditional.empty();
        ++vc.dense_mask_count;
        return store_and_publish(std::move(entry));
    }

    std::vector<std::pair<int, uint8_t>> sparse;
    sparse.reserve(256);
    std::vector<uint8_t> dense;
    bool is_dense = false;
    struct WalkStep {
        int node;
        int state;
        bool saw_key_close;
    };
    std::vector<WalkStep> pending_walk;
    pending_walk.reserve(256);
    pending_walk.push_back({0, state, false});
    const auto* v_nodes = vocabulary.nodes.data();
    const auto* v_ebytes = vocabulary.edge_bytes.data();
    const auto* v_enext = vocabulary.edge_next.data();
    const auto* v_tokens = vocabulary.trie_tokens.data();
    const auto* v_dense = vocabulary.dense_tables.data();

    while (!pending_walk.empty()) {
        const auto [n, s, saw_key_close] = pending_walk.back();
        pending_walk.pop_back();
        const auto& node = v_nodes[n];
        if (node.tok_start < node.tok_end) {
            const uint8_t status = mark(s, saw_key_close);
            for (uint32_t ti = node.tok_start; ti < node.tok_end; ++ti) {
                const int token = v_tokens[ti];
                if (!is_dense) {
                    if (sparse.size() < kSparseLimit) {
                        sparse.emplace_back(token, status);
                    } else {
                        dense.assign(static_cast<size_t>(vocab_n), 0);
                        for (const auto& [t, st] : sparse) dense[t] = st;
                        sparse.clear();
                        sparse.shrink_to_fit();
                        dense[token] = status;
                        is_dense = true;
                    }
                } else {
                    dense[token] = status;
                }
            }
        }
        const uint32_t deg = node.edge_end - node.edge_start;
        if (deg == 0) continue;
        const ByteMask accept = dfa_[s].accept_mask;
        const uint16_t accept_cnt = dfa_[s].accept_count;
        if (accept_cnt == 0) continue;
        if (node.dense_table_idx >= 0 && accept_cnt < deg) {
            const auto& tbl = v_dense[node.dense_table_idx];
            for (int w = 0; w < 4; ++w) {
                uint64_t bits = accept.w[w];
                while (bits) {
                    const unsigned b_off = static_cast<unsigned>(std::countr_zero(bits));
                    bits &= bits - 1ull;
                    const unsigned char byte = static_cast<unsigned char>((w << 6) | b_off);
                    const int child = tbl[byte];
                    if (child < 0) continue;
                    const int next = transit_locked(s, byte);
                    if (!dfa_[next].stacks.empty()) {
                        const bool next_kc = saw_key_close || (byte == '"' && is_key_close_state_locked(next));
                        pending_walk.push_back({child, next, next_kc});
                    }
                }
            }
        } else {
            for (uint32_t e = node.edge_start; e < node.edge_end; ++e) {
                const unsigned char byte = v_ebytes[e];
                if (!accept.test(byte)) continue;
                const int next = transit_locked(s, byte);
                if (!dfa_[next].stacks.empty()) {
                    const bool next_kc = saw_key_close || (byte == '"' && is_key_close_state_locked(next));
                    pending_walk.push_back({v_enext[e], next, next_kc});
                }
            }
        }
    }
    if (is_dense) {
        evict_dense_if_needed();
        entry->kind = CachedMask::Kind::Dense;
        entry->dense = std::move(dense);
        entry->packed.assign(words, 0);
        int pcount = 0;
        int pfirst = -1;
        for (int id = 0; id < vocab_n; ++id) {
            const uint8_t st = entry->dense[id];
            if (st == 1) {
                entry->packed[id >> 5] |= 1u << (id & 31);
                if (pfirst < 0) pfirst = id;
                ++pcount;
            } else if (st >= 2) {
                entry->conditional.push_back(id);
            }
        }
        if ((vocab_n & 31) && !entry->packed.empty()) entry->packed.back() &= (1u << (vocab_n & 31)) - 1u;
        entry->packed_vocab_n = vocab_n;
        entry->packed_count = pcount;
        entry->packed_first = pfirst;
        entry->has_packed = true;
        entry->has_conditional = !entry->conditional.empty();
        ++vc.dense_mask_count;
    } else {
        entry->kind = CachedMask::Kind::Sparse;
        entry->entries = std::move(sparse);
        pack_compact(*entry, /*base_string_body=*/false);
    }
    return store_and_publish(std::move(entry));
}

std::shared_ptr<const JsonGrammar::CachedMask> JsonGrammar::candidates(
    const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const {
    {
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        if (const auto* vc = find_vocab_cache_shared(vocab)) {
            if (const auto found = vc->mask_cache.find(state); found != vc->mask_cache.end()) {
                record_mask_hit();
                return found->second;
            }
        }
    }
    std::unique_lock<std::shared_mutex> lock(cache_mu_);
    auto& vc = vocab_cache_locked(vocab);
    return candidates_locked(vc, *vocab, state);
}

std::pair<JsonGrammar::StateFlags, const JsonGrammar::CachedMask*>
JsonGrammar::fast_flags_and_raw_mask(const StructuredVocabulary& vocab, int state) const noexcept {
    if (state >= 0 && state < fast_state_count_.load(std::memory_order_acquire)) {
        const FastChunk* chunk =
            fast_chunks_[static_cast<size_t>(state) >> kFastChunkShift].load(std::memory_order_acquire);
        const FastState& slot = chunk->slots[static_cast<size_t>(state) & (kFastChunkSize - 1)];
        const StateFlags flags{(slot.flags & kFastAccepting) != 0, (slot.flags & kFastSingleStack) != 0};
        if (flags.accepting) return {flags, nullptr};
        if (primary_vocab_id_.load(std::memory_order_acquire) == vocab.vocab_id) {
            if (const CachedMask* cm = slot.primary_mask.load(std::memory_order_acquire)) {
                record_mask_hit();
                return {flags, cm};
            }
        }
        return {flags, nullptr};
    }
    return {StateFlags{}, nullptr};
}

// Jump-forward reads the candidate set of a DFA state through this summary, so a state seen before answers
// |A| == 1 from at most kForcedTopK entries instead of a vocabulary scan. The first query of a state pays
// one candidates() walk, which a following mask() of that state reuses from mask_cache. A state's candidates
// depend only on the state, so a summary never expires; the schema check of status-2 candidates reads the
// current per-request text and runs on every query.
std::shared_ptr<const JsonGrammar::ForcedSummary> JsonGrammar::forced_summary(
    const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const {
    {
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        if (const auto* vc = find_vocab_cache_shared(vocab)) {
            if (const auto found = vc->forced_summaries.find(state); found != vc->forced_summaries.end()) {
                return found->second;
            }
        }
    }
    std::unique_lock<std::shared_mutex> lock(cache_mu_);
    auto& vc = vocab_cache_locked(vocab);
    if (const auto found = vc.forced_summaries.find(state); found != vc.forced_summaries.end()) {
        return found->second;
    }
    const auto cm_ptr = candidates_locked(vc, *vocab, state);
    const auto& cm = *cm_ptr;
    const auto& vocabulary = *vocab;
    auto summary = std::make_shared<ForcedSummary>();
    size_t total = 0;
    if (cm.kind == CachedMask::Kind::Sparse) {
        for (const auto& [tok_id, st] : cm.entries) {
            summary->plain += (st == 1);
            if (++total <= kForcedTopK) summary->few.emplace_back(tok_id, st);
        }
    } else if (cm.kind == CachedMask::Kind::FreeString) {
        const int body_plain = (int)vocabulary.string_body_mask.size() - (int)vocabulary.non_string_body_ids.size();
        summary->plain = body_plain;
        total = (size_t)body_plain;
        for (const auto& [tok_id, st] : cm.entries) {
            summary->plain += (st == 1);
            ++total;
        }
        if (total <= kForcedTopK) {
            for (int i = 0; i < (int)vocabulary.string_body_mask.size(); ++i)
                if (vocabulary.string_body_mask[i]) summary->few.emplace_back(i, uint8_t{1});
            for (const auto& [tok_id, st] : cm.entries) summary->few.emplace_back(tok_id, st);
        }
    } else {
        for (int i = 0; i < (int)cm.dense.size(); ++i) {
            if (!cm.dense[i]) continue;
            summary->plain += cm.dense[i] == 1;
            if (++total <= kForcedTopK) summary->few.emplace_back(i, cm.dense[i]);
        }
    }
    if (total > kForcedTopK) {
        summary->wide = true;
        summary->few = {};
    }
    return vc.forced_summaries.emplace(state, std::move(summary)).first->second;
}

StructuredGrammarStats JsonGrammar::cache_stats() const {
    std::shared_lock<std::shared_mutex> lock(cache_mu_);
    size_t masks = 0;
    for (const auto& entry : vocab_caches_) {
        if (!entry.vocab.expired()) masks += entry.mask_cache.size();
    }
    uint64_t hits = 0;
    for (const auto& stripe : mask_hit_stripes_) {
        hits += stripe.value.load(std::memory_order_relaxed);
    }
    return {dfa_.size(), masks, hits, mask_misses_.load(std::memory_order_relaxed)};
}


// ============================================================================
// Live-repository constrained string integration
// ============================================================================

struct LiveFieldConstraint {
    bool path = false;
    bool substring = false;
    bool require_unique_close = false;
    m5::XeLineWindow window{};
    bool annotated() const noexcept { return path || substring; }
};

struct LiveSchemaInfo {
    bool uses = false;
    LiveFieldConstraint root;
    std::unordered_map<std::string, LiveFieldConstraint> fields;
};

inline bool live_annotation_bool(const JsonVal& schema, const char* key, bool& present) {
    present = schema.has(key);
    if (!present) return false;
    const auto& v = schema.at(key);
    if (v.type != JsonVal::Bool) bad_schema(std::string(key) + " must be boolean");
    return v.b;
}

inline m5::XeLineWindow live_annotation_window(const JsonVal& schema) {
    m5::XeLineWindow out;
    if (!schema.has("x-xe-line-window")) return out;
    const auto& v = schema.at("x-xe-line-window");
    if (v.type != JsonVal::Array || v.arr.size() != 2 ||
        !v.arr[0].is_integral_number() || !v.arr[1].is_integral_number()) {
        bad_schema("x-xe-line-window must be [start_line,end_line]");
    }
    const int64_t a = v.arr[0].i64, b = v.arr[1].i64;
    if (a < 1 || b < a || b > std::numeric_limits<uint32_t>::max()) {
        bad_schema("x-xe-line-window must be a positive nondecreasing uint32 range");
    }
    out.start_line = static_cast<uint32_t>(a);
    out.end_line = static_cast<uint32_t>(b);
    return out;
}

inline bool schema_has_live_annotation_recursive(const JsonVal& v, size_t depth = 0) {
    if (depth > 64) bad_schema("live-repository annotation search is too deep");
    if (v.type == JsonVal::Object) {
        for (const auto& [key, child] : v.obj) {
            if (key == "x-xe-live-path" || key == "x-xe-live-substring" ||
                key == "x-xe-require-unique-close" || key == "x-xe-line-window") return true;
            if (schema_has_live_annotation_recursive(child, depth + 1)) return true;
        }
    } else if (v.type == JsonVal::Array) {
        for (const auto& child : v.arr)
            if (schema_has_live_annotation_recursive(child, depth + 1)) return true;
    }
    return false;
}

inline bool schema_type_is_string(const JsonVal& schema) {
    return schema.has("type") && schema.at("type").type == JsonVal::String && schema.at("type").str == "string";
}

inline LiveSchemaInfo analyze_live_schema(const JsonVal& schema) {
    LiveSchemaInfo info;
    if (!schema_has_live_annotation_recursive(schema)) return info;
    std::set<const JsonVal*> supported;
    const auto read_field = [&](const JsonVal& node) {
        LiveFieldConstraint f;
        bool present = false;
        f.path = live_annotation_bool(node, "x-xe-live-path", present);
        f.substring = live_annotation_bool(node, "x-xe-live-substring", present);
        f.require_unique_close = live_annotation_bool(node, "x-xe-require-unique-close", present);
        f.window = live_annotation_window(node);
        if (f.path && f.substring) bad_schema("x-xe-live-path and x-xe-live-substring are mutually exclusive");
        if ((f.require_unique_close || f.window.active()) && !f.substring)
            bad_schema("unique-close and line-window annotations require x-xe-live-substring");
        if (f.annotated() && !schema_type_is_string(node))
            bad_schema("live-repository annotations are supported only on type:string schemas");
        return f;
    };

    if (schema_type_is_string(schema)) {
        info.root = read_field(schema);
        if (info.root.annotated()) supported.insert(&schema);
    } else if (schema.has("type") && schema.at("type").type == JsonVal::String && schema.at("type").str == "object" &&
               schema.has("properties")) {
        for (const auto& [name, child] : schema.at("properties").obj) {
            auto f = read_field(child);
            if (!f.annotated()) continue;
            supported.insert(&child);
            info.fields.emplace(name, f);
        }
    }

    std::function<void(const JsonVal&, size_t)> validate_placement = [&](const JsonVal& node, size_t depth) {
        if (depth > 64) bad_schema("live-repository annotation placement is too deep");
        if (node.type == JsonVal::Object) {
            const auto true_flag = [&](const char* key) {
                return node.has(key) && node.at(key).type == JsonVal::Bool && node.at(key).b;
            };
            const bool annotated = true_flag("x-xe-live-path") || true_flag("x-xe-live-substring") ||
                                   true_flag("x-xe-require-unique-close") || node.has("x-xe-line-window");
            if (annotated && !supported.contains(&node)) {
                bad_schema("live-repository annotations must be on the root string or direct object string properties");
            }
            for (const auto& [_, child] : node.obj) validate_placement(child, depth + 1);
        } else if (node.type == JsonVal::Array) {
            for (const auto& child : node.arr) validate_placement(child, depth + 1);
        }
    };
    validate_placement(schema, 0);

    info.uses = info.root.annotated() || !info.fields.empty();
    if (!info.uses) return info;
    if (info.root.substring) bad_schema("x-xe-live-substring on a root string has no sibling live path field");

    std::optional<std::string> path_key;
    for (const auto& [name, f] : info.fields) {
        if (f.path) {
            if (path_key) bad_schema("exactly one x-xe-live-path string property is supported per schema");
            path_key = name;
        }
    }
    const bool path_required = schema.has("required") &&
        std::ranges::any_of(schema.at("required").arr, [&](const JsonVal& v) {
            return v.type == JsonVal::String && path_key && v.str == *path_key;
        });
    for (const auto& [name, f] : info.fields) {
        if (!f.substring) continue;
        if (!path_key) bad_schema("x-xe-live-substring requires a sibling x-xe-live-path string property");
        if (!path_required) bad_schema("the x-xe-live-path property must be required when x-xe-live-substring is used");
        // compile() emits object properties in lexicographic order. Requiring the path
        // first makes target activation deterministic instead of silently unconstrained.
        if (!(*path_key < name)) {
            bad_schema("the x-xe-live-path property must sort before every x-xe-live-substring property");
        }
    }
    return info;
}

inline std::string decode_json_key_bytes(std::string_view encoded) {
    std::string out;
    const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < encoded.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(encoded[i]);
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (++i >= encoded.size()) throw std::runtime_error("truncated JSON key escape");
        const char e = encoded[i];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (i + 4 >= encoded.size()) throw std::runtime_error("truncated JSON key unicode escape");
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    const int h = hex(encoded[++i]);
                    if (h < 0) throw std::runtime_error("invalid JSON key unicode escape");
                    cp = (cp << 4) | static_cast<uint32_t>(h);
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < encoded.size() && encoded[i + 1] == '\\' && encoded[i + 2] == 'u') {
                    uint32_t lo = 0;
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        const int h = hex(encoded[i + 3 + k]);
                        if (h < 0) { ok = false; break; }
                        lo = (lo << 4) | static_cast<uint32_t>(h);
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        i += 6;
                    }
                }
                json_append_utf8(out, cp);
                break;
            }
            default: throw std::runtime_error("invalid JSON key escape");
        }
    }
    return out;
}

inline std::vector<std::string> scan_live_repo_paths(const std::filesystem::path& root) {
    struct Item { std::filesystem::path abs; std::string rel; unsigned depth; };
    std::vector<Item> stack{{root, "", 0}};
    std::vector<std::string> paths;
    size_t visited = 0;
    while (!stack.empty()) {
        auto item = std::move(stack.back());
        stack.pop_back();
        if (++visited > 20000 || item.depth > 32) break;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(item.abs, std::filesystem::directory_options::skip_permission_denied, ec), end;
             !ec && it != end; it.increment(ec)) {
            const auto& entry = *it;
            std::error_code sec;
            if (entry.is_symlink(sec) || sec) continue;
            const std::string name = entry.path().filename().string();
            const std::string rel = item.rel.empty() ? name : item.rel + "/" + name;
            if (name == ".git") continue;
            if (entry.is_directory(sec) && !sec) {
                stack.push_back({entry.path(), rel, item.depth + 1});
            } else if (entry.is_regular_file(sec) && !sec &&
                       !m5::forbidden_repo_component_or_secret(std::filesystem::path(rel), false)) {
                paths.push_back(rel);
            }
        }
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return paths;
}

class LiveRepoConstraintRuntimeImpl final : public LiveRepoConstraintRuntime {
public:
    LiveRepoConstraintRuntimeImpl(const Tokenizer& tokenizer, const std::string& root)
        : gate(root),
          vocab(m5::TargetVocabIndex::build(tokenizer)),
          paths(m5::LiveRepoPathIndex::build(scan_live_repo_paths(gate.root()))),
          cache(gate, vocab, {}, 256ull * 1024ull * 1024ull, 4ull * 1024ull * 1024ull, 1) {}

    // Path inventory is refreshed once per structured request. Existing requests keep
    // their immutable shared snapshot; a replacement or deletion can only fail closed
    // later because every file read is independently descriptor-confined and fingerprinted.
    void refresh_paths() {
        auto fresh = m5::LiveRepoPathIndex::build(scan_live_repo_paths(gate.root()));
        std::lock_guard<std::mutex> lock(paths_mu);
        if (fresh->paths != paths->paths) paths = std::move(fresh);
    }

    std::shared_ptr<const m5::LiveRepoPathIndex> current_paths() const {
        std::lock_guard<std::mutex> lock(paths_mu);
        return paths;
    }

    m5::RepoGroundingRoot gate;
    std::shared_ptr<m5::TargetVocabIndex> vocab;
    mutable std::mutex paths_mu;
    std::shared_ptr<m5::LiveRepoPathIndex> paths;
    m5::RepoIndexCache cache;
};

struct LiveController {
    struct Frame {
        char kind = '{';
        int phase = 0; // object: key,colon,value,comma; array: value,comma
    };

    enum class DelegateKind : uint8_t { None, Path, Substring };

    LiveSchemaInfo info;
    std::shared_ptr<LiveRepoConstraintRuntimeImpl> runtime;
    const JsonGrammar* grammar = nullptr;
    std::vector<Frame> frames;
    bool in_string = false;
    bool string_escape = false;
    bool string_is_key = false;
    bool root_value_started = false;
    std::string encoded_key;
    std::string current_key;
    std::string active_key;
    DelegateKind active = DelegateKind::None;
    std::unique_ptr<m5::RepoPathMasker> path_masker;
    std::unique_ptr<m5::TargetSubstringMasker> substring_masker;
    std::string selected_path;
    std::optional<m5::RepoIndexKey> selected_path_key;

    LiveController() = default;
    LiveController(LiveSchemaInfo schema_info, std::shared_ptr<LiveRepoConstraintRuntimeImpl> rt,
                   const JsonGrammar* g)
        : info(std::move(schema_info)), runtime(std::move(rt)), grammar(g) {}
    LiveController(const LiveController& other)
        : info(other.info), runtime(other.runtime), grammar(other.grammar), frames(other.frames),
          in_string(other.in_string), string_escape(other.string_escape), string_is_key(other.string_is_key),
          root_value_started(other.root_value_started),
          encoded_key(other.encoded_key), current_key(other.current_key), active_key(other.active_key),
          active(other.active), selected_path(other.selected_path), selected_path_key(other.selected_path_key) {
        if (other.path_masker) path_masker = std::make_unique<m5::RepoPathMasker>(*other.path_masker);
        if (other.substring_masker) substring_masker = std::make_unique<m5::TargetSubstringMasker>(*other.substring_masker);
    }
    LiveController& operator=(const LiveController& other) {
        if (this == &other) return *this;
        info = other.info;
        runtime = other.runtime;
        grammar = other.grammar;
        frames = other.frames;
        in_string = other.in_string;
        string_escape = other.string_escape;
        string_is_key = other.string_is_key;
        root_value_started = other.root_value_started;
        encoded_key = other.encoded_key;
        current_key = other.current_key;
        active_key = other.active_key;
        active = other.active;
        selected_path = other.selected_path;
        selected_path_key = other.selected_path_key;
        path_masker.reset();
        substring_masker.reset();
        if (other.path_masker) path_masker = std::make_unique<m5::RepoPathMasker>(*other.path_masker);
        if (other.substring_masker) substring_masker = std::make_unique<m5::TargetSubstringMasker>(*other.substring_masker);
        return *this;
    }

    const LiveFieldConstraint* constraint_for_key(const std::string& key) const {
        const auto it = info.fields.find(key);
        return it == info.fields.end() ? nullptr : &it->second;
    }

    void finish_value() {
        if (frames.empty()) return;
        if (frames.back().kind == '{') frames.back().phase = 3;
        else frames.back().phase = 1;
    }

    bool at_constrained_value_start() const {
        if (active != DelegateKind::None || in_string) return false;
        if (frames.empty()) return info.root.annotated() && !root_value_started;
        if (frames.size() != 1 || frames.back().kind != '{' || frames.back().phase != 2) return false;
        const auto* f = constraint_for_key(current_key);
        return f && f->annotated();
    }

    // Consumes plain outer JSON bytes until the end or until a constrained string opens.
    // The returned count includes the opening quote when entry is true; content bytes are left to the delegate.
    std::pair<size_t, bool> scan_until_entry(std::string_view bytes) {
        for (size_t i = 0; i < bytes.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(bytes[i]);
            if (in_string) {
                if (string_escape) {
                    if (string_is_key) encoded_key.push_back(static_cast<char>(c));
                    string_escape = false;
                } else if (c == '\\') {
                    if (string_is_key) encoded_key.push_back(static_cast<char>(c));
                    string_escape = true;
                } else if (c == '"') {
                    in_string = false;
                    if (string_is_key) {
                        current_key = decode_json_key_bytes(encoded_key);
                        if (!frames.empty() && frames.back().kind == '{') frames.back().phase = 1;
                    } else {
                        finish_value();
                    }
                } else if (string_is_key) {
                    encoded_key.push_back(static_cast<char>(c));
                }
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            if (c == '"') {
                const bool object_key = !frames.empty() && frames.back().kind == '{' && frames.back().phase == 0;
                string_is_key = object_key;
                encoded_key.clear();
                if (!object_key) {
                    bool constrained = false;
                    if (frames.empty()) constrained = info.root.annotated() && !root_value_started;
                    else if (frames.size() == 1 && frames.back().kind == '{' && frames.back().phase == 2) {
                        const auto* f = constraint_for_key(current_key);
                        constrained = f && f->annotated();
                    }
                    if (constrained) {
                        if (frames.empty()) root_value_started = true;
                        active_key = frames.empty() ? std::string() : current_key;
                        in_string = true;
                        string_escape = false;
                        return {i + 1, true};
                    }
                }
                in_string = true;
                string_escape = false;
                continue;
            }
            if (c == '{' || c == '[') {
                frames.push_back({static_cast<char>(c), 0});
                continue;
            }
            if (c == '}' || c == ']') {
                if (!frames.empty()) frames.pop_back();
                finish_value();
                continue;
            }
            if (c == ':' && !frames.empty() && frames.back().kind == '{') {
                frames.back().phase = 2;
                continue;
            }
            if (c == ',' && !frames.empty()) {
                frames.back().phase = 0;
                continue;
            }
        }
        return {bytes.size(), false};
    }

    m5::OuterFollowMask outer_follow_for(int grammar_start, const std::string& outer_bytes,
                                         const std::string& committed_text) const {
        const int after_open = grammar->consume(grammar_start, outer_bytes);
        if (after_open < 0) throw std::runtime_error("live-repository opening quote is not grammar-valid");
        const std::string text_at_open = committed_text + outer_bytes;
        const JsonGrammar* g = grammar;
        return runtime->vocab->build_outer_follow_mask([g, after_open, text_at_open](std::string_view suffix) {
            std::string close;
            close.reserve(suffix.size() + 1);
            close.push_back('"');
            close.append(suffix);
            const int next = g->consume(after_open, close);
            if (next < 0) return false;
            const auto flags = g->state_flags(next);
            return !flags.accepting || g->documents_match(text_at_open + close);
        });
    }

    void activate(const std::string& key, int grammar_start, const std::string& outer_bytes,
                  const std::string& committed_text) {
        const LiveFieldConstraint* f = nullptr;
        if (frames.empty()) f = &info.root;
        else {
            const auto it = info.fields.find(key);
            if (it != info.fields.end()) f = &it->second;
        }
        if (!f || !f->annotated()) throw std::runtime_error("live-repository activation without annotation");
        auto outer = outer_follow_for(grammar_start, outer_bytes, committed_text);
        if (f->path) {
            path_masker = std::make_unique<m5::RepoPathMasker>(runtime->current_paths(), runtime->vocab, std::move(outer));
            active = DelegateKind::Path;
            return;
        }
        if (selected_path.empty()) throw std::runtime_error("live substring target has no captured repository path");
        std::shared_ptr<const m5::LiveFileSamIndex> sam;
        if (selected_path_key) sam = runtime->cache.wait_ready(*selected_path_key, std::chrono::milliseconds(2));
        if (!sam) sam = runtime->cache.get_or_build(selected_path, f->window);
        m5::TargetSubstringOptions opts;
        opts.require_unique_close = f->require_unique_close;
        opts.terminal_policy = m5::UniqueCloseTerminalPolicy::FailClosed;
        substring_masker = std::make_unique<m5::TargetSubstringMasker>(sam, std::move(outer), 1, opts);
        active = DelegateKind::Substring;
    }

    bool delegate_closed() const noexcept {
        if (active == DelegateKind::Path) return path_masker && path_masker->closed();
        if (active == DelegateKind::Substring) return substring_masker && substring_masker->closed();
        return false;
    }

    std::string delegate_suffix() const {
        if (active == DelegateKind::Path && path_masker) return path_masker->outer_suffix_emitted();
        if (active == DelegateKind::Substring && substring_masker) return substring_masker->outer_suffix_emitted();
        return {};
    }

    bool accept_delegate_bytes(std::string_view bytes) {
        if (active == DelegateKind::Path) return path_masker && path_masker->accept_bytes(bytes);
        if (active == DelegateKind::Substring) return substring_masker && substring_masker->accept_bytes(bytes);
        return false;
    }

    // Transactionally consume one tokenizer fragment. Controlled string content is removed
    // from outer_bytes; opening/closing quotes and ordinary JSON syntax remain in exact order.
    bool process_token(std::string_view bytes, std::string& outer_bytes,
                       int grammar_start, const std::string& committed_text) {
        size_t pos = 0;
        while (pos < bytes.size()) {
            if (active != DelegateKind::None) {
                const std::string_view rem = bytes.substr(pos);
                if (!accept_delegate_bytes(rem)) return false;
                if (!delegate_closed()) return true;
                const std::string suffix = delegate_suffix();
                const size_t through_quote = rem.size() - suffix.size();
                if (through_quote == 0) return false;
                pos += through_quote;
                outer_bytes.push_back('"');
                if (active == DelegateKind::Path && path_masker) {
                    selected_path = path_masker->raw_path_emitted();
                    try {
                        selected_path_key = runtime->cache.prefetch_async(selected_path);
                    } catch (...) {
                        return false;
                    }
                }
                active = DelegateKind::None;
                path_masker.reset();
                substring_masker.reset();
                in_string = false;
                finish_value();
                continue;
            }
            const auto [n, entry] = scan_until_entry(bytes.substr(pos));
            if (n == 0) return false;
            const size_t scan_pos = pos;
            outer_bytes.append(bytes.substr(pos, n));
            pos += n;
            if (entry) {
                try {
                    activate(active_key, grammar_start, outer_bytes, committed_text);
                } catch (...) {
                    return false;
                }
            }
            if (pos == scan_pos) return false;
        }
        return true;
    }
};


// Tracks seen keys per active JSON object for json_schema grammars that contain open objects.
// Rejects repeated keys at key-close time so strict unique_fields validation at '}' cannot deadlock.
struct OpenObjectKeyTracker {
    enum class Container : uint8_t { Object, Array };
    enum class Expect : uint8_t { KeyOrClose, Key, Colon, Value, CommaOrClose };
    struct Frame {
        Container kind;
        Expect expect;
        std::unordered_set<std::string> keys;
    };

    std::vector<Frame> stack;
    bool in_string = false;
    bool string_is_key = false;
    bool escape = false;
    std::string key_raw;

    void reset() {
        stack.clear();
        in_string = false;
        string_is_key = false;
        escape = false;
        key_raw.clear();
    }

    static bool decode_key(std::string_view raw_quoted, std::string& out) {
        if (raw_quoted.size() < 2 || raw_quoted.front() != '"' || raw_quoted.back() != '"') return false;
        if (raw_quoted.find('\\') == std::string_view::npos) {
            out.assign(raw_quoted.data() + 1, raw_quoted.size() - 2);
            return true;
        }
        JsonVal parsed;
        if (!JsonParser::try_parse_strict(raw_quoted, parsed) || parsed.type != JsonVal::String) {
            return false;
        }
        out = std::move(parsed.str);
        return true;
    }

    static bool is_ws(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    bool allows(std::string_view bytes) const {
        if (bytes.empty()) return true;
        struct ProbeFrame {
            Container kind;
            Expect expect;
            int base_index;
            std::vector<std::string> added_keys;
        };
        std::vector<ProbeFrame> pstack;
        pstack.reserve(stack.size() + 2);
        for (int i = 0; i < (int)stack.size(); ++i) {
            pstack.push_back({stack[i].kind, stack[i].expect, i, {}});
        }
        bool p_in_string = in_string;
        bool p_string_is_key = string_is_key;
        bool p_escape = escape;
        std::string p_key_raw;
        if (p_in_string && p_string_is_key) p_key_raw = key_raw;
        std::string decoded;

        for (const char ch_s : bytes) {
            const auto c = static_cast<unsigned char>(ch_s);
            if (p_in_string) {
                if (p_string_is_key) p_key_raw.push_back(ch_s);
                if (p_escape) {
                    p_escape = false;
                } else if (c == '\\') {
                    p_escape = true;
                } else if (c == '"') {
                    p_in_string = false;
                    if (p_string_is_key) {
                        p_string_is_key = false;
                        if (!decode_key(p_key_raw, decoded)) return false;
                        if (!pstack.empty() && pstack.back().kind == Container::Object) {
                            auto& top = pstack.back();
                            if (top.base_index >= 0 && stack[top.base_index].keys.contains(decoded)) return false;
                            for (const auto& k : top.added_keys) {
                                if (k == decoded) return false;
                            }
                            top.added_keys.push_back(decoded);
                            top.expect = Expect::Colon;
                        }
                        p_key_raw.clear();
                    } else if (!pstack.empty()) {
                        pstack.back().expect = Expect::CommaOrClose;
                    }
                }
                continue;
            }
            if (is_ws(c)) continue;
            if (c == '{') {
                pstack.push_back({Container::Object, Expect::KeyOrClose, -1, {}});
            } else if (c == '}') {
                if (!pstack.empty()) pstack.pop_back();
                if (!pstack.empty()) pstack.back().expect = Expect::CommaOrClose;
            } else if (c == '[') {
                pstack.push_back({Container::Array, Expect::Value, -1, {}});
            } else if (c == ']') {
                if (!pstack.empty()) pstack.pop_back();
                if (!pstack.empty()) pstack.back().expect = Expect::CommaOrClose;
            } else if (c == ':') {
                if (!pstack.empty() && pstack.back().kind == Container::Object) pstack.back().expect = Expect::Value;
            } else if (c == ',') {
                if (!pstack.empty()) {
                    pstack.back().expect =
                        pstack.back().kind == Container::Object ? Expect::Key : Expect::Value;
                }
            } else if (c == '"') {
                p_in_string = true;
                p_escape = false;
                p_string_is_key = !pstack.empty() && pstack.back().kind == Container::Object &&
                                  (pstack.back().expect == Expect::KeyOrClose ||
                                   pstack.back().expect == Expect::Key);
                if (p_string_is_key) {
                    p_key_raw.clear();
                    p_key_raw.push_back('"');
                }
            } else {
                if (!pstack.empty() && pstack.back().expect == Expect::Value) {
                    pstack.back().expect = Expect::CommaOrClose;
                }
            }
        }
        return true;
    }

    bool consume(std::string_view bytes) {
        std::string decoded;
        for (const char ch_s : bytes) {
            const auto c = static_cast<unsigned char>(ch_s);
            if (in_string) {
                if (string_is_key) key_raw.push_back(ch_s);
                if (escape) {
                    escape = false;
                } else if (c == '\\') {
                    escape = true;
                } else if (c == '"') {
                    in_string = false;
                    if (string_is_key) {
                        string_is_key = false;
                        if (!decode_key(key_raw, decoded)) return false;
                        if (!stack.empty() && stack.back().kind == Container::Object) {
                            if (!stack.back().keys.insert(std::move(decoded)).second) return false;
                            stack.back().expect = Expect::Colon;
                        }
                        key_raw.clear();
                    } else if (!stack.empty()) {
                        stack.back().expect = Expect::CommaOrClose;
                    }
                }
                continue;
            }
            if (is_ws(c)) continue;
            if (c == '{') {
                stack.push_back({Container::Object, Expect::KeyOrClose, {}});
            } else if (c == '}') {
                if (!stack.empty()) stack.pop_back();
                if (!stack.empty()) stack.back().expect = Expect::CommaOrClose;
            } else if (c == '[') {
                stack.push_back({Container::Array, Expect::Value, {}});
            } else if (c == ']') {
                if (!stack.empty()) stack.pop_back();
                if (!stack.empty()) stack.back().expect = Expect::CommaOrClose;
            } else if (c == ':') {
                if (!stack.empty() && stack.back().kind == Container::Object) stack.back().expect = Expect::Value;
            } else if (c == ',') {
                if (!stack.empty()) {
                    stack.back().expect =
                        stack.back().kind == Container::Object ? Expect::Key : Expect::Value;
                }
            } else if (c == '"') {
                in_string = true;
                escape = false;
                string_is_key = !stack.empty() && stack.back().kind == Container::Object &&
                                (stack.back().expect == Expect::KeyOrClose ||
                                 stack.back().expect == Expect::Key);
                if (string_is_key) {
                    key_raw.clear();
                    key_raw.push_back('"');
                }
            } else {
                if (!stack.empty() && stack.back().expect == Expect::Value) {
                    stack.back().expect = Expect::CommaOrClose;
                }
            }
        }
        return true;
    }
};

struct StructuredOutput::State {
    std::shared_ptr<const JsonGrammar> owner;
    const JsonGrammar& grammar;
    const Tokenizer& tok;
    std::shared_ptr<const StructuredVocabulary> vocabulary;
    bool thinking;
    int thinking_start;
    std::string delimiter;
    std::string pending;
    std::string text;
    mutable std::string status2_scratch_;
    OpenObjectKeyTracker key_tracker;
    int current;
    std::shared_ptr<LiveRepoConstraintRuntimeImpl> live_runtime;
    std::unique_ptr<LiveController> live;
    std::vector<uint32_t> gpu_base, gpu_words;
    // A resolved base belongs to one prefix on this request, not merely to its syntax DFA state:
    // text-dependent schema validation and reasoning suffixes make the same DFA prefix-specific.
    int gpu_base_vocab = -1;
    bool gpu_done = false;
    std::string gpu_joined;
    const JsonGrammar::CachedMask* pinned_fast_mask = nullptr;
    std::shared_ptr<const JsonGrammar::CachedMask> pinned_mask;
    int pinned_vocab = -1;

    State(std::shared_ptr<const JsonGrammar> g, const Tokenizer& t, std::shared_ptr<const StructuredVocabulary> v,
          bool think, std::string_view end, int start, std::shared_ptr<LiveRepoConstraintRuntime> live_repo)
        : owner(std::move(g)), grammar(*owner), tok(t),
          vocabulary(v ? std::move(v) : build_structured_vocabulary(t)),
          thinking(think), thinking_start(start), delimiter(end),
          current(grammar.initial_state()),
          gpu_base((vocabulary->raw_tokens.size() + 31) / 32),
          gpu_words((vocabulary->raw_tokens.size() + 31) / 32) {
        const LiveSchemaInfo live_info = analyze_live_schema(grammar.schema);
        if (!live_info.uses) return;
        live_runtime = std::dynamic_pointer_cast<LiveRepoConstraintRuntimeImpl>(live_repo);
        if (!live_runtime) {
            throw std::invalid_argument(
                "response_format uses live-repository annotations but --repo-grounding-root is disabled");
        }
        live_runtime->refresh_paths();
        live = std::make_unique<LiveController>(live_info, live_runtime, &grammar);
    }

    bool live_boundary_allows(int token) const {
        if (!live || token < 0 || token >= static_cast<int>(vocabulary->raw_tokens.size())) return true;
        try {
            LiveController probe(*live);
            std::string outer;
            return probe.process_token(vocabulary->raw_tokens[token], outer, current, text);
        } catch (...) {
            return false;
        }
    }

    void apply_live_boundary(float* logits, int size) {
        if (!live || !live->at_constrained_value_start()) return;
        constexpr float blocked = -std::numeric_limits<float>::infinity();
        bool any = false;
        for (int id = 0; id < size; ++id) {
            if (!std::isfinite(logits[id])) continue;
            if (!live_boundary_allows(id)) logits[id] = blocked;
            else any = true;
        }
        if (!any) throw std::runtime_error("no valid token can enter the live-repository constrained string");
    }

    bool status2_matches(int token, std::unordered_map<std::string_view, bool>& memo) const {
        const std::string_view trimmed = trim_json_ws_right(vocabulary->raw_tokens[token]);
        if (const auto it = memo.find(trimmed); it != memo.end()) return it->second;
        if (status2_scratch_.size() < text.size() ||
            std::memcmp(status2_scratch_.data(), text.data(), text.size()) != 0) {
            status2_scratch_.assign(text);
        } else {
            status2_scratch_.resize(text.size());
        }
        status2_scratch_.append(trimmed);
        const bool ok = grammar.documents_match(status2_scratch_);
        memo.emplace(trimmed, ok);
        return ok;
    }

    bool status3_allows(int token) const {
        if (!grammar.has_open_object()) return true;
        return key_tracker.allows(vocabulary->raw_tokens[token]);
    }

    // The single token mask() leaves finite in this state when it is not EOS, else -1. Mirrors mask() line by
    // line for a logits row of at least vocabulary size.
    int forced_token(const std::set<int>& eos) {
        // Dynamic file-content constraints are intentionally outside Agentic Turbo's
        // static forced-summary proof. Disable jump-forward rather than approximate it.
        if (live) return -1;
        if (thinking || thinking_start >= 0) return -1;
        const auto flags = grammar.state_flags(current);
        const bool done = flags.accepting && grammar.documents_match(text);
        // A complete document keeps every EOS id allowed (EOS is in A); a terminal one allows nothing else.
        if (done && (flags.single_stack || std::ranges::any_of(eos, [](int id) { return id >= 0; })))
            return -1;
        int found = -1, count = 0;
        std::unordered_map<std::string_view, bool> doc_memo;
        const auto visit = [&](int token, uint8_t status) {
            if (eos.contains(token)) return true;
            if (status == 2 && !status2_matches(token, doc_memo)) return true;
            if (status == 3 && !status3_allows(token)) return true;
            found = token;
            return ++count < 2;
        };
        const auto summary_ptr = grammar.forced_summary(vocabulary, current);
        const auto& summary = *summary_ptr;
        if (!summary.wide) {
            for (const auto& [token, status] : summary.few)
                if (!visit(token, status)) return -1;
        } else {
            // Each EOS id removes at most one status-1 candidate.
            if (summary.plain - (int)eos.size() >= 2) return -1;
            const auto cm_ptr = grammar.candidates(vocabulary, current);
            const auto& cm = *cm_ptr;
            if (cm.kind == JsonGrammar::CachedMask::Kind::Sparse) {
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else if (cm.kind == JsonGrammar::CachedMask::Kind::FreeString) {
                for (int i = 0; i < (int)vocabulary->string_body_mask.size(); ++i)
                    if (vocabulary->string_body_mask[i] && !visit(i, 1)) return -1;
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else {
                for (int i = 0; i < (int)cm.dense.size(); ++i)
                    if (cm.dense[i] && !visit(i, cm.dense[i])) return -1;
            }
        }
        return count == 1 ? found : -1;
    }
};

namespace {

std::shared_ptr<const JsonGrammar> cached_schema_grammar(const JsonVal& schema, bool tool = false) {
    static constexpr size_t kMaxCachedGrammars = 64;
    struct SchemaGrammarCache {
        std::mutex mu;
        std::list<std::pair<std::string, std::shared_ptr<const JsonGrammar>>> lru;
        std::unordered_map<std::string,
                           std::list<std::pair<std::string, std::shared_ptr<const JsonGrammar>>>::iterator> index;
    };
    static SchemaGrammarCache cache;
    const std::string key = (tool ? "tool:" : "") + json_stringify_py(schema);
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        if (const auto it = cache.index.find(key); it != cache.index.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
            return it->second->second;
        }
    }
    auto compiled = std::make_shared<const JsonGrammar>(schema, false, tool);
    std::lock_guard<std::mutex> lock(cache.mu);
    if (const auto it = cache.index.find(key); it != cache.index.end()) {
        cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
        return it->second->second;
    }
    if (cache.lru.size() >= kMaxCachedGrammars) {
        cache.index.erase(cache.lru.back().first);
        cache.lru.pop_back();
    }
    cache.lru.emplace_front(key, std::move(compiled));
    cache.index.emplace(cache.lru.front().first, cache.lru.begin());
    return cache.lru.front().second;
}

} // namespace

namespace {

void schema_safety_walk(const JsonVal& root, const JsonVal& node, std::set<const JsonVal*>& active_nodes,
                        std::set<const JsonVal*>& active_refs, int depth) {
    if (depth > 64) bad_schema("schema nesting depth exceeds 64");
    if (node.type == JsonVal::Bool || node.type == JsonVal::Null || node.type == JsonVal::String ||
        node.type == JsonVal::Number)
        return;
    if (node.type != JsonVal::Object && node.type != JsonVal::Array)
        bad_schema("each subschema must be an object or boolean");
    if (!active_nodes.insert(&node).second) bad_schema("recursive schema structure is not supported");
    auto leave = [&] { active_nodes.erase(&node); };
    if (node.type == JsonVal::Array) {
        for (const auto& child : node.arr) schema_safety_walk(root, child, active_nodes, active_refs, depth + 1);
        leave();
        return;
    }
    if (node.has("$ref")) {
        const auto& ref = node.at("$ref");
        if (ref.type != JsonVal::String) bad_schema("$ref must be a string");
        const JsonVal& target = resolve(root, ref.str);
        if (!active_refs.insert(&target).second) bad_schema("recursive or cyclic $ref schema is not supported");
        schema_safety_walk(root, target, active_nodes, active_refs, depth + 1);
        active_refs.erase(&target);
    }
    if (node.has("maxLength")) {
        const auto& val = node.at("maxLength");
        if (val.type != JsonVal::Number || !val.is_integral_number() || val.num < 0)
            bad_schema("maxLength must be a nonnegative integer");
        // No upper bound here: tool schemas only describe arguments, and agents declare limits such as 100000.
        // The grammar compiler keeps its own bound (check_schema); a tool grammar above it falls back to object syntax.
    }
    for (const auto& [key, val] : node.obj) {
        if (key == "properties" || key == "$defs" || key == "definitions" || key == "patternProperties" ||
            key == "dependentSchemas") {
            if (val.type != JsonVal::Object) bad_schema(key + " must be an object");
            for (const auto& [_, child] : val.obj)
                schema_safety_walk(root, child, active_nodes, active_refs, depth + 1);
        } else if (key == "items" || key == "additionalProperties" || key == "contains" || key == "not" ||
                   key == "propertyNames" || key == "if" || key == "then" || key == "else" || key == "unevaluatedProperties") {
            schema_safety_walk(root, val, active_nodes, active_refs, depth + 1);
        } else if (key == "anyOf" || key == "oneOf" || key == "allOf" || key == "prefixItems") {
            if (val.type != JsonVal::Array) bad_schema(key + " must be an array");
            for (const auto& child : val.arr)
                schema_safety_walk(root, child, active_nodes, active_refs, depth + 1);
        }
    }
    leave();
}

} // namespace

void validate_json_schema_safety(const JsonVal& schema) {
    std::set<const JsonVal*> active_nodes, active_refs;
    schema_safety_walk(schema, schema, active_nodes, active_refs, 0);
}

StructuredConstraintSpec parse_response_format(const JsonVal& body) {
    if (!body.has("response_format") || body.at("response_format").type == JsonVal::Null) return {};
    const auto& format = body.at("response_format");
    if (!format.has("type") || format.at("type").type != JsonVal::String)
        throw std::invalid_argument("response_format.type must be a string");
    const auto& type = format.at("type").str;
    if (type == "text") return {};
    if (type == "json_object") {
        static const auto kJsonObjectGrammar = std::make_shared<const JsonGrammar>(JsonVal{}, true);
        return {StructuredConstraintSpec::Mode::JsonObject, kJsonObjectGrammar};
    }
    if (type == "ril") {
        JsonGrammar::RilSpec ril{};
        for (const auto& [k, v] : format.obj) {
            if (k == "type") continue;
            if (k == "delimiter") {
                if (v.type != JsonVal::String || (v.str != "guillemet" && v.str != "ascii"))
                    throw std::invalid_argument("response_format.delimiter must be 'guillemet' or 'ascii'");
                ril.ascii_delimiters = (v.str == "ascii");
            } else if (k == "max_actions") {
                if (!v.is_integral_number() || v.i64 < 1 || v.i64 > 16)
                    throw std::invalid_argument("response_format.max_actions must be an integer in 1..16");
                ril.max_actions = static_cast<int>(v.i64);
            } else {
                throw std::invalid_argument("unsupported response_format field for ril: " + k);
            }
        }
        static std::mutex ril_mu;
        static std::map<std::pair<bool, int>, std::shared_ptr<const JsonGrammar>> ril_cache;
        std::lock_guard<std::mutex> lk(ril_mu);
        const auto key = std::make_pair(ril.ascii_delimiters, ril.max_actions);
        auto& entry = ril_cache[key];
        if (!entry) entry = std::make_shared<const JsonGrammar>(ril);
        return {StructuredConstraintSpec::Mode::Ril, entry};
    }
    if (type != "json_schema") throw std::invalid_argument("unsupported response_format.type " + type);
    if (!format.has("json_schema")) bad_schema("missing json_schema field");
    const auto& wrapper = format.at("json_schema");
    if (!wrapper.has("name") || wrapper.at("name").type != JsonVal::String || wrapper.at("name").str.empty())
        bad_schema("name must be a non-empty string");
    if (wrapper.has("strict") && wrapper.at("strict").type != JsonVal::Bool) bad_schema("strict must be boolean");
    if (!wrapper.has("schema")) bad_schema("missing schema");
    return {StructuredConstraintSpec::Mode::JsonSchema, cached_schema_grammar(wrapper.at("schema"))};
}

namespace {

// Preserve the caller's additionalProperties policy, including the open default.
void strip_tool_refinements(JsonVal& schema) {
    if (schema.type != JsonVal::Object) return;
    // Keep the structural grammar when the caller adds scalar refinements.
    // The tool executor still needs to check the original schema and values.
    for (const char* key : {"pattern", "minLength", "format", "minimum", "maximum",
                            "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minItems", "maxItems"})
        schema.obj.erase(key);
    for (auto& [k, child] : schema.obj) {
        if (k == "items" || k == "additionalProperties") strip_tool_refinements(child);
        else if (k == "properties" || k == "$defs" || k == "definitions") {
            for (auto& field : child.obj) strip_tool_refinements(field.second);
        } else if (k == "anyOf" || k == "oneOf") {
            for (auto& alt : child.arr) strip_tool_refinements(alt);
        }
    }
}

StructuredConstraintSpec tool_argument_spec(const JsonVal& fn) {
    if (fn.has("parameters") && fn.at("parameters").type == JsonVal::Object) {
        auto schema = fn.at("parameters");
        if (!schema.has("type")) {
            schema.obj["type"].type = JsonVal::String;
            schema.obj["type"].str = "object";
        }
        // A non-object root, live repository annotations, or an unsupported keyword
        // must never turn off JSON constraints for this tool or its siblings.
        if (schema.at("type").str == "object" && !schema.has("$ref") && !schema.has("oneOf") &&
            !schema.has("anyOf") && !schema.has("const") && !schema.has("enum") &&
            !schema_has_live_annotation_recursive(schema)) {
            strip_tool_refinements(schema);
            try {
                return {StructuredConstraintSpec::Mode::JsonSchema, cached_schema_grammar(schema, true)};
            } catch (const std::invalid_argument&) {
                // Tools do not promise full JSON Schema support. Use object syntax below.
            }
        }
    }
    static const auto object = std::make_shared<const JsonGrammar>(JsonVal{}, true);
    return {StructuredConstraintSpec::Mode::JsonObject, object};
}

} // namespace

MistralToolConstraint::MistralToolConstraint(const Tokenizer& tok, std::shared_ptr<const StructuredVocabulary> vocab,
                                             const JsonVal& chat_tools, const ChatTemplateOptions& opt)
    : tok_(tok), vocab_(std::move(vocab)), open_id_(tok.token_to_id("[TOOL_CALLS]")), args_id_(tok.token_to_id("[ARGS]")) {
    if (open_id_ < 0 || args_id_ < 0 || !tok.is_special_token(open_id_) || !tok.is_special_token(args_id_))
        throw std::invalid_argument("Mistral tool grammar requires [TOOL_CALLS] and [ARGS] control tokens");
    int forced = -1;
    for (const auto& tool : chat_tools.arr) {
        const auto& fn = tool.at("function");
        const auto& name = fn.at("name").str;
        const auto ids = tok.encode(name, false, false);
        if (ids.empty() || tok.decode(ids, true) != name || name.find('[') != std::string::npos)
            throw std::invalid_argument("Mistral tool name cannot be represented unambiguously");
        int n = 0;
        for (int id : ids) {
            auto [it, inserted] = names_[n].next.emplace(id, (int)names_.size());
            n = it->second;
            if (inserted) names_.emplace_back();
        }
        if (names_[n].spec.grammar) throw std::invalid_argument("duplicate Mistral tool name");
        names_[n].spec = tool_argument_spec(fn);
        if (name == opt.tool_choice_name) forced = n;
    }
    if (names_[0].next.empty()) throw std::invalid_argument("Mistral tool grammar requires a tool");
    allowed_.reserve(chat_tools.arr.size() + 1);
    if (opt.tool_choice_mode == "required") node_ = 0;
    if (opt.tool_choice_mode == "function") {
        if (forced < 0) throw std::invalid_argument("unknown forced Mistral tool");
        node_ = forced;
        accept(args_id_);
    }
}

void MistralToolConstraint::mask(float* logits, int size, const std::set<int>& eos) {
    if (arguments_) return arguments_->mask(logits, size, eos);
    if (node_ < 0) return;
    allowed_.clear();
    const auto allow = [&](int id) {
        if (id >= 0 && id < size && !eos.contains(id) && std::isfinite(logits[id]))
            allowed_.emplace_back(id, logits[id]);
    };
    for (const auto& edge : names_[node_].next) allow(edge.first);
    if (names_[node_].spec.grammar) allow(args_id_);
    if (allowed_.empty()) throw std::runtime_error("no valid Mistral tool name continuation");
    std::fill_n(logits, size, -std::numeric_limits<float>::infinity());
    for (const auto& [id, score] : allowed_) logits[id] = score;
}

int MistralToolConstraint::filter_candidates(float* scores, int* ids, int count, int vocab,
                                              const std::set<int>& eos) {
    if (!active()) return count;
    const auto mask = arguments_ ? arguments_->prepare_gpu_bitmask(eos, -1, vocab) : GrammarGpuMaskView{};
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= vocab || eos.contains(id) || !std::isfinite(scores[i])) continue;
        if (!arguments_) {
            if (!names_[node_].next.contains(id) && !(id == args_id_ && names_[node_].spec.grammar)) continue;
        } else if (mask.kind == GrammarGpuMaskView::Kind::ForcedSingle) {
            if (id != mask.forced_token_id) continue;
        } else if (!mask.bitmask_words || !(mask.bitmask_words[id >> 5] & (1u << (id & 31)))) {
            continue;
        }
        ids[kept] = id;
        scores[kept++] = scores[i];
    }
    return kept;
}

void MistralToolConstraint::accept(int token) {
    if (arguments_) {
        arguments_->accept(token);
        if (arguments_->complete()) arguments_.reset();
    } else if (node_ < 0) {
        if (token == open_id_) node_ = 0;
    } else if (token == args_id_ && names_[node_].spec.grammar) {
        arguments_ = std::make_unique<StructuredOutput>(names_[node_].spec, tok_, vocab_, false);
        node_ = -1;
    } else {
        const auto it = names_[node_].next.find(token);
        if (it == names_[node_].next.end()) throw std::runtime_error("invalid Mistral tool name continuation");
        node_ = it->second;
    }
}

StructuredGrammarStats grammar_cache_stats(const StructuredConstraintSpec& spec) {
    return spec.grammar ? spec.grammar->cache_stats() : StructuredGrammarStats{};
}

std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer) {
    return std::make_shared<const StructuredVocabulary>(tokenizer);
}

std::shared_ptr<LiveRepoConstraintRuntime> create_live_repo_runtime(const Tokenizer& tokenizer,
                                                                    const std::string& root) {
    return std::make_shared<LiveRepoConstraintRuntimeImpl>(tokenizer, root);
}

StructuredOutput::StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                                   std::shared_ptr<const StructuredVocabulary> vocab, bool thinking,
                                   std::string_view thinking_end, int thinking_start,
                                   std::shared_ptr<LiveRepoConstraintRuntime> live_repo)
    : state_(std::make_unique<State>(spec.grammar, tokenizer, std::move(vocab), thinking, thinking_end, thinking_start,
                                     std::move(live_repo))) {}
StructuredOutput::~StructuredOutput() = default;

// The DFA and mask caches only grow or are recomputed, so they stay valid across a restore.
StructuredOutput::Checkpoint StructuredOutput::save_state() const {
    const auto& s = *state_;
    Checkpoint out{s.thinking, s.thinking_start, s.current, s.pending, s.text, nullptr};
    if (s.live) out.live_state = std::make_shared<LiveController>(*s.live);
    return out;
}

void StructuredOutput::restore_state(const Checkpoint& checkpoint) {
    auto& s = *state_;
    s.gpu_base_vocab = -1;
    s.pinned_fast_mask = nullptr;
    if (s.pinned_mask) s.pinned_mask.reset();
    s.pinned_vocab = -1;
    s.thinking = checkpoint.thinking;
    s.thinking_start = checkpoint.thinking_start;
    s.current = checkpoint.current;
    s.pending = checkpoint.pending;
    s.text = checkpoint.text;
    if (s.grammar.has_open_object()) {
        s.key_tracker.reset();
        (void)s.key_tracker.consume(s.text);
    }
    if (checkpoint.live_state && s.live) {
        const auto* copy = static_cast<const LiveController*>(checkpoint.live_state.get());
        *s.live = *copy;
    } else if (s.live) {
        s.live = std::make_unique<LiveController>(s.live->info, s.live_runtime, &s.grammar);
    }
}

bool StructuredOutput::complete() const {
    const auto& s = *state_;
    return !s.thinking && s.grammar.state_flags(s.current).accepting && s.grammar.documents_match(s.text);
}

bool StructuredOutput::is_thinking() const {
    return state_->thinking;
}

bool StructuredOutput::thinking_topk_unblocked(const float* vals, const int* ids, int k, const std::set<int>& eos) {
    auto& s = *state_;
    if (!s.thinking || k <= 0) return false;
    std::string joined;
    for (int j = 0; j < k; ++j) {
        if (!std::isfinite(vals[j])) return false;
        const int id = ids[j];
        if (eos.contains(id)) return false;
        const auto it = s.vocabulary->reasoning_tail_by_id.find(id);
        if (it == s.vocabulary->reasoning_tail_by_id.end()) continue;
        std::string_view span = it->second;
        if (!s.pending.empty()) {
            joined = s.pending;
            joined += it->second;
            span = joined;
        }
        const auto end = span.find(s.delimiter);
        if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
            return false;
    }
    return true;
}

bool StructuredOutput::prefix_is_valid(std::string_view bytes) {
    auto& s = *state_;
    std::string grammar_bytes(bytes);
    std::string full_text = s.text + std::string(bytes);
    if (s.live) {
        LiveController probe(*s.live);
        std::string outer;
        if (!probe.process_token(bytes, outer, s.current, s.text)) return false;
        grammar_bytes = std::move(outer);
        full_text = s.text + std::string(bytes);
    }
    const int next = s.grammar.consume(s.current, grammar_bytes);
    if (next < 0) return false;
    if (s.grammar.has_open_object() && !s.key_tracker.allows(bytes)) return false;
    const auto flags = s.grammar.state_flags(next);
    return !flags.accepting || !flags.single_stack || s.grammar.documents_match(full_text);
}

void StructuredOutput::mask(float* logits, int size, const std::set<int>& eos) {
    auto& s = *state_;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    if (s.live && s.live->active != LiveController::DelegateKind::None) {
        const auto mv = prepare_gpu_bitmask(eos, -1, size);
        if (mv.kind == GrammarGpuMaskView::Kind::Passthrough) return;
        for (int id = 0; id < size; ++id) {
            const bool allow = mv.kind == GrammarGpuMaskView::Kind::ForcedSingle
                                   ? id == mv.forced_token_id
                                   : (mv.bitmask_words && (mv.bitmask_words[id >> 5] & (1u << (id & 31))));
            if (!allow) logits[id] = blocked;
        }
        return;
    }
    if (s.thinking) {
        for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
        // A token can finish the reasoning tag and start the answer at once.
        // Validate that suffix before sampling, including tags split across tokens.
        std::string joined;
        for (const auto& [id, bytes] : s.vocabulary->reasoning_tails) {
            if (id >= size || !std::isfinite(logits[id])) continue;
            std::string_view span = bytes;
            if (!s.pending.empty()) {
                joined = s.pending;
                joined += bytes;
                span = joined;
            }
            const auto end = span.find(s.delimiter);
            if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
                logits[id] = blocked;
        }
        if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("no valid token can finish or continue structured reasoning");
        return;
    }
    const auto flags = s.grammar.state_flags(s.current);
    const bool done = flags.accepting && s.grammar.documents_match(s.text);
    const bool terminal = flags.accepting && flags.single_stack;
    const auto cm = (terminal && done) ? nullptr : s.grammar.candidates(s.vocabulary, s.current);
    // EOS probabilities come from the target model and are masked until the document is complete.
    std::vector<std::pair<int, float>> end_logits;
    if (done) {
        for (int i : eos) if (i >= 0 && i < size) end_logits.emplace_back(i, logits[i]);
    }
    bool any_valid = false;
    const int vocab_n = (int)s.vocabulary->string_body_mask.size();
    const int known = std::min(size, vocab_n);
    if (!cm) {
        std::fill(logits, logits + size, blocked);
    } else if (cm->kind == JsonGrammar::CachedMask::Kind::Sparse) {
        std::vector<std::pair<int, float>> kept;
        kept.reserve(cm->entries.size() + 1);
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start &&
                ((status == 2 && !s.status2_matches(i, doc_memo)) ||
                 (status == 3 && !s.status3_allows(i)))) continue;
            kept.emplace_back(i, logits[i]);
        }
        if (s.thinking_start >= 0 && s.thinking_start < known && std::isfinite(logits[s.thinking_start])) {
            kept.emplace_back(s.thinking_start, logits[s.thinking_start]);
        }
        std::fill(logits, logits + size, blocked);
        for (const auto& [i, val] : kept) logits[i] = val;
        if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
        for (const auto& [i, logit] : end_logits) logits[i] = logit;
        for (const auto& [i, _] : kept) {
            if (std::isfinite(logits[i])) { any_valid = true; break; }
        }
        if (!any_valid) {
            for (const auto& [i, _] : end_logits) {
                if (std::isfinite(logits[i])) { any_valid = true; break; }
            }
        }
        if (!any_valid) throw std::runtime_error("no valid token can continue the structured response");
        s.apply_live_boundary(logits, size);
        return;
    } else if (cm->kind == JsonGrammar::CachedMask::Kind::FreeString) {
        const float ts_logit = (s.thinking_start >= 0 && s.thinking_start < known)
                                   ? logits[s.thinking_start]
                                   : blocked;
        std::vector<std::pair<int, float>> kept_closing;
        kept_closing.reserve(cm->entries.size());
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start &&
                ((status == 2 && !s.status2_matches(i, doc_memo)) ||
                 (status == 3 && !s.status3_allows(i)))) continue;
            kept_closing.emplace_back(i, logits[i]);
        }
        for (int i : s.vocabulary->non_string_body_ids) {
            if (i < known) logits[i] = blocked;
        }
        std::fill(logits + known, logits + size, blocked);
        for (const auto& [i, val] : kept_closing) logits[i] = val;
        if (s.thinking_start >= 0 && s.thinking_start < known) logits[s.thinking_start] = ts_logit;
    } else {
        std::unordered_map<std::string_view, bool> doc_memo;
        for (int i = 0; i < known; ++i) {
            if (i == s.thinking_start) continue;
            const uint8_t status = cm->dense[i];
            if (status == 0) {
                logits[i] = blocked;
            } else if (((status == 2 && std::isfinite(logits[i]) && !s.status2_matches(i, doc_memo)) ||
                        (status == 3 && std::isfinite(logits[i]) && !s.status3_allows(i)))) {
                logits[i] = blocked;
            }
        }
        std::fill(logits + known, logits + size, blocked);
    }
    for (const auto& [i, logit] : end_logits) logits[i] = logit;
    if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
    if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("no valid token can continue the structured response");
    s.apply_live_boundary(logits, size);
}

GrammarGpuMaskView StructuredOutput::prepare_gpu_bitmask(int suppressed) {
    if (state_->thinking) return {GrammarGpuMaskView::Kind::Passthrough, -1, suppressed};
    return prepare_gpu_bitmask(std::set<int>{}, suppressed);
}

GrammarGpuMaskView StructuredOutput::prepare_gpu_bitmask(const std::set<int>& eos, int suppressed, int vocab_size) {
    using Kind = GrammarGpuMaskView::Kind;
    auto& s = *state_;
    if (s.live && s.live->active != LiveController::DelegateKind::None) {
        if (s.live->active == LiveController::DelegateKind::Path)
            return s.live->path_masker->prepare_gpu_bitmask(eos, suppressed, vocab_size);
        return s.live->substring_masker->prepare_gpu_bitmask(eos, suppressed, vocab_size);
    }
    const int V = vocab_size > 0 ? vocab_size : (int)s.vocabulary->raw_tokens.size();
    const size_t words = (static_cast<size_t>(V) + 31) / 32;
    const auto put = [V](auto& dst, int id, bool allow) {
        if (id < 0 || id >= V) return;
        const uint32_t bit = 1u << (id & 31);
        if (allow) dst[id >> 5] |= bit;
        else dst[id >> 5] &= ~bit;
    };
    const auto try_return_pinned = [&](const JsonGrammar::CachedMask* cm,
                                       GrammarGpuMaskView& out) -> bool {
        if (!cm || !cm->has_packed || cm->packed_vocab_n != V || cm->has_conditional) return false;
        if (suppressed >= 0 && suppressed < V &&
            (cm->packed[suppressed >> 5] & (1u << (suppressed & 31)))) {
            return false;
        }
        for (int id : eos) {
            if (id >= 0 && id < V && (cm->packed[id >> 5] & (1u << (id & 31)))) return false;
        }
        if (cm->packed_count == 0)
            throw std::runtime_error("no valid token can continue the structured response");
        out = {cm->packed_count == 1 ? Kind::ForcedSingle : Kind::Bitmask,
               cm->packed_count == 1 ? cm->packed_first : -1, suppressed,
               cm->packed.data(), (int)words, V};
        return true;
    };

    if (s.pinned_fast_mask && s.pinned_vocab == V) {
        GrammarGpuMaskView view{};
        if (try_return_pinned(s.pinned_fast_mask, view)) return view;
    }

    if (s.gpu_base_vocab != V) {
        const JsonGrammar::CachedMask* prefetched_raw = nullptr;
        std::shared_ptr<const JsonGrammar::CachedMask> prefetched_cm;
        bool have_flags = false;
        JsonGrammar::StateFlags prefetched_flags{};
        if (!s.thinking && s.thinking_start < 0 && (!s.live || !s.live->at_constrained_value_start())) {
            if (s.pinned_fast_mask && s.pinned_vocab == V) {
                prefetched_raw = s.pinned_fast_mask;
                prefetched_flags = {false, false};
                have_flags = true;
            } else {
                auto [flags, raw_cm] = s.grammar.fast_flags_and_raw_mask(*s.vocabulary, s.current);
                prefetched_flags = flags;
                have_flags = true;
                if (!flags.accepting) {
                    if (raw_cm) {
                        prefetched_raw = raw_cm;
                        if (raw_cm->has_packed && raw_cm->packed_vocab_n == V && !raw_cm->has_conditional) {
                            s.pinned_fast_mask = raw_cm;
                            s.pinned_vocab = V;
                            GrammarGpuMaskView view{};
                            if (try_return_pinned(raw_cm, view)) return view;
                        }
                    } else {
                        prefetched_cm = s.grammar.candidates(s.vocabulary, s.current);
                        prefetched_raw = prefetched_cm.get();
                        if (prefetched_cm->has_packed && prefetched_cm->packed_vocab_n == V && !prefetched_cm->has_conditional) {
                            s.pinned_mask = prefetched_cm;
                            s.pinned_fast_mask = prefetched_cm.get();
                            s.pinned_vocab = V;
                            GrammarGpuMaskView view{};
                            if (try_return_pinned(s.pinned_fast_mask, view)) return view;
                        }
                    }
                }
            }
        }
        s.gpu_base_vocab = -1;
        s.gpu_base.assign(words, s.thinking ? ~0u : 0u);
        s.gpu_done = false;
        if (s.thinking) {
            for (const auto& [id, bytes] : s.vocabulary->reasoning_tails) {
                if (id >= V) continue;
                std::string_view span = bytes;
                if (!s.pending.empty()) {
                    s.gpu_joined.assign(s.pending).append(bytes);
                    span = s.gpu_joined;
                }
                const auto end = span.find(s.delimiter);
                if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
                    put(s.gpu_base, id, false);
            }
        } else {
            const auto flags = have_flags ? prefetched_flags : s.grammar.state_flags(s.current);
            s.gpu_done = flags.accepting && s.grammar.documents_match(s.text);
            if (!s.gpu_done || !flags.single_stack) {
                const JsonGrammar::CachedMask* cm = prefetched_raw;
                std::shared_ptr<const JsonGrammar::CachedMask> cm_hold;
                if (!cm) {
                    cm_hold = s.grammar.candidates(s.vocabulary, s.current);
                    cm = cm_hold.get();
                }
                const auto copy_base = [&](const auto& packed) {
                    std::copy_n(packed.begin(), std::min(words, packed.size()), s.gpu_base.begin());
                };
                std::unordered_map<std::string_view, bool> doc_memo;
                const auto allow = [&](int id, uint8_t status) {
                    if (id >= V) return;
                    if (status == 1 || id == s.thinking_start ||
                        (status == 2 && s.status2_matches(id, doc_memo)) ||
                        (status == 3 && s.status3_allows(id)))
                        put(s.gpu_base, id, true);
                };
                if (cm->kind == JsonGrammar::CachedMask::Kind::Dense) {
                    copy_base(cm->packed);
                    for (int id : cm->conditional) allow(id, cm->dense[id]);
                } else if (cm->has_packed) {
                    copy_base(cm->packed);
                    if (cm->has_conditional) {
                        for (const auto& [id, status] : cm->entries) {
                            if (status >= 2) allow(id, status);
                        }
                    }
                } else {
                    if (cm->kind == JsonGrammar::CachedMask::Kind::FreeString)
                        copy_base(s.vocabulary->string_body_words);
                    for (const auto& [id, status] : cm->entries) allow(id, status);
                }
                if (s.thinking_start < (int)s.vocabulary->raw_tokens.size()) put(s.gpu_base, s.thinking_start, true);
            }
        }
        if (V & 31) s.gpu_base.back() &= (1u << (V & 31)) - 1u;
        s.gpu_base_vocab = V;
    }
    s.gpu_words = s.gpu_base;
    for (int id : eos) put(s.gpu_words, id, s.gpu_done);
    put(s.gpu_words, suppressed, false);
    if (!s.thinking && s.live && s.live->at_constrained_value_start()) {
        for (size_t w = 0; w < words; ++w) {
            uint32_t bits = s.gpu_words[w];
            while (bits) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(bits));
                const int id = static_cast<int>(w * 32 + bit);
                if (!s.live_boundary_allows(id)) s.gpu_words[w] &= ~(1u << bit);
                bits &= bits - 1u;
            }
        }
    }
    int n = 0, last = -1;
    for (size_t i = 0; i < words; ++i) {
        const uint32_t word = s.gpu_words[i];
        if (!word) continue;
        last = (int)(i * 32 + std::countr_zero(word));
        n += std::popcount(word);
        if (!s.thinking && n > 1) break;
    }
    if (!n) throw std::runtime_error("no valid token can continue the structured response");
    if (s.thinking && n > 1 && n >= V - 1) {
        int veto = -1;
        if (n == V - 1) {
            for (size_t i = 0; i < words; ++i) {
                if (~s.gpu_words[i]) {
                    veto = (int)(i * 32 + std::countr_zero(~s.gpu_words[i]));
                    break;
                }
            }
        }
        return {Kind::Passthrough, -1, veto, nullptr, 0, V};
    }
    return {n == 1 ? Kind::ForcedSingle : Kind::Bitmask, n == 1 ? last : -1, suppressed,
            s.gpu_words.data(), (int)words, V};
}

bool StructuredOutput::can_jump_forward(bool reports_logprobs) const {
    return !reports_logprobs && !state_->thinking && state_->thinking_start < 0 && !state_->live;
}

std::vector<int> StructuredOutput::probe_forced_run(int max_run, const std::set<int>& eos) {
    std::vector<int> run;
    if (max_run <= 0 || !can_jump_forward(false)) return run;
    const auto committed = save_state();
    try {
        for (int token; (int)run.size() < max_run && (token = state_->forced_token(eos)) >= 0;) {
            run.push_back(token);
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
    restore_state(committed);
    return run;
}

void StructuredOutput::commit_forced_run(std::span<const int> tokens, const std::set<int>& eos) {
    const auto committed = save_state();
    try {
        for (const int token : tokens) {
            if (state_->forced_token(eos) != token)
                throw std::logic_error("jump-forward token is not forced by the committed grammar state");
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
}

void StructuredOutput::accept(int token) {
    auto& s = *state_;
    s.gpu_base_vocab = -1;
    s.pinned_fast_mask = nullptr;
    if (s.pinned_mask) s.pinned_mask.reset();
    s.pinned_vocab = -1;
    const int thinking_start = std::exchange(s.thinking_start, -1);
    if (thinking_start >= 0 && token == thinking_start) {
        s.thinking = true;
        return;
    }
    std::string_view bytes;
    std::string owned_bytes;
    if (s.thinking) {
        owned_bytes = s.tok.decode_token_raw(token, false);
        s.pending += owned_bytes;
        const auto end = s.pending.find(s.delimiter);
        if (end == std::string::npos) {
            if (s.pending.size() >= s.delimiter.size())
                s.pending.erase(0, s.pending.size() - s.delimiter.size() + 1);
            return;
        }
        owned_bytes = s.pending.substr(end + s.delimiter.size());
        s.pending.clear();
        s.thinking = false;
        bytes = owned_bytes;
    } else if (token >= 0 && token < static_cast<int>(s.vocabulary->raw_tokens.size())) {
        bytes = s.vocabulary->raw_tokens[token];
    } else {
        owned_bytes = s.tok.decode_token_raw(token, true);
        bytes = owned_bytes;
    }
    if (bytes.empty()) return;
    if (s.live) {
        LiveController probe(*s.live);
        std::string outer_bytes;
        if (!probe.process_token(bytes, outer_bytes, s.current, s.text)) {
            throw std::runtime_error("token is not a valid live-repository constrained continuation");
        }
        const int next = s.grammar.consume(s.current, outer_bytes);
        if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
        if (s.grammar.has_open_object() && !s.key_tracker.allows(bytes))
            throw std::runtime_error("token is not a valid structured response continuation");
        if (s.grammar.has_open_object()) (void)s.key_tracker.consume(bytes);
        *s.live = probe;
        s.current = next;
        s.text += bytes;
        return;
    }
    const int next = s.grammar.consume(s.current, bytes);
    if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
    if (s.grammar.has_open_object() && !s.key_tracker.allows(bytes))
        throw std::runtime_error("token is not a valid structured response continuation");
    if (s.grammar.has_open_object()) (void)s.key_tracker.consume(bytes);
    s.current = next;
    s.text += bytes;
}

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos) {
    if (structured) structured->mask(row, size, eos);
    const int token = sampler.sample_one(row, size, params);
    if (structured && !eos.contains(token)) structured->accept(token);
    return token;
}

} // namespace xe2
