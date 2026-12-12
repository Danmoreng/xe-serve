// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "prompt.hpp"
#include "geometry.hpp"
#include "../json_mini.hpp"
#include "../sha256.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <fstream>
#include <numbers>
#include <queue>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace xe2::imagegen {
namespace {

using Token = std::uint32_t;
using Ids = std::vector<std::int64_t>;

std::string asset(const std::filesystem::path& path, std::string_view digest) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto length = in.tellg();
    if (!in || length <= 0 || length > (3 << 20))
        throw std::runtime_error("missing or invalid Qwen tokenizer file: " + path.string());
    std::string text(static_cast<std::size_t>(length), '\0');
    in.seekg(0);
    const auto bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    if (!in.read(text.data(), length) || sha256_hex(sha256_bytes({bytes, text.size()})) != digest)
        throw std::runtime_error("Qwen tokenizer checksum mismatch: " + path.string());
    return text;
}

void check_icu(UErrorCode code) {
    if (U_FAILURE(code))
        throw std::runtime_error(std::string("Qwen tokenizer ICU error: ") + u_errorName(code));
}

std::uint64_t pair_key(Token a, Token b) {
    return (static_cast<std::uint64_t>(a) << 32) | b;
}

// ComfyUI's SDTokenizer unescapes parentheses even with prompt weighting off.
std::string render(const std::string& caption) {
    if (caption.size() > (1u << 20)) throw std::invalid_argument("oversized Ideogram caption");
    const bool raw = caption.starts_with("<|im_start|>");
    std::string text = raw ? "" : "<|im_start|>user\n";
    for (std::size_t i = 0; i < caption.size(); ++i) {
        const char c = caption[i], next = caption[i + 1];
        if (c == '\\' && (next == '(' || next == ')')) {
            text += next;
            ++i;
        } else if (c == '\0' && (next == 1 || next == 2)) {
            text += next == 1 ? ')' : '(';
            ++i;
        } else {
            text += c;
        }
    }
    if (!raw) text += "<|im_end|>\n<|im_start|>assistant\n";
    return text;
}

// CPU torch.randn on the pinned x86 build uses the single-precision Cephes
// approximations in ATen. Keep the same reduction, coefficients and fused
// operations, scalarized here to avoid an AVX2 build requirement. Inputs are
// dyadic in [2^-24,1] and [0,2*pi), so general libm edge cases don't apply.
float log_uniform(float u) {
    int exponent;
    float x = std::frexp(u, &exponent);
    if (x < 0.707106781186547524f) {
        x *= 2;
        --exponent;
    }
    x -= 1;
    const float z = x * x;
    float p = 7.0376836292e-2f;
    for (float a : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f,
                     1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f,
                    -2.4999993993e-1f, 3.3333331174e-1f})
        p = std::fma(x, p, a);
    const float low = std::fma(p * x, z, exponent * -2.1219444e-4f);
    return (x + (low - 0.5f * z)) + exponent * 0.693359375f;
}

std::pair<float, float> direction(float angle) {
    const int quadrant = (static_cast<int>(angle * 1.27323954473516f) + 1) / 2;
    const float k = -2.f * quadrant;
    float x = angle + k * 0.78515625f;
    x += k * 2.4187564849853515625e-4f;
    x = std::fma(k, 3.77489497744594108e-8f, x);
    const float z = x * x;
    const float sp = std::fma(std::fma(-1.9515295891e-4f, z, 8.3321608736e-3f), z, -1.6666654611e-1f);
    const float cp = std::fma(std::fma(2.44331571181e-5f, z, -1.38873162549e-3f), z, 4.16666456830e-2f);
    const float s = std::fma(sp * z, x, x);
    const float c = 1.f + std::fma(cp * z, z, -0.5f * z);
    switch (quadrant & 3) {
        case 0: return { c,  s};
        case 1: return {-s,  c};
        case 2: return {-c, -s};
        default: return {s, -c};
    }
}

} // namespace

std::vector<float> NoiseStream::next(std::size_t count) {
    if (count < 16 || count % 16)
        throw std::invalid_argument("Ideogram noise requires complete 16-element groups");
    std::vector<float> values(count);
    auto uniform = [&] { return static_cast<float>(engine_() & 0xFFFFFFu) * 0x1p-24f; };
    for (std::size_t base = 0; base < count; base += 16) {
        // Box-Muller on two consecutive groups of eight uniform values.
        std::array<float, 8> radial;
        for (auto& u : radial) u = 1.f - uniform();
        for (std::size_t j = 0; j < radial.size(); ++j) {
            const float radius = std::sqrt(-2.f * log_uniform(radial[j]));
            const auto [c, s] = direction(2 * std::numbers::pi_v<float> * uniform());
            // The final +0 also matches torch's handling of signed zero.
            values[base + j] = radius * c + 0.f;
            values[base + j + 8] = radius * s + 0.f;
        }
    }
    return values;
}

std::vector<float> noise(std::uint64_t seed, std::size_t count) {
    return NoiseStream(seed).next(count);
}

struct PromptTokenizer::Model {
    std::array<Token, 256> bytes{};
    std::unordered_map<std::uint64_t, Token> merges;
    std::vector<std::pair<std::string, Token>> added;
    std::vector<std::string> decoded;
    std::unique_ptr<icu::RegexPattern> split;
    const icu::Normalizer2* nfc;

    explicit Model(const std::filesystem::path& dir) : decoded(151936) {
        // ComfyUI 35415aed, comfy/text_encoders/qwen25_tokenizer. In this
        // vocabulary the ordered merge ranks are exactly token IDs 256..151642.
        const auto vocab = JsonParser::parse_document(asset(dir / "vocab.json",
            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"));
        std::istringstream rules(asset(dir / "merges.txt",
            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"));
        const auto config = JsonParser::parse_document(asset(dir / "tokenizer_config.json",
            "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db"));
        for (const auto& [id, info] : config.at("added_tokens_decoder").obj) {
            const auto token = std::stoul(id);
            const auto& text = info.at("content").as_str();
            added.emplace_back(text, token);
            if (!info.at("special").as_bool()) decoded[token] = text;
        }

        auto lookup = [&](const std::string& s) { return static_cast<Token>(vocab.at(s).as_int()); };
        // GPT-2 byte alphabet. Bytes outside the printable ranges are
        // represented by successive code points beginning at U+0100.
        Token extra = 256;
        for (Token i = 0; i < bytes.size(); ++i) {
            const bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            std::string key;
            json_append_utf8(key, direct ? i : extra++);
            bytes[i] = lookup(key);
            decoded[bytes[i]] += static_cast<char>(i);
        }
        merges.reserve(vocab.obj.size());
        std::string left, right;
        std::getline(rules, left); // version line
        Token rank = 256;
        while (rules >> left >> right) {
            const auto a = lookup(left), b = lookup(right);
            merges.emplace(pair_key(a, b), rank);
            decoded[rank++] = decoded[a] + decoded[b];
        }

        // Qwen2 pre-tokenization, before byte-level BPE. NFC applies only
        // to text between added tokens, including the chat delimiters.
        const auto pattern = icu::UnicodeString::fromUTF8(
            R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
        UErrorCode status = U_ZERO_ERROR;
        split.reset(icu::RegexPattern::compile(pattern, 0, status));
        nfc = icu::Normalizer2::getNFCInstance(status);
        check_icu(status);
    }

    static void append(Ids& output, Token id) {
        if (output.size() >= 32768) throw std::invalid_argument("Qwen input exceeds 32768 tokens");
        output.push_back(id);
    }

    void bpe(const std::string& word, Ids& output) const {
        // Linked byte offsets keep long runs of letters or spaces O(n log n).
        // Break rank ties at the leftmost occurrence. Each merge can only
        // create new pairs immediately to its left and right.
        using Candidate = std::pair<Token, std::size_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pending;
        struct Piece { Token id; std::size_t prev, next; };
        std::vector<Piece> pieces;
        const auto n = word.size();
        pieces.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            pieces.push_back({bytes[static_cast<unsigned char>(word[i])], i ? i - 1 : n, i + 1});
        auto rank = [&](std::size_t i) -> Token {
            if (i == n || pieces[i].next == n) return 0;
            auto it = merges.find(pair_key(pieces[i].id, pieces[pieces[i].next].id));
            return it == merges.end() ? 0 : it->second;
        };
        auto offer = [&](std::size_t i) {
            if (Token id = rank(i)) pending.emplace(id, i);
        };
        for (std::size_t i = 0; i < n; ++i) offer(i);
        while (!pending.empty()) {
            const auto [id, i] = pending.top();
            pending.pop();
            if (rank(i) != id) continue; // a neighbor has already merged
            auto& a = pieces[i];
            auto& b = pieces[a.next];
            a.id = id;
            a.next = b.next;
            b.next = n;
            if (a.next != n) pieces[a.next].prev = i;
            offer(a.prev);
            offer(i);
        }
        for (std::size_t i = 0; i < n; i = pieces[i].next) append(output, pieces[i].id);
    }

    void ordinary(std::string_view str, Ids& output) const {
        if (str.empty()) return;
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        nfc->normalize(icu::UnicodeString::fromUTF8(str), normalized, status);
        std::unique_ptr<icu::RegexMatcher> matcher(split->matcher(normalized, status));
        check_icu(status);
        while (matcher->find(status)) {
            std::string piece;
            matcher->group(status).toUTF8String(piece);
            check_icu(status);
            bpe(piece, output);
        }
        check_icu(status);
    }

    Ids encode(std::string_view view, bool split_embeddings) const;
};

Ids PromptTokenizer::Model::encode(std::string_view view, bool split_embeddings) const {
    Ids output;
    std::size_t begin = 0;
    bool whitespace = false;
    for (std::size_t i = 0; i < view.size();) {
        const auto start = i;
        UChar32 c;
        U8_NEXT(view.data(), i, view.size(), c);
        if (c < 0) throw std::invalid_argument("invalid UTF-8 Ideogram caption");
        if (c == '<') {
            for (const auto& [marker, id] : added) {
                if (!view.substr(start).starts_with(marker)) continue;
                ordinary(view.substr(begin, start - begin), output);
                append(output, id);
                begin = i = start + marker.size();
                break;
            }
        } else if (split_embeddings && whitespace && view.substr(start).starts_with("embedding:")) {
            // SDTokenizer splits before this prefix even with no embedding directory.
            ordinary(view.substr(begin, start - begin), output);
            begin = start;
        }
        whitespace = u_isUWhiteSpace(c) || (c >= 0x1c && c <= 0x1f);
    }
    ordinary(view.substr(begin), output);
    return output;
}

PromptTokenizer::PromptTokenizer(const std::filesystem::path& dir) : model_(std::make_shared<Model>(dir)) {}

Ids PromptTokenizer::tokenize(const std::string& caption) const {
    auto output = model_->encode(render(caption), true);
    check_text_rows(output.size());
    return output;
}

Ids PromptTokenizer::encode_raw(const std::string& raw) const {
    // The pinned vocabulary contains at most 128 bytes per token.
    if (raw.size() > 32768 * 128) throw std::invalid_argument("oversized raw Qwen input");
    return model_->encode(raw, false);
}

std::string PromptTokenizer::decode(std::span<const std::int64_t> ids) const {
    std::string text;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= model_->decoded.size())
            throw std::invalid_argument("Qwen token ID outside vocabulary");
        // Special and unused padded vocabulary entries are empty strings.
        text += model_->decoded[id];
    }
    return text;
}

} // namespace xe2::imagegen
