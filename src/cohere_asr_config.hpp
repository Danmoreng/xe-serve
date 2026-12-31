// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <span>

namespace xe2::cohere {
constexpr int vocabulary = 16384, eos = 3;
inline JsonVal read(const std::filesystem::path& file) {
    auto length = std::filesystem::file_size(file);
    if (!length || length > (8u << 20)) throw std::invalid_argument("Cohere: invalid metadata length");
    std::string text(length, '\0');
    std::ifstream input(file, std::ios::binary);
    if (!input.read(text.data(), text.size()))
        throw std::runtime_error("Cohere: cannot read " + file.filename().string());
    return JsonParser::parse_document(text, true);
}

inline void require(bool valid, const std::string& field) {
    if (!valid) throw std::invalid_argument("Cohere: incompatible " + field);
}

inline void validate(const JsonVal& c, const JsonVal& p) {
    auto number = [](const JsonVal& j, const char* field, double expected) {
        const auto& v = j.at(field);
        require(v.type == JsonVal::Number && v.num == expected, field);
    };
    auto flag = [](const JsonVal& j, const char* field, bool expected) {
        const auto& v = j.at(field);
        require(v.type == JsonVal::Bool && v.b == expected, field);
    };
    require(c.at("model_type").str == "cohere_asr_v2" && c.at("dtype").str == "bfloat16", "model type");
    number(c, "vocab_size", vocabulary);
    number(c, "decoder_start_token_id", 13764);
    number(c, "eos_token_id", eos);
    flag(c, "tie_word_embeddings", true);
    flag(c, "is_encoder_decoder", true);
    const auto& e = c.at("encoder_config");
    const auto& d = c.at("decoder_config");
    for (auto cfg : {&e, &d}) {
        const auto& rope = cfg->at("rope_parameters");
        require(rope.at("rope_type").str == "default", "RoPE type");
        number(rope, "rope_theta", 10000);
        number(*cfg, "rms_norm_eps", 2.44140625e-10);
        number(*cfg, "num_attention_heads", 8);
        require(cfg->at("hidden_act").str == "silu", "activation");
        flag(*cfg, "attention_bias", false);
    }
    number(e, "hidden_size", 768);
    number(e, "num_hidden_layers", 24);
    number(e, "intermediate_size", 2304);
    number(e, "conv_kernel_size", 9);
    number(e, "subsampling_factor", 8);
    number(e, "subsampling_conv_channels", 256);
    number(e, "subsampling_conv_kernel_size", 3);
    number(e, "subsampling_conv_stride", 2);
    number(e, "num_mel_bins", 128);
    number(e, "feed_forward_residual_scale", .5);
    flag(e, "qk_norm", true);
    flag(e, "attention_output_bias", true);
    flag(e, "convolution_bias", true);
    flag(e, "mlp_bias", true);
    require(e.at("subsampling_act").str == "silu", "subsampling activation");
    number(d, "hidden_size", 1024);
    number(d, "encoder_hidden_size", 768);
    number(d, "num_hidden_layers", 4);
    number(d, "num_key_value_heads", 4);
    number(d, "head_dim", 128);
    number(d, "intermediate_size", 3072);
    number(d, "vocab_size", vocabulary);
    number(d, "eos_token_id", eos);
    flag(d, "mlp_bias", false);
    require(p.at("processor_class").str == "CohereAsrV2Processor", "processor");
    const auto& f = p.at("feature_extractor");
    number(f, "feature_size", 128);
    number(f, "sampling_rate", 16000);
    number(f, "n_fft", 512);
    number(f, "win_length", 400);
    number(f, "hop_length", 160);
    number(f, "preemphasis", .97);
    number(f, "dither", 1e-5);
    const auto& prompt = p.at("prompt_template").arr;
    constexpr std::array parts{"▁",       "<|startofcontext|>",    "<|startoftranscript|>",
                               "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"};
    require(prompt.size() == parts.size(), "prompt length");
    for (size_t i = 0; i < parts.size(); ++i) require(prompt[i].str == parts[i], "prompt template");
}

inline std::array<int, 6> prompt(const std::string& language) {
    require(language == "auto" || language == "de" || language == "en", "language");
    return {13764, 7, 4, 5, 221, language == "auto" ? 21 : language == "de" ? 76 : 62};
}

// Collapse inter-word whitespace and turn incomplete byte-fallback output
// into replacement characters, including when a segment hits its token cap.
inline std::string clean(std::string_view raw) {
    std::string text;
    bool gap = false;
    for (size_t i = 0; i < raw.size();) {
        auto c = static_cast<unsigned char>(raw[i]);
        if (c <= 32) {
            gap = !text.empty();
            ++i;
            continue;
        }
        if (gap) text += ' ';
        gap = false;
        int n = c < 128 ? 1 : c < 194 ? 0 : c < 224 ? 2 : c < 240 ? 3 : c < 245 ? 4 : 0;
        bool valid = n && i + n <= raw.size();
        for (int j = 1; valid && j < n; ++j) valid = (raw[i + j] & 0xc0) == 0x80;
        if (valid && n >= 3) {
            auto second = static_cast<unsigned char>(raw[i + 1]);
            valid = !((c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
                      (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90));
        }
        if (valid) {
            text.append(raw.substr(i, n));
            i += n;
        } else {
            text += "\xef\xbf\xbd";
            ++i;
        }
    }
    return text;
}

class Vocabulary {
    std::vector<std::string> tokens;

  public:
    explicit Vocabulary(const JsonVal& root) : tokens(vocabulary) {
        const auto& m = root.at("model");
        const auto& words = m.at("vocab").obj;
        require(m.at("type").str == "BPE" && m.at("byte_fallback").as_bool() && words.size() == vocabulary,
                "BPE vocabulary");
        for (const auto& [word, index] : words) {
            auto id = index.req_int("token id");
            require(id >= 0 && id < vocabulary && tokens[id].empty() && !word.empty() && word.size() <= 256,
                    "token id or length");
            tokens[id] = word;
        }
        require(tokens[13764] == "▁" && tokens[7] == "<|startofcontext|>" &&
                    tokens[4] == "<|startoftranscript|>" && tokens[5] == "<|pnc|>" &&
                    tokens[221] == "<|verbatim|>" && tokens[21] == "<|unklang|>" && tokens[62] == "<|en|>" &&
                    tokens[76] == "<|de|>" && tokens[eos] == "<|endoftext|>",
                "prompt ids");
        // The pinned tokenizer reserves the entire [0, 255) range.
        const auto& added = root.at("added_tokens");
        require(added.type == JsonVal::Array && added.arr.size() == 255, "added_tokens");
        for (const auto& item : added.arr) {
            auto id = item.at("id").req_int("special id");
            require(id >= 0 && id < 255 && !tokens[id].empty() && item.at("special").as_bool() &&
                        tokens[id] == item.at("content").str,
                    "special ids");
            tokens[id].clear();
        }
        for (auto& s : tokens) {
            if (s.starts_with("<0x") && s.size() == 6 && s[5] == '>') {
                unsigned v = 0;
                auto r = std::from_chars(s.data() + 3, s.data() + 5, v, 16);
                require(r.ec == std::errc{} && r.ptr == s.data() + 5 && v < 256, "byte fallback");
                s.assign(1, char(v));
            } else {
                for (auto pos = s.find("▁"); pos != std::string::npos; pos = s.find("▁", pos + 1)) {
                    s.erase(pos, 2);
                    s[pos] = ' ';
                }
            }
        }
    }
    std::string decode(std::span<const int> ids) const {
        std::string result;
        for (int i : ids) result += tokens.at(i);
        return clean(result);
    }
};
} // namespace xe2::cohere
