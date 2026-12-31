// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "cohere_asr_config.hpp"
#include "cohere_asr_features.hpp"
#include "microphone_captions.hpp"

#include <cassert>
#include <limits>

using namespace xe2;

template <class F> void reject(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

static void metadata() {
    using namespace cohere;
    auto model = JsonParser::parse_document(R"({
        "model_type":"cohere_asr_v2", "dtype":"bfloat16", "vocab_size":16384,
        "decoder_start_token_id":13764, "eos_token_id":3, "tie_word_embeddings":true, "is_encoder_decoder":true,
        "encoder_config":{
            "rope_parameters":{"rope_type":"default","rope_theta":10000}, "rms_norm_eps":2.44140625e-10,
            "num_attention_heads":8, "hidden_act":"silu", "attention_bias":false,
            "hidden_size":768, "num_hidden_layers":24, "intermediate_size":2304, "conv_kernel_size":9,
            "subsampling_factor":8, "subsampling_conv_channels":256, "subsampling_conv_kernel_size":3,
            "subsampling_conv_stride":2, "num_mel_bins":128, "feed_forward_residual_scale":0.5, "qk_norm":true,
            "attention_output_bias":true, "convolution_bias":true, "mlp_bias":true, "subsampling_act":"silu"},
        "decoder_config":{
            "rope_parameters":{"rope_type":"default","rope_theta":10000}, "rms_norm_eps":2.44140625e-10,
            "num_attention_heads":8, "hidden_act":"silu", "attention_bias":false,
            "hidden_size":1024, "encoder_hidden_size":768, "num_hidden_layers":4, "num_key_value_heads":4,
            "head_dim":128, "intermediate_size":3072, "vocab_size":16384, "eos_token_id":3, "mlp_bias":false}
    })");
    auto processor = JsonParser::parse_document(R"({
        "processor_class":"CohereAsrV2Processor",
        "feature_extractor":{"feature_size":128,"sampling_rate":16000,"n_fft":512,"win_length":400,
                             "hop_length":160,"preemphasis":0.97,"dither":1e-5},
        "prompt_template":["▁","<|startofcontext|>","<|startoftranscript|>","<|pnc|>",
                           "<|{transcript_mode}|>","<|{language}|>"]
    })");
    validate(model, processor);
    auto wrong = model;
    wrong.obj["decoder_config"].obj["num_key_value_heads"].num = 8;
    reject([&] { validate(wrong, processor); });
    processor.obj["feature_extractor"].obj["sampling_rate"].num = 24000;
    reject([&] { validate(model, processor); });

    auto doc = JsonParser::parse_document(R"({"model":{"type":"BPE","byte_fallback":true,"vocab":{}},
                                            "added_tokens":[]})");
    const std::map<int, std::string> fixed{{13764, "▁"},
                                           {7, "<|startofcontext|>"},
                                           {4, "<|startoftranscript|>"},
                                           {5, "<|pnc|>"},
                                           {221, "<|verbatim|>"},
                                           {21, "<|unklang|>"},
                                           {62, "<|en|>"},
                                           {76, "<|de|>"},
                                           {3, "<|endoftext|>"},
                                           {300, "▁hi"},
                                           {301, "<0xC3>"},
                                           {302, "<0xA4>"}};
    auto& added = doc.obj.at("added_tokens");
    auto& words = doc.obj.at("model").obj.at("vocab").obj;
    for (int i = 0; i < vocabulary; i++) {
        const auto token = fixed.contains(i) ? fixed.at(i) : std::to_string(i);
        words[token] = JsonParser::parse(std::to_string(i));
        if (i < 255)
            added.arr.push_back(JsonParser::parse("{\"id\":" + std::to_string(i) +
                                                  ",\"special\":true,\"content\":" + json_escape(token) +
                                                  "}"));
    }
    assert(Vocabulary(doc).decode(std::array{4, 5, 62, 300, 13764, 301, 302, 3}) == "hi ä");
    added.arr[3] = added.arr[4];
    reject([&] { (void)Vocabulary(doc); });
    added = JsonParser::parse("null");
    reject([&] { (void)Vocabulary(doc); });
    added = JsonParser::parse("[]");
    reject([&] { (void)Vocabulary(doc); });
}

static void frontend() {
    using namespace cohere;
    assert(prompt("de").back() == 76 && prompt("en").back() == 62 && prompt("auto").back() == 21);
    reject([] { prompt("de-DE"); });
    assert(clean("  hi\n \t\xe2\x82\xac  ") == "hi €");
    assert(clean("w\xf0\x9f").starts_with("w\xef\xbf\xbd"));
    assert(clean("a\xed\xa0\x80").find('\xed') == std::string::npos);
    assert(bf16(1.f) == 0x3f80 && bf16(-1.f) == 0xbf80);
    LogMel mel;
    std::vector<float> pcm(16000);
    for (size_t i = 0; i < pcm.size(); ++i)
        pcm[i] = i < 8000 ? 0.f : .3f * std::sin(2 * std::numbers::pi * 440 * i / 16000);
    auto result = mel(pcm);
    assert(result.size() == 12800 && result == mel(pcm));
    double peak = 0;
    for (int b = 0; b < 128; b++) {
        double sum = 0, square = 0;
        for (int t = 0; t < 100; t++) {
            float x = std::bit_cast<float>(uint32_t(result[t * 128 + b]) << 16);
            assert(std::isfinite(x));
            sum += x;
            square += x * x;
            if (t >= 60 && b >= 16 && b < 21) peak = std::max(peak, double(x));
        }
        assert(std::abs(sum / 100) < .01 && square < 101);
    }
    assert(peak > .6);
    pcm[12] = std::numeric_limits<float>::quiet_NaN();
    reject([&] { mel(pcm); });
    reject([&] { mel(std::span(pcm).first(319)); });
    pcm.assign(545 * 512 + 1, 0);
    reject([&] { mel(pcm); });
}

int main() {
    metadata();
    frontend();
    using C = MicrophoneCaptions;
    std::vector<float> mic(16000);
    for (int i = 0; i < 16000; i++) mic[i] = (i & 1) ? .02f : -.02f;
    bool fail = false;
    size_t seen = 0, recognized = 0, largest = 0;
    int resets = 0;
    float score = 0.f;
    C stream(
        [&](auto x) {
            assert(x.size() && x.size() % 512 == 0 && x.size() <= 32 * 512);
            if (fail) throw std::invalid_argument("score failed");
            seen += x.size();
            return std::vector<float>(x.size() / 512, score);
        },
        [&](auto x) {
            assert(x.size() && x.size() <= 545 * 512);
            largest = std::max(x.size(), largest);
            return "revision" + std::to_string(++recognized);
        },
        [&] { ++resets; });
    reject([&] { stream.append("", mic); });
    reject([&] { stream.append("0", std::span(mic).first(15999)); });
    for (int i = 0; i < 4; i++) assert(stream.append("silence", mic).empty());
    assert(seen == 64000 && !recognized);
    score = .55f;
    auto first = stream.append("a", mic);
    assert(first.size() == 2 && !first[0].final && first[0].id == 1 && first[0].text.empty());
    assert(first[1].id == 1 && first[1].text == "revision1");
    auto next = stream.append("b", mic);
    assert(next.size() == 1 && next[0].input_id == first.front().input_id &&
           next.front().text == "revision2");
    score = 0;
    auto last = stream.append("c", mic);
    assert(last.size() == 1 && last.front().final && last.front().id == 1 &&
           last.front().text == "revision3");
    assert(stream.finish().empty());
    score = .7f;
    auto fresh = stream.append("d", mic);
    assert(fresh.front().input_id == "d" && fresh.front().id == 2);
    auto end = stream.finish();
    assert(end.size() == 1 && end.front().final && end.front().id == 2 && stream.finish().empty());
    for (int i = 0; i < 18; i++) stream.append("long", mic);
    assert(largest == 545 * 512);
    stream.clear();
    assert(stream.finish().empty());
    fail = true;
    reject([&] { stream.append("retry", mic); });
    fail = false;
    mic[12] = std::numeric_limits<float>::quiet_NaN();
    reject([&] { stream.append("nan", mic); });
    mic[12] = 2;
    reject([&] { stream.append("loud", mic); });
    mic[12] = .02f;
    const auto before = recognized;
    auto tail = stream.finish("only", mic);
    assert(recognized == before + 1 && tail.size() == 2);
    assert(!tail.front().final && tail.front().text.empty() && tail.back().final);
    auto open = stream.append("open", mic);
    auto closed = stream.finish("tail", mic);
    assert(closed.size() == 1 && closed.front().final && closed.front().id == open.front().id);
    assert(recognized == before + 3 && stream.finish().empty());
    mic.assign(16000, 0);
    stream.append("quiet", mic);
    auto quiet = stream.finish();
    assert(quiet.size() == 1 && quiet[0].final && quiet[0].text.empty());
    assert(resets >= 5);
    bool fault = false;
    MicrophoneCaptions broken(
        [](std::span<const float> pcm) { return std::vector<float>(pcm.size() / 512, .8f); },
        [&](std::span<const float>) -> std::string { throw std::invalid_argument("ASR"); },
        [&] {
            if (fault) throw std::runtime_error("secondary reset failure");
        });
    mic[17] = .25f;
    fault = true;
    reject([&] { broken.append("draft", mic); });
    reject([&] { broken.finish("tail", mic); });
    fault = false;
    assert(broken.finish().empty());
}
