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
    frontend();
    using C = MicrophoneCaptions;
    std::vector<float> mic(16000);
    for (int i = 0; i < 16000; i++) mic[i] = (i & 1) ? .02f : -.02f;
    size_t seen = 0, recognized = 0, largest = 0;
    int resets = 0;
    float score = 0.f;
    C stream(
        [&](auto x) {
            assert(x.size() && x.size() % 512 == 0 && x.size() <= 32 * 512);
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
    mic.assign(16000, 0);
    stream.append("quiet", mic);
    auto quiet = stream.finish();
    assert(quiet.size() == 1 && quiet[0].final && quiet[0].text.empty());
    assert(resets >= 5);
}
