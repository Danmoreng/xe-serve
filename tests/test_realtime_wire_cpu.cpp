// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "realtime_media.hpp"
#include "realtime_upgrade.hpp"

#include <cassert>
#include <limits>
#include <map>
#include <cstdint>
#include <cstring>
#include <stdexcept>

using namespace xe2::realtime;
template <class F> void reject(F&& f) {
    try {
        f();
    } catch (const ProtocolError& e) {
        assert(e.code == "invalid_media");
        return;
    }
    throw std::runtime_error("invalid packet accepted");
}

int main() {
    Admission admission;
    assert(!admission.busy());
    {
        Admission::Lease one(admission, false), two(admission, false), voice(admission, true);
        assert(admission.busy() && one && two && !voice);
    }
    {
        Admission::Lease call(admission, true), other(admission, true), web(admission, false);
        assert(admission.busy() && call && !other && !web);
    }
    assert(!admission.busy());
    Query params;
    assert(parse_query("model=org%2Fvoice&mode=omni&ref_audio_lang=en", params));
    assert(params.at("model") == "org/voice");
    for (auto raw : {"model=bad%", "model=bad%00", "model=foo&model=bar", "path=none", "mode=omnix",
                     "ref_audio_lang=de", "model=foo&", "mode=", "model=foo%0d%0a", "token=bad"})
        assert(!parse_query(raw, params));
    std::map<std::string, std::string> headers{{"host", "127.0.0.1:8000"},
                                               {"origin", "http://127.0.0.1:8000"}};
    assert(allow_origin(headers, 8000, ""));
    assert(!allow_origin(headers, 8001, ""));
    auto http = headers;
    http["host"] = "localhost";
    http["origin"] = "http://localhost";
    assert(allow_origin(http, 80, ""));
    assert(!allow_origin(http, 8080, ""));
    headers["origin"] = "https://example.test";
    assert(!allow_origin(headers, 8000, "*"));
    assert(allow_origin(headers, 8000, "https://example.test"));
    headers["origin"] = "null";
    assert(!allow_origin(headers, 8000, ""));
    headers.erase("origin");
    assert(allow_origin(headers, 8000, ""));
    assert(!valid_upgrade(headers));
    headers.insert({{"connection", "upgrade"},
                    {"upgrade", "websocket"},
                    {"sec-websocket-version", "13"},
                    {"sec-websocket-protocol", "map.realtime"},
                    {"sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="}});
    assert(valid_upgrade(headers));
    headers["connection"] = "keep-alive, Upgrade";
    headers["upgrade"] = "WebSocket";
    assert(valid_upgrade(headers));
    headers["sec-websocket-protocol"] = "other, map.realtime";
    assert(valid_upgrade(headers));
    headers["sec-websocket-protocol"] = "MAP.REALTIME";
    assert(!valid_upgrade(headers));
    headers["sec-websocket-protocol"] = "map.realtime";
    headers["connection"] = "x-upgrade";
    assert(!valid_upgrade(headers));
    headers["connection"] = "upgrade";
    headers["sec-websocket-key"][21] = 'B';
    assert(!valid_upgrade(headers));

    for (unsigned size : {1u, 2u, 3u, 17u, 1248u, 64000u}) {
        std::vector<uint8_t> in(size);
        for (unsigned j = 0; j < size; ++j) in[j] = uint8_t(131 * j);
        auto text = base64(in);
        assert(unbase64(text, size) == in);
        reject([&] { unbase64(text, size - 1); });
    }
    for (auto b64 : {"", "?", "AA", "AP==", "AAA===", "A=AA", "AAAA\n", "====", "AAA!"})
        reject([&] { unbase64(b64, 100); });
    std::vector<float> mic(16000);
    mic[0] = -1;
    mic.back() = 1;
    auto encoded = encode_pcm(mic);
    assert(decode_pcm(encoded) == mic);
    mic.front() = std::numeric_limits<float>::quiet_NaN();
    reject([&] { decode_pcm(encode_pcm(mic)); });
    mic.front() = 1.1f;
    reject([&] { decode_pcm(encode_pcm(mic)); });
    mic.pop_back();
    reject([&] { decode_pcm(encode_pcm(mic)); });
    std::vector<uint8_t> wav(44 + 32000);
    auto put = [&](size_t i, int n) {
        for (int j = 0; j < 4; ++j) wav[i + j] = uint8_t(n >> (8 * j));
    };
    std::memcpy(wav.data(), "RIFF", 4);
    put(4, int(wav.size() - 8));
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
    put(16, 16);
    put(20, 65537);
    put(24, 16000);
    put(28, 32000);
    put(32, 16 * 65536 + 2);
    std::memcpy(wav.data() + 36, "data", 4);
    put(40, 32000);
    wav[45] = 128;
    assert(decode_pcm(base64(wav)).front() == -1);
    put(40, -1);
    reject([&] { decode_pcm(base64(wav)); });
    put(40, INT32_MAX);
    reject([&] { decode_pcm(base64(wav)); });
    put(40, 32000);
    put(24, 8000);
    reject([&] { decode_pcm(base64(wav)); });
}
