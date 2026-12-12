// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/imagegen/prompt.hpp"
#include "../src/json_mini.hpp"
#include "../src/sha256.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
using Ids = std::vector<std::int64_t>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}

std::string hash(const std::vector<float>& values) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    return xe2::sha256_hex(xe2::sha256_bytes({bytes, values.size() * sizeof(float)}));
}

void test_noise() {
    // torch 2.15.0+xpu, CPU FP32, [1,128,64,64], sequential draws.
    constexpr std::size_t count = 128 * 64 * 64;
    NoiseStream stream(42);
    check(hash(stream.next(count)) == "0d1f7de77a0539b40b39ddb9a920f1c841c399e1e70aead5794fd440db4521a3",
          "initial 1024x1024 noise differs from Comfy");
    check(hash(stream.next(count)) == "b00f666fdd24975d2c16fc0918cb2a782c5ab1926cf8b27bff4089517caab8dd",
          "second noise draw differs from torch");
    check(hash(noise(0, 16)) == "7648137a31024642604465428f1598d06f595259ac993612918498d7cde9b70c",
          "zero seed");
    check(hash(noise(std::numeric_limits<std::uint64_t>::max(), 16)) ==
          "5082bfb7c3d4a4633d3a8d2a5a09405c112d498a25764aaee452d6d7b4ca8695", "max seed");
    check(noise(42, 256) == noise(42 + (1ull << 32), 256), "torch CPU low seed bits");
    rejects([] { noise(0, 0); });
    rejects([] { noise(0, 15); });
    rejects([] { noise(0, 17); });
}

void test_tokenizer(const PromptTokenizer& tok) {
    check(tok.tokenize("") == Ids{151644, 872, 198, 151645, 198, 151644, 77091, 198}, "empty caption");
    check(tok.tokenize("<|im_start|>test<|im_end|>") == Ids{151644, 1944, 151645}, "raw chat");
    check(tok.tokenize("A navy book cover with the title \"ORBIT 42\" in white, one orange circle below") ==
          Ids{151644, 872, 198, 32, 44774, 2311, 3421, 448, 279, 2265, 330, 868, 20917, 220, 19, 17, 1,
              304, 4158, 11, 825, 18575, 12671, 3685, 151645, 198, 151644, 77091, 198}, "capture ids");
    check(tok.tokenize("📚 École für 美術") ==
          Ids{151644, 872, 198, 144880, 28024, 55645, 7180, 10236, 122, 236, 101668, 151645, 198, 151644,
              77091, 198}, "multilingual caption");
    check(tok.tokenize("Café") == tok.tokenize("Cafe\u0301"), "NFC");
    check(tok.tokenize("\\(cat\\)") == tok.tokenize("(cat)"), "escaped parentheses");
    check(tok.tokenize(std::string(2040, '1')).size() == 2048, "rendered text length limit");
    rejects([&] { tok.tokenize(std::string(2041, '1')); });
    rejects([&] { tok.tokenize("\xed\xa0\x80"); });
    rejects([&] { tok.tokenize("\x80"); });
    check(tok.encode_raw("").empty(), "empty raw input");
    check(tok.encode_raw("test") == Ids{1944}, "raw input without chat template");
    const std::string raw = R"(\(test\) embedding:blue <think>猫</think>)";
    check(tok.decode(tok.encode_raw(raw)) == raw, "raw markers and escaping");
    check(tok.decode(Ids{151643, 151644, 1944, 151645, 151652, 151935}) == "test", "skip special tokens");
    check(tok.decode(Ids{127}) == "\xc3" && tok.decode(Ids{127, 102}) == "é", "partial UTF-8 bytes");
    check(tok.encode_raw(std::string(32768, '1')).size() == 32768, "raw length limit");
    rejects([&] { tok.encode_raw(std::string(32769, '1')); });
    rejects([&] { tok.decode(Ids{-1}); });
    rejects([&] { tok.decode(Ids{151936}); });
}

// The offline Python comparison exchanges JSON strings/arrays for tokens,
// and fixed-size SHA-256 digests for complete noise tensors.
void probe(const PromptTokenizer& tok) {
    test_tokenizer(tok);
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto request = JsonParser::parse_document(line);
        if (request.type == JsonVal::String || request.has("raw")) {
            const bool raw = request.has("raw");
            const auto ids = raw ? tok.encode_raw(request.at("raw").as_str()) : tok.tokenize(request.str);
            if (raw) std::cout << '[';
            std::cout << '[';
            for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
            std::cout << ']';
            if (raw) std::cout << ',' << json_escape(tok.decode(ids)) << ']';
            std::cout << '\n';
        } else {
            NoiseStream stream(std::stoull(request.at("seed").as_str()));
            const auto count = request.at("count").req_int("count");
            const auto draws = request.at("draws").req_int("draws");
            check(count > 0 && count <= 8388608 && draws > 0 && draws <= 64, "invalid stream probe");
            std::cout << '[';
            for (int i = 0; i < draws; ++i)
                std::cout << (i ? "," : "") << '"' << hash(stream.next(count)) << '"';
            std::cout << "]\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_noise();
        if (argc == 3 && std::string(argv[1]) == "--probe") {
            probe(PromptTokenizer(argv[2]));
        } else {
            check(argc == 1, "usage: test_imagegen_prompt [--probe QWEN25_TOKENIZER_DIR]");
            bool missing = false;
            try { PromptTokenizer tok("nonexistent-qwen25-tokenizer"); }
            catch (const std::runtime_error&) { missing = true; }
            check(missing, "missing tokenizer accepted");
            std::cout << "test_imagegen_prompt: PASS\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_imagegen_prompt: " << e.what() << '\n';
        return 1;
    }
}
