// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_session.hpp"
#include "minicpmo55_model.hpp"
#include "minicpmo55_voice.hpp"
#include "tokenizer.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

using namespace xe2;
namespace {
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
void card(MiniCPMO55Input& in) {
    in.width = 512;
    in.height = 384;
    in.rgb.assign(512 * 384 * 3, 255);
    for (int y = 0; y < 384; y++)
        for (int x = 0; x < 512; x++) {
            if ((x - 256) * (x - 256) + (y - 192) * (y - 192) <= 120 * 120) {
                in.rgb[(y * 512 + x) * 3 + 1] = 0;
                in.rgb[(y * 512 + x) * 3 + 2] = 0;
            }
        }
}
} // namespace

// Optional offline probe. Input is a synthetic spoken question about the
// camera in mono LE s16 at 16 kHz. Rendered audio is mono LE f32 at 24 kHz.
int main(int argc, char** argv) try {
    using namespace std::chrono;
    if (argc != 7)
        throw std::invalid_argument("model base kernels voice.safetensors question.raw answer.f32");
    MiniCPMO55LoadOptions load;
    load.model_dir = argv[1];
    load.base_metadata_dir = argv[2];
    load.kernel_dir = argv[3];
    load.max_seq = 32768;
    load.voice_file = argv[4];
    load.prefill_chunk = 192;
    load.load_vision = load.load_audio = load.load_talker = true;
    std::ifstream input(argv[5], std::ios::binary);
    std::ofstream output(argv[6], std::ios::binary);
    require(input && output, "missing input or output");
    Tokenizer tok;
    require(tok.load(argv[2]), "missing tokenizer");
    MiniCPMO55Engine engine(load);

    MiniCPMO55SessionOptions cfg;
    cfg.seed = 123456;
    cfg.greedy = true;
    cfg.generate_audio = false;
    MiniCPMO55Input text;
    text.text = "What is the capital of France?";
    text.id = "typed";
    std::string first;
    for (int i = 0; i < 2; ++i) {
        MiniCPMO55Session s(engine, tok, cfg);
        auto r = s.append(text);
        require(!r.audio_rows && !r.image_rows && r.pcm.empty() && r.unit == 1, "typed unit");
        if (i) require(first == r.text, "session state leaked");
        first = r.text;
        int pos = engine.kv_pos();
        try {
            s.append(text);
            require(false, "duplicate accepted");
        } catch (const std::invalid_argument&) {
        }
        MiniCPMO55Input bad;
        bad.id = "bad";
        bad.audio.resize(15999);
        try {
            s.append(bad);
            require(false, "truncated PCM accepted");
        } catch (const std::invalid_argument&) {
        }
        require(engine.kv_pos() == pos, "rejection mutated KV");
        auto ack = s.interrupt(r.epoch);
        require(ack.last_committed_input_id == "typed" && ack.new_epoch == 2, "wrong interrupt watermark");
        require(s.interrupt(1).recovery == "already_retired", "duplicate interruption");
        s.close();
        s.close();
        require(!engine.kv_pos() && !engine.talker()->cursor(), "unclean close");
    }
    std::cerr << "typed: " << first << '\n';
    cfg.generate_audio = true;
    cfg.greedy = false;
    MiniCPMO55Session s(engine, tok, cfg);
    MiniCPMO55Input in;
    card(in);
    size_t samples = 0;
    bool ended = false;
    for (int i = 0; i < 32 && !ended; ++i) {
        std::vector<int16_t> pcm(16000);
        input.read(reinterpret_cast<char*>(pcm.data()), 32000);
        if (!i) require(input.gcount() > 0, "empty fixture");
        in.id = std::to_string(i);
        in.audio.clear();
        for (auto sample : pcm) in.audio.push_back(sample / 32768.f);
        auto start = steady_clock::now();
        auto out = s.append(in);
        double ms = duration<double, std::milli>(steady_clock::now() - start).count();
        require(out.image_rows == 63 && out.audio_rows == 10, "bad media rows");
        require(out.unit == uint64_t(i + 1) && out.input_id == in.id, "out-of-order response");
        for (float x : out.pcm) require(std::isfinite(x) && std::abs(x) <= 1, "invalid samples");
        if (!out.pcm.empty()) output.write(reinterpret_cast<const char*>(out.pcm.data()), out.pcm.size() * 4);
        std::cerr << "unit=" << out.unit << " p=" << out.decision.p_speak << " turn=" << out.turn
                  << " kv=" << out.kv << " pcm=" << out.pcm.size() << " ms=" << ms << " " << out.text << "\n";
        samples += out.pcm.size();
        ended = out.turn_end;
    }
    output.flush();
    require(samples && ended && output, "missing audio or final event");
    s.close();
    require(!engine.audio()->cached_whisper_positions() && !engine.talker()->cursor(), "stale speech");
    std::cerr << "PASS session, samples=" << samples
              << " allocated MiB=" << engine.vram_bytes() / (1024 * 1024) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
