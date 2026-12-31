// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks of the Mistral 5 / NemoChonk Pixtral vision path: mistral-common image geometry and token
// layout, Tekken chat rendering of image parts, prompt alignment (fail-closed), prefix-cache keys, RoPE tables,
// OpenCV-compatible cubic resize and patchify.

#include "http_server.hpp"
#include "lineage_prefix_cache.hpp"
#include "nemochonk_slot_policy.hpp"
#include "nemochonk_vision_request.hpp"
#include "nemochonk_exl3.hpp"
#include "nemochonk_vision.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (...) {
        return true;
    }
    return false;
}

std::string b64_encode(const std::string& raw) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < raw.size(); i += 3) {
        uint32_t v = ((uint32_t)(unsigned char)raw[i]) << 16;
        if (i + 1 < raw.size()) v |= ((uint32_t)(unsigned char)raw[i + 1]) << 8;
        if (i + 2 < raw.size()) v |= (uint32_t)(unsigned char)raw[i + 2];
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(i + 1 < raw.size() ? kTab[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < raw.size() ? kTab[v & 63] : '=');
    }
    return out;
}

// Minimal Tekken v15 checkpoint dir: tekken.json with the image specials + params.json with a vision_encoder.
std::filesystem::path write_fixture() {
    auto dir = std::filesystem::temp_directory_path() / ("xe_nemochonk_vision_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    {
        std::ofstream ofs(dir / "tekken.json", std::ios::binary);
        ofs << R"({
  "config": {
    "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "num_vocab_tokens": 1256,
    "default_vocab_size": 1256,
    "default_num_special_tokens": 1000,
    "version": "v15"
  },
  "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
  "special_tokens": [
    {"rank": 0, "token_str": "<unk>", "is_control": true},
    {"rank": 1, "token_str": "<s>", "is_control": true},
    {"rank": 2, "token_str": "</s>", "is_control": true},
    {"rank": 3, "token_str": "[INST]", "is_control": true},
    {"rank": 4, "token_str": "[/INST]", "is_control": true},
    {"rank": 10, "token_str": "[IMG]", "is_control": true},
    {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
    {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
    {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
    {"rank": 34, "token_str": "[THINK]", "is_control": false},
    {"rank": 35, "token_str": "[/THINK]", "is_control": false}
  ],
  "vocab": [
)";
        for (int b = 0; b < 256; ++b) {
            ofs << "    {\"rank\": " << b << ", \"token_bytes\": \"" << b64_encode(std::string(1, (char)b))
                << "\", \"token_str\": null}" << (b + 1 < 256 ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
    {
        std::ofstream ofs(dir / "params.json", std::ios::binary);
        ofs << R"({"dim": 3072, "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12,
  "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
  "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
  "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
  "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true}})";
    }
    return dir;
}

// A one-layer HF tower. Distinct widths catch transposed projector and FFN shapes.
enum class Fault { None, Missing, Transposed, Codebook, Bitrate, Float32, MixedTower, MixedAdapter };

void write_tower(const std::filesystem::path& path, const xe2::NcVisionConfig& c, Fault fault) {
    std::ostringstream header;
    std::vector<uint16_t> data;
    auto tensor = [&](const std::string& name, const std::string& dtype, std::initializer_list<int> shape) {
        const size_t start = data.size() * 2;
        header << (start ? "," : "{") << '"' << name << R"(":{"dtype":")" << dtype << R"(","shape":[)";
        size_t count = 1;
        for (auto it = shape.begin(); it != shape.end(); ++it) {
            header << (it == shape.begin() ? "" : ",") << *it;
            count *= *it;
        }
        if (dtype == "I32") {
            const uint32_t marker = fault == Fault::Codebook ? 0 : xe2::kExl3Mul1Const;
            data.push_back((uint16_t)marker);
            data.push_back((uint16_t)(marker >> 16));
        } else {
            data.insert(data.end(), count * (dtype == "F32" ? 2 : 1), dtype == "F16" ? 0x3c00 : 0);
        }
        header << R"(],"data_offsets":[)" << start << ',' << data.size() * 2 << "]}";
    };
    auto linear = [&](const std::string& name, int in, int out) {
        const bool four_bit = (fault == Fault::MixedTower && name.ends_with("feed_forward.w2")) ||
                              (fault == Fault::MixedAdapter && name.ends_with("w_in"));
        tensor(name + ".trellis", "I16", {in / 16, out / 16, fault == Fault::Bitrate ? 72 : four_bit ? 64 : 96});
        tensor(name + ".suh", "F16", {in});
        tensor(name + ".svh", "F16", {out});
        tensor(name + ".mul1", "I32", {1});
    };
    const int d = c.hidden_size, t = c.text_dim, i = c.intermediate_size;
    tensor("model.vision_tower.patch_conv.weight", "BF16", {d, 3, c.patch_size, c.patch_size});
    tensor("model.vision_tower.ln_pre.weight", fault == Fault::Float32 ? "F32" : "F16", {d});
    const std::string proj = "model.multi_modal_projector.";
    tensor(proj + "pre_mm_projector_norm.weight", "BF16", {d});
    if (fault == Fault::Transposed) tensor(proj + "patch_merger.weight", "BF16", {4 * d, d});
    else tensor(proj + "patch_merger.weight", "BF16", {d, 4 * d});
    linear(proj + "w_in", d, t);
    linear(proj + "w_out", t, t);
    const std::string layer = "model.vision_tower.layers.0.";
    tensor(layer + "attention_norm.weight", "BF16", {d});
    if (fault != Fault::Missing) tensor(layer + "ffn_norm.weight", "BF16", {d});
    for (const auto* name : {"q_proj", "k_proj", "v_proj", "o_proj"}) linear(layer + "attention." + name, d, d);
    linear(layer + "feed_forward.w1", d, i);
    linear(layer + "feed_forward.w2", i, d);
    linear(layer + "feed_forward.w3", d, i);

    std::string json = header.str() + "}";
    json.resize((json.size() + 7) & ~size_t(7), ' ');
    const uint64_t len = json.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out << json;
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * 2);
}

void check_exl3_tower(const std::filesystem::path& hf, xe2::NcVisionConfig c) {
    using namespace xe2;
    using Encoder = NemoChonkVisionEncoder;
    const auto index = hf / "model.safetensors.index.json";
    std::ofstream(index) << R"({"weight_map":{"model.vision_tower.patch_conv.weight":"shard.safetensors"}})";
    check(Encoder::has_vision_weights(hf.string()), "detect indexed HF tower without opening shards");
    std::ofstream(index) << R"({"weight_map":{"vision_encoder.patch_conv.weight":"shard.safetensors"}})";
    check(!Encoder::has_vision_weights(hf.string()), "HF index requires the HF patch key");
    std::filesystem::remove(index);

    const auto nano = c;
    c.num_hidden_layers = 1;
    c.hidden_size = 128;
    c.intermediate_size = 256;
    c.text_dim = 384;
    const auto file = hf / "model.safetensors";
    auto validate = [&](bool resident = false) { return Encoder::validate_exl3(hf.string(), c, resident); };
    write_tower(file, c, Fault::None);
    check(Encoder::has_vision_weights(hf.string()), "detect single-file HF tower");
    validate();
    // Validation only registers virtual tensors. Exercise the deferred BF16 reads too.
    {
        SafetensorsStore st;
        st.open_dir(hf.string());
        nc_exl3_add_plain(st, "norm", "model.vision_tower.ln_pre.weight", {c.hidden_size});
        std::vector<uint16_t> norm(c.hidden_size);
        st.read_tensor(st.get("norm"), norm.data());
        check(std::all_of(norm.begin(), norm.end(), [](uint16_t x) { return x == 0x3f80; }), "F16 ones to BF16");
        nc_exl3_add_linear(st, "in", "model.multi_modal_projector.w_in", c.text_dim, c.hidden_size);
        std::vector<uint16_t> weights((size_t)c.text_dim * c.hidden_size);
        st.read_tensor(st.get("in.weight"), weights.data());
        check(ncv::bf16_to_f32(weights[0]) < 0 && ncv::bf16_to_f32(weights[1]) == 0,
              "zero trellis with unit scales yields a negative DC coefficient");
    }
    auto reject = [&](Fault fault, const char* reason) {
        write_tower(file, c, fault);
        try {
            validate();
            check(false, reason);
        } catch (const std::runtime_error& ex) {
            check(std::string(ex.what()).find(reason) != std::string::npos, reason);
        }
    };
    reject(Fault::Missing, "ffn_norm.weight");
    reject(Fault::Transposed, "patch_merger.weight");
    reject(Fault::Codebook, "mul1");
    reject(Fault::Bitrate, "bits2=9");
    reject(Fault::Float32, "ln_pre.weight");

    // Check every projection, including the last W2. Keep valid mixed
    // towers working and allow independent adapter bitrates.
    write_tower(file, c, Fault::MixedTower);
    check(!validate(), "mixed-bit tower stays expanded");
    write_tower(file, c, Fault::MixedAdapter);
    check(validate(), "adapter does not affect the transformer layout");
    write_tower(file, c, Fault::None);
    check(validate() && !validate(true), "default packed RAM and expanded VRAM");
    const auto bf16 = Encoder::planned_vram_bytes(nano, true, false);
    auto native = nano;
    native.exl3 = false;
    check(Encoder::planned_vram_bytes(native, false, false) == Encoder::planned_vram_bytes(native, false, true),
          "native tower unaffected by EXL3 flag");
    setenv("XE_NC_VISION_EXL3", "1", 1);
    check(validate(true), "explicit resident packing");
    const auto resident = Encoder::planned_vram_bytes(nano, true, true);
    const auto two = Encoder::planned_vram_bytes(nano, false, true);
    setenv("XE_NC_VISION_SYNC", "1", 1);
    const auto one = Encoder::planned_vram_bytes(nano, false, true);
    const auto D = size_t(nano.hidden_size), I = size_t(nano.intermediate_size);
    const size_t layer = 4 * D + 4 * exl3_weight_bytes(D, D, 12) + 3 * exl3_weight_bytes(D, I, 12);
    check(two == one + layer, "prefetch reserves exactly one extra packed layer");
    check(resident == one + (nano.num_hidden_layers - 1) * layer && resident < bf16,
          "resident packed weights reserve the entire tower");
    check(Encoder::planned_vram_bytes(nano, true, true) == resident, "sync only affects RAM staging");
    unsetenv("XE_NC_VISION_SYNC");
    setenv("XE_NC_VISION_EXL3", "0", 1);
    check(!validate() && !validate(true), "explicit rollback restores BF16");
    unsetenv("XE_NC_VISION_EXL3");
    write_tower(file, c, Fault::None);
}

void check_vision_policy() {
    using xe2::ncv::enable_vision_for_slots;
    check(enable_vision_for_slots(1, false, true, 1, 1, 1, 1), "single slot retains auto-discovery");
    check(!enable_vision_for_slots(2, false, true, 1, 1, 1, 1), "multi-slot vision is opt-in");
    check(!enable_vision_for_slots(2, false, true, 2, 1, 1, 2), "TP text serving keeps its memory budget");
    check(enable_vision_for_slots(2, true, true, 1, 1, 0, 1), "one GPU with automatic PP");
    check(enable_vision_for_slots(4, true, true, 1, 1, 1, 1), "explicit single GPU");
    check(enable_vision_for_slots(2, true, true, 2, 1, 1, 2), "explicit TP2 vision");
    check(enable_vision_for_slots(4, true, true, 2, 1, 1, 2), "explicit TP2 vision with four slots");
    check(enable_vision_for_slots(16, true, true, 2, 1, 1, 2), "explicit TP2 vision with sixteen slots");
    check(throws([] { enable_vision_for_slots(5, true, true, 1, 1, 1, 1); }), "reject more than four vision slots");
    check(throws([] { enable_vision_for_slots(17, true, true, 2, 1, 1, 2); }), "reject more than sixteen TP2 vision slots");
    check(!enable_vision_for_slots(5, false, true, 1, 1, 1, 1), "text-only servers can use more than four slots");
    check(!enable_vision_for_slots(2, false, true, 2, 1, 1, 2), "TP2 multi-slot vision is opt-in");
    check(throws([] { enable_vision_for_slots(2, true, true, 2, 1, 1, 1); }), "reject TP2 with one selected GPU");
    check(throws([] { enable_vision_for_slots(2, true, true, 2, 1, 1, 3); }), "reject TP2 with an extra selected GPU");
    check(throws([] { enable_vision_for_slots(2, true, true, 2, 1, 0, 1); }), "reject TP2 with automatic PP on one GPU");
    check(throws([] { enable_vision_for_slots(2, true, true, 1, 2, 1, 2); }), "reject EP vision");
    check(throws([] { enable_vision_for_slots(2, true, true, 2, 2, 1, 2); }), "reject TP2 with EP vision");
    check(throws([] { enable_vision_for_slots(2, true, true, 1, 1, 2, 2); }), "reject PP vision");
    check(throws([] { enable_vision_for_slots(2, true, true, 2, 1, 2, 2); }), "reject TP2 with PP vision");
    check(throws([] { enable_vision_for_slots(2, true, true, 1, 1, 0, 2); }), "reject multi-GPU automatic PP");
    check(throws([] { enable_vision_for_slots(2, true, true, 4, 1, 1, 4); }), "reject TP beyond two GPUs");
    check(throws([] { enable_vision_for_slots(2, true, false, 1, 1, 1, 1); }), "reject missing vision assets");
    check(throws([] { enable_vision_for_slots(2, true, false, 2, 1, 1, 2); }), "reject missing TP2 vision assets");
}

// Two scheduler turns interleaved at a split image, using a one-image LRU to force eviction.
void check_vision_turns() {
    using namespace xe2;
    using Image = RequestImage;
    struct Encoder {
        NcVisionConfig cfg;
        explicit Encoder(size_t budget = 8) : cache(budget) { cfg.text_dim = 1; }
        Qwen4ImageCache cache;
        int calls = 0, cols = 2, rows = 2;
        const NcVisionConfig& config() const { return cfg; }
        NcImageEmbeds encode_image(const uint8_t* src, size_t size) {
            ++calls;
            auto data = std::make_shared<std::vector<uint16_t>>(cols * rows);
            for (int i = 0; i < cols * rows; ++i) (*data)[i] = src[0] + i;
            cache.remember(sha256_bytes({src, size}), data);
            return {cols, rows, std::move(data)};
        }
    } enc;
    struct Span { int pos, count; const uint16_t* data; };
    struct Pipeline {
        std::vector<Span> active;
        bool fail = false;
        void set_embed_overrides(const std::vector<Span>& spans) {
            check(active.empty(), "no overrides carried over from a previous turn");
            active = spans;
            if (fail) throw std::runtime_error("injected partial installation failure");
        }
        void clear_embed_overrides() { active.clear(); }
    } pipe;
    using Request = ncv::VisionRequest<Span>;
    static_assert(!std::is_constructible_v<Request, const std::vector<int>&, std::vector<Image>&&,
                                           Encoder*, ncv::ImagePrefixIds&>);
    ncv::ImagePrefixIds ids;
    const std::vector<int> prompt{1, 10, 10, 12, 10, 10, 13, 4};
    const std::vector<Image> red{{{11}, 4, 4, 4}}, blue{{{41}, 4, 4, 4}}, none;
    Request a(prompt, red, &enc, ids), b(prompt, blue, &enc, ids), text(prompt, none, &enc, ids);
    check(enc.calls == 0 && a.key(prompt) != b.key(prompt), "image-aware slot choice before encoding");
    check(text.key(prompt) == prompt, "text-only request keeps raw token IDs");
    auto ok = [] { return false; };
    auto plain = [&] { check(pipe.active.empty(), "plain prefill sees no overrides"); return 0; };
    check(a.prefill(pipe, 2, 2, ok, plain) == 0 && enc.calls == 0, "empty range inside a row skips vision");

    // The CLI and HTTP probe supply patch dimensions, while the prompt uses merged token dimensions.
    Encoder cli;
    cli.cols = 4;
    cli.rows = 3;
    std::vector<Image> input(1);
    auto& img = input.front();
    img.bytes = {51};
    const int cols = ncv::request_grid(100, 75, cli.cfg, img.grid_h, img.grid_w, img.num_tokens);
    check(cols == 4 && img.grid_h == 6 && img.grid_w == 8 && img.num_tokens == 12, "CLI image patch grid");
    const auto layout = ncv::image_tokens(cli.cols, cli.rows, cli.cfg);
    Request image(layout, input, &cli, ids);
    image.prefill(pipe, 0, (int)layout.size(), ok, [&] {
        check(pipe.active.size() == 3 && pipe.active.back().count == 4 && pipe.active.back().data[3] == 62,
              "CLI grid binds the correct image rows and columns");
        return 0;
    });
    check(cli.calls == 1 && pipe.active.empty(), "CLI image consumed once");
    const std::vector<Image> merged{{img.bytes, cli.rows, cli.cols, img.num_tokens}};
    check(throws([&] { Request invalid(layout, merged, &cli, ids); }), "reject merged dimensions as patch grid");

    a.prefill(pipe, 0, 3, ok, [&] {
        check(pipe.active.size() == 1 && pipe.active[0].pos == 1 && pipe.active[0].data[0] == 11, "first red row");
        return 0;
    });
    check(pipe.active.empty(), "clear before yielding the engine");
    b.prefill(pipe, 0, 8, ok, [&] {
        check(pipe.active.size() == 2 && pipe.active[1].data[0] == 43, "other slot sees blue only");
        return 0;
    });
    check(enc.cache.stats().evictions == 1, "other slot evicts red");
    text.prefill(pipe, 0, 8, ok, plain);
    a.prefill(pipe, 3, 8, ok, [&] {
        check(pipe.active.size() == 1 && pipe.active[0].pos == 4 && pipe.active[0].data[0] == 13,
              "red owner survives eviction and resumes at its second row");
        return 0;
    });
    check(enc.calls == 2 && pipe.active.empty(), "no redundant encoding or decode overrides");

    // A continuation must prefer its slot and can skip the image after live or snapshot reuse.
    using Cache = LineagePrefixCache<int>;
    using Slot = NemoChonkSlot<Cache>;
    Slot::List slots;
    slots.push_back(std::make_unique<Slot>(true, 64));
    slots.push_back(std::make_unique<Slot>(true, 64));
    slots[0]->cache.set_live(a.key(prompt), false);
    slots[1]->cache.record_checkpoint(b.key(prompt), false, 4, 97);
    uint64_t clock = 0;
    slots[0]->finish(clock, true);
    slots[1]->finish(clock, true);
    auto extended = prompt;
    extended.push_back(88);
    Request next(extended, blue, &enc, ids);
    const auto& key = next.key(extended);
    check(Slot::pick(slots, key) == 1, "blue continuation beats the older red slot");
    int snap = 0;
    auto match = slots[1]->cache.match_and_prepare(key, false, &snap);
    check(match.kind == Cache::MatchKind::Snapshot && snap == 97, "restore matching vision checkpoint");
    next.prefill(pipe, match.matched_len, 9, ok, plain);
    Request live(extended, red, &enc, ids);
    const auto hit = slots[0]->cache.match_and_prepare(live.key(extended), false, &snap);
    check(hit.kind == Cache::MatchKind::Live && hit.matched_len == 8, "live continuation keeps matching image");
    live.prefill(pipe, hit.matched_len, 9, ok, plain);
    check(enc.calls == 2, "cached images need no encoding");
    check(slots[0]->cache.reusable_len(key) == 0, "same prompt with different image cannot reuse live KV");

    Request aborted(prompt, red, &enc, ids);
    check(aborted.prefill(pipe, 0, 8, [] { return true; }, plain) == -1 && enc.calls == 2,
          "cancel before encoding");
    check(aborted.prefill(pipe, 0, 8, ok, [] { return -1; }) == -1 && pipe.active.empty(),
          "cancel inside prefill clears overrides");
    pipe.fail = true;
    check(throws([&] { aborted.prefill(pipe, 0, 8, ok, plain); }) && pipe.active.empty(),
          "partial pipeline installation clears overrides");
    pipe.fail = false;
    check(throws([&] {
        aborted.prefill(pipe, 0, 8, ok, []() -> int { throw std::runtime_error("prefill error"); });
    }) && pipe.active.empty(), "prefill exception clears overrides");
    const std::vector<Image> malformed{{{11}, 4, 4, 3}};
    check(throws([&] { Request invalid(prompt, malformed, &enc, ids); }), "reject invalid image token reservation");

    // The pipeline clips a whole-row span to the active segment. Test both sides of
    // a split in each row, then resume a fresh request midway through the last row.
    auto segment = [&](Request& request, int pos, int row_start, int value) {
        request.prefill(pipe, pos, pos + 1, ok, [&] {
            check(pipe.active.size() == 1 && pipe.active[0].pos == row_start &&
                  pipe.active[0].count == 2 && pipe.active[0].data[pos - row_start] == value,
                  "split row keeps absolute position and correct embedding offset");
            return 0;
        });
        check(pipe.active.empty(), "mid-row handoff clears overrides");
    };
    const int before = enc.calls;
    Request split(prompt, red, &enc, ids);
    segment(split, 1, 1, 11);
    segment(split, 2, 1, 12);
    segment(split, 4, 4, 13);
    segment(split, 5, 4, 14);
    check(enc.calls == before + 1, "retain a split image through the final token");
    Request restored(prompt, blue, &enc, ids);
    segment(restored, 5, 4, 44);
    check(enc.calls == before + 2, "mid-row prefix restore encodes the remaining image");

    Encoder uncached(0);
    Request no_cache(prompt, red, &uncached, ids);
    segment(no_cache, 1, 1, 11);
    segment(no_cache, 5, 4, 14);
    check(uncached.calls == 1 && uncached.cache.stats().entries == 0,
          "request owns split image even when embedding cache is disabled");

    auto both = prompt;
    both.insert(both.end(), prompt.begin(), prompt.end());
    const std::vector<Image> duplicate(2, red.front());
    Request twice(both, duplicate, &uncached, ids);
    check(twice.key(both)[1] == twice.key(both)[9], "repeated image uses the same prefix ID");
    const int prior = uncached.calls;
    segment(twice, 1, 1, 11);
    twice.prefill(pipe, 2, 10, ok, [&] {
        check(pipe.active.size() == 3 && pipe.active.back().pos == 9, "segment crosses into the second occurrence");
        return 0;
    });
    segment(twice, 10, 9, 12);
    segment(twice, 13, 12, 14);
    check(uncached.calls == prior + 2, "repeated uncached images retain independent owners across handoffs");

    // Dropping the request between two images must not install partial overrides.
    const std::vector<Image> pair{red.front(), blue.front()};
    Request multi(both, pair, &enc, ids);
    const int started = enc.calls;
    int checks = 0;
    check(multi.prefill(pipe, 0, (int)both.size(), [&] { return ++checks == 2; }, plain) == -1 &&
          enc.calls == started + 1 && pipe.active.empty(), "abort before second image leaves no overrides");

    Request cancel_after_encode(prompt, blue, &enc, ids);
    checks = 0;
    check(cancel_after_encode.prefill(pipe, 0, 8, [&] { return ++checks == 2; }, plain) == -1 &&
          enc.calls == started + 2 && pipe.active.empty(), "abort after final encode skips prefill");

    // Refresh a common digest between batches of at most 1024 new IDs. No worker
    // can run a full eviction cycle while another worker is waiting to refresh it.
    constexpr int workers = 4, rounds = 5, batch = 256;
    const auto cold = sha256_bytes(red[0].bytes), hot = sha256_bytes(blue[0].bytes);
    const int old_id = ids.get(cold), hot_id = ids.get(hot);
    std::barrier sync(workers);
    std::vector<int> fresh(workers * rounds * batch), shared(workers * rounds);
    std::vector<std::jthread> threads;
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([&, w] {
            for (int r = 0; r < rounds; ++r) {
                sync.arrive_and_wait();
                const int offset = r * workers + w;
                for (int i = 0; i < batch; ++i) {
                    Sha256Digest other{(uint8_t)offset, (uint8_t)i};
                    fresh[offset * batch + i] = ids.get(other);
                }
                shared[offset] = ids.get(hot);
            }
        });
    }
    for (auto& thread : threads) thread.join();
    check(std::all_of(shared.begin(), shared.end(), [&](int id) { return id == hot_id; }),
          "concurrent lookups retain the same hot prefix ID");
    fresh.insert(fresh.end(), {hot_id, old_id, ids.get(cold)});
    std::sort(fresh.begin(), fresh.end());
    check(fresh.back() <= -2 && std::adjacent_find(fresh.begin(), fresh.end()) == fresh.end(),
          "concurrent lookups and reinsertions never alias old or active prefix IDs");
}

} // namespace

int main() {
    using namespace xe2;
    unsetenv("XE_NC_VISION_EXL3");
    unsetenv("XE_NC_VISION_SYNC");
    check_vision_policy();
    check_vision_turns();
    const auto dir = write_fixture();
    const NcVisionConfig c = NcVisionConfig::from_dir(dir.string());
    check(c.head_dim() == 128 && c.pad_patch_k() == 608 && c.token_px() == 28, "config geometry");
    check(c.text_dim == 3072 && c.pre_mm_projector_norm && c.gelu_tanh, "config flags");
    check(c.max_patches() == 110 * 110, "max patches");

    {
        const auto hf = dir / "hf";
        std::filesystem::create_directories(hf);
        const std::string config = R"({"model_type":"nemochonk","quantization_config":{"quant_method":"exl3","codebook":"mul1"},
            "image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,
            "text_config":{"hidden_size":3072},"projector_hidden_act":"gelu_pytorch_tanh",
            "add_pre_mm_projector_layer_norm":true,"spatial_merge_size":2,
            "vision_config":{"model_type":"nemochonk_vision","hidden_act":"silu","rms_norm_eps":1e-5,"head_dim":128,"patch_size":14,
            "image_size":1540,"rope_theta":10000,"num_channels":3,
            "num_attention_heads":16,"hidden_size":2048,"num_hidden_layers":30,"intermediate_size":6144}})";
        std::ofstream(hf / "config.json") << config;
        const auto v = NcVisionConfig::from_dir(hf.string());
        check(v.exl3 && !c.exl3 && v.max_patches() == c.max_patches(), "HF EXL3 vision geometry");
        check_exl3_tower(hf, v);
        auto bad_width = config;
        bad_width.replace(bad_width.find("2048", bad_width.find("vision_config")), 4, "1024");
        std::ofstream(hf / "config.json") << bad_width;
        check(throws([&] { (void)NcVisionConfig::from_dir(hf.string()); }), "reject wrong vision_config.hidden_size");
        for (const auto& field : {"exl3", "mul1", "gelu_pytorch_tanh", "3072", "128", "silu", "1e-5",
                                  "image_token_id", "num_channels", "image_size", "rope_theta", "hidden_size"}) {
            auto bad = config;
            bad.replace(bad.find(field), std::strlen(field), "0");
            std::ofstream(hf / "config.json") << bad;
            check(throws([&] { (void)NcVisionConfig::from_dir(hf.string()); }), "reject incompatible HF vision");
        }
        for (const auto& bad : {"null", "[]", "false", R"({"hidden_size":3072.5})"}) {
            auto text = config;
            const std::string object = R"({"hidden_size":3072})";
            text.replace(text.find(object), object.size(), bad);
            std::ofstream(hf / "config.json") << text;
            check(throws([&] { (void)NcVisionConfig::from_dir(hf.string()); }), "reject invalid HF text config");
        }
        std::ofstream(hf / "config.json") << config;
        std::filesystem::copy_file(dir / "params.json", hf / "params.json");
        check(!NcVisionConfig::from_dir(hf.string()).exl3, "native params take precedence");
        check(!NemoChonkVisionEncoder::has_vision_weights(hf.string()), "native params ignore HF patch key");
        std::ofstream(hf / "consolidated.safetensors.index.json")
            << R"({"weight_map":{"vision_encoder.patch_conv.weight":"native.safetensors"}})";
        check(NemoChonkVisionEncoder::has_vision_weights(hf.string()), "native params select consolidated index");
        auto params = NemoChonkConfig::read_text((hf / "params.json").string());
        params.insert(1, R"("quantization_config":{"quant_method":"exl3","vision_bits":6},)");
        std::ofstream(hf / "params.json") << params;
        const auto mixed = NcVisionConfig::from_dir(hf.string());
        check(mixed.exl3 && mixed.consolidated_exl3 && mixed.text_dim == 3072, "native EXL3 uses vision_encoder");
        check(NemoChonkVisionEncoder::has_vision_weights(hf.string()), "native EXL3 uses consolidated index");
    }

    // mistral-common _image_to_num_tokens: (w - 1) // 28 + 1, downscale by max(w, h) / 1540 with Python round().
    check(ncv::image_token_grid(100, 75, c) == std::make_pair(4, 3), "grid 100x75");
    check(ncv::image_token_grid(28, 28, c) == std::make_pair(1, 1), "grid 28x28");
    check(ncv::image_token_grid(29, 1, c) == std::make_pair(2, 1), "grid 29x1");
    check(ncv::image_token_grid(1540, 1540, c) == std::make_pair(55, 55), "grid max");
    check(ncv::image_token_grid(3080, 1000, c) == std::make_pair(55, 18), "grid downscale (500 -> 18 rows)");
    check(ncv::image_token_grid(4000, 10, c) == std::make_pair(55, 1), "grid extreme aspect keeps >= 1 px");

    // Token layout: ([IMG] x cols + [IMG_BREAK]) x rows, last [IMG_BREAK] -> [IMG_END].
    const auto t = ncv::image_tokens(3, 2, c);
    const std::vector<int32_t> want_t = {10, 10, 10, 12, 10, 10, 10, 13};
    check(t == want_t, "image token layout");

    // Tekken chat rendering of an image part keeps request order inside [INST].
    {
        Tokenizer tok;
        check(tok.load(dir.string()), "load tekken fixture");
        ChatMessage m;
        m.role = "user";
        m.content = "AB";
        m.parts.push_back({ChatContentPart::Kind::Text, "A", 0});
        m.parts.push_back({ChatContentPart::Kind::Image, "", 6, 3});
        m.parts.push_back({ChatContentPart::Kind::Text, "B", 0});
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = true;
        const auto ids = tok.encode_chat("nemochonk", {m}, opt);
        // <s> [INST] 'A' [IMG]x3 [IMG_BREAK] [IMG]x3 [IMG_END] 'B' [/INST]
        const std::vector<int32_t> want = {1, 3, 1000 + 'A', 10, 10, 10, 12, 10, 10, 10, 13, 1000 + 'B', 4};
        check(ids == want, "nemochonk image chat render");
        if (ids != want) {
            for (int32_t i : ids) std::fprintf(stderr, "%d ", i);
            std::fprintf(stderr, "\n");
        }
        // A malformed grid fails closed.
        ChatMessage bad = m;
        bad.parts[1].image_cols = 4; // 6 % 4 != 0
        check(throws([&] { tok.encode_chat("nemochonk", {bad}, opt); }), "bad image grid throws");
        // Images in a system message are refused.
        ChatMessage sys = m;
        sys.role = "system";
        check(throws([&] { tok.encode_chat("nemochonk", {sys, m}, opt); }), "system image throws");
    }

    // Alignment pairs images with layouts in order and fails closed on any mismatch.
    {
        std::vector<int> prompt = {1, 3, 77};
        auto a = ncv::image_tokens(2, 2, c);
        auto b = ncv::image_tokens(1, 1, c);
        prompt.insert(prompt.end(), a.begin(), a.end());
        prompt.push_back(78);
        prompt.insert(prompt.end(), b.begin(), b.end());
        prompt.push_back(4);
        const auto rows = ncv::align_image_rows(prompt, {{2, 2}, {1, 1}}, c);
        check(rows.size() == 3, "aligned row count");
        check(rows[0].pos == 3 && rows[0].count == 2 && rows[0].image == 0 && rows[0].row == 0, "row 0");
        check(rows[1].pos == 6 && rows[1].row == 1, "row 1 skips [IMG_BREAK]");
        check(rows[2].pos == 10 && rows[2].count == 1 && rows[2].image == 1, "image 1 row");
        check(throws([&] { ncv::align_image_rows(prompt, {{2, 2}}, c); }), "leftover [IMG] throws");
        check(throws([&] { ncv::align_image_rows(prompt, {{2, 2}, {1, 1}, {1, 1}}, c); }), "missing layout throws");
        check(throws([&] { ncv::align_image_rows(prompt, {{1, 4}, {1, 1}}, c); }), "wrong grid throws");

        // Cache keys: same image -> same key; different image -> different key; text positions untouched.
        const auto k1 = ncv::cache_key_prompt(prompt, rows, {-111, -222});
        const auto k2 = ncv::cache_key_prompt(prompt, rows, {-111, -222});
        const auto k3 = ncv::cache_key_prompt(prompt, rows, {-111, -333});
        check(throws([&] { (void)ncv::cache_key_prompt(prompt, rows, {10, -222}); }),
              "image prefix ID cannot overlap text vocabulary");
        check(k1 == k2, "cache key deterministic");
        check(k1 != k3, "cache key depends on image identity");
        check(std::equal(k1.begin(), k1.begin() + 10, k3.begin()), "first image prefix shared");
        check(k1[0] == 1 && k1[2] == 77 && k1[5] == 12 && k1[9] == 78, "text and break ids preserved");
        bool neg = true;
        for (const auto& r : rows)
            for (int k = 0; k < r.count; ++k) neg = neg && k1[(size_t)r.pos + k] < 0;
        check(neg, "image positions get negative ids");
    }

    // Pixtral 2D RoPE: first 32 angles use row * f[0::2], last 32 use col * f[1::2].
    {
        std::vector<float> cs, sn;
        ncv::rope_tables(2, 3, 128, 10000.0, cs, sn);
        check(cs.size() == 6 * 64, "rope table size");
        const size_t p = (size_t)1 * 3 + 2; // row 1, col 2
        const double f0 = 1.0, f1 = std::pow(10000.0, -2.0 / 128.0), f2 = std::pow(10000.0, -4.0 / 128.0);
        check(std::fabs(cs[p * 64 + 0] - std::cos(1.0 * f0)) < 1e-6, "rope row angle 0");
        check(std::fabs(sn[p * 64 + 1] - std::sin(1.0 * f2)) < 1e-6, "rope row angle 1");
        check(std::fabs(cs[p * 64 + 32] - std::cos(2.0 * f1)) < 1e-6, "rope col angle 0");
        check(std::fabs(sn[0] - 0.0) < 1e-7, "rope origin");
    }

    // OpenCV INTER_CUBIC: constant images stay constant; 2x upsample of a ramp matches cv2.resize.
    {
        std::vector<float> src(4 * 3 * 3, 7.0f), dst;
        ncv::resize_cubic_hwc3(src.data(), 4, 3, 9, 5, dst);
        bool flat = true;
        for (float v : dst) flat = flat && std::fabs(v - 7.0f) < 1e-4f;
        check(flat, "cubic resize preserves constants");
        std::vector<float> ramp(4 * 1 * 3);
        for (int x = 0; x < 4; ++x)
            for (int ch = 0; ch < 3; ++ch) ramp[x * 3 + ch] = (float)(x * 10);
        ncv::resize_cubic_hwc3(ramp.data(), 4, 1, 8, 1, dst);
        // cv2.resize(np.array([[0,10,20,30]],np.float32),(8,1),interpolation=cv2.INTER_CUBIC)
        const float want[8] = {-1.0546875f, 1.9140625f, 6.6796875f, 12.96875f, 17.03125f, 23.3203125f, 28.0859375f, 31.0546875f};
        bool ok = true;
        for (int x = 0; x < 8; ++x) ok = ok && std::fabs(dst[(size_t)x * 3] - want[x]) < 1e-4f;
        check(ok, "cubic resize matches cv2 on a ramp");
        if (!ok) {
            for (int x = 0; x < 8; ++x) std::fprintf(stderr, "%f ", dst[(size_t)x * 3]);
            std::fprintf(stderr, "\n");
        }
    }

    // RGBA over white (PIL paste) and patchify (k = c * 196 + ky * 14 + kx, CLIP mean/std).
    {
        const uint8_t px[8] = {255, 0, 0, 255, 0, 0, 0, 0}; // opaque red, fully transparent black
        std::vector<float> rgb;
        ncv::rgba_over_white(px, 2, rgb);
        check(rgb[0] == 255 && rgb[1] == 0 && rgb[2] == 0, "opaque pixel kept");
        check(rgb[3] == 255 && rgb[4] == 255 && rgb[5] == 255, "transparent pixel -> white");

        std::vector<float> img(28 * 28 * 3, 255.0f);
        img[(size_t)(14 * 28 + 15) * 3 + 2] = 0.0f; // patch (1, 1), ky = 0, kx = 1, blue channel
        const auto pp = ncv::preprocess_rgb(img, 28, 28, c);
        check(pp.cols == 1 && pp.rows == 1 && pp.gh == 2 && pp.gw == 2, "preprocess grid");
        check(pp.patches_bf16.size() == 4 * 608, "patch buffer size");
        const float white_r = (1.0f - 0.48145466f) / 0.26862954f;
        const float black_b = (0.0f - 0.40821073f) / 0.27577711f;
        check(std::fabs(ncv::bf16_to_f32(pp.patches_bf16[0]) - white_r) < 0.02f, "white red normalized");
        check(std::fabs(ncv::bf16_to_f32(pp.patches_bf16[3 * 608 + 2 * 196 + 0 * 14 + 1]) - black_b) < 0.02f,
              "patch index layout");
        check(pp.patches_bf16[3 * 608 + 600] == 0, "K padding is zero");
    }

    std::filesystem::remove_all(dir);
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_vision_cpu: all checks passed\n");
    return 0;
}
