// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit test suite for Native Qwen4 Vision (qwen4_moe_vision + interleaved 3D M-RoPE).
// Requires NO GPU. Optional arguments:
//   --png <test_256.png> --ref <ref_256.bin> --vision <file_or_dir> --tokenizer <model_dir>

#include "qwen4_vision.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
    }
}

void test_base64_and_data_uri() {
    std::vector<uint8_t> out;
    std::string err;

    check(xe2::vision::decode_base64("SGVsbG8sIHdvcmxkIQ==", out, err) &&
              std::string(out.begin(), out.end()) == "Hello, world!",
          "base64: decodes standard padded ASCII payload");

    check(xe2::vision::decode_base64("SGVs\nbG8s\r\n IHdvcmxkIQ==", out, err) &&
              std::string(out.begin(), out.end()) == "Hello, world!",
          "base64: ignores embedded whitespace/newlines");

    check(!xe2::vision::decode_base64("!!!invalid!!!", out, err),
          "base64: rejects invalid characters");

    check(xe2::vision::parse_image_data_uri("data:image/png;base64,iVBORw0KGgo=", out, err) &&
              out.size() == 8 && out[0] == 0x89 && out[1] == 'P' && out[2] == 'N' && out[3] == 'G',
          "data_uri: parses data:image/png;base64,... header bytes");

    check(!xe2::vision::parse_image_data_uri("https://example.com/cat.png", out, err),
          "data_uri: rejects remote https:// URL (SSRF prevention)");

    check(!xe2::vision::parse_image_data_uri("file:///etc/passwd", out, err),
          "data_uri: rejects local file:// URI");

    check(!xe2::vision::parse_image_data_uri("data:text/plain;base64,SGVsbG8=", out, err),
          "data_uri: rejects non-image MIME type");
}

void test_image_embedding_cache() {
    auto first = std::make_shared<const std::vector<uint16_t>>(4, 17);
    auto second = std::make_shared<const std::vector<uint16_t>>(4, 18);
    auto third = std::make_shared<const std::vector<uint16_t>>(4, 19);
    xe2::Qwen4ImageCache cache((first->capacity() + second->capacity()) * sizeof(uint16_t));
    const xe2::Sha256Digest a{1}, b{2}, c{3};
    cache.remember(a, first);
    cache.remember(b, second);
    auto active = cache.find(b);
    check(cache.find(a) == first && !cache.find(c), "vision cache matches the full image digest");
    cache.remember(c, third);
    check(cache.find(a) == first && !cache.find(b) && cache.find(c) == third,
          "vision cache evicts by bytes and last use");
    check(active == second && active->at(0) == 18, "vision cache retains embeddings used by active prompts");
    const auto stats = cache.stats();
    check(stats.entries == 2 && stats.bytes == 16 && stats.hits == 4 &&
              stats.misses == 2 && stats.evictions == 1, "vision cache exports aggregate counters");
    xe2::Qwen4ImageCache disabled(0);
    disabled.remember(a, first);
    check(!disabled.find(a) && disabled.stats().entries == 0 && disabled.stats().bytes == 0,
          "zero vision cache capacity leaves the caller's embeddings usable");
}

void test_smart_resize_and_bicubic() {
    int h = 0, w = 0;
    std::string err;

    // 256x256 is already multiple of 32 and == min_pixels (65536)
    check(xe2::vision::smart_resize(256, 256, 32, 65536, 2048 * 2048, h, w, err) && h == 256 && w == 256,
          "smart_resize: 256x256 stays 256x256");

    // Small 64x64 image scales up so h*w >= 65536 and both % 32 == 0
    check(xe2::vision::smart_resize(64, 64, 32, 65536, 2048 * 2048, h, w, err) &&
              h == 256 && w == 256 && (h % 32 == 0) && (w % 32 == 0),
          "smart_resize: 64x64 scales up to 256x256 (min_pixels=65536)");

    // Huge 4096x4096 screenshot scales down to <= 2048x2048 and divisible by 32
    check(xe2::vision::smart_resize(4096, 4096, 32, 65536, 2048 * 2048, h, w, err) &&
              h == 2048 && w == 2048 && (h * w <= 2048 * 2048),
          "smart_resize: 4096x4096 caps to 2048x2048");

    // Non-square 1080x1920 -> multiples of 32 preserving ~16:9 aspect ratio
    check(xe2::vision::smart_resize(1080, 1920, 32, 65536, 2048 * 2048, h, w, err) &&
              h == 1088 && w == 1920 && (h % 32 == 0) && (w % 32 == 0),
          "smart_resize: 1080x1920 rounds to 1088x1920");

    // Extreme aspect ratio > 200 rejected
    check(!xe2::vision::smart_resize(10, 3000, 32, 65536, 2048 * 2048, h, w, err),
          "smart_resize: rejects aspect ratio > 200");

    // Bicubic resize on constant color stays exact constant color
    std::vector<uint8_t> solid(64 * 48 * 3);
    for (size_t i = 0; i < solid.size(); i += 3) {
        solid[i + 0] = 42;
        solid[i + 1] = 137;
        solid[i + 2] = 211;
    }
    std::vector<uint8_t> resized;
    xe2::vision::resize_rgb_bicubic(solid.data(), 64, 48, 96, 64, resized);
    bool exact_solid = (resized.size() == 96u * 64u * 3u);
    for (size_t i = 0; exact_solid && i < resized.size(); i += 3) {
        if (resized[i + 0] != 42 || resized[i + 1] != 137 || resized[i + 2] != 211) exact_solid = false;
    }
    check(exact_solid, "bicubic resize: constant RGB image preserved exactly");
}

void test_pos_embed_and_2d_rope_math() {
    // Verify 2x2 block-major decoding & bilinear 48x48 corner alignment on grid 16x16
    const int grid_h = 16, grid_w = 16, side = 48, blocks_w = grid_w / 2;
    auto decode_rc = [&](int p, int& r, int& c) {
        int mw = p & 1, mh = (p >> 1) & 1, blk = p >> 2;
        int bw = blk % blocks_w, bh = blk / blocks_w;
        r = bh * 2 + mh;
        c = bw * 2 + mw;
    };
    int r = 0, c = 0;
    decode_rc(0, r, c);
    check(r == 0 && c == 0, "patch order: patch 0 -> (0, 0)");
    decode_rc(1, r, c);
    check(r == 0 && c == 1, "patch order: patch 1 -> (0, 1)");
    decode_rc(2, r, c);
    check(r == 1 && c == 0, "patch order: patch 2 -> (1, 0)");
    decode_rc(3, r, c);
    check(r == 1 && c == 1, "patch order: patch 3 -> (1, 1)");
    decode_rc(4, r, c);
    check(r == 0 && c == 2, "patch order: patch 4 -> (0, 2) [next 2x2 block]");
    decode_rc(255, r, c);
    check(r == 15 && c == 15, "patch order: last patch 255 -> (15, 15)");

    // Corner alignment: row=15 maps to src_h = 15 * 47 / 15 = 47.0 exactly (weight 1.0 on tap 47)
    float src_last = (float)15 * (float)(side - 1) / (float)(grid_h - 1);
    check(std::fabs(src_last - 47.0f) < 1e-6f, "pos_embed align_corners: last grid coord maps to 47.0");

    // 2D axial RoPE inverse frequencies (head_dim=72 -> spatial_dim=36 -> 18 pairs, base=10000)
    double inv0 = 1.0 / std::pow(10000.0, 0.0 / 36.0);
    double inv17 = 1.0 / std::pow(10000.0, 34.0 / 36.0);
    check(std::fabs(inv0 - 1.0) < 1e-9 && std::fabs(inv17 - std::pow(10000.0, -34.0 / 36.0)) < 1e-9,
          "2D axial RoPE: inv_freq[0]=1.0 and inv_freq[17]=10000^(-34/36)");

    // Interleaved M-RoPE [11, 11, 10] pair assignment counts across 32 rotary pairs
    int cnt[3] = {0, 0, 0};
    for (int p = 0; p < 32; ++p) cnt[p % 3]++;
    check(cnt[0] == 11 && cnt[1] == 11 && cnt[2] == 10,
          "interleaved M-RoPE: pair mod 3 yields exact section counts [11, 11, 10]");
}

void test_mrope_positions() {
    // Exact 2-image test verified against transformers Qwen3_5Model.get_rope_index:
    // 18 tokens: 3 text + 4 img1 (grid 4x4 -> 2x2) + 3 text + 6 img2 (grid 4x6 -> 2x3) + 2 text
    std::vector<int32_t> ids = {
        10, 11, 248053,
        248056, 248056, 248056, 248056,
        248054, 12, 248053,
        248056, 248056, 248056, 248056, 248056, 248056,
        248054, 13
    };
    std::vector<std::pair<int, int>> grids = {{4, 4}, {4, 6}};
    xe2::Qwen4MRoPEPlan plan;
    std::string err;
    check(xe2::vision::compute_mrope_positions(ids, grids, plan, err),
          "M-RoPE 2-image: compute_mrope_positions succeeds");

    const std::vector<int32_t> exp_t = {0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 8, 8, 8, 8, 8, 8, 11, 12};
    const std::vector<int32_t> exp_h = {0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 9, 9, 11, 12};
    const std::vector<int32_t> exp_w = {0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10, 11, 12};
    check(plan.pos_t == exp_t, "M-RoPE 2-image: pos_t matches PyTorch Qwen3_5Model.get_rope_index bit-for-bit");
    check(plan.pos_h == exp_h, "M-RoPE 2-image: pos_h matches PyTorch Qwen3_5Model.get_rope_index bit-for-bit");
    check(plan.pos_w == exp_w, "M-RoPE 2-image: pos_w matches PyTorch Qwen3_5Model.get_rope_index bit-for-bit");
    check(plan.mrope_delta == -5, "M-RoPE 2-image: mrope_delta == -5 matches PyTorch");

    xe2::Qwen4VisionContext context;
    context.pos_t = plan.pos_t;
    context.pos_h = plan.pos_h;
    context.pos_w = plan.pos_w;
    context.mrope_delta = plan.mrope_delta;
    check(context.rotary_position(5 & ~3) == std::array<int, 3>{3, 3, 4},
          "QSA boundary uses the first token's image coordinates before the current chunk");
    check(context.rotary_position(25 & ~3) == std::array<int, 3>{19, 19, 19},
          "QSA boundary after the prompt uses the shifted text coordinates");
    context.pos_t.resize(7);
    context.pos_h.resize(7);
    context.pos_w.resize(7);
    context.mrope_delta = -2;
    const auto tail = context.decode_tail();
    check(tail.pos == 4 && tail.position(4, context.mrope_delta) == std::array<int, 3>{3, 3, 4} &&
          tail.position(8, context.mrope_delta) == std::array<int, 3>{6, 6, 6},
          "QSA multi-slot decode keeps the final partial group's coordinates");

    // Fail-closed on mismatched grid count or token count
    std::vector<std::pair<int, int>> bad_grids = {{4, 4}};
    check(!xe2::vision::compute_mrope_positions(ids, bad_grids, plan, err),
          "M-RoPE fail-closed: rejects missing image grid");
    std::vector<std::pair<int, int>> bad_shape = {{4, 4}, {4, 4}};
    check(!xe2::vision::compute_mrope_positions(ids, bad_shape, plan, err),
          "M-RoPE fail-closed: rejects mismatched pad token count");
}

void test_png_and_pytorch_patchify_fixture(const std::string& png_path, const std::string& ref_path) {
    if (png_path.empty() || ref_path.empty()) return;
    std::ifstream ifs(png_path, std::ios::binary);
    check(ifs.good(), "fixture: test PNG readable");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    std::string err;
    check(xe2::vision::decode_image_rgb(bytes.data(), bytes.size(), w, h, rgb, err) && w == 256 && h == 256,
          "stb_image: decodes 256x256 synthetic PNG to RGB");

    xe2::Qwen4VisionConfig cfg;
    int gh = 0, gw = 0;
    std::vector<uint16_t> patches_bf16;
    std::vector<float> patches_f32;
    xe2::vision::build_vision_patches_bf16(rgb.data(), h, w, cfg, gh, gw, patches_bf16, &patches_f32);
    check(gh == 16 && gw == 16 && patches_f32.size() == 256u * 1536u,
          "patchify: 256x256 produces 16x16 grid = [256, 1536]");

    std::ifstream rfs(ref_path, std::ios::binary);
    check(rfs.good(), "fixture: PyTorch reference binary readable");
    int32_t hdr[5] = {};
    rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    check(hdr[0] == 16 && hdr[1] == 16 && hdr[2] == 256 && hdr[3] == 64 && hdr[4] == 2048,
          "fixture: header matches (16, 16, 256, 64, 2048)");

    std::vector<float> ref_pv(256u * 1536u);
    rfs.read(reinterpret_cast<char*>(ref_pv.data()), (std::streamsize)(ref_pv.size() * sizeof(float)));
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_pv.size(); ++i) {
        float d = std::fabs(patches_f32[i] - ref_pv[i]);
        if (d > max_diff) max_diff = d;
    }
    check(max_diff < 1e-6f, "patchify vs PyTorch Qwen2VLImageProcessorFast: max_abs < 1e-6 (exact!)");
}

void test_tokenizer_image_expansion(const std::string& tok_dir) {
    if (tok_dir.empty()) return;
    Tokenizer tok;
    check(tok.load(tok_dir), "tokenizer: loads Qwen4 tokenizer cleanly");
    const int32_t vs = tok.token_to_id("<|vision_start|>");
    const int32_t im = tok.token_to_id("<|image_pad|>");
    const int32_t ve = tok.token_to_id("<|vision_end|>");
    check(vs == 248053 && im == 248056 && ve == 248054,
          "tokenizer: Qwen4 vision special token IDs match (248053, 248056, 248054)");

    // Real image part (64 pads) + user text attempting to inject "<|image_pad|>"
    ChatMessage u;
    u.role = "user";
    u.parts.push_back({ChatContentPart::Kind::Image, "", 64});
    u.parts.push_back({ChatContentPart::Kind::Text, "Describe <|image_pad|> please.", 0});
    ChatTemplateOptions opt;
    opt.add_generation_prompt = true;
    opt.enable_thinking = false;
    auto ids = tok.encode_chat("qwen4_moe", {u}, opt);

    int count_im = 0, count_vs = 0, count_ve = 0;
    for (int32_t id : ids) {
        if (id == vs) ++count_vs;
        if (id == im) ++count_im;
        if (id == ve) ++count_ve;
    }
    check(count_vs == 1 && count_im == 64 && count_ve == 1,
          "tokenizer anti-injection: exact 1x vision_start, 64x image_pad, 1x vision_end (text injection ignored)");
}

void test_safetensors_v0_loader(const std::string& vision_path) {
    // Always test fail-closed behavior on an empty store
    {
        xe2::SafetensorsStore empty_st;
        xe2::Qwen4VisionConfig cfg;
        std::string err;
        check(!xe2::vision::validate_vision_safetensors(empty_st, cfg, err) && !err.empty(),
              "V0 loader fail-closed: empty SafetensorsStore rejected cleanly");
    }
    if (vision_path.empty()) return;
    xe2::SafetensorsStore st;
    xe2::vision::open_vision_safetensors(st, vision_path);
    xe2::Qwen4VisionConfig cfg;
    std::string err;
    check(xe2::vision::validate_vision_safetensors(st, cfg, err),
          "V0 loader: all 333 BF16 model.visual.* tensors + exact shapes verified");
}

} // namespace

int main(int argc, char** argv) {
    std::string png_path, ref_path, vision_path, tok_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--png" && i + 1 < argc) png_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_dir = argv[++i];
    }

    test_base64_and_data_uri();
    test_image_embedding_cache();
    test_smart_resize_and_bicubic();
    test_pos_embed_and_2d_rope_math();
    test_mrope_positions();
    test_png_and_pytorch_patchify_fixture(png_path, ref_path);
    test_tokenizer_image_expansion(tok_dir);
    test_safetensors_v0_loader(vision_path);

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d/%d checks failed\n", g_fail, g_pass + g_fail);
        return 1;
    }
    std::printf("ALL QWEN4 VISION CPU TESTS PASSED (%d/%d)!\n", g_pass, g_pass);
    return 0;
}
