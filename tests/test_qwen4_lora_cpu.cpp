// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for runtime PEFT LoRA loading and exact FP32 application math.
// No GPU and no Level Zero: compile src/safetensors.cpp with XE_SAFETENSORS_CPU_ONLY.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -DXE_SAFETENSORS_CPU_ONLY -Isrc -o /tmp/test_qwen4_lora_cpu tests/test_qwen4_lora_cpu.cpp src/safetensors.cpp
//   /tmp/test_qwen4_lora_cpu
#include "../src/qwen4_lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try { f(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
    return false;
}

struct TensorSpec {
    std::vector<int64_t> shape;
    float base = 0.0f;
    float step = 0.0f;
    std::string dtype = "F32"; // F32, BF16 (values rounded to BF16), or F64 (unsupported by the loader)
};

static void write_u64(std::ofstream& o, uint64_t v) {
    o.write(reinterpret_cast<const char*>(&v), 8);
}

static void write_adapter(const std::string& dir,
                          const std::vector<std::pair<std::string, TensorSpec>>& tensors,
                          int r = 8, double alpha = 16.0,
                          const std::string& target_modules_json = R"(["q_proj","v_proj"])",
                          const std::string& peft_type = "LORA") {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir + "/adapter_config.json");
        cfg << "{\"peft_type\":\"" << peft_type << "\",\"r\":" << r
            << ",\"lora_alpha\":" << alpha << ",\"target_modules\":" << target_modules_json << "}\n";
    }

    std::string hdr = "{";
    uint64_t off = 0;
    std::vector<uint8_t> data;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, ts] = tensors[i];
        size_t numel = 1;
        for (int64_t d : ts.shape) numel *= (size_t)d;
        const size_t esz = ts.dtype == "F32" ? 4 : (ts.dtype == "BF16" ? 2 : 8);
        const uint64_t bytes = (uint64_t)numel * esz;
        if (i) hdr.push_back(',');
        hdr += "\"" + name + "\":{\"dtype\":\"" + ts.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts.shape.size(); ++j) {
            if (j) hdr.push_back(',');
            hdr += std::to_string(ts.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        const size_t old = data.size();
        data.resize(old + (size_t)bytes);
        for (size_t j = 0; j < numel; ++j) {
            const float v = ts.base + ts.step * (float)j;
            if (ts.dtype == "F32") {
                std::memcpy(data.data() + old + 4 * j, &v, 4);
            } else if (ts.dtype == "BF16") {
                const uint16_t b = qwen4_lora_f32_to_bf16(v);
                std::memcpy(data.data() + old + 2 * j, &b, 2);
            } else {
                const double d = v;
                std::memcpy(data.data() + old + 8 * j, &d, 8);
            }
        }
        off += bytes;
    }
    hdr += "}";
    std::ofstream st(dir + "/adapter_model.safetensors", std::ios::binary);
    write_u64(st, (uint64_t)hdr.size());
    st.write(hdr.data(), (std::streamsize)hdr.size());
    st.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
}

static Qwen4LoraModelSpec spec40() {
    Qwen4LoraModelSpec s;
    s.is_linear.assign(40, false);
    s.is_linear[0] = true;   // layer 0 is the GDN probe; layer 3 is full-attention QSA
    return s;
}

static std::string key_at(int layer, const std::string& section, const std::string& proj, const std::string& ab,
                          const std::string& pfx = "base_model.model.model.language_model.layers.") {
    return pfx + std::to_string(layer) + "." + section + "." + proj + ".lora_" + ab + ".weight";
}

static std::string key39(const std::string& proj, const std::string& ab,
                         const std::string& pfx = "base_model.model.model.layers.") {
    return key_at(39, "self_attn", proj, ab, pfx);
}

static const char* kWolfTargetRegexJson =
    R"JSON("model\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)|mlp\\.shared_expert\\.(gate_proj|up_proj|down_proj))")JSON";

static void add_pair(std::vector<std::pair<std::string, TensorSpec>>& ts,
                     int layer, const std::string& section, const std::string& proj,
                     int64_t out_dim, int64_t in_dim, float base) {
    ts.push_back({key_at(layer, section, proj, "A"), {{16, in_dim}, base, 0.00001f}});
    ts.push_back({key_at(layer, section, proj, "B"), {{out_dim, 16}, -base, 0.00002f}});
}

static std::string make_valid_wolf_adapter(const std::string& tag) {
    const std::string dir = "/tmp/xe_q4_lora_test_" + tag + "_" + std::to_string((long long)getpid());
    std::vector<std::pair<std::string, TensorSpec>> ts;
    add_pair(ts, 0, "linear_attn", "in_proj_qkv", 8192, 2048, 0.001f);
    add_pair(ts, 0, "linear_attn", "in_proj_z", 4096, 2048, 0.002f);
    add_pair(ts, 0, "linear_attn", "out_proj", 2048, 4096, 0.003f);
    add_pair(ts, 3, "self_attn", "q_proj", 8192, 2048, 0.004f);
    add_pair(ts, 3, "self_attn", "k_proj", 512, 2048, 0.005f);
    add_pair(ts, 3, "self_attn", "v_proj", 512, 2048, 0.006f);
    add_pair(ts, 3, "self_attn", "o_proj", 2048, 4096, 0.007f);
    add_pair(ts, 0, "mlp.shared_expert", "gate_proj", 512, 2048, 0.008f);
    add_pair(ts, 0, "mlp.shared_expert", "up_proj", 512, 2048, 0.009f);
    add_pair(ts, 0, "mlp.shared_expert", "down_proj", 2048, 512, 0.010f);
    write_adapter(dir, ts, 16, 32.0, kWolfTargetRegexJson);
    return dir;
}

static std::string make_valid_atomicchat_adapter(const std::string& tag) {
    const std::string dir = "/tmp/xe_q4_lora_test_" + tag + "_" + std::to_string((long long)getpid());
    write_adapter(dir, {
        {key39("q_proj", "A"), {{8, 2048}, 0.001f, 0.00001f}},
        {key39("q_proj", "B"), {{8192, 8}, -0.002f, 0.00002f}},
        {key39("v_proj", "A"), {{8, 2048}, 0.003f, -0.00001f}},
        {key39("v_proj", "B"), {{512, 8}, -0.004f, 0.00003f}},
    }, 8, 16.0, R"JSON(".*layers\.39\.self_attn\.(q_proj|v_proj)$")JSON");
    return dir;
}

static bool has_module(const Qwen4LoraAdapter& ad, int layer, Qwen4LoraModule m, int in_dim, int out_dim) {
    for (const auto& p : ad.projections) {
        if (p.layer == layer && p.module == m && p.in_dim == in_dim && p.out_dim == out_dim && p.rank == ad.rank) return true;
    }
    return false;
}

static void test_valid_loading() {
    const std::string dir = make_valid_atomicchat_adapter("valid");
    const auto ad = load_qwen4_lora_adapter(dir, spec40());
    CHECK(ad.rank == 8);
    CHECK(ad.lora_alpha == 16.0);
    CHECK(ad.scale == 2.0f);
    CHECK(ad.projections.size() == 2);
    CHECK(ad.param_count() == 102400);
    CHECK(has_module(ad, 39, Qwen4LoraModule::QProj, 2048, 8192));
    CHECK(has_module(ad, 39, Qwen4LoraModule::VProj, 2048, 512));
    std::filesystem::remove_all(dir);

    // The three settled PEFT key prefixes all load.
    const char* prefixes[] = {
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
        "model.language_model.layers.",
    };
    for (int pi = 0; pi < 3; ++pi) {
        const std::string d = "/tmp/xe_q4_lora_test_pfx" + std::to_string(pi) + "_" + std::to_string((long long)getpid());
        write_adapter(d, {
            {key39("q_proj", "A", prefixes[pi]), {{8, 2048}, 0.0f, 0.0f}},
            {key39("q_proj", "B", prefixes[pi]), {{8192, 8}, 0.0f, 0.0f}},
        }, 8, 16.0, R"(["q_proj"])");
        const auto one = load_qwen4_lora_adapter(d, spec40());
        CHECK(one.projections.size() == 1 && one.projections[0].layer == 39 && one.projections[0].module == Qwen4LoraModule::QProj);
        std::filesystem::remove_all(d);
    }
}

static void test_wolf_all10_loading() {
    const std::string dir = make_valid_wolf_adapter("wolf");
    const auto ad = load_qwen4_lora_adapter(dir, spec40());
    CHECK(ad.rank == 16);
    CHECK(ad.lora_alpha == 32.0);
    CHECK(ad.scale == 2.0f);
    CHECK(ad.projections.size() == 10);
    CHECK(has_module(ad, 0, Qwen4LoraModule::InProjQKV, 2048, 8192));
    CHECK(has_module(ad, 0, Qwen4LoraModule::InProjZ, 2048, 4096));
    CHECK(has_module(ad, 0, Qwen4LoraModule::GDNOutProj, 4096, 2048));
    CHECK(has_module(ad, 3, Qwen4LoraModule::QProj, 2048, 8192));
    CHECK(has_module(ad, 3, Qwen4LoraModule::KProj, 2048, 512));
    CHECK(has_module(ad, 3, Qwen4LoraModule::VProj, 2048, 512));
    CHECK(has_module(ad, 3, Qwen4LoraModule::OProj, 4096, 2048));
    CHECK(has_module(ad, 0, Qwen4LoraModule::SharedGateProj, 2048, 512));
    CHECK(has_module(ad, 0, Qwen4LoraModule::SharedUpProj, 2048, 512));
    CHECK(has_module(ad, 0, Qwen4LoraModule::SharedDownProj, 512, 2048));
    for (const auto& p : ad.projections) {
        CHECK(p.a.size() == (size_t)p.rank * p.in_dim);
        CHECK(p.b.size() == (size_t)p.out_dim * p.rank);
    }
    std::filesystem::remove_all(dir);
}

static void test_scale_and_config_errors() {
    const std::string dir = make_valid_atomicchat_adapter("scale");
    const auto half = load_qwen4_lora_adapter(dir, spec40(), 0.5f);
    CHECK(half.scale == 1.0f);   // (16 / 8) * 0.5
    const auto neg = load_qwen4_lora_adapter(dir, spec40(), -1.0f);  // negative user scale is legal (sign flip)
    CHECK(neg.scale == -2.0f);
    CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec40(), std::nanf("")); }, "lora-scale"));
    CHECK(throws_with([&] { (void)load_qwen4_lora_adapter("/tmp/xe_q4_lora_no_such_dir", spec40()); }, "adapter_config"));
    std::filesystem::remove_all(dir);

    const std::string d2 = "/tmp/xe_q4_lora_test_peft_" + std::to_string((long long)getpid());
    write_adapter(d2, {
        {key39("q_proj", "A"), {{8, 2048}}},
        {key39("q_proj", "B"), {{8192, 8}}},
    }, 8, 16.0, R"(["q_proj"])", "IA3");
    CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(d2, spec40()); }, "peft_type"));
    std::filesystem::remove_all(d2);
    // Out-of-range integer JSON fails closed instead of casting a huge double to int64 (undefined behavior).
    {
        const JsonVal huge = JsonParser::parse(R"({"r":1e300})");
        CHECK(throws_with([&] { (void)detail::json_required_int(huge, "r"); }, "must be an integer"));
        const JsonVal huge_int = JsonParser::parse(R"({"r":9223372036854775808})");
        CHECK(throws_with([&] { (void)detail::json_required_int(huge_int, "r"); }, "must be an integer"));
        const JsonVal ok = JsonParser::parse(R"({"r":8})");
        CHECK(detail::json_required_int(ok, "r") == 8);
    }
}

static void test_fail_closed() {
    auto expect_bad = [&](const char* tag,
                          const std::vector<std::pair<std::string, TensorSpec>>& tensors,
                          int r, const char* needle, const std::string& targets = kWolfTargetRegexJson) {
        const std::string dir = "/tmp/xe_q4_lora_test_bad_" + std::string(tag) + "_" + std::to_string((long long)getpid());
        write_adapter(dir, tensors, r, 16.0, targets);
        CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec40()); }, needle));
        std::filesystem::remove_all(dir);
    };

    expect_bad("routed", {{"base_model.model.model.language_model.layers.39.mlp.experts.0.gate_proj.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("lmhead", {{"base_model.model.model.language_model.lm_head.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("embed", {{"base_model.model.model.language_model.embed_tokens.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("mlp", {{"base_model.model.model.language_model.layers.39.mlp.gate_proj.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("missingb", {{key39("q_proj", "A"), {{8, 2048}}}}, 8, "incomplete");
    expect_bad("shapea", {
        {key39("q_proj", "A"), {{8, 2047}}},
        {key39("q_proj", "B"), {{8192, 8}}},
    }, 8, "A shape mismatch");
    expect_bad("shapeb", {
        {key39("q_proj", "A"), {{8, 2048}}},
        {key39("q_proj", "B"), {{4096, 8}}},
    }, 8, "B shape mismatch");
    expect_bad("gdn_qsa", {
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", {{8, 2048}}},
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight", {{8192, 8}}},
    }, 8, "GDN linear-attention");
    expect_bad("qsa_gdn", {
        {"base_model.model.model.language_model.layers.3.linear_attn.in_proj_z.lora_A.weight", {{8, 2048}}},
        {"base_model.model.model.language_model.layers.3.linear_attn.in_proj_z.lora_B.weight", {{4096, 8}}},
    }, 8, "full-attention QSA");
    expect_bad("badtargetcfg", {
        {key39("q_proj", "A"), {{8, 2048}}},
        {key39("q_proj", "B"), {{8192, 8}}},
    }, 8, "unsupported LoRA target module", R"(["q_proj","mlp.experts"])");
    expect_bad("notlisted", {
        {key39("v_proj", "A"), {{8, 2048}}},
        {key39("v_proj", "B"), {{512, 8}}},
    }, 8, "not listed", R"(["q_proj"])");

    for (int bad_r : {0, 129}) {
        const std::string dir = "/tmp/xe_q4_lora_test_r" + std::to_string(bad_r) + "_" + std::to_string((long long)getpid());
        write_adapter(dir, {}, bad_r);
        CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec40()); }, "rank r must be in 1..128"));
        std::filesystem::remove_all(dir);
    }
}

static void test_v017_moe_out_gdn_ab_rank128_and_scale_zero() {
    // 1. Load mlp.moe_out, linear_attn.in_proj_a, linear_attn.in_proj_b across all prefixes + regex.
    const std::string dir = "/tmp/xe_q4_lora_test_v017_" + std::to_string((long long)getpid());
    write_adapter(dir, {
        {key_at(0, "linear_attn", "in_proj_a", "A"), {{8, 2048}, 0.001f, 0.00001f}},
        {key_at(0, "linear_attn", "in_proj_a", "B"), {{32, 8}, -0.002f, 0.00002f}},
        {key_at(0, "linear_attn", "in_proj_b", "A"), {{8, 2048}, 0.003f, -0.00001f}},
        {key_at(0, "linear_attn", "in_proj_b", "B"), {{32, 8}, -0.004f, 0.00003f}},
        {key_at(0, "mlp", "moe_out", "A", "model.language_model.layers."), {{8, 2048}, 0.005f, 0.00001f}},
        {key_at(0, "mlp", "moe_out", "B", "model.language_model.layers."), {{2048, 8}, -0.006f, 0.00001f}},
        {key_at(3, "mlp", "moe_out", "A", "base_model.model.model.layers."), {{8, 2048}, 0.002f, 0.0f}},
        {key_at(3, "mlp", "moe_out", "B", "base_model.model.model.layers."), {{2048, 8}, -0.003f, 0.0f}},
    }, 8, 16.0, R"(["in_proj_a","in_proj_b","moe_out"])");
    const auto ad = load_qwen4_lora_adapter(dir, spec40());
    CHECK(ad.projections.size() == 4);
    CHECK(has_module(ad, 0, Qwen4LoraModule::InProjA, 2048, 32));
    CHECK(has_module(ad, 0, Qwen4LoraModule::InProjB, 2048, 32));
    CHECK(has_module(ad, 0, Qwen4LoraModule::MoeOut, 2048, 2048));
    CHECK(has_module(ad, 3, Qwen4LoraModule::MoeOut, 2048, 2048));

    // --lora-scale 0 yields exact zero effective scale.
    const auto ad0 = load_qwen4_lora_adapter(dir, spec40(), 0.0f);
    CHECK(ad0.scale == 0.0f);
    std::filesystem::remove_all(dir);

    // Regex target matching in_proj_a/b and moe_out (and not forbidden routed experts).
    const std::string dreg = "/tmp/xe_q4_lora_test_v017_reg_" + std::to_string((long long)getpid());
    write_adapter(dreg, {
        {key_at(0, "mlp", "moe_out", "A"), {{4, 2048}, 0.01f, 0.0f}},
        {key_at(0, "mlp", "moe_out", "B"), {{2048, 4}, -0.01f, 0.0f}},
        {key_at(0, "linear_attn", "in_proj_a", "A"), {{4, 2048}, 0.01f, 0.0f}},
        {key_at(0, "linear_attn", "in_proj_a", "B"), {{32, 4}, -0.01f, 0.0f}},
    }, 4, 8.0, R"JSON("model\\.language_model\\.layers\\.\\d+\\.(linear_attn\\.in_proj_[ab]|mlp\\.moe_out)$")JSON");
    const auto adreg = load_qwen4_lora_adapter(dreg, spec40());
    CHECK(adreg.projections.size() == 2);
    std::filesystem::remove_all(dreg);

    // Fail-closed: in_proj_a/in_proj_b rejected on QSA layer 3; wrong moe_out shape rejected.
    const std::string dbad = "/tmp/xe_q4_lora_test_v017_bad_" + std::to_string((long long)getpid());
    write_adapter(dbad, {
        {key_at(3, "linear_attn", "in_proj_a", "A"), {{4, 2048}}},
        {key_at(3, "linear_attn", "in_proj_a", "B"), {{32, 4}}},
    }, 4, 8.0, R"(["in_proj_a"])");
    CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dbad, spec40()); }, "full-attention QSA"));
    std::filesystem::remove_all(dbad);

    const std::string dbad2 = "/tmp/xe_q4_lora_test_v017_bad2_" + std::to_string((long long)getpid());
    write_adapter(dbad2, {
        {key_at(0, "mlp", "moe_out", "A"), {{4, 2048}}},
        {key_at(0, "mlp", "moe_out", "B"), {{1024, 4}}},
    }, 4, 8.0, R"(["moe_out"])");
    CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dbad2, spec40()); }, "B shape mismatch"));
    std::filesystem::remove_all(dbad2);

    // 2. Rank 65 and rank 128 load cleanly (#160).
    for (int r : {65, 128}) {
        const std::string dr = "/tmp/xe_q4_lora_test_r_ok_" + std::to_string(r) + "_" + std::to_string((long long)getpid());
        write_adapter(dr, {
            {key_at(0, "mlp", "moe_out", "A"), {{r, 2048}, 0.001f, 0.0f}},
            {key_at(0, "mlp", "moe_out", "B"), {{2048, r}, -0.001f, 0.0f}},
        }, r, (double)(r * 2), R"(["moe_out"])");
        const auto adr = load_qwen4_lora_adapter(dr, spec40());
        CHECK(adr.rank == r && adr.scale == 2.0f && adr.projections.size() == 1);
        std::filesystem::remove_all(dr);
    }

    // 3. Rank-128 reference math (full R=128 vs split r0=64 + r1=64 in FP32) and scale=0 bit-identical no-op.
    std::mt19937 rng(160190);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    constexpr int M = 9, H = 64, R = 128, R0 = 64, R1 = 64;
    constexpr float scale = 0.25f;
    std::vector<uint16_t> x(M * H), y0(M * H);
    std::vector<float> A(R * H), B(H * R);
    for (auto& v : x) v = qwen4_lora_f32_to_bf16(dist(rng));
    for (auto& v : y0) v = qwen4_lora_f32_to_bf16(dist(rng));
    for (auto& v : A) v = dist(rng) * 0.02f;
    for (auto& v : B) v = dist(rng) * 0.2f;

    std::vector<uint16_t> got_full = y0, got_zero = y0;
    qwen4_lora_reference_apply(got_full.data(), x.data(), A.data(), B.data(), M, H, R, H, 0, H, scale);
    qwen4_lora_reference_apply(got_zero.data(), x.data(), A.data(), B.data(), M, H, R, H, 0, H, 0.0f);
    CHECK(got_zero == y0);

    // Verify in-place aliasing (dst == x) used by mlp.moe_out matches out-of-place copy.
    std::vector<uint16_t> alias_buf = x, out_of_place = x;
    qwen4_lora_reference_apply(alias_buf.data(), alias_buf.data(), A.data(), B.data(), M, H, R, H, 0, H, scale);
    qwen4_lora_reference_apply(out_of_place.data(), x.data(), A.data(), B.data(), M, H, R, H, 0, H, scale);
    CHECK(alias_buf == out_of_place);

    // Split r0=64 + r1=64 in FP32 matches single R=128 pass tightly.
    std::vector<float> A0(A.begin(), A.begin() + R0 * H), A1(A.begin() + R0 * H, A.end());
    std::vector<float> B0(H * R0), B1(H * R1);
    for (int n = 0; n < H; ++n) {
        for (int r = 0; r < R0; ++r) B0[n * R0 + r] = B[n * R + r];
        for (int r = 0; r < R1; ++r) B1[n * R1 + r] = B[n * R + R0 + r];
    }
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        std::vector<float> h0(R0, 0.0f), h1(R1, 0.0f);
        for (int r = 0; r < R0; ++r)
            for (int k = 0; k < H; ++k) h0[r] += qwen4_lora_bf16_to_f32(x[m * H + k]) * A0[r * H + k];
        for (int r = 0; r < R1; ++r)
            for (int k = 0; k < H; ++k) h1[r] += qwen4_lora_bf16_to_f32(x[m * H + k]) * A1[r * H + k];
        for (int n = 0; n < H; ++n) {
            float d0 = 0.0f, d1 = 0.0f;
            for (int r = 0; r < R0; ++r) d0 += B0[n * R0 + r] * h0[r];
            for (int r = 0; r < R1; ++r) d1 += B1[n * R1 + r] * h1[r];
            const float want = qwen4_lora_bf16_to_f32(y0[m * H + n]) + scale * (d0 + d1);
            const float got = qwen4_lora_bf16_to_f32(got_full[m * H + n]);
            max_err = std::max(max_err, std::fabs(got - want) / (1.0f + std::fabs(want)));
        }
    }
    CHECK(max_err < 1e-2f); // bounded by single BF16 output rounding
}

struct RefCase {
    Qwen4LoraModule module;
    int H, N, stride, off;
};

static void test_reference_math() {
    std::mt19937 rng(1234567);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const RefCase cases[] = {
        {Qwen4LoraModule::QProj,          32, 24, 37,  0}, // q+gate columns in fused qkv_gate_proj
        {Qwen4LoraModule::KProj,          32,  6, 37, 24},
        {Qwen4LoraModule::VProj,          32,  7, 37, 30},
        {Qwen4LoraModule::OProj,          24, 32, 32,  0},
        {Qwen4LoraModule::InProjQKV,      32, 17, 29,  0}, // q/k/v columns in fused in_proj_qkvz
        {Qwen4LoraModule::InProjZ,        32, 12, 29, 17}, // z follows q/k/v contiguously
        {Qwen4LoraModule::GDNOutProj,     12, 32, 32,  0},
        {Qwen4LoraModule::SharedGateProj, 32,  7, 14,  0}, // contiguous [gate | up]
        {Qwen4LoraModule::SharedUpProj,   32,  7, 14,  7},
        {Qwen4LoraModule::SharedDownProj,  7, 32, 32,  0},
    };
    for (const RefCase& tc : cases) {
        for (int M : {1, 2, 17}) {
            constexpr int R = 3;
            constexpr float scale = 0.375f;
            std::vector<uint16_t> x((size_t)M * tc.H), y0((size_t)M * tc.stride);
            std::vector<float> A(R * tc.H), B(tc.N * R);
            for (auto& v : x) v = qwen4_lora_f32_to_bf16(dist(rng));
            for (auto& v : y0) v = qwen4_lora_f32_to_bf16(dist(rng));
            for (auto& v : A) v = dist(rng) * 0.02f;
            for (auto& v : B) v = dist(rng) * 0.5f;

            std::vector<uint16_t> got = y0;
            qwen4_lora_reference_apply(got.data(), x.data(), A.data(), B.data(), M, tc.H, R, tc.stride, tc.off, tc.N, scale);

            // Independent oracle: ascending k, then ascending r, FP32 std::fma, one final BF16 store.
            std::vector<uint16_t> want = y0;
            std::vector<float> h((size_t)M * R);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < R; ++r) {
                    float acc = 0.0f;
                    for (int k = 0; k < tc.H; ++k) {
                        acc = std::fma(qwen4_lora_bf16_to_f32(x[(size_t)m * tc.H + k]), A[(size_t)r * tc.H + k], acc);
                    }
                    h[(size_t)m * R + r] = acc;
                }
                for (int n = 0; n < tc.N; ++n) {
                    float acc = 0.0f;
                    for (int r = 0; r < R; ++r) acc = std::fma(B[(size_t)n * R + r], h[(size_t)m * R + r], acc);
                    const size_t di = (size_t)m * tc.stride + tc.off + n;
                    want[di] = qwen4_lora_f32_to_bf16(qwen4_lora_bf16_to_f32(want[di]) + scale * acc);
                }
            }
            CHECK(got == want);
            int ndiff = 0;
            for (size_t i = 0; i < got.size(); ++i) ndiff += (got[i] != y0[i]);
            CHECK(ndiff > 0); // nonzero random B exercises every module update

            std::vector<float> B0(tc.N * R, 0.0f);
            std::vector<uint16_t> zero = y0;
            qwen4_lora_reference_apply(zero.data(), x.data(), A.data(), B0.data(), M, tc.H, R, tc.stride, tc.off, tc.N, scale);
            CHECK(zero == y0); // B=0 is bit-identical for every module
        }
    }
}

// ---- lm_head target (issue #82): A [r, hidden], B [vocab, r], applied in FP32 logits space ----

static Qwen4LoraModelSpec spec_small_vocab(int vocab) {
    Qwen4LoraModelSpec s = spec40();
    s.vocab_size = vocab;
    return s;
}

static void test_lm_head_loading() {
    // Real geometry and dtype of the Qwen4 Multilingual Fix adapter: r = alpha = 37, BF16, lm_head only.
    {
        const std::string dir = "/tmp/xe_q4_lora_test_lmh_real_" + std::to_string((long long)getpid());
        write_adapter(dir, {
            {"base_model.model.lm_head.lora_A.weight", {{37, 2048}, 0.001f, 0.0000001f, "BF16"}},
            {"base_model.model.lm_head.lora_B.weight", {{248320, 37}, -0.01f, 0.000000002f, "BF16"}},
        }, 37, 37.0, R"(["lm_head"])");
        const auto ad = load_qwen4_lora_adapter(dir, spec40());
        CHECK(ad.rank == 37);
        CHECK(ad.scale == 1.0f);
        CHECK(ad.projections.empty());
        CHECK(ad.has_lm_head);
        CHECK(ad.lm_head.layer == -1 && ad.lm_head.rank == 37 && ad.lm_head.in_dim == 2048 && ad.lm_head.out_dim == 248320);
        CHECK(ad.lm_head.a.size() == (size_t)37 * 2048 && ad.lm_head.b.size() == (size_t)248320 * 37);
        CHECK(ad.param_count() == (size_t)37 * 2048 + (size_t)248320 * 37);
        // BF16 payload is widened exactly: element 5 of A.
        CHECK(ad.lm_head.a[5] == qwen4_lora_bf16_to_f32(qwen4_lora_f32_to_bf16(0.001f + 0.0000001f * 5.0f)));
        const auto half = load_qwen4_lora_adapter(dir, spec40(), 0.5f);
        CHECK(half.scale == 0.5f);
        std::filesystem::remove_all(dir);
    }

    // Both accepted key prefixes, string / array / regex target_modules.
    const char* prefixes[] = {"base_model.model.lm_head.", "lm_head."};
    const char* targets[] = {R"(["lm_head"])", R"("lm_head")", R"(".*lm_head")", R"(["q_proj","lm_head"])"};
    for (const char* pfx : prefixes) {
        for (const char* tg : targets) {
            const std::string dir = "/tmp/xe_q4_lora_test_lmh_pfx_" + std::to_string((long long)getpid());
            write_adapter(dir, {
                {std::string(pfx) + "lora_A.weight", {{4, 2048}, 0.5f, 0.0f}},
                {std::string(pfx) + "lora_B.weight", {{1000, 4}, 0.25f, 0.0f}},
            }, 4, 8.0, tg);
            const auto ad = load_qwen4_lora_adapter(dir, spec_small_vocab(1000));
            CHECK(ad.has_lm_head && ad.lm_head.out_dim == 1000 && ad.scale == 2.0f);
            CHECK(ad.lm_head.a[0] == 0.5f && ad.lm_head.b[999 * 4 + 3] == 0.25f);
            std::filesystem::remove_all(dir);
        }
    }

    // lm_head together with a dense projection (broad regex that matches both, and an explicit list).
    for (const char* tg : {R"JSON(".*(layers\.39\.self_attn\.q_proj|lm_head)")JSON", R"(["q_proj","lm_head"])"}) {
        const std::string dir = "/tmp/xe_q4_lora_test_lmh_mix_" + std::to_string((long long)getpid());
        write_adapter(dir, {
            {key39("q_proj", "A"), {{4, 2048}, 0.1f, 0.0f}},
            {key39("q_proj", "B"), {{8192, 4}, 0.1f, 0.0f}},
            {"base_model.model.lm_head.lora_A.weight", {{4, 2048}, 0.1f, 0.0f}},
            {"base_model.model.lm_head.lora_B.weight", {{1000, 4}, 0.1f, 0.0f}},
        }, 4, 8.0, tg);
        const auto ad = load_qwen4_lora_adapter(dir, spec_small_vocab(1000));
        CHECK(ad.projections.size() == 1 && ad.has_lm_head);
        CHECK(ad.param_count() == (size_t)4 * 2048 + 8192 * 4 + 4 * 2048 + 1000 * 4);
        std::filesystem::remove_all(dir);
    }

    // A dense-only adapter keeps has_lm_head == false.
    {
        const std::string dir = make_valid_atomicchat_adapter("lmh_none");
        CHECK(!load_qwen4_lora_adapter(dir, spec40()).has_lm_head);
        std::filesystem::remove_all(dir);
    }
}

static void test_lm_head_fail_closed() {
    auto expect_bad = [&](const char* tag,
                          const std::vector<std::pair<std::string, TensorSpec>>& tensors,
                          int r, const char* needle, const std::string& targets = R"(["lm_head"])",
                          int vocab = 1000) {
        const std::string dir = "/tmp/xe_q4_lora_test_lmhbad_" + std::string(tag) + "_" + std::to_string((long long)getpid());
        write_adapter(dir, tensors, r, 8.0, targets);
        CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec_small_vocab(vocab)); }, needle));
        std::filesystem::remove_all(dir);
    };
    const std::string A = "base_model.model.lm_head.lora_A.weight", B = "base_model.model.lm_head.lora_B.weight";

    expect_bad("onlyA", {{A, {{4, 2048}}}}, 4, "incomplete LoRA A/B pair for lm_head");
    expect_bad("onlyB", {{B, {{1000, 4}}}}, 4, "incomplete LoRA A/B pair for lm_head");
    expect_bad("shapeA_hidden", {{A, {{4, 2047}}}, {B, {{1000, 4}}}}, 4, "A shape mismatch");
    expect_bad("shapeA_rank", {{A, {{5, 2048}}}, {B, {{1000, 4}}}}, 4, "A shape mismatch");
    expect_bad("shapeB_vocab", {{A, {{4, 2048}}}, {B, {{999, 4}}}}, 4, "B shape mismatch");
    expect_bad("shapeB_rank", {{A, {{4, 2048}}}, {B, {{1000, 5}}}}, 4, "B shape mismatch");
    expect_bad("transposedB", {{A, {{4, 2048}}}, {B, {{4, 1000}}}}, 4, "B shape mismatch");
    expect_bad("rank1d", {{A, {{4 * 2048}}}, {B, {{1000, 4}}}}, 4, "A shape mismatch");
    expect_bad("dtype", {{A, {{4, 2048}, 0.0f, 0.0f, "F64"}}, {B, {{1000, 4}}}}, 4, "unsupported dtype");
    expect_bad("nan_a", {{A, {{4, 2048}, std::nanf(""), 0.0f}}, {B, {{1000, 4}}}}, 4, "non-finite");
    expect_bad("inf_b", {{A, {{4, 2048}}}, {B, {{1000, 4}, std::numeric_limits<float>::infinity(), 0.0f, "F32"}}}, 4, "non-finite");
    expect_bad("notlisted", {{A, {{4, 2048}}}, {B, {{1000, 4}}}}, 4, "not listed", R"(["q_proj"])");
    expect_bad("wrongprefix", {{"model.language_model.lm_head.lora_A.weight", {{4, 2048}}}}, 4, "unrecognized");
    expect_bad("peft_default", {{"base_model.model.lm_head.lora_A.default.weight", {{4, 2048}}}}, 4, "unrecognized");
    expect_bad("lm_head_bias", {{"base_model.model.lm_head.lora_embedding_A", {{4, 2048}}}}, 4, "unrecognized");
    expect_bad("embed_tokens", {{"base_model.model.model.embed_tokens.lora_A.weight", {{4, 2048}}}}, 4, "unrecognized");
    // The real vocabulary is checked against the model geometry, not against the file.
    expect_bad("vocab_geometry", {{A, {{4, 2048}}}, {B, {{1000, 4}}}}, 4, "B shape mismatch", R"(["lm_head"])", 1001);

    // Target regexes: lm_head-only and broad dense+lm_head regexes pass; anything that can reach embeddings or
    // routed experts, or that matches no supported module, still fails.
    for (const char* tg : {R"(".*")", R"("lm_head|embed_tokens")", R"("model\\.embed_tokens")", R"("mlp\\.experts\\..*")"}) {
        expect_bad("regex", {{A, {{4, 2048}}}, {B, {{1000, 4}}}}, 4, "unsupported LoRA target module", tg);
    }
}

static void test_lm_head_reference_math() {
    std::mt19937 rng(8201);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct Shape { int M, H, R, V; };
    // R = 37 matches the Multilingual Fix adapter; V is not a multiple of 256, M crosses the 8-row group.
    const Shape shapes[] = {{1, 64, 37, 1000}, {2, 64, 4, 513}, {8, 40, 37, 777}, {9, 40, 5, 300}, {17, 33, 64, 259}};
    for (const Shape& sh : shapes) {
        const float scale = 0.8125f;
        std::vector<uint16_t> h((size_t)sh.M * sh.H);
        std::vector<float> A((size_t)sh.R * sh.H), B((size_t)sh.V * sh.R), logits0((size_t)sh.M * sh.V);
        for (auto& v : h) v = qwen4_lora_f32_to_bf16(dist(rng));
        for (auto& v : A) v = dist(rng) * 0.05f;
        for (auto& v : B) v = dist(rng) * 0.5f;
        for (auto& v : logits0) v = dist(rng) * 20.0f;
        const std::vector<float> bt = qwen4_lora_transpose_b(B, sh.V, sh.R);

        std::vector<float> got = logits0, via_bt = logits0;
        qwen4_lora_reference_logits(got.data(), h.data(), A.data(), B.data(), nullptr, sh.M, sh.H, sh.R, sh.V, scale);
        qwen4_lora_reference_logits(via_bt.data(), h.data(), A.data(), nullptr, bt.data(), sh.M, sh.H, sh.R, sh.V, scale);
        CHECK(got == via_bt); // the device layout BT [R, V] reads the same values in the same order

        // Independent double-precision oracle: the FP32 result must be within a tight relative tolerance.
        double worst = 0.0;
        int ndiff = 0;
        for (int m = 0; m < sh.M; ++m) {
            std::vector<double> t((size_t)sh.R, 0.0);
            for (int r = 0; r < sh.R; ++r) {
                for (int k = 0; k < sh.H; ++k) t[(size_t)r] += (double)qwen4_lora_bf16_to_f32(h[(size_t)m * sh.H + k]) * (double)A[(size_t)r * sh.H + k];
            }
            for (int n = 0; n < sh.V; ++n) {
                double acc = 0.0;
                for (int r = 0; r < sh.R; ++r) acc += (double)B[(size_t)n * sh.R + r] * t[(size_t)r];
                const size_t i = (size_t)m * sh.V + n;
                const double want = (double)logits0[i] + (double)scale * acc;
                worst = std::max(worst, std::fabs((double)got[i] - want) / (1.0 + std::fabs(want)));
                ndiff += (got[i] != logits0[i]);
            }
        }
        CHECK(worst < 1e-5);
        CHECK(ndiff > (int)(logits0.size() / 2)); // random nonzero B changes most logits

        // B = 0 and scale = 0 leave every logit word bit-identical, except that an existing -0.0 logit becomes +0.0
        // (x + (+0.0) rounds to +0.0). Both zeros compare equal, so no argmax or top-k result can change.
        std::vector<float> zeroB((size_t)sh.V * sh.R, 0.0f), z = logits0, z2 = logits0;
        const std::vector<float> zbt = qwen4_lora_transpose_b(zeroB, sh.V, sh.R);
        qwen4_lora_reference_logits(z.data(), h.data(), A.data(), nullptr, zbt.data(), sh.M, sh.H, sh.R, sh.V, scale);
        qwen4_lora_reference_logits(z2.data(), h.data(), A.data(), B.data(), nullptr, sh.M, sh.H, sh.R, sh.V, 0.0f);
        CHECK(std::memcmp(z.data(), logits0.data(), z.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(z2.data(), logits0.data(), z2.size() * sizeof(float)) == 0);
        std::vector<float> nz = {-0.0f, 1.0f}, nzr = nz;
        const std::vector<float> a1(2, 0.0f), b1(2, 0.0f);
        const uint16_t h1[2] = {0, 0};
        qwen4_lora_reference_logits(nzr.data(), h1, a1.data(), b1.data(), nullptr, 1, 2, 1, 2, 1.0f);
        CHECK(nzr[0] == nz[0] && nzr[1] == nz[1]);
    }
    CHECK(throws_with([] { std::vector<float> b(6); (void)qwen4_lora_transpose_b(b, 4, 2); }, "invalid shape"));
}

int main() {
    std::printf("test_qwen4_lora_cpu\n");
    test_valid_loading();
    test_wolf_all10_loading();
    test_scale_and_config_errors();
    test_fail_closed();
    test_v017_moe_out_gdn_ab_rank128_and_scale_zero();
    test_reference_math();
    test_lm_head_loading();
    test_lm_head_fail_closed();
    test_lm_head_reference_math();
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
