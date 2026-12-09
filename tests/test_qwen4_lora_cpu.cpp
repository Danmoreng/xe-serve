// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for runtime PEFT LoRA loading and exact FP32 application math.
// No GPU and no Level Zero: compile src/safetensors.cpp with XE_SAFETENSORS_CPU_ONLY.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -DXE_SAFETENSORS_CPU_ONLY -Isrc -o /tmp/test_qwen4_lora_cpu tests/test_qwen4_lora_cpu.cpp src/safetensors.cpp
//   /tmp/test_qwen4_lora_cpu
#include "../src/qwen4_lora.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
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
        const uint64_t bytes = (uint64_t)numel * 4;
        if (i) hdr.push_back(',');
        hdr += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t j = 0; j < ts.shape.size(); ++j) {
            if (j) hdr.push_back(',');
            hdr += std::to_string(ts.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        const size_t old = data.size();
        data.resize(old + (size_t)bytes);
        for (size_t j = 0; j < numel; ++j) {
            const float v = ts.base + ts.step * (float)j;
            std::memcpy(data.data() + old + 4 * j, &v, 4);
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

    for (int bad_r : {0, 65}) {
        const std::string dir = "/tmp/xe_q4_lora_test_r" + std::to_string(bad_r) + "_" + std::to_string((long long)getpid());
        write_adapter(dir, {}, bad_r);
        CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec40()); }, "rank r must be in 1..64"));
        std::filesystem::remove_all(dir);
    }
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

int main() {
    std::printf("test_qwen4_lora_cpu\n");
    test_valid_loading();
    test_wolf_all10_loading();
    test_scale_and_config_errors();
    test_fail_closed();
    test_reference_math();
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
