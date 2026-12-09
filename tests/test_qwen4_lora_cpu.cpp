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
    s.is_linear[0] = true;   // layer 0 is the GDN fail-closed probe; layer 39 is full-attention QSA
    return s;
}

static std::string key39(const std::string& proj, const std::string& ab,
                         const std::string& pfx = "base_model.model.model.layers.") {
    return pfx + "39.self_attn." + proj + ".lora_" + ab + ".weight";
}

static std::string make_valid_atomicchat_adapter(const std::string& tag) {
    const std::string dir = "/tmp/xe_q4_lora_test_" + tag + "_" + std::to_string((long long)getpid());
    write_adapter(dir, {
        {key39("q_proj", "A"), {{8, 2048}, 0.001f, 0.00001f}},
        {key39("q_proj", "B"), {{8192, 8}, -0.002f, 0.00002f}},
        {key39("v_proj", "A"), {{8, 2048}, 0.003f, -0.00001f}},
        {key39("v_proj", "B"), {{512, 8}, -0.004f, 0.00003f}},
    });
    return dir;
}

static void test_valid_loading() {
    const std::string dir = make_valid_atomicchat_adapter("valid");
    const auto ad = load_qwen4_lora_adapter(dir, spec40());
    CHECK(ad.rank == 8);
    CHECK(ad.lora_alpha == 16.0);
    CHECK(ad.scale == 2.0f);
    CHECK(ad.projections.size() == 2);
    CHECK(ad.param_count() == 102400);
    const auto* q = &ad.projections[0];
    const auto* v = &ad.projections[1];
    if (q->v_proj) std::swap(q, v);
    CHECK(!q->v_proj && q->layer == 39 && q->rank == 8);
    CHECK(v->v_proj && v->layer == 39 && v->rank == 8);
    CHECK(q->a.size() == (size_t)8 * 2048 && q->b.size() == (size_t)8192 * 8);
    CHECK(v->a.size() == (size_t)8 * 2048 && v->b.size() == (size_t)512 * 8);
    CHECK(q->a[0] == 0.001f);
    CHECK(q->b[0] == -0.002f);
    CHECK(v->a[0] == 0.003f);
    CHECK(v->b[0] == -0.004f);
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
        CHECK(one.projections.size() == 1 && one.projections[0].layer == 39 && !one.projections[0].v_proj);
        std::filesystem::remove_all(d);
    }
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
                          int r, const char* needle, const std::string& targets = R"(["q_proj","v_proj"])") {
        const std::string dir = "/tmp/xe_q4_lora_test_bad_" + std::string(tag) + "_" + std::to_string((long long)getpid());
        write_adapter(dir, tensors, r, 16.0, targets);
        CHECK(throws_with([&] { (void)load_qwen4_lora_adapter(dir, spec40()); }, needle));
        std::filesystem::remove_all(dir);
    };

    expect_bad("kproj", {{"base_model.model.model.layers.39.self_attn.k_proj.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("mlp", {{"base_model.model.model.layers.39.mlp.gate_proj.lora_A.weight", {{8, 2048}}}}, 8, "unrecognized");
    expect_bad("missingb", {{key39("q_proj", "A"), {{8, 2048}}}}, 8, "incomplete");
    expect_bad("shapea", {
        {key39("q_proj", "A"), {{8, 2047}}},
        {key39("q_proj", "B"), {{8192, 8}}},
    }, 8, "A shape mismatch");
    expect_bad("shapeb", {
        {key39("q_proj", "A"), {{8, 2048}}},
        {key39("q_proj", "B"), {{4096, 8}}},
    }, 8, "B shape mismatch");
    expect_bad("gdn", {
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", {{8, 2048}}},
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", {{8192, 8}}},
    }, 8, "GDN linear-attention");
    expect_bad("badtargetcfg", {
        {key39("q_proj", "A"), {{8, 2048}}},
        {key39("q_proj", "B"), {{8192, 8}}},
    }, 8, "unsupported LoRA target module", R"(["q_proj","o_proj"])");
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

static void test_reference_math() {
    std::mt19937 rng(1234567);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int M : {1, 2, 17}) {
        constexpr int H = 32, R = 3, N = 11, stride = 37, off = 5;
        constexpr float scale = 0.375f;
        std::vector<uint16_t> x((size_t)M * H), y0((size_t)M * stride);
        std::vector<float> A(R * H), B(N * R);
        for (auto& v : x) v = qwen4_lora_f32_to_bf16(dist(rng));
        for (auto& v : y0) v = qwen4_lora_f32_to_bf16(dist(rng));
        for (auto& v : A) v = dist(rng) * 0.02f;
        for (auto& v : B) v = dist(rng) * 0.5f;

        std::vector<uint16_t> got = y0;
        qwen4_lora_reference_apply(got.data(), x.data(), A.data(), B.data(), M, H, R, stride, off, N, scale);

        // Independent oracle: same settled operation order (ascending k, then ascending r, FP32 std::fma),
        // written here rather than reading back through the implementation under test.
        std::vector<uint16_t> want = y0;
        std::vector<float> h((size_t)M * R);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < H; ++k) {
                    acc = std::fma(qwen4_lora_bf16_to_f32(x[(size_t)m * H + k]), A[(size_t)r * H + k], acc);
                }
                h[(size_t)m * R + r] = acc;
            }
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) acc = std::fma(B[(size_t)n * R + r], h[(size_t)m * R + r], acc);
                const size_t di = (size_t)m * stride + off + n;
                want[di] = qwen4_lora_f32_to_bf16(qwen4_lora_bf16_to_f32(want[di]) + scale * acc);
            }
        }
        CHECK(got == want);
        int ndiff = 0;
        for (size_t i = 0; i < got.size(); ++i) ndiff += (got[i] != y0[i]);
        CHECK(ndiff > 0); // nonzero random B really exercises the update path

        std::vector<float> B0(N * R, 0.0f);
        std::vector<uint16_t> zero = y0;
        qwen4_lora_reference_apply(zero.data(), x.data(), A.data(), B0.data(), M, H, R, stride, off, N, scale);
        CHECK(zero == y0); // B=0 is bit-identical (ndiff=0)
    }
}

int main() {
    std::printf("test_qwen4_lora_cpu\n");
    test_valid_loading();
    test_scale_and_config_errors();
    test_fail_closed();
    test_reference_math();
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
