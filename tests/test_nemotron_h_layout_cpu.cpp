// GPU-free test of the NemotronH tensor map and header-only checkpoint validation (src/nemotron_h_layout.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DXE_SAFETENSORS_CPU_ONLY -Isrc tests/test_nemotron_h_layout_cpu.cpp
//       src/safetensors.cpp -o /tmp/t_nh_layout && /tmp/t_nh_layout [model_dir]
//
// Without arguments it checks the map against synthetic inventories. With a checkpoint directory (or
// XE_NEMOTRON_H_DIR) it also runs a shape-only dry run: config.json is parsed, every shard header is read through
// SafetensorsStore (mmap, header bytes only; byte ranges and duplicates are checked there), the index weight_map is
// compared with the shard contents, and every expected tensor must exist with the expected dtype and shape.
// No tensor data is read. What a failure means: the engine would load a checkpoint whose tensors it misreads.
#include "../src/nemotron_h_layout.hpp"
#include "../src/safetensors.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using namespace xe2;
using Inventory = std::map<std::string, NemotronHTensorInfo>;

// Small but complete geometry: 4 layers (mamba, moe, attention, moe), 4 experts, GPTQ g8 or BF16.
static std::string tiny_config(bool gptq) {
    std::string q = gptq ? R"("quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 8, "sym": true,
      "desc_act": false, "modules_to_not_convert": ["backbone.embeddings", "lm_head"]},)" : "";
    return std::string("{") + q + R"(
      "model_type": "nemotron_h", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 96,
      "layer_norm_epsilon": 1e-5, "layers_block_type": ["mamba", "moe", "attention", "moe"],
      "mamba_num_heads": 8, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 8, "conv_kernel": 4,
      "chunk_size": 16, "mamba_hidden_act": "silu", "use_conv_bias": true,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
      "moe_shared_expert_intermediate_size": 48, "n_shared_experts": 1, "routed_scaling_factor": 2.5,
      "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
      "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"]})";
}

static Inventory inventory_of(const NemotronHConfig& c) {
    Inventory inv;
    for (const auto& s : nemotron_h_expected_tensors(c)) inv[s.name] = {s.dtype, s.shape};
    return inv;
}

static std::string error_of(const NemotronHConfig& c, const Inventory& inv) {
    try { (void)validate_nemotron_h_tensors(c, inv); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static void expect_reject(const NemotronHConfig& c, const Inventory& inv, const char* needle, const char* what) {
    const std::string e = error_of(c, inv);
    CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
          "%s: expected rejection containing '%s', got '%s'", what, needle, e.c_str());
}

static void test_synthetic(bool gptq) {
    const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(tiny_config(gptq)));
    const Inventory good = inventory_of(c);
    // Count: 3 globals + 4 layer norms + mamba (2 linears + 6) + attention (4 linears) + 2 x moe (2 + 2 + 4 x 2 linears).
    const size_t per_linear = gptq ? 4 : 1;
    const size_t want = 3 + 4 + (2 * per_linear + 6) + 4 * per_linear + 2 * (2 + 2 * per_linear + 8 * per_linear);
    CHECK(good.size() == want, "tiny %s inventory %zu, expected %zu", gptq ? "gptq" : "bf16", good.size(), want);

    const NemotronHLayoutReport r = validate_nemotron_h_tensors(c, good);
    CHECK(r.matched == want && r.mtp_declared, "round trip");

    // Shapes of one linear, hand-derived: in_proj K = 64, N = z 32 + xBC (32 + 2*2*8) + dt 8 = 104.
    const std::string ip = "backbone.layers.0.mixer.in_proj";
    if (gptq) {
        CHECK(good.at(ip + ".qweight").shape == std::vector<int64_t>({8, 104}), "qweight [K/8, N]");
        CHECK(good.at(ip + ".qzeros").shape == std::vector<int64_t>({8, 13}), "qzeros [K/G, N/8]");
        CHECK(good.at(ip + ".scales").shape == std::vector<int64_t>({8, 104}) && good.at(ip + ".scales").dtype == "BF16",
              "scales [K/G, N] BF16");
        CHECK(good.at(ip + ".g_idx").shape == std::vector<int64_t>({64}) && good.at(ip + ".g_idx").dtype == "I32", "g_idx [K]");
    } else {
        CHECK(good.at(ip + ".weight").shape == std::vector<int64_t>({104, 64}), "bf16 weight [N, K]");
    }
    CHECK(good.at("backbone.layers.0.mixer.conv1d.weight").shape == std::vector<int64_t>({64, 1, 4}), "conv [CD, 1, k]");
    CHECK(good.at("backbone.layers.1.mixer.gate.e_score_correction_bias").dtype == "F32", "router bias F32");

    const std::string lin = gptq ? ".qweight" : ".weight";
    {
        Inventory inv = good;
        inv.erase("backbone.layers.3.mixer.experts.2.down_proj" + lin);
        expect_reject(c, inv, "missing tensor 'backbone.layers.3.mixer.experts.2.down_proj", "missing expert");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.2.mixer.k_proj" + lin].shape[1] += 8;
        expect_reject(c, inv, "k_proj", "wrong shape");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.0.mixer.A_log"].dtype = "F32";
        expect_reject(c, inv, "A_log' dtype F32", "wrong dtype");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.1.mixer.experts.4.up_proj" + lin] = {"I32", {1}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.1.mixer.experts.4", "expert past n_routed_experts");
    }
    {
        Inventory inv = good;
        inv["mtp.layers.0.norm.weight"] = {"BF16", {64}};
        expect_reject(c, inv, "MTP", "mtp tensor");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.2.mixer.q_norm.weight"] = {"BF16", {16}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.2.mixer.q_norm.weight'", "unknown q_norm");
    }
}

// Shape-only dry run on a real checkpoint directory.
static void dry_run(const std::string& dir) {
    std::ifstream in(dir + "/config.json");
    CHECK((bool)in, "cannot open %s/config.json", dir.c_str());
    if (!in) return;
    const NemotronHConfig c =
        parse_nemotron_h_config(JsonParser::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())));

    SafetensorsStore st;
    st.open_dir(dir);
    Inventory inv;
    for (const auto& kv : st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};

    // The index weight_map names the same tensor set and the shard each tensor lives in.
    std::ifstream idx(dir + "/model.safetensors.index.json");
    if (idx) {
        const JsonVal j = JsonParser::parse(std::string((std::istreambuf_iterator<char>(idx)), std::istreambuf_iterator<char>()));
        const auto& wm = j.at("weight_map").obj;
        size_t wrong_shard = 0, absent = 0;
        for (const auto& kv : wm) {
            if (!st.has(kv.first)) { ++absent; continue; }
            const std::string& path = st.file_path(st.get(kv.first).file_idx);
            const std::string base = path.substr(path.find_last_of('/') + 1);
            wrong_shard += base != kv.second.as_str();
        }
        CHECK(wm.size() == inv.size() && absent == 0 && wrong_shard == 0,
              "index: %zu entries vs %zu tensors, %zu absent, %zu in another shard", wm.size(), inv.size(), absent, wrong_shard);
    }

    std::string err;
    NemotronHLayoutReport r;
    try { r = validate_nemotron_h_tensors(c, inv); } catch (const std::exception& e) { err = e.what(); }
    CHECK(err.empty(), "dry run rejected: %s", err.c_str());
    if (err.empty()) {
        std::printf("dry run: %zu shards, %zu/%zu tensors match (dtype + shape), %.2f GiB by header, quant=%s g%d, "
                    "MTP declared=%d present=0\n",
                    st.num_files(), r.matched, r.expected, (double)r.bytes / (1ull << 30),
                    c.quant == NemotronHQuant::None ? "none" : "gptq_w4_sym", c.quant_group_size, (int)r.mtp_declared);
    }
}

int main(int argc, char** argv) {
    test_synthetic(true);
    test_synthetic(false);

    // The published 3.5-Lightning geometry with GPTQ g64 expects 24,255 tensors (3 + 52 + 23 x 14 + 6 x 16 + 23 x 1034).
    {
        const char* cfg = R"({"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52, "vocab_size": 131072,
          "layer_norm_epsilon": 1e-5, "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
          "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4,
          "chunk_size": 128, "mamba_hidden_act": "silu", "use_conv_bias": true, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
          "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
          "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
          "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64, "sym": true, "desc_act": false}})";
        const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(cfg));
        const auto v = nemotron_h_expected_tensors(c);
        CHECK(v.size() == 24255, "published GPTQ inventory %zu", v.size());
        // Expert 127 of the last MoE layer: up K=2688 -> N=1856.
        bool found = false;
        for (const auto& s : v) {
            if (s.name == "backbone.layers.51.mixer.experts.127.up_proj.qweight") {
                found = s.shape == std::vector<int64_t>({336, 1856}) && s.key == "L51.moe.E127.up.qweight";
            }
        }
        CHECK(found, "last expert qweight [336, 1856] keyed L51.moe.E127.up.qweight");
    }

    const char* dir = argc > 1 ? argv[1] : std::getenv("XE_NEMOTRON_H_DIR");
    if (dir && *dir) {
        try { dry_run(dir); } catch (const std::exception& e) { CHECK(false, "dry run threw: %s", e.what()); }
    } else {
        std::printf("dry run: skipped (pass a model dir or set XE_NEMOTRON_H_DIR)\n");
    }
    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
