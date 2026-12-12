// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "imagegen/plan.hpp"
#include "proto_common.hpp"
#include "sha256.hpp"
#include <cstdio>
#include <fstream>
#include <unistd.h>

namespace {

using namespace xe2;
using namespace xe2::imagegen;
using proto::jv_int;
using proto::jv_str;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn fn, const std::string& reason) {
    try { fn(); }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: " + reason);
}

// Descriptors only. No model files or full-sized allocations.
Components inventory(bool quant) {
    Components w;
    if (quant) w.precision = "int8_convrot";
    auto matrix = [quant](Inventory& inv, const std::string& key, uint64_t n, uint64_t k) {
        inv[key + ".weight"] = {quant ? "I8" : "BF16", {n, k}};
        if (quant) {
            inv[key + ".weight_scale"] = {"F32", {n, 1}};
            inv[key + ".comfy_quant"] = {"U8", {72}, 256};
        }
    };
    matrix(w.encoder, "model.embed_tokens", 151936, 4096);
    for (int i = 0; i < 36; ++i) {
        auto p = "model.layers." + std::to_string(i) + ".";
        w.encoder[p + "self_attn.q_norm.weight"] = w.encoder[p + "self_attn.k_norm.weight"] = {"BF16", {128}};
        w.encoder[p + "input_layernorm.weight"] = w.encoder[p + "post_attention_layernorm.weight"] = {"BF16", {4096}};
        matrix(w.encoder, p + "self_attn.q_proj", 4096, 4096);
        matrix(w.encoder, p + "self_attn.o_proj", 4096, 4096);
        matrix(w.encoder, p + "self_attn.k_proj", 1024, 4096);
        matrix(w.encoder, p + "self_attn.v_proj", 1024, 4096);
        matrix(w.encoder, p + "mlp.gate_proj", 12288, 4096);
        matrix(w.encoder, p + "mlp.up_proj", 12288, 4096);
        matrix(w.encoder, p + "mlp.down_proj", 4096, 12288);
    }
    w.vae["decoder.conv_in.weight"] = {"F32", {512,32,3,3}};
    w.vae["decoder.conv_out.weight"] = {"F32", {3,128,3,3}};
    w.vae["bn.running_mean"] = w.vae["bn.running_var"] = {"F32", {128}};
    w.vae["bn.num_batches_tracked"] = {"I64", {}};
    w.dit["embed_image_indicator.weight"] = w.dit["reference_latent_indicator.weight"] = {"BF16", {2,4608}};
    w.dit["llm_cond_norm.weight"] = {"BF16", {53248}};
    for (auto [key, dims] : std::map<std::string,std::pair<uint64_t,uint64_t>>{
            {"t_embedding.mlp_in", {4608,4608}}, {"t_embedding.mlp_out", {4608,4608}},
            {"llm_cond_proj", {4608,53248}}, {"ref_latent_proj", {4608,512}},
            {"input_proj", {4608,128}}, {"adaln_proj", {512,4608}},
            {"final_layer.linear", {128,4608}}, {"final_layer.adaln_modulation", {4608,512}}}) {
        w.dit[key + ".weight"] = {"BF16", {dims.first, dims.second}};
        w.dit[key + ".bias"] = {"BF16", {dims.first}};
    }
    for (int i = 0; i < 34; ++i) {
        auto p = "layers." + std::to_string(i) + ".";
        matrix(w.dit, p + "attention.qkv", 13824, 4608);
        matrix(w.dit, p + "attention.o", 4608, 4608);
        matrix(w.dit, p + "feed_forward.w1", 12288, 4608);
        matrix(w.dit, p + "feed_forward.w2", 4608, 12288);
        matrix(w.dit, p + "feed_forward.w3", 12288, 4608);
        matrix(w.dit, p + "adaln_modulation", 18432, 512);
        w.dit[p + "adaln_modulation.bias"] = {"BF16", {18432}};
        if (quant) w.dit[p + "attention.comfy_attention.config"] = {"U8", {37}};
        for (auto key : {"attention.norm_q.weight", "attention.norm_k.weight"})
            w.dit[p + key] = {"BF16", {256}};
        for (auto key : {"attention_norm1.weight","attention_norm2.weight","ffn_norm1.weight","ffn_norm2.weight"})
            w.dit[p + key] = {"BF16", {4608}};
    }
    return w;
}

void test_budget() {
    auto request = JsonParser::parse(R"({"width":1024,"height":1024,"text_rows":29})");
    auto profile = JsonParser::parse(R"({"device_bytes":34359738368,"reserve_bytes":3221225472,"max_alloc_bytes":8589934592})");
    auto w = inventory(false);
    auto run = [&] { return estimate(request, profile, w); };
    auto r = run();
    check(r.at("fits").b && r.at("evicted_dit_bytes").i64 == 0, "keep weights through 1 MP decode");
    check(r.at("latent_bytes").i64 == 2097152 && r.at("packed_rows").i64 == 4125, "packed geometry");
    check(r.at("tap_bytes").i64 == 29 * 53248 * 4, "tap layout");
    const auto& dit = r.at("components").at("dit");
    check(dit.at("payload_bytes").i64 == 18563323136 && dit.at("tensor_count").i64 == 461, "BF16 inventory");
    check(dit.at("allocation_bytes").i64 > dit.at("payload_bytes").i64, "per-tensor padding");
    profile.obj["device_bytes"] = jv_int(r.at("phase_bytes").at("decode").i64 - 1);
    check(run().at("evicted_dit_bytes").i64 == 4096, "round one-byte deficit up to one allocation");
    profile.obj["device_bytes"] = jv_int(32LL << 30);
    request.obj["width"] = request.obj["height"] = jv_int(4096);
    r = run();
    check(r.at("fits").b && r.at("evicted_dit_bytes").i64 > 0 && r.at("retained_dit_bytes").i64 > 0,
          "partial retention at 4K");
    check(r.at("peak_device_bytes").i64 <= (32LL << 30), "respect budget");
    profile.obj["max_alloc_bytes"] = jv_int((8LL << 30) - 1);
    check(run().at("limiting_phase").str == "single_allocation", "frame too large");
    profile.obj["max_alloc_bytes"] = jv_int(8LL << 30);
    profile.obj["device_bytes"] = jv_int(24LL << 30);
    check(run().at("limiting_phase").str == "decode" && !run().at("fits").b, "4K decode refused");
    request.obj["text_rows"] = jv_int(2049);
    rejects(run, "text tokens");
    request.obj["text_rows"] = jv_int(29);
    request.obj["width"] = jv_int(4112);
    rejects(run, "dimensions");
    request.obj["width"] = request.obj["height"] = jv_int(1024);
    w = inventory(true);
    r = run();
    const auto& int8 = r.at("components").at("dit");
    check(int8.at("payload_bytes").i64 == 9588217306 - 94856 - 8 && int8.at("tensor_count").i64 == 903 &&
          int8.at("convrot_matrices").i64 == 204, "official INT8 DiT inventory");
    const auto& expanded = r.at("bf16_expanded").at("components").at("dit");
    check(expanded.at("allocation_bytes").i64 ==
          estimate(request, profile, inventory(false)).at("components").at("dit").at("allocation_bytes").i64,
          "one BF16 copy after CPU dequantization");
    profile.obj["device_bytes"] = jv_int(16LL << 30);
    r = run();
    check(r.at("fits").b && !r.at("bf16_expanded").at("fits").b, "storage changes admission");
    w.dit.at("layers.1.attention.qkv.comfy_quant").rotation_group = 128;
    rejects(run, "ConvRot group");
    w = inventory(true);
    w.dit.at("layers.33.feed_forward.w2.weight_scale").shape = {1};
    rejects(run, "weight_scale");
    w = inventory(false);
    w.dit.erase("ref_latent_proj.weight");
    rejects(run, "ref_latent_proj");
    w = inventory(false);
    w.encoder.at("model.layers.35.self_attn.k_proj.weight").shape = {4096,4096};
    rejects(run, "k_proj");
}

struct Scratch {
    fs::path path = fs::temp_directory_path() / ("xe-image-plan-" + std::to_string(getpid()));
    Scratch() { check(fs::create_directory(path), "cannot make temporary directory"); }
    ~Scratch() { std::error_code ec; fs::remove_all(path, ec); }
};

void test_manifest() {
    Scratch tmp;
    const auto root = tmp.path / "model";
    fs::create_directory(root);
    const auto file = root / "plan.json";
    auto doc = JsonParser::parse(R"({"version":1,"model_type":"ideogram-4.6-dev","layout":"comfy","precision":"bf16",
        "request":{"width":1024,"height":1024,"text_rows":29},
        "profile":{"device_bytes":34359738368,"reserve_bytes":3221225472,"max_alloc_bytes":8589934592},
        "components":{"encoder":[],"dit":[],"vae":[]}})");
    auto run = [&] { std::ofstream(file) << json_stringify(doc); return plan(file); };
    auto shard = [&](std::string key, std::string header, std::string payload) {
        const auto name = key + ".safetensors";
        const uint64_t len = header.size();
        const auto data = std::string(reinterpret_cast<const char*>(&len), 8) + header + payload;
        std::ofstream(root / name, std::ios::binary).write(data.data(), data.size());
        auto ref = proto::jv_obj();
        const auto digest = sha256_bytes({reinterpret_cast<const uint8_t*>(data.data()), data.size()});
        ref.obj = {{"path", jv_str(name)}, {"bytes", jv_int(data.size())}, {"sha256", jv_str(sha256_hex(digest))}};
        doc.obj["components"].obj[key].arr = {ref};
    };
    const std::string valid = R"({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
    doc.obj["precision"] = jv_str("int8_convrot");
    rejects(run, "official INT8");
    doc.obj["precision"] = jv_str("bf16");
    for (auto name : {"encoder", "dit", "vae"}) shard(name, valid, "data");
    rejects(run, "missing Qwen3-VL"); // all hashes and headers verified
    std::ofstream(root / "encoder.safetensors", std::ios::binary | std::ios::in).write("bad!", 4);
    rejects(run, "header length");
    shard("encoder", valid, "data");
    auto& ref = doc.obj["components"].obj["encoder"].arr.front();
    ref.obj["sha256"] = jv_str(std::string(64, '0'));
    rejects(run, "SHA-256 mismatch");
    fs::create_symlink(tmp.path, root / "outside");
    ref.obj["path"] = jv_str("outside");
    rejects(run, "outside manifest root");
    shard("encoder", R"({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        "y":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}})", "data");
    rejects(run, "overlap");
    shard("encoder", R"({"x":{"dtype":"BF16","shape":[1073741824,1073741824],"data_offsets":[0,4]}})", "data");
    rejects(run, "overflowing shape");
    shard("encoder", R"({"x.comfy_attention.config":{"dtype":"U8","shape":[37],"data_offsets":[0,37]}})",
          "[]" + std::string(35, ' '));
    rejects(run, "missing Qwen3-VL");
    shard("encoder", R"({"x.comfy_attention.config":{"dtype":"U8","shape":[37],"data_offsets":[0,37]}})",
          R"([{"attention": "comfy_kitchen_int8"}])");
    rejects(run, "missing Qwen3-VL");
    shard("encoder", R"({"x.comfy_quant":{"dtype":"U8","shape":[72],"data_offsets":[0,72]}})",
          R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})");
    rejects(run, "missing Qwen3-VL");
    shard("encoder", R"({"x":1,"x":2})", "data");
    rejects(run, "duplicate object key");
    doc.obj["extra"] = jv_int(0);
    rejects(run, "unknown field");
}

} // namespace

int main() {
    try {
        test_budget();
        test_manifest();
        std::puts("Image memory planner checks passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
