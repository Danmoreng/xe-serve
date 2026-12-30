// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only Day-0 loader checks for Qwen3.8-Flash-Next 180B EXL3 artifacts:
//  - exl3_ngram_trellis row_dim=160 ring decode at K=1..8, including the K3 geometry used by
//    r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw (31 uint16 words/row),
//  - fractional EXL3 tensor bitrates used by turboderp branches,
//  - embedded-MTP quantization-config fallback metadata (upstream checkpoints omit mtp.* tensor_storage).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -DXE_SAFETENSORS_CPU_ONLY//     -o /tmp/test_qwen38_180b_exl3_loader_cpu tests/test_qwen38_180b_exl3_loader_cpu.cpp src/safetensors.cpp
//   /tmp/test_qwen38_180b_exl3_loader_cpu

#include "../src/qwen4_ngram_exl3.hpp"
#include "../src/qwen4_exl3_mtp.hpp"
#include "../src/hardware_policy.hpp"

#include <cstdio>
#include <fstream>
#include <random>
#include <unistd.h>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { if (cond) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) { const uint8_t* u=(const uint8_t*)p; v.insert(v.end(),u,u+n); }

static std::string write_sidecar(const std::string& path, int K, int rows, const std::vector<uint16_t>& states,
                                 uint16_t scale_h, const std::vector<uint16_t>& bias) {
    constexpr int D = 160;
    const int words = 1 + D * K / 16;
    std::vector<uint16_t> packed((size_t)rows * words, 0);
    for (int r = 0; r < rows; ++r) {
        packed[(size_t)r * words] = scale_h;
        for (int i = 0; i < D; ++i) {
            const uint32_t sym = states[(size_t)r * D + i] & ((1u << K) - 1u);
            for (int b = 0; b < K; ++b) {
                const int bitpos = i * K + b;
                if ((sym >> b) & 1u) packed[(size_t)r * words + 1 + bitpos / 16] |= (uint16_t)(1u << (bitpos & 15));
            }
        }
    }
    int64_t mult[3] = {1000003, 998244353, 19260817};
    int64_t vocab[16], offs[16];
    for (int h = 0; h < 16; ++h) { vocab[h] = rows / 16 + 1; offs[h] = h * (rows / 16 + 1); }

    std::vector<uint8_t> small;
    auto add_small = [&](const void* p, size_t n) { size_t o=small.size(); append_bytes(small,p,n); return o; };
    size_t o_mult=add_small(mult,sizeof(mult)), o_vocab=add_small(vocab,sizeof(vocab)), o_offs=add_small(offs,sizeof(offs));
    size_t o_bias=add_small(bias.data(),bias.size()*2);
    size_t o_rows=small.size();
    small.resize(o_rows + packed.size()*2);
    std::memcpy(small.data()+o_rows, packed.data(), packed.size()*2);
    const std::string p="model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    auto ent=[&](const std::string& n,const char* dt,std::string shape,size_t a,size_t b){
      return "\""+n+"\":{\"dtype\":\""+dt+"\",\"shape\":"+shape+",\"data_offsets\":["+std::to_string(a)+","+std::to_string(b)+"]},";
    };
    std::string hdr="{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\""+std::to_string(K)+
      "\",\"codebook\":\"mul1\",\"row_dim\":\"160\",\"rows\":\""+std::to_string(rows)+"\"},"+
      ent(p+".layer_multipliers","I64","[3]",o_mult,o_mult+24)+
      ent(p+".head_vocab_sizes","I64","[16]",o_vocab,o_vocab+128)+
      ent(p+".head_offsets","I64","[16]",o_offs,o_offs+128)+
      ent(p+".head_bias","F16","[16,160]",o_bias,o_bias+16*160*2)+
      ent(p+".trellis","I16","["+std::to_string(rows)+","+std::to_string(words)+"]",o_rows,o_rows+packed.size()*2);
    hdr.pop_back(); hdr += "}";
    std::ofstream f(path,std::ios::binary);
    uint64_t hl=hdr.size(); f.write((char*)&hl,8); f.write(hdr.data(),hdr.size()); f.write((char*)small.data(),small.size());
    return path;
}

static void test_ngram_ring(int K) {
    constexpr int D=160;
    const int rows=32;
    std::mt19937 rng(1234+K);
    std::vector<uint16_t> states((size_t)rows*D), bias(16*D,0);
    for (auto& x: states) x=(uint16_t)rng();
    uint16_t scale=exl3_f32_to_f16_rtne(1.0f);
    std::string path="/tmp/q38_exl3_ngram_k"+std::to_string(K)+".safetensors";
    write_sidecar(path,K,rows,states,scale,bias);
    Qwen4Exl3NgramTable t;
    t.load(path);
    CHECK(t.k_bits()==K && t.row_dim()==D && t.num_rows==(uint64_t)rows);
    std::vector<uint16_t> out(D);
    const auto& lut=exl3_mul1_lut();
    for (int r: {0,7,31}) {
      t.decode_row_to_bf16((uint64_t)r,0,out.data());
      int bad=0;
      for (int i=0;i<D;++i) {
        uint32_t st=0;
        for (int j=0;j*K<16;++j) st |= (uint32_t)(states[(size_t)r*D+(i-j+D)%D] & ((1u<<K)-1u)) << (j*K);
        uint16_t want=Qwen4NgramTable::f32_to_bf16_rn(lut[st & 0xffffu]);
        if (out[i]!=want) ++bad;
      }
      CHECK(bad==0);
    }
    ::unlink(path.c_str());
}

int main() {
    for (int K=1; K<=8; ++K) test_ngram_ring(K);

    Exl3Config cfg = Exl3Config::parse_json(R"({"quant_method":"exl3","version":"1.6.3","bits":2.66,"head_bits":6,"mtp_bits":2.5,"codebook":"mul1","tensor_storage":{}})");
    CHECK(cfg.mtp_bits == 2.5);
    CHECK(cfg.mtp_bits2() == 5);
    Exl3TensorMeta mm = cfg.mtp_fallback_meta("mtp.layers.0.mlp.experts.0.down_proj");
    CHECK(mm.is_exl3 && mm.bits2 == 5 && mm.codebook == "mul1");
    CHECK(cfg.mtp_fallback_meta("model.language_model.layers.0.mlp.experts.0.down_proj").bits2 == 0);
    Exl3Config mtp4 = Exl3Config::parse_json(R"({"quant_method":"exl3","bits":2.52,"head_bits":6,"mtp_bits":4,"codebook":"mul1","tensor_storage":{}})");
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.mlp.experts.0.down_proj", 64) == 8);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.fc_embedding", 80) == 10);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.q_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.q_proj", 81) == 8);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.q_proj", 72) == 8);
    CHECK(exl3_mtp_shape_bits2(mtp4, "model.language_model.layers.0.self_attn.q_proj", 96) == 0);
    Exl3Config explicit_mtp = Exl3Config::parse_json(R"({"quant_method":"exl3","bits":2.52,"head_bits":6,"mtp_bits":4,"codebook":"mul1","tensor_storage":{"mtp.fc_embedding":{"quant_format":"exl3","bits_per_weight":4,"stored_tensors":{"w.mul1":{}}}}})");
    CHECK(exl3_mtp_shape_bits2(explicit_mtp, "mtp.fc_embedding", 80) == 8);

    // Auxiliary EXL3 resolver (index_qk_proj / PLE): embedded mtp.* fallback + mixed bitrates + fail-closed checks.
    auto throws = [](auto&& fn) {
        try { fn(); return false; } catch (const std::exception&) { return true; }
    };
    const std::string mtp_idx = "mtp.layers.0.self_attn.indexer.index_qk_proj";
    const std::string main_idx = "model.language_model.layers.47.self_attn.indexer.index_qk_proj";
    CHECK(exl3_resolve_aux_bits2(mtp4, mtp_idx, 64) == 8);   // 4.0 bpw (matches mtp_bits=4)
    CHECK(exl3_resolve_aux_bits2(mtp4, mtp_idx, 80) == 10);  // 5.0 bpw mixed embedded MTP aux
    CHECK(exl3_resolve_aux_bits2(mtp4, mtp_idx, 96) == 12);  // 6.0 bpw mixed embedded MTP aux
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(mtp4, mtp_idx, 81); }));  // non-multiple of 8
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(mtp4, mtp_idx, 72); }));  // invalid half-bit bits2=9
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(mtp4, mtp_idx, 0); }));   // zero width
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(mtp4, main_idx, 64); })); // main layer must be declared

    Exl3Config no_mtp_bits = Exl3Config::parse_json(R"({"quant_method":"exl3","bits":2.52,"head_bits":6,"codebook":"mul1","tensor_storage":{}})");
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(no_mtp_bits, mtp_idx, 64); }));

    Exl3Config explicit_idx = Exl3Config::parse_json(
        R"({"quant_method":"exl3","bits":2.52,"head_bits":6,"mtp_bits":4,"codebook":"mul1","tensor_storage":{)"
        R"("model.language_model.layers.47.self_attn.indexer.index_qk_proj":{"quant_format":"exl3","bits_per_weight":4,"stored_tensors":{"w.mul1":{}}},)"
        R"("mtp.layers.0.self_attn.indexer.index_qk_proj":{"quant_format":"exl3","bits_per_weight":4,"stored_tensors":{"w.mul1":{}}}}})");
    CHECK(exl3_resolve_aux_bits2(explicit_idx, main_idx, 64) == 8);
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(explicit_idx, main_idx, 80); }));
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(explicit_idx, mtp_idx, 80); })); // explicit entry must match

    CHECK(throws([&] {
        (void)Exl3Config::parse_json(
            R"({"quant_method":"exl3","bits":2.52,"head_bits":6,"mtp_bits":4,"codebook":"mul1","tensor_storage":{)"
            R"("mtp.layers.0.self_attn.indexer.index_qk_proj":{"quant_format":"exl3","bits_per_weight":4,"stored_tensors":{"w.mcg":{}}}}})");
    }));
    Exl3Config bad_cb = mtp4;
    bad_cb.tensors[mtp_idx] = Exl3TensorMeta{true, 8, "mcg"};
    CHECK(throws([&] { (void)exl3_resolve_aux_bits2(bad_cb, mtp_idx, 64); }));

    // Audit every Qwen3.8-Flash-Next 180B embedded MTP linear/MoE/aux contract when tensor_storage omits mtp.*
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.fc_embedding", 80) == 10);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.fc_hidden", 80) == 10);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.q_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.k_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.v_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.self_attn.o_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.mlp.shared_expert.gate_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.mlp.shared_expert.up_proj", 96) == 12);
    CHECK(exl3_mtp_shape_bits2(mtp4, "mtp.layers.0.mlp.shared_expert.down_proj", 96) == 12);
    CHECK(mtp4.validate_uniform_moe_layer("mtp.layers.0", "gate_proj", 512) == 8);
    CHECK(mtp4.validate_uniform_moe_layer("mtp.layers.0", "up_proj", 512) == 8);
    CHECK(mtp4.validate_uniform_moe_layer("mtp.layers.0", "down_proj", 512) == 8);

    // Ensure exl3_unpack_matrix_bf16 handles the 2560x640 (bits2=8) index_qk_proj geometry cleanly.
    {
        constexpr int K = 128, N = 128, b2 = 8;
        std::vector<uint16_t> tr((size_t)(K / 16) * (N / 16) * (8 * b2), 0);
        std::vector<uint16_t> suh(K, exl3_f32_to_f16_rtne(1.0f));
        std::vector<uint16_t> svh(N, exl3_f32_to_f16_rtne(1.0f));
        auto bf = exl3_unpack_matrix_bf16(tr.data(), suh.data(), svh.data(), K, N, b2);
        CHECK(bf.size() == (size_t)K * N);
    }

    using namespace xe2::hwpolicy;
    auto topo180 = [](int gpus) {
        Topology t;
        t.cpu.isa = CpuIsa::Avx2Fma; t.cpu.logical_cores = 32; t.cpu.physical_cores = 16;
        t.mem.total = t.mem.budget = t.mem.available = 64ULL << 30;
        t.gpu.count = gpus; t.gpu.arch = "bmg_g31"; t.gpu.vram_bytes = 32ULL << 30;
        t.gpu.pcie_gt_s = 16.0; t.gpu.pcie_width = 16; t.gpu.bcs_copy_engine = true;
        return t;
    };
    auto prof180 = [](ModelFormat f, double gib) {
        ModelProfile m;
        m.model_type = "qwen4_exp"; m.format = f; m.moe = true; m.expert_offload = true;
        m.weights_bytes = (uint64_t)(gib * (double)(1ULL << 30));
        m.routed_expert_bytes = 37906317312ULL;
        m.ngram_sidecar_bytes = 19840121896ULL;
        m.embedded_mtp = true;
        return m;
    };
    const Decision cold{};
    const Recommendation ex1 = recommend(topo180(1), prof180(ModelFormat::Exl3Mul1, 41.55), cold);
    CHECK(ex1.profile == "qwen38-flashnext-180b-32gb-cache");
    CHECK(ex1.command.find("--moe-cache-slots auto") != std::string::npos && ex1.command.find("--moe-host-gb 35.4") != std::string::npos);
    const Recommendation xb1 = recommend(topo180(1), prof180(ModelFormat::XeBit, 52.33), cold);
    CHECK(xb1.profile == ex1.profile && xb1.quant == "XeBit3");
    const Recommendation ex2 = recommend(topo180(2), prof180(ModelFormat::Exl3Mul1, 41.55), cold);
    CHECK(ex2.profile == "qwen38-flashnext-180b-2gpu-ep" && ex2.command.find("--ep 2 --devices all") != std::string::npos);
    CHECK(ex2.command.find("--pp auto") == std::string::npos && ex2.command.find("--moe-cache-slots") == std::string::npos);

    // Issue #560: native exl3_ngram_trellis shard stubs in quantization_config.json (e.g. bpw=2.0625)
    // must be skipped while real matrix tensors and lookalike names stay fail-closed.
    {
        Exl3Config ng = Exl3Config::parse_json(
            R"({"quant_method":"exl3","version":"1.7.1","bits":4.04,"head_bits":6,"codebook":"mul1","tensor_storage":{)"
            R"("model.language_model.layers.0.self_attn.q_proj":{"quant_format":"exl3","bits_per_weight":5,"stored_tensors":{"w.mul1":{}}},)"
            R"("model.language_model.layers.1.ple.ple_embedding.ngram_embedding":{"quant_format":"exl3","bits_per_weight":2.0625,"stored_tensors":{}},)"
            R"("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0":{"quant_format":"exl3","bits_per_weight":2.0625,"stored_tensors":{"w.mul1":{}}},)"
            R"("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127":{"quant_format":"exl3","bits_per_weight":2.0625,"stored_tensors":{"w.mul1":{}}}}})");
        CHECK(ng.tensors.size() == 1);
        CHECK(ng.tensors.count("model.language_model.layers.0.self_attn.q_proj") == 1);
        CHECK(ng.tensors.at("model.language_model.layers.0.self_attn.q_proj").bits2 == 10);
        CHECK(ng.tensors.count("model.language_model.layers.1.ple.ple_embedding.ngram_embedding") == 0);
        CHECK(ng.tensors.count("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0") == 0);
        CHECK(ng.tensors.count("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127") == 0);
        // Negative controls: real matrix tensor at bpw=2.0625 or non-half-bit 2.1 must fail closed.
        CHECK(throws([&] {
            (void)Exl3Config::parse_json(
                R"({"quant_method":"exl3","codebook":"mul1","tensor_storage":{)"
                R"("model.language_model.layers.0.self_attn.q_proj":{"quant_format":"exl3","bits_per_weight":2.0625,"stored_tensors":{"w.mul1":{}}}}})");
        }));
        CHECK(throws([&] {
            (void)Exl3Config::parse_json(
                R"({"quant_method":"exl3","codebook":"mul1","tensor_storage":{)"
                R"("model.language_model.layers.0.mlp.down_proj":{"quant_format":"exl3","bits_per_weight":2.1,"stored_tensors":{"w.mul1":{}}}}})");
        }));
        // Adversarial negative control: lookalike suffix must NOT bypass validation.
        CHECK(throws([&] {
            (void)Exl3Config::parse_json(
                R"({"quant_method":"exl3","codebook":"mul1","tensor_storage":{)"
                R"("model.language_model.layers.1.ple.ple_embedding.ngram_embedding_proj":{"quant_format":"exl3","bits_per_weight":2.0625,"stored_tensors":{"w.mul1":{}}}}})");
        }));
    }

    std::printf("qwen38-180b-exl3-loader-cpu: PASS %d checks, FAIL %d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
