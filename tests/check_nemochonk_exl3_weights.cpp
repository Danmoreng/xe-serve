// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual check of a real NemoChonk EXL3 checkpoint (CPU only): config, names, shapes, schema and expert bitrates; writes
// the first rows of named tensors as BF16 for a comparison with the original weights.
// Usage: check_nemochonk_exl3_weights <model_dir> [--verify-pack | out_dir rows name...]   (name = native name, or e:<block>:<expert>:w1|w2)

#include "nemochonk_exl3_variable.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>

using namespace xe2;

// Reverse the device supertile addressing independently, including the
// u16-pair swap and the two 8-lane halves. No floating-point tolerance.
static void check_packed(const NcExl3Linear& l, const uint8_t* w, const uint8_t* scales) {
    if (std::memcmp(scales, l.suh, l.K * 2) || std::memcmp(scales + l.K * 2, l.svh, l.N * 2))
        throw std::runtime_error("EXL3 scale mismatch");
    const auto* pack = reinterpret_cast<const uint32_t*>(w);
    const int b = l.bits2;
    for (int k = 0; k < l.K / 16; ++k)
        for (int n = 0; n < l.N / 16; ++n)
            for (int lane = 0; lane < 8; ++lane)
                for (int j = 0; j < b; ++j) {
                    const size_t h = (k % 8) * b + j;
                    const size_t idx = ((k / 8) * (b * 2) + h / 4) * l.N + 16 * n + lane + ((h & 2) << 2);
                    const auto src = l.trellis[(k * (l.N / 16) + n) * (8 * b) + ((lane * b + j) ^ 1)];
                    if (uint16_t(pack[idx] >> (16 * ((h & 1) ^ 1))) != src)
                        throw std::runtime_error("EXL3 trellis mismatch");
                }
}

static size_t check_expert(const SafetensorsStore& st, const NemoChonkConfig& c, const std::string& base,
                           bool variable, bool verify, std::vector<uint8_t>& buf) {
    const int L = c.expert_latent_dim, I = c.expert_hidden_dim;
    const auto u = nc_exl3_linear(st, base + "w1", L, I, true);
    const auto d = nc_exl3_linear(st, base + "w2", I, L, true);
    const size_t w1 = exl3_supertile_words(L, I, u.bits2) * 4;
    const size_t w2 = exl3_supertile_words(I, L, d.bits2) * 4;
    const size_t scales = (size_t)(I + L) * 2;
    const size_t bytes = w1 + w2 + 2 * scales;
    if (verify) {
        if (variable) {
            using Pool = NcExl3VariablePool;
            const NcExl3Rate r{u.bits2, d.bits2};
            buf.resize(Pool::record(r));
            auto* p = buf.data();
            Pool::pack(st, c, base, p, r);
            if (Pool::read_rate(p) != r) throw std::runtime_error("EXL3 rate mismatch");
            check_packed(u, p + Pool::w_off, p + Pool::header);
            check_packed(d, p + Pool::w_off + w1, p + Pool::header + scales);
        } else {
            buf.resize(bytes);
            auto* p = buf.data();
            nc_exl3_pack_expert(st, c, base, p, p + w1, p + w1 + scales, p + w1 + scales + w2, u.bits2, d.bits2);
            check_packed(u, p, p + w1);
            check_packed(d, p + w1 + scales, p + w1 + scales + w2);
        }
    }
    return bytes;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1];
    const NemoChonkConfig c = NemoChonkConfig::from_dir(dir);
    if (!c.exl3_mul1) throw std::runtime_error("not an EXL3 checkpoint");
    SafetensorsStore st;
    st.open_dir(dir);
    nc_exl3_attach_dense(st, c);
    std::vector<NemoChonkTensorInfo> infos;
    for (const auto& kv : st.tensors()) infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    const NemoChonkSchemaReport rep = nemochonk_validate_schema(c, infos);
    const auto layers = nc_exl3_stage_moe_layers(c, 0, c.num_blocks(), rep.has_mtp);
    const bool verify = argc == 3 && std::string(argv[2]) == "--verify-pack";
    size_t bytes = 0;
    int mixed = 0;
    std::vector<uint8_t> buf;
    for (const auto& layer : layers) {
        const auto y = nc_exl3_expert_layout_for_layer(st, c, layer.hf_prefix);
        mixed += y.variable();
        for (int e = 0; e < c.num_experts; ++e)
            bytes += check_expert(st, c, nc_exl3_expert_base(layer.hf_prefix, e), y.variable(), verify, buf);
    }
    std::printf("blocks=%d gdp=%d dsa=%d moe=%d mtp=%d tensors=%zu variable_layers=%d expert_bytes=%zu verified=%s\n",
                c.num_blocks(), c.num_gdp_layers, c.num_dsa_layers, c.num_moe_layers, (int)rep.has_mtp,
                rep.required_tensors, mixed, bytes, verify ? "bit-exact" : "schema");
    const int rows = argc > 3 ? std::atoi(argv[3]) : 0;
    for (int a = 4; a < argc; ++a) {
        const std::string n = argv[a];
        std::vector<uint16_t> v;
        size_t cols = 0;
        if (n.rfind("e:", 0) == 0) {
            int b = 0, e = 0, p = 0;
            if (std::sscanf(n.c_str(), "e:%d:%d:w%d", &b, &e, &p) != 3) return 2;
            const int L = c.expert_latent_dim, I = c.expert_hidden_dim, K = p == 1 ? L : I, N = p == 1 ? I : L;
            if ((p != 1 && p != 2) || e < 0 || e >= c.num_experts) return 2;
            const auto it = std::find_if(layers.begin(), layers.end(), [b](const auto& l) { return l.layer_tag == b; });
            if (it == layers.end()) return 2;
            const auto base = nc_exl3_expert_base(it->hf_prefix, e) + "w" + std::to_string(p);
            const auto l = nc_exl3_linear(st, base, K, N, true);
            v = exl3_unpack_matrix_bf16(l.trellis, l.suh, l.svh, K, N, l.bits2);
            cols = K;
        } else {
            const TensorView tv = st.get(n);
            if (tv.dtype != "BF16") throw std::runtime_error(n + " is not BF16");
            cols = (tv.nbytes / 2) / (size_t)tv.shape[0];
            v.resize(tv.nbytes / 2);
            st.read_tensor(tv, v.data());
        }
        const size_t keep = std::min<size_t>((size_t)rows, v.size() / cols) * cols;
        std::ofstream(std::string(argv[2]) + "/" + n, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), (std::streamsize)keep * 2);
    }
    return 0;
}
