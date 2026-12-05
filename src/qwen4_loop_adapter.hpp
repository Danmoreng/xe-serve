#pragma once
#include "json_mini.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Pure C++20 SHA-256 for fail-closed adapter integrity verification (no OpenSSL dependency).
inline std::string sha256_file_hex(const std::string& path) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
                   ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=H[0], b=H[1], c=H[2], d=H[3], e=H[4], f=H[5], g=H[6], h=H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h;
    };

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("LoopAdapter: cannot open " + path);
    uint8_t buf[65536], tail[128];
    size_t tail_len = 0;
    uint64_t total_bytes = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf), sizeof(buf));
        size_t n = (size_t)ifs.gcount();
        total_bytes += n;
        size_t off = 0;
        if (tail_len > 0) {
            size_t need = 64 - tail_len;
            size_t take = n < need ? n : need;
            std::memcpy(tail + tail_len, buf, take);
            tail_len += take;
            off += take;
            if (tail_len == 64) { compress(tail); tail_len = 0; }
        }
        while (off + 64 <= n) { compress(buf + off); off += 64; }
        if (off < n) {
            tail_len = n - off;
            std::memcpy(tail, buf + off, tail_len);
        }
    }
    tail[tail_len++] = 0x80;
    size_t pad_blocks = (tail_len <= 56) ? 64 : 128;
    std::memset(tail + tail_len, 0, pad_blocks - tail_len - 8);
    uint64_t total_bits = total_bytes * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks - 8 + i] = (uint8_t)((total_bits >> (56 - 8 * i)) & 0xFFu);
    }
    compress(tail);
    if (pad_blocks == 128) compress(tail + 64);

    char hex[65];
    for (int i = 0; i < 8; ++i) std::snprintf(hex + 8 * i, 9, "%08x", H[i]);
    return std::string(hex, 64);
}

struct Q4LoopHostBundle {
    int num_passes = 1;
    int core_start = 12;
    int core_end = 28;
    bool sushi_compat = false;
    std::string sha256;
    std::array<int, 4> mixer_layers = {15, 19, 23, 27};

    // Shared weights
    std::vector<uint16_t> entry_a_t; // [16384, 128] BF16
    std::vector<uint16_t> entry_b_t; // [128, 8192]  BF16
    std::vector<float> norm_a;       // [8192] F32
    std::vector<float> norm_s;       // [8192] F32

    struct MixerShared {
        std::vector<uint16_t> mix_a_t; // [8192, 128] BF16
        std::vector<uint16_t> mix_b_t; // [128, 8192] BF16
        std::vector<float> norm;       // [8192] F32
    };
    std::array<MixerShared, 4> mixers;

    struct PassGates {
        std::vector<float> gs_tanh;                         // [8192] F32
        std::vector<float> gm_tanh;                         // [8192] F32
        std::array<std::vector<float>, 4> gamma_tanh;       // [8192] F32
        std::array<std::vector<float>, 4> one_plus_dkappa;  // [8192] F32
    };
    std::vector<PassGates> extra_passes; // size = num_passes - 1 (index 0 => pass 1)
};

inline Q4LoopHostBundle load_qwen4_loop_bundle_host(const std::string& dir, int expected_depth,
                                                    bool zero_gates_control = false) {
    if (expected_depth < 1 || expected_depth > 3) {
        throw std::runtime_error("LoopAdapter: --loop-depth must be 1, 2, or 3 (got " + std::to_string(expected_depth) + ")");
    }
    Q4LoopHostBundle b;
    b.num_passes = expected_depth;
    if (expected_depth == 1) return b;

    const std::string json_path = dir + "/loop_adapter_mlx.json";
    const std::string st_path   = dir + "/loop_adapter_mlx.safetensors";

    std::ifstream jf(json_path);
    if (!jf) throw std::runtime_error("LoopAdapter: missing metadata file " + json_path);
    std::stringstream ss;
    ss << jf.rdbuf();
    JsonVal meta = JsonParser::parse(ss.str());

    auto req_str = [&](const char* k, const std::string& exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::String || meta.at(k).as_str() != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k + " (expected " + exp + ")");
        }
    };
    auto req_int = [&](const char* k, int64_t exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::Number || meta.at(k).as_int(-999999) != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k + " (expected " + std::to_string(exp) + ")");
        }
    };
    auto req_bool = [&](const char* k, bool exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::Bool || meta.at(k).as_bool(!exp) != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k);
        }
    };

    req_str("format", "mlx_serve_looped_qwen4_exp_v1");
    req_int("core_start", 12);
    req_int("core_end", 28);
    req_int("hc_count", 4);
    req_int("hidden_size", 2048);
    req_str("mixer_source", "core_exit");
    req_str("s_hat_mode", "rms_match");
    req_bool("delta_rms_match", true);
    req_int("coda_lora_layers", 0);
    req_bool("has_dflash_bridges", false);
    req_str("dtype", "bfloat16");

    if (!meta.has("loop_cd_omega") || std::fabs(meta.at("loop_cd_omega").as_double(1.0)) > 1e-12) {
        throw std::runtime_error("LoopAdapter: loop_cd_omega != 0.0 is unsupported in this build");
    }
    if (!meta.has("num_passes") || meta.at("num_passes").as_int(-1) != expected_depth) {
        throw std::runtime_error("LoopAdapter: bundle num_passes=" + std::to_string(meta.has("num_passes") ? meta.at("num_passes").as_int(-1) : -1) +
                                 " does not match --loop-depth " + std::to_string(expected_depth) +
                                 " (T=2 and T=3 bundles are not interchangeable)");
    }
    if (!meta.has("mixer_layers") || meta.at("mixer_layers").type != JsonVal::Array || meta.at("mixer_layers").arr.size() != 4) {
        throw std::runtime_error("LoopAdapter: mixer_layers must be [15, 19, 23, 27]");
    }
    for (int i = 0; i < 4; ++i) {
        if (meta.at("mixer_layers").arr[i].as_int(-1) != b.mixer_layers[i]) {
            throw std::runtime_error("LoopAdapter: mixer_layers must be [15, 19, 23, 27]");
        }
    }
    b.sushi_compat = meta.has("sushi_compat") && meta.at("sushi_compat").as_bool(false);

    if (!meta.has("sha256") || meta.at("sha256").type != JsonVal::String || meta.at("sha256").as_str().size() != 64) {
        throw std::runtime_error("LoopAdapter: missing valid 64-hex sha256 in metadata JSON");
    }
    b.sha256 = sha256_file_hex(st_path);
    if (b.sha256 != meta.at("sha256").as_str()) {
        throw std::runtime_error("LoopAdapter: SHA-256 mismatch on " + st_path +
                                 " (computed " + b.sha256 + ", expected " + meta.at("sha256").as_str() + ")");
    }

    SafetensorsStore st;
    st.open_file(st_path);
    const int64_t expected_tensors = meta.has("tensor_count") ? meta.at("tensor_count").as_int(-1) : -1;
    if (expected_tensors <= 0 || (int64_t)st.num_tensors() != expected_tensors) {
        throw std::runtime_error("LoopAdapter: tensor_count mismatch (safetensors=" + std::to_string(st.num_tensors()) +
                                 ", json=" + std::to_string(expected_tensors) + ")");
    }
    const size_t expected_exact = 16u + (size_t)(expected_depth - 1) * (b.sushi_compat ? 10u : 19u);
    if (st.num_tensors() != expected_exact) {
        throw std::runtime_error("LoopAdapter: unexpected tensor count " + std::to_string(st.num_tensors()) +
                                 " (expected " + std::to_string(expected_exact) + "; LoRA tensors are unsupported)");
    }

    auto copy_bf16 = [&](const std::string& key, int64_t r, int64_t c) -> std::vector<uint16_t> {
        if (!st.has(key)) throw std::runtime_error("LoopAdapter: missing tensor " + key);
        const auto& tv = st.get(key);
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[0] != r || tv.shape[1] != c || tv.nbytes != (size_t)(r * c * 2)) {
            throw std::runtime_error("LoopAdapter: shape/dtype mismatch on " + key);
        }
        std::vector<uint16_t> out((size_t)(r * c));
        std::memcpy(out.data(), tv.data, tv.nbytes);
        return out;
    };
    auto copy_f32_4x2048 = [&](const std::string& key) -> std::vector<float> {
        if (!st.has(key)) throw std::runtime_error("LoopAdapter: missing tensor " + key);
        const auto& tv = st.get(key);
        if (tv.dtype != "F32" || tv.shape.size() != 2 || tv.shape[0] != 4 || tv.shape[1] != 2048 || tv.nbytes != 8192u * 4u) {
            throw std::runtime_error("LoopAdapter: shape/dtype mismatch on " + key);
        }
        std::vector<float> out(8192);
        std::memcpy(out.data(), tv.data, tv.nbytes);
        return out;
    };

    b.entry_a_t = copy_bf16("workspace_entry.entry_a_t", 16384, 128);
    b.entry_b_t = copy_bf16("workspace_entry.entry_b_t", 128, 8192);
    b.norm_a    = copy_f32_4x2048("workspace_entry.norm_a.weight");
    b.norm_s    = copy_f32_4x2048("workspace_entry.norm_s.weight");

    for (int mi = 0; mi < 4; ++mi) {
        const std::string pref = "mixer." + std::to_string(b.mixer_layers[mi]) + ".";
        b.mixers[mi].mix_a_t = copy_bf16(pref + "mix_a_t", 8192, 128);
        b.mixers[mi].mix_b_t = copy_bf16(pref + "mix_b_t", 128, 8192);
        b.mixers[mi].norm    = copy_f32_4x2048(pref + "norm.weight");
    }

    b.extra_passes.resize((size_t)(expected_depth - 1));
    for (int p = 1; p < expected_depth; ++p) {
        auto& pg = b.extra_passes[(size_t)(p - 1)];
        const std::string pp = "pass." + std::to_string(p) + ".";
        pg.gs_tanh = copy_f32_4x2048(pp + "workspace_entry.gs_tanh");
        pg.gm_tanh = copy_f32_4x2048(pp + (b.sushi_compat ? "workspace_entry.gm" : "workspace_entry.gm_tanh"));
        for (int mi = 0; mi < 4; ++mi) {
            const std::string mp = pp + "mixer." + std::to_string(b.mixer_layers[mi]) + ".";
            pg.gamma_tanh[mi]      = copy_f32_4x2048(mp + (b.sushi_compat ? "gamma" : "gamma_tanh"));
            pg.one_plus_dkappa[mi] = copy_f32_4x2048(mp + (b.sushi_compat ? "one_plus_dkappa" : "one_plus_dkappa_tanh"));
        }
        if (zero_gates_control) {
            std::fill(pg.gs_tanh.begin(), pg.gs_tanh.end(), 0.0f);
            std::fill(pg.gm_tanh.begin(), pg.gm_tanh.end(), 0.0f);
            for (int mi = 0; mi < 4; ++mi) {
                std::fill(pg.gamma_tanh[mi].begin(), pg.gamma_tanh[mi].end(), 0.0f);
                std::fill(pg.one_plus_dkappa[mi].begin(), pg.one_plus_dkappa[mi].end(), 1.0f);
            }
        }
    }
    return b;
}

struct Q4LoopGpuWeights {
    bool enabled = false;
    int num_passes = 1;
    bool zero_gates = false;
    std::string sha256;

    void* entry_a_t = nullptr; // [16384, 128] BF16
    void* entry_b_t = nullptr; // [128, 8192]  BF16
    void* norm_a    = nullptr; // [8192] F32
    void* norm_s    = nullptr; // [8192] F32

    struct MixerGpu {
        void* mix_a_t = nullptr;
        void* mix_b_t = nullptr;
        void* norm    = nullptr;
    };
    std::array<MixerGpu, 4> mixers{};

    struct PassGpu {
        void* gs_tanh = nullptr;
        void* gm_tanh = nullptr;
        std::array<void*, 4> gamma_tanh{};
        std::array<void*, 4> one_plus_dkappa{};
    };
    std::vector<PassGpu> extra_passes;

    static int mixer_index(int layer_idx) {
        switch (layer_idx) {
            case 15: return 0;
            case 19: return 1;
            case 23: return 2;
            case 27: return 3;
            default: return -1;
        }
    }
};

} // namespace xe2
