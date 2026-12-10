// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU reference greedy generation for a NemotronH xebit4_mixed checkpoint (no GPU). It runs the model one token at a
// time in double precision on the dequantized checkpoint weights and rounds to BF16 exactly where the GPU engine
// (src/nemotron_h_model.cpp) stores a BF16 buffer, so its token ids are the oracle for the engine's greedy ndiff.
// Block math: src/nemotron_h_ref.hpp (router: route_sigmoid_topk; XeBit4 / int8 decoding: src/nemotron_h_layout.hpp).
// Prints the generated ids and, per step, the gap between the two largest logits (a small gap marks a step where
// FP32-vs-double rounding could legitimately flip the argmax).
//
//   cmake --build build --target nemotron_h_ref_generate
//   build/nemotron_h_ref_generate <model_dir> <prompt_ids.csv> <n_tokens> [threads=8] [last_logits.f32]
// The optional last argument writes the FP32 logits of the last step (same layout as xe-serve --dump-logits).
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "nemotron_h_config.hpp"
#include "nemotron_h_layout.hpp"
#include "nemotron_h_ref.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;
namespace ref = xe2::nemotron_h_ref;

static int g_threads = 8;

static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
static double bf(double v) { return bf2f(f2bf((float)v)); }  // the value a BF16 GPU buffer holds

static void parallel_for(int n, const std::function<void(int, int)>& fn) {
    std::vector<std::thread> th;
    const int T = std::max(1, std::min(g_threads, n));
    for (int t = 0; t < T; ++t) th.emplace_back([&, t] { fn((int)((int64_t)n * t / T), (int)((int64_t)n * (t + 1) / T)); });
    for (auto& x : th) x.join();
}

using Vec = std::vector<double>;

struct Model {
    NemotronHConfig c;
    SafetensorsStore st;
    std::map<int, std::vector<int8_t>> signs;
    const uint8_t* t(const std::string& n) const { return st.get(n).data; }
    double bfw(const std::string& n, size_t i) const { return bf2f(((const uint16_t*)t(n))[i]); }
};

// rmsnorm_bf16: out = bf16(x * rsqrt(mean(x^2) + eps) * w)
static Vec rmsnorm(const Model& m, const Vec& x, const std::string& w) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double r = 1.0 / std::sqrt(ss / (double)x.size() + m.c.norm_eps);
    Vec o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = bf(x[i] * r * m.bfw(w, i));
    return o;
}

// qwen4_fwht128_bf16 over `rows` rows of width K.
static Vec fwht(const Model& m, const Vec& x, int K) {
    const std::vector<int8_t>& s = m.signs.at(K);
    Vec y(x.size());
    for (size_t r0 = 0; r0 < x.size(); r0 += (size_t)K) {
        for (int b = 0; b < K; b += 128) {
            double v[128];
            for (int i = 0; i < 128; ++i) v[i] = x[r0 + (size_t)b + i] * s[(size_t)b + i];
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) { const double a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
            for (int i = 0; i < 128; ++i) y[r0 + (size_t)b + i] = bf(v[i] / std::sqrt(128.0));
        }
    }
    return y;
}

// int8_had128 linear on a rotated input: y[n] = bf16(i8_scale[n] * sum_k x[k] * i8_weight[n][k]).
static Vec i8lin(const Model& m, const std::string& name, const Vec& xr) {
    const TensorView& w = m.st.get(name + ".i8_weight");
    const int N = (int)w.shape[0], K = (int)w.shape[1];
    const int8_t* W = (const int8_t*)w.data;
    const float* sc = (const float*)m.t(name + ".i8_scale");
    Vec y((size_t)N);
    parallel_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n) {
            double acc = 0.0;
            const int8_t* row = W + (size_t)n * K;
            for (int k = 0; k < K; ++k) acc += xr[(size_t)k] * row[k];
            y[(size_t)n] = bf(acc * sc[n]);
        }
    });
    return y;
}

// One stacked XeBit4 expert matrix: t[n] = d_row[n] * sum_k x[k] * u * q (FP32-equivalent value, not rounded).
static Vec x4lin(const Model& m, const std::string& pfx, int e, const Vec& x) {
    const TensorView& q = m.st.get(pfx + ".q_pack");
    const int K = (int)q.shape[1] * 8, N = (int)q.shape[2];
    const uint32_t* Q = (const uint32_t*)q.data + (size_t)e * (K / 8) * N;
    const uint16_t* U = (const uint16_t*)m.t(pfx + ".u_pack") + (size_t)e * (K / 64) * N;
    const float* Dr = (const float*)m.t(pfx + ".d_row") + (size_t)e * N;
    Vec y((size_t)N);
    parallel_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                // xebit4_weight(...) / d_row: the integer u * (nib - 8), exact
                static constexpr int kShift[8] = {0, 8, 16, 24, 4, 12, 20, 28};
                const int nib = (int)((Q[(size_t)(k / 8) * N + n] >> kShift[k % 8]) & 0xFu) - 8;
                const int uu = (int)((U[(size_t)(k / 64) * N + n] >> (4 * ((k / 16) % 4))) & 0xFu) + 1;
                acc += x[(size_t)k] * (nib * uu);
            }
            y[(size_t)n] = acc * Dr[n];
        }
    });
    return y;
}

struct State {
    std::map<int, Vec> conv, ssm;           // per Mamba layer: conv history [(K-1) * CD] (BF16 values), SSM [H*P*N]
    std::map<int, std::vector<Vec>> k, v;   // per attention layer: per position [Hkv * D]
};

static Vec mamba(const Model& m, int l, const Vec& xn, State& s) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int I = c.mamba_inner(), CD = c.mamba_conv_dim(), H = c.mamba_num_heads, P = c.mamba_head_dim, G = c.mamba_n_groups,
              N = c.ssm_state_size, Kc = c.conv_kernel;
    const Vec zx = i8lin(m, p + "in_proj", fwht(m, xn, c.hidden_size));
    Vec& hist = s.conv[l];
    if (hist.empty()) hist.assign((size_t)(Kc - 1) * CD, 0.0);
    Vec co((size_t)CD);
    for (int ch = 0; ch < CD; ++ch) {
        double acc = m.bfw(p + "conv1d.bias", (size_t)ch);
        for (int j = 0; j < Kc - 1; ++j) acc += m.bfw(p + "conv1d.weight", (size_t)ch * Kc + j) * hist[(size_t)j * CD + ch];
        acc += m.bfw(p + "conv1d.weight", (size_t)ch * Kc + Kc - 1) * zx[(size_t)I + ch];
        co[(size_t)ch] = bf(ref::silu(acc));
    }
    for (int ch = 0; ch < CD; ++ch) {
        for (int j = 0; j < Kc - 2; ++j) hist[(size_t)j * CD + ch] = hist[(size_t)(j + 1) * CD + ch];
        hist[(size_t)(Kc - 2) * CD + ch] = zx[(size_t)I + ch];
    }
    Vec& h = s.ssm[l];
    if (h.empty()) h.assign((size_t)H * P * N, 0.0);
    Vec y((size_t)I);
    for (int hh = 0; hh < H; ++hh) {
        double dt = ref::softplus(zx[(size_t)I + CD + hh] + m.bfw(p + "dt_bias", (size_t)hh));
        dt = std::min(std::max(dt, (double)c.time_step_limit_min), (double)c.time_step_limit_max);
        const double dA = std::exp(dt * -std::exp(m.bfw(p + "A_log", (size_t)hh)));
        const int g = hh / (H / G);
        for (int pp = 0; pp < P; ++pp) {
            const double xv = co[(size_t)hh * P + pp];
            double acc = 0.0;
            for (int n = 0; n < N; ++n) {
                double& sn = h[((size_t)hh * P + pp) * N + n];
                sn = (double)(float)(sn * dA + dt * xv * co[(size_t)I + g * N + n]);  // the GPU state is FP32
                acc += sn * co[(size_t)I + G * N + g * N + n];
            }
            y[(size_t)hh * P + pp] = bf(acc + m.bfw(p + "D", (size_t)hh) * xv);
        }
    }
    const int GS = I / G;
    Vec gn((size_t)I);
    for (int g0 = 0; g0 < I; g0 += GS) {
        double ss = 0.0;
        Vec gv((size_t)GS);
        for (int i = 0; i < GS; ++i) { gv[(size_t)i] = y[(size_t)g0 + i] * ref::silu(zx[(size_t)g0 + i]); ss += gv[(size_t)i] * gv[(size_t)i]; }
        const double r = 1.0 / std::sqrt(ss / GS + c.norm_eps);
        for (int i = 0; i < GS; ++i) gn[(size_t)g0 + i] = bf(gv[(size_t)i] * r * m.bfw(p + "norm.weight", (size_t)g0 + i));
    }
    return i8lin(m, p + "out_proj", fwht(m, gn, I));
}

static Vec attention(const Model& m, int l, const Vec& xn, State& s) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, QD = c.q_dim(), KD = c.kv_dim();
    const Vec xr = fwht(m, xn, c.hidden_size);
    const Vec q = i8lin(m, p + "q_proj", xr), k = i8lin(m, p + "k_proj", xr), v = i8lin(m, p + "v_proj", xr);
    (void)QD; (void)KD;
    s.k[l].push_back(k);
    s.v[l].push_back(v);
    const auto& K = s.k[l];
    const auto& V = s.v[l];
    const double scale = 1.0 / std::sqrt((double)D);
    Vec o((size_t)Hq * D);
    for (int h = 0; h < Hq; ++h) {
        const int kh = h / (Hq / Hkv);
        Vec sc(K.size());
        double mx = -1e300;
        for (size_t t = 0; t < K.size(); ++t) {
            double d = 0.0;
            for (int i = 0; i < D; ++i) d += q[(size_t)h * D + i] * K[t][(size_t)kh * D + i];
            sc[t] = d * scale;
            mx = std::max(mx, sc[t]);
        }
        double sum = 0.0;
        for (double& x : sc) { x = std::exp(x - mx); sum += x; }
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (size_t t = 0; t < K.size(); ++t) acc += sc[t] * V[t][(size_t)kh * D + i];
            o[(size_t)h * D + i] = bf(acc / sum);
        }
    }
    return i8lin(m, p + "o_proj", fwht(m, o, c.q_dim()));
}

static Vec moe(const Model& m, int l, const Vec& xn) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int H = c.hidden_size, E = c.n_routed_experts, Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad;
    std::vector<float> logits((size_t)E);
    for (int e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int i = 0; i < H; ++i) acc += xn[(size_t)i] * m.bfw(p + "gate.weight", (size_t)e * H + i);
        logits[(size_t)e] = (float)acc;
    }
    const ref::RouterChoice rc = ref::route_sigmoid_topk(logits.data(), (const float*)m.t(p + "gate.e_score_correction_bias"), E,
                                                         c.top_k, c.norm_topk_prob, c.routed_scaling_factor);
    const Vec xr = fwht(m, xn, H);
    Vec sa = i8lin(m, p + "shared_experts.up_proj", xr);
    for (double& v : sa) v = bf(ref::relu2(v));
    const Vec sh = i8lin(m, p + "shared_experts.down_proj", fwht(m, sa, c.shared_intermediate_size));
    Vec acc((size_t)H, 0.0);
    for (size_t k = 0; k < rc.experts.size(); ++k) {
        const int e = rc.experts[k];
        const Vec u = x4lin(m, p + "experts.up_proj", e, xr);
        Vec a((size_t)Kp, 0.0);
        for (int i = 0; i < Ie; ++i) a[(size_t)i] = bf(ref::relu2(u[(size_t)i]));
        const Vec dn = x4lin(m, p + "experts.down_proj", e, fwht(m, a, Kp));
        for (int n = 0; n < H; ++n) acc[(size_t)n] += bf(dn[(size_t)n]) * (double)rc.weights[k];
    }
    Vec out((size_t)H);
    for (int n = 0; n < H; ++n) out[(size_t)n] = bf(acc[(size_t)n] + sh[(size_t)n]);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <model_dir> <prompt_ids.csv> <n_tokens> [threads] [last_logits.f32]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int n_gen = std::atoi(argv[3]);
    if (argc > 4) g_threads = std::atoi(argv[4]);
    Model m;
    {
        std::ifstream in(dir + "/config.json");
        m.c = parse_nemotron_h_config(JsonParser::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())));
    }
    if (m.c.quant != NemotronHQuant::XeBit4Mixed) { std::fprintf(stderr, "only xebit4_mixed\n"); return 2; }
    m.st.open_dir(dir);
    {
        std::map<std::string, NemotronHTensorInfo> inv;
        for (const auto& kv : m.st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};
        (void)validate_nemotron_h_tensors(m.c, inv);
    }
    for (const auto& kv : m.c.hadamard_sign_sha256) m.signs[kv.first] = make_hadamard_signs(kv.first, 101, kv.second, true);
    std::vector<int> prompt;
    {
        std::ifstream in(argv[2]);
        std::string tok;
        while (std::getline(in, tok, ',')) if (!tok.empty()) prompt.push_back(std::stoi(tok));
    }
    const int H = m.c.hidden_size, V = m.c.vocab_size;
    State s;
    std::vector<int> seq = prompt, gen;
    std::vector<double> gaps;
    for (size_t pos = 0; gen.size() < (size_t)n_gen; ++pos) {
        const int tok = seq[pos];
        Vec hidden((size_t)H);
        for (int i = 0; i < H; ++i) hidden[(size_t)i] = m.bfw("backbone.embeddings.weight", (size_t)tok * H + i);
        Vec delta;
        for (int l = 0; l < m.c.num_layers; ++l) {
            if (l > 0) for (int i = 0; i < H; ++i) hidden[(size_t)i] = bf(hidden[(size_t)i] + delta[(size_t)i]);
            const Vec xn = rmsnorm(m, hidden, "backbone.layers." + std::to_string(l) + ".norm.weight");
            switch (m.c.layers[(size_t)l]) {
            case NemotronHLayer::Mamba: delta = mamba(m, l, xn, s); break;
            case NemotronHLayer::Attention: delta = attention(m, l, xn, s); break;
            case NemotronHLayer::Moe: delta = moe(m, l, xn); break;
            }
        }
        if (pos + 1 < seq.size()) continue;  // prompt token: only the state matters
        for (int i = 0; i < H; ++i) hidden[(size_t)i] = bf(hidden[(size_t)i] + delta[(size_t)i]);
        const Vec xn = rmsnorm(m, hidden, "backbone.norm_f.weight");
        std::vector<double> logit((size_t)V);
        const uint16_t* W = (const uint16_t*)m.t("lm_head.weight");
        parallel_for(V, [&](int a, int b) {
            for (int v = a; v < b; ++v) {
                double acc = 0.0;
                for (int i = 0; i < H; ++i) acc += xn[(size_t)i] * bf2f(W[(size_t)v * H + i]);
                logit[(size_t)v] = acc;
            }
        });
        int best = 0;
        for (int v = 1; v < V; ++v) if (logit[(size_t)v] > logit[(size_t)best]) best = v;
        double second = -1e300;
        for (int v = 0; v < V; ++v) if (v != best) second = std::max(second, logit[(size_t)v]);
        gen.push_back(best);
        gaps.push_back(logit[(size_t)best] - second);
        seq.push_back(best);
        std::fprintf(stderr, "step %zu: %d (gap %.4f)\n", gen.size(), best, gaps.back());
        if (argc > 5 && gen.size() == (size_t)n_gen) {
            std::vector<float> f(logit.begin(), logit.end());
            std::ofstream(argv[5], std::ios::binary).write((const char*)f.data(), (std::streamsize)(f.size() * 4));
        }
    }
    std::printf("[ref tokens]");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n[ref top1-top2 gap]");
    for (double g : gaps) std::printf(" %.3f", g);
    std::printf("\n");
    return 0;
}
