// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// The Nano BF16 checkpoint stores the original FastConformer names, not
// Transformers' renamed in-memory views. Load only the generative branch.
// The alignment / CTC heads are unnecessary for microphone captions.
#include "cohere_asr.hpp"
#include "cohere_asr_config.hpp"
#include "cohere_asr_features.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"

#include <utility>

namespace xe2 {
namespace {
using std::string;
using std::to_string;
using std::vector;
using BF = uint16_t;
using Ptr = BF*;
using Kernel = ze_kernel_handle_t;
constexpr int encoder_dim = 768, decoder_dim = 1024;
constexpr int max_frames = CohereAsrNano::max_samples / 160;
constexpr int max_rows = (max_frames + 7) / 8;
constexpr int max_steps = 224 + 6;
static_assert(max_rows <= 240 && max_steps <= 240); // local softmax capacity
constexpr float epsilon = 2.44140625e-10f;

struct Arena {
    L0Runtime& rt;
    vector<std::pair<void*, size_t>> blocks;
    size_t bytes = 0, available = 0;
    Ptr cur = nullptr;

    explicit Arena(L0Runtime& r) : rt(r) { blocks.reserve(40); }
    Ptr alloc(size_t count) {
        count = (count + 63) & ~size_t{63};
        if (count > available) {
            if (blocks.size() == blocks.capacity())
                throw std::runtime_error("Cohere: device allocation budget exceeded");
            size_t n = std::max<size_t>(count * 2, 32u << 20);
            cur = static_cast<Ptr>(rt.alloc_device(n));
            blocks.emplace_back(cur, n);
            available = n / 2;
            bytes += n;
        }
        auto p = cur;
        cur += count;
        available -= count;
        return p;
    }
    ~Arena() {
        try {
            rt.sync();
            for (auto& [p, n] : blocks) rt.free_device(p, n);
        } catch (...) {
            // Device loss. L0Runtime owns any surviving allocations.
        }
    }
};

struct Linear {
    Ptr w{}, b{};
    int out{}, in{};
};
struct FeedForward {
    Ptr norm{};
    Linear gate_up, down;
};
struct Attention {
    Ptr norm{}, qn{}, kn{};
    Linear q, k, v, o;
    Ptr keys{}, values{};
};
struct Encoder {
    FeedForward ff1, ff2;
    Attention self;
    Ptr norm{}, dw{}, bias{}, mean{}, var{}, gamma{}, beta{};
    Linear expand, project;
};
struct Decoder {
    Attention self, cross;
    FeedForward ff;
};

// Shape and byte counts are checked together before any H2D. Only the
// known tensors are uploaded. Stack the two FFN projections for one GEMM.
struct Loader {
    Arena& mem;
    SafetensorsStore st;
    using Shape = std::initializer_list<int64_t>;

    Loader(Arena& arena, const string& file) : mem(arena) { st.open_file(file); }
    Ptr get(const string& key, Shape shape, const string& next = {}) {
        size_t count = 1;
        for (auto extent : shape) count *= size_t(extent);
        auto validate = [&](const string& name) -> const TensorView& {
            const auto& t = st.get(name);
            if (t.dtype != "BF16" || t.nbytes != count * 2 || !t.data ||
                !std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
                throw std::invalid_argument("Cohere: missing or mis-shaped tensor " + name);
            return t;
        };
        auto& t = validate(key);
        const auto* second = next.empty() ? nullptr : &validate(next);
        Ptr ptr = mem.alloc(second ? count * 2 : count);
        L0Runtime::DmaUnwindGuard guard(mem.rt);
        mem.rt.h2d(ptr, t.data, t.nbytes);
        if (second) mem.rt.h2d(ptr + count, second->data, second->nbytes);
        mem.rt.sync();
        return ptr;
    }
    Linear linear(const string& name, int out, int in, bool bias = false, int rank = 2) {
        auto w = rank == 2   ? get(name + ".weight", {out, in})
                 : rank == 3 ? get(name + ".weight", {out, in, 1})
                             : get(name + ".weight", {out, in, 1, 1});
        return {w, bias ? get(name + ".bias", {out}) : nullptr, out, in};
    }
    FeedForward ff(const string& name, const string& norm, bool enc) {
        int d = enc ? encoder_dim : decoder_dim, inner = 3 * d;
        auto pair = [&](const string& suffix, Shape shape) {
            return get(name + "gate_proj." + suffix, shape, name + "up_proj." + suffix);
        };
        return {get(norm + ".weight", {d}),
                {pair("weight", {inner, d}), enc ? pair("bias", {inner}) : nullptr, 2 * inner, d},
                linear(name + "down_proj", d, inner, enc)};
    }
    Attention attention(const string& name, const string& norm, bool enc, bool cross = false) {
        const int d = enc ? encoder_dim : decoder_dim;
        const int kv = enc || cross ? d : d / 2;
        Attention a;
        a.norm = get(norm + ".weight", {d});
        a.qn = get(name + "q_norm.weight", {d / 8});
        a.kn = get(name + "k_norm.weight", {d / 8});
        a.q = linear(name + (enc ? "linear_q" : "q_proj"), d, d);
        a.k = linear(name + (enc ? "linear_k" : "k_proj"), kv, d);
        a.v = linear(name + (enc ? "linear_v" : "v_proj"), kv, d);
        a.o = linear(name + (enc ? "linear_out" : "o_proj"), d, d, enc);
        if (!enc) {
            a.keys = mem.alloc((cross ? max_rows : max_steps) * kv);
            a.values = mem.alloc((cross ? max_rows : max_steps) * kv);
        }
        return a;
    }
    void encoder(Encoder& l, const string& p) {
        l.ff1 = ff(p + "feed_forward1.", p + "norm_feed_forward1", true);
        l.ff2 = ff(p + "feed_forward2.", p + "norm_feed_forward2", true);
        l.self = attention(p + "self_attn.", p + "norm_self_att", true);
        l.norm = get(p + "norm_conv.weight", {768});
        l.expand = linear(p + "conv.pointwise_conv1", 1536, 768, true, 3);
        l.project = linear(p + "conv.pointwise_conv2", 768, 768, true, 3);
        l.dw = get(p + "conv.depthwise_conv.weight", {768, 1, 9});
        l.bias = get(p + "conv.depthwise_conv.bias", {768});
        l.mean = get(p + "conv.batch_norm.running_mean", {768});
        l.var = get(p + "conv.batch_norm.running_var", {768});
        l.gamma = get(p + "conv.batch_norm.weight", {768});
        l.beta = get(p + "conv.batch_norm.bias", {768});
    }
    void decoder(Decoder& l, const string& p) {
        l.self = attention(p + "self_attention.", p + "self_norm", false);
        l.cross = attention(p + "cross_attention.", p + "cross_norm", false, true);
        l.ff = ff(p + "ffn.", p + "ffn_norm", false);
    }
};
} // namespace

struct CohereAsrNano::Impl {
    L0Runtime& rt;
    Arena mem;
    cohere::Vocabulary vocabulary;
    cohere::LogMel features;
    Encoder encoder[24];
    Decoder decoder[4];
    Ptr filters[3]{}, biases[3]{};
    Linear pointwise[2], pre, bridge;
    Ptr encoder_norm{}, decoder_norm{}, embeddings{}, zeros{};
    Ptr mel{}, image{}, temp{}, x{}, norm{}, q{}, k{}, v{}, y{}, out{}, gu{}, act{};
    Ptr rope96{}, rope128{};
    int *bounds{}, *top_ids{}, *token{};
    float *logits{}, *top_values{};
    Kernel gemm{}, gemm2d{}, gemv{}, rms{}, silu{}, residual{}, attn96{}, attn128{}, qk{}, head{}, argmax{};
    Kernel subsample{}, activate{}, glu{}, conv{};

    Impl(L0Runtime& r, Modules m, const std::filesystem::path& path)
        : rt(r), mem(r), vocabulary(cohere::read(path / "tokenizer.json")) {
        cohere::validate(cohere::read(path / "config.json"), cohere::read(path / "processor_config.json"));
        gemm = rt.get_kernel(m.mod_vis_, "vis_gemm_bf16_bias");
        gemm2d = rt.get_kernel(m.mod_vis_, "vis_gemm_bf16_bias_2d");
        gemv = rt.get_kernel(m.mod_q4_128_, "qwen4_bf16_gemv_s8_m1");
        rms = rt.get_kernel(m.mod_mcpo_, "mcpo_rmsnorm_plain_bf16");
        silu = rt.get_kernel(m.mod_ops_, "silu_mul_bf16");
        head = rt.get_kernel(m.mod_ops_, "lm_head_bf16_gemv_softcap");
        argmax = rt.get_kernel(m.mod_ops_, "argmax_reduce_stage2");
        attn96 = rt.get_kernel(m.muse, "mg_vis_attn_xmx_d96_bf16");
        attn128 = rt.get_kernel(m.mod_mcpo_, "cohere_decode_attention_bf16");
        qk = rt.get_kernel(m.mod_mcpo_, "cohere_qk_norm_rope_bf16");
        subsample = rt.get_kernel(m.mod_mcpo_, "cohere_subsample_bf16");
        activate = rt.get_kernel(m.mod_mcpo_, "cohere_subsample_silu_bf16");
        glu = rt.get_kernel(m.mod_mcpo_, "cohere_glu_bf16");
        conv = rt.get_kernel(m.mod_mcpo_, "cohere_conformer_conv_bf16");
        residual = rt.get_kernel(m.mod_mcpo_, "cohere_residual_bf16");

        Loader weights(mem, (path / "model.safetensors").string());
        const string prefix = "encoder.pre_encode.conv.";
        for (int i = 0; i < 3; i++) {
            const string name = prefix + to_string(i == 0 ? 0 : 3 * i - 1);
            filters[i] = weights.get(name + ".weight", {256, 1, 3, 3});
            biases[i] = weights.get(name + ".bias", {256});
            if (i) pointwise[i - 1] = weights.linear(prefix + to_string(3 * i), 256, 256, true, 4);
        }
        pre = weights.linear("encoder.pre_encode.out", 768, 4096, true);
        for (int i = 0; i < 24; i++) weights.encoder(encoder[i], "encoder.layers." + to_string(i) + ".");
        encoder_norm = weights.get("encoder.final_norm.weight", {768});
        const string dec = "transf_decoder._decoder.";
        bridge = weights.linear(dec + "encoder_bridge", 1024, 768);
        embeddings = weights.get(dec + "embedding.token_embedding.weight", {cohere::vocabulary, 1024});
        for (int i = 0; i < 4; i++) weights.decoder(decoder[i], dec + "layers." + to_string(i) + ".");
        decoder_norm = weights.get(dec + "final_norm.weight", {1024});

        zeros = mem.alloc(6144);
        rt.memset_zero(zeros, 6144 * 2);
        mel = mem.alloc(max_frames * 128);
        image = mem.alloc(((max_frames + 1) / 2) * 64 * 256);
        temp = mem.alloc(((max_frames + 3) / 4) * 32 * 256);
        for (auto p : {&x, &norm, &q, &k, &v, &y, &out}) *p = mem.alloc(max_rows * 1024);
        gu = mem.alloc(max_rows * 4608);
        act = mem.alloc(max_rows * 2304);
        bounds = reinterpret_cast<int*>(mem.alloc(4));
        top_ids = reinterpret_cast<int*>(mem.alloc(4096));
        top_values = reinterpret_cast<float*>(mem.alloc(4096));
        token = reinterpret_cast<int*>(mem.alloc(2));
        logits = reinterpret_cast<float*>(mem.alloc(cohere::vocabulary * 2));
        rope96 = init_rope(96, max_rows);
        rope128 = init_rope(128, max_steps);
    }

    Ptr init_rope(int d, int n) {
        vector<BF> table(n * d);
        for (int i = 0; i < d / 2; ++i) {
            float freq = std::pow(10000.f, -2.f * i / d);
            for (int t = 0; t < n; ++t) {
                table[t * d + i] = cohere::bf16(std::cos(t * freq));
                table[t * d + i + d / 2] = cohere::bf16(std::sin(t * freq));
            }
        }
        auto p = mem.alloc(table.size());
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(p, table.data(), table.size() * 2);
        rt.sync();
        return p;
    }
    void linear(const Linear& w, Ptr src, Ptr dst, int rows) {
        if (rows == 1 && !w.b) {
            rt.launch(gemv, w.out, 1, 1, 128, 1, 1, src, w.w, dst, w.out, w.in);
        } else {
            const int tile = rows >= 32 ? 128 : 64;
            rt.launch(rows >= 32 ? gemm2d : gemm, (w.out + tile - 1) / tile, (rows + tile - 1) / tile, 1, 128,
                      1, 1, src, w.w, w.b ? w.b : zeros, dst, rows, w.out, w.in, 0);
        }
    }
    void normalize(Ptr scale, int rows, int width) {
        rt.launch(rms, rows, 1, 1, 256, 1, 1, x, scale, norm, rows, width, epsilon);
    }
    void rot(Ptr src, Ptr weight, int rows, int heads, int width, int pos) {
        rt.launch(qk, heads, rows, 1, 16, 1, 1, src, weight, width == 96 ? rope96 : rope128, width, pos,
                  epsilon);
    }
    void add(int rows, int width, float scale = 1.f) {
        rt.launch(residual, rows * (width / 256), 1, 1, 256, 1, 1, x, out, scale);
    }
    void mlp(const FeedForward& ff, int rows, float scale) {
        const int d = ff.gate_up.in, inner = ff.down.in;
        normalize(ff.norm, rows, d);
        linear(ff.gate_up, norm, gu, rows);
        rt.launch(silu, (inner + 2047) / 2048, rows, 1, 256, 1, 1, gu, act, inner);
        linear(ff.down, act, out, rows);
        add(rows, d, scale);
    }
    void conformer(const Encoder& l, int rows) {
        mlp(l.ff1, rows, .5f);
        const auto& a = l.self;
        normalize(a.norm, rows, 768);
        linear(a.q, norm, q, rows);
        linear(a.k, norm, k, rows);
        linear(a.v, norm, v, rows);
        rot(q, a.qn, rows, 8, 96, 0);
        rot(k, a.kn, rows, 8, 96, 0);
        // Same layout as the Muse vision encoder. One segment [0, rows)
        // directly in [time, head, D96], no zero padding or causal mask.
        rt.launch(attn96, (rows + 127) / 128, 8, 1, 128, 1, 1, q, k, v, bounds, y, 1, rows, 8, 96,
                  1.f / std::sqrt(96.f));
        linear(a.o, y, out, rows);
        add(rows, 768);

        normalize(l.norm, rows, 768);
        linear(l.expand, norm, gu, rows);
        rt.launch(glu, 3, rows, 1, 256, 1, 1, gu, act);
        rt.launch(conv, 3, rows, 1, 256, 1, 1, act, l.dw, l.bias, l.mean, l.var, l.gamma, l.beta, y, rows);
        linear(l.project, y, out, rows);
        add(rows, 768);
        mlp(l.ff2, rows, .5f);
    }
    int encode(std::span<const BF> input) {
        int frames = int(input.size() / 128);
        const int rows = (frames + 7) / 8;
        int range[2] = {0, rows};
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(mel, input.data(), input.size_bytes());
        rt.h2d(bounds, range, sizeof(range));
        rt.sync();
        int bins = 128;
        Ptr src = mel, dst = image;
        for (int i = 0; i < 3; i++) {
            const int next = (frames + 1) / 2;
            rt.launch(subsample, next, bins / 2, 1, 256, 1, 1, src, filters[i], biases[i], dst, frames, bins,
                      int(i == 0));
            frames = next;
            bins /= 2;
            if (i) {
                linear(pointwise[i - 1], dst, src, frames * bins);
                rt.launch(activate, frames, bins, 1, 256, 1, 1, src, dst, bins);
            }
            src = dst;
            dst = dst == temp ? image : temp;
        }
        linear(pre, src, x, rows);
        for (const auto& l : encoder) conformer(l, rows);
        normalize(encoder_norm, rows, 768);
        linear(bridge, norm, x, rows);
        for (const auto& l : decoder) {
            const auto& a = l.cross;
            linear(a.k, x, a.keys, rows);
            rot(a.keys, a.kn, rows, 8, 128, -1);
            linear(a.v, x, a.values, rows);
        }
        return rows;
    }
    void attend(const Attention& a, int pos, int count) {
        const bool self = pos >= 0;
        normalize(a.norm, 1, 1024);
        linear(a.q, norm, q, 1);
        rot(q, a.qn, 1, 8, 128, pos);
        if (self) {
            Ptr key = a.keys + pos * 512;
            linear(a.k, norm, key, 1);
            rot(key, a.kn, 1, 4, 128, pos);
            linear(a.v, norm, a.values + pos * 512, 1);
        }
        rt.launch(attn128, 8, 1, 1, 128, 1, 1, q, a.keys, a.values, y, count, self ? 4 : 8);
        linear(a.o, y, out, 1);
        add(1, 1024);
    }
    int decode(int id, int pos, int rows, bool predict) {
        if (pos >= max_steps || id < 0 || id >= cohere::vocabulary)
            throw std::runtime_error("Cohere: invalid decoder state");
        rt.d2d(x, embeddings + id * 1024, 1024 * 2);
        for (const auto& l : decoder) {
            attend(l.self, pos, pos + 1);
            attend(l.cross, -1, rows);
            mlp(l.ff, 1, 1.f);
        }
        if (!predict) return -1;
        normalize(decoder_norm, 1, 1024);
        constexpr int groups = cohere::vocabulary / 8;
        rt.launch(head, groups, 1, 1, 128, 1, 1, norm, embeddings, logits, top_values, top_ids, 1,
                  cohere::vocabulary, 1024, 0.f);
        rt.launch(argmax, 1, 1, 1, 256, 1, 1, top_values, top_ids, token, groups);
        int next = -1;
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.d2h(&next, token, sizeof(next));
        rt.sync();
        if (next < 0 || next >= cohere::vocabulary) throw std::runtime_error("Cohere: invalid output token");
        return next;
    }
    string run(std::span<const float> pcm, const string& language) {
        const auto ids = cohere::prompt(language);
        const auto audio = features(pcm);
        const int rows = encode(audio);
        const int limit = std::min(224, 18 + int(pcm.size() / 1600));
        vector<int> result;
        int pos = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) decode(ids[i], pos++, rows, false);
        int id = ids.back();
        while (int(result.size()) < limit) {
            id = decode(id, pos++, rows, true);
            if (id == cohere::eos) break;
            result.push_back(id);
        }
        return vocabulary.decode(result);
    }
};

CohereAsrNano::CohereAsrNano(L0Runtime& rt, Modules m, const string& path)
    : impl_(std::make_unique<Impl>(rt, m, path)) {}
CohereAsrNano::~CohereAsrNano() = default;
size_t CohereAsrNano::vram_bytes() const { return impl_->mem.bytes; }
string CohereAsrNano::transcribe(std::span<const float> pcm, const string& language) {
    return impl_->run(pcm, language);
}
} // namespace xe2
