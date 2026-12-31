// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Native streaming inference for the pinned OpenBMB StepAudio2 flow and
// causal HiFT. The model topology follows the Apache-2.0 reference code.
#include "minicpmo55_voice.hpp"
#include "minicpmo55_voice_dsp.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"

#include <array>
#include <cstring>
#include <numbers>
#include <random>
#include <unordered_map>
#include <utility>

namespace xe2 {
namespace {
using std::string;
using std::to_string;
using std::vector;
using DevicePtr = float*;
using Kernel = ze_kernel_handle_t;
constexpr int steps = 10, blocks = 16, depth = steps * blocks, width = 512, mel = 80;
constexpr int max_rows = 1536 * 1024;
constexpr int history_frames = 48;
constexpr int max_chunk = 56;
constexpr int max_hift_frames = history_frames + MiniCPMO55Voice::delay / MiniCPMO55Voice::hop + max_chunk;
// The second upsample (8x5, 11 taps, 256 channels) has the largest
// unfolded window. A 28-code final is legal even with full history.
constexpr int max_columns = max_hift_frames * 8 * 5 * 11 * 256;
static_assert(max_columns >= max_hift_frames * 8 * 5 * 3 * 7 * 128);
constexpr int history_limit = 100;
constexpr int cnn_size = 6 * width + depth * 2 * 4 * width;
constexpr int kv_layers = 10 + 2 * depth;
constexpr int max_positions = 512;
constexpr auto dit = "flow.decoder.estimator.";

enum Act { linear, silu, gelu, leaky01, leaky10, elu };
struct Arena {
    L0Runtime& rt;
    vector<std::pair<void*, size_t>> allocations;
    size_t bytes = 0;
    explicit Arena(L0Runtime& l0) : rt(l0) { allocations.reserve(128); }
    DevicePtr allocate(size_t count) {
        size_t size = count * sizeof(float);
        if (allocations.size() == allocations.capacity())
            throw std::logic_error("Token2wav: device arena exhausted");
        void* p = rt.alloc_device(size);
        allocations.emplace_back(p, size);
        bytes += size;
        return static_cast<DevicePtr>(p);
    }
    ~Arena() {
        if (rt.dma_fault_poisoned_) return;
        try {
            rt.sync();
            for (auto& [p, n] : allocations) rt.free_device(p, n);
        } catch (...) {
            // Device loss. L0Runtime owns any surviving allocations.
        }
    }
};

struct Weights {
    struct Tensor {
        DevicePtr ptr;
        vector<int64_t> shape;
    };
    std::unordered_map<string, Tensor> tensors;

    DevicePtr get(const string& name, std::initializer_list<int64_t> shape) const {
        auto it = tensors.find(name);
        if (it == tensors.end() ||
            !std::equal(shape.begin(), shape.end(), it->second.shape.begin(), it->second.shape.end()))
            throw std::runtime_error("Token2wav: missing or mis-shaped tensor " + name);
        return it->second.ptr;
    }
    void load(Arena& mem, const SafetensorsStore& st) {
        size_t floats = 0;
        for (const auto& [key, v] : st.tensors()) {
            if (v.dtype != (key == "voice.codes" ? "I32" : "F32") || !v.nbytes || v.nbytes % 4 ||
                v.nbytes > (32u << 20) || reinterpret_cast<uintptr_t>(v.data) % alignof(float))
                throw std::runtime_error("Token2wav: unexpected tensor type or size " + key);
            size_t remaining = v.nbytes / 4;
            for (auto dim : v.shape) {
                if (dim <= 0 || remaining % dim) throw std::runtime_error("Token2wav: invalid shape " + key);
                remaining /= dim;
            }
            if (remaining != 1) throw std::runtime_error("Token2wav: invalid element count " + key);
            floats += (v.nbytes / 4 + 15) & ~size_t{15};
        }
        if (floats > 180000000) throw std::runtime_error("Token2wav: voice pack exceeds budget");
        auto ptr = mem.allocate(floats);
        L0Runtime::DmaUnwindGuard guard(mem.rt);
        for (const auto& [key, v] : st.tensors()) {
            size_t n = v.nbytes / 4;
            if (v.dtype == "F32") voice55::require_finite({reinterpret_cast<const float*>(v.data), n});
            tensors.emplace(key, Tensor{ptr, v.shape});
            mem.rt.h2d(ptr, v.data, v.nbytes);
            mem.rt.sync();
            ptr += (n + 15) & ~size_t{15};
        }
    }
};

struct Cache {
    DevicePtr kv = nullptr, cnn = nullptr;
};

} // namespace

struct MiniCPMO55Voice::Impl {
    L0Runtime& rt;
    Arena mem;
    Weights w;
    int prefix = 0, capacity = 0, old = 0;
    Cache state, initial;
    DevicePtr x{}, u{}, q{}, k{}, v{}, z{}, tmp{}, ff{}, full{}, columns{};
    DevicePtr noise{}, noise_table{}, mu{}, speaker{}, input{}, velocity{}, positions{}, mods{};
    Kernel gemm{}, small{}, normalize{}, add{}, unfold{}, join{}, keep{}, attn{}, condition{}, euler{},
        snake{}, mean{};
    std::array<float, steps> dt{};
    Kernel mix{};
    DevicePtr harmonics{}, source_bias{};
    int sample_offset = 0;
    voice55::Spectrum spectrum;
    voice55::Excitation excitation;
    voice55::Seam seam;
    vector<float> features, source;
    int emitted = 0, start_delay = 0;
    bool started = false, finalized = false;

    void upload(DevicePtr dst, std::span<const float> data) {
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(dst, data.data(), data.size_bytes());
        rt.sync();
    }
    vector<float> read(DevicePtr src, int n) {
        vector<float> data(n);
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.d2h(data.data(), src, data.size() * sizeof(float));
        rt.sync();
        voice55::require_finite(data);
        return data;
    }
    void copy(DevicePtr dst, DevicePtr src, int n) { rt.d2d(dst, src, static_cast<size_t>(n) * 4); }

    static void check_header(const SafetensorsStore& st) {
        auto it = st.metadata().find("format");
        if (it == st.metadata().end() || it->second != "xe-minicpmo55-token2wav-v1" ||
            st.num_tensors() != 854)
            throw std::runtime_error("Token2wav: expected a prepared MiniCPM-o 5.5 voice");
        const auto& ids = st.get("voice.codes");
        if (ids.dtype != "I32" || ids.shape.size() != 1 || ids.shape[0] < 3 || ids.shape[0] > 150 ||
            ids.nbytes != static_cast<size_t>(ids.shape[0]) * 4)
            throw std::runtime_error("Token2wav: invalid reference length");
    }

    Impl(L0Runtime& r, ze_module_handle_t module, const string& file, const string* kernel_dir = nullptr)
        : rt(r), mem(r) {
        SafetensorsStore st;
        st.open_file(file);
        check_header(st);
        if (kernel_dir)
            module = rt.load_module(
                *kernel_dir, "minicpmo55_ops",
                "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        if (!module) throw std::invalid_argument("Token2wav: missing Level Zero module");
        const auto& ids = st.get("voice.codes");
        vector<int32_t> codes(ids.shape[0] + 3);
        std::memcpy(codes.data(), ids.data, ids.nbytes);
        // OpenBMB set_stream_cache wraps the first three prompt codes for lookahead.
        std::copy_n(codes.begin(), 3, codes.end() - 3);
        prefix = 2 * static_cast<int>(ids.shape[0]);
        capacity = prefix + history_limit;
        gemm = rt.get_kernel(module, "mcpo_voice_matmul");
        small = rt.get_kernel(module, "mcpo_voice_dot");
        normalize = rt.get_kernel(module, "mcpo_voice_norm");
        add = rt.get_kernel(module, "mcpo_voice_residual");
        unfold = rt.get_kernel(module, "mcpo_voice_unfold");
        join = rt.get_kernel(module, "mcpo_voice_kv_join");
        keep = rt.get_kernel(module, "mcpo_voice_kv_keep");
        attn = rt.get_kernel(module, "mcpo_voice_attention");
        condition = rt.get_kernel(module, "mcpo_voice_condition");
        euler = rt.get_kernel(module, "mcpo_voice_euler");
        snake = rt.get_kernel(module, "mcpo_voice_snake");
        mean = rt.get_kernel(module, "mcpo_voice_average");
        w.load(mem, st);
        for (auto ptr : {&x, &u, &q, &k, &v, &z, &tmp, &ff, &full}) *ptr = mem.allocate(max_rows);
        columns = mem.allocate(max_columns);
        speaker = mem.allocate(mel);
        noise = mem.allocate(max_positions * mel);
        noise_table = mem.allocate(max_positions * mel);
        mu = mem.allocate(max_positions * mel);
        input = mem.allocate(max_positions * 2 * 320);
        velocity = mem.allocate(max_positions * 2 * mel);
        positions = mem.allocate(10 * 2 * max_positions * width);
        mods = mem.allocate((blocks * 9 + 2) * steps * width);
        state = {mem.allocate(kv_layers * capacity * 1024), mem.allocate(cnn_size)};
        initial = {mem.allocate(kv_layers * prefix * 1024), mem.allocate(cnn_size)};
        rt.memset_zero(state.cnn, cnn_size * 4);
        mix = rt.get_kernel(module, "mcpo_voice_source");
        harmonics = w.get("hift.m_source.l_linear.weight", {9, 1});
        source_bias = w.get("hift.m_source.l_linear.bias", {1});
        prepare();
        projection("flow.spk_embed_affine_layer", w.get("voice.speaker", {192}), speaker, 1, 192, 80);
        flow(codes, false, w.get("voice.mel", {prefix, 80}));
        rt.d2d_2d(initial.kv, prefix * 4096, 0, state.kv, capacity * 4096, prefix * 4096, kv_layers);
        copy(initial.cnn, state.cnn, cnn_size);
        reset();
        rt.sync();
    }

    void reset() {
        rt.d2d_2d(state.kv, capacity * 4096, 0, initial.kv, prefix * 4096, prefix * 4096, kv_layers);
        copy(state.cnn, initial.cnn, cnn_size);
        old = prefix;
        features.clear();
        source.clear();
        excitation = {};
        seam = {};
        emitted = start_delay = 0;
        sample_offset = 0;
        started = false;
        finalized = false;
    }

    void matmul(DevicePtr a, DevicePtr b, DevicePtr bias, DevicePtr out, int rows, int in, int channels,
                Act act) {
        if (rows <= 0 || rows * channels > max_rows)
            throw std::logic_error("Token2wav: invalid projection size");
        if (in % 16 == 0 && channels % 4 == 0)
            rt.launch(gemm, (channels + 63) / 64, (rows + 7) / 8, 1, 16, 1, 1, a, b, bias, out, rows,
                      channels, in, static_cast<int>(act));
        else {
            if (act != linear) throw std::logic_error("Token2wav: expected unaligned linear output");
            rt.launch(small, rows, channels, 1, 16, 1, 1, a, b, bias, out, rows, channels, in);
        }
    }

    void projection(const string& name, DevicePtr a, DevicePtr out, int rows, int in = 512,
                    int channels = 512, Act act = linear, bool bias = true) {
        matmul(a, w.get(name + ".weight", {in, channels}), bias ? w.get(name + ".bias", {channels}) : nullptr,
               out, rows, in, channels, act);
    }

    void norm(const string& name, DevicePtr a, DevicePtr out, int rows, int channels = 512, float eps = 1e-5f,
              int mode = 0, DevicePtr mod = nullptr) {
        auto gamma = name.empty() ? nullptr : w.get(name + ".weight", {channels});
        auto beta = name.empty() ? nullptr : w.get(name + ".bias", {channels});
        rt.launch(normalize, rows, 1, 1, 64, 1, 1, a, out, gamma, beta, mod, channels, eps, mode);
    }

    void residual(DevicePtr dst, DevicePtr branch, int count, DevicePtr gate = nullptr) {
        rt.launch(add, (count + 127) / 128, 1, 1, 128, 1, 1, dst, branch, gate, 512, count);
    }

    void conv(const string& name, DevicePtr a, DevicePtr out, int src_frames, int frames, int in,
              int channels, int taps, int left, int dilation = 1, int stride = 1, int up = 1,
              Act act = linear, DevicePtr cache = nullptr, int batch = 1) {
        int count = frames * batch * taps * in;
        if (count > max_columns || frames <= 0 || src_frames <= 0)
            throw std::logic_error("Token2wav: invalid convolution bounds");
        rt.launch(unfold, (count + 127) / 128, 1, 1, 128, 1, 1, a, cache, columns, src_frames, frames, in,
                  taps, stride, dilation, left, up, count);
        if (cache) {
            // History always consists of the last (taps-1) input rows.
            // Copy from the last unfolded row to include the short-chunk case.
            for (int i = 0; i < batch; i++)
                copy(cache + i * left * in, columns + (((i + 1) * frames - 1) * taps + 1) * in, left * in);
        }
        matmul(columns, w.get(name + ".weight", {taps, in, channels}), w.get(name + ".bias", {channels}), out,
               batch * frames, taps * in, channels, act);
    }

    static string conformer(int layer) {
        return "flow.encoder." + string(layer < 6 ? "encoders." : "up_encoders.") +
               to_string(layer < 6 ? layer : layer - 6) + ".";
    }

    void prepare() {
        // Relative-position projections and AdaLN modulation depend only
        // on the checkpoint and fixed ten-step sampling schedule.
        vector<float> table((2 * max_positions - 1) * width);
        for (int i = 0; i < width; i += 2) {
            float omega = std::exp(-std::log(10000.f) * i / width);
            for (int j = 0; j < 2 * max_positions - 1; ++j) {
                float p = (max_positions - 1 - j) * omega;
                table[j * width + i] = std::sin(p);
                table[j * width + i + 1] = std::cos(p);
            }
        }
        upload(u, table);
        for (int i = 0; i < 10; ++i)
            projection(conformer(i) + "self_attn.linear_pos", u, positions + i * 2 * max_positions * width,
                       2 * max_positions - 1, width, width, linear, false);
        table.resize(steps * 256);
        auto time = [](int i) { return 1 - std::cos(i * (std::numbers::pi_v<float> * 0.5f / steps)); };
        for (int i = 0; i < steps; ++i) {
            dt[i] = time(i + 1) - time(i);
            for (int j = 0; j < 128; ++j) {
                float p = 1000 * time(i) * std::exp(-std::log(10000.f) * j / 128);
                table[i * 256 + j] = std::cos(p);
                table[i * 256 + j + 128] = std::sin(p);
            }
        }
        upload(u, table);
        projection(dit + string("t_embedder.mlp.0"), u, x, steps, 256, width, silu);
        projection(dit + string("t_embedder.mlp.2"), x, u, steps, width, width, silu);
        for (int i = 0; i <= blocks; ++i) {
            string key = dit + (i == blocks ? string("final_layer") : "blocks." + to_string(i));
            projection(key + ".adaLN_modulation.1", u, mods + i * steps * 9 * width, steps, width,
                       (i == blocks ? 2 : 9) * width);
        }
        std::mt19937 rng(38821);
        std::normal_distribution<float> gaussian;
        table.resize(max_positions * mel);
        for (float& e : table) e = gaussian(rng);
        upload(noise_table, table);
    }

    void attention(const string& base, int layer, int frames, int past, int ratio, int batch) {
        const bool relative = layer < 10;
        int n = frames * batch, total = frames + past;
        if (total > max_positions || total * batch * 1024 > max_rows)
            throw std::logic_error("Token2wav: attention bound exceeded");
        string a = base + (relative ? "self_attn." : "attn.");
        string prefix_qkv = a + (relative ? "linear_" : "to_");
        projection(prefix_qkv + "q", u, q, n);
        projection(prefix_qkv + "k", u, k, n);
        projection(prefix_qkv + "v", u, v, n);
        DevicePtr pos = nullptr, bu = nullptr, bv = nullptr;
        if (relative) {
            pos = positions + (layer * 2 * max_positions + max_positions - total) * width;
            bu = w.get(a + "pos_bias_u", {8, 64});
            bv = w.get(a + "pos_bias_v", {8, 64});
        } else {
            norm(a + "q_norm", q, q, n * 8, 64);
            norm(a + "k_norm", k, k, n * 8, 64);
        }
        auto cache = state.kv + layer * capacity * 1024;
        int joined = total * batch * 1024;
        rt.launch(join, joined / 128, 1, 1, 128, 1, 1, k, v, cache, full, frames, past, capacity,
                  relative ? 0 : 1, joined);
        rt.launch(attn, frames, 8, batch, 128, 1, 1, q, full, pos, bu, bv, z, frames, total);
        int used = std::min(total, capacity / ratio);
        int kept = used * batch * 1024;
        rt.launch(keep, kept / 128, 1, 1, 128, 1, 1, full, cache, total, used, prefix / ratio, capacity,
                  kept);
        projection(a + (relative ? "linear_out" : "proj"), z, tmp, n);
    }

    void encode(std::span<const int32_t> codes, bool final) {
        int count = static_cast<int>(codes.size()), frames = count - (final ? 0 : 3);
        auto embedding = w.get("flow.input_embedding.weight", {6561, width});
        for (int i = 0; i < count; ++i) {
            if (codes[i] < 0 || codes[i] >= 6561)
                throw std::invalid_argument("Token2wav: invalid reference token");
            copy(u + i * width, embedding + codes[i] * width, width);
        }
        projection("flow.encoder.embed.out.0", u, tmp, count);
        norm("flow.encoder.embed.out.1", tmp, x, count, width, 1e-5f, 2);
        // Padding at the end follows the learned embedding and normalization.
        conv("flow.encoder.pre_lookahead_layer.conv1", x, u, count, frames, width, width, 4, 0, 1, 1, 1,
             leaky01);
        conv("flow.encoder.pre_lookahead_layer.conv2", u, tmp, frames, frames, width, width, 3, 2, 1, 1, 1,
             linear, state.cnn);
        residual(x, tmp, frames * width);
        for (int i = 0; i < 10; ++i) {
            if (i == 6) {
                conv("flow.encoder.up_layer.conv", x, u, frames, 2 * frames, width, width, 5, 4, 1, 1, 2,
                     linear, state.cnn + 2 * width);
                frames *= 2;
                projection("flow.encoder.up_embed.out.0", u, tmp, frames);
                norm("flow.encoder.up_embed.out.1", tmp, x, frames, width, 1e-5f, 2);
            }
            const int ratio = i < 6 ? 2 : 1;
            string name = conformer(i);
            norm(name + "norm_mha", x, u, frames, width, 1e-12f);
            attention(name, i, frames, old / ratio, ratio, 1);
            residual(x, tmp, frames * width);
            norm(name + "norm_ff", x, u, frames, width, 1e-12f);
            projection(name + "feed_forward.w_1", u, ff, frames, width, 2048, silu);
            projection(name + "feed_forward.w_2", ff, tmp, frames, 2048, width);
            residual(x, tmp, frames * width);
        }
        norm("flow.encoder.after_norm", x, u, frames);
        projection("flow.encoder_proj", u, mu, frames, width, mel);
    }

    void flow(std::span<const int32_t> codes, bool final, DevicePtr prompt_mel = nullptr) {
        int frames = 2 * (static_cast<int>(codes.size()) - (final ? 0 : 3));
        if (frames <= 0 || frames + old > max_positions)
            throw std::invalid_argument("Token2wav: invalid flow chunk");
        encode(codes, final);
        const int rows = 2 * frames;
        // Match forward_chunk: index the noise by the *trimmed* attention
        // cache length. This offset intentionally saturates at capacity.
        copy(noise, noise_table + old * mel, frames * mel);
        for (int t = 0; t < steps; ++t) {
            rt.launch(condition, (rows * mel + 127) / 128, 1, 1, 128, 1, 1, noise, mu, speaker, prompt_mel,
                      input, frames);
            projection(dit + string("in_proj"), input, x, rows, 4 * mel, width);
            for (int i = 0; i < blocks; ++i) {
                int layer = t * blocks + i;
                string name = dit + string("blocks.") + to_string(i) + ".";
                auto mod = mods + (i * steps + t) * 9 * width;
                auto cnn = state.cnn + (6 + layer * 8) * width;
                // AdaLN stores attention, MLP, convolution in that order.
                // Execution order is attention, convolution, MLP.
                norm("", x, u, rows, width, 1e-6f, 0, mod);
                attention(name, 10 + layer * 2, frames, old, 1, 2);
                residual(x, tmp, rows * width, mod + 2 * width);

                norm("", x, u, rows, width, 1e-6f, 0, mod + 6 * width);
                conv(name + "conv.block.1", u, tmp, frames, frames, width, width, 3, 2, 1, 1, 1, linear, cnn,
                     2);
                norm(name + "conv.block.3", tmp, u, rows, width, 1e-5f, 1);
                conv(name + "conv.block.6", u, tmp, frames, frames, width, width, 3, 2, 1, 1, 1, linear,
                     cnn + 4 * width, 2);
                residual(x, tmp, rows * width, mod + 8 * width);

                norm("", x, u, rows, width, 1e-6f, 0, mod + 3 * width);
                projection(name + "mlp.fc1", u, ff, rows, width, 2048, gelu);
                projection(name + "mlp.fc2", ff, tmp, rows, 2048, width);
                residual(x, tmp, rows * width, mod + 5 * width);
            }
            norm("", x, u, rows, width, 1e-6f, 0, mods + (blocks * steps * 9 + t * 2) * width);
            projection(dit + string("final_layer.linear"), u, velocity, rows, width, mel);
            rt.launch(euler, (frames * mel + 127) / 128, 1, 1, 128, 1, 1, noise, velocity, dt[t],
                      frames * mel);
        }
        old = std::min(capacity, old + frames);
    }

    void block(const string& name, DevicePtr dst, int frames, int channels, int taps) {
        const int elements = frames * channels;
        for (int i = 0; i < 3; ++i) {
            const string id = to_string(i);
            const int dilation = 2 * i + 1;
            rt.launch(snake, (elements + 127) / 128, 1, 1, 128, 1, 1, dst,
                      w.get(name + ".activations1." + id + ".alpha", {channels}), tmp, channels, elements);
            conv(name + ".convs1." + id, tmp, ff, frames, frames, channels, channels, taps,
                 (taps - 1) * dilation, dilation);
            rt.launch(snake, (elements + 127) / 128, 1, 1, 128, 1, 1, ff,
                      w.get(name + ".activations2." + id + ".alpha", {channels}), tmp, channels, elements);
            conv(name + ".convs2." + id, tmp, ff, frames, frames, channels, channels, taps, taps - 1);
            residual(dst, ff, elements);
        }
    }

    // Only fresh F0 predictions advance harmonic phase. Recompute the bounded
    // left context with the original causal dilations on the device.
    void update_source(int frames, int available) {
        int have = static_cast<int>(source.size() / hop);
        if (available <= have) return;
        conv("hift.f0_predictor.condnet.0", mu, x, frames, available, mel, width, 4, 0, 1, 1, 1, elu);
        for (int i = 1; i < 5; ++i) {
            conv("hift.f0_predictor.condnet." + to_string(i * 2), x, u, available, available, width, width, 3,
                 2, 1, 1, 1, elu);
            std::swap(x, u);
        }
        projection("hift.f0_predictor.classifier", x, tmp, available, width, 1);
        auto f0 = read(tmp + have, available - have);
        for (auto& pitch : f0) pitch = std::abs(pitch);
        vector<float> phases;
        excitation.append(phases, f0);
        upload(u, phases);
        const int n = (available - have) * hop;
        rt.launch(mix, (n + 127) / 128, 1, 1, 128, 1, 1, u, harmonics, source_bias, tmp, sample_offset, n);
        auto wave = read(tmp, n);
        source.insert(source.end(), wave.begin(), wave.end());
        sample_offset = (sample_offset + n) % (300 * sample_rate);
    }

    vector<float> hift(std::span<const float> fresh, bool final) {
        features.insert(features.end(), fresh.begin(), fresh.end());
        int frames = static_cast<int>(features.size() / mel);
        if (frames > max_hift_frames || features.size() % mel != 0)
            throw std::logic_error("Token2wav: invalid mel window");
        const int available = std::max(0, frames - (final ? 0 : 3));
        const int count = std::max(0, available - (final ? 0 : 4));
        const int ready = std::max(0, count - (final ? 0 : 1));
        if (frames == 0) return {};
        upload(mu, features);
        update_source(frames, available);
        if (ready <= emitted) return {};
        const int bins = count * 120 + 1;
        auto spec = spectrum.stft(source, bins);
        upload(full, spec);
        conv("hift.conv_pre", mu, x, available, count, mel, width, 5, 0, 1, 1, 1, leaky10);
        constexpr int rates[] = {8, 5, 3}, kernels[] = {16, 11, 7}, down[] = {15, 3, 1}, taps[] = {7, 7, 11};
        int m = count, channels = width;
        for (int i = 0; i < 3; ++i) {
            int up = rates[i], stride = down[i];
            string id = to_string(i);
            const bool last = i == 2;
            auto out = last ? u + channels / 2 : u;
            conv("hift.ups." + id, x, out, m, m * up, channels, channels / 2, kernels[i], kernels[i] - 1, 1,
                 1, up);
            channels /= 2;
            m = m * up + (last ? 1 : 0);
            if (last) copy(u, u + 2 * channels, channels); // reflection pad one frame on the left
            conv("hift.source_downs." + id, full, z, bins, m, 18, channels, last ? 1 : 2 * stride, stride - 1,
                 1, stride);
            block("hift.source_resblocks." + id, z, m, channels, taps[i]);
            residual(u, z, m * channels);
            int j = 0;
            for (auto dst : {q, k, v}) {
                copy(dst, u, m * channels);
                block("hift.resblocks." + to_string(i * 3 + j), dst, m, channels, 3 + 4 * j);
                ++j;
            }
            rt.launch(mean, (m * channels + 127) / 128, 1, 1, 128, 1, 1, q, k, v, x, m * channels,
                      last ? 0.01f : 0.1f);
        }
        conv("hift.conv_post", x, u, bins, bins, channels, 18, 7, 6);
        auto pcm = spectrum.istft(read(u, bins * 18), true);
        pcm.resize(ready * hop);
        pcm.erase(pcm.begin(), pcm.begin() + emitted * hop);
        emitted = ready;
        int trim = std::max(0, emitted - history_frames);
        if (trim) {
            features.erase(features.begin(), features.begin() + trim * mel);
            source.erase(source.begin(), source.begin() + trim * hop);
            emitted -= trim;
        }
        if (!started && !pcm.empty()) {
            started = true;
            if (!final) {
                // Very short first chunks may not produce audio. Delay the
                // notch only if this first nonempty PCM actually gets padded.
                start_delay = delay;
                if (seam.center >= 0) seam.center += delay;
                pcm.insert(pcm.begin(), delay, 0.f);
            }
        }
        return pcm;
    }

    vector<float> render(std::span<const Batch> batches) {
        if (batches.empty()) return {};
        bool done = finalized;
        for (const auto& batch : batches) {
            if (done) {
                if (batch.is_final && batch.emit_codes.empty()) continue;
                throw std::logic_error("Token2wav: turn has ended");
            }
            voice55::validate_codes(batch.emit_codes, batch.is_final);
            if (batch.mel_floor_frames_budget < 0 || batch.mel_floor_frames_budget > 6)
                throw std::invalid_argument("Token2wav: invalid prefix floor");
            if (batch.apply_turn_start_seam_notch)
                voice55::Seam{}.arm(batch.seam_notch_mel_frame, batch.seam_notch_half_ms, 0);
            done = batch.is_final;
        }
        vector<float> output;
        bool pad = false;
        for (const auto& batch : batches) {
            if (finalized) continue;
            pad = batch.pad_audio_left_to_1s;
            vector<float> fresh;
            if (!batch.emit_codes.empty()) {
                flow(batch.emit_codes, batch.is_final);
                int frames = 2 * (static_cast<int>(batch.emit_codes.size()) - (batch.is_final ? 0 : 3));
                fresh = read(noise, frames * mel);
                std::fill_n(fresh.begin(), std::min(frames, batch.mel_floor_frames_budget) * mel,
                            -11.512925f);
            }
            if (batch.apply_turn_start_seam_notch)
                seam.arm(batch.seam_notch_mel_frame, batch.seam_notch_half_ms, start_delay);
            auto pcm = hift(fresh, batch.is_final);
            seam.apply(pcm);
            output.insert(output.end(), pcm.begin(), pcm.end());
            finalized = batch.is_final;
        }
        if (!output.empty() && pad && output.size() < sample_rate)
            output.insert(output.begin(), sample_rate - output.size(), 0.f);
        return output;
    }
};

MiniCPMO55Voice::MiniCPMO55Voice(L0Runtime& rt, const string& kernel_dir, const string& path)
    : impl_(std::make_unique<Impl>(rt, nullptr, path, &kernel_dir)) {}
MiniCPMO55Voice::MiniCPMO55Voice(L0Runtime& rt, ze_module_handle_t module, const string& path)
    : impl_(std::make_unique<Impl>(rt, module, path)) {}
void MiniCPMO55Voice::check_header(const std::string& path) {
    SafetensorsStore st;
    st.open_file(path);
    Impl::check_header(st);
}
MiniCPMO55Voice::~MiniCPMO55Voice() = default;
void MiniCPMO55Voice::reset() { impl_->reset(); }
size_t MiniCPMO55Voice::vram_bytes() const noexcept { return impl_->mem.bytes; }
vector<float> MiniCPMO55Voice::render(std::span<const Batch> batches) { return impl_->render(batches); }

} // namespace xe2
