// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "silero_vad.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cmath>

namespace xe2 {
namespace {
constexpr int inputs[] = {129, 128, 64, 64};
constexpr int outputs[] = {128, 64, 64, 128};
constexpr int strides[] = {1, 2, 2, 1};
constexpr int context = 64;
constexpr int width = SileroVad::hop + context;
constexpr int capacity = 32;
struct Storage {
    static constexpr size_t bytes = 2u << 20;
    L0Runtime& rt;
    float* base;
    size_t used = 0;
    explicit Storage(L0Runtime& r) : rt(r), base(static_cast<float*>(rt.alloc_device(bytes))) {}
    float* alloc(size_t n) {
        size_t aligned = (n + 15) & ~size_t{15};
        if (aligned > bytes / 4 - used) throw std::logic_error("Silero: allocation exceeds capacity");
        auto p = base + used;
        used += aligned;
        return p;
    }
    ~Storage() {
        try {
            rt.sync();
            rt.free_device(base, bytes);
        } catch (...) {
            // Device loss. L0Runtime owns any surviving allocation.
        }
    }
};
} // namespace

struct SileroVad::Impl {
    L0Runtime& rt;
    Storage mem;
    std::array<float, context> previous{};
    float *basis{}, *weights[4]{}, *bias[4]{}, *w{}, *b{}, *project{}, *offset{};
    float *input{}, *a{}, *tmp{}, *state{}, *probs{};
    ze_kernel_handle_t features{}, conv{}, lstm{};

    Impl(L0Runtime& r, ze_module_handle_t module, const std::string& file) : rt(r), mem(r) {
        features = rt.get_kernel(module, "silero_v6_features");
        conv = rt.get_kernel(module, "silero_v6_conv");
        lstm = rt.get_kernel(module, "silero_v6_lstm");
        SafetensorsStore st;
        st.open_file(file);
        if (!st.metadata().contains("format") || st.metadata().at("format") != "xe-silero-v6-16k-1")
            throw std::invalid_argument("Silero: expected a prepared 16 kHz VAD pack");
        auto get = [&](const std::string& name, std::initializer_list<int64_t> shape) {
            const auto& t = st.get(name);
            size_t n = 1;
            for (auto d : shape) n *= size_t(d);
            if (t.dtype != "F32" || t.nbytes != 4 * n || !t.data ||
                !std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
                throw std::invalid_argument("Silero: unexpected tensor " + name);
            float* dst = mem.alloc(n);
            L0Runtime::DmaUnwindGuard guard(rt);
            rt.h2d(dst, t.data, t.nbytes);
            rt.sync();
            return dst;
        };
        basis = get("basis", {258, 256});
        for (int i = 0; i < 4; i++) {
            auto prefix = "conv." + std::to_string(i);
            weights[i] = get(prefix + ".w", {outputs[i], 3, inputs[i]});
            bias[i] = get(prefix + ".b", {outputs[i]});
        }
        w = get("lstm.w", {256, 512});
        b = get("lstm.b", {512});
        project = get("score.w", {128});
        offset = get("score.b", {1});
        input = mem.alloc(capacity * width);
        a = mem.alloc(capacity * 4 * 129);
        tmp = mem.alloc(capacity * 4 * 128);
        state = mem.alloc(2 * 128);
        probs = mem.alloc(capacity);
        reset();
    }
    void reset() {
        previous.fill(0);
        rt.memset_zero(state, 256 * sizeof(float));
        rt.sync();
    }
    std::vector<float> score(std::span<const float> samples) {
        if (samples.empty() || samples.size() > capacity * hop || samples.size() % hop ||
            !std::all_of(samples.begin(), samples.end(), [](float x) { return x >= -1 && x <= 1; }))
            throw std::invalid_argument("Silero: expected 1..32 full normalized PCM hops");
        const int n = int(samples.size() / hop);
        std::vector<float> rows(n * width), result(n);
        for (int i = 0; i < n; ++i) {
            std::copy_n(i ? samples.data() + i * hop - context : previous.data(), context,
                        rows.data() + i * width);
            std::copy_n(samples.data() + i * hop, hop, rows.data() + i * width + context);
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(input, rows.data(), rows.size() * sizeof(float));
        rt.sync();
        rt.launch(features, n * 4, 129, 1, 16, 1, 1, input, basis, a);
        float *src = a, *dst = tmp;
        int length = 4;
        for (int i = 0; i < 4; i++) {
            rt.launch(conv, n * (length / strides[i]), outputs[i], 1, 16, 1, 1, src, weights[i], bias[i], dst,
                      length, strides[i], inputs[i]);
            std::swap(src, dst);
            length /= strides[i];
        }
        rt.launch(lstm, 1, 1, 1, 128, 1, 1, src, w, b, project, offset, state, probs, n);
        rt.d2h(result.data(), probs, n * sizeof(float));
        rt.sync();
        if (!std::all_of(result.begin(), result.end(), [](float x) { return x >= 0 && x <= 1; }))
            throw std::runtime_error("Silero: invalid speech probability");
        std::copy_n(samples.end() - context, context, previous.begin());
        return result;
    }
};
SileroVad::SileroVad(L0Runtime& rt, ze_module_handle_t module, const std::string& file)
    : impl_(std::make_unique<Impl>(rt, module, file)) {}
SileroVad::~SileroVad() = default;
size_t SileroVad::vram_bytes() const { return Storage::bytes; }
void SileroVad::reset() { impl_->reset(); }
std::vector<float> SileroVad::score(std::span<const float> pcm) { return impl_->score(pcm); }
} // namespace xe2
