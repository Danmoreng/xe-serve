// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/gpu_sampler_filter.hpp"
#include "../src/json_mini.hpp"
#include "../src/sampler.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace {

// Run the OpenCL-equivalent work items over the real dispatcher's packed uploads.
// The reference side uses Sampler + StructuredOutput::mask and never reads this payload.
struct CpuRuntime {
    using Kernel = const char*;
    int active_cl_ = 1, cmdlist_ = 1;
    int supported = 2;
    int launches = 0;
    size_t bytes = 0;
    std::vector<std::byte> host, device;
    Kernel try_get_kernel(int mod, Kernel name) const { return mod == supported ? name : nullptr; }
    void* alloc_host(size_t n) { host.resize(n); return host.data(); }
    void* alloc_device(size_t n) { device.resize(n); return device.data(); }
    void h2d(void* dst, const void* src, size_t n) {
        assert(dst == device.data() && src == host.data() && n <= device.size() && n <= host.size());
        bytes += n;
        std::memcpy(dst, src, n);
    }
    void launch(Kernel name, int gx, int, int, int lx, int, int, void* out, const void* ids,
                const void* reps, const void* adds, int n, int V, int stride, int row) {
        assert(std::string_view(name) == "xe2_logit_sparse_penalties_f32" && gx * lx >= n);
        ++launches;
        const auto* tokens = static_cast<const int32_t*>(ids);
        const auto* rep = static_cast<const float*>(reps);
        const auto* bias = static_cast<const float*>(adds);
        auto* logits = static_cast<float*>(out) + size_t(row) * stride;
        std::vector<bool> touched(V);
        for (int i = 0; i < gx * lx; ++i) {
            if (i >= n) continue;
            const int id = tokens[i];
            if (id < 0 || id >= V) continue;
            assert(!touched[id]);
            touched[id] = true;
            if (bias[i] <= -100.0f) { logits[id] = -INFINITY; continue; }
            if (!std::isfinite(logits[id])) continue;
            double v = logits[id];
            const float r = rep[i] < 0 ? rep[n] : rep[i];
            if (r != 1.0f) v = v > 0 ? v / r : v * r;
            if (rep[i] < 0) v -= rep[n + 1] + double(rep[n + 2]) * -rep[i];
            logits[id] = float(std::clamp(v, -double(FLT_MAX), double(FLT_MAX))) + bias[i];
        }
    }
    void launch(Kernel name, int gx, int, int, int lx, int, int, void* out, const void* mask,
                int V, int veto, int has_mask, int stride, int row) {
        assert(std::string_view(name) == "xe2_logit_bitmask_f32" && (!has_mask || gx * lx >= V));
        ++launches;
        auto* logits = static_cast<float*>(out) + size_t(row) * stride;
        const auto* words = static_cast<const uint32_t*>(mask);
        for (int i = 0; i < gx * lx; ++i) {
            if (!has_mask) {
                if (!i && veto >= 0 && veto < V) logits[veto] = -INFINITY;
            } else if (i < V && (i == veto || !(words[i >> 5] & (1u << (i & 31))))) logits[i] = -INFINITY;
        }
    }
};

using Kind = GrammarGpuMaskView::Kind;

void compare_rows(const std::vector<float>& original, const std::vector<float>& expected,
                  const GpuLogitFilterPlan& plan, GrammarGpuMaskView mask = {}) {
    const int V = (int)original.size(), stride = V + 5;
    auto ref = original;
    assert(apply_gpu_filter_plan_cpu_ref(ref.data(), V, plan, mask));
    assert(std::memcmp(ref.data(), expected.data(), V * sizeof(float)) == 0);
    std::vector<float> rows(3 * stride, 37.125f);
    std::copy(original.begin(), original.end(), rows.begin() + stride);
    auto want = rows;
    std::copy(expected.begin(), expected.end(), want.begin() + stride);
    CpuRuntime rt;
    GpuLogitFilterDevice device(rt, 1, 2, V);
    assert(device.available());
    assert(!device.apply(rows.data(), V - 1, 1, plan, mask));
    assert(device.apply(rows.data(), stride, 1, plan, mask));
    assert(std::memcmp(rows.data(), want.data(), rows.size() * sizeof(float)) == 0);
    if (rt.bytes) assert(!device.apply(rows.data(), stride, 1, plan, mask));
    device.after_sync();
    if (plan.items().empty() && mask.kind == Kind::Passthrough) assert(rt.bytes == 0);
}

void penalty_streams() {
    constexpr int V = 131;
    const std::vector<int> prompt{0, 2, 2, 31, 32, 63, 65, 66, V - 1, -1, V};
    for (unsigned seed : {7u, 123u, 99991u}) for (int window : {0, 1, 3, 64}) {
        SamplingParams p;
        p.seed = seed;
        p.temperature = 0.83f;
        p.top_k = 20;
        p.top_p = 0.93f;
        p.min_p = 0.02f;
        p.penalty_last_n = window;
        p.repetition_penalty = seed == 7 ? 1.0f : (seed == 123 ? 1.17f : 0.71f);
        p.presence_penalty = -0.27f;
        p.frequency_penalty = window == 3 ? -0.31f : 0.19f;
        p.suppressed_token_id = V - 2;
        p.logit_bias = {{0, -100.f}, {3, -99.875f}, {5, 0.27f}, {31, -1.1f}, {32, 0.f}, {V - 2, 100.f}};
        assert(!p.uses_gpu_topk() && p.needs_cpu_selection());
        GpuLogitFilterPlan plan(p, V, prompt);
        Sampler cpu(p, prompt), filtered(seed), topk(seed);
        SamplingParams clean;
        clean.temperature = p.temperature;
        clean.top_k = p.top_k;
        clean.top_p = p.top_p;
        clean.min_p = p.min_p;
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-4.f, 4.f);
        for (int step = 0; step < 90; ++step) {
            std::vector<float> original(V);
            for (float& v : original) v = dist(gen);
            original[2] = -0.0f;
            original[3] = std::numeric_limits<float>::denorm_min();
            original[63] = -INFINITY;
            original[65] = INFINITY;
            original[66] = std::numeric_limits<float>::quiet_NaN();
            original[0] = 1e5f;
            auto expected = original;
            cpu.filter_logits_in_place(expected.data(), V, p);
            assert(expected[0] == -INFINITY && expected[V - 2] == -INFINITY);
            compare_rows(original, expected, plan);
            auto row = original;
            assert(apply_gpu_filter_plan_cpu_ref(row.data(), V, plan));
            const int token = cpu.sample_one(original.data(), V, p);
            assert(token == filtered.sample_one(row.data(), V, clean));
            std::vector<int> ids;
            for (int i = 0; i < V; ++i) if (std::isfinite(row[i])) ids.push_back(i);
            std::partial_sort(ids.begin(), ids.begin() + 64, ids.end(), [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            });
            float vals[64];
            for (int i = 0; i < 64; ++i) vals[i] = row[ids[i]];
            assert(token == topk.sample_from_topk(vals, ids.data(), 64, clean));
            assert(plan.push_generated(token));
        }
    }
    // Count penalties below -100 stay finite. Only the explicit client veto is final.
    SamplingParams p;
    p.frequency_penalty = 2.f;
    p.presence_penalty = 1.5f;
    p.repetition_penalty = 1.7f;
    p.penalty_last_n = 0;
    p.logit_bias = {{1, -99.f}, {2, 100.f}, {4, -100.f}};
    const std::vector<int> count_prompt{1, 3};
    Sampler cpu(p, count_prompt);
    GpuLogitFilterPlan plan(p, 5, count_prompt);
    const std::vector<int> repeated(80, 1);
    cpu.advance_forced_draws(repeated, p);
    for (int t : repeated) assert(plan.push_generated(t));
    const std::vector<float> raw{0.f, 3.19f, 0.f, -FLT_MAX, FLT_MAX};
    auto expected = raw;
    cpu.filter_logits_in_place(expected.data(), 5, p);
    assert(std::isfinite(expected[1]) && expected[1] < -250.f && expected[2] == 100.f &&
           expected[3] == -FLT_MAX && expected[4] == -INFINITY);
    compare_rows(raw, expected, plan);
    assert(cpu.sample_one(raw.data(), 5, p) == 2);
}

void limits_and_fallback() {
    constexpr int V = 262145;
    SamplingParams p;
    p.repetition_penalty = 1.11f;
    GpuLogitFilterPlan plan(p, V);
    for (int i = 0; i < 4096; ++i) assert(plan.push_generated(i));
    assert(plan.items().size() == 4096 && plan.push_generated(29));
    assert(!plan.push_generated(4096));
    std::vector<float> row(V, 9.f);
    CpuRuntime rt;
    GpuLogitFilterDevice d(rt, 1, 2, V);
    assert(!d.apply(row.data(), V, 0, plan));
    assert(!apply_gpu_filter_plan_cpu_ref(row.data(), V, plan));
    assert(row[0] == 9.f && rt.bytes == 0 && rt.launches == 0);
    p = {};
    p.presence_penalty = 0.7f;
    p.penalty_last_n = 2;
    GpuLogitFilterPlan sliding(p, V, {}, 2);
    for (int id = 0; id < 500; ++id) assert(sliding.push_generated(id));
    assert(sliding.items().size() == 2);
    rt.supported = 1;
    GpuLogitFilterDevice legacy(rt, 1, 2, V);
    assert(legacy.available());
    rt.supported = 0;
    GpuLogitFilterDevice absent(rt, 1, 2, V);
    assert(!absent.available() && !absent.apply(row.data(), V, 0, sliding));
    assert(rt.launches == 0);
    p = {};
    p.logit_bias = {{1, -100.f}};
    assert(p.needs_cpu_selection() && !p.uses_gpu_topk());
    p.temperature = 1.f;
    p.top_k = 8;
    assert(!p.uses_gpu_topk());
    p.top_k = 0;
    p.top_p = .95f;
    assert(!Sampler::nucleus_from_topk_ok(p));
    Sampler s(p, {});
    const float banned[] = {-INFINITY, 0.f};
    bool refused = false;
    try { (void)s.sample_one(banned, 2, p); } catch (const std::runtime_error&) { refused = true; }
    assert(refused);
}

StructuredConstraintSpec schema(const std::string& inner) {
    return parse_response_format(JsonParser::parse(
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"test","schema":)" + inner + "}}}"));
}

void grammar_masks() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-filter-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    // No whitespace token: after the only opening brace, a mandatory key can be forced.
    std::vector<std::string> pieces{"{", "}", "\"a\":", "1", "2", "x", "\"", "bad", "\\q", "true", "false",
                                    "</think>bad", "</think>{", "</th", "ink>bad", "ink>{", "\"b\":", ","};
    for (int i = 0; i < 4100; ++i) pieces.push_back("\"key" + std::to_string(i));
    const int close = (int)pieces.size(), eos_id = close + 1;
    const auto write_tokenizer = [&](bool quote_is_special) {
        std::ofstream f(dir / "tokenizer.json");
        f << R"({"model":{"type":"BPE","vocab":{)";
        for (int i = 0; i < close; ++i) f << (i ? "," : "") << json_escape(pieces[i]) << ':' << i;
        f << R"(},"merges":[]},"added_tokens":[)";
        if (quote_is_special) f << R"({"id":6,"content":"\"","special":true},)";
        f << R"({"id":)" << close << R"(,"content":"</think>","special":true},{"id":)"
          << eos_id << R"(,"content":"<eos>","special":true}]})";
    };
    write_tokenizer(false);
    Tokenizer tok;
    assert(tok.load(dir.string()));
    write_tokenizer(true);
    Tokenizer strict_tok;
    assert(strict_tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    const auto vocab = build_structured_vocabulary(tok);
    const auto strict_vocab = build_structured_vocabulary(strict_tok);
    const int V = (int)tok.vocab_size();
    const std::set<int> eos{eos_id};
    const auto object = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    const auto strict = schema(R"({"type":"object","properties":{"a":{"enum":[1,2]}},"required":["a"],"additionalProperties":false})");
    const auto check_mask = [&](StructuredOutput& out, Kind want, int suppressed = -1, int extra = 0) {
        const int size = V + extra;
        SamplingParams p;
        p.repetition_penalty = 1.3f;
        p.presence_penalty = 0.19f;
        p.frequency_penalty = 0.57f;
        p.logit_bias = {{5, 100.f}, {7, -100.f}, {31, 0.3f}, {32, -17.f}};
        p.suppressed_token_id = suppressed;
        const std::vector<int> prompt{2, 3, 4, 7, 31};
        Sampler cpu(p, prompt);
        GpuLogitFilterPlan plan(p, size, prompt);
        const std::array generated{3, 3, 32};
        cpu.advance_forced_draws(generated, p);
        for (int t : generated) assert(plan.push_generated(t));
        std::vector<float> row(size);
        for (int i = 0; i < size; ++i) row[i] = (i % 19 - 9) * 0.18f;
        auto expected = row;
        out.mask(expected.data(), size, eos);
        cpu.filter_logits_in_place(expected.data(), size, p);
        const auto m = out.prepare_gpu_bitmask(eos, suppressed, size);
        assert(m.kind == want && m.num_words == (size + 31) / 32);
        if (size & 31) assert((m.bitmask_words[m.num_words - 1] >> (size & 31)) == 0u);
        if (want == Kind::ForcedSingle) assert(std::isfinite(expected[m.forced_token_id]));
        compare_rows(row, expected, plan, m);
    };
    StructuredOutput out(strict, strict_tok, strict_vocab, false);
    check_mask(out, Kind::ForcedSingle);
    assert(out.prepare_gpu_bitmask().forced_token_id == 0);
    out.accept(0);
    check_mask(out, Kind::ForcedSingle);
    out.accept(2);
    const auto before = out.save_state();
    check_mask(out, Kind::Bitmask);
    check_mask(out, Kind::ForcedSingle, 4);
    out.accept(3);
    check_mask(out, Kind::ForcedSingle);
    out.accept(1);
    check_mask(out, Kind::ForcedSingle);
    assert(out.prepare_gpu_bitmask(eos).forced_token_id == eos_id);
    out.restore_state(before);
    check_mask(out, Kind::Bitmask);
    StructuredOutput dense(object, tok, vocab, false);
    dense.accept(0);
    check_mask(dense, Kind::Bitmask, 31, 9);
    check_mask(dense, Kind::Bitmask, 31, -13);
    dense.accept(6);
    check_mask(dense, Kind::Bitmask);
    StructuredOutput thought(object, tok, vocab, true);
    const auto fast = thought.prepare_gpu_bitmask(close);
    assert(fast.kind == Kind::Passthrough && fast.suppressed_token_id == close && !fast.bitmask_words && !fast.num_words);
    const std::vector<float> pass_row(V, 1.f);
    auto blocked = pass_row;
    blocked[close] = -INFINITY;
    compare_rows(pass_row, blocked, GpuLogitFilterPlan(SamplingParams{}, V), fast);
    check_mask(thought, Kind::Bitmask, close);
    thought.accept(13);
    check_mask(thought, Kind::Bitmask);
    thought.accept(15);
    check_mask(thought, Kind::Bitmask);
    StructuredOutput str(schema(R"({"type":"string"})"), tok, vocab, false);
    str.accept(6);
    check_mask(str, Kind::Bitmask);
    // Text-dependent validation cannot be shared between two requests at the same syntax state.
    auto spec = schema(R"({"oneOf":[{"type":"string"},{"const":"x"}]})");
    StructuredOutput x(spec, tok, vocab, false), y(spec, tok, vocab, false);
    x.accept(6); x.accept(5); y.accept(6); y.accept(7);
    check_mask(x, Kind::Bitmask);
    check_mask(y, Kind::Bitmask);
    assert(!(x.prepare_gpu_bitmask(eos).bitmask_words[0] & (1u << 6)));
    assert(y.prepare_gpu_bitmask(eos).bitmask_words[0] & (1u << 6));
    // Skipped forced rows advance RNG exactly once for sampled, not for greedy.
    for (float t : {0.f, 0.85f}) {
        SamplingParams p;
        p.temperature = t;
        p.top_p = .95f;
        p.seed = 913;
        p.logit_bias = {{3, 0.125f}, {4, -0.3f}};
        Sampler cpu(p, {}), skip(p, {});
        StructuredOutput state(strict, strict_tok, strict_vocab, false);
        std::vector<float> row(V, 1.f);
        state.mask(row.data(), V, eos);
        const int id = state.prepare_gpu_bitmask(eos).forced_token_id;
        assert(id == cpu.sample_one(row.data(), V, p));
        skip.advance_forced_draws(std::span(&id, 1), p);
        p.temperature = .89f;
        for (int i = 0; i < 24; ++i) {
            float follow[]{-1.f, 0.f, 1.f, 2.f, 1.7f};
            assert(cpu.sample_one(follow, 5, p) == skip.sample_one(follow, 5, p));
        }
    }
}

void engine_guards_and_all_vetoed() {
    constexpr int V = 8;
    struct MockEngine {
        CpuRuntime l0_;
        float logits[V]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
        void* d_logits_ = logits;
        struct { int size = 1; } shard_;
        std::vector<void*> peers_;
        bool softcap = false;
        bool exl3_deferred_softcap() const noexcept { return softcap; }
        void read_topk_logits(int, int K, float* out_v, int* out_i) {
            for (int k = 0; k < K; ++k) { out_v[k] = -INFINITY; out_i[k] = 0; }
            for (int i = 0; i < V; ++i) {
                if (std::isfinite(logits[i]) && logits[i] > out_v[0]) {
                    out_v[0] = logits[i];
                    out_i[0] = i;
                }
            }
        }
        void read_all_logits(float* dst, int) { std::memcpy(dst, logits, sizeof(logits)); }
    };

    SamplingParams sp;
    sp.temperature = 0.0f;
    for (int i = 0; i < V; ++i) sp.logit_bias.push_back({i, -100.f});

    MockEngine eng;
    assert(engine_can_gpu_filter_logits(eng, sp, true));
    eng.shard_.size = 2;
    assert(!engine_can_gpu_filter_logits(eng, sp, true));
    eng.shard_.size = 1;
    eng.peers_.push_back(&eng);
    assert(!engine_can_gpu_filter_logits(eng, sp, true));
    eng.peers_.clear();
    eng.softcap = true;
    assert(!engine_can_gpu_filter_logits(eng, sp, true));
    eng.softcap = false;

    GpuLogitFilterPlan plan(sp, V);
    GpuLogitFilterDevice dev(eng.l0_, 1, 2, V);
    Sampler sampler(sp, {});
    std::set<int> eos;
    std::vector<float> host_row;
    int fb = 0, out_tok = -1;
    bool threw = false;
    try {
        (void)try_sample_gpu_filtered_row(eng, &dev, plan, V, sp, sampler, nullptr, eos, host_row, fb, out_tok);
    } catch (const std::runtime_error& e) {
        threw = (std::string_view(e.what()).find("no finite token remains after logit_bias") != std::string_view::npos);
    }
    assert(threw);
}

struct DoubleBufRt {
    using Kernel = const char*;
    int active_cl_ = 2, cmdlist_ = 1; // graph-recording state!
    int launches = 0, frees_h = 0, frees_d = 0, syncs = 0;
    int fail_alloc_at = -1, allocs = 0;
    size_t h2d_bytes = 0, d2h_bytes = 0;
    std::vector<std::unique_ptr<std::byte[]>> slabs;
    std::vector<std::string> launched_names;

    Kernel try_get_kernel(int mod, Kernel name) const { return mod == 2 ? name : nullptr; }
    void* alloc_host(size_t n) {
        if (fail_alloc_at >= 0 && allocs++ == fail_alloc_at) throw std::runtime_error("oom");
        slabs.push_back(std::make_unique<std::byte[]>(n));
        return slabs.back().get();
    }
    void* alloc_device(size_t n) {
        if (fail_alloc_at >= 0 && allocs++ == fail_alloc_at) throw std::runtime_error("oom");
        slabs.push_back(std::make_unique<std::byte[]>(n));
        return slabs.back().get();
    }
    void free_host(void*) { ++frees_h; }
    void free_device(void*, size_t) { ++frees_d; }
    void sync() { ++syncs; }
    void h2d(void* dst, const void* src, size_t n) {
        h2d_bytes += n;
        std::memcpy(dst, src, n);
    }
    void d2h(void* dst, const void* src, size_t n) {
        d2h_bytes += n;
        std::memcpy(dst, src, n);
    }
    template <class... Args>
    void launch(Kernel name, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const Args&...) {
        ++launches;
        launched_names.emplace_back(name);
    }
};

void double_buffer_and_zero_wait_sampler() {
    // 1. Double-buffered GpuLogitFilterDevice works during graph recording (active_cl_ != cmdlist_)
    //    and allows slot 1 to be uploaded while slot 0 is still pending.

    {
        constexpr int V = 128;
        DoubleBufRt rt;
        GpuLogitFilterDevice<DoubleBufRt, int> dev(rt, 1, 2, V);
        assert(dev.available() && dev.slot_stride_bytes() >= 64 && (dev.slot_stride_bytes() & 63u) == 0u);
        SamplingParams sp;
        sp.logit_bias = {{3, 1.5f}, {7, -100.f}};
        GpuLogitFilterPlan plan(sp, V);
        std::vector<float> logits(V, 0.0f);
        // Legacy apply() refuses during graph recording (active_cl_ != cmdlist_),
        // while split prepare_upload_slot + launch_slot succeeds on both slots 0 and 1!
        assert(!dev.apply(logits.data(), V, 0, plan));
        GpuLogitFilterDevice<DoubleBufRt, int>::PreparedSlot ps0{}, ps1{};
        assert(dev.prepare_upload_slot(0, plan, {}, ps0) && ps0.slot == 0 && dev.slot_pending(0) && !dev.slot_pending(1));
        assert(!dev.prepare_upload_slot(0, plan, {}, ps1)); // slot 0 still pending
        assert(dev.prepare_upload_slot(1, plan, {}, ps1) && ps1.slot == 1 && dev.slot_pending(1));
        assert(dev.launch_slot(logits.data(), V, 0, ps0));
        assert(dev.launch_slot(logits.data(), V, 0, ps1));
        assert(rt.launches == 2);
        dev.after_sync_slot(0);
        assert(!dev.slot_pending(0) && dev.slot_pending(1));
        dev.after_sync_all();
        assert(!dev.slot_pending(0) && !dev.slot_pending(1));
    }

    // 2. top64_draw_cpu_ref: greedy, top-K, min-p, top-p, top-64 miss fallback, NaN fallback.
    {
        const float top_v[4] = {4.0f, 3.5f, 1.0f, -2.0f};
        const int32_t top_i[4] = {10, 20, 30, 40};
        const auto g = top64_draw_cpu_ref(top_v, top_i, 4, 0, false, 0.f, 0.f, 0.0f, 0.95f, 0.0f, 7ULL, 1ULL);
        assert(g.token_id == 10 && g.flags == 0u && g.accepted_prob == 1.0f);

        const auto tk1 = top64_draw_cpu_ref(top_v, top_i, 4, 1, false, 0.f, 0.f, 0.8f, 0.95f, 0.0f, 7ULL, 2ULL);
        assert(tk1.token_id == 10 && tk1.flags == 0u);

        // min_p = 0.99 filters out everything except top_v[0] (exp((3.5-4.0)/1.0) = 0.6065 < 0.99)
        const auto mp = top64_draw_cpu_ref(top_v, top_i, 4, 0, false, 0.f, 0.f, 1.0f, 1.0f, 0.99f, 7ULL, 3ULL);
        assert(mp.token_id == 10 && mp.flags == 0u);

        // top_p with full mass much larger than top-K sum triggers FallbackCpu
        const auto miss = top64_draw_cpu_ref(top_v, top_i, 4, 0, true, 100.0f, 0.f, 1.0f, 0.95f, 0.0f, 7ULL, 4ULL);
        assert((miss.flags & core::kXeSampleOutFlagFallbackCpu) != 0u &&
               (miss.flags & core::kXeSampleOutFlagNonFinite) == 0u);

        // NaN flag from mass kernel triggers FallbackCpu | NonFinite
        const auto nf = top64_draw_cpu_ref(top_v, top_i, 4, 0, true, 1.0f, 1.0f, 1.0f, 0.95f, 0.0f, 7ULL, 5ULL);
        assert((nf.flags & core::kXeSampleOutFlagFallbackCpu) != 0u &&
               (nf.flags & core::kXeSampleOutFlagNonFinite) != 0u);
    }

    // 3. GpuZeroWaitSamplerDevice: kernel launches, 64B/row readback, partial-alloc RAII, XE_GPU_SAMPLE_DRAW=0 rollback.
    {
        ::unsetenv("XE_GPU_SAMPLE_DRAW");
        DoubleBufRt rt;
        {
            GpuZeroWaitSamplerDevice<DoubleBufRt, int> samp(rt, 1, 2, 8, 32);
            assert(samp.available() && samp.max_rows() == 8 && samp.dev_packets() && samp.host_packets());
            float dummy_logits[64]{};
            float dummy_topv[64]{};
            int32_t dummy_topi[64]{};
            assert(samp.enqueue_mass_rows(dummy_logits, dummy_topv, 2, 64, 64, 64, 0.8f));
            assert(samp.enqueue_coupled_gumbel_rows(dummy_logits, 2, 64, 64, 0.8f, 123ULL, 5ULL));
            assert(samp.enqueue_top64_draw_rows(dummy_topv, dummy_topi, 2, 64, 64, 40, true, 0.8f, 0.95f, 0.05f, 123ULL, 5ULL));
            samp.enqueue_readback_packets(2);
            assert(rt.launches == 5 && rt.d2h_bytes == 2u * sizeof(core::XeSamplerOutDev));
            assert(rt.launched_names[0] == "xe2_sample_mass_rows_s1");
            assert(rt.launched_names[1] == "xe2_sample_mass_rows_s2");
            assert(rt.launched_names[2] == "xe2_sample_gumbel_argmax_s1");
            assert(rt.launched_names[3] == "xe2_sample_gumbel_argmax_s2");
            assert(rt.launched_names[4] == "xe2_sample_top64_draw");
        }
        assert(rt.frees_h == 1 && rt.frees_d == 5);

        // Partial allocation OOM in constructor must free all earlier allocations (zero leak).
        DoubleBufRt oom_rt;
        oom_rt.fail_alloc_at = 3; // 4th allocation throws
        bool caught = false;
        try {
            GpuZeroWaitSamplerDevice<DoubleBufRt, int> samp(oom_rt, 1, 2, 4, 16);
            (void)samp;
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught && oom_rt.frees_d == 3 && oom_rt.frees_h == 0);

        // Rollback flag XE_GPU_SAMPLE_DRAW=0 cleanly disables device draw path with zero allocations.
        ::setenv("XE_GPU_SAMPLE_DRAW", "0", 1);
        DoubleBufRt off_rt;
        GpuZeroWaitSamplerDevice<DoubleBufRt, int> off_samp(off_rt, 1, 2, 4, 16);
        assert(!off_samp.available() && off_rt.allocs == 0);
        ::unsetenv("XE_GPU_SAMPLE_DRAW");
    }
}
} // namespace

int main() {
    penalty_streams();
    limits_and_fallback();
    grammar_masks();
    engine_guards_and_all_vetoed();
    double_buffer_and_zero_wait_sampler();
    std::puts("GPU logit filter: CPU reference, packed kernel simulation, grammar and RNG parity passed (0 ULP)");
}
