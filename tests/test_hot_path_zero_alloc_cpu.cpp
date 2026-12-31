// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// G3: Runtime operator new zero-heap-churn hot-path gate.
//
// Overrides global operator new / operator delete with a thread_local allocation
// counter (armed only after warmup) to prove 0 heap allocations per token step in:
//   1. Sampler::sample_nucleus_from_topk (standard top_p AND min_p + nucleus),
//      plus Sampler::sample_from_topk / sample_small_logits / sample_small_logits_filtered.
//   2. SpecAdaptiveBackoff (healthy, cooldown, probe, reset) +
//      clamp_spec_accepted / clamp_spec_accepted_tokens.
//   3. Warm StructuredOutput mask lookup (Dense CachedMask::mask, thinking_topk_unblocked,
//      and warm cache-hit invariants via grammar_cache_stats).
//
// Self-contained CPU test; no GPU or Level Zero required.

#include "../src/gpu_sampler_filter.hpp"
#include "../src/json_mini.hpp"
#include "../src/repetition_guard.hpp"
#include "../src/sampler.hpp"
#include "../src/spec_adaptive_backoff.hpp"
#include "../src/structured_output.hpp"
#include "../src/thinking_budget.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

// Atomics + memory barriers prevent GCC's -fassume-sane-operators-new-delete from assuming
// global operator new cannot modify these thread-local counters across calls.
thread_local std::atomic<bool> g_track_allocs{false};
thread_local std::atomic<uint64_t> g_alloc_count{0};
thread_local std::atomic<uint64_t> g_alloc_bytes{0};

__attribute__((noinline)) void* tracked_malloc(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
        g_alloc_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    }
    return std::malloc(n ? n : 1u);
}

__attribute__((noinline)) void* tracked_aligned_alloc(std::size_t n, std::size_t align) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
        g_alloc_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    }
    const std::size_t a = align < sizeof(void*) ? sizeof(void*) : align;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, a, n ? n : 1u) != 0) return nullptr;
    return ptr;
}

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t n) {
    if (void* p = tracked_malloc(n)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void* operator new[](std::size_t n) {
    if (void* p = tracked_malloc(n)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return tracked_malloc(n); }
__attribute__((noinline)) void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return tracked_malloc(n); }
__attribute__((noinline)) void* operator new(std::size_t n, std::align_val_t al) {
    if (void* p = tracked_aligned_alloc(n, static_cast<std::size_t>(al))) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void* operator new[](std::size_t n, std::align_val_t al) {
    if (void* p = tracked_aligned_alloc(n, static_cast<std::size_t>(al))) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void* operator new(std::size_t n, std::align_val_t al, const std::nothrow_t&) noexcept {
    return tracked_aligned_alloc(n, static_cast<std::size_t>(al));
}
__attribute__((noinline)) void* operator new[](std::size_t n, std::align_val_t al, const std::nothrow_t&) noexcept {
    return tracked_aligned_alloc(n, static_cast<std::size_t>(al));
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

using namespace xe2;

namespace {

struct AllocGuard {
    bool prev_track = false;
    AllocGuard() : prev_track(g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.store(0u, std::memory_order_relaxed);
        g_alloc_bytes.store(0u, std::memory_order_relaxed);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        g_track_allocs.store(true, std::memory_order_release);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    ~AllocGuard() {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        g_track_allocs.store(prev_track, std::memory_order_release);
    }
    __attribute__((noinline)) uint64_t count() const {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        return g_alloc_count.load(std::memory_order_acquire);
    }
    __attribute__((noinline)) uint64_t bytes() const {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        return g_alloc_bytes.load(std::memory_order_acquire);
    }
};

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        ++g_failed;
    }
}

void pass(const std::string& name) {
    std::printf("[PASS] %s\n", name.c_str());
    ++g_passed;
}

// Escape pointer through a volatile sink so -O2 allocation elision cannot remove the heap allocation.
volatile void* g_escape_sink = nullptr;

__attribute__((noinline)) void test_alloc_guard_not_blind() {
    const int before = g_failed;
    uint64_t seen = 0;
    uint64_t seen_bytes = 0;
    {
        AllocGuard guard;
        std::vector<int> v;
        v.reserve(64);
        v.push_back(12345);
        g_escape_sink = v.data();
        seen = guard.count();
        seen_bytes = guard.bytes();
    }
    check(seen >= 1 && seen_bytes >= 64u * sizeof(int),
          "AllocGuard catches global operator new (hook is not blind; got count=" + std::to_string(seen) + ")");
    if (g_failed == before) pass("AllocGuard self-check (operator new hook active, caught " + std::to_string(seen) + " alloc / " + std::to_string(seen_bytes) + " B)");
}

GpuTop64Mass make_sharp_top64() {
    GpuTop64Mass g{};
    double sum = 0.0;
    for (int i = 0; i < GpuTop64Mass::K; ++i) {
        // Steep geometric drop so nucleus (top_p=0.95) and min_p=0.05 both lie well within top-64.
        g.val[i] = 10.0f - 0.35f * static_cast<float>(i);
        g.idx[i] = 100 + i * 7;
        sum += std::exp(static_cast<double>(g.val[i] - g.val[0]));
    }
    g.mass = static_cast<float>(sum);
    g.row_has_nan = false;
    return g;
}

void test_sampler_zero_alloc() {
    const int before = g_failed;
    constexpr int kVocab = 151936;
    const GpuTop64Mass g = make_sharp_top64();

    // 1. Standard top_p nucleus from GPU top-64 (min_p = 0).
    {
        Sampler sampler(20261218ULL);
        SamplingParams p;
        p.temperature = 1.0f;
        p.top_p = 0.95f;
        p.top_k = 0;
        p.min_p = 0.0f;

        int tok = -1;
        for (int w = 0; w < 2; ++w) {
            check(sampler.sample_nucleus_from_topk(g, kVocab, p, tok), "warmup top_p draw accepted");
        }
        uint64_t allocs = 0, bytes = 0;
        int accepted = 0;
        {
            AllocGuard guard;
            for (int step = 0; step < 500; ++step) {
                if (sampler.sample_nucleus_from_topk(g, kVocab, p, tok)) ++accepted;
            }
            allocs = guard.count();
            bytes = guard.bytes();
        }
        check(accepted == 500, "all 500 top_p draws accepted from GPU top-64");
        check(allocs == 0 && bytes == 0,
              "sample_nucleus_from_topk(top_p): expected 0 allocs, got " + std::to_string(allocs));
    }

    // 2. min_p + nucleus from GPU top-64 (exercises keep_nucleus + radix_sort_u32 reuse).
    {
        Sampler sampler(20261219ULL);
        SamplingParams p;
        p.temperature = 0.8f;
        p.top_p = 0.95f;
        p.top_k = 0;
        p.min_p = 0.05f;

        int tok = -1;
        for (int w = 0; w < 2; ++w) {
            check(sampler.sample_nucleus_from_topk(g, kVocab, p, tok), "warmup min_p+nucleus draw accepted");
        }
        uint64_t allocs = 0, bytes = 0;
        int accepted = 0;
        {
            AllocGuard guard;
            for (int step = 0; step < 500; ++step) {
                if (sampler.sample_nucleus_from_topk(g, kVocab, p, tok)) ++accepted;
            }
            allocs = guard.count();
            bytes = guard.bytes();
        }
        check(accepted == 500, "all 500 min_p+nucleus draws accepted from GPU top-64");
        check(allocs == 0 && bytes == 0,
              "sample_nucleus_from_topk(min_p+nucleus): expected 0 allocs, got " + std::to_string(allocs));
    }

    // 3. sample_from_topk + sample_small_logits + sample_small_logits_filtered.
    {
        Sampler sampler(20261220ULL);
        SamplingParams p;
        p.temperature = 1.0f;
        p.top_k = 20;
        p.top_p = 0.95f;
        p.min_p = 0.05f;

        float probs[16] = {};
        (void)sampler.sample_from_topk(g.val, g.idx, GpuTop64Mass::K, p);
        (void)sampler.sample_small_logits(g.val, 16, 1.0f, probs);
        (void)sampler.sample_small_logits_filtered(g.val, 16, p, probs);

        uint64_t allocs = 0, bytes = 0;
        int sink = 0;
        {
            AllocGuard guard;
            for (int step = 0; step < 500; ++step) {
                sink ^= sampler.sample_from_topk(g.val, g.idx, GpuTop64Mass::K, p);
                sink ^= sampler.sample_small_logits(g.val, 16, 1.0f, probs);
                sink ^= sampler.sample_small_logits_filtered(g.val, 16, p, probs);
            }
            allocs = guard.count();
            bytes = guard.bytes();
        }
        check(sink != 0x7fffffff, "prevent dead-code elimination of sampler calls");
        check(allocs == 0 && bytes == 0,
              "sample_from_topk/sample_small_logits: expected 0 allocs, got " + std::to_string(allocs));
    }

    // top_p=0 is a valid HTTP setting meaning "keep only the best token"; the filtered draft sampler must
    // apply the same nucleus cut as the full sampler instead of returning the whole candidate distribution.
    {
        Sampler sampler(7ULL);
        SamplingParams p;
        p.temperature = 1.0f;
        p.top_p = 0.0f;
        p.top_k = 0;
        const float scores[8] = {0.05f, 0.04f, 0.03f, -1.0f, 2.0f, 1.9f, -5.0f, -6.0f};
        float probs[8] = {};
        bool ok = true;
        for (int i = 0; i < 32; ++i) {
            const int chosen = sampler.sample_small_logits_filtered(scores, 8, p, probs);
            if (chosen != 4 || probs[4] != 1.0f || probs[0] != 0.0f) ok = false;
        }
        check(ok, "sample_small_logits_filtered top_p=0 draws only the argmax with one-hot probabilities");
    }

    if (g_failed == before) {
        pass("Sampler::sample_nucleus_from_topk (top_p & min_p+nucleus) + topk/small_logits: 0 heap allocs / 500 steps");
    }
}

void test_spec_backoff_and_clamp_zero_alloc() {
    const int before = g_failed;
    unsetenv("XE_SPEC_NO_BACKOFF");
    const std::set<int> eos{2, 3};
    SpecAdaptiveBackoff bo;

    // Warmup one cycle outside the guard.
    (void)bo.choose_k(7);
    bo.on_round(7, 3);
    bo.reset();

    const int drafts_eos0[4] = {2, 20, 30, 40};
    const int drafts_mid[5] = {11, 12, 3, 14, 15};
    const int drafts_clean[4] = {10, 20, 30, 40};

    uint64_t allocs = 0, bytes = 0;
    int checksum = 0;
    {
        AllocGuard guard;
        for (int round = 0; round < 1000; ++round) {
            const int k = bo.choose_k(7);
            if (k == 0) {
                bo.tick();
            } else {
                const int acc = (round % 13 < 6) ? 0 : (round % 5);
                bo.on_round(k, acc);
            }
            int n_acc = 4;
            int bonus = 99;
            checksum += clamp_spec_accepted_tokens(drafts_eos0, n_acc, bonus, 5, 64, true, eos);
            n_acc = 4;
            bonus = 99;
            checksum += clamp_spec_accepted_tokens(drafts_mid, n_acc, bonus, 10, 64, true, eos);
            n_acc = 4;
            bonus = 77;
            checksum += clamp_spec_accepted_tokens(drafts_clean, n_acc, bonus, 13, 16, true, eos);
            const auto res = clamp_spec_accepted(drafts_clean, 3, 40, 2, 64, true, eos);
            checksum += res.n_commit;
        }
        allocs = guard.count();
        bytes = guard.bytes();
    }
    check(checksum > 0, "spec clamp loop produced non-trivial commits");
    check(allocs == 0 && bytes == 0,
          "SpecAdaptiveBackoff + clamp_spec_accepted_tokens: expected 0 allocs, got " + std::to_string(allocs));
    if (g_failed == before) {
        pass("SpecAdaptiveBackoff + clamp_spec_accepted_tokens: 0 heap allocs / 1000 rounds");
    }
}

void build_dense_json_tokenizer(Tokenizer& tok, int& eos_id, int& think_end_id, int& open_brace_id) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-zero-alloc-tok-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);

    // >4,096 valid key-opening tokens after `{` forces CachedMask::Kind::Dense (> kSparseLimit = 4096),
    // exercising the zero-alloc warm Dense mask path as well as thinking_topk_unblocked.
    std::vector<std::string> pieces = {
        "{", "}", "[", "]", ":", ",", "\"", " ", "\n", "true", "false", "null",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "\"tool\":", "\"search\"", "\"fetch\"", "hello", "world", "</think>{", "</think>bad"
    };
    for (int i = 0; i < 4200; ++i) {
        pieces.push_back("\"k" + std::to_string(i));
    }

    std::ostringstream oss;
    oss << "{\"model\":{\"type\":\"BPE\",\"vocab\":{";
    const int n = static_cast<int>(pieces.size());
    for (int i = 0; i < n; ++i) {
        if (i > 0) oss << ",";
        oss << json_escape(pieces[static_cast<size_t>(i)]) << ":" << i;
    }
    think_end_id = n;
    eos_id = n + 1;
    oss << "},\"merges\":[]},\"added_tokens\":["
        << "{\"id\":" << think_end_id << ",\"content\":\"</think>\",\"special\":true},"
        << "{\"id\":" << eos_id << ",\"content\":\"<eos>\",\"special\":true}"
        << "]}";

    {
        std::ofstream out(dir / "tokenizer.json");
        out << oss.str();
    }
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "load synthetic BPE tokenizer for structured zero-alloc check");
    open_brace_id = tok.token_to_id("{");
    check(open_brace_id >= 0, "lookup '{' token id");
}

void test_structured_output_warm_mask_zero_alloc() {
    const int before = g_failed;
    Tokenizer tok;
    int eos_id = -1, think_end_id = -1, open_brace_id = -1;
    build_dense_json_tokenizer(tok, eos_id, think_end_id, open_brace_id);
    const auto vocab = build_structured_vocabulary(tok);
    const std::set<int> eos{eos_id};
    const int V = static_cast<int>(tok.vocab_size());

    const auto spec = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    check(spec.grammar != nullptr, "compiled json_object grammar");

    // 1. Warm Dense CachedMask::mask() lookup: after 1 warmup call to populate mask_cache,
    //    subsequent mask() calls on the same warm state must perform 0 heap allocations.
    {
        StructuredOutput out(spec, tok, vocab, /*starts_in_thinking=*/false);
        out.accept(open_brace_id);

        std::vector<float> base_logits(static_cast<size_t>(V), 1.0f);
        std::vector<float> logits(static_cast<size_t>(V), 1.0f);

        // Cold warmup call builds and caches the Dense mask (verify our hook also sees cross-TU allocations!).
        uint64_t cold_allocs = 0;
        {
            AllocGuard cold_guard;
            out.mask(logits.data(), V, eos);
            cold_allocs = cold_guard.count();
        }
        check(cold_allocs >= 1,
              "cold StructuredOutput::mask allocated CachedMask (proves cross-TU operator new hook works)");
        const auto stats_before = grammar_cache_stats(spec);

        uint64_t allocs = 0, bytes = 0;
        {
            AllocGuard guard;
            for (int step = 0; step < 200; ++step) {
                std::memcpy(logits.data(), base_logits.data(), static_cast<size_t>(V) * sizeof(float));
                out.mask(logits.data(), V, eos);
                (void)out.complete();
                (void)out.is_thinking();
                (void)out.can_jump_forward(false);
            }
            allocs = guard.count();
            bytes = guard.bytes();
        }
        const auto stats_after = grammar_cache_stats(spec);
        check(stats_after.mask_misses == stats_before.mask_misses,
              "warm StructuredOutput::mask incurred 0 cache misses");
        check(stats_after.mask_hits == stats_before.mask_hits + 200u,
              "warm StructuredOutput::mask hit CachedMask 200/200 times");
        check(std::isinf(logits[static_cast<size_t>(eos_id)]) && logits[static_cast<size_t>(eos_id)] < 0.0f,
              "warm mask still blocks EOS inside open JSON object");
        check(allocs == 0 && bytes == 0,
              "warm StructuredOutput::mask (Dense): expected 0 allocs, got " + std::to_string(allocs));
    }

    // 2. Warm thinking_topk_unblocked() fast path during reasoning must perform 0 heap allocations.
    {
        StructuredOutput out(spec, tok, vocab, /*starts_in_thinking=*/true);
        const int hello_id = tok.token_to_id("hello");
        const int world_id = tok.token_to_id("world");
        check(hello_id >= 0 && world_id >= 0, "lookup reasoning body token ids");

        float vals[64];
        int ids[64];
        for (int i = 0; i < 64; ++i) {
            vals[i] = 5.0f - 0.05f * static_cast<float>(i);
            ids[i] = (i % 2 == 0) ? hello_id : world_id;
        }
        check(out.thinking_topk_unblocked(vals, ids, 64, eos), "warmup thinking_topk_unblocked returns true");

        uint64_t allocs = 0, bytes = 0;
        int ok_count = 0;
        {
            AllocGuard guard;
            for (int step = 0; step < 200; ++step) {
                if (out.thinking_topk_unblocked(vals, ids, 64, eos)) ++ok_count;
            }
            allocs = guard.count();
            bytes = guard.bytes();
        }
        check(ok_count == 200, "all 200 thinking_topk_unblocked calls passed");
        check(allocs == 0 && bytes == 0,
              "StructuredOutput::thinking_topk_unblocked: expected 0 allocs, got " + std::to_string(allocs));
    }

    if (g_failed == before) {
        pass("StructuredOutput warm CachedMask::mask + thinking_topk_unblocked: 0 heap allocs / 200 steps");
    }
}


void test_gpu_filter_zero_alloc() {
    const int before = g_failed;
    Tokenizer tok;
    int eos_id, close, brace;
    build_dense_json_tokenizer(tok, eos_id, close, brace);
    const auto vocabulary = build_structured_vocabulary(tok);
    const int V = static_cast<int>(tok.vocab_size());
    const std::set<int> eos{eos_id};
    const auto spec = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    StructuredOutput out(spec, tok, vocabulary, false), thinking(spec, tok, vocabulary, true);
    const auto start = out.save_state();
    (void)out.prepare_gpu_bitmask(eos);
    out.accept(brace);
    (void)out.prepare_gpu_bitmask(eos);
    const auto strict = parse_response_format(JsonParser::parse(
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"bool","schema":{"type":"boolean"}}}})"));
    StructuredOutput bools(strict, tok, vocabulary, false);
    (void)bools.prepare_gpu_bitmask(eos);
    SamplingParams p;
    p.penalty_last_n = 7;
    p.presence_penalty = 0.3f;
    p.frequency_penalty = 0.11f;
    p.logit_bias = {{1, 32.f}, {17, -100.f}};
    GpuLogitFilterPlan sliding(p, V);
    p.repetition_penalty = 1.25f;
    GpuLogitFilterPlan persistent(p, V);
    const auto stats_before = grammar_cache_stats(spec);
    uint64_t allocs, bytes;
    int ok = 0;
    {
        AllocGuard guard;
        for (int i = 0; i < 500; ++i) {
            out.restore_state(start);
            auto sparse = out.prepare_gpu_bitmask(eos);
            ok += !!(sparse.bitmask_words[brace >> 5] & (1u << (brace & 31)));
            out.accept(brace);
            auto dense = out.prepare_gpu_bitmask(eos, i + 20);
            ok += dense.kind == GrammarGpuMaskView::Kind::Bitmask;
            ok += thinking.prepare_gpu_bitmask(close).bitmask_words == nullptr;
            ok += bools.prepare_gpu_bitmask(eos).num_words == (V + 31) / 32;
            ok += sliding.push_generated(32 + i) && sliding.items().size() <= 9;
            ok += persistent.push_generated(32 + i) && persistent.items().size() == static_cast<size_t>(i + 3);
        }
        allocs = guard.count();
        bytes = guard.bytes();
    }
    check(ok == 3000 && grammar_cache_stats(spec).mask_misses == stats_before.mask_misses,
          "warm GPU filters cover changing prefixes and incremental sparse windows");
    check(allocs == 0 && bytes == 0, "warm GPU filter allocations: " + std::to_string(allocs));
    if (g_failed == before) pass("StructuredOutput::prepare_gpu_bitmask + GpuLogitFilterPlan: 0 heap allocs / 500 steps");
}

void test_repetition_guard_and_spiral_zero_alloc() {
    const int before = g_failed;
    uint64_t allocs = 0, bytes = 0;
    int hits = 0;
    {
        AllocGuard guard;
        RepetitionGuard rg;
        for (int i = 0; i < 2000; ++i) {
            hits += rg.observe(1000 + ((i * 2654435761u) % 5000u)) ? 1 : 0;
        }
        rg.reset();
        for (int r = 0; r < 3; ++r) {
            for (int j = 0; j < 64; ++j) hits += rg.observe(50000 + j) ? 1 : 0;
        }

        SpiralMonitor::Config cfg;
        cfg.window_chars = 128;
        cfg.stall_windows = 3;
        SpiralMonitor sm(cfg);
        constexpr std::string_view kChunk =
            "Wait actually checking src/worker.cpp compute_loss batch_size 0x70000001 xe2::LoopState ptr->state. ";
        for (int i = 0; i < 8; ++i) hits += sm.observe_text(kChunk) ? 1 : 0;
        hits += sm.finish_window() ? 1 : 0;
        sm.reset();

        allocs = guard.count();
        bytes = guard.bytes();
    }
    check(hits >= 2, "RepetitionGuard + SpiralMonitor tripped inside zero-alloc test");
    check(allocs == 0 && bytes == 0,
          "RepetitionGuard + SpiralMonitor: expected 0 allocs, got " + std::to_string(allocs));
    if (g_failed == before) {
        pass("RepetitionGuard (short/long/wrap) + SpiralMonitor: 0 heap allocs");
    }
}

}  // namespace

int main() {
    test_alloc_guard_not_blind();
    test_sampler_zero_alloc();
    test_spec_backoff_and_clamp_zero_alloc();
    test_structured_output_warm_mask_zero_alloc();
    test_gpu_filter_zero_alloc();
    test_repetition_guard_and_spiral_zero_alloc();
    std::printf("\nG3 hot-path zero-alloc gate: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
