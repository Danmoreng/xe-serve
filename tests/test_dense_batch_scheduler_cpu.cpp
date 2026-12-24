// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only deterministic tests for the dense multi-slot scheduler using fake engine state.
#include "../src/dense_batch_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <latch>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

ze_command_list_handle_t fake_graph_handle(int tag) {
    static char storage[256][64] = {};
    assert(tag >= 0 && tag < 256);
    return reinterpret_cast<ze_command_list_handle_t>(&storage[tag][0]);
}

struct FakeGraphL0 {
    int syncs = 0;
    int executes = 0;
    std::function<void(ze_command_list_handle_t)> hook;
    void sync() { ++syncs; }
    void execute_recorded(ze_command_list_handle_t cl) {
        ++executes;
        if (hook) hook(cl);
    }
};

struct FakeInkling {
    struct Cfg { int unpadded_vocab_size = 64; } cfg_;
    FakeGraphL0 l0_;
    int max_seq_ = 64;
    int num_slots_ = 2;
    bool use_graph_replay_ = true;
    std::unordered_map<int, ze_command_list_handle_t> slot_graphs_;
    int h_slot_toks_[16] = {};
    int h_slot_pos_[16] = {};
    int h_slot_out_[16] = {};

    std::mutex mu;
    std::condition_variable cv;
    bool hold_first_prefill = false;
    bool release_first_prefill = false;
    bool hold_decode2 = false;
    bool release_decode2 = false;
    int prefill_entered = 0;
    int decode2_entered = 0;
    int fail_prompt_first = -1;
    int forced_logit_token = -1;
    int reset_count = 0;
    int decode_calls = 0;
    int max_decode_batch = 0;
    std::vector<int> reset_slots;
    std::vector<std::vector<int>> decode_slot_sets;
    std::vector<int> prefill_lens;
    int next_graph_tag = 0;
    bool publish_graph_handles = true;

    explicit FakeInkling(int slots = 2) : num_slots_(slots) {
        l0_.hook = [this](ze_command_list_handle_t cl) {
            int n = 0;
            for (const auto& [key, graph] : slot_graphs_) if (graph == cl) n = key;
            assert(n > 0);
            for (int i = 0; i < n; ++i) h_slot_out_[i] = emit(h_slot_toks_[i]);
        };
    }

    int emit(int tok) const { return (tok + 1) % cfg_.unpadded_vocab_size; }

    void reset_slot(int slot) {
        std::lock_guard<std::mutex> lk(mu);
        ++reset_count;
        reset_slots.push_back(slot);
    }

    void fill_logits(float* logits, int rows, int preferred) {
        for (int r = 0; r < rows; ++r) {
            float* row = logits + (size_t)r * cfg_.unpadded_vocab_size;
            for (int i = 0; i < cfg_.unpadded_vocab_size; ++i) row[i] = -1000.0f;
            row[preferred] = 1000.0f;
        }
    }

    void prefill_slot(int slot, const int* ids, const int* positions, int m, int* out, bool all_logits,
                      float* logits) {
        assert(slot >= 0 && slot < num_slots_);
        assert(!all_logits);
        {
            std::unique_lock<std::mutex> lk(mu);
            ++prefill_entered;
            prefill_lens.push_back(m);
        }
        if (hold_first_prefill) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return release_first_prefill; });
        }
        if (fail_prompt_first >= 0 && positions[0] == 0 && ids[0] == fail_prompt_first) {
            throw std::runtime_error("injected prefill failure");
        }
        if (out) out[0] = emit(ids[m - 1]);
        if (logits) fill_logits(logits, 1, forced_logit_token >= 0 ? forced_logit_token : emit(ids[m - 1]));
    }

    void decode_slots(int n, const int* slot_ids, const int* toks, const int* positions, int* out,
                      float* logits) {
        assert(n > 0 && n <= num_slots_);
        if (hold_decode2 && n == 2) {
            std::unique_lock<std::mutex> lk(mu);
            ++decode2_entered;
            cv.wait(lk, [&] { return release_decode2; });
        }
        bool canonical = true;
        for (int i = 0; i < n; ++i) canonical = canonical && slot_ids[i] == i;
        {
            std::lock_guard<std::mutex> lk(mu);
            ++decode_calls;
            max_decode_batch = std::max(max_decode_batch, n);
            decode_slot_sets.emplace_back(slot_ids, slot_ids + n);
        }
        if (use_graph_replay_ && canonical) {
            auto it = slot_graphs_.find(n);
            if (publish_graph_handles && it == slot_graphs_.end()) {
                it = slot_graphs_.emplace(n, fake_graph_handle(64 + (next_graph_tag++))).first;
            }
            for (int i = 0; i < n; ++i) {
                h_slot_toks_[i] = toks[i];
                h_slot_pos_[i] = positions[i];
                h_slot_out_[i] = emit(toks[i]);
                if (out) out[i] = h_slot_out_[i];
            }
        } else {
            for (int i = 0; i < n; ++i) if (out) out[i] = emit(toks[i]);
        }
        if (logits) fill_logits(logits, n, forced_logit_token >= 0 ? forced_logit_token : 3);
    }

    void open_first_prefill() {
        std::lock_guard<std::mutex> lk(mu);
        release_first_prefill = true;
        cv.notify_all();
    }
    void open_decode2() {
        std::lock_guard<std::mutex> lk(mu);
        release_decode2 = true;
        cv.notify_all();
    }
};

struct FakeLlama {
    struct Cfg { int vocab_size = 64; } cfg_;
    FakeGraphL0 l0_;
    int max_seq_ = 1024;
    int num_slots_ = 4;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;
    std::unordered_map<int, ze_command_list_handle_t> graph_slots_;
    int h_graph_tok_[32] = {};
    int h_graph_pos_[32] = {};
    int h_graph_out_[32] = {};
    int h_slot_ids_[32] = {};
    int* d_slot_ids_ = nullptr;
    int decode_calls = 0;
    int next_graph_tag = 32;

    FakeLlama() {
        l0_.hook = [this](ze_command_list_handle_t cl) {
            int key = -1;
            for (const auto& [k, graph] : graph_slots_) if (graph == cl) key = k;
            assert(key >= 0);
            const int n = key >> 4;
            for (int i = 0; i < n; ++i) h_graph_out_[i] = (h_graph_tok_[i] + 1) % cfg_.vocab_size;
        };
    }

    void prefill_slot(int, const int*, const int*, int, int*, bool, float*) {}
    void decode_slots(int n, const int* slot_ids, const int* toks, const int* positions, int* out, float*) {
        ++decode_calls;
        int maxpos = 0;
        for (int i = 0; i < n; ++i) maxpos = std::max(maxpos, positions[i]);
        if (use_graph_replay_) {
            const int key = (n << 4) | xe2::llama_split_bucket_for_pos(maxpos);
            auto it = graph_slots_.find(key);
            if (it == graph_slots_.end()) it = graph_slots_.emplace(key, fake_graph_handle(next_graph_tag++)).first;
            for (int i = 0; i < n; ++i) {
                h_graph_tok_[i] = toks[i];
                h_graph_pos_[i] = positions[i];
                h_slot_ids_[i] = slot_ids[i];
                h_graph_out_[i] = (toks[i] + 1) % cfg_.vocab_size;
                if (out) out[i] = h_graph_out_[i];
            }
        } else {
            for (int i = 0; i < n; ++i) if (out) out[i] = (toks[i] + 1) % cfg_.vocab_size;
        }
    }
};

GenerateRequest req(std::vector<int32_t> prompt, int max_tokens = 8) {
    GenerateRequest r;
    r.prompt_ids = std::move(prompt);
    r.max_tokens = max_tokens;
    return r;
}

bool wait_until(const std::function<bool()>& pred, int ms = 2000) {
    for (int i = 0; i < ms; ++i) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

int ink_prefill_entered(FakeInkling& e) {
    std::lock_guard<std::mutex> lk(e.mu);
    return e.prefill_entered;
}
int ink_decode2_entered(FakeInkling& e) {
    std::lock_guard<std::mutex> lk(e.mu);
    return e.decode2_entered;
}

void test_batching_slots_and_reuse() {
    FakeInkling eng(2);
    eng.hold_first_prefill = true;
    {
        xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
        auto a = std::async(std::launch::async, [&] {
            return sched.submit(req({1, 2, 3, 4}, 6), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(wait_until([&] { return ink_prefill_entered(eng) == 1; }));
        auto b = std::async(std::launch::async, [&] {
            return sched.submit(req({10, 11}, 6), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(wait_until([&] { return sched.pending_count() == 1; }));
        eng.open_first_prefill();
        const GenerateStats sa = a.get();
        const GenerateStats sb = b.get();
        assert(sa.prompt_tokens == 4 && sb.prompt_tokens == 2);
        assert(sa.completion_tokens == 6 && sb.completion_tokens == 6);
        assert(sa.finish_reason == "length" && sb.finish_reason == "length");
        std::lock_guard<std::mutex> lk(eng.mu);
        assert(eng.max_decode_batch == 2);
        assert(eng.reset_count == 2);
        assert(std::find(eng.decode_slot_sets.begin(), eng.decode_slot_sets.end(), std::vector<int>{0, 1}) !=
               eng.decode_slot_sets.end());
    }

    FakeInkling one(1);
    {
        xe2::DenseBatchScheduler sched(one, 4, {99}, 1);
        auto s1 = sched.submit(req({1, 2}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        auto s2 = sched.submit(req({3, 4}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(s1.completion_tokens == 2 && s2.completion_tokens == 2);
        std::lock_guard<std::mutex> lk(one.mu);
        assert(one.reset_count == 2);
        assert(one.reset_slots.size() == 2 && one.reset_slots[0] == 0 && one.reset_slots[1] == 0);
    }
}

void test_callback_cancellation_isolated() {
    FakeInkling eng(2);
    eng.hold_first_prefill = true;
    eng.hold_decode2 = true;
    xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
    std::atomic<int> b_callbacks{0};
    auto a = std::async(std::launch::async, [&] {
        return sched.submit(req({1, 2}, 7), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
    });
    assert(wait_until([&] { return ink_prefill_entered(eng) == 1; }));
    auto b = std::async(std::launch::async, [&] {
        return sched.submit(req({10, 11}, 7), [&](int32_t, const xe2::TokenLogprobInfo*) {
            ++b_callbacks;
            (void)wait_until([&] { return ink_decode2_entered(eng) == 1; });
            return false;
        });
    });
    assert(wait_until([&] { return sched.pending_count() == 1; }));
    eng.open_first_prefill();
    assert(wait_until([&] { return ink_decode2_entered(eng) == 1; }));
    assert(wait_until([&] { return b_callbacks.load() > 0; }));
    assert(wait_until([&] { return sched.cancel_marks() == 1; }));
    eng.open_decode2();
    const GenerateStats sa = a.get();
    const GenerateStats sb = b.get();
    assert(sa.completion_tokens == 7 && sa.finish_reason == "length");
    assert(sb.completion_tokens < 7);
}

void test_eos_length_exceptions_and_abort() {
    {
        FakeInkling eng(1);
        xe2::DenseBatchScheduler sched(eng, 4, {5}, 1);
        int streamed = 0;
        auto st = sched.submit(req({0, 1}, 10), [&](int32_t tok, const xe2::TokenLogprobInfo*) {
            assert(tok != 5);
            ++streamed;
            return true;
        });
        assert(st.finish_reason == "stop");
        assert(st.completion_tokens == 4); // 2, 3, 4, and EOS 5 is counted but not streamed
        assert(streamed == 3);
    }
    {
        FakeInkling eng(1);
        xe2::DenseBatchScheduler sched(eng, 4, {}, 1);
        auto st = sched.submit(req({1, 2}, 3), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(st.finish_reason == "length" && st.completion_tokens == 3);
    }
    {
        FakeInkling eng(1);
        eng.fail_prompt_first = 9;
        xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
        bool threw = false;
        try {
            (void)sched.submit(req({9, 1}, 3), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("injected") != std::string::npos;
        }
        assert(threw);
        auto ok = sched.submit(req({1, 2}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(ok.completion_tokens == 2);
        bool callback_threw = false;
        try {
            (void)sched.submit(req({1, 2}, 2), [](int32_t, const xe2::TokenLogprobInfo*) -> bool {
                throw std::runtime_error("callback failure");
            });
        } catch (const std::runtime_error& e) {
            callback_threw = std::string(e.what()) == "callback failure";
        }
        assert(callback_threw);
        auto after = sched.submit(req({1, 2}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(after.completion_tokens == 2);
    }
    {
        FakeInkling eng(1);
        eng.hold_first_prefill = true;
        xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
        auto first = std::async(std::launch::async, [&] {
            return sched.submit(req({1, 2}, 4), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(wait_until([&] { return ink_prefill_entered(eng) == 1; }));
        std::atomic<bool> abort_second{false};
        std::atomic<bool> probe_after_armed{false};
        auto second = std::async(std::launch::async, [&] {
            GenerateRequest r = req({3, 4}, 4);
            r.abort_probe = [&] {
                const bool abort = abort_second.load();
                if (abort) probe_after_armed.store(true);
                return abort;
            };
            return sched.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(wait_until([&] { return sched.pending_count() == 1; }));
        abort_second.store(true);
        assert(wait_until([&] { return probe_after_armed.load(); }));
        assert(wait_until([&] { return sched.cancel_marks() == 1; }));
        eng.open_first_prefill();
        const GenerateStats s2 = second.get();
        assert(s2.completion_tokens == 0 && s2.prefill_tokens == 0);
        const GenerateStats s1 = first.get();
        assert(s1.completion_tokens == 4);
    }
}

void test_sampled_logits() {
    FakeInkling eng(1);
    eng.forced_logit_token = 7;
    xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
    GenerateRequest r = req({1, 2}, 2);
    r.sampling.temperature = 1.0f;
    r.sampling.top_p = 1.0f;
    std::vector<int> seen;
    auto st = sched.submit(r, [&](int32_t tok, const xe2::TokenLogprobInfo*) {
        seen.push_back((int)tok);
        return true;
    });
    assert(st.completion_tokens == 2);
    assert(!seen.empty() && seen[0] == 7);
}

void test_graph_cache_llama() {
    FakeLlama eng;
    xe2::core::StepGraphCache<uint32_t> cache;
    const int slots2[2] = {0, 1};
    int toks[2] = {2, 3};
    int pos[2] = {100, 127};
    int out[2] = {};
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, slots2, toks, pos, out, false));
    assert(eng.decode_calls == 1 && eng.l0_.executes == 0);
    const int key0 = (2 << 4) | xe2::llama_split_bucket_for_pos(127);
    assert(eng.graph_slots_.count(key0) == 1);

    toks[0] = 8; toks[1] = 9;
    eng.imm_dirty_ = true;
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, slots2, toks, pos, out, false));
    assert(eng.decode_calls == 1 && eng.l0_.executes == 1);
    assert(eng.l0_.syncs == 1 && !eng.imm_dirty_);
    assert(out[0] == 9 && out[1] == 10);

    pos[1] = 128; // split-depth boundary: the Llama key changes and must record a distinct graph
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, slots2, toks, pos, out, false));
    const int key1 = (2 << 4) | xe2::llama_split_bucket_for_pos(128);
    assert(key1 != key0 && eng.graph_slots_.count(key1) == 1);
    assert(eng.decode_calls == 2);

    // Non-canonical slot assignment replays the same recorded graph through the slot table.
    const int hole[2] = {0, 2};
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, hole, toks, pos, out, false));
    assert(eng.decode_calls == 2 && eng.l0_.executes == 2);
    assert(eng.h_slot_ids_[0] == 0 && eng.h_slot_ids_[1] == 2);
    bool bad_slot_rejected = false;
    const int bad_slot[2] = {0, 4};
    try {
        (void)xe2::dense_decode_slots_step_graph(eng, cache, 2, bad_slot, toks, pos, out, false);
    } catch (const std::invalid_argument&) {
        bad_slot_rejected = true;
    }
    assert(bad_slot_rejected);
    assert(!xe2::dense_decode_slots_step_graph(eng, cache, 2, slots2, toks, pos, out, true));
}

void test_graph_cache_inkling() {
    FakeInkling eng(4);
    xe2::core::StepGraphCache<uint32_t> cache;
    const int slots[2] = {0, 1};
    const int toks[2] = {3, 4};
    const int pos[2] = {5, 6};
    int out[2] = {};
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, slots, toks, pos, out, false));
    assert(eng.decode_calls == 1 && eng.l0_.executes == 0);
    assert(eng.slot_graphs_.count(2) == 1);
    assert(xe2::dense_decode_slots_step_graph(eng, cache, 2, slots, toks, pos, out, false));
    assert(eng.decode_calls == 1 && eng.l0_.executes == 1);
    assert(out[0] == 4 && out[1] == 5);

    FakeInkling no_handle(4);
    no_handle.publish_graph_handles = false;
    xe2::core::StepGraphCache<uint32_t> miss_cache;
    assert(xe2::dense_decode_slots_step_graph(no_handle, miss_cache, 2, slots, toks, pos, out, false));
    assert(no_handle.decode_calls == 1 && no_handle.l0_.executes == 0);
}

struct FakeTop64 {
    struct Cfg { int vocab_size = 128; } cfg_;
    int max_seq_ = 256;
    int num_slots_ = 3;
    bool use_graph_replay_ = false;
    bool force_fallback = false;
    std::mutex mu;
    std::condition_variable cv;
    int prefill_entered = 0;
    bool hold_first_prefill = false;
    bool release_first_prefill = false;
    bool hold_third_prefill = false;
    bool release_third_prefill = false;
    int full_logits_decodes = 0;
    int top64_calls = 0;
    int topk_calls = 0;
    int fallback_calls = 0;
    int max_batch = 0;
    int seen_mixed_3 = 0;
    int zero_temp_seen = 0;
    int generated_tokens[3] = {};
    std::vector<int> last_slots;

    void fill_row(float* row, int preferred) const {
        for (int i = 0; i < cfg_.vocab_size; ++i) row[i] = -1000.0f;
        row[preferred] = 100.0f;
    }

    void prefill_slot(int slot, const int* ids, const int*, int m, int* out, bool, float* logits) {
        int entered = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            entered = ++prefill_entered;
        }
        const bool hold = (entered == 1 && hold_first_prefill) || (entered == 3 && hold_third_prefill);
        if (hold) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                return (entered == 1 && release_first_prefill) || (entered == 3 && release_third_prefill);
            });
        }
        if (out) for (int i = 0; i < m; ++i) out[i] = (ids[i] + 1) % cfg_.vocab_size;
        if (logits) fill_row(logits, 11);
        if (out) {
            std::lock_guard<std::mutex> lk(mu);
            ++generated_tokens[slot];
        }
    }

    void decode_slots(int n, const int* slot_ids, const int*, const int*, int* out, float* logits) {
        std::lock_guard<std::mutex> lk(mu);
        if (logits) ++full_logits_decodes;
        max_batch = std::max(max_batch, n);
        if (n == 3) ++seen_mixed_3;
        last_slots.assign(slot_ids, slot_ids + n);
        for (int i = 0; i < n; ++i) {
            out[i] = 5 + slot_ids[i];
            ++generated_tokens[slot_ids[i]];
        }
    }

    void read_topk_logits(int n, int K, float* val, int* idx) {
        std::lock_guard<std::mutex> lk(mu);
        ++topk_calls;
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < K; ++k) {
                val[(size_t)r * K + k] = (k == 0) ? 100.0f : -1000.0f;
                idx[(size_t)r * K + k] = (k == 0) ? (10 + r) : k;
            }
        }
    }

    void read_top64_and_mass_rows(int n, const float* temps, xe2::GpuTop64Mass* out) {
        std::lock_guard<std::mutex> lk(mu);
        ++top64_calls;
        for (int r = 0; r < n; ++r) {
            if (temps[r] == 0.0f) ++zero_temp_seen;
            for (int k = 0; k < xe2::GpuTop64Mass::K; ++k) {
                out[r].val[k] = (k == 0) ? 100.0f : -1000.0f;
                out[r].idx[k] = (k == 0) ? (20 + r) : k;
            }
            out[r].mass = force_fallback ? 1000.0f : 1.0f;
            out[r].row_has_nan = false;
        }
    }

    void read_last_logits_row(int, float* dst) {
        std::lock_guard<std::mutex> lk(mu);
        ++fallback_calls;
        fill_row(dst, 42);
    }

    void open_first_prefill() {
        std::lock_guard<std::mutex> lk(mu);
        release_first_prefill = true;
        cv.notify_all();
    }

    void open_third_prefill() {
        std::lock_guard<std::mutex> lk(mu);
        release_third_prefill = true;
        cv.notify_all();
    }
};

void test_nucleus_and_mixed_top64() {
    // Mixed batch: nucleus (top_k=0, top_p=0.95) + top-k (top_k=20) + greedy (T=0.0) without full-logits D2H.
    {
        constexpr int mix_tokens = 96;
        std::atomic<int> nuc_callbacks{0}, tk_callbacks{0};
        FakeTop64 eng;
        eng.hold_first_prefill = true;
        eng.hold_third_prefill = true;
        xe2::DenseBatchScheduler sched(eng, 4, {127}, 1);
        auto nuc = std::async(std::launch::async, [&] {
            GenerateRequest r = req({1, 2}, mix_tokens);
            r.sampling.temperature = 1.0f;
            r.sampling.top_p = 0.95f;
            r.sampling.top_k = 0;
            return sched.submit(r, [&](int32_t, const xe2::TokenLogprobInfo*) { ++nuc_callbacks; return true; });
        });
        assert(wait_until([&] { std::lock_guard<std::mutex> lk(eng.mu); return eng.prefill_entered == 1; }));
        auto tk = std::async(std::launch::async, [&] {
            GenerateRequest r = req({3, 4}, mix_tokens);
            r.sampling.temperature = 1.0f;
            r.sampling.top_p = 0.95f;
            r.sampling.top_k = 20;
            return sched.submit(r, [&](int32_t, const xe2::TokenLogprobInfo*) { ++tk_callbacks; return true; });
        });
        auto gr = std::async(std::launch::async, [&] {
            GenerateRequest r = req({5, 6}, mix_tokens);
            r.sampling.temperature = 0.0f;
            return sched.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(wait_until([&] { return sched.pending_count() == 2; }));
        eng.open_first_prefill();
        assert(wait_until([&] { std::lock_guard<std::mutex> lk(eng.mu); return eng.prefill_entered == 3; }));
        assert(wait_until([&] {
            std::lock_guard<std::mutex> lk(eng.mu);
            return eng.generated_tokens[0] - nuc_callbacks.load() < 2 &&
                   eng.generated_tokens[1] - tk_callbacks.load() < 2;
        }));
        eng.open_third_prefill();
        const auto s1 = nuc.get();
        const auto s2 = tk.get();
        const auto s3 = gr.get();
        assert(s1.completion_tokens == mix_tokens && s2.completion_tokens == mix_tokens && s3.completion_tokens == mix_tokens);
        std::lock_guard<std::mutex> lk(eng.mu);
        if (!(eng.full_logits_decodes == 0 && eng.top64_calls > 0 && eng.fallback_calls == 0 &&
              eng.seen_mixed_3 > 0 && eng.zero_temp_seen > 0)) {
            std::fprintf(stderr, "full=%d top64=%d topk=%d fb=%d max_b=%d mixed3=%d zero_t=%d\n",
                         eng.full_logits_decodes, eng.top64_calls, eng.topk_calls, eng.fallback_calls,
                         eng.max_batch, eng.seen_mixed_3, eng.zero_temp_seen);
        }
        assert(eng.full_logits_decodes == 0);
        assert(eng.top64_calls > 0);
        assert(eng.fallback_calls == 0);
        assert(eng.seen_mixed_3 > 0 && eng.zero_temp_seen > 0);
    }
    // Nucleus fallback: when mass > top-64 sum, the scheduler falls back to read_last_logits_row for that row only.
    {
        FakeTop64 eng;
        eng.force_fallback = true;
        xe2::DenseBatchScheduler sched(eng, 4, {127}, 1);
        GenerateRequest r = req({1, 2}, 2);
        r.sampling.temperature = 1.0f;
        r.sampling.top_p = 0.95f;
        r.sampling.top_k = 0;
        std::vector<int> seen;
        const auto s = sched.submit(r, [&](int32_t tok, const xe2::TokenLogprobInfo*) {
            seen.push_back((int)tok);
            return true;
        });
        assert(s.completion_tokens == 2 && seen.size() == 2 && seen[1] == 42);
        std::lock_guard<std::mutex> lk(eng.mu);
        assert(eng.full_logits_decodes == 0 && eng.fallback_calls == 1);
    }
}

struct FakeT2Engine {
    struct Cfg { int vocab_size = 64; } cfg_;
    int max_seq_ = 2048;
    int num_slots_ = 1;
    bool use_graph_replay_ = false;
    std::vector<std::vector<int>> snapshots;
    int restore_calls = 0;
    int capture_calls = 0;
    int restored_len = 0;
    std::vector<int> prefill_starts;
    bool prefill_done = false;

    bool t2_prefix_cache_enabled() const { return true; }
    xe2::LlamaT2Hit restore_t2_prefix(const std::vector<int>& prompt, int min_len, int) {
        ++restore_calls;
        int best = 0;
        for (const auto& stored : snapshots) {
            int common = 0;
            const int lim = std::min<int>((int)stored.size(), (int)prompt.size() - 1);
            while (common < lim && stored[(size_t)common] == prompt[(size_t)common]) ++common;
            best = std::max(best, common);
        }
        if (best < min_len) return {};
        restored_len = best;
        return xe2::LlamaT2Hit{best};
    }
    bool capture_t2_prefix(const std::vector<int>& tokens, int) {
        ++capture_calls;
        snapshots.push_back(tokens);
        return true;
    }
    void prefill_slot(int slot, const int* ids, const int* positions, int m, int* out, bool, float* logits) {
        assert(slot == 0);
        if (!prefill_done) prefill_starts.push_back(positions[0]);
        prefill_done = true;
        if (out) for (int i = 0; i < m; ++i) out[i] = (ids[i] + 1) % cfg_.vocab_size;
        if (logits) {
            for (int i = 0; i < cfg_.vocab_size; ++i) logits[i] = -1000.0f;
            logits[out ? out[0] : 0] = 1000.0f;
        }
    }
    void decode_slots(int n, const int*, const int* toks, const int*, int* out, float*) {
        for (int i = 0; i < n; ++i) if (out) out[i] = (toks[i] + 1) % cfg_.vocab_size;
    }
};

void test_tier2_prefix_cache_restore_capture() {
    FakeT2Engine eng;
    xe2::DenseBatchScheduler sched(eng, 8, {63}, 1, true);
    auto s1 = sched.submit(req({1, 2, 3, 4, 5}, 4), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
    assert(s1.completion_tokens == 4);
    assert(eng.capture_calls == 1);
    assert((int)eng.snapshots.size() == 1 && (int)eng.snapshots[0].size() == 8);
    assert(eng.snapshots[0][0] == 1 && eng.snapshots[0][4] == 5 && eng.snapshots[0][7] == 8);

    // Overwrite the live slot with a different prompt so its live history no longer matches A.
    eng.prefill_done = false;
    eng.prefill_starts.clear();
    auto s2 = sched.submit(req({20, 21}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
    assert(s2.prefix_result == PrefixCacheResult::Miss);
    assert(eng.capture_calls == 2);

    // A matching prompt now restores from the Tier-2 snapshot instead of live slot state.
    eng.prefill_done = false;
    eng.prefill_starts.clear();
    auto s3 = sched.submit(req({1, 2, 3, 4, 5, 6, 7}, 2), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
    assert(s3.completion_tokens == 2);
    assert(s3.prefix_result == PrefixCacheResult::Snapshot);
    assert(s3.cached_tokens == 6);
    assert(eng.restore_calls == 3 && eng.restored_len == 6);
    assert(!eng.prefill_starts.empty() && eng.prefill_starts.back() == 6);
    assert(eng.capture_calls == 3);
}

struct FakeDensePair {
    struct Cfg { int vocab_size = 128; } cfg_;
    int max_seq_ = 4096;
    int num_slots_ = 2;
    bool use_graph_replay_ = false;

    void prefill_slot(int, const int* ids, const int*, int m, int* out, bool, float* logits) {
        if (out) out[0] = (ids[m - 1] + 1) % cfg_.vocab_size;
        if (logits) {
            for (int i = 0; i < cfg_.vocab_size; ++i) logits[i] = -1000.0f;
            logits[out ? out[0] : 0] = 1000.0f;
        }
    }
    void decode_slots(int n, const int*, const int* toks, const int*, int* out, float*) {
        for (int i = 0; i < n; ++i) if (out) out[i] = (toks[i] + 1) % cfg_.vocab_size;
    }
};

struct ThrowingTier2 final : xe2::DensePrefixTier2 {
    std::atomic<int> captures{0};
    std::function<void()> on_restore;
    int restore(int, const std::vector<int32_t>&, double*) override {
        if (on_restore) on_restore();
        return 0;
    }
    int64_t capture(int, int, const std::vector<int32_t>&, double* ms) override {
        if (ms) *ms = 0.0;
        if (captures.fetch_add(1, std::memory_order_relaxed) == 1)
            throw std::runtime_error("injected tier2 capture failure");
        return 64;
    }
    size_t entries() const override { return 0; }
    size_t bytes() const override { return 0; }
};

// Two jobs can finish in one batched decode. A throwing optional Tier-2 capture
// on the second job is contained to that completion path and cannot strand the first consumer.
void test_tier2_capture_throw_isolated() {
    FakeDensePair eng;
    ThrowingTier2 tier2;
    std::latch restore_entered(1), both_pending(1);
    tier2.on_restore = [&] {
        if (!restore_entered.try_wait()) {
            restore_entered.count_down();
            both_pending.wait();
        }
    };
    // The sink throws on any use: request logging is disabled, so the only way it could run is the
    // worker's capture-failure path, which must report on stderr instead and never throw there.
    xe2::DenseBatchScheduler sched(eng, 4096, {127}, 1, true, false,
                                   [](const std::string&) { throw std::runtime_error("sink must be unused"); }, &tier2);
    std::vector<int32_t> prompt(2040, 9);
    auto run = [&] {
        return sched.submit(req(prompt, 10), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
    };
    auto first = std::async(std::launch::async, run);
    // The first admission blocks inside the tier2 restore seam until the second job is in the
    // pending queue, so both are admitted in one pass and finish in the same decode batch.
    restore_entered.wait();
    auto second = std::async(std::launch::async, run);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (sched.pending_count() == 0) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    both_pending.count_down();
    assert(first.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    assert(second.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto s1 = first.get();
    const auto s2 = second.get();
    assert(s1.completion_tokens == 10 && s2.completion_tokens == 10);
    assert(tier2.captures.load(std::memory_order_relaxed) == 2);
}

// A finished job must not stay referenced by the scheduler: its request carries the HTTP metrics handle (in
// on_start), and a held reference kept xe_serve_num_requests_running above 0 while the server was idle.
void test_finished_job_released() {
    FakeInkling eng(1);
    xe2::DenseBatchScheduler sched(eng, 4, {99}, 1);
    auto token = std::make_shared<int>(0);
    {
        GenerateRequest r = req({1, 2}, 3);
        r.on_start = [token] {};
        auto st = sched.submit(std::move(r), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(st.completion_tokens == 3);
    }
    for (int i = 0; i < 200 && token.use_count() > 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(token.use_count() == 1);
}

} // namespace

int main() {
    assert(xe2::dense_batch_model("qwen3_5"));
    assert(xe2::dense_batch_model("qwen3_5_text"));
    assert(!xe2::dense_batch_model("qwen4_exp"));
    test_batching_slots_and_reuse();
    test_callback_cancellation_isolated();
    test_eos_length_exceptions_and_abort();
    test_sampled_logits();
    test_graph_cache_llama();
    test_graph_cache_inkling();
    test_nucleus_and_mixed_top64();
    test_tier2_prefix_cache_restore_capture();
    test_tier2_capture_throw_isolated();
    test_finished_job_released();
    std::puts("test_dense_batch_scheduler_cpu: PASS");
    return 0;
}
