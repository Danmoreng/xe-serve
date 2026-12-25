// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/dense_batch_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

xe2::LlamaConfig test_cfg() {
    xe2::LlamaConfig c;
    c.model_type = "qwen3";
    c.hidden_size = 256;
    c.intermediate_size = 512;
    c.num_layers = 1;
    c.num_heads = 2;
    c.num_kv_heads = 2;
    c.head_dim = 128;
    c.vocab_size = 50000;
    c.has_qk_norm = true;
    return c;
}

struct FakeDense {
    xe2::LlamaConfig cfg_ = test_cfg();
    int max_seq_ = 32, num_slots_ = 2;
    bool use_graph_replay_ = false;
    std::mutex mu;
    std::condition_variable cv;
    bool hold = false, open = false, hold_decode = false;
    std::atomic<bool>* arm_after_first_done = nullptr;
    int prefill_entered = 0, prefill_done = 0, decode_calls = 0;
    std::vector<int> prefill_slots, prefill_begin, prefill_len, decode_slots_done;
    std::vector<std::vector<int>> kv{(size_t)num_slots_, std::vector<int>((size_t)max_seq_, -1)};
    std::thread::id worker_thread;
    int emit(int t) const { return (t + 1) % cfg_.vocab_size; }
    void prefill_slot(int slot, const int* ids, const int* positions, int m, int* out, bool all, float*) {
        (void)all;
        std::unique_lock lk(mu);
        if (worker_thread == std::thread::id{})
            worker_thread = std::this_thread::get_id();
        ++prefill_entered;
        prefill_slots.push_back(slot);
        prefill_begin.push_back(positions[0]);
        prefill_len.push_back(m);
        for (int i = 0; i < m; ++i)
            kv[(size_t)slot][(size_t)positions[i]] = ids[i];
        cv.notify_all();
        cv.wait(lk, [&] { return !hold || open; });
        ++prefill_done;
        if (prefill_done == 1 && arm_after_first_done)
            arm_after_first_done->store(true);
        if (out)
            for (int i = 0; i < m; ++i)
                out[i] = emit(ids[i]);
    }
    void decode_slots(int n, const int* slots, const int* toks, const int* positions, int* out, float*) {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return !hold_decode || open; });
        ++decode_calls;
        for (int i = 0; i < n; ++i) {
            decode_slots_done.push_back(slots[i]);
            kv[(size_t)slots[i]][(size_t)positions[i]] = toks[i];
            out[i] = emit(toks[i]);
        }
    }
    bool is_worker_thread() {
        std::lock_guard lk(mu);
        return worker_thread == std::this_thread::get_id();
    }
    void release() {
        {
            std::lock_guard lk(mu);
            open = true;
        }
        cv.notify_all();
    }
};

GenerateRequest request(std::vector<int32_t> p, int n = 1) {
    GenerateRequest r;
    r.prompt_ids = std::move(p);
    r.max_tokens = n;
    return r;
}
bool spin(const std::function<bool()>& f) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < end) {
        if (f())
            return true;
        std::this_thread::yield();
    }
    return f();
}
std::map<std::string, std::string> fields(const std::string& line) {
    std::map<std::string, std::string> out;
    size_t p = 0;
    while (p < line.size()) {
        const size_t e = line.find(' ', p);
        const auto part = line.substr(p, e == std::string::npos ? std::string::npos : e - p);
        const size_t eq = part.find('=');
        if (eq != std::string::npos)
            out[part.substr(0, eq)] = part.substr(eq + 1);
        if (e == std::string::npos)
            break;
        p = e + 1;
    }
    return out;
}

void test_geometry() {
    const auto qwen = test_cfg();
    auto llama = qwen;
    llama.model_type = "llama";
    llama.has_qk_norm = false;
    for (bool i8 : {false, true}) {
        auto lay = xe2::LlamaKvSlots::for_config(qwen, 8, i8);
        auto same = xe2::LlamaKvSlots::for_config(llama, 8, i8);
        assert(lay.data_bytes == same.data_bytes && lay.scale_bytes == same.scale_bytes);
        xe2::LlamaLayerWeights w;
        std::vector<uint8_t> k(2 * lay.data_bytes), v(2 * lay.data_bytes), ks(2 * lay.scale_bytes),
            vs(2 * lay.scale_bytes);
        w.k_cache = k.data();
        w.v_cache = v.data();
        w.k_scale = ks.data();
        w.v_scale = vs.data();
        auto a = lay.at(w, 0), b = lay.at(w, 1);
        assert((uint8_t*)b.k - (uint8_t*)a.k == (ptrdiff_t)lay.data_bytes);
        assert((uint8_t*)b.v - (uint8_t*)a.v == (ptrdiff_t)lay.data_bytes);
        assert(lay.data_bytes == size_t(8 * 2 * 128 * (i8 ? 1 : 2)));
        if (i8) {
            assert((uint8_t*)b.ks - (uint8_t*)a.ks == (ptrdiff_t)lay.scale_bytes);
            assert((uint8_t*)b.vs - (uint8_t*)a.vs == (ptrdiff_t)lay.scale_bytes);
            assert(lay.scale_bytes == 8 * 2 * sizeof(float));
        } else
            assert(!a.ks && !a.vs && lay.scale_bytes == 0);
    }
    assert(xe2::dense_batch_model("llama") && xe2::dense_batch_model("qwen3") &&
           xe2::dense_batch_model("inkling2_loop") && xe2::dense_batch_model("gemma4"));
    assert(!xe2::dense_batch_model("qwen3_hybrid") && !xe2::dense_batch_model("qwen4"));
    struct FakeRing : FakeDense {
        void reset_slot(int) {}
    };
    FakeRing ring;
    bool refused = false;
    try {
        xe2::DenseBatchScheduler ring_with_live_prefix(ring, 4, {99}, 1, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    assert(!refused);
}

void test_prefix_and_logs() {
    FakeDense e;
    std::mutex lm;
    std::vector<std::string> lines;
    {
        xe2::DenseBatchScheduler s(e, 4, {99}, 1, true, true, [&](const std::string& x) {
            std::lock_guard lk(lm);
            lines.push_back(x);
        });
        auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
        std::atomic<int> starts = 0;
        auto ra = request({1, 2, 3});
        ra.on_start = [&] { ++starts; };
        auto rb = request({8, 9, 10});
        rb.on_start = [&] { ++starts; };
        auto a = s.submit(ra, cb), b = s.submit(rb, cb);
        assert(starts == 2 && a.cached_tokens == 0 && b.cached_tokens == 0);
        auto hit = s.submit(request({1, 2, 3}), cb);
        assert(hit.cached_tokens == 2 && hit.prefix_result == PrefixCacheResult::Live && hit.prefill_tokens == 1);
        auto c = s.submit(request({4, 5, 6}), cb);
        assert(c.cached_tokens == 0 && c.prefix_result == PrefixCacheResult::Miss &&
               c.cache_miss_reason == "token_mismatch");
        auto hit2 = s.submit(request({1, 2, 3}), cb);
        assert(hit2.cached_tokens == 2);
        {
            std::lock_guard lk(e.mu);
            assert(e.kv[0][0] == 1 && e.kv[0][1] == 2 && e.kv[0][2] == 3);
            assert(e.kv[1][0] == 4 && e.kv[1][1] == 5 && e.kv[1][2] == 6);
        }
        auto one = s.submit(request({7}), cb);
        assert(one.cached_tokens == 0);
        auto sensitive = request({48321});
        sensitive.stop_strings.push_back("SENTINEL");
        (void)s.submit(sensitive, cb);
        try {
            (void)s.submit(request({2, 3}), [](int32_t, const xe2::TokenLogprobInfo*) -> bool {
                throw std::runtime_error("callback failure");
            });
            assert(false);
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()) == "callback failure");
        }
        {
            std::lock_guard lk(e.mu);
            assert(e.prefill_slots.size() >= 6);
            assert(e.prefill_slots[0] == 0 && e.prefill_slots[1] == 1); // cold A/B occupy both slots
            assert(e.prefill_slots[2] == 0 && e.prefill_begin[2] == 2 && e.prefill_len[2] == 1);
            assert(e.prefill_slots[3] == 1); // C evicts colder B after the A hit refreshes slot zero
            assert(e.prefill_slots[4] == 0);
        }
    }
    std::string all, line;
    {
        std::lock_guard lk(lm);
        assert(lines.size() == 8);
        line = lines.front();
        for (const auto& x : lines)
            all += x + "\n";
    }
    const auto f = fields(line);
    assert(f.at("id") == "j1" && f.at("prompt_tokens") == "3" && f.at("cached_tokens") == "0" &&
           f.at("recomputed_tokens") == "3");
    assert(f.at("tier") == "miss" && f.at("miss_reason") == "empty" && f.at("max_tokens") == "1" &&
           f.at("max_tokens_default") == "0");
    assert(f.at("wait_reason") == "not_blocked" && f.at("outcome") == "ok" && f.at("finish") == "length");
    const auto hitf = fields(lines.size() > 2 ? lines[2] : "");
    assert(hitf.at("id") == "j3" && hitf.at("cached_tokens") == "2" && hitf.at("recomputed_tokens") == "1" &&
           hitf.at("tier") == "live");
    const auto missf = fields(lines.size() > 3 ? lines[3] : "");
    assert(missf.at("tier") == "miss" && missf.at("miss_reason") == "token_mismatch");
    char* end = nullptr;
    const double qms = std::strtod(f.at("queue_ms").c_str(), &end);
    assert(end && *end == '\0' && qms >= 0.0);
    assert(all.find("48321") == std::string::npos && all.find("SENTINEL") == std::string::npos &&
           all.find("callback failure") == std::string::npos);
    {
        FakeDense off;
        xe2::DenseBatchScheduler s(off, 4, {99}, 1, false);
        auto st = s.submit(request({1, 2, 3}), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(st.prefix_result == PrefixCacheResult::Disabled && st.cached_tokens == 0 && st.prefill_tokens == 3);
    }
}

void test_longest_prefix_and_active_skip() {
    {
        FakeDense e;
        e.hold = true;
        xe2::DenseBatchScheduler s(e, 8, {99}, 1, true);
        auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
        auto first = std::async(std::launch::async, [&] { return s.submit(request({1, 2, 3, 4, 5}, 4), cb); });
        assert(spin([&] {
            std::lock_guard lk(e.mu);
            return e.prefill_entered == 1;
        }));
        auto second = std::async(std::launch::async, [&] { return s.submit(request({1, 2, 9, 10}), cb); });
        assert(spin([&] { return s.pending_count() == 1; }));
        e.release();
        (void)first.get();
        (void)second.get();
        auto st = s.submit(request({1, 2, 9, 11}), cb);
        assert(st.cached_tokens == 3);
        std::lock_guard lk(e.mu);
        assert(e.prefill_slots[0] == 0 && e.prefill_slots[1] == 1 &&
               e.prefill_slots[2] == 1); // longest, not first idle
    }
    {
        FakeDense e;
        e.hold = true;
        xe2::DenseBatchScheduler s(e, 4, {99}, 1, true);
        auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
        auto first = std::async(std::launch::async, [&] { return s.submit(request({1, 2, 3}, 4), cb); });
        assert(spin([&] {
            std::lock_guard lk(e.mu);
            return e.prefill_entered == 1;
        }));
        auto second = std::async(std::launch::async, [&] { return s.submit(request({1, 2, 3}), cb); });
        assert(spin([&] { return s.pending_count() == 1; }));
        e.release();
        (void)first.get();
        (void)second.get();
        std::lock_guard lk(e.mu);
        assert(e.prefill_slots.size() >= 2 && e.prefill_slots[0] == 0 &&
               e.prefill_slots[1] == 1); // active slot was not selected
    }
}

void test_generated_conversation_history() {
    FakeDense e;
    xe2::DenseBatchScheduler s(e, 8, {99}, 1, true);
    auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
    auto st =
        s.submit(request({1, 2}, 3), cb); // emits 3, then forwards 3 and 4; final output 5 is never forwarded
    assert(st.completion_tokens == 3);
    auto continued = s.submit(request({1, 2, 3, 4, 9}), cb);
    assert(continued.cached_tokens == 4 &&
           continued.prefill_tokens == 1); // decoded inputs extend the conversation
    FakeDense e2;
    xe2::DenseBatchScheduler s2(e2, 8, {99}, 1, true);
    (void)s2.submit(request({1, 2}, 3), cb);
    auto with_final = s2.submit(request({1, 2, 3, 4, 5, 9}), cb);
    assert(with_final.cached_tokens == 4); // not 5: the unforwarded final emitted token is absent
    FakeDense e3;
    xe2::DenseBatchScheduler s3(e3, 8, {99}, 1, true);
    (void)s3.submit(request({7, 2}), cb);
    auto one = s3.submit(request({7}), cb);
    assert(one.cached_tokens == 0 &&
           one.prefill_tokens == 1); // a length-one prompt is always clamped to a cold start
}

void test_queue_wait_log() {
    FakeDense e;
    e.num_slots_ = 1;
    e.hold = true;
    std::mutex lm;
    std::vector<std::string> lines;
    xe2::DenseBatchScheduler s(e, 4, {99}, 1, false, true, [&](const std::string& x) {
        std::lock_guard lk(lm);
        lines.push_back(x);
    });
    auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
    auto first = std::async(std::launch::async, [&] { return s.submit(request({1, 2}, 4), cb); });
    assert(spin([&] {
        std::lock_guard lk(e.mu);
        return e.prefill_entered == 1;
    }));
    std::atomic<int> probes = 0;
    auto second = std::async(std::launch::async, [&] {
        auto r = request({3, 4});
        r.abort_probe = [&] {
            ++probes;
            return false;
        };
        return s.submit(r, cb);
    });
    assert(spin([&] { return probes.load() >= 4; })); // pre-probe plus repeated healthy queue checks
    assert(s.pending_count() == 1 && s.queue_wait_stats()->free_slots() == 0);
    e.release();
    assert(first.get().completion_tokens == 4 && second.get().completion_tokens == 1);
    assert(s.queue_wait_stats()->blocked_iterations(xe2::QueueWaitReason::NoSlot) > 0);
    std::string line2;
    {
        std::lock_guard lk(lm);
        for (const auto& x : lines)
            if (x.find("id=j2 ") != std::string::npos)
                line2 = x;
    }
    const auto f = fields(line2);
    assert(line2.rfind("[req] ", 0) == 0);
    assert(f.at("wait_reason") == "no_slot" && f.at("tier") == "off" && f.at("outcome") == "ok" &&
           f.at("finish") == "length");
    char* end = nullptr;
    (void)std::strtod(f.at("queue_ms").c_str(), &end);
    assert(end && *end == '\0');
}

void test_cancellation() {
    {
        FakeDense e;
        xe2::DenseBatchScheduler s(e, 4, {99}, 1);
        std::atomic<bool> started = false;
        auto r = request({1, 2});
        r.abort_probe = [] { return true; };
        r.on_start = [&] { started = true; };
        auto st = s.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(st.prefill_tokens == 0 && st.completion_tokens == 0 && !started);
        std::lock_guard lk(e.mu);
        assert(e.prefill_entered == 0);
    }
    {
        FakeDense e;
        e.num_slots_ = 1;
        e.hold = true;
        xe2::DenseBatchScheduler s(e, 4, {99}, 1);
        auto first = std::async(std::launch::async, [&] {
            return s.submit(request({1, 2}), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(spin([&] {
            std::lock_guard lk(e.mu);
            return e.prefill_entered == 1;
        }));
        std::atomic<bool> abort = false, started = false;
        auto second = std::async(std::launch::async, [&] {
            auto r = request({3, 4});
            r.abort_probe = [&] { return abort.load(); };
            r.on_start = [&] { started = true; };
            return s.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(spin([&] { return s.pending_count() == 1; }));
        abort = true;
        assert(second.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        auto q = second.get();
        assert(q.prefill_tokens == 0 && q.completion_tokens == 0 && !started);
        assert(s.pending_count() == 0 && s.running_count() == 1);
        e.release();
        assert(first.get().completion_tokens == 1);
    }
    {
        FakeDense e;
        std::atomic<bool> trip = false, probe_entered = false, probe_on_worker = false;
        e.arm_after_first_done = &trip;
        xe2::DenseBatchScheduler s(e, 1, {99}, 1);
        std::promise<void> entered, release;
        auto entered_future = entered.get_future();
        auto release_future = release.get_future().share();
        auto first = std::async(std::launch::async, [&] {
            auto r = request({1, 2, 3}, 2);
            r.abort_probe = [&] {
                if (!trip.load())
                    return false;
                if (!probe_entered.exchange(true))
                    entered.set_value();
                if (e.is_worker_thread())
                    probe_on_worker = true;
                release_future.wait();
                return true;
            };
            return s.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(entered_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        auto second = std::async(std::launch::async, [&] {
            return s.submit(request({8, 9}, 3), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        assert(second.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        assert(second.get().completion_tokens == 3);
        {
            std::lock_guard lk(e.mu);
            assert(std::count(e.prefill_slots.begin(), e.prefill_slots.end(), 0) == 1);
        }
        assert(!probe_on_worker.load());
        release.set_value();
        assert(first.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        auto st = first.get();
        assert(st.prefill_tokens == 1 && st.completion_tokens == 0 && st.finish_reason == "stop");
    }
    {
        FakeDense e;
        std::atomic<bool> abort = false;
        e.arm_after_first_done =
            &abort; // arming inside the fake engine makes the next owner-thread probe deterministic
        xe2::DenseBatchScheduler s(e, 1, {99}, 1);
        auto fut = std::async(std::launch::async, [&] {
            auto r = request({1, 2, 3, 4}, 2);
            r.abort_probe = [&] { return abort.load(); };
            return s.submit(r, [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        });
        auto st = fut.get();
        assert(st.prefill_tokens == 1);
        assert(spin([&] { return s.queue_wait_stats()->free_slots() == 2; }));
        std::lock_guard lk(e.mu);
        assert(e.prefill_done == 1);
    }
    {
        FakeDense e;
        std::atomic<int> calls = 0;
        xe2::DenseBatchScheduler s(e, 4, {99}, 1);
        auto st = s.submit(request({1, 2}, 8), [&](int32_t, const xe2::TokenLogprobInfo*) {
            ++calls;
            return calls.load() == 1; // refuse the first decode output after the prefill token
        });
        assert(st.finish_reason == "stop" && st.completion_tokens < 8);
        assert(calls == 2); // no callback is invoked for the one overlapping decode token
        {
            std::lock_guard lk(e.mu);
            assert(e.decode_calls <= 2);
        }
        assert(s.queue_wait_stats()->free_slots() == 2);
        auto ok = s.submit(request({3, 4}, 1), [](int32_t, const xe2::TokenLogprobInfo*) { return true; });
        assert(ok.completion_tokens == 1);
    }
}

void test_multislot_disconnected_queue() {
    // Multi-slot scheduler: one long active request blocks admission; two more requests queue, the
    // first queued client disappears, and the remaining request is served once the slot pair frees up.
    FakeDense e;
    e.num_slots_ = 2;
    e.hold = true;
    xe2::DenseBatchScheduler s(e, 4, {99}, 1);
    auto cb = [](int32_t, const xe2::TokenLogprobInfo*) { return true; };
    auto a = std::async(std::launch::async, [&] { return s.submit(request({1, 2}, 2), cb); });
    assert(spin([&] {
        std::lock_guard lk(e.mu);
        return e.prefill_entered == 1;
    }));
    std::atomic<bool> abort_b{false}, started_b{false};
    auto b = std::async(std::launch::async, [&] {
        auto r = request({3, 4}, 2);
        r.abort_probe = [&] { return abort_b.load(); };
        r.on_start = [&] { started_b.store(true); };
        return s.submit(r, cb);
    });
    auto c = std::async(std::launch::async, [&] {
        return s.submit(request({5, 6}, 2), cb);
    });
    assert(spin([&] { return s.pending_count() == 2; }));
    abort_b.store(true);
    assert(b.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    auto bst = b.get();
    assert(bst.prefill_tokens == 0 && bst.completion_tokens == 0 && !started_b.load());
    assert(spin([&] { return s.pending_count() == 1; })); // cancelled queued request left the queue
    e.release();
    assert(a.get().completion_tokens == 2);
    assert(c.get().completion_tokens == 2);
    auto ok = s.submit(request({7, 8}, 1), cb);
    assert(ok.completion_tokens == 1);
    assert(s.pending_count() == 0 && s.queue_wait_stats()->free_slots() == 2);
}

} // namespace

int main() {
    test_geometry();
    test_prefix_and_logs();
    test_longest_prefix_and_active_skip();
    test_generated_conversation_history();
    test_queue_wait_log();
    test_cancellation();
    test_multislot_disconnected_queue();
    std::puts("test_dense_batch_v2_cpu: PASS");
}
