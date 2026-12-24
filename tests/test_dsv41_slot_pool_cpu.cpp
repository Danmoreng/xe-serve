// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU concurrency tests for the extracted DeepSeek-V4.1 slot pool. A fake pipeline records genuine batching
// and injects forward/logits failures; no GPU or production test-only branch is involved.
#include "dsv41_slot_pool.hpp"

#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <new>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct FakePrefixSnap {
    int pos = 0;
};
struct FakeConfig {
    int vocab = 3;
};

struct TestLogits {
    std::vector<float> values;
    int* assign_calls = nullptr;
    bool throw_on_second_assign = false;

    void assign(const float* first, const float* last) {
        if (assign_calls) ++*assign_calls;
        if (throw_on_second_assign && assign_calls && *assign_calls == 2) throw std::bad_alloc();
        values.assign(first, last);
    }
};

struct FakePipeline {
    using PrefixSnap = FakePrefixSnap;
    enum class Mode { Normal, ThrowForward, MalformedLogits };

    FakeConfig cfg;
    Mode mode = Mode::Normal;
    std::vector<std::vector<xe2::DsSlotStep>> batches;
    int bind_calls = 0;

    const FakeConfig& config() const { return cfg; }
    void bind_slot(int) { ++bind_calls; }
    void save_hot_profile() {}

    std::vector<int32_t> forward_slots(const std::vector<xe2::DsSlotStep>& active, std::vector<float>* logits) {
        batches.push_back(active);
        if (mode == Mode::ThrowForward) throw std::bad_alloc();
        std::vector<int32_t> out;
        out.reserve(active.size());
        for (const auto& s : active) out.push_back(s.token + 1);
        if (logits) {
            if (mode == Mode::MalformedLogits) {
                logits->assign(1, -1.0f);
            } else {
                logits->resize(active.size() * (size_t)cfg.vocab);
                for (size_t row = 0; row < active.size(); ++row) {
                    for (int j = 0; j < cfg.vocab; ++j) {
                        (*logits)[row * (size_t)cfg.vocab + (size_t)j] =
                            1000.0f + (float)active[row].token * 100.0f + (float)j;
                    }
                }
            }
        }
        return out;
    }
    size_t batch_count() const { return batches.size(); }
    std::vector<xe2::DsSlotStep> last_batch() const {
        return batches.empty() ? std::vector<xe2::DsSlotStep>{} : batches.back();
    }
};

enum class ErrorKind { None, BadAlloc, LogicError, OtherException, Unknown };

struct StepResult {
    int32_t token = -1;
    ErrorKind kind = ErrorKind::None;
    std::string error;
};

template<class T>
void require_ready(std::future<T>& f, const char* label) {
    if (f.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
        std::fprintf(stderr, "TIMEOUT: %s did not complete within 3s\n", label);
        std::fflush(stderr);
        std::_Exit(1);
    }
}

StepResult observe_step(std::future<int32_t>& f) {
    try {
        return {f.get(), ErrorKind::None, {}};
    } catch (const std::bad_alloc& e) {
        return {-1, ErrorKind::BadAlloc, e.what()};
    } catch (const std::logic_error& e) {
        return {-1, ErrorKind::LogicError, e.what()};
    } catch (const std::exception& e) {
        return {-1, ErrorKind::OtherException, e.what()};
    } catch (...) {
        return {-1, ErrorKind::Unknown, "unknown exception"};
    }
}

struct PairRun {
    StepResult a, b;
    size_t batches = 0;
    std::vector<xe2::DsSlotStep> batch;
};

using Pool = xe2::Dsv41SlotPool<FakePipeline, TestLogits>;

PairRun run_pair(FakePipeline& pipe, TestLogits& la, TestLogits& lb, bool want_logits = true) {
    Pool pool(pipe, 2, false, 1 << 20, std::chrono::milliseconds(2000));
    const std::vector<int> prompt_a{1, 2, 3}, prompt_b{4, 5, 6};
    auto never_abort = [] { return false; };
    PairRun r;
    {
        Pool::Turn ta(pool, prompt_a, never_abort);
        Pool::Turn tb(pool, prompt_b, never_abort);
        ta.start_writing();
        tb.start_writing();
        std::barrier sync(2);
        auto fa = std::async(std::launch::async, [&] {
            sync.arrive_and_wait();
            return ta.step(10, 20, want_logits, &la);
        });
        auto fb = std::async(std::launch::async, [&] {
            sync.arrive_and_wait();
            return tb.step(30, 40, want_logits, &lb);
        });
        require_ready(fa, "first concurrent step");
        require_ready(fb, "second concurrent step");
        r.a = observe_step(fa);
        r.b = observe_step(fb);
        r.batches = pipe.batch_count();
        r.batch = pipe.last_batch();
    }

    pipe.mode = FakePipeline::Mode::Normal;
    struct ReadmitResult {
        int32_t token = -1;
        std::vector<float> logits;
        int bind_calls = 0;
    };
    auto fr = std::async(std::launch::async, [&] {
        Pool::Turn turn(pool, {7, 8, 9}, never_abort);
        turn.hold_for_prefill();
        turn.release_prefill();
        turn.start_writing();
        TestLogits logits;
        const int32_t token = turn.step(40, 50, true, &logits);
        return ReadmitResult{token, logits.values, pipe.bind_calls};
    });
    require_ready(fr, "same-pool readmission");
    ReadmitResult rr;
    try {
        rr = fr.get();
    } catch (...) {
    }
    check(rr.token == 41 && rr.logits == std::vector<float>{5000.f, 5001.f, 5002.f},
          "DSV41 slot pool readmits, prefills and steps on the same pool after the shared step");
    check(rr.bind_calls == 1, "DSV41 slot pool binds the readmitted slot following failures");
    return r;
}

bool same_batched_rows(const std::vector<xe2::DsSlotStep>& batch) {
    return batch.size() == 2 &&
           ((batch[0].token == 10 && batch[1].token == 30) || (batch[0].token == 30 && batch[1].token == 10));
}

void test_normal_batched_step() {
    FakePipeline pipe;
    TestLogits la, lb;
    const auto r = run_pair(pipe, la, lb);
    check(r.a.kind == ErrorKind::None && r.b.kind == ErrorKind::None && r.a.token == 11 && r.b.token == 31,
          "DSV41 slot pool normal concurrent step returns token+1 for both writers");
    check(r.batches == 1 && same_batched_rows(r.batch), "DSV41 slot pool genuinely batches both writers into one forward");
    const std::vector<float> wa{2000.f, 2001.f, 2002.f};
    const std::vector<float> wb{4000.f, 4001.f, 4002.f};
    check(la.values == wa && lb.values == wb, "DSV41 slot pool normal step assigns distinct per-row logits");
}

void test_forward_exception_reaches_both() {
    FakePipeline pipe;
    pipe.mode = FakePipeline::Mode::ThrowForward;
    TestLogits la, lb;
    const auto r = run_pair(pipe, la, lb);
    check(r.batches == 1 && same_batched_rows(r.batch), "DSV41 slot pool dequeues both writers before injected forward failure");
    check(r.a.kind == ErrorKind::BadAlloc && r.b.kind == ErrorKind::BadAlloc && r.a.error == r.b.error,
          "DSV41 slot pool forward failure completes both writers as bad_alloc");
}

void test_logits_assign_exception_reaches_both() {
    FakePipeline pipe;
    TestLogits la, lb;
    int calls = 0;
    la.assign_calls = &calls;
    lb.assign_calls = &calls;
    la.throw_on_second_assign = true;
    lb.throw_on_second_assign = true;
    const auto r = run_pair(pipe, la, lb);
    check(r.a.kind == ErrorKind::BadAlloc && r.b.kind == ErrorKind::BadAlloc && r.a.error == r.b.error,
          "DSV41 slot pool logits assign failure completes both writers as bad_alloc");
    check(r.batches == 1 && same_batched_rows(r.batch), "DSV41 slot pool logits failure used one genuine two-row batch");
}

void test_malformed_logits_shape_reaches_both() {
    FakePipeline pipe;
    pipe.mode = FakePipeline::Mode::MalformedLogits;
    TestLogits la, lb;
    const auto r = run_pair(pipe, la, lb);
    check(r.a.kind == ErrorKind::LogicError && r.b.kind == ErrorKind::LogicError &&
              r.a.error == "deepseek_v41: forward_slots returned wrong output shape" && r.a.error == r.b.error,
          "DSV41 slot pool malformed logits length is logic_error with exact message for both writers");
}

} // namespace

int main() {
    test_normal_batched_step();
    test_forward_exception_reaches_both();
    test_logits_assign_exception_reaches_both();
    test_malformed_logits_shape_reaches_both();
    if (g_fail) {
        std::printf("test_dsv41_slot_pool_cpu: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("test_dsv41_slot_pool_cpu: ALL PASSED\n");
    return 0;
}
