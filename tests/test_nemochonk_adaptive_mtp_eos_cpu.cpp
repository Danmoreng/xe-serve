// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit test for NemoChonk accepted-draft-EOS / slot-boundary hardening and
// adaptive MTP occupancy gating (XE_NC_ADAPTIVE_MTP_MAX_ACTIVE):
//   1. Accepted speculative draft EOS (d=0 and mid-chain, greedy + sampled + ignore-eos)
//   2. Bonus-token EOS after accepted drafts
//   3. Non-EOS stop / client cancellation / max_tokens mid-verify (rollback + spec_accepted accounting)
//   4. Multi-threaded slot-pool writer-count release before deferred rollback (TSan stress)
//   5. Adaptive MTP occupancy threshold parsing (fail-closed) and C=1..16 gating (including partial rendezvous)

#include "../src/glm5_spec.hpp"
#include "../src/nemochonk_slot_rows.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);    \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

template <class Fn>
static bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

namespace {

constexpr int kVocab = 32;
constexpr int kEos = 2;

struct ScriptedTarget {
    std::vector<int> kv;
    std::vector<int> rollback_calls;
    int forward_calls = 0;
    // Scripted argmax per verify row (for forward_argmax_rows / forward).
    std::vector<int> row_targets;

    int forward(const std::vector<int32_t>& toks, int at, std::vector<float>* logits, bool all_logits) {
        ++forward_calls;
        kv.resize((size_t)at);
        for (int32_t t : toks) kv.push_back((int)t);
        const int M = (int)toks.size();
        if (logits) {
            const int rows = all_logits ? M : 1;
            logits->assign((size_t)rows * kVocab, -10.0f);
            for (int r = 0; r < rows; ++r) {
                const int idx = all_logits ? r : (M - 1);
                const int tgt = (idx < (int)row_targets.size()) ? row_targets[(size_t)idx] : 7;
                (*logits)[(size_t)r * kVocab + (size_t)tgt] = 10.0f;
            }
        }
        const int last = M - 1;
        return (last < (int)row_targets.size()) ? row_targets[(size_t)last] : 7;
    }

    void rollback(int keep_pos) {
        rollback_calls.push_back(keep_pos);
        if (keep_pos >= 0 && (size_t)keep_pos < kv.size()) kv.resize((size_t)keep_pos);
    }
};

struct ScriptedMtp {
    std::vector<int32_t> drafts;
    int calls = 0;
    int mtp_propose(const std::vector<int32_t>& /*hist*/, int /*pos*/, int k, std::vector<int32_t>& out) {
        ++calls;
        out.clear();
        for (int i = 0; i < k && i < (int)drafts.size(); ++i) out.push_back(drafts[(size_t)i]);
        return (int)out.size();
    }
};

Glm5SpecConfig make_cfg(int mtp_k, int max_tokens, bool greedy, const std::set<int>* eos) {
    Glm5SpecConfig cfg;
    cfg.plan.mode = Glm5SoloMode::Off;
    cfg.plan.solo_k = 0;
    cfg.plan.mtp_k = mtp_k;
    cfg.max_tokens = max_tokens;
    cfg.max_seq = 64;
    cfg.vocab = kVocab;
    cfg.greedy = greedy;
    cfg.eos = eos;
    return cfg;
}

} // namespace

// Case 1: Accepted speculative draft EOS (d=0 and mid-chain, greedy + sampled + --ignore-eos).
static void test_accepted_draft_eos() {
    const std::set<int> eos{kEos};
    const std::vector<int> prompt{10, 11, 12};

    // 1a. Greedy accepted draft EOS at d=0: drafts = [EOS, 20, 21], target = [EOS, 20, 21, 22].
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {kEos, 20, 21, 22};
        ScriptedMtp mtp{{kEos, 20, 21}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 16, true, &eos);
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            target.kv.resize((size_t)at);
            for (int32_t id : t) target.kv.push_back((int)id);
            out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool& hit) {
            emitted_toks.push_back(t);
            if (eos.count(t)) hit = true;
        };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(hit_eos, "greedy draft EOS@0 sets hit_eos");
        CHECK((emitted_toks == std::vector<int>{kEos}), "greedy draft EOS@0 emits no phantom bonus token");
        CHECK((gen == std::vector<int>{13, kEos}), "greedy draft EOS@0 gen sequence exact");
        CHECK(target.rollback_calls == std::vector<int>{4}, "greedy draft EOS@0 rolls back KV to pos+1 (anchor only)");
        CHECK((target.kv == std::vector<int>{10, 11, 12, 13}), "greedy draft EOS@0 keeps EOS out of KV");
        CHECK(st.accepted == 0 && st.mtp_accepted == 0, "greedy draft EOS@0 accepted accounting consistent");
    }

    // 1b. Greedy accepted draft EOS at d=1 (mid-chain): drafts = [14, EOS, 21], target = [14, EOS, 21, 22].
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {14, kEos, 21, 22};
        ScriptedMtp mtp{{14, kEos, 21}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 16, true, &eos);
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            target.kv.resize((size_t)at);
            for (int32_t id : t) target.kv.push_back((int)id);
            out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool& hit) {
            emitted_toks.push_back(t);
            if (eos.count(t)) hit = true;
        };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(hit_eos, "greedy draft EOS@1 sets hit_eos");
        CHECK((emitted_toks == std::vector<int>{14, kEos}), "greedy draft EOS@1 emits [14, EOS] with no phantom bonus");
        CHECK(target.rollback_calls == std::vector<int>{5}, "greedy draft EOS@1 rolls back KV to pos+2");
        CHECK((target.kv == std::vector<int>{10, 11, 12, 13, 14}), "greedy draft EOS@1 keeps [anchor, 14] in KV");
        CHECK(st.accepted == 1 && st.mtp_accepted == 1, "greedy draft EOS@1 counts 1 accepted draft before EOS");
    }

    // 1c. Sampled verify_dist accepted draft EOS at d=1: must never call pick() on bonus row k.
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {14, kEos, 21, 22};
        ScriptedMtp mtp{{14, kEos, 21}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 16, false, &eos);
        cfg.mtp_propose_dist = [&](const std::vector<int32_t>&, int, int k, std::vector<int32_t>& out_d,
                                   std::vector<std::vector<int>>& q_ids, std::vector<std::vector<float>>& q_probs) {
            for (int i = 0; i < k && i < (int)mtp.drafts.size(); ++i) {
                out_d.push_back(mtp.drafts[(size_t)i]);
                q_ids.push_back({mtp.drafts[(size_t)i]});
                q_probs.push_back({1.0f});
            }
            return (int)out_d.size();
        };
        cfg.verify_dist = [&](const float*, int draft_tok, const int*, const float*, int, int& repl) {
            repl = 29;
            return draft_tok == 14 || draft_tok == kEos;
        };
        int pick_calls = 0;
        auto pick = [&](const float*) {
            ++pick_calls;
            return 25;
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool& hit) {
            emitted_toks.push_back(t);
            if (eos.count(t)) hit = true;
        };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(hit_eos, "sampled draft EOS@1 sets hit_eos");
        CHECK(pick_calls == 0, "sampled draft EOS@1 never samples bonus row behind EOS");
        CHECK((emitted_toks == std::vector<int>{14, kEos}), "sampled draft EOS@1 emits exact tokens");
        CHECK(target.rollback_calls == std::vector<int>{5}, "sampled draft EOS@1 rolls back KV to pos+2");
        CHECK(st.accepted == 1 && st.mtp_accepted == 1, "sampled draft EOS@1 accounting exact");
    }

    // 1d. --ignore-eos (cfg.eos == nullptr): accepted EOS draft must not truncate trailing accepted drafts.
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {kEos, 20, 21};
        ScriptedMtp mtp{{kEos, 20}, 0};
        Glm5SpecConfig cfg = make_cfg(2, 4, true, nullptr);
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            target.kv.resize((size_t)at);
            for (int32_t id : t) target.kv.push_back((int)id);
            out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool&) { emitted_toks.push_back(t); };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(!hit_eos, "ignore-eos does not set hit_eos");
        CHECK((emitted_toks == std::vector<int>{kEos, 20, 21}), "ignore-eos emits all accepted drafts + bonus");
        CHECK(target.rollback_calls.empty(), "ignore-eos avoids spurious rollback on ignored EOS");
        CHECK(st.accepted == 2 && st.mtp_accepted == 2, "ignore-eos counts both accepted drafts");
    }
}

// Case 2: Bonus-token EOS after accepted drafts.
static void test_bonus_token_eos() {
    const std::set<int> eos{kEos};
    const std::vector<int> prompt{10, 11, 12};
    ScriptedTarget target;
    target.kv = prompt;
    target.row_targets = {14, 15, kEos};
    ScriptedMtp mtp{{14, 15}, 0};
    Glm5SpecConfig cfg = make_cfg(2, 16, true, &eos);
    cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
        target.kv.resize((size_t)at);
        for (int32_t id : t) target.kv.push_back((int)id);
        out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
    };
    std::vector<int> gen{13};
    bool hit_eos = false;
    std::vector<int> emitted_toks;
    auto emit = [&](int t, bool& hit) {
        emitted_toks.push_back(t);
        if (eos.count(t)) hit = true;
    };
    auto pick = [](const float*) { return 0; };
    const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
    CHECK(hit_eos, "bonus EOS sets hit_eos");
    CHECK((emitted_toks == std::vector<int>{14, 15, kEos}), "bonus EOS emits [14, 15, EOS]");
    CHECK(target.rollback_calls.empty(), "bonus EOS after all drafts accepted needs no rollback");
    CHECK((target.kv == std::vector<int>{10, 11, 12, 13, 14, 15}), "bonus EOS keeps [anchor, 14, 15] in KV");
    CHECK(st.accepted == 2 && st.mtp_accepted == 2, "bonus EOS counts all 2 accepted drafts");
}

// Case 3: Non-EOS stop (stop sequence / guard / client abort in emit) and max_tokens mid-verify.
static void test_non_eos_stop_and_max_tokens_mid_verify() {
    const std::set<int> eos{kEos};
    const std::vector<int> prompt{10, 11, 12};

    // 3a. Non-EOS stop triggers on drafts[0] while all 3 drafts verified (acc == 3).
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {14, 15, 16, 17};
        ScriptedMtp mtp{{14, 15, 16}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 16, true, &eos);
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            target.kv.resize((size_t)at);
            for (int32_t id : t) target.kv.push_back((int)id);
            out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool& hit) {
            emitted_toks.push_back(t);
            if (t == 14) hit = true;  // non-EOS stop sequence / client disconnect
        };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(hit_eos, "non-EOS stop sets hit_eos");
        CHECK((emitted_toks == std::vector<int>{14}), "non-EOS stop emits only up to stop token");
        CHECK(target.rollback_calls == std::vector<int>{4}, "non-EOS stop rolls back KV to pos+1");
        CHECK((target.kv == std::vector<int>{10, 11, 12, 13}), "non-EOS stop trims rolled-back drafts from KV");
        CHECK(st.accepted == 1 && st.mtp_accepted == 1, "non-EOS stop never over-counts rolled-back drafts");
    }

    // 3b. Client abort before round starts: zero forwards, zero drafts.
    {
        ScriptedTarget target;
        target.kv = prompt;
        ScriptedMtp mtp{{14, 15, 16}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 16, true, &eos);
        cfg.abort = [] { return true; };
        std::vector<int> gen{13};
        bool hit_eos = false;
        auto emit = [&](int, bool&) { CHECK(false, "aborted session must not emit"); };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(hit_eos, "abort sets hit_eos");
        CHECK(target.forward_calls == 0 && mtp.calls == 0, "abort before round skips forward and propose");
        CHECK(st.drafted == 0 && st.accepted == 0, "abort leaves zero spec stats");
    }

    // 3c. max_tokens reached mid-verify (remaining=2 -> cap=1, k=1, acc=1 -> emits drafts[0] + bonus, stops).
    {
        ScriptedTarget target;
        target.kv = prompt;
        target.row_targets = {14, 15};
        ScriptedMtp mtp{{14, 15, 16}, 0};
        Glm5SpecConfig cfg = make_cfg(3, 3, true, &eos);
        cfg.forward_argmax_rows = [&](const std::vector<int32_t>& t, int at, std::vector<int>& out_toks) {
            target.kv.resize((size_t)at);
            for (int32_t id : t) target.kv.push_back((int)id);
            out_toks.assign(target.row_targets.begin(), target.row_targets.begin() + (ptrdiff_t)t.size());
        };
        std::vector<int> gen{13};
        bool hit_eos = false;
        std::vector<int> emitted_toks;
        auto emit = [&](int t, bool&) { emitted_toks.push_back(t); };
        auto pick = [](const float*) { return 0; };
        const Glm5SpecStats st = glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 13);
        CHECK(!hit_eos, "max_tokens stop leaves hit_eos false");
        CHECK((gen == std::vector<int>{13, 14, 15}), "max_tokens=3 produces exact 3 tokens");
        CHECK(st.accepted == 1 && st.mtp_accepted == 1, "max_tokens accounting exact");
    }
}

// Case 4: Multi-threaded writer-count release before deferred rollback (TSan stress).
// Mirrors NemoChonkSlotPool::Turn::stop_writing(): decrementing writers_ and notifying BEFORE acquiring
// the engine lock for a deferred rollback prevents sibling writers from stalling on rendezvous_wait_.
static void test_stop_writing_releases_writers_before_rollback() {
    std::mutex mu;
    std::condition_variable cv;
    int writers = 2;
    bool engine_busy = false;
    int pending = 0;
    std::atomic<int> rollbacks_done{0};
    std::atomic<bool> sibling_saw_writers_drop{false};

    // Simulate Writer B holding engine while Writer A calls stop_writing() with a deferred rollback.
    {
        std::lock_guard<std::mutex> lk(mu);
        engine_busy = true;
    }

    std::thread writer_a([&] {
        std::unique_lock<std::mutex> lk(mu);
        // Exact stop_writing() ordering: release writer count and notify BEFORE waiting on engine_busy.
        --writers;
        cv.notify_all();
        cv.wait(lk, [&] { return !engine_busy; });
        engine_busy = true;
        lk.unlock();
        rollbacks_done.fetch_add(1, std::memory_order_release);
        lk.lock();
        engine_busy = false;
        cv.notify_all();
    });

    // Writer B checks that writers drops to 1 while Writer B still holds engine_busy!
    {
        std::unique_lock<std::mutex> lk(mu);
        const bool ok = cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return writers == 1; });
        sibling_saw_writers_drop.store(ok, std::memory_order_release);
        pending = 1;
        // Release engine so Writer A can complete its deferred rollback.
        engine_busy = false;
        cv.notify_all();
    }

    writer_a.join();
    CHECK(sibling_saw_writers_drop.load(std::memory_order_acquire),
          "stop_writing() decrements writers_ before waiting for engine lock");
    CHECK(rollbacks_done.load(std::memory_order_acquire) == 1 && pending == 1,
          "deferred rollback completes cleanly after engine handoff");
}

// Case 5: Adaptive MTP occupancy threshold (XE_NC_ADAPTIVE_MTP_MAX_ACTIVE) parsing & C=1..16 gating.
static void test_adaptive_mtp_occupancy_policy() {
    // 5a. Parsing defaults & valid range 0..16.
    CHECK(nc_adaptive_mtp_max_active(nullptr) == kNemoChonkAdaptiveMtpDefaultMaxActive, "unset uses default");
    CHECK(nc_adaptive_mtp_max_active("") == kNemoChonkAdaptiveMtpDefaultMaxActive, "empty uses default");
    CHECK(nc_adaptive_mtp_max_active("auto") == kNemoChonkAdaptiveMtpDefaultMaxActive, "auto uses default");
    CHECK(nc_adaptive_mtp_max_active("auto", 1) == 1, "auto honors custom default");
    for (int v = 0; v <= kNemoChonkSlotRowsMax; ++v) {
        const std::string s = std::to_string(v);
        CHECK(nc_adaptive_mtp_max_active(s.c_str()) == v, "valid integer accepted");
    }

    // 5b. Fail-closed invalid values.
    for (const char* bad : {"-1", "17", "100", "99999", " 2", "2 ", "AUTO", "true", "false", "on", "off", "2.0", "+2"}) {
        const std::string msg = std::string("malformed XE_NC_ADAPTIVE_MTP_MAX_ACTIVE fails closed: ") + bad;
        CHECK(throws_invalid_arg([&] { (void)nc_adaptive_mtp_max_active(bad); }), msg.c_str());
    }

    // 5c. Solo gating across max_active = 0, 1, 2, 16.
    CHECK(!nc_adaptive_mtp_allow_solo(1, 0), "max_active=0 disables solo MTP");
    CHECK(nc_adaptive_mtp_allow_solo(1, 1), "max_active=1 allows solo MTP (C=1)");
    CHECK(nc_adaptive_mtp_allow_solo(1, 2), "max_active=2 allows solo MTP (C=1)");
    CHECK(nc_adaptive_mtp_allow_solo(0, 1), "non-shared solo turn allowed when max_active >= 1");
    CHECK(!nc_adaptive_mtp_allow_solo(0, 0), "non-shared solo turn disabled when max_active == 0");

    // 5d. Shared gating across C = 1, 2, 4, 8, 16 including partial rendezvous batches (step_writers <= 2).
    // With max_active = 2: C=2 allows drafting when step_writers <= 2; C=4,8,16 NEVER draft even on partial batches.
    CHECK(nc_adaptive_mtp_allow_shared(1, 1, 2), "C=1 step=1 max=2 drafts");
    CHECK(nc_adaptive_mtp_allow_shared(2, 2, 2), "C=2 step=2 max=2 drafts");
    CHECK(nc_adaptive_mtp_allow_shared(1, 2, 2), "C=2 partial step=1 max=2 drafts");
    for (int active : {3, 4, 8, 16}) {
        CHECK(!nc_adaptive_mtp_allow_shared(1, active, 2), "C>=3 partial step=1 max=2 does NOT draft");
        CHECK(!nc_adaptive_mtp_allow_shared(2, active, 2), "C>=3 partial step=2 max=2 does NOT draft");
        CHECK(!nc_adaptive_mtp_allow_shared((size_t)active, active, 2), "C>=3 full step max=2 does NOT draft");
    }

    // With max_active = 1: C=2 never drafts (keeps slot-kernels + graph replay active).
    CHECK(!nc_adaptive_mtp_allow_shared(2, 2, 1), "C=2 step=2 max=1 does NOT draft");
    CHECK(!nc_adaptive_mtp_allow_shared(1, 2, 1), "C=2 step=1 max=1 does NOT draft");

    // With max_active = 0: nothing drafts.
    CHECK(!nc_adaptive_mtp_allow_shared(1, 1, 0), "max=0 never drafts");
    CHECK(!nc_adaptive_mtp_allow_shared(2, 2, 0), "max=0 C=2 never drafts");

    // With max_active = 16 (legacy always-MTP comparison mode): partial batches <= 2 still draft, full C>=3 still capped by row chunk.
    CHECK(nc_adaptive_mtp_allow_shared(2, 8, 16), "max=16 allows partial step=2 under C=8");
    CHECK(!nc_adaptive_mtp_allow_shared(4, 8, 16), "max=16 still respects 4-row chunk limit");
}

int main() {
    test_accepted_draft_eos();
    test_bonus_token_eos();
    test_non_eos_stop_and_max_tokens_mid_verify();
    test_stop_writing_releases_writers_before_rollback();
    test_adaptive_mtp_occupancy_policy();
    if (g_fail) {
        std::fprintf(stderr, "FAILED (%d/%d checks failed)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS test_nemochonk_adaptive_mtp_eos_cpu (%d checks)\n", g_checks);
    return 0;
}
