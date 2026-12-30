// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/lineage_prefix_cache.hpp"

#include <atomic>
#include <barrier>
#include <cassert>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

struct FakeSnap {
    int id = 0;
    int pos = 0;
};

static std::vector<int> seq(int n, int offset = 100) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = offset + i;
    return v;
}

int main() {
    using Cache = xe2::LineagePrefixCache<FakeSnap>;

    // 1. Pre-think breakpoint planning (coding agent strips <think> on Turn 2).
    {
        const int kThink = 99999;
        auto p1 = seq(2048);
        p1.back() = kThink;
        const auto bp = xe2::plan_lineage_breakpoints(p1, /*matched_len=*/0, /*system_prefix_tokens=*/1536, kThink, true);
        assert(bp.system_pos == 1536);
        assert(bp.pre_think_pos == 2047);
        assert(!bp.capture_prompt_end);

        // Without <think>: capture prompt end instead.
        auto p2 = seq(2048);
        const auto bp2 = xe2::plan_lineage_breakpoints(p2, 0, 1536, kThink, true);
        assert(bp2.system_pos == 1536);
        assert(bp2.pre_think_pos == 0);
        assert(bp2.capture_prompt_end);

        // Disabled checkpoints produce all-zero plan.
        const auto bp_off = xe2::plan_lineage_breakpoints(p1, 0, 1536, kThink, false);
        assert(bp_off.system_pos == 0 && bp_off.pre_think_pos == 0 && !bp_off.capture_prompt_end);
    }

    // 1b. A short user turn after a large system block still plans the system checkpoint, so a
    //     later session can restore it instead of re-prefilling the whole block.
    {
        const int kThink = 99999;
        const auto bp_short = xe2::plan_lineage_breakpoints(seq(2060), /*matched_len=*/0,
                                                            /*system_prefix_tokens=*/2048, kThink, true);
        assert(bp_short.system_pos == 2048);
        assert(bp_short.capture_prompt_end);

        // One token left to evaluate: still a usable strict prefix.
        const auto bp_one = xe2::plan_lineage_breakpoints(seq(2049), 0, 2048, kThink, true);
        assert(bp_one.system_pos == 2048);

        // No suffix: the system block is the whole prompt, so it cannot be a strict prefix checkpoint.
        const auto bp_none = xe2::plan_lineage_breakpoints(seq(2048), 0, 2048, kThink, true);
        assert(bp_none.system_pos == 0);
    }

    // 1c. Client that sends the latest reasoning once and drops it on the next call (tool loop without a trailing <think>).
    {
        const int kThink = 99999;
        Cache c(/*enabled=*/true, /*max_bytes=*/1024, /*max_checkpoints=*/4);
        auto cat = [](std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const std::vector<int> base = seq(3000), answer(40, 7), tool(500, 8), answer2(30, 9), tool2(400, 10);
        std::vector<int> think(60, 5);
        think.front() = kThink;
        const auto turn2 = cat(cat(cat(base, think), answer), tool);
        const auto bp = xe2::plan_lineage_breakpoints(turn2, /*matched_len=*/1200, /*system_prefix_tokens=*/0, kThink, true);
        assert(bp.history_think_pos == 3000 && bp.pre_think_pos == 0 && bp.capture_prompt_end);
        assert(xe2::plan_lineage_breakpoints(turn2, 3000, 0, kThink, true).history_think_pos == 0); // already covered
        assert(xe2::plan_lineage_breakpoints(base, 0, 0, kThink, true).history_think_pos == 0);
        assert(c.record_checkpoint(base, false, 10, FakeSnap{1}));
        assert(c.record_checkpoint(turn2, false, 10, FakeSnap{2}));
        c.set_live(cat(turn2, answer2), false);
        const auto turn3 = cat(cat(cat(cat(base, answer), tool), answer2), tool2);
        assert(c.reusable_len(turn3) == 3000 && c.num_checkpoints() == 2); // asking changes nothing
        assert(c.held_tokens() == (int)(turn2.size() + answer2.size()));
        FakeSnap snap{};
        const auto m = c.match_and_prepare(turn3, false, &snap);
        assert(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 3000 && snap.id == 1);
    }

    // 2. Full multi-turn thinking-agent lifecycle:
    //    Turn 1: 1536 sys + 511 user + <think> -> generates 200 tokens.
    //    Turn 2: 1536 sys + 511 user + answer (strips <think>) -> hits pre_think snapshot at 2047!
    //    Turn 3: 1536 sys + new user -> hits system snapshot at 1536 and truncates deeper checkpoints!
    {
        Cache c(/*enabled=*/true, /*max_bytes=*/1024, /*max_checkpoints=*/4);
        const int kThink = 99999;
        auto p1 = seq(2048);
        p1.back() = kThink;

        FakeSnap out{};
        auto m1 = c.match_and_prepare(p1, /*need_spec=*/true, &out);
        assert(m1.kind == Cache::MatchKind::Miss);
        assert(m1.matched_len == 0);
        assert(m1.miss_reason == "empty");

        // Record system (1536) and pre-think (2047) checkpoints + live turn_end (2248).
        assert(c.record_checkpoint(std::vector<int>(p1.begin(), p1.begin() + 1536), true, 100, FakeSnap{1, 1536}));
        assert(c.record_checkpoint(std::vector<int>(p1.begin(), p1.begin() + 2047), true, 100, FakeSnap{2, 2047}));
        auto live1 = p1;
        for (int i = 0; i < 200; ++i) live1.push_back(5000 + i);
        c.set_live(live1, true);
        assert(c.cur_bytes() == 200);
        assert(c.num_checkpoints() == 2);

        // Turn 2a: exact continuation of live1 (e.g. non-stripped history) -> Live hit!
        auto p2_live = live1;
        p2_live.push_back(7777);
        auto m2a = c.match_and_prepare(p2_live, true, &out);
        assert(m2a.kind == Cache::MatchKind::Live);
        assert(m2a.matched_len == (int)live1.size());

        // Turn 2b: agent strips <think> and appends assistant answer + next user message -> Snapshot hit at 2047!
        auto p2 = std::vector<int>(p1.begin(), p1.begin() + 2047);
        p2.push_back(8888);
        p2.push_back(8889);
        auto m2b = c.match_and_prepare(p2, true, &out);
        assert(m2b.kind == Cache::MatchKind::Snapshot);
        assert(m2b.matched_len == 2047);
        assert(out.id == 2 && out.pos == 2047);
        assert(c.num_checkpoints() == 2); // 1536 and 2047 both <= 2047 remain valid

        // Record Turn 2's own pre-think checkpoint at 2049 and live at 2060.
        assert(c.record_checkpoint(p2, true, 100, FakeSnap{3, 2049}));
        auto live2 = p2;
        live2.push_back(8890);
        c.set_live(live2, true);
        assert(c.num_checkpoints() == 3);

        // Turn 3: brand-new conversation sharing the 1536-token system+tools block!
        auto p3 = std::vector<int>(p1.begin(), p1.begin() + 1536);
        p3.push_back(424242);
        auto m3 = c.match_and_prepare(p3, true, &out);
        assert(m3.kind == Cache::MatchKind::Snapshot);
        assert(m3.matched_len == 1536);
        assert(out.id == 1 && out.pos == 1536);
        // Deeper checkpoints (2047, 2049) must have been truncated because VRAM >= 1536 is about to be overwritten!
        assert(c.num_checkpoints() == 1);
        assert(c.cur_bytes() == 100);
    }

    // 3. Fail-closed mode mismatch (non-spec checkpoint must not satisfy need_spec=true) & abort invalidation.
    {
        Cache c(true, 1024, 4);
        auto p = seq(64);
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), /*has_spec=*/false, 100, FakeSnap{9, 32}));
        c.set_live(std::vector<int>(p.begin(), p.begin() + 48), /*has_spec=*/false);

        FakeSnap out{};
        auto m_spec = c.match_and_prepare(p, /*need_spec=*/true, &out);
        assert(m_spec.kind == Cache::MatchKind::Miss);
        assert(m_spec.miss_reason == "mode_mismatch_spec");
        assert(c.num_checkpoints() == 0);

        // Abort clears everything fail-closed.
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), true, 100, FakeSnap{10, 32}));
        c.set_live(std::vector<int>(p.begin(), p.begin() + 48), true);
        c.invalidate_all();
        assert(!c.live_valid() && c.num_checkpoints() == 0 && c.cur_bytes() == 0);

        // #536: aborting the in-flight request drops only live state; previously committed host
        // checkpoints survive and remain matchable, while stale live tokens are never reused.
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 24), true, 80, FakeSnap{20, 24}));
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 40), true, 80, FakeSnap{21, 40}));
        c.set_live(std::vector<int>(p.begin(), p.begin() + 48), true);
        c.invalidate_live();
        assert(!c.live_valid() && c.live_len() == 0);
        assert(c.num_checkpoints() == 2 && c.cur_bytes() == 160);
        FakeSnap out_live{};
        auto continued_abort = p; // seq(64): strict prefix of live/checkpoints must hit deepest valid checkpoint
        auto m_after_abort = c.match_and_prepare(continued_abort, true, &out_live);
        assert(m_after_abort.kind == Cache::MatchKind::Snapshot && m_after_abort.matched_len == 40 && out_live.id == 21);
        assert(c.num_checkpoints() == 2); // both keep prefix invariant <= 40
        // The next abort after extending snapshot 40 again preserves the same checkpoints (#536).
        c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 44), true, 80, FakeSnap{22, 44});
        c.set_live(std::vector<int>(p.begin(), p.begin() + 52), true);
        c.invalidate_live();
        assert(!c.live_valid() && c.num_checkpoints() == 3 && c.cur_bytes() == 240);
        // A full reset still drops checkpoints and live state.
        c.invalidate_all();
        assert(!c.live_valid() && c.num_checkpoints() == 0 && c.cur_bytes() == 0);

        // Cancelled long prompt: a mid-prefill abort must not leave a live or incomplete
        // checkpoint, and the next completed turn must be able to record and match again.
        auto cancelled = seq(4096);
        c.set_live(std::vector<int>(cancelled.begin(), cancelled.begin() + 2048), true);
        assert(c.live_valid());
        c.invalidate_all();
        FakeSnap miss_out{};
        auto m_cancel = c.match_and_prepare(cancelled, /*need_spec=*/true, &miss_out);
        assert(m_cancel.kind == Cache::MatchKind::Miss);
        assert(!c.live_valid() && c.num_checkpoints() == 0);

        assert(c.record_checkpoint(std::vector<int>(cancelled.begin(), cancelled.begin() + 1024), true, 100, FakeSnap{11, 1024}));
        c.set_live(cancelled, true);
        auto continued = cancelled;
        continued.push_back(4242);
        FakeSnap hit_out{};
        auto m_next = c.match_and_prepare(continued, /*need_spec=*/true, &hit_out);
        assert(m_next.kind == Cache::MatchKind::Live);
        assert(m_next.matched_len == 4096);
    }

    // 4. Budget eviction keeps the earliest (system) checkpoint when evicting middle checkpoints.
    {
        Cache c(true, /*max_bytes=*/250, /*max_checkpoints=*/4);
        auto p = seq(500);
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 100), true, 100, FakeSnap{1, 100}));
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 200), true, 100, FakeSnap{2, 200}));
        // Adding a third 100B checkpoint exceeds 250B -> evicts middle (200), keeps system (100) + newest (300).
        assert(c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 300), true, 100, FakeSnap{3, 300}));
        assert(c.num_checkpoints() == 2);
        assert(c.cur_bytes() == 200);
        c.set_live(std::vector<int>(p.begin(), p.begin() + 350), true);

        // Prompt diverging at 150 still hits the preserved system checkpoint at 100!
        auto q = std::vector<int>(p.begin(), p.begin() + 100);
        q.push_back(777777);
        FakeSnap out{};
        auto m = c.match_and_prepare(q, true, &out);
        assert(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 100 && out.id == 1);
    }

    // 5. Concurrent scrapes of cur_bytes() race owner mutation and eviction through the
    // cache's atomic byte accounting; the final value matches the owner's exact byte count.
    {
        Cache c(true, /*max_bytes=*/300, /*max_checkpoints=*/4);
        std::atomic<bool> stop{false};
        std::atomic<bool> scraper_ok{true};
        std::thread scraper([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                if (c.cur_bytes() > 300)
                    scraper_ok.store(false, std::memory_order_relaxed);
            }
        });
        auto p = seq(500);
        for (int i = 0; i < 80; ++i) {
            const int end = 100 + (i % 3) * 100;
            c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + end), true, 100, FakeSnap{i, end});
            c.set_live(std::vector<int>(p.begin(), p.begin() + std::min(500, end + 25)), true);
            if ((i % 17) == 16) c.clear();
        }
        stop.store(true, std::memory_order_relaxed);
        scraper.join();
        assert(scraper_ok.load(std::memory_order_relaxed));

        // Exact final accounting: two fresh 100B checkpoints evict the middle one past 300B,
        // leaving system (100B) + newest (100B); a clear returns the gauge to zero.
        Cache exact(true, /*max_bytes=*/250, /*max_checkpoints=*/4);
        assert(exact.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 100), true, 100, FakeSnap{1, 100}));
        assert(exact.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 200), true, 100, FakeSnap{2, 200}));
        assert(exact.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 300), true, 100, FakeSnap{3, 300}));
        assert(exact.cur_bytes() == 200);
        exact.clear();
        assert(exact.cur_bytes() == 0);
    }

    // 6. Disabled cache always misses and stores nothing.
    {
        Cache c(/*enabled=*/false, 1024, 4);
        auto p = seq(64);
        assert(!c.record_checkpoint(std::vector<int>(p.begin(), p.begin() + 32), true, 100, FakeSnap{1, 32}));
        c.set_live(p, true);
        FakeSnap out{};
        auto m = c.match_and_prepare(seq(80), true, &out);
        assert(m.kind == Cache::MatchKind::Miss && m.matched_len == 0 && c.cur_bytes() == 0);
    }

    // 6. Byte gauge concurrency: one owner thread mutates checkpoints while a reader samples cur_bytes()
    // through a const reference. Only the gauge is thread-safe; the owner remains the sole writer.
    {
        Cache c(true, /*max_bytes=*/512, /*max_checkpoints=*/4);
        std::barrier sync(2);
        std::atomic<bool> stop{false};
        std::thread writer([&] {
            sync.arrive_and_wait();
            for (int i = 0; i < 700; ++i) {
                auto toks = seq(32 + (i % 41), 1000 + i * 97);
                (void)c.record_checkpoint(toks, false, 64 + (uint64_t)(i % 5) * 16, FakeSnap{i, (int)toks.size()});
                if ((i % 23) == 0) c.clear();
            }
            c.clear();
            stop.store(true, std::memory_order_release);
        });
        sync.arrive_and_wait();
        const Cache& const_view = c;
        do {
            assert(const_view.cur_bytes() <= 512);
        } while (!stop.load(std::memory_order_acquire));
        writer.join();
        assert(const_view.cur_bytes() == 0);
    }

    std::printf("test_lineage_prefix_cache_cpu: ALL PASSED\n");
    return 0;
}
