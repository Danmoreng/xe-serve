// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only checks for chunk-exact unified KV pool admission (src/kv_pool_admission.hpp).
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_kv_pool_admission_cpu.cpp -o /tmp/test_kv_pool_admission_cpu
//   /tmp/test_kv_pool_admission_cpu
//
// A mock pool maps chunks per range exactly as L0Runtime::vmem_ensure_mapped_all does (all ranges of a
// slot or none, ceil(bytes / chunk) per range) and evicts the least recently used idle slot when a grow
// does not fit, as the scheduler's evict callback does. A small scheduler admits jobs with xe2::kv_admit
// and runs them in prefill chunks and single decode steps. The property under test: an admitted job
// never meets an exhausted pool, and a job is refused only when it cannot fit with the pool to itself.
#include "kv_pool_admission.hpp"

#include <cstdint>
#include <climits>
#include <cstdio>
#include <deque>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
int passes = 0;

void check(bool ok, const std::string& name) {
    if (ok) {
        std::printf("[PASS] %s\n", name.c_str());
        ++passes;
    } else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

constexpr uint64_t kChunk = 2ULL << 20;

// Qwen4-35B-A3B on one rank: 10 QSA layers, 2 KV heads x 256 dims, indexer 128 dims every 4 tokens, MTP.
xe2::KvSlotGeometry qwen4_geometry(uint64_t row_bytes_per_head, uint64_t scale_bytes_per_head, bool mtp = true) {
    xe2::KvSlotGeometry g;
    g.qsa_layers = 10;
    g.kv_row_bytes = 2 * row_bytes_per_head;
    g.scaled = scale_bytes_per_head > 0;
    g.kv_scale_bytes = 2 * scale_bytes_per_head;
    g.idx_group_tokens = 4;
    g.idx_group_bytes = 128 * 2;
    g.mtp = mtp;
    g.mtp_row_bytes = 2 * row_bytes_per_head;
    g.mtp_scale_bytes = 2 * scale_bytes_per_head;
    return g;
}

struct MockPool {
    std::vector<xe2::KvRangeShape> shapes;
    uint64_t max_chunks = 0;
    std::vector<std::vector<uint64_t>> mapped;  // [slot][range]
    std::vector<uint64_t> last_used;            // LRU tick per slot
    std::vector<bool> busy;
    uint64_t tick = 0;
    int evictions = 0;

    MockPool(std::vector<xe2::KvRangeShape> s, uint64_t max, int slots)
        : shapes(std::move(s)), max_chunks(max), mapped((size_t)slots, std::vector<uint64_t>(shapes.size(), 0)),
          last_used((size_t)slots, 0), busy((size_t)slots, false) {}

    uint64_t used() const {
        uint64_t u = 0;
        for (const auto& m : mapped)
            for (uint64_t c : m) u += c;
        return u;
    }
    uint64_t held(int slot) const {
        uint64_t u = 0;
        for (uint64_t c : mapped[(size_t)slot]) u += c;
        return u;
    }
    void reclaim(int slot) { std::fill(mapped[(size_t)slot].begin(), mapped[(size_t)slot].end(), 0); }
    bool evict_idle() {
        int victim = -1;
        for (int s = 0; s < (int)mapped.size(); ++s) {
            if (busy[(size_t)s] || held(s) == 0) continue;
            if (victim < 0 || last_used[(size_t)s] < last_used[(size_t)victim]) victim = s;
        }
        if (victim < 0) return false;
        reclaim(victim);
        ++evictions;
        return true;
    }
    // All ranges of the slot or none; evict idle slots until it fits.
    bool ensure(int slot, uint64_t tokens) {
        auto& m = mapped[(size_t)slot];
        while (true) {
            uint64_t need = 0;
            for (size_t i = 0; i < shapes.size(); ++i) {
                const uint64_t want = xe2::kv_chunks_for_bytes(xe2::kv_range_bytes(shapes[i], tokens), kChunk);
                if (want > m[i]) need += want - m[i];
            }
            if (need <= max_chunks - used()) break;
            if (!evict_idle()) return false;
        }
        for (size_t i = 0; i < shapes.size(); ++i)
            m[i] = std::max(m[i], xe2::kv_chunks_for_bytes(xe2::kv_range_bytes(shapes[i], tokens), kChunk));
        return true;
    }
    uint64_t commit(int slot, uint64_t tokens, bool fresh) const {
        return xe2::kv_slot_commit_chunks(shapes, fresh ? std::span<const uint64_t>{} : std::span<const uint64_t>(mapped[(size_t)slot]),
                                          tokens, kChunk);
    }
};

struct SimJob {
    int prompt = 0;
    int max_tokens = 0;
    std::vector<int> prefix;  // token ids, for live-slot reuse
    int slot = -1;
    int pos = 0;               // positions written
    int generated = 0;
    bool live = false;
};

struct SimResult {
    int admitted = 0, finished = 0, refused = 0, exhausted = 0, waits = 0, live_hits = 0, live_dropped = 0, peak_running = 0;
};

// Scheduler with the engine's admission rule. Prefill writes `chunk` positions per step, decode one.
SimResult simulate(MockPool& pool, std::deque<SimJob> pending, int chunk, int max_seq) {
    SimResult r;
    const int slots = (int)pool.mapped.size();
    std::vector<std::optional<SimJob>> active((size_t)slots);
    std::vector<int> live_len((size_t)slots, 0);  // committed prefix length a slot can be reused at
    int steps = 0;
    while (!pending.empty() || std::any_of(active.begin(), active.end(), [](const auto& a) { return a.has_value(); })) {
        if (++steps > 10'000'000) break;
        while (!pending.empty()) {
            SimJob& j = pending.front();
            const int target = std::min(j.prompt + std::max(1, j.max_tokens), max_seq);
            uint64_t committed = 0;
            int free_slot = -1;
            for (int s = 0; s < slots; ++s) {
                if (active[(size_t)s]) committed += pool.commit(s, (uint64_t)std::min(active[(size_t)s]->prompt + active[(size_t)s]->max_tokens, max_seq), false);
                else if (free_slot < 0 || pool.last_used[(size_t)s] < pool.last_used[(size_t)free_slot]) free_slot = s;
            }
            if (free_slot < 0) break;
            const xe2::KvAdmitVerdict fresh = xe2::kv_admit(committed, pool.commit(free_slot, (uint64_t)target, true), pool.max_chunks);
            if (fresh.kind == xe2::KvAdmit::Never) {
                ++r.refused;
                pending.pop_front();
                continue;
            }
            if (fresh.kind == xe2::KvAdmit::Wait) {
                ++r.waits;
                break;
            }
            // Live reuse: an idle slot whose live length is a prefix of this job.
            int slot = free_slot;
            bool live = false;
            for (int s = 0; s < slots; ++s) {
                if (active[(size_t)s] || live_len[(size_t)s] == 0 || live_len[(size_t)s] >= j.prompt) continue;
                if (xe2::kv_admit(committed, pool.commit(s, (uint64_t)target, false), pool.max_chunks).kind == xe2::KvAdmit::Fits) {
                    slot = s;
                    live = true;
                } else {
                    ++r.live_dropped;
                }
                break;
            }
            pool.busy[(size_t)slot] = true;
            if (!live) pool.reclaim(slot);
            j.slot = slot;
            j.live = live;
            j.pos = live ? live_len[(size_t)slot] : 0;
            if (live) ++r.live_hits;
            live_len[(size_t)slot] = 0;
            active[(size_t)slot] = j;
            pending.pop_front();
            ++r.admitted;
            int running_now = 0;
            for (const auto& a : active) if (a) ++running_now;
            if (running_now > r.peak_running) r.peak_running = running_now;
        }
        for (int s = 0; s < slots; ++s) {
            if (!active[(size_t)s]) continue;
            SimJob& j = *active[(size_t)s];
            const int target = std::min(j.prompt + std::max(1, j.max_tokens), max_seq);
            int next = j.pos < j.prompt ? std::min(j.prompt, j.pos + chunk) : j.pos + 1;
            // Decode writes the position of the token it feeds; the last generated token is never written.
            if (j.pos >= j.prompt) ++j.generated;
            const bool done = j.pos >= j.prompt && (j.generated >= j.max_tokens || next > target);
            if (!done) {
                if (!pool.ensure(s, (uint64_t)next)) {
                    ++r.exhausted;
                    active[(size_t)s].reset();
                    pool.busy[(size_t)s] = false;
                    continue;
                }
                j.pos = next;
            } else {
                ++r.finished;
                live_len[(size_t)s] = j.pos;
                pool.last_used[(size_t)s] = ++pool.tick;
                pool.busy[(size_t)s] = false;
                active[(size_t)s].reset();
            }
        }
    }
    return r;
}

}  // namespace

int main() {
    const auto bf16 = xe2::kv_slot_ranges(qwen4_geometry(512, 0));
    const auto int8 = xe2::kv_slot_ranges(qwen4_geometry(256, 4));
    check(bf16.size() == 33, "BF16 slot with MTP has 33 pooled ranges (11 layers x K, V, indexer)");
    check(int8.size() == 55, "INT8 slot adds K and V scale ranges (11 layers x 5)");

    // The reported case: --kv-pool-mb 96 is clamped up to 64 chunks; a 5,718-token prompt failed after admission.
    check(xe2::kv_slot_commit_chunks(bf16, {}, 5718, kChunk) == 77, "a 5,718-token request needs 77 chunks, not 64");
    check(xe2::kv_max_tokens_alone(bf16, kChunk, 64, 1 << 20) == 4096, "64 chunks hold at most 4,096 tokens for one request");

    // Exact fit and one chunk short.
    check(xe2::kv_slot_commit_chunks(bf16, {}, 4096, kChunk) == 55, "4,096 tokens commit exactly 55 chunks");
    check(xe2::kv_admit(0, 55, 55).kind == xe2::KvAdmit::Fits, "exact fit: 55 of 55 chunks is admitted");
    check(xe2::kv_admit(0, 55, 54).kind == xe2::KvAdmit::Never, "one chunk short with the pool to itself is refused");
    check(xe2::kv_max_tokens_alone(bf16, kChunk, 55, 1 << 20) == 4096 && xe2::kv_max_tokens_alone(bf16, kChunk, 54, 1 << 20) == 2048,
          "capacity drops from 4,096 to 2,048 tokens when one chunk is missing");
    check(xe2::kv_slot_commit_chunks(bf16, {}, 0, kChunk) == 0 && xe2::kv_slot_commit_chunks(bf16, {}, 1, kChunk) == 33,
          "zero tokens commit nothing; one token needs one chunk per range");

    // Two slots: two 2,048-token jobs need 33 chunks each.
    check(xe2::kv_admit(33, 33, 64).kind == xe2::KvAdmit::Wait, "second 2,048-token job waits on a 64-chunk pool");
    check(xe2::kv_admit(33, 33, 66).kind == xe2::KvAdmit::Fits, "second 2,048-token job fits a 66-chunk pool");
    {
        const auto v = xe2::kv_admit(33, 33, 64);
        check(v.available_chunks() == 31 && v.need_chunks == 33, "verdict names needed and available chunks");
        const std::string msg = xe2::kv_admit_message(v, 2048, 4096, kChunk);
        check(msg.find("33 x 2 MiB") != std::string::npos && msg.find("31 of the pool's 64") != std::string::npos &&
                  msg.find("4096 tokens") != std::string::npos,
              "message names chunks needed, chunks free and the largest request");
    }


    // Rolling admission targets: strict keeps the historical full-envelope reservation, rolling uses the
    // 2K horizon, retains a high-water mark until nearly reached, and clamps oversized max_tokens safely.
    check(xe2::kv_admit_mode(nullptr) == xe2::KvAdmitMode::Rolling && xe2::kv_admit_mode("0") == xe2::KvAdmitMode::Rolling &&
          xe2::kv_admit_mode("1") == xe2::KvAdmitMode::Strict, "XE_KV_ADMIT_STRICT defaults to rolling and parses 0/1");
    bool bad_env = false;
    try { (void)xe2::kv_admit_mode("yes"); } catch (const std::invalid_argument&) { bad_env = true; }
    check(bad_env, "malformed XE_KV_ADMIT_STRICT is rejected");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Strict, 128, INT_MAX, 4096, 128) == 4096,
          "strict target is the full sequence envelope even for INT_MAX max_tokens");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, INT_MAX, 4096, 128) == 2176,
          "rolling target initially reserves prompt plus a 2048-token horizon");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, 10000, 4096, 3000, 2048) == 4096,
          "rolling target grows to the sequence limit after the watermark");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, 10000, 10000, 1000, 4096) == 4096,
          "rolling keeps a distant reserved watermark");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, 10000, 10000, 4070, 4096) == 6118,
          "rolling advances within 32 tokens of the watermark");
    check(xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, 100, 10000, 4070, 4096) == 228,
          "rolling never grows past prompt plus clamped generation");

    // Thirty-two short concurrent requests with absurdly large requested max_tokens fit under rolling
    // admission using the real chunk-exact commit shape, while strict full-envelope admission cannot fit.
    {
        const int rolling_target = xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 128, INT_MAX, 8192, 128);
        const int strict_target = xe2::kv_admit_target(xe2::KvAdmitMode::Strict, 128, INT_MAX, 8192, 128);
        const uint64_t rolling_need = xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)rolling_target, kChunk);
        const uint64_t strict_need = xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)strict_target, kChunk);
        const uint64_t pool_chunks = 32 * rolling_need;
        check(32 * rolling_need <= pool_chunks && 32 * strict_need > pool_chunks,
              "32 concurrent short rolling requests fit where strict oversized envelopes cannot");
        uint64_t committed = 0;
        int rolling_admitted = 0, strict_admitted = 0;
        for (int i = 0; i < 32; ++i) {
            if (xe2::kv_admit(committed, rolling_need, pool_chunks).kind == xe2::KvAdmit::Fits) {
                committed += rolling_need;
                ++rolling_admitted;
            }
        }
        committed = 0;
        for (int i = 0; i < 32; ++i) {
            if (xe2::kv_admit(committed, strict_need, pool_chunks).kind == xe2::KvAdmit::Fits) {
                committed += strict_need;
                ++strict_admitted;
            }
        }
        check(rolling_admitted == 32 && strict_admitted < 32,
              "kv_admit admits all 32 rolling requests but not the strict envelopes");
    }

    // Shared prefix credit: a live slot keeps the pages it has. Reusing a slot that once held 6,000
    // tokens for a 1,000-token job costs the 6,000-token pages; reusing a 3,000-token slot for 3,500 costs
    // no more than a fresh 3,500-token slot.
    {
        std::vector<uint64_t> held6k, held3k;
        for (const auto& s : bf16) held6k.push_back(xe2::kv_chunks_for_bytes(xe2::kv_range_bytes(s, 6000), kChunk));
        for (const auto& s : bf16) held3k.push_back(xe2::kv_chunks_for_bytes(xe2::kv_range_bytes(s, 3000), kChunk));
        check(xe2::kv_slot_commit_chunks(bf16, held6k, 1000, kChunk) == xe2::kv_slot_commit_chunks(bf16, {}, 6000, kChunk),
              "live slot with more pages than the job needs commits the pages it holds");
        check(xe2::kv_slot_commit_chunks(bf16, held3k, 3500, kChunk) == xe2::kv_slot_commit_chunks(bf16, {}, 3500, kChunk),
              "live prefix credit: a 3,000-token live slot grown to 3,500 costs what a fresh 3,500 slot costs");
    }

    // Ranks: the more restrictive verdict wins.
    {
        const auto a = xe2::kv_admit(0, 10, 64), b = xe2::kv_admit(40, 30, 64), c = xe2::kv_admit(0, 70, 64);
        check(xe2::kv_admit_worse(a, b).kind == xe2::KvAdmit::Wait && xe2::kv_admit_worse(b, c).kind == xe2::KvAdmit::Never,
              "group verdict: Never > Wait > Fits");
    }

    // Overflow: 1,048,576 positions, and a range whose bytes pass 2^32.
    {
        const uint64_t m = 1ULL << 20;
        check(xe2::kv_slot_commit_chunks(bf16, {}, m, kChunk) == 11ULL * (512 + 512 + 32), "1M-token BF16 slot commits 11,616 chunks");
        check(xe2::kv_max_tokens_alone(bf16, kChunk, 11616, m) == m && xe2::kv_max_tokens_alone(bf16, kChunk, 11615, m) < m,
              "1M-token capacity is exact at 11,616 chunks");
        check(xe2::kv_slot_commit_chunks(bf16, {}, 800'000, kChunk) == 11ULL * (2 * 391 + 25), "800K-token slot commits exactly");
        const xe2::KvRangeShape wide{1, 8192};
        check(xe2::kv_range_bytes(wide, m) == 8589934592ULL, "range bytes past 2^32 stay exact in 64-bit");
        const std::vector<xe2::KvRangeShape> wides(40, wide);
        check(xe2::kv_slot_commit_chunks(wides, {}, m, kChunk) == 40ULL * 4096, "40 wide ranges at 1M tokens commit 163,840 chunks");
    }

    // Idle reclaim: a finished slot keeps 55 chunks; the next 4,096-token job on another slot is admitted
    // (idle pages count as free) and its growth evicts the idle slot instead of failing.
    {
        MockPool pool(bf16, 64, 2);
        std::deque<SimJob> jobs;
        jobs.push_back({4000, 96, {}, -1, 0, 0, false});
        jobs.push_back({4000, 96, {}, -1, 0, 0, false});
        const SimResult r = simulate(pool, jobs, 512, 1 << 20);
        check(r.finished == 2 && r.exhausted == 0 && r.refused == 0, "idle reclaim: two 4,096-token jobs in a row both finish");
        check(r.waits > 0, "idle reclaim: the second job waited for the first instead of sharing 64 chunks");
    }

    // Boundary sweep on the reported pool: every request up to the exact capacity finishes, everything
    // past it is refused before it starts, alone and two at a time.
    {
        int bad = 0;
        for (int prompt = 4096 - 70; prompt <= 4096 + 70; ++prompt) {
            for (int conc = 1; conc <= 2; ++conc) {
                MockPool pool(bf16, 64, 2);
                std::deque<SimJob> jobs;
                const int cap = (int)xe2::kv_max_tokens_alone(bf16, kChunk, 64, 1 << 20);
                const int max_tokens = std::max(1, std::min(64, cap - prompt));  // HTTP clamp
                for (int c = 0; c < conc; ++c) jobs.push_back({prompt, max_tokens, {}, -1, 0, 0, false});
                const SimResult r = simulate(pool, jobs, 512, 1 << 20);
                const bool fits = prompt < cap;
                if (r.exhausted != 0) ++bad;
                if (fits && r.finished != conc) ++bad;
                if (!fits && r.refused != conc) ++bad;
            }
        }
        check(bad == 0, "boundary sweep 4,026..4,166 tokens x 1 and 2 concurrent: no exhaustion, refusals exactly past capacity");
    }

    // Randomized mixes (fixed seeds): INT8 and BF16, 2..6 slots, pools from 40 to 400 chunks.
    {
        std::mt19937_64 rng(20261209);
        int exhausted = 0, wrong_refusal = 0, unfinished = 0, live = 0;
        for (int trial = 0; trial < 300; ++trial) {
            const auto& shapes = (trial % 2) ? int8 : bf16;
            const int slots = 2 + (int)(rng() % 5);
            const uint64_t max_chunks = 40 + rng() % 360;
            const int max_seq = 65536;
            MockPool pool(shapes, max_chunks, slots);
            std::deque<SimJob> jobs;
            const int n = 4 + (int)(rng() % 12);
            for (int i = 0; i < n; ++i) jobs.push_back({1 + (int)(rng() % 20000), 1 + (int)(rng() % 600), {}, -1, 0, 0, false});
            int never = 0;
            for (const auto& j : jobs)
                if (xe2::kv_slot_commit_chunks(shapes, {}, (uint64_t)std::min(j.prompt + j.max_tokens, max_seq), kChunk) > max_chunks) ++never;
            const SimResult r = simulate(pool, jobs, 512, max_seq);
            exhausted += r.exhausted;
            if (r.refused != never) ++wrong_refusal;
            if (r.finished + r.refused != n) ++unfinished;
            live += r.live_hits;
        }
        check(exhausted == 0, "300 random mixes: no admitted job ever met an exhausted pool");
        check(wrong_refusal == 0, "300 random mixes: refused exactly the jobs that cannot fit alone");
        check(unfinished == 0, "300 random mixes: every admitted job finished (no deadlock)");
        (void)live;
    }

    // Issue #98 regression: with --max-seq 131072, 6 slots, INT8 KV and a 2,305-chunk pool,
    // clients omitting max_tokens reserve max_seq - prompt and cap concurrency at 2; setting
    // --default-max-tokens 32768 unlocks 5 concurrent 20K-prompt slots with 0 exhaustion.
    {
        const int max_seq = 131072;
        const int prompt = 20000;
        MockPool pool_uncapped(int8, 2305, 6);
        std::deque<SimJob> jobs_uncapped;
        for (int i = 0; i < 6; ++i) jobs_uncapped.push_back({prompt, max_seq - prompt, {}, -1, 0, 0, false});
        const SimResult r_uncapped = simulate(pool_uncapped, jobs_uncapped, 4096, max_seq);
        check(r_uncapped.exhausted == 0 && r_uncapped.finished == 6 && r_uncapped.peak_running <= 3,
              "Issue #98 baseline: uncapped max_seq - prompt limits concurrency on a 2,305-chunk pool");

        MockPool pool_capped(int8, 2305, 6);
        std::deque<SimJob> jobs_capped;
        for (int i = 0; i < 6; ++i) jobs_capped.push_back({prompt, 32768, {}, -1, 0, 0, false});
        const SimResult r_capped = simulate(pool_capped, jobs_capped, 4096, max_seq);
        check(r_capped.exhausted == 0 && r_capped.finished == 6 && r_capped.peak_running >= 5,
              "Issue #98 fix: --default-max-tokens 32768 admits >=5 concurrent 20K-prompt jobs with 0 exhaustion");
    }


    // Production growth-arbitration seam: reservations grow one watermark at a time, pressure selects the
    // newest decoder, prefilling jobs are never victims, and a sole active job keeps making progress.
    {
        struct GJob {
            bool prefilling = false;
            int slot_id = 0;
            int kv_reserved = 0;
            int prompt = 1;
            int pos = 1;
            int max_tokens = 8192;
            bool done = false;
        };
        const int initial = xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 1, 8192, 8192, 1);
        const int grown = xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, 1, 8192, 8192, initial);
        const uint64_t c_initial = xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)initial, kChunk);
        const uint64_t c_grown = xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)grown, kChunk);
        const uint64_t capacity = c_initial + c_grown;
        bool double_counted_self = false;
        auto admit_pool = [&](const std::vector<xe2::KvSlotTarget>& others, const xe2::KvSlotTarget& incoming) {
            for (const auto& t : others) {
                if (t.slot_id == incoming.slot_id) double_counted_self = true;
            }
            uint64_t committed = 0;
            for (const auto& t : others) committed += xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)t.tokens, kChunk);
            const uint64_t need = xe2::kv_slot_commit_chunks(bf16, {}, (uint64_t)incoming.tokens, kChunk);
            return xe2::kv_admit(committed, need, capacity);
        };
        auto target_of = [](const GJob& j) {
            return xe2::kv_admit_target(xe2::KvAdmitMode::Rolling, j.prompt, j.max_tokens, 8192, j.pos, j.kv_reserved);
        };
        auto a = std::make_shared<GJob>(), b = std::make_shared<GJob>();
        a->slot_id = 0; b->slot_id = 1;
        a->kv_reserved = b->kv_reserved = initial;
        std::vector<std::shared_ptr<GJob>> active{a, b}, parked;
        a->pos = b->pos = initial;
        const size_t victim = xe2::kv_growth_victim(active, target_of, admit_pool);
        check(victim == 1 && active[0]->kv_reserved == grown && active[1]->kv_reserved == initial,
              "rolling growth pressure parks the newest decoder and preserves the oldest");
        parked.push_back(active[1]);
        active.erase(active.begin() + 1);

        int steps = 0;
        while ((!active.empty() || !parked.empty()) && steps++ < 100) {
            if (active.empty() && !parked.empty()) {
                active.push_back(parked.front());
                parked.erase(parked.begin());
                active[0]->kv_reserved = target_of(*active[0]);
            }
            const size_t v = xe2::kv_growth_victim(active, target_of, admit_pool);
            if (v != active.size()) {
                check(active.size() > 1, "one active decoder is never parked by growth pressure");
                parked.push_back(active[v]);
                active.erase(active.begin() + (ptrdiff_t)v);
                continue;
            }
            for (size_t i = 0; i < active.size();) {
                active[i]->pos += 16;
                if (active[i]->pos >= 2300) {
                    active[i]->done = true;
                    active.erase(active.begin() + (ptrdiff_t)i);
                } else {
                    ++i;
                }
            }
        }
        check(steps < 100 && active.empty() && parked.empty() && a->done && b->done,
              "parked rolling jobs resume one at a time and all complete without exceeding capacity");

        auto pre = std::make_shared<GJob>(), dec = std::make_shared<GJob>();
        pre->prefilling = true; pre->slot_id = 2; pre->kv_reserved = initial;
        dec->slot_id = 3; dec->kv_reserved = grown; dec->pos = grown;
        std::vector<std::shared_ptr<GJob>> mixed{dec, pre};
        check(xe2::kv_growth_victim(mixed, target_of, admit_pool) == 0,
              "mixed prefill/decode pressure parks the decoder rather than the prefiller");
        std::vector<std::shared_ptr<GJob>> only_pre{pre};
        check(xe2::kv_growth_victim(only_pre, target_of, admit_pool) == only_pre.size(),
              "growth arbitration never selects a prefilling victim");
        std::vector<std::shared_ptr<GJob>> single{dec};
        const int before_single = dec->kv_reserved;
        check(xe2::kv_growth_victim(single, target_of, admit_pool) == single.size() && dec->kv_reserved > before_single,
              "one active decoder grows its watermark and remains progress-capable");

        auto rank_admit = [&](const std::vector<xe2::KvSlotTarget>& others, const xe2::KvSlotTarget& incoming) {
            const auto a0 = admit_pool(others, incoming);
            const auto a1 = xe2::kv_admit(0, 1, 0); // bottleneck rank: Never
            return xe2::kv_admit_worse(a0, a1);
        };
        std::vector<std::shared_ptr<GJob>> ranks{std::make_shared<GJob>(), std::make_shared<GJob>()};
        ranks[0]->slot_id = 4; ranks[1]->slot_id = 5;
        ranks[0]->kv_reserved = ranks[1]->kv_reserved = initial;
        ranks[0]->pos = ranks[1]->pos = initial;
        check(xe2::kv_growth_victim(ranks, target_of, rank_admit) == 1,
              "rank bottleneck through kv_admit_worse selects the newest decoder");
        check(!double_counted_self, "growth admission excludes the growing slot rather than double-counting it");
        check(xe2::kv_admit_target(xe2::KvAdmitMode::Strict, 1, 8192, 8192, 1, initial) == 8192,
              "strict admission target remains the full envelope");
    }

    std::printf("%d passed, %d failed\n", passes, failures);
    return failures == 0 ? 0 : 1;
}
