// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Conversation parking of the single-slot lineage cache, against a fake KV memory whose row r holds a hash of the
// first r + 1 tokens. Every resumed prefix must read back exactly the rows a cold prefill would have written.

#include "../src/lineage_parking.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
struct Rows { int first = 0; std::vector<uint64_t> v; };
struct Snap { int len = 0; uint64_t hash = 0; };
using Cache = xe2::LineagePrefixCache<Snap>;
using Lot = xe2::LineageParkingLot<Snap, Rows>;

uint64_t mix(uint64_t h, int t) { return (h ^ (uint64_t)(unsigned)t) * 1099511628211ULL + 7; }

struct Engine {
    std::vector<uint64_t> vram = std::vector<uint64_t>(60000, 0);
    int pos = 0;
    uint64_t ring = 0; // stands for the sliding-window rings: only valid at `pos`
    int prefilled = 0;
    long long copied = 0;
    bool fail_reads = false;
    Cache cache;
    Lot lot;

    explicit Engine(uint64_t budget, bool parking = true)
        : cache(true, budget), lot(parking, Lot::Backend{
              [this](int a, int b) {
                  if (fail_reads) throw std::runtime_error("read");
                  copied += b - a;
                  return Rows{a, std::vector<uint64_t>(vram.begin() + a, vram.begin() + b)};
              },
              [this](const Rows& r, int limit) {
                  for (int i = 0; i < (int)r.v.size() && r.first + i < limit; ++i) vram[(size_t)(r.first + i)] = r.v[(size_t)i];
              },
              [this](int len) -> std::optional<std::pair<Snap, uint64_t>> {
                  if (len != pos) return std::nullopt;
                  return std::pair{Snap{pos, ring}, (uint64_t)100};
              },
              1}) {}

    void write(int t) { ring = mix(ring, t); vram[(size_t)pos++] = ring; }

    // One request the way run_muse_glimmer_session() drives the cache. Returns the reused tokens.
    int run(const std::vector<int>& prompt, const std::vector<int>& answer, int sys = 0) {
        lot.select(cache, prompt, false);
        Snap s;
        const auto m = cache.match_and_prepare(prompt, false, &s);
        if (m.kind == Cache::MatchKind::Snapshot) { pos = s.len; ring = s.hash; }
        else if (m.kind == Cache::MatchKind::Miss) { pos = 0; ring = 0; }
        CHECK(pos == m.matched_len);
        uint64_t h = 0;
        for (int i = 0; i < pos; ++i) { h = mix(h, prompt[(size_t)i]); CHECK(vram[(size_t)i] == h); }
        CHECK(ring == h);
        const int end = (int)(prompt.size() + answer.size());
        lot.before_write(cache, pos, end);
        const int reused = pos;
        for (int i = pos; i < (int)prompt.size(); ++i) {
            write(prompt[(size_t)i]);
            if (pos == sys) cache.record_checkpoint({prompt.begin(), prompt.begin() + sys}, false, 100, Snap{pos, ring});
        }
        cache.record_checkpoint(prompt, false, 100, Snap{pos, ring});
        lot.settle(cache);
        std::vector<int> live = prompt;
        for (int t : answer) { write(t); live.push_back(t); }
        cache.set_live(live, false);
        prefilled += (int)prompt.size() - reused;
        CHECK(lot.bytes() + cache.cur_bytes() <= std::max<uint64_t>(cache.max_bytes(), cache.cur_bytes()));
        return reused;
    }
};

std::vector<int> seq(int n, int base) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + i % 977;
    return v;
}
std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
} // namespace

int main() {
    const auto a1 = seq(20000, 1000), ans = seq(100, 5), tool = seq(300, 9), probe = seq(60, 70000);
    const auto a2 = cat(cat(a1, ans), tool);

    { // A short foreign request no longer costs the long conversation its context, and copies only its own rows.
        Engine off(1 << 20, false), e(1 << 20);
        off.run(a1, ans); off.run(probe, ans);
        CHECK(off.run(a2, ans) == 0);
        e.run(a1, ans);
        CHECK(e.run(probe, ans) == 0 && e.copied == 160 && e.lot.size() == 1);
        CHECK(e.run(a2, ans) == 20100 && e.lot.size() == 0 && e.lot.resumed == 1);
        CHECK(e.lot.bytes() == 0);
    }
    { // Reasoning dropped from the history: the parked conversation still answers from its deeper checkpoint.
        Engine e(1 << 20);
        e.run(a1, ans); e.run(probe, ans);
        CHECK(e.run(cat(cat(a1, seq(20, 3)), tool), ans) == 20000);
    }
    { // A second session with the same system block forks: both keep their rows.
        Engine e(1 << 20);
        const auto sys = seq(4000, 200);
        const auto s1 = cat(sys, seq(9000, 30000)), s2 = cat(sys, seq(6000, 40000));
        e.run(s1, ans, 4000);
        CHECK(e.run(s2, ans, 4000) == 4000 && e.lot.size() == 1);
        CHECK(e.run(cat(cat(s1, ans), tool), ans) == 13100 && e.lot.size() == 1);
        CHECK(e.run(cat(cat(s2, ans), tool), ans) == 10100);
    }
    { // Dropping a short tail of the same conversation is not a fork worth keeping.
        Engine e(1 << 20);
        e.run(a1, seq(1500, 5));
        CHECK(e.run(cat(a1, tool), ans) == 20000 && e.lot.size() == 0);
    }
    { // Budget: the least recently parked conversation goes first, and one that cannot fit is dropped.
        Engine e(9000);
        const auto b1 = seq(5000, 50000), c1 = seq(5000, 90000);
        e.run(a1, ans); e.run(b1, ans);
        CHECK(e.lot.size() == 1);
        e.run(c1, ans);
        CHECK(e.lot.evicted == 1 && e.lot.size() == 1);
        CHECK(e.run(cat(cat(b1, ans), tool), ans) == 5100);
        CHECK(e.run(a2, ans) == 0);
    }
    { // A failed copy fails closed.
        Engine e(1 << 20);
        e.run(a1, ans);
        e.fail_reads = true;
        bool threw = false;
        try { e.run(probe, ans); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw && e.lot.size() == 0 && e.lot.bytes() == 0);
    }
    { // Need-spec prompts do not resume a conversation without drafter context.
        Engine e(1 << 20);
        e.run(a1, ans); e.run(probe, ans);
        CHECK(e.cache.reusable_len(a2, true) == 0);
        e.lot.select(e.cache, a2, true);
        CHECK(e.lot.resumed == 0);
    }
    // Random interleavings of growing conversations; Engine::run() checks every reused row.
    long long reused = 0, cold = 0;
    for (int seed = 0; seed < 60; ++seed) {
        std::mt19937 rng((unsigned)seed);
        auto pick = [&](int lo, int hi) { return lo + (int)(rng() % (unsigned)(hi - lo + 1)); };
        Engine e(seed % 3 == 0 ? 6000u : seed % 3 == 1 ? 30000u : 1u << 22);
        const auto sys = seq(pick(1024, 3000), 11);
        std::vector<std::vector<int>> conv(4);
        for (size_t i = 0; i < conv.size(); ++i)
            conv[i] = cat(i % 2 ? sys : seq(pick(2, 3000), 1000 * (int)i), seq(pick(1, 4000), 100000 + 5000 * (int)i));
        for (int step = 0; step < 60; ++step) {
            auto& c = conv[(size_t)pick(0, 3)];
            const auto answer = seq(pick(1, 1500), pick(0, 1 << 20));
            const int r = e.run(c, answer, (int)sys.size());
            (r ? reused : cold) += r ? r : (long long)c.size();
            if (pick(0, 3)) c = cat(c, answer); // else: answer dropped or rewritten by the client
            c = cat(c, seq(pick(1, 400), pick(0, 1 << 20)));
            if (c.size() > 30000) c.resize((size_t)pick(1500, 6000));
        }
    }
    CHECK(reused > cold);
    std::printf("PASS lineage parking (random runs: %lld tokens reused, %lld cold)\n", reused, cold);
    return 0;
}
