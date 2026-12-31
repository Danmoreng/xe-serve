// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/nc_dflash_prefix.hpp"
#include "../src/lineage_prefix_cache.hpp"
#include <cstdio>
#include <cstring>

using namespace xe2;

static int errors = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #cond); ++errors; } } while (0)
template<class F> static bool rejects(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static void roundtrip(int position, bool i8) {
    NcDraftPrefix p{{position, 32, i8, {5, 7, 9, 15, 32}}, {}};
    auto& l = p.layout;
    std::array<std::array<std::vector<uint8_t>, 4>, 5> source;
    size_t next = 0, calls = 0;
    p.data.resize(l.bytes());
    l.spans([&](size_t layer, size_t plane, size_t off, size_t n) {
        CHECK(layer < 4 && plane < (i8 ? 4u : 2u));
        CHECK(off == next && n > 0 && off+n <= p.data.size());
        CHECK(n == size_t(std::min(position, l.caps[layer])) * (plane > 1 ? 32 : i8 ? 1024 : 2048));
        auto& v = source[layer][plane];
        v.resize(n);
        for (size_t k = 0; k < n; ++k) v[k] = uint8_t(41*layer + 17*plane + k);
        std::memcpy(p.data.data()+off, v.data(), n);
        next += n;
        ++calls;
    });
    CHECK(next == p.data.size());
    CHECK(calls == (position ? (i8 ? 16u : 8u) : 0u));
    p.validate(l);
    l.spans([&](size_t layer, size_t plane, size_t off, size_t n) {
        CHECK(std::memcmp(source[layer][plane].data(), p.data.data()+off, n) == 0);
    });
    auto mismatch = l;
    mismatch.int8 = !i8;
    CHECK(rejects([&] { p.validate(mismatch); }));
    mismatch = l;
    ++mismatch.pos;
    CHECK(rejects([&] { p.validate(mismatch); }));
    mismatch = l;
    ++mismatch.caps[0];
    CHECK(rejects([&] { p.validate(mismatch); }));
    if (!p.data.empty()) {
        p.data.pop_back();
        CHECK(rejects([&] { p.validate(l); }));
    }
}

int main() {
    LineageBreakpoints bp{7112, 32724, 9900, false};
    nc_align_draft_breakpoints(bp, 32725, 2048);
    CHECK(bp.system_pos == 6144 && bp.pre_think_pos == 30720 && bp.history_think_pos == 8192);
    bp = {1989, 0, 0, true};
    nc_align_draft_breakpoints(bp, 2047, 2048);
    CHECK(!bp.capture_prompt_end && bp.system_pos == 0 && bp.pre_think_pos == 0);
    bp = {1989, 0, 0, true};
    nc_align_draft_breakpoints(bp, 2048, 2048);
    CHECK(bp.capture_prompt_end && bp.system_pos == 0 && bp.pre_think_pos == 0);
    bp = {1989, 0, 0, true};
    nc_align_draft_breakpoints(bp, 2100, 512);
    CHECK(!bp.capture_prompt_end && bp.system_pos == 1536 && bp.pre_think_pos == 2048);
    CHECK(rejects([&] { nc_align_draft_breakpoints(bp, 2100, 0); }));
    for (bool i8 : {false,true}) for (int n : {0, 1, 4, 5, 6, 9, 15, 16, 29, 32}) roundtrip(n, i8);
    NcDraftPrefixLayout l{300000, 409600, true, {4096,4096,4096,4096,409600}};
    CHECK(l.bytes() == 33u * 1024 * 1024);
    l.int8 = false;
    CHECK(l.bytes() == 64u * 1024 * 1024);
    l = {18, 19, true, {19,19,19,19,19}};
    CHECK(l.bytes() == 0);
    l.pos = 20;
    CHECK(rejects([&] { l.bytes(); }));
    l.pos = 18;
    l.caps[4] = 0;
    CHECK(rejects([&] { l.bytes(); }));
    l.caps[4] = 20;
    CHECK(rejects([&] { l.bytes(); }));
    using Cache = LineagePrefixCache<int>;
    Cache c(true, 64);
    CHECK(!c.record_checkpoint({1,2}, true, 65, 1));
    CHECK(c.record_checkpoint({1,2}, true, 32, 2));
    CHECK(c.record_checkpoint({1,2,3,4}, true, 32, 4));
    // Even an exact live extension cannot use an uncommitted draft.
    c.set_live({1,2,3,4,5}, false);
    int last = -1;
    auto match = c.match_and_prepare({1,2,3,4,5,6}, true, &last);
    CHECK(match.kind == Cache::MatchKind::Snapshot && last == 4 && match.matched_len == 4);
    match = c.match_and_prepare({1,2,7}, true, &last);
    CHECK(match.kind == Cache::MatchKind::Snapshot && last == 2 && c.cur_bytes() == 32);
    c.invalidate_all();
    CHECK(c.cur_bytes() == 0 && c.match_and_prepare({1,2,7}, true, &last).kind == Cache::MatchKind::Miss);
    if (!errors) std::puts("PASS Nano DFlash2 prefix snapshots");
    return errors != 0;
}
