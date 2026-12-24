// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for src/gemma4_prefix_cache.hpp (format gemma4_t2_v1). No GPU.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_gemma4_prefix_cache_cpu.cpp -o /tmp/t && /tmp/t
//
// A fake device holds each KV owner's planes as host bytes with the engine's slot mapping (ring: pos % ring_cap,
// linear: pos). A fake forward writes, for every position, row bytes that depend on the whole token prefix, as a
// real KV row does. Each case compares a cold prefill against restore + continuation on the rows the attention
// kernels read at the final position (ring: [n - window, n), linear: [0, n)), byte for byte.
#include "gemma4_prefix_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint32_t kWindow = 1024;
constexpr uint32_t kMaxSeq = 8192;
uint32_t ring_cap_for(uint32_t max_batch) { return kWindow + max_batch + 64; } // gemma4_sliding_ring_cap

// 7 layers: sliding/full pattern with the last two layers sharing earlier owners' KV (kv_source[l] != l).
Gemma4T2Identity make_identity(uint32_t kv_dtype, uint32_t max_batch = 128) {
    const std::vector<int> kv_source = {0, 1, 2, 3, 4, 3, 4};
    std::vector<Gemma4T2LayerGeom> geom;
    for (int l = 0; l < 7; ++l) {
        const bool sliding = (l % 2) == 1 ? false : true;
        geom.push_back({sliding, /*k_eq_v=*/!sliding, sliding ? 2u : 1u, sliding ? 8u : 16u});
    }
    Gemma4T2Identity id;
    id.kv_dtype = kv_dtype;
    id.max_batch = max_batch;
    id.model_fingerprint = 0x1234;
    id.owners = gemma4_t2_owner_layouts(kv_source, geom, kv_dtype, ring_cap_for(max_batch), kWindow, kMaxSeq);
    return id;
}

struct FakeKv {
    Gemma4T2Identity id;
    std::vector<std::array<std::vector<uint8_t>, kGemma4T2Planes>> planes;
    bool bad_access = false;
    bool throw_on_second_read = false;
    bool flush_fail_once = false;
    int reads = 0;
    int flushes = 0;
    uint8_t* retained_dst = nullptr;
    uint8_t retained_marker = 0;

    explicit FakeKv(const Gemma4T2Identity& ident) : id(ident), planes(ident.owners.size()) {
        for (size_t o = 0; o < id.owners.size(); ++o)
            for (int p = 0; p < kGemma4T2Planes; ++p)
                planes[o][p].assign((size_t)id.owners[o].cap * id.owners[o].row_bytes[p], 0);
    }
    uint8_t* row(size_t o, int p, int slot0, int rows) {
        const auto& L = id.owners[o];
        if (!L.row_bytes[p] || slot0 < 0 || rows <= 0 || (uint32_t)(slot0 + rows) > L.cap) {
            bad_access = true; // touching an absent plane (null V under k_eq_v) or out of range
            return nullptr;
        }
        return planes[o][p].data() + (size_t)slot0 * L.row_bytes[p];
    }
    void read_rows(size_t o, int p, int slot0, int rows, uint8_t* dst) {
        ++reads;
        if (throw_on_second_read && reads == 1) retained_dst = dst;
        if (throw_on_second_read && reads == 2) throw std::runtime_error("injected gemma read failure");
        if (uint8_t* s = row(o, p, slot0, rows)) std::memcpy(dst, s, (size_t)rows * id.owners[o].row_bytes[p]);
    }
    void write_rows(size_t o, int p, int slot0, int rows, const uint8_t* src) {
        if (uint8_t* d = row(o, p, slot0, rows)) std::memcpy(d, src, (size_t)rows * id.owners[o].row_bytes[p]);
    }
    void flush() {
        ++flushes;
        if (retained_dst) {
            *retained_dst = 0xA5u;
            retained_marker = *retained_dst;
        }
        if (flush_fail_once) {
            flush_fail_once = false;
            throw std::runtime_error("injected gemma flush failure");
        }
    }
};

uint64_t prefix_hash(const std::vector<int>& tokens, int pos) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i <= pos; ++i) h = (h ^ (uint64_t)(uint32_t)tokens[(size_t)i]) * 1099511628211ull;
    return h;
}

// Row content of position `pos` = f(hash of token prefix [0, pos], layer, plane, byte).
void fill_row(uint8_t* r, uint64_t h, const Gemma4T2OwnerLayout& L, int p) {
    for (uint32_t j = 0; j < L.row_bytes[p]; ++j)
        r[j] = (uint8_t)((h >> ((j % 8) * 8)) ^ (L.layer * 31u + (uint32_t)p * 7u + j));
}

void forward(FakeKv& dev, const std::vector<int>& tokens, int from, int to) {
    uint64_t h = 1469598103934665603ull;
    for (int pos = 0; pos < to; ++pos) {
        h = (h ^ (uint64_t)(uint32_t)tokens[(size_t)pos]) * 1099511628211ull;
        if (pos < from) continue;
        for (size_t o = 0; o < dev.id.owners.size(); ++o) {
            const auto& L = dev.id.owners[o];
            const int slot = L.ring_cap ? pos % (int)L.ring_cap : pos;
            for (int p = 0; p < kGemma4T2Planes; ++p)
                if (L.row_bytes[p]) fill_row(dev.planes[o][p].data() + (size_t)slot * L.row_bytes[p], h, L, p);
        }
    }
}

// Every stored block holds its positions' rows in position order (de-rotated), plane by plane.
bool entry_is_position_ordered(const Gemma4T2Entry& e) {
    std::vector<uint8_t> want;
    for (size_t o = 0; o < e.owners.size(); ++o) {
        const auto& L = e.id.owners[o];
        for (const auto& b : e.owners[o].blocks) {
            size_t off = 0;
            for (int p = 0; p < kGemma4T2Planes; ++p) {
                if (!L.row_bytes[p]) continue;
                want.resize(L.row_bytes[p]);
                for (int i = 0; i < b->rows; ++i) {
                    fill_row(want.data(), prefix_hash(e.tokens, b->row0 + i), L, p);
                    if (std::memcmp(b->bytes.data() + off + (size_t)i * L.row_bytes[p], want.data(), want.size())) return false;
                }
                off += (size_t)b->rows * L.row_bytes[p];
            }
        }
    }
    return true;
}

// Bytes the attention kernels read at position n - 1 (and later positions write before reading).
bool visible_equal(const FakeKv& a, const FakeKv& b, int n) {
    for (size_t o = 0; o < a.id.owners.size(); ++o) {
        const auto& L = a.id.owners[o];
        const int lo = L.ring_cap ? std::max(0, n - (int)L.window) : 0;
        for (int p = 0; p < kGemma4T2Planes; ++p) {
            if (!L.row_bytes[p]) continue;
            for (int pos = lo; pos < n; ++pos) {
                const int slot = L.ring_cap ? pos % (int)L.ring_cap : pos;
                const size_t off = (size_t)slot * L.row_bytes[p];
                if (std::memcmp(a.planes[o][p].data() + off, b.planes[o][p].data() + off, L.row_bytes[p]) != 0)
                    return false;
            }
        }
    }
    return true;
}

std::vector<int> make_tokens(int n, int seed) {
    std::vector<int> t((size_t)n);
    uint32_t x = 2463534242u ^ (uint32_t)seed;
    for (auto& v : t) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v = (int)(x % 50000u);
    }
    return t;
}

std::vector<int> concat(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// Cold prefill of `prompt` vs (dirty device) restore of the best entry + prefill of the rest. Returns restored len.
int cold_vs_cached(Gemma4PrefixCache& cache, const std::vector<int>& prompt, bool& equal, bool& bad_access,
                   FakeKv* cached_out = nullptr) {
    FakeKv cold(cache.identity());
    forward(cold, prompt, 0, (int)prompt.size());
    FakeKv cached(cache.identity());
    forward(cached, make_tokens((int)prompt.size(), 999), 0, (int)prompt.size()); // another conversation's rows
    auto [entry, len] = cache.find_best(prompt);
    int restored = 0;
    if (entry) {
        std::string why;
        restored = cache.restore(cached, *entry, len, why).len;
    }
    forward(cached, prompt, restored, (int)prompt.size());
    equal = visible_equal(cold, cached, (int)prompt.size());
    bad_access = cold.bad_access || cached.bad_access;
    if (cached_out) *cached_out = cached;
    return restored;
}

void t1_exact_hit() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(1024, 1);
    FakeKv dev(id);
    forward(dev, base, 0, 1024);
    check(cache.capture(dev, base), "Gl-T1 capture at L = window = 1024");
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, concat(base, make_tokens(64, 2)), eq, bad);
    check(got == 1024 && eq && !bad, "Gl-T1 exact prefix hit restores 1024 and continuation of 64 is byte-identical");
}

void t2_ring_wrap_ladder() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(3072, 3);
    FakeKv dev(id);
    int prev = 0;
    for (int rung : {1024, 2048, 3072}) {
        forward(dev, base, prev, rung);
        prev = rung;
        check(cache.capture(dev, std::vector<int>(base.begin(), base.begin() + rung)),
              "Gl-T2 capture ladder rung " + std::to_string(rung));
    }
    // Two full-attention owners: rung 2048 shares block 0, rung 3072 shares blocks 0-1. Sliding rings never
    // hold a complete aligned block at both rungs, so they share nothing.
    check(cache.stats().shared_blocks == 6, "Gl-T2 ladder shares 6 complete full-layer blocks (COW)");
    bool ordered = true;
    for (const auto& e : cache.entries()) ordered &= entry_is_position_ordered(*e);
    check(ordered, "Gl-T2 every stored ring and linear block is de-rotated into position order");
    for (int rung : {1024, 2048, 3072}) {
        bool eq = false, bad = false;
        const auto prompt = concat(std::vector<int>(base.begin(), base.begin() + rung), make_tokens(64, 100 + rung));
        const int got = cold_vs_cached(cache, prompt, eq, bad);
        check(got == rung && eq && !bad, "Gl-T2 ring wrap: restore rung " + std::to_string(rung) +
                                             " (>= 2 wraps at 3072) + 64 tokens is byte-identical");
    }
}

void t3_window_plus_one() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens((int)kWindow + 1, 4);
    FakeKv dev(id);
    forward(dev, base, 0, (int)base.size());
    cache.capture(dev, base);
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, concat(base, make_tokens(64, 5)), eq, bad);
    check(got == (int)kWindow + 1 && eq && !bad, "Gl-T3 snapshot at window + 1 restores and continues byte-identically");
}

void t4_int8_shared_owner_dedupe() {
    const auto id = make_identity(2);
    check(id.owners.size() == 5, "Gl-T4 7 layers with 2 aliasing layers give 5 KV owners");
    Gemma4PrefixCache cache(id, 1ull << 30);
    const int L = 2000;
    const auto base = make_tokens(L, 6);
    FakeKv dev(id);
    forward(dev, base, 0, L);
    cache.capture(dev, base);
    // Sliding owners (layers 0, 2, 4): BF16 K + V, 2 heads x 8 dims, rows [L - ring_cap, L).
    // Full owners (layers 1, 3): INT8 shared-u K (1 head x 16) + one fp32 scale per head, rows [0, L).
    const size_t ring_rows = std::min<size_t>(L, ring_cap_for(128));
    const size_t expect = 3 * ring_rows * (2 * 2 * 8 * 2) + 2 * (size_t)L * (16 + 4);
    check(cache.resident_bytes() == expect,
          "Gl-T4 INT8_SHARED host bytes == hand-computed " + std::to_string(expect) + " (aliased layers store nothing)");
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, concat(base, make_tokens(64, 7)), eq, bad);
    check(got == L && eq && !bad, "Gl-T4 INT8_SHARED restore incl. scales is byte-identical");
}

void t5_bf16_shared_no_v() {
    const auto id = make_identity(1);
    bool full_v_absent = true;
    for (const auto& o : id.owners)
        if (!o.ring_cap && o.row_bytes[1] != 0) full_v_absent = false;
    check(full_v_absent, "Gl-T5 BF16_SHARED full owners have no V plane");
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(1500, 8);
    FakeKv dev(id);
    forward(dev, base, 0, 1500);
    cache.capture(dev, base);
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, concat(base, make_tokens(64, 9)), eq, bad);
    check(got == 1500 && eq && !bad && !dev.bad_access, "Gl-T5 BF16_SHARED restore never touches the null V plane");
}

void t6_identity_mismatch_refused() {
    const auto id = make_identity(0, 128);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(1024, 10);
    FakeKv dev(id);
    forward(dev, base, 0, 1024);
    cache.capture(dev, base);
    const auto& e = *cache.entries().front();
    const auto other = make_identity(0, 64); // different max_batch => different ring_cap
    check(!Gemma4PrefixCache::why_not_restorable(e, other, 1000).empty(),
          "Gl-T6 restore into a process with a different max_batch / ring_cap is refused");
    auto bad_ver = id;
    bad_ver.format_version = kGemma4T2FormatVersion + 1;
    check(Gemma4PrefixCache::why_not_restorable(e, bad_ver, 1000) == "format_version", "Gl-T6 unknown format_version is refused");
    bool threw = false;
    try {
        Gemma4PrefixCache bad(bad_ver, 1);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "Gl-T6 a cache cannot be built for an unknown format_version");
    // Entry tampered to claim another identity: restore refuses before any device write and drops the entry.
    auto forged = std::make_shared<Gemma4T2Entry>(e);
    forged->id.model_fingerprint ^= 1;
    FakeKv target(id);
    const auto before = target.planes;
    std::string why;
    const auto hit = cache.restore(target, *forged, 1000, why);
    check(hit.len == 0 && why == "identity_mismatch" && target.planes == before,
          "Gl-T6 identity-mismatched entry restores nothing and leaves the device untouched");
}

void t7_partial_prefix() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(1100, 11);
    FakeKv dev(id);
    forward(dev, base, 0, 1100);
    cache.capture(dev, base);
    auto prompt = base;
    prompt[100] ^= 1; // differs at position 100, equal before
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, prompt, eq, bad);
    check(got == 100 && eq && !bad, "Gl-T7 prefix match stops at the first differing token (100) and stays exact");

    // A long entry whose ring no longer holds [m - window, m) must not be used for a short partial match.
    const auto longer = make_tokens(4000, 12);
    FakeKv dev2(id);
    forward(dev2, longer, 0, 4000);
    cache.capture(dev2, longer);
    auto p2 = longer;
    p2[1500] ^= 1;
    auto [entry, len] = cache.find_best(p2);
    check(!entry || len == 0, "Gl-T7 partial match below lo + window of a ring is not restorable");
}

void t8_negative_controls() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(1200, 13);
    FakeKv dev(id);
    forward(dev, base, 0, 1200);
    cache.capture(dev, base);
    const auto prompt = concat(base, make_tokens(64, 14));
    bool eq = false, bad = false;
    FakeKv cached(id);
    cold_vs_cached(cache, prompt, eq, bad, &cached);
    FakeKv cold(id);
    forward(cold, prompt, 0, (int)prompt.size());
    cached.planes[1][0][5 * id.owners[1].row_bytes[0] + 3] ^= 0x40; // one byte of a restored full-layer K row
    check(eq && !visible_equal(cold, cached, (int)prompt.size()), "Gl-T8 NC2: one corrupted restored K byte is detected");

    // Corrupted host block: checksum refusal before any device write; the entry is dropped.
    auto& blk = const_cast<Gemma4T2Block&>(*cache.entries().front()->owners[0].blocks.back());
    blk.bytes[7] ^= 1;
    FakeKv target(id);
    forward(target, make_tokens(1300, 15), 0, 1300);
    const auto before = target.planes;
    auto [entry, len] = cache.find_best(prompt);
    std::string why;
    const auto hit = entry ? cache.restore(target, *entry, len, why) : Gemma4T2Hit{};
    check(entry && hit.len == 0 && why == "checksum" && target.planes == before && cache.num_entries() == 0 &&
              cache.stats().restore_refusals == 1,
          "Gl-T8 corrupted block is refused (checksum), device untouched, entry dropped");
}

void t9_lru_budget_eviction() {
    const auto id = make_identity(0);
    const auto probe = make_tokens(1100, 16);
    size_t one = 0;
    {
        Gemma4PrefixCache c(id, 1ull << 30);
        FakeKv dev(id);
        forward(dev, probe, 0, 1100);
        c.capture(dev, probe);
        one = c.resident_bytes();
    }
    Gemma4PrefixCache cache(id, one * 5 / 2); // room for two independent entries
    std::vector<std::vector<int>> prompts;
    for (int i = 0; i < 3; ++i) prompts.push_back(make_tokens(1100, 20 + i));
    auto put = [&](int i) {
        FakeKv dev(id);
        forward(dev, prompts[(size_t)i], 0, 1100);
        return cache.capture(dev, prompts[(size_t)i]);
    };
    put(0);
    put(1);
    cache.find_best(concat(prompts[0], {1})); // touch entry 0: entry 1 becomes LRU
    put(2);
    bool has0 = false, has1 = false, has2 = false;
    for (const auto& e : cache.entries()) {
        has0 |= e->tokens == prompts[0];
        has1 |= e->tokens == prompts[1];
        has2 |= e->tokens == prompts[2];
    }
    check(cache.num_entries() == 2 && has0 && !has1 && has2 && cache.stats().evictions == 1,
          "Gl-T9 LRU evicts the least recently used entry when the budget binds");
    check(cache.resident_bytes() <= cache.budget_bytes(), "Gl-T9 resident bytes stay within budget");

    Gemma4PrefixCache tiny(id, one - 1);
    FakeKv dev(id);
    forward(dev, probe, 0, 1100);
    check(!tiny.capture(dev, probe) && tiny.stats().capture_refusals == 1 && tiny.num_entries() == 0,
          "Gl-T9 an entry larger than the whole budget is refused, not stored");

    // Shared blocks count once: an extension of a resident prefix adds only its private blocks.
    Gemma4PrefixCache sh(id, 1ull << 30);
    const auto longp = make_tokens(2200, 30);
    FakeKv d2(id);
    forward(d2, longp, 0, 1100);
    sh.capture(d2, std::vector<int>(longp.begin(), longp.begin() + 1100));
    const size_t r1 = sh.resident_bytes();
    forward(d2, longp, 1100, 2200);
    sh.capture(d2, longp);
    size_t sum = 0;
    for (const auto& e : sh.entries())
        for (const auto& o : e->owners)
            for (const auto& b : o.blocks) sum += b->bytes.size();
    check(sh.resident_bytes() < sum && sh.resident_bytes() > r1, "Gl-T9 COW-shared blocks are counted once in resident bytes");
}

void t10_capture_floor() {
    const auto id = make_identity(0);
    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto base = make_tokens(512, 40);
    FakeKv dev(id);
    forward(dev, base, 0, 512);
    check(!cache.capture(dev, base) && cache.num_entries() == 0 && cache.stats().capture_refusals == 0,
          "prompts shorter than one block are not captured (not counted as refusals)");
}

void t11_default_on_policy() {
    auto throws = [](const char* env, bool has_drafter, bool cli_on = true) {
        try {
            (void)gemma4_t2_should_enable(env, has_drafter, cli_on);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    check(gemma4_t2_should_enable(nullptr, false, true), "default ON when env unset and no drafter");
    check(gemma4_t2_should_enable("", false, true), "default ON when env empty and no drafter");
    check(gemma4_t2_should_enable(nullptr, true, true), "default ON when drafter active (gemma4_t2_v2 snapshots drafter KV)");
    check(!gemma4_t2_should_enable(nullptr, false, false), "--no-prefix-cache disables default ON");
    check(!gemma4_t2_should_enable(nullptr, true, false), "--no-prefix-cache disables default ON with drafter");
    check(!gemma4_t2_should_enable("0", false, true), "XE_GEMMA4_PREFIX_CACHE=0 disables");
    check(!gemma4_t2_should_enable("0", true, true), "XE_GEMMA4_PREFIX_CACHE=0 disables with drafter");
    check(gemma4_t2_should_enable("1", false, false), "XE_GEMMA4_PREFIX_CACHE=1 explicitly enables");
    check(gemma4_t2_should_enable("1", true, true), "XE_GEMMA4_PREFIX_CACHE=1 enables with drafter");
    check(throws("true", false, true), "invalid XE_GEMMA4_PREFIX_CACHE value fails closed");
}

void t12_dflash_4plane_int8_owners() {
    auto id = make_identity(0);
    id.drafter_fingerprint = 0xD1A54ULL;
    // Append 2 synthetic DFlash INT8 owners (1 sliding ring, 1 full linear) using all 4 planes (K, V, k_scale, v_scale).
    Gemma4T2OwnerLayout df_sl;
    df_sl.layer = 7;
    df_sl.ring_cap = 2048 + 256;
    df_sl.window = 2048;
    df_sl.cap = df_sl.ring_cap;
    df_sl.row_bytes = {1024, 1024, 32, 32};
    Gemma4T2OwnerLayout df_fl;
    df_fl.layer = 8;
    df_fl.ring_cap = 0;
    df_fl.window = 0;
    df_fl.cap = kMaxSeq;
    df_fl.row_bytes = {1024, 1024, 32, 32};
    id.owners.push_back(df_sl);
    id.owners.push_back(df_fl);

    Gemma4PrefixCache cache(id, 1ull << 30);
    const auto p1 = make_tokens(2600, 91);
    auto p2 = p1;
    p2.resize(2650, 777);
    FakeKv dev(id);
    const auto target_only = std::vector<int>(p1.begin(), p1.begin() + 2048);
    check(!cache.capture(dev, target_only) && cache.num_entries() == 0,
          "t12 target-only capture of attached DFlash planes is refused by default");
    check(dev.reads == 0, "t12 refused target-only capture performs no device reads");
    auto [stale_entry, stale_len] = cache.find_best(concat(target_only, make_tokens(32, 92)));
    check(!stale_entry && stale_len == 0, "t12 refused stale/zero draft planes leave no strict-extension prefix hit");
    forward(dev, p1, 0, 2600);
    check(cache.capture(dev, p1, true), "t12 captures target + 4-plane INT8 DFlash owners past ring wrap once DFlash ingest is ready");
    FakeKv fresh(id);
    auto [e, len] = cache.find_best(p2);
    std::string why;
    const Gemma4T2Hit hit = cache.restore(fresh, *e, len, why);
    check(why.empty() && hit.len == 2600, "t12 restores target + 4-plane INT8 DFlash prefix cleanly");
    forward(fresh, p2, hit.len, 2650);
    FakeKv ref(id);
    forward(ref, p2, 0, 2650);
    bool exact = true;
    for (size_t oi = 0; oi < id.owners.size(); ++oi) {
        const auto& L = id.owners[oi];
        const int lo = L.ring_cap ? std::max(0, 2650 - (int)L.window) : 0;
        for (int pos = lo; pos < 2650; ++pos) {
            const int sl = L.ring_cap ? pos % (int)L.ring_cap : pos;
            for (int p = 0; p < kGemma4T2Planes; ++p) {
                if (!L.row_bytes[p]) continue;
                const size_t off = (size_t)sl * L.row_bytes[p];
                for (size_t b = 0; b < L.row_bytes[p]; ++b) {
                    if (fresh.planes[oi][p][off + b] != ref.planes[oi][p][off + b]) exact = false;
                }
            }
        }
    }
    check(exact, "t12 4-plane INT8 DFlash + target KV restore is byte-identical to cold prefill");

    // Cross-identity refusal: non-DFlash entry must refuse restore into DFlash identity.
    const auto base_id = make_identity(0);
    Gemma4PrefixCache base_cache(base_id, 1ull << 30);
    FakeKv base_dev(base_id);
    forward(base_dev, p1, 0, 2600);
    base_cache.capture(base_dev, p1);
    check(!Gemma4PrefixCache::why_not_restorable(*base_cache.entries()[0], id, 2600).empty(),
          "t12 non-DFlash entry refused on DFlash identity");
}

void t13_large_max_batch_ring_capture_cap() {
    const auto id = make_identity(0, 1024); // ring_cap = 1024 + 1024 + 64 = 2112
    Gemma4PrefixCache cache(id, 1ull << 30);
    const int L = 3000;
    const auto base = make_tokens(L, 123);
    FakeKv dev(id);
    forward(dev, base, 0, L);
    check(cache.capture(dev, base), "t13 captures with max_batch=1024 ring_cap=2112");
    const size_t expect_ring_rows = (size_t)kWindow + 192;
    const size_t expect_bytes = 3 * expect_ring_rows * (2 * 2 * 8 * 2) + 2 * (size_t)L * (2 * 1 * 16 * 2);
    check(cache.stats().d2h_bytes == expect_bytes,
          "t13 sliding ring D2H capped at window+192 rows (not full 2112-row ring_cap)");
    bool eq = false, bad = false;
    const int got = cold_vs_cached(cache, concat(base, make_tokens(64, 124)), eq, bad);
    check(got == L && eq && !bad, "t13 capped ring restore + 64 continuation is byte-identical");
    // Partial match 128 tokens before end stays restorable inside the 192-row slack.
    auto p_short = base;
    p_short[L - 128] ^= 1;
    auto [e_ok, len_ok] = cache.find_best(p_short);
    check(e_ok && len_ok == L - 128, "t13 partial match at L-128 stays restorable within window+192 slack");
    // Partial match 220 tokens before end exceeds the 192-row slack and must be refused cleanly.
    auto p_far = base;
    p_far[L - 220] ^= 1;
    auto [e_no, len_no] = cache.find_best(p_far);
    check(!e_no || len_no == 0, "t13 partial match below lo+window is refused cleanly");
}

void t14_capture_dma_failure_safety() {
    const auto id = make_identity(0);
    const auto toks = make_tokens(2048, 310);

    {
        Gemma4PrefixCache cache(id, 1ull << 30);
        FakeKv dev(id);
        forward(dev, toks, 0, (int)toks.size());
        dev.throw_on_second_read = true;
        bool saw_read_error = false;
        try {
            (void)cache.capture(dev, toks);
        } catch (const std::runtime_error& e) {
            saw_read_error = std::string(e.what()) == "injected gemma read failure";
        }
        check(saw_read_error, "t14 original Gemma read exception escapes capture");
        check(dev.flushes == 1, "t14 Gemma capture drains once after an enqueue failure");
        check(dev.retained_dst != nullptr && dev.retained_marker == 0xA5u,
              "t14 Gemma recovery flush completes the retained first read before host storage is released");
        check(cache.num_entries() == 0, "t14 Gemma failed capture is not published");
        dev.throw_on_second_read = false;
        dev.retained_dst = nullptr;
        dev.retained_marker = 0;
        check(cache.capture(dev, toks) && cache.num_entries() == 1, "t14 Gemma capture retry works after recovered enqueue failure");
    }

    {
        Gemma4PrefixCache cache(id, 1ull << 30);
        FakeKv dev(id);
        forward(dev, toks, 0, (int)toks.size());
        dev.flush_fail_once = true;
        bool saw_flush_error = false;
        try {
            (void)cache.capture(dev, toks);
        } catch (const std::runtime_error& e) {
            saw_flush_error = std::string(e.what()) == "injected gemma flush failure";
        }
        check(saw_flush_error && dev.flushes == 2 && cache.num_entries() == 0,
              "t14 Gemma transient first flush failure is retried, original error escapes, nothing publishes");
        check(cache.capture(dev, toks) && cache.num_entries() == 1, "t14 Gemma capture retry works after transient flush failure");
    }

    {
        Gemma4PrefixCache cache(id, 1ull << 30);
        FakeKv dev(id);
        forward(dev, toks, 0, (int)toks.size());
        check(cache.capture(dev, toks) && dev.flushes == 1, "t14 normal Gemma capture flushes exactly once");
    }
}

} // namespace

int main() {
    t1_exact_hit();
    t2_ring_wrap_ladder();
    t3_window_plus_one();
    t4_int8_shared_owner_dedupe();
    t5_bf16_shared_no_v();
    t6_identity_mismatch_refused();
    t7_partial_prefix();
    t8_negative_controls();
    t9_lru_budget_eviction();
    t10_capture_floor();
    t11_default_on_policy();
    t12_dflash_4plane_int8_owners();
    t13_large_max_batch_ring_capture_cap();
    t14_capture_dma_failure_safety();
    std::printf("%s: %d failure(s)\n", g_fail ? "FAILED" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
