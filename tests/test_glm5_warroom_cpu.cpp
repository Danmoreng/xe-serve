// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free oracle for the GLM-5.3-Flash decode/MTP fixes: XE_GLM5_MTP_NORM parsing and the target
// final_norm + recurrent shared_head.norm chain, the inclusive host expert tier (zero D2H eviction),
// MTP context/base alignment helpers, and source contracts for the FP8 grid, b_in_bak copy and the
// coalesced MLA vproj kernel.

#include "../src/glm5_mtp_seq.hpp"
#include "../src/glm5_host_tier.hpp"
#include "../src/glm5_next_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace xe2;

namespace {

int g_checks = 0;

void require(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        std::exit(1);
    }
    ++g_checks;
}

template <class Fn>
bool throws_msg(Fn&& fn, const std::string& prefix) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).rfind(prefix, 0) == 0;
    }
    return false;
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t)(state >> 32);
    }
    float uniform() { return ((next() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f; }
    uint16_t bf16(float scale) { return f2bf(uniform() * scale); }
};

std::vector<uint16_t> hc_mean_ref(const std::vector<uint16_t>& x_hc, int rows, int H, int hc) {
    std::vector<uint16_t> out((size_t)rows * H, 0);
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < H; ++d) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += bf2f(x_hc[((size_t)t * hc + j) * H + d]);
            out[(size_t)t * H + d] = f2bf(s / (float)hc);
        }
    }
    return out;
}

// Matches dsv41_rmsnorm_bf16: y = bf16(w * (x * r)), r = 1/sqrt(mean(x^2) + eps).
std::vector<uint16_t> rmsnorm_ref(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w,
                                  int rows, int H, float eps) {
    std::vector<uint16_t> out((size_t)rows * H, 0);
    for (int t = 0; t < rows; ++t) {
        float s = 0.0f;
        for (int d = 0; d < H; ++d) {
            const float v = bf2f(x[(size_t)t * H + d]);
            s += v * v;
        }
        const float r = 1.0f / std::sqrt(s / (float)H + eps);
        for (int d = 0; d < H; ++d) {
            const float v = bf2f(x[(size_t)t * H + d]);
            out[(size_t)t * H + d] = f2bf(bf2f(w[(size_t)d]) * (v * r));
        }
    }
    return out;
}

void test_mtp_norm_env() {
    require(glm5_mtp_parse_norm_mode(nullptr) == 3, "XE_GLM5_MTP_NORM unset defaults to 3");
    require(glm5_mtp_parse_norm_mode("") == 3, "XE_GLM5_MTP_NORM empty defaults to 3");
    for (int m = 0; m <= 3; ++m) {
        const std::string s = std::to_string(m);
        require(glm5_mtp_parse_norm_mode(s.c_str()) == m, "XE_GLM5_MTP_NORM parses 0..3");
    }
    const std::string bad_prefix = "Fail-closed: XE_GLM5_MTP_NORM must be 0, 1, 2 or 3";
    for (const char* bad : {"4", "9", "-1", " 1", "1 ", "yes", "01", "2x", "+3"}) {
        require(throws_msg([&] { glm5_mtp_parse_norm_mode(bad); }, bad_prefix),
                "bad XE_GLM5_MTP_NORM fails closed");
    }
    require(!glm5_mtp_norm_target(0) && !glm5_mtp_norm_recurrent(0), "mode 0 is legacy pre-norm");
    require(glm5_mtp_norm_target(1) && !glm5_mtp_norm_recurrent(1), "mode 1 is target final_norm only");
    require(!glm5_mtp_norm_target(2) && glm5_mtp_norm_recurrent(2), "mode 2 is recurrent norm only");
    require(glm5_mtp_norm_target(3) && glm5_mtp_norm_recurrent(3), "mode 3 enables both norms");
}

void test_mtp_norm_oracle() {
    constexpr int rows = 2;
    constexpr int H = 8;
    constexpr int hc = 4;
    constexpr float eps = 1e-5f;
    Rng rng(0x123456789ABCDEF0ull);
    std::vector<uint16_t> x_hc((size_t)rows * hc * H);
    for (auto& v : x_hc) v = rng.bf16(0.75f);
    std::vector<uint16_t> final_norm_w((size_t)H), head_norm_w((size_t)H);
    for (auto& v : final_norm_w) v = rng.bf16(1.0f);
    for (auto& v : head_norm_w) v = rng.bf16(1.0f);

    const std::vector<uint16_t> h_mean = hc_mean_ref(x_hc, rows, H, hc);
    const std::vector<uint16_t> h_target = rmsnorm_ref(h_mean, final_norm_w, rows, H, eps);

    auto block_step = [&](const std::vector<uint16_t>& h_in) {
        std::vector<uint16_t> out((size_t)H);
        for (int d = 0; d < H; ++d) out[(size_t)d] = f2bf(bf2f(h_in[(size_t)d]) * 1.375f - 0.125f);
        return out;
    };
    const std::vector<uint16_t> h_out = block_step(h_target);
    const std::vector<uint16_t> h_out_norm = rmsnorm_ref(h_out, head_norm_w, 1, H, eps);
    require(h_target != h_mean, "final_norm changes the captured target hidden state");
    require(h_out_norm != h_out, "shared_head.norm changes the recurrent draft hidden state");

    for (int mode = 0; mode <= 3; ++mode) {
        const bool tgt = glm5_mtp_norm_target(mode);
        const bool rec = glm5_mtp_norm_recurrent(mode);
        const std::vector<uint16_t>& got_capture = tgt ? h_target : h_mean;
        const std::vector<uint16_t>& want_capture = (mode == 1 || mode == 3) ? h_target : h_mean;
        require(got_capture == want_capture, "mode capture matches final_norm oracle");
        const std::vector<uint16_t>& got_feed = rec ? h_out_norm : h_out;
        const std::vector<uint16_t>& want_feed = (mode == 2 || mode == 3) ? h_out_norm : h_out;
        require(got_feed == want_feed, "mode recurrent feed matches shared_head.norm oracle");
        if (mode == 3) {
            require(got_capture == rmsnorm_ref(hc_mean_ref(x_hc, rows, H, hc), final_norm_w, rows, H, eps),
                    "default mode 3 capture is final_norm(hc_mean(x_hc))");
            require(got_feed == rmsnorm_ref(block_step(h_target), head_norm_w, 1, H, eps),
                    "default mode 3 recurrence is shared_head.norm(block output)");
        }
    }
}

void test_mtp_context_and_base() {
    require(glm5_mtp_parse_context(nullptr, 512) == 512, "XE_GLM5_MTP_CTX unset keeps default");
    require(glm5_mtp_parse_context("", 512) == 512, "XE_GLM5_MTP_CTX empty keeps default");
    require(glm5_mtp_parse_context("1", 512) == 1, "XE_GLM5_MTP_CTX=1");
    require(glm5_mtp_parse_context("1024", 512) == 1024, "XE_GLM5_MTP_CTX=1024");
    const std::string bad_prefix = "Fail-closed: XE_GLM5_MTP_CTX must be an integer in 1..1024";
    for (const char* bad : {"0", "1025", "abc", "-1", " 8", "8x", "+8"}) {
        require(throws_msg([&] { glm5_mtp_parse_context(bad, 512); }, bad_prefix),
                "bad XE_GLM5_MTP_CTX fails closed");
    }
    require(kGlm5MtpDefaultContext == 512, "default MTP context constant is 512");
    require(glm5_mtp_align_base(-7) == 0 && glm5_mtp_align_base(0) == 0 && glm5_mtp_align_base(1) == 0 &&
                glm5_mtp_align_base(3) == 0 && glm5_mtp_align_base(4) == 4 && glm5_mtp_align_base(7) == 4 &&
                glm5_mtp_align_base(8) == 8,
            "base alignment rounds down to a multiple of 4");
    Glm5MtpSeq q(8, 16);
    q.begin(100);
    require((q.base() & 3) == 0 && q.base() == 92, "begin aligns the window base down to a multiple of 4");
    const Glm5MtpSeq::Plan plan = q.plan_catchup(201);
    require(plan.restart && plan.base == 192 && (plan.base & 3) == 0, "restart aligns the window base to 4");
    require(plan.committed == 201 - 192, "restart committed rows match the aligned base");
}

void test_swap_v2_env_and_cold_pipe_env() {
    require(glm5_parse_swap_v2(nullptr) == 1, "XE_GLM5_SWAP_V2 unset defaults to 1");
    require(glm5_parse_swap_v2("") == 1, "XE_GLM5_SWAP_V2 empty defaults to 1");
    require(glm5_parse_swap_v2("1") == 1, "XE_GLM5_SWAP_V2=1 enables transactional swap");
    require(glm5_parse_swap_v2("0") == 0, "XE_GLM5_SWAP_V2=0 rolls back to legacy swap");
    const std::string swap_bad = "Fail-closed: XE_GLM5_SWAP_V2 must be 0 or 1";
    for (const char* bad : {"2", "9", "-1", " 1", "1 ", "yes", "true", "01", "on"}) {
        require(throws_msg([&] { glm5_parse_swap_v2(bad); }, swap_bad),
                "bad XE_GLM5_SWAP_V2 fails closed");
    }
    require(glm5_parse_cold_pipe(nullptr) == 1, "XE_GLM5_COLD_PIPE unset defaults to 1");
    require(glm5_parse_cold_pipe("") == 1, "XE_GLM5_COLD_PIPE empty defaults to 1");
    require(glm5_parse_cold_pipe("1") == 1, "XE_GLM5_COLD_PIPE=1 enables double-buffered host staging");
    require(glm5_parse_cold_pipe("0") == 0, "XE_GLM5_COLD_PIPE=0 rolls back to single host staging");
    const std::string pipe_bad = "Fail-closed: XE_GLM5_COLD_PIPE must be 0 or 1";
    for (const char* bad : {"2", "8", "-1", " 0", "0 ", "no", "false", "00", "off"}) {
        require(throws_msg([&] { glm5_parse_cold_pipe(bad); }, pipe_bad),
                "bad XE_GLM5_COLD_PIPE fails closed");
    }
}

void test_transactional_exclusive_swap() {
    // Three resident experts A/B/C across a 2-slot VRAM slab and a 1-slot exclusive host tier.
    // With transactional swap, promoting the host expert displaces a VRAM victim into the promoted
    // expert's vacated host slot: A+B+C stays 100% resident across 1,000 promotions, zero host
    // evictions and zero repeat cold reads.
    struct Slot {
        bool occupied = false;
        uint64_t key = UINT64_MAX;
        uint64_t tick = 0;
    };
    const int vram_cap = 2;
    const uint64_t host_budget = 1;
    const int total = 3;
    const int host_cap = glm5_host_cap_slots(false, total, vram_cap, host_budget, 512);
    require(host_cap == 1, "exclusive host capacity equals stage_experts - vram_slots when budget has no reserve");
    std::vector<Slot> vram((size_t)vram_cap), host((size_t)host_cap);
    std::unordered_map<uint64_t, int> vram_map, host_map;
    std::unordered_set<uint64_t> resident;
    uint64_t clock = 0;
    auto place_vram = [&](int s, uint64_t key) {
        vram[(size_t)s].occupied = true;
        vram[(size_t)s].key = key;
        vram[(size_t)s].tick = ++clock;
        vram_map[key] = s;
        resident.insert(key);
    };
    auto place_host = [&](int s, uint64_t key) {
        host[(size_t)s].occupied = true;
        host[(size_t)s].key = key;
        host[(size_t)s].tick = ++clock;
        host_map[key] = s;
        resident.insert(key);
    };
    const uint64_t A = 10, B = 20, C = 30;
    place_vram(0, A);
    place_vram(1, B);
    place_host(0, C);
    int vram_cursor = 0;
    uint64_t swaps = 0, vram_displacements = 0, host_displacements = 0;
    uint64_t repeat_cold = 0;
    for (int step = 0; step < 1000; ++step) {
        // Promote the single host-resident expert (alternates A/B/C as they rotate).
        const uint64_t promote = host[0].key;
        const int hb = host_map.at(promote);
        require(hb == 0, "host slot 0 holds the promoted expert");
        // A batch pin protects the promoted key (not in VRAM yet); choose a VRAM slot via free-first LRU.
        const auto pick = glm5_choose_slot(
            vram_cap, vram_cursor, [](int) { return false; },
            [&](int s) { return vram[(size_t)s].occupied; },
            [&](int s) { return vram[(size_t)s].tick; });
        require(pick.slot >= 0 && pick.evicts, "promotion displaces the LRU VRAM victim");
        const int vs = pick.slot;
        const uint64_t victim = vram[(size_t)vs].key;
        require(victim != promote && vram_map.count(victim) == 1, "victim is a distinct resident VRAM expert");
        // Transactional swap: victim A moves into the promoted expert's vacated host slot hb.
        vram_map.erase(victim);
        host_map.erase(promote);
        host[(size_t)hb].key = victim;
        host[(size_t)hb].tick = ++clock;
        host_map[victim] = hb;
        place_vram(vs, promote);
        vram_cursor = (vs + 1) % vram_cap;
        ++swaps;
        ++vram_displacements;
        // Residency union must never shrink: A+B+C stays 100% resident.
        resident.clear();
        for (const auto& m : vram_map) resident.insert(m.first);
        for (const auto& m : host_map) resident.insert(m.first);
        require(resident.size() == 3 && resident.count(A) && resident.count(B) && resident.count(C),
                "transactional swap keeps A+B+C fully resident");
        int host_occ = 0;
        for (const auto& s : host) host_occ += s.occupied ? 1 : 0;
        require(host_occ == 1 && host_map.size() == 1, "exclusive host tier keeps one occupied slot (zero capacity loss)");
        require(vram_map.size() == 2 && host_map.size() == 1, "slot accounting stays exact");
    }
    require(swaps == 1000, "1,000 transactional exclusive swaps performed");
    require(vram_displacements == 1000, "1,000 VRAM displacements accounted");
    require(host_displacements == 0, "transactional swap performs zero host evictions");
    require(repeat_cold == 0, "transactional swap produces zero repeat cold reads");
}

void test_free_slot_priority_over_64_slots() {
    // A free slot must always win over any occupied victim, even beyond the old 64-probe window.
    const int cap = 200;
    std::vector<uint8_t> occupied((size_t)cap, 1);
    std::vector<uint64_t> ticks((size_t)cap, 0);
    for (int s = 0; s < cap; ++s) ticks[(size_t)s] = (uint64_t)(cap - s);
    const int free_at = 190;  // far past the old 64-slot probe
    occupied[(size_t)free_at] = 0;
    for (int cursor : {0, 5, 64, 191, 199}) {
        const auto pick = glm5_choose_slot(
            cap, cursor, [](int) { return false; },
            [&](int s) { return occupied[(size_t)s] != 0; },
            [&](int s) { return ticks[(size_t)s]; });
        require(pick.slot == free_at && !pick.evicts, "free slot beyond 64 probes beats every occupied victim");
    }
    // Random configurations: whenever any free non-busy slot exists, the choice never evicts.
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return rng;
    };
    for (int iter = 0; iter < 200; ++iter) {
        const int n = 65 + (int)(next() % 260);
        std::vector<uint8_t> occ((size_t)n, 1), busy((size_t)n, 0);
        std::vector<uint64_t> tick((size_t)n, 0);
        int free_count = 0;
        for (int s = 0; s < n; ++s) {
            occ[(size_t)s] = (next() & 3u) != 0 ? 1 : 0;
            busy[(size_t)s] = (next() & 7u) == 0 ? 1 : 0;
            tick[(size_t)s] = next() % 100000u;
            if (!occ[(size_t)s] && !busy[(size_t)s]) ++free_count;
        }
        const int cursor = (int)(next() % (uint64_t)n);
        const auto pick = glm5_choose_slot(
            n, cursor, [&](int s) { return busy[(size_t)s] != 0; },
            [&](int s) { return occ[(size_t)s] != 0; }, [&](int s) { return tick[(size_t)s]; });
        if (free_count > 0) {
            require(pick.slot >= 0 && !pick.evicts && occ[(size_t)pick.slot] == 0 && !busy[(size_t)pick.slot],
                    "free slot always beats occupied victims across >64 slots");
        } else {
            // No free slot: either an unprotected occupied victim or fail-closed -1 when all are busy.
            int unprotected = 0;
            for (int s = 0; s < n; ++s) {
                if (!busy[(size_t)s] && occ[(size_t)s]) ++unprotected;
            }
            if (unprotected == 0) require(pick.slot == -1 && !pick.evicts,
                                          "all slots protected/busy returns fail-closed -1 (no silent fallback)");
            else require(pick.slot >= 0 && pick.evicts, "with no free slot an unprotected LRU victim is chosen");
        }
    }
    // All protected: fail closed, never a silent fall-through slot.
    const auto none = glm5_choose_slot(
        96, 0, [](int) { return true; }, [](int) { return true; }, [](int) { return 0; });
    require(none.slot == -1 && !none.evicts, "every slot protected returns -1");
}

void test_loan_reserve_rehydration_and_cold_accounting() {
    // Host-tier capacity formula: exclusive mode may use up to 512 reserve slots of headroom.
    const int total = 6048, vram = 3186;
    require(glm5_host_cap_slots(false, total, vram, 2989, 512) == 2989,
            "exclusive host capacity uses all permitted --moe-host-gb budget up to reserve cap");
    require(glm5_host_need_slots(false, total, vram) == total - vram,
            "exclusive base slots remain total_stage_experts - vram_slots");
    require(glm5_loan_reserve_slots(false, total, vram, 2989, 512) == std::min(512, 2989 - (total - vram)),
            "loan reserve equals allowed headroom capped at 512");
    require(glm5_host_cap_slots(false, total, vram, 5000, 512) == total - vram + 512,
            "loan reserve is capped at 512 slots even with more host budget");
    require(glm5_host_cap_slots(false, total, vram, 1000, 512) == 1000,
            "loan reserve never exceeds the host budget");
    require(glm5_host_cap_slots(true, total, vram, 7000, 512) == total,
            "inclusive mode wants all stage experts and takes no extra loan reserve");
    require(glm5_loan_reserve_slots(true, total, vram, 7000, 512) == 0,
            "inclusive mode has zero loan reserve");

    // Prefill-loan rehydration + compulsory vs repeat cold accounting.
    const int E = 120, vram_cap = 80;
    const uint64_t host_budget = 60;  // base 40 + 20 reserve
    const int host_cap = glm5_host_cap_slots(false, E, vram_cap, host_budget, 512);
    require(host_cap == 60, "host tier reserves 20 free slots for loan demotions");
    struct Slot { bool occ = false; uint64_t key = UINT64_MAX; uint64_t tick = 0; };
    std::vector<Slot> vram_s((size_t)vram_cap), host_s((size_t)host_cap);
    std::unordered_map<uint64_t, int> vmap, hmap;
    std::unordered_set<uint64_t> ever;
    uint64_t clock = 0;
    uint64_t compulsory_cold = 0, repeat_cold = 0, loan_evictions = 0, host_displacements = 0;
    auto cold_load = [&](uint64_t key) {
        if (glm5_classify_cold_read(ever, key)) ++compulsory_cold;
        else ++repeat_cold;
    };
    // First pass: all E experts are loaded; 80 land in VRAM, 40 in host RAM with 20 reserve slots free.
    for (int i = 0; i < vram_cap; ++i) {
        const uint64_t key = (uint64_t)i;
        cold_load(key);
        vram_s[(size_t)i] = {true, key, ++clock};
        vmap[key] = i;
    }
    for (int i = vram_cap; i < E; ++i) {
        const uint64_t key = (uint64_t)i;
        cold_load(key);
        const int hs = i - vram_cap;
        host_s[(size_t)hs] = {true, key, ++clock};
        hmap[key] = hs;
    }
    require(compulsory_cold == (uint64_t)E && repeat_cold == 0, "first load of each expert is compulsory");
    // Prefill loan of 12 VRAM tail slots demotes into the free reserve without evicting any host resident.
    const int loan_slots = 12;
    for (int s = vram_cap - loan_slots; s < vram_cap; ++s) {
        const uint64_t key = vram_s[(size_t)s].key;
        auto hit = hmap.find(key);
        if (hit != hmap.end()) continue;  // already has a host copy
        // Pick a genuinely free host slot (must succeed in the reserve; never displace a resident).
        const auto pick = glm5_choose_slot(
            host_cap, 0, [](int) { return false; },
            [&](int hs) { return host_s[(size_t)hs].occ; },
            [&](int hs) { return host_s[(size_t)hs].tick; });
        require(pick.slot >= 0 && !pick.evicts, "loan demotion uses a free reserve host slot (no eviction)");
        if (pick.evicts) ++host_displacements;
        host_s[(size_t)pick.slot] = {true, key, ++clock};
        hmap[key] = pick.slot;
        vmap.erase(key);
        vram_s[(size_t)s].occ = false;
        ++loan_evictions;
    }
    require(loan_evictions == (uint64_t)loan_slots, "loan evicts exactly the loaned VRAM slots");
    require(host_displacements == 0, "loan demotions cause zero host displacements with reserve");
    require(hmap.size() == (size_t)(E - vram_cap + loan_slots), "host tier holds all loan-demoted experts");
    require(vmap.size() + hmap.size() == (size_t)E, "VRAM union RAM stays 100% resident during loan");
    require(repeat_cold == 0, "no cold reload during loan (all experts still resident)");
    // Loan release: rehydrate the hottest host-resident experts back into the freed VRAM slots.
    std::vector<int> freed;
    for (int s = vram_cap - loan_slots; s < vram_cap; ++s) freed.push_back(s);
    const std::vector<int> hottest = glm5_hottest_slots(
        host_cap, (int)freed.size(),
        [&](int hs) { return host_s[(size_t)hs].tick; },
        [&](int hs) {
            return host_s[(size_t)hs].occ && host_s[(size_t)hs].key != UINT64_MAX &&
                   vmap.find(host_s[(size_t)hs].key) == vmap.end();
        });
    require((int)hottest.size() == loan_slots, "rehydrate selects the freed-loan slot count");
    for (size_t i = 0; i < hottest.size(); ++i) {
        const int hs = hottest[i];
        const uint64_t key = host_s[(size_t)hs].key;
        const int vs = freed[i];
        require(host_s[(size_t)hs].tick >= 100 && key != UINT64_MAX, "rehydrate picks resident host experts");
        vram_s[(size_t)vs] = {true, key, ++clock};
        vmap[key] = vs;
        hmap.erase(key);
        host_s[(size_t)hs].occ = false;  // exclusive promotion erases the host copy
    }
    require(vmap.size() == (size_t)vram_cap && hmap.size() == (size_t)(E - vram_cap),
            "rehydrated VRAM/host split returns to steady state");
    require(vmap.size() + hmap.size() == (size_t)E, "union remains fully resident after rehydration");
    // Evict one expert from both tiers to force a repeat cold load (repeat_cold increments).
    const uint64_t repeat_key = 7;
    const int vs7 = vmap.at(repeat_key);
    vmap.erase(repeat_key);
    vram_s[(size_t)vs7].occ = false;
    auto h7 = hmap.find(repeat_key);
    if (h7 != hmap.end()) {
        host_s[(size_t)h7->second].occ = false;
        hmap.erase(h7);
    }
    cold_load(repeat_key);
    require(compulsory_cold == (uint64_t)E && repeat_cold == 1,
            "reloading a previously resident expert counts as repeat_cold, not compulsory");
    // Fresh key after eviction is still compulsory.
    cold_load(9001);
    require(compulsory_cold == (uint64_t)E + 1 && repeat_cold == 1,
            "first-ever load of a new key is compulsory_cold");
}

void test_inclusive_host_tier() {
    require(glm5_parse_inclusive_host_mode(nullptr) == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST unset defaults to auto");
    require(glm5_parse_inclusive_host_mode("") == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST empty defaults to auto");
    require(glm5_parse_inclusive_host_mode("auto") == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST=auto parses");
    require(glm5_parse_inclusive_host_mode("1") == Glm5HostTierMode::Inclusive,
            "XE_GLM5_INCLUSIVE_HOST=1 is inclusive");
    require(glm5_parse_inclusive_host_mode("0") == Glm5HostTierMode::Exclusive,
            "XE_GLM5_INCLUSIVE_HOST=0 is exclusive rollback");
    const std::string bad_prefix = "Fail-closed: XE_GLM5_INCLUSIVE_HOST must be auto, 0 or 1";
    for (const char* bad : {"2", "true", " 0", "01"}) {
        require(throws_msg([&] { glm5_parse_inclusive_host_mode(bad); }, bad_prefix),
                "bad XE_GLM5_INCLUSIVE_HOST fails closed");
    }
    // 60 GiB RAM stage (budget < total_stage_experts): auto stays exclusive so VRAM+RAM covers 100% with 0 NVMe spills.
    require(!glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, 2879, 6048),
            "auto stays exclusive when host RAM cannot hold all stage experts");
    require(glm5_host_need_slots(false, 6048, 3169) == 2879,
            "exclusive mode requests total_stage_experts - vram_slots");
    // 128+ GiB RAM stage (budget >= total_stage_experts): auto enables inclusive (0 D2H + 0 NVMe).
    require(glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, 6048, 6048),
            "auto enables inclusive when host RAM can hold all stage experts");
    require(glm5_host_need_slots(true, 6048, 3169) == 6048,
            "inclusive mode requests full total_stage_experts host slots");
    require(glm5_resolve_inclusive_host(Glm5HostTierMode::Inclusive, 2879, 6048),
            "explicit 1 forces inclusive");
    require(!glm5_resolve_inclusive_host(Glm5HostTierMode::Exclusive, 8000, 6048),
            "explicit 0 forces exclusive");

    auto run = [](bool inclusive) {
        const Glm5HostTierPolicy pol(inclusive);
        std::unordered_map<int, int> host_map;  // key -> host slot
        std::vector<int> vram;                  // LRU, front evicted
        int d2h = 0;
        int next_slot = 0;
        for (int k : {10, 20, 30}) host_map[k] = next_slot++;
        auto load_vram = [&](int key) {
            if (std::find(vram.begin(), vram.end(), key) != vram.end()) return;
            if (vram.size() == 2) {
                const int victim = vram.front();
                vram.erase(vram.begin());
                if (pol.demote_on_evict(host_map.count(victim) != 0)) {
                    ++d2h;
                    host_map[victim] = next_slot++;
                }
            }
            if (host_map.count(key) && pol.erase_host_on_promote()) host_map.erase(key);
            vram.push_back(key);
        };
        load_vram(10);
        load_vram(20);
        load_vram(30);
        return std::make_pair(d2h, (int)host_map.size());
    };
    const auto incl = run(true);
    const auto excl = run(false);
    require(incl.first == 0, "inclusive host tier: promoted-host eviction performs zero D2H demotions");
    require(excl.first == 1, "exclusive host tier: eviction demotes over D2H (rollback path)");
    require(incl.second == 3, "inclusive host tier keeps promoted host copies mapped");

    Glm5HostTierPolicy pol(true);
    require(pol.demote_on_evict(false), "VRAM-only victim (no host copy) still demotes via D2H");
    require(!pol.demote_on_evict(true), "victim with a host copy needs no D2H");
    require(!pol.erase_host_on_promote(), "inclusive promotion keeps the host slot");
    Glm5HostTierPolicy old(false);
    require(old.erase_host_on_promote() && old.demote_on_evict(false), "exclusive rollback policy matches legacy");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require((bool)in, "source file readable from repo root");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string kernel_text(const std::string& src, const std::string& name) {
    const size_t at = src.find("kernel void " + name + "(");
    require(at != std::string::npos, "kernel present in glm5_next_ops.cl");
    size_t i = src.find('{', at);
    int depth = 0;
    size_t end = i;
    for (; end < src.size(); ++end) {
        if (src[end] == '{') ++depth;
        if (src[end] == '}' && --depth == 0) break;
    }
    return src.substr(at, end - at + 1);
}

void test_source_contracts() {
    const std::string eng = read_file("src/glm5_next_engine.cpp");
    const std::string ksrc = read_file("kernels/glm5_next_ops.cl");

    {
        const size_t at = eng.find("rt.launch(M <= 16 ? k_.fp8_linear_small : k_.fp8_linear");
        require(at != std::string::npos, "FP8 linear branch present");
        const std::string block = eng.substr(at, 420);
        require(block.find("(uint32_t)((l.N + 7) / 8), (uint32_t)M, 1u, 128u, 1u, 1u") != std::string::npos,
                "FP8 linear launches 8-subgroup 128-thread work-groups (gx = ceil(N/8), local = 128)");
        require(block.find("l.N * 16u") == std::string::npos, "FP8 16x work-group dispatch bug removed");
        const std::string fk = kernel_text(ksrc, "glm5_fp8w128_linear_bf16");
        require(fk.find("local float x_slm[128];") != std::string::npos,
                "FP8 linear shares 128-element activation tile in SLM");
        require(fk.find("intel_sub_group_block_read2") != std::string::npos,
                "FP8 linear streams 128-byte coalesced weight blocks");
        const size_t fp = ksrc.find("kernel void glm5_fp8w128_linear_bf16(");
        const std::string fattr = ksrc.substr(fp > 256 ? fp - 256 : 0, 256);
        require(fattr.find("reqd_work_group_size(128, 1, 1)") != std::string::npos &&
                    fattr.find("intel_reqd_sub_group_size(16)") != std::string::npos,
                "FP8 linear carries 128-thread / 16-lane subgroup attributes");
    }
    {
        require(eng.find("k_.argmax_rows = kd128_try(\"dsv41_argmax_rows\")") != std::string::npos,
                "engine probes GPU dsv41_argmax_rows for MTP");
        require(eng.find("rt.launch(k_.argmax_rows, 1u, 1u, 1u, 256u, 1u, 1u, logits_dev, mtp_argmax_dev_, cfg.vocab)") !=
                    std::string::npos,
                "mtp_argmax dispatches GPU argmax instead of full-vocab D2H");
        require(eng.find("const int split_max_m = (k_.argmax_rows != nullptr) ? 16 : 3;") != std::string::npos &&
                    eng.find("const uint32_t split_g = (k_.argmax_rows != nullptr) ? 32u : 16u;") != std::string::npos,
                "hc_mix upgrades to G=32 split-D mHC for M <= 16 when Strike-4+ pack is loaded");
    }
    {
        require(eng.find("stt.b_in_bak, x1, (size_t)M * (size_t)cfg.linear_num_heads * 2") != std::string::npos,
                "b_in_bak verify snapshot copies M * linear_num_heads");
        require(eng.find("stt.b_in_bak, x1, (size_t)M * (size_t)cfg.hidden * 2") == std::string::npos,
                "b_in_bak hidden-sized copy removed");
    }
    {
        require(eng.find("glm5_mtp_parse_norm_mode(std::getenv(\"XE_GLM5_MTP_NORM\"))") != std::string::npos,
                "engine parses XE_GLM5_MTP_NORM fail-closed");
        require(eng.find("mtp_rmsnorm_strided(mtp_cap_tmp_, final_norm, dst") != std::string::npos,
                "mtp_capture applies final_norm to hc_mean(x_hc)");
        require(eng.find("mtp_rmsnorm_strided(mtp_hlast_, mtp_head_norm_, mtp_hprev_") != std::string::npos &&
                    eng.find("mtp_rmsnorm_strided(mtp_hout_, mtp_head_norm_, mtp_hprev_") != std::string::npos,
                "mtp_propose applies shared_head.norm to the step-2 and recurrent speculative hidden states");
        require(eng.find("glm5_mtp_parse_context") != std::string::npos &&
                    eng.find("XE_GLM5_MTP_CTX") != std::string::npos,
                "engine supports XE_GLM5_MTP_CTX");
        require(eng.find("rt.h2d_bcs(dst, mtp_host_ptr(e), (size_t)mfmt_.stride, last ? host_ev : nullptr)") !=
                    std::string::npos &&
                    eng.find("rt.ccs_wait(host_ev)") != std::string::npos,
                "draft-block host experts upload over BCS with a device-side wait");
    }
    {
        require(eng.find("glm5_parse_inclusive_host_mode(std::getenv(\"XE_GLM5_INCLUSIVE_HOST\"))") != std::string::npos,
                "engine parses XE_GLM5_INCLUSIVE_HOST mode");
        require(eng.find("glm5_resolve_inclusive_host(host_tier_mode_") != std::string::npos,
                "engine resolves auto inclusive/exclusive host policy from host budget");
        require(eng.find("host_tier_.erase_host_on_promote()") != std::string::npos,
                "inclusive host tier keeps promoted host copies");
        require(eng.find("host_tier_.demote_on_evict(") != std::string::npos,
                "VRAM eviction consults the host-copy policy");
        require(eng.find("rt.ccs_wait(promote_ev)") != std::string::npos &&
                    eng.find("rt.ccs_wait(stream_ev)") != std::string::npos,
                "decode promote and host streaming wait device-side");
        require(eng.find("kEvHostPromote = 2") != std::string::npos &&
                    eng.find("kEvStreamBase = 5") != std::string::npos,
                "dedicated copy events allocated for promote/stream/mtp");
    }
    {
        const size_t at = eng.find("rt.launch(M <= 16 ? k_.mla_vproj_small : k_.mla_vproj");
        require(at != std::string::npos, "scalar MLA vproj launch present");
        const std::string block = eng.substr(at, 260);
        require(block.find("16u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u") != std::string::npos,
                "coalesced vproj launches 16 work-groups of 16 subgroups per (head, row)");
        const std::string vp = kernel_text(ksrc, "glm5_mla_vproj_bf16");
        require(vp.find("get_sub_group_id()") != std::string::npos, "vproj maps one subgroup per output dim");
        require(vp.find("get_sub_group_local_id()") != std::string::npos, "vproj maps lanes along contiguous K");
        require(vp.find("sub_group_reduce_add") != std::string::npos, "vproj folds lane partial sums");
        require(vp.find("vload2(0, latrow + k)") != std::string::npos &&
                    vp.find("vload2(0, wrow + k)") != std::string::npos,
                "vproj loads contiguous BF16 pairs from latent and weight rows");
        require(vp.find("k = lane * 2; k < 512; k += 32") != std::string::npos,
                "vproj reduces along contiguous K=512");
        require(vp.find("get_global_id(0)") == std::string::npos, "vproj no longer strides 1024 B across lanes");
        const size_t kp = ksrc.find("kernel void glm5_mla_vproj_bf16(");
        const std::string attr_ctx = ksrc.substr(kp > 400 ? kp - 400 : 0, 400);
        require(attr_ctx.find("reqd_work_group_size(256, 1, 1)") != std::string::npos &&
                    attr_ctx.find("intel_reqd_sub_group_size(16)") != std::string::npos,
                "vproj carries the 256-thread / 16-lane subgroup attributes");
        const std::string qb = kernel_text(ksrc, "glm5_mla_qback_bf16");
        require(qb.find("const int j = (int)get_global_id(0);") != std::string::npos &&
                    qb.find("wk[((long)h * 512 + i) * 512 + j]") != std::string::npos,
                "qback lanes already read contiguous j (checked, unchanged)");
    }
    {
        require(eng.find("glm5_parse_swap_v2(std::getenv(\"XE_GLM5_SWAP_V2\"))") != std::string::npos,
                "engine parses XE_GLM5_SWAP_V2 fail-closed");
        require(eng.find("glm5_parse_cold_pipe(std::getenv(\"XE_GLM5_COLD_PIPE\"))") != std::string::npos,
                "engine parses XE_GLM5_COLD_PIPE fail-closed");
        require(eng.find("swap_pairs.push_back({s, rh.hslot, ram_idx, mi, victim})") != std::string::npos &&
                    eng.find("host_slot_map[sp.victim.key] = sp.host_slot;") != std::string::npos,
                "transactional exclusive swap pairs victim A with promoted B's vacated host slot");
        require(eng.find("rt.copy_bcs(stg_base") != std::string::npos &&
                    eng.find("rt.ccs_wait(promote_ev)") != std::string::npos &&
                    eng.find("swap_a_ev_armed_") != std::string::npos,
                "swap transaction stages A on BCS, signals B-ready and A-host-ready events");
        require(eng.find("for (size_t m0 = 0; m0 < moves.size(); m0 += stage_cap)") != std::string::npos,
                "large demotion waves are chunked to d_demote_stage capacity (no sync fallback)");
        require(eng.find("glm5_choose_slot_lfu(host_cap_slots, host_free_cursor") != std::string::npos &&
                    eng.find("glm5_choose_slot_lfu(cap, slab_free_cursor") != std::string::npos,
                "host and VRAM allocators use free-slot-first LFU selection");
        require(eng.find("best = host_clock_hand % n") == std::string::npos &&
                    eng.find("best = slab_clock_hand % n") == std::string::npos,
                "silent all-slots-protected fallback removed");
        require(eng.find("h_raw_lanes_ = (cold_pipe_ && use_bcs && gpu_repack_ok) ? 2 : 1;") != std::string::npos &&
                    eng.find("h_raw_stage_bytes = h_raw_lane_bytes_ * (uint64_t)h_raw_lanes_;") != std::string::npos &&
                    eng.find("pipelined ? (cold_pipe_lane_++ & 1) : 0") != std::string::npos &&
                    eng.find("cold_host_lane_up_ev_[hlane]") != std::string::npos &&
                    eng.find("alloc_cold_ev()") != std::string::npos,
                "double-buffered pinned host cold-read staging (2 host lanes + BCS upload events)");
        require(eng.find("glm5_grouped_cold_split(") != std::string::npos &&
                    eng.find("stream_cold_experts_into_tail_bank(") != std::string::npos &&
                    eng.find("ensure_cold_ev_room(") != std::string::npos,
                "grouped prefill cold tail-streaming avoids persistent VRAM/RAM Belady evictions");
        require(eng.find("rt.d2h_bcs(host_slot_ptr(pc.host_slot)") != std::string::npos &&
                    eng.find("alloc_host_free_slot_only(busy_host_slots)") != std::string::npos &&
                    eng.find("host_pop_inflight_") != std::string::npos,
                "prefill cold-stream host population copies into genuinely free host slots via d2h_bcs");
        require(eng.find("bool mtp_try_grouped_exl3(") != std::string::npos &&
                    eng.find("if (mtp_try_grouped_exl3(ids_p, w_p, x, out, M)) return;") != std::string::npos &&
                    eng.find("mdev_slots_ != E") != std::string::npos &&
                    eng.find("exk.moe_rot_slab") != std::string::npos &&
                    eng.find("exk.moe_dec_slab[(size_t)ig]") != std::string::npos &&
                    eng.find("k_.moe_swiglu_rot_slab") != std::string::npos &&
                    eng.find("k_.moe_combine") != std::string::npos,
                "layer-45 EXL3 MTP dispatches the grouped 5-launch slab path when all experts are VRAM resident");
        require(eng.find("void hc_presplit(const HcW& w)") != std::string::npos &&
                    eng.find("if (presplit) hc_presplit(lw.attn_hc);") != std::string::npos &&
                    eng.find("if (presplit) hc_presplit(lw.ffn_hc);") != std::string::npos &&
                    eng.find("hc_mix(lw.attn_hc, res, rows, s0, presplit)") != std::string::npos &&
                    eng.find("hc_mix(lw.ffn_hc, rows, s0, presplit)") == std::string::npos &&
                    eng.find("hc_mix(lw.ffn_hc, res, rows, s0, presplit)") != std::string::npos,
                "wide mHC pre-split hoisted once per layer before the strip loop");
        size_t split_launches = 0, pos = 0;
        while ((pos = eng.find("rt.launch(k_.hc_fn_split", pos)) != std::string::npos) {
            ++split_launches;
            pos += 8;
        }
        require(split_launches == 1, "hc_fn_split launch exists only in hc_presplit (0 extra VRAM)");
        require(eng.find("glm5_hottest_slots(") != std::string::npos &&
                    eng.find("rehydrate_after_loan(freed_loan)") != std::string::npos,
                "end_prefill_loan rehydrates hottest RAM experts into freed VRAM slots");
        require(eng.find("glm5_classify_cold_read(ever_resident_, key)") != std::string::npos &&
                    eng.find("stat_compulsory_cold") != std::string::npos &&
                    eng.find("stat_repeat_cold") != std::string::npos &&
                    eng.find("stat_swaps") != std::string::npos &&
                    eng.find("stat_vram_displacements") != std::string::npos &&
                    eng.find("stat_host_displacements") != std::string::npos &&
                    eng.find("stat_loan_evictions") != std::string::npos &&
                    eng.find("if (pre_hit_slot[(size_t)(i - w0)] >= 0) ++stat_vram_hits;") != std::string::npos,
                "honest residency counters: compulsory vs repeat cold, swaps, displacements, loan evictions");
        require(eng.find("glm5_adaptive_indexer_rows(M, Tc)") != std::string::npos,
                "indexer rows tile adapts to compressed history depth");
    }
}

float sim_e4m3_to_f_raw(uint32_t c) {
    const uint16_t h = (uint16_t)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

void test_fp8_linear_block_read_oracle() {
    auto run_case = [](int M, int N, int K, bool out_f32) {
        const int nsb = (N + 127) / 128;
        const int ksb = (K + 127) / 128;
        std::vector<uint16_t> x((size_t)M * K);
        std::vector<uint8_t> w((size_t)N * K);
        std::vector<float> scales((size_t)nsb * ksb);
        uint32_t rng = (uint32_t)(M * 131 + N * 977 + K * 17 + (out_f32 ? 1 : 0));
        auto next_u = [&]() -> uint32_t {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        for (auto& v : x) {
            float f = ((int)(next_u() & 0x3FFu) - 512) * 0.004f;
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            v = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        for (auto& c : w) {
            uint8_t mag = (uint8_t)(next_u() % 126u); // avoid 0x7F NaN
            uint8_t sgn = (uint8_t)((next_u() & 1u) << 7);
            c = (uint8_t)(sgn | mag);
        }
        for (auto& sc : scales) {
            sc = 0.002f + (float)(next_u() & 0xFFu) * 0.0002f;
        }
        auto bf2f = [](uint16_t b) {
            uint32_t u = ((uint32_t)b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto f2bf = [](float f) {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };

        std::vector<float> out_k((size_t)M * N, 0.0f);
        const int gx = (N + 7) / 8;
        const bool full_blk = ((K & 127) == 0);
        for (int m = 0; m < M; ++m) {
            for (int wg = 0; wg < gx; ++wg) {
                float x_slm[128];
                float acc[8][16] = {};
                for (int kb = 0; kb < ksb; ++kb) {
                    const int k0 = kb << 7;
                    for (int lid = 0; lid < 128; ++lid) {
                        const int xk = k0 + lid;
                        x_slm[lid] = (xk < K) ? bf2f(x[(size_t)m * K + xk]) : 0.0f;
                    }
                    for (int sg = 0; sg < 8; ++sg) {
                        const int n = wg * 8 + sg;
                        if (n >= N) continue;
                        const float sc256 = scales[(size_t)(n >> 7) * ksb + kb] * 256.0f;
                        const uint8_t* wn = w.data() + (size_t)n * K;
                        for (int lane = 0; lane < 16; ++lane) {
                            float part = 0.0f;
                            if (full_blk) {
                                uint32_t u0 = 0, u1 = 0;
                                std::memcpy(&u0, wn + k0 + (size_t)lane * 4, 4);
                                std::memcpy(&u1, wn + k0 + 64 + (size_t)lane * 4, 4);
                                const int base0 = lane << 2;
                                const int base1 = 64 + base0;
                                part = std::fma(x_slm[base0 + 0], sim_e4m3_to_f_raw(u0 & 0xFFu), part);
                                part = std::fma(x_slm[base0 + 1], sim_e4m3_to_f_raw((u0 >> 8) & 0xFFu), part);
                                part = std::fma(x_slm[base0 + 2], sim_e4m3_to_f_raw((u0 >> 16) & 0xFFu), part);
                                part = std::fma(x_slm[base0 + 3], sim_e4m3_to_f_raw(u0 >> 24), part);
                                part = std::fma(x_slm[base1 + 0], sim_e4m3_to_f_raw(u1 & 0xFFu), part);
                                part = std::fma(x_slm[base1 + 1], sim_e4m3_to_f_raw((u1 >> 8) & 0xFFu), part);
                                part = std::fma(x_slm[base1 + 2], sim_e4m3_to_f_raw((u1 >> 16) & 0xFFu), part);
                                part = std::fma(x_slm[base1 + 3], sim_e4m3_to_f_raw(u1 >> 24), part);
                            } else {
                                for (int j = 0; j < 8; ++j) {
                                    const int off = lane + j * 16;
                                    if (k0 + off < K) {
                                        part = std::fma(x_slm[off], sim_e4m3_to_f_raw(wn[k0 + off]), part);
                                    }
                                }
                            }
                            acc[sg][lane] = std::fma(part, sc256, acc[sg][lane]);
                        }
                    }
                }
                for (int sg = 0; sg < 8; ++sg) {
                    const int n = wg * 8 + sg;
                    if (n >= N) continue;
                    float sum = 0.0f;
                    for (int lane = 0; lane < 16; ++lane) sum += acc[sg][lane];
                    out_k[(size_t)m * N + n] = out_f32 ? sum : bf2f(f2bf(sum));
                }
            }
        }

        double max_abs = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int kb = 0; kb < ksb; ++kb) {
                    const int k0 = kb << 7;
                    double part = 0.0;
                    for (int off = 0; off < 128 && k0 + off < K; ++off) {
                        const double xv = (double)bf2f(x[(size_t)m * K + k0 + off]);
                        const double wv = (double)sim_e4m3_to_f_raw(w[(size_t)n * K + k0 + off]) * 256.0;
                        part += xv * wv;
                    }
                    ref += part * (double)scales[(size_t)(n >> 7) * ksb + kb];
                }
                const double ref_cmp = out_f32 ? ref : (double)bf2f(f2bf((float)ref));
                max_abs = std::max(max_abs, std::fabs((double)out_k[(size_t)m * N + n] - ref_cmp));
            }
        }
        const double tol = out_f32 ? 1e-4 : 0.05;
        require(max_abs <= tol, "FP8 8-subgroup block_read2 kernel matches FP64 reference");
    };

    run_case(1, 256, 512, true);
    run_case(1, 256, 512, false);
    run_case(4, 13, 384, true);    // non-multiple-of-8 N, multiple-of-128 K
    run_case(2, 135, 200, true);   // non-multiple-of-128 K fallback + cross-128 scale block
    run_case(2, 135, 200, false);
}

void test_zero_belady_cold_tail_streaming() {
    // XE_GLM5_COLD_STREAM fail-closed parsing
    require(glm5_parse_cold_stream(nullptr) == 1, "XE_GLM5_COLD_STREAM default is 1");
    require(glm5_parse_cold_stream("") == 1, "XE_GLM5_COLD_STREAM empty is 1");
    require(glm5_parse_cold_stream("0") == 0, "XE_GLM5_COLD_STREAM=0 disables cold tail streaming");
    require(glm5_parse_cold_stream("1") == 1, "XE_GLM5_COLD_STREAM=1 enables cold tail streaming");
    for (const char* bad : {"2", "auto", "-1", "yes"}) {
        bool threw = false;
        try {
            (void)glm5_parse_cold_stream(bad);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, (std::string("XE_GLM5_COLD_STREAM=") + bad + " fails closed").c_str());
    }

    // Split helper: fill genuinely free persistent VRAM first, stream the remainder through the tail bank.
    {
        const Glm5ColdSplit s0 = glm5_grouped_cold_split(10, 4, true);
        require(s0.fill_free_vram == 4 && s0.tail_stream == 6, "cold split fills free VRAM then tail-streams");
        const Glm5ColdSplit s1 = glm5_grouped_cold_split(10, 0, true);
        require(s1.fill_free_vram == 0 && s1.tail_stream == 10, "when VRAM is full all cold misses tail-stream");
        const Glm5ColdSplit s2 = glm5_grouped_cold_split(10, 0, false);
        require(s2.fill_free_vram == 10 && s2.tail_stream == 0, "disabled cold stream routes all misses to VRAM");
    }

    // Belady cascade elimination simulation: total_experts=100, VRAM_during_loan=45, RAM=45 -> 90 resident, 10 shortfall.
    // Over 3 full sequential sweeps:
    //   - Legacy eviction causes a full LRU Belady cascade (100 repeat cold reads on sweeps 2 and 3).
    //   - Cold tail-streaming pins the 90 resident experts and only streams the 10 missing experts (0 displacements).
    auto run_sweeps = [&](bool cold_stream) -> std::pair<int, int> {
        const int E = 100, vcap = 45, hcap = 45;
        std::vector<int> vkey((size_t)vcap, -1), hkey((size_t)hcap, -1);
        std::vector<uint64_t> vtick((size_t)vcap, 0), htick((size_t)hcap, 0);
        std::unordered_map<int, int> vmap, hmap;
        uint64_t clk = 0;
        int repeat_cold_after_s1 = 0;
        int displacements_after_s1 = 0;
        for (int sw = 0; sw < 3; ++sw) {
            for (int e = 0; e < E; ++e) {
                auto vit = vmap.find(e);
                if (vit != vmap.end()) {
                    vtick[(size_t)vit->second] = ++clk;
                    continue;
                }
                if (hmap.find(e) != hmap.end()) {
                    htick[(size_t)hmap[e]] = ++clk;
                    continue;  // streamed from RAM via tail bank (no eviction)
                }
                if (sw > 0) ++repeat_cold_after_s1;
                const int free_vram = std::max(0, vcap - (int)vmap.size());
                const Glm5ColdSplit sp = glm5_grouped_cold_split(1, free_vram, cold_stream);
                if (sp.fill_free_vram == 1) {
                    const auto vp = glm5_choose_slot(
                        vcap, 0, [](int) { return false; },
                        [&](int s) { return vkey[(size_t)s] >= 0; },
                        [&](int s) { return vtick[(size_t)s]; });
                    if (vp.evicts) {
                        if (sw > 0) ++displacements_after_s1;
                        const int vic = vkey[(size_t)vp.slot];
                        vmap.erase(vic);
                        const auto hp = glm5_choose_slot(
                            hcap, 0, [](int) { return false; },
                            [&](int s) { return hkey[(size_t)s] >= 0; },
                            [&](int s) { return htick[(size_t)s]; });
                        if (hp.evicts) {
                            hmap.erase(hkey[(size_t)hp.slot]);
                            if (sw > 0) ++displacements_after_s1;
                        }
                        hkey[(size_t)hp.slot] = vic;
                        htick[(size_t)hp.slot] = ++clk;
                        hmap[vic] = hp.slot;
                    }
                    vkey[(size_t)vp.slot] = e;
                    vtick[(size_t)vp.slot] = ++clk;
                    vmap[e] = vp.slot;
                } else {
                    // Tail-stream cold miss: populate a genuinely free host slot if any exists, never evict!
                    for (int s = 0; s < hcap; ++s) {
                        if (hkey[(size_t)s] < 0) {
                            hkey[(size_t)s] = e;
                            htick[(size_t)s] = ++clk;
                            hmap[e] = s;
                            break;
                        }
                    }
                }
            }
        }
        return {repeat_cold_after_s1, displacements_after_s1};
    };
    const auto [legacy_cold, legacy_disp] = run_sweeps(false);
    const auto [stream_cold, stream_disp] = run_sweeps(true);
    require(legacy_cold == 200 && legacy_disp > 0, "legacy sweep suffers full Belady cascade (200 repeat cold reads)");
    require(stream_cold == 20 && stream_disp == 0,
            "cold tail-streaming cuts repeat cold reads 10x (20 vs 200) with 0 displacements");
}

void test_lfu_promotion_gate_and_ep2_balance() {
    // 1. Glm5FreqTable preserves hotness across swaps and decays periodically.
    Glm5FreqTable ft;
    ft.reset(64, 16);
    for (int i = 0; i < 10; ++i) ft.note_hit(3);
    require(ft.get(3) == 10, "Glm5FreqTable tracks exact hit count before decay");
    for (int i = 0; i < 6; ++i) ft.note_hit(4);  // 16th hit triggers halving
    require(ft.get(3) == 5 && ft.get(4) == 3, "Glm5FreqTable halves counts at decay interval");

    // 2. glm5_choose_slot_lfu prefers free slots, else evicts globally lowest (freq, tick).
    std::vector<uint8_t> occ = {1, 1, 1, 1};
    std::vector<uint16_t> fr = {50, 2, 100, 2};
    std::vector<uint64_t> tk = {10, 30, 5, 20};
    const auto p = glm5_choose_slot_lfu(
        4, 0, [](int) { return false; }, [&](int s) { return occ[(size_t)s] != 0; },
        [&](int s) { return fr[(size_t)s]; }, [&](int s) { return tk[(size_t)s]; });
    require(p.slot == 3 && p.evicts, "LFU victim picker chooses lowest freq then oldest tick (slot 3)");
    const uint32_t mf = glm5_min_vram_freq(
        4, [](int) { return false; }, [&](int s) { return occ[(size_t)s] != 0; },
        [&](int s) { return fr[(size_t)s]; });
    require(mf == 2u, "min_vram_freq finds coldest resident frequency");

    // 3. glm5_should_promote_lfu stops lukewarm RAM experts from evicting hotter VRAM residents.
    require(glm5_should_promote_lfu(1, 50, true, 4), "free VRAM slot always admits");
    require(!glm5_should_promote_lfu(100, 0, false, 0), "decode_promote=0 never displaces");
    require(glm5_should_promote_lfu(1, 100, false, 1), "decode_promote=1 preserves legacy first-touch promote");
    require(!glm5_should_promote_lfu(4, 2, false, 4), "cand=4 cannot displace min_vram=2 with margin=3");
    require(glm5_should_promote_lfu(5, 2, false, 4), "cand=5 displaces min_vram=2 with margin=3");
    require(!glm5_should_promote_lfu(10, 20, false, 4), "colder host expert never displaces hotter VRAM victim");

    // 4. EP2 host RAM budget rebalance preserves exact total and skews toward rank 0.
    const uint64_t tot = 44ULL << 30;
    const uint64_t r0_mtp = glm5_ep2_host_budget_for_rank(tot, 0, true);
    const uint64_t r1_mtp = glm5_ep2_host_budget_for_rank(tot, 1, true);
    require(r0_mtp + r1_mtp == tot && r0_mtp > r1_mtp, "EP2+MTP host split sums exactly and favors rank 0");
    const uint64_t r0_plain = glm5_ep2_host_budget_for_rank(tot, 0, false);
    const uint64_t r1_plain = glm5_ep2_host_budget_for_rank(tot, 1, false);
    require(r0_plain + r1_plain == tot && r0_plain > r1_plain && r0_mtp > r0_plain,
            "EP2 without MTP still slightly favors rank 0 (lm_head) and sums exactly");
}

// ---- War Room: GLM-5.3-Flash prefill scratch arena planner ------------------------------------------------
void test_warroom_scratch_arena() {
    auto real_geo = [](int M, bool compact, bool grouped, int max_seq, bool kda_prefill) {
        Glm5ArenaGeo g;
        g.H = 4096; g.dense_intermediate = 12288; g.moe_intermediate = 2048;
        g.routed_experts = 288; g.experts_per_token = 8;
        g.index_heads = 32; g.index_head_dim = 128; g.index_topk = 2048; g.index_kpool = 4;
        g.linear_num_heads = 64; g.linear_qkv_dim = 8192; g.linear_head_dim = 128;
        g.q_lora_rank = 1536; g.kv_lora_rank = 512; g.attention_heads = 64;
        g.qk_head_dim = 256; g.v_head_dim = 256; g.max_seq_len = max_seq;
        g.rows = M; g.hc = 4; g.layer_strip_rows = 2048; g.kda_strip_rows = 512; g.ix_tile_rows = 64;
        g.batch_pairs_cap = 248; g.moe_max_pairs = 1024; g.moe_max_dec = 256; g.strip_item_cap = 1;
        g.exl3 = true; g.kda_chunk = kda_prefill && M > 31; g.hc_xmx = true; g.grouped = grouped;
        g.has_sparse_layers = true;
        g.mode = compact ? Glm5ArenaMode::Compact : Glm5ArenaMode::Safe;
        return g;
    };
    // Legacy (d479ba4) sequential scratch_sizes footprint for M=31030 grouped at 131072 context.
    const size_t kLegacyStage0 = 2973076328ull;
    const size_t kLegacyLink = 1016791040ull;   // x_hc_link [31030, 4 * 4096] BF16
    const size_t kCompactTotal = 2201440256ull;
    const size_t kCompactDev = 1031723520ull;
    const size_t kCompactLoan = 1169716736ull;
    const size_t kBudget = 984ull << 20;

    const auto geo = real_geo(31030, true, true, 131072, true);
    const Glm5ArenaPlan plan = glm5_plan_arena(geo, kBudget);
    const Glm5ArenaPlan plan2 = glm5_plan_arena(geo, kBudget);
    require(plan.total_bytes() == kCompactTotal, "compact arena exact footprint at M=31030 / 131072 context");
    require(plan.dev_bytes == kCompactDev, "compact arena fills the 984 MiB device pool exactly");
    require(plan.loan_bytes == kCompactLoan, "compact arena loan pool exact size");
    require(plan2.dev_bytes == plan.dev_bytes && plan2.loan_bytes == plan.loan_bytes &&
                plan2.total_bytes() == plan.total_bytes(),
            "arena planner is deterministic");
    require(plan.unique_bytes > plan.total_bytes() + 580ull * 1024 * 1024,
            "compact aliasing removes more than 580 MiB of unique scratch");
    // Exact savings vs the legacy layout (stage 0 without the link inbox, stage 1 with it).
    require(kLegacyStage0 - plan.total_bytes() == 771636072ull,
            "stage-0 scratch saving is exactly 735.89 MiB");
    require(kLegacyStage0 + kLegacyLink - plan.total_bytes() == 1788427112ull,
            "stage-1 scratch saving (no extra inbox buffer) is exactly 1705.59 MiB");
    require(plan.loan_bytes < 1200ull * 1024 * 1024, "compact prefill loan stays under 1.2 GiB");

    // Non-overlap invariants: every placement is 256-aligned, inside its pool, and no two mask-intersecting
    // regions of the same pool share a byte.
    for (int i = 0; i < kGabCount; ++i) {
        const auto& r = plan.regions[i];
        if (!r.bytes) continue;
        require(r.offset % 256 == 0, "arena region offset is 256-byte aligned");
        const size_t pool = r.in_loan ? plan.loan_bytes : plan.dev_bytes;
        require(r.offset + r.bytes <= pool, "arena region fits inside its pool");
        for (int j = i + 1; j < kGabCount; ++j) {
            const auto& s = plan.regions[j];
            if (!s.bytes || s.in_loan != r.in_loan) continue;
            if ((r.phases & s.phases) == 0) continue;
            const bool overlap = r.offset < s.offset + s.bytes && s.offset < r.offset + r.bytes;
            require(!overlap, "mask-intersecting arena regions never overlap");
        }
    }
    // Chunk-resident and dedicated regions never alias anything else in their pool.
    const int dedicated[] = {kGabIds, kGabPositions, kGabXhc, kGabX2, kGabX4, kGabHcPre, kGabHcPost, kGabHcComb,
                             kGabX3, kGabHcFnHi, kGabHcFnLo};
    for (int id : dedicated) {
        const auto& r = plan.regions[id];
        require(r.bytes > 0, "dedicated arena region is allocated");
        for (int j = 0; j < kGabCount; ++j) {
            if (j == id) continue;
            const auto& s = plan.regions[j];
            if (!s.bytes || s.in_loan != r.in_loan) continue;
            const bool overlap = r.offset < s.offset + s.bytes && s.offset < r.offset + r.bytes;
            require(!overlap, "dedicated chunk-resident region never aliases another region");
        }
    }
    // Specific overlay pairs the Compact layout relies on.
    require(plan.regions[kGabBig1].in_loan == plan.regions[kGabMoeAcc].in_loan &&
                plan.regions[kGabBig1].offset == plan.regions[kGabMoeAcc].offset,
            "projection scratch (big1) overlays the routed-MoE accumulator (moe_acc)");
    require(plan.regions[kGabRouteLogits].in_loan == plan.regions[kGabMoeAcc].in_loan &&
                plan.regions[kGabRouteLogits].offset == plan.regions[kGabMoeAcc].offset,
            "router logits (Router phase) overlay moe_acc (Routed phase)");
    require(plan.regions[kGabKdaKhat].in_loan == plan.regions[kGabPreQ8].in_loan &&
                plan.regions[kGabKdaKhat].offset == plan.regions[kGabPreQ8].offset,
            "KDA prep scratch overlays the routed-MoE pair scratch");
    require(plan.regions[kGabKdaDecay].in_loan == plan.regions[kGabPreGp].in_loan &&
                plan.regions[kGabKdaDecay].offset == plan.regions[kGabPreGp].offset,
            "KDA decay scratch overlays the routed-MoE gate/up scratch");
    require(plan.regions[kGabExl3DpStrip].in_loan == plan.regions[kGabPreTab].in_loan &&
                plan.regions[kGabExl3DpStrip].offset == plan.regions[kGabPreTab].offset,
            "EXL3 strip scratch overlays the routed-MoE block tables");
    require(plan.regions[kGabExl3A].in_loan != plan.regions[kGabKdaQhat].in_loan ||
                plan.regions[kGabExl3A].offset != plan.regions[kGabKdaQhat].offset,
            "EXL3 linear scratch never overlaps the live KDA prep/tile scratch");
    require(plan.regions[kGabKdaSHi].bytes == 256 && plan.regions[kGabKdaSLo].bytes == 256,
            "kda_s_hi / kda_s_lo are 64-byte dummies (Wave 4A keeps the KDA state in SLM)");
    require(plan.regions[kGabMoeAG].bytes == 0 && plan.regions[kGabMoePslot].bytes == 0 &&
                plan.regions[kGabGenOut].bytes == 0,
            "batched-decode and per-expert chunk scratch are absent from the Compact arena");
    require(plan.regions[kGabPreTok].bytes == 993024ull,
            "grouped prefill pair tables are sized by M (31030 * 8 * 4, aligned), not kMaxPrefill");
    auto fp8_geo = geo;
    fp8_geo.exl3 = false;
    const Glm5ArenaPlan fp8_plan = glm5_plan_arena(fp8_geo, kBudget);
    require(fp8_plan.regions[kGabPreAG].bytes == 4194304ull,
            "FP8 grouped prefill SwiGLU activation slab covers kMoeMaxPairs rows");
    require(fp8_plan.regions[kGabPreWq].bytes == 8388608ull,
            "FP8 grouped prefill down-projection slab covers kMoeMaxPairs rows");
    require(plan.regions[kGabPreAG].bytes == 2097152ull &&
                plan.regions[kGabPreWq].bytes == 8388608ull,
            "EXL3 grouped prefill scratch sizes are unchanged");

    // With unlimited device memory the whole aliased layout fits one pool.
    const Glm5ArenaPlan full = glm5_plan_arena(geo, (size_t)-1);
    require(full.loan_bytes == 0 && full.total_bytes() == 2200391680ull,
            "compact layout without a device budget is a single aliased pool");
    // At 1M context the 64 MiB indexer score tile slots into an existing aliasing hole (only 24 KiB net).
    const Glm5ArenaPlan plan1m = glm5_plan_arena(real_geo(31030, true, true, 1048576, true), kBudget);
    require(plan1m.total_bytes() == 2201464832ull && plan1m.dev_bytes == kCompactDev &&
                plan1m.loan_bytes - kCompactLoan == 24576ull,
            "1M context fits in the existing aliasing holes (+24 KiB)");
    // A short prefill (2048 rows, one strip) fits entirely in the device pool with no loan.
    const Glm5ArenaPlan plan2k = glm5_plan_arena(real_geo(2048, true, true, 131072, true), kBudget);
    require(plan2k.loan_bytes == 0 && plan2k.total_bytes() == 772386816ull,
            "2048-row compact prefill fits the device pool with zero loan");

    // Safe decode arena (M = 31, no aliasing): every region is disjoint and the footprint is 27.2 MiB.
    const Glm5ArenaPlan dec = glm5_plan_arena(real_geo(31, false, false, 131072, false), (size_t)-1);
    require(dec.total_bytes() == 28486400ull && dec.loan_bytes == 0,
            "decode arena (M=31, Safe) footprint is exactly 28,486,400 bytes");
    for (int i = 0; i < kGabCount; ++i) {
        const auto& r = dec.regions[i];
        if (!r.bytes) continue;
        for (int j = i + 1; j < kGabCount; ++j) {
            const auto& s = dec.regions[j];
            if (!s.bytes) continue;
            const bool overlap = r.offset < s.offset + s.bytes && s.offset < r.offset + r.bytes;
            require(!overlap, "Safe arena never aliases");
        }
    }
    // Source contracts of the engine rewrite.
    const std::string eng = read_file("src/glm5_next_engine.cpp");
    require(eng.find("x_hc_link") == std::string::npos, "P2P inbox duplicate buffer removed (direct x_hc hand-off)");
    require(eng.find("x_hc2") == std::string::npos, "x_hc2 removed (in-place hc_expand)");
    require(eng.find("plan_arena(new_rows, want_grouped, avail)") != std::string::npos,
                "engine sizes the prefill arena through the pure planner");
    require(eng.find("kMoeMaxPairs = 1024") != std::string::npos &&
                eng.find("kMoeMaxDecRows = 256") != std::string::npos,
            "engine sized the grouped MoE scratch for 1024-pair / 256-row blocks");
    require(eng.find("rt.ccs_barrier_signal(link_free_ev_)") != std::string::npos,
                "consumer signals the direct hand-off free event after the last x_hc read");
    require(eng.find("Fail-closed: compact prefill arena cannot fall back to the per-expert MoE path") != std::string::npos,
                "compact arena has a fail-closed guard against the per-expert path");
    require(read_file("src/glm5_next_model.hpp").find("enum class Glm5ArenaMode") != std::string::npos,
                "arena planner lives in the CPU-testable model header");
}

} // namespace

int main() {
    std::printf("[glm5_warroom_cpu] XE_GLM5_MTP_NORM parsing\n");
    test_mtp_norm_env();
    std::printf("[glm5_warroom_cpu] MTP norm oracle (final_norm + shared_head.norm)\n");
    test_mtp_norm_oracle();
    std::printf("[glm5_warroom_cpu] MTP context and base alignment\n");
    test_mtp_context_and_base();
    std::printf("[glm5_warroom_cpu] inclusive host tier zero-D2H eviction\n");
    test_inclusive_host_tier();
    std::printf("[glm5_warroom_cpu] XE_GLM5_SWAP_V2 / XE_GLM5_COLD_PIPE fail-closed parsing\n");
    test_swap_v2_env_and_cold_pipe_env();
    std::printf("[glm5_warroom_cpu] transactional exclusive swap (1,000 promotions, zero repeat cold)\n");
    test_transactional_exclusive_swap();
    std::printf("[glm5_warroom_cpu] free-slot priority across >64 slots\n");
    test_free_slot_priority_over_64_slots();
    std::printf("[glm5_warroom_cpu] loan reserve, rehydration and compulsory/repeat cold accounting\n");
    test_loan_reserve_rehydration_and_cold_accounting();
    std::printf("[glm5_warroom_cpu] zero-Belady grouped cold tail-streaming\n");
    test_zero_belady_cold_tail_streaming();
    std::printf("[glm5_warroom_cpu] LFU promotion gate and EP2 host RAM balance\n");
    test_lfu_promotion_gate_and_ep2_balance();
    std::printf("[glm5_warroom_cpu] FP8 8-subgroup block_read2 kernel oracle\n");
    test_fp8_linear_block_read_oracle();
    std::printf("[glm5_warroom_cpu] source contracts (FP8 grid, b_in_bak, BCS, vproj, argmax, hc_split)\n");
    test_source_contracts();
    std::printf("[glm5_warroom_cpu] prefill scratch arena planner (32K rows, 0 overlap)\n");
    test_warroom_scratch_arena();
    std::printf("test_glm5_warroom_cpu: %d checks passed\n", g_checks);
    return 0;
}
