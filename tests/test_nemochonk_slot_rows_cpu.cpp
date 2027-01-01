// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Host rules of the NemoChonk shared decode step (src/nemochonk_slot_rows.hpp): exact 4-row chunking, draft policy,
// slot configuration gate and the --tp 2 KV reservation on both ranks.

#include "../src/nemochonk_slot_rows.hpp"
#include "../src/nc_dflash_tree.hpp"
#include "../src/sampler.hpp"
#include <cmath>
#include "../src/nemochonk_slot_policy.hpp"
#include "../src/lineage_prefix_cache.hpp"
#include "../src/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

static int g_fail = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

static_assert(kNemoChonkRowChunk == 4, "row-invariant GEMV / MoE decode kernels cover M <= 4");
static_assert(kNemoChonkSlotRowsMax == 16, "forward scratch and pinned top-K readback hold kMaxVerify = 16 rows");

static void test_mtp_append() {
    constexpr int cap = 64;
    // Both the pending row and its draft can be the first write past the end.
    for (int first_count : {cap - 1, cap}) {
        for (int accepted : {1, 2}) {
            std::array<int, cap> hidden{};
            int start = 100, count = first_count;
            const int pos = start + count;
            for (int i = 0; i < count; ++i) hidden[i] = start + i;
            for (int j = 0; j < 2; ++j) {
                const auto plan = nc_mtp_append(start, count, pos + j, pos, pos, cap);
                CHECK(plan.row < cap && plan.start + plan.row == pos + j);
                CHECK(plan.copy * 2 <= count);
                if (plan.copy) std::copy_n(hidden.begin() + count - plan.copy, plan.copy, hidden.begin());
                hidden[plan.row] = pos + j;
                start = plan.start;
                count = plan.row + 1;
            }
            count = std::clamp(pos + accepted - start, 0, count);
            CHECK(count > 0 && start <= pos && start + count == pos + accepted);
            for (int i = 0; i < count; ++i) CHECK(hidden[i] == start + i);
        }
    }
    for (int gap = 0; gap <= 128; ++gap) {
        auto plan = nc_mtp_append(100, cap, 164, 164 - gap, -1, cap);
        const int expected = gap <= cap / 2 ? gap : 0;
        CHECK(plan.start == 164 - expected && plan.row == expected && plan.copy == expected);
    }
    auto rollback = nc_mtp_append(100, cap, 164, 90, 163, cap);
    CHECK(rollback.start == 163 && rollback.row == 1 && rollback.copy == 1);
    auto reset = nc_mtp_append(100, cap, 251, 250, -1, cap);
    CHECK(reset.start == 251 && reset.row == 0 && reset.copy == 0);
}

static void test_mtp_sync_boundaries() {
    // Committed width includes the root. The pending token has no target row yet.
    for (int rows = 1; rows <= 16; ++rows) {
        const int pos = 1104 + rows;
        for (int done = 0; done < rows; ++done) {
            CHECK(nc_mtp_sync_end(pos, pos, 1104 + done, 1104, rows) == pos - 1);
            CHECK(nc_mtp_sync_end(pos, pos + 1, 1104 + done, 1104, rows) == pos);
            CHECK(nc_mtp_sync_end(pos, pos + 32, 1104 + done, 1104, rows) == pos);
        }
        CHECK(nc_mtp_sync_end(pos, pos, 1103, 1104, rows) < 0);       // missing hidden row
        CHECK(nc_mtp_sync_end(pos, pos, pos, 1104, rows) < 0);       // past the live tail
        CHECK(nc_mtp_sync_end(pos, pos, 1104, 1104, rows + 1) < 0); // rollback not applied
        CHECK(nc_mtp_sync_end(pos, pos - 1, 1104, 1104, rows) < 0);
        CHECK(nc_mtp_sync_end(pos, pos, pos - 1, pos, 0) < 0);
    }
    CHECK(nc_mtp_sync_end(1, 1, 0, 0, 1) == 0);
    CHECK(nc_mtp_sync_end(1, 2, 0, 0, 1) == 1);
    CHECK(nc_mtp_sync_end(0, 1, 0, 0, 0) < 0);
}

static void test_mtp_fp8_projection() {
    // The short and M16 paths and their recursive fallback share this decision.
    for (int k : {512, 768, 1024, 4096, 5120}) {
        CHECK(nc_fp8_narrow(512, k) == (k % 512 == 0));
        for (int n : {512, 1024, 1280, 4608, 8704}) {
            CHECK(nc_fp8_narrow(512, k, n) == nc_fp8_narrow(n, k));
            CHECK(nc_fp8_narrow(512, k, n) == (n <= 1024 && k % 512 == 0));
        }
    }
}

static void test_forward_replay_key() {
    // All single-request states must be distinct, especially 0, 8 and 16.
    for (int rows = 1; rows <= 16; ++rows) {
        auto key = [&](int slot, bool shared) {
            return nc_forward_replay_key(rows, slot, true, false, false, shared, 4, 1, 0);
        };
        for (int slot = 0; slot <= 16; ++slot) {
            CHECK(key(slot, true) == key(0, true));
            CHECK(key(slot, false) != key(0, true));
            CHECK((key(slot, false) & 31) == (uint64_t)rows);
            for (int prev = 0; prev < slot; ++prev) CHECK(key(prev, false) != key(slot, false));
        }
    }
}

static void test_verify_chains() {
    CHECK(nc_dflash_gather_margin(1.f, .005f) == 5.5f);
    CHECK(nc_dflash_gather_margin(1.2f, .005f) == 8.f);
    CHECK(nc_dflash_gather_margin(1.f, .004f) == 8.f);
    CHECK(nc_dflash_gather_margin(0.f, .005f) == 8.f);
    CHECK(nc_dflash_gather_margin(1.f, 0.f) == 8.f);
    CHECK(!nc_verify_is_chain(0, 0));
    CHECK(!nc_verify_is_chain(17, 0x1ffffu));
    CHECK(!nc_verify_is_chain(32, 0xffffffffu));
    for (int n = 0; n <= NcDFlashTree::capacity; ++n) {
        // Check the chain and all single forks, including interior forks
        // followed by a chain whose last two rows are adjacent.
        for (int fork = 0; fork < std::max(n, 1); ++fork) {
            for (int parent = -1; parent < std::max(fork - 1, 0); ++parent) {
                NcDFlashTree tree;
                tree.count = n;
                for (int i = 0; i < n; ++i) {
                    tree.tokens[i] = i;
                    const int p = i == fork ? parent : i - 1;
                    tree.parents[i] = p;
                    tree.depths[i] = p < 0 ? 1 : tree.depths[p] + 1;
                }
                const auto masks = tree.masks();
                CHECK(nc_verify_is_chain(n + 1, masks[n]) == (fork == 0));
            }
        }
    }
}

// Top-K rows of a confident model: the default window holds fewer than top_k candidates. Gathering wider must certify
// them, and every row it hands to the sampler must give the seeded draw of the full logits. Two vocabulary shards.
static void test_widen_topk_rows() {
    constexpr int V = 4096, K = 64;
    struct Row {
        int count = 0;
        int idx[2 * K];
        float val[2 * K];
        float tail_bound = 0.f;
    };
    std::mt19937 rng(17);
    int replaced = 0, kept = 0, not_best = 0, no_topp = 0, short_cut = 0, passes_total = 0;
    for (int trial = 0; trial < 1200; ++trial) {
        std::normal_distribution<float> body(-14.f, 3.f);
        std::vector<float> logits(V);
        for (auto& x : logits) x = body(rng);
        if (trial % 4 == 0) for (auto& x : logits) x = std::round(x);  // ties
        const int peak = (int)(rng() % V);
        logits[peak] = 4.f + (float)(trial % 9);
        // A few rivals close to the best token, so the order of the candidates decides the draw.
        for (int i = 0; i < trial % 6; ++i) logits[rng() % V] = logits[peak] - .5f * (float)i;
        auto gathered = [&](float width) {
            Row m;
            float bound[2];
            for (int s = 0; s < 2; ++s) {
                const float* l = logits.data() + s * V / 2;
                const float mx = *std::max_element(l, l + V / 2);
                std::vector<int> in;
                for (int i = 0; i < V / 2; ++i) if (l[i] >= mx - width) in.push_back(i);
                bound[s] = mx - width;
                if ((int)in.size() > K) {  // the exact Top-64 of an overflowed gather
                    std::partial_sort(in.begin(), in.begin() + K, in.end(), [&](int a, int b) { return l[a] > l[b]; });
                    in.resize(K);
                    bound[s] = l[in.back()];
                }
                for (int i : in) { m.idx[m.count] = i + s * V / 2; m.val[m.count++] = l[i]; }
            }
            m.tail_bound = std::max(bound[0], bound[1]);
            return m;
        };
        SamplingParams sp{};
        sp.temperature = std::array{.2f, .3f, .4f, .5f, .7f, 1.f, 2.f}[trial % 7];
        sp.top_p = trial % 3 ? 1.f : .95f;
        sp.top_k = 1 + trial % 45;
        sp.min_p = trial % 5 ? 0.f : 1e-5f;
        std::vector<Row> rows{gathered(8.f)};
        const bool before = nc_row_certified(rows[0], sp.min_p, sp.temperature, sp.top_k);
        const float tail = rows[0].tail_bound;
        const int passes = nc_widen_topk_rows(rows, {{sp.min_p, sp.temperature, sp.top_p, sp.top_k}}, K,
                                              [&](float width, std::vector<Row>& wide) { wide = {gathered(width)}; });
        passes_total += passes;
        CHECK(!before || passes == 0);
        if (before) continue;
        if (rows[0].tail_bound == tail) {  // not replaced: still uncertified, so the caller reads the full logits
            CHECK(passes == 2 && !nc_row_certified(rows[0], sp.min_p, sp.temperature, sp.top_k));
            ++kept;
            continue;
        }
        ++replaced;
        no_topp += sp.top_p >= 1.f;
        short_cut += sp.temperature <= .5f;
        CHECK(nc_row_certified(rows[0], sp.min_p, sp.temperature, sp.top_k));
        for (int seed = 0; seed < 8; ++seed) {
            Sampler a(1000 + seed), b(1000 + seed);
            const int tok = b.sample_one(logits.data(), V, sp);
            CHECK(a.sample_from_topk(rows[0].val, rows[0].idx, rows[0].count, sp) == tok);
            not_best += tok != peak;
        }
    }
    std::printf("widen: replaced=%d (top_p=1: %d, T<=0.5: %d) kept=%d passes=%d not_best=%d\n", replaced, no_topp, short_cut, kept, passes_total, not_best);
    CHECK(replaced > 300 && no_topp > 100 && short_cut > 50 && kept > 10 && not_best > 500);
    // Other requests never gather again.
    std::vector<Row> none(3);
    const std::vector<NcRowSampling> how{{0.f, .7f, 1.f, 0}, {0.f, .7f, 1.f, K}, {0.f, 0.f, 1.f, 20}};
    CHECK(nc_widen_topk_rows(none, how, K, [](float, std::vector<Row>&) { CHECK(false); }) == 0);
}

static void test_verify_gather() {
    // At T=1 the first four scores survive Min-P=.005. The tight gather
    // must keep the score at equality and preserve the sampled law.
    constexpr float mx = 4.f;
    struct Row {
        int count = 5;
        float val[7] = {mx, mx, 0.f, mx + std::log(.005f), mx - kNcTightGatherMargin, -2.f, -3.5f};
        float tail_bound = mx - kNcTightGatherMargin;
    } row;
    CHECK(nc_row_certified(row, .005f, 1.f));
    CHECK(!nc_row_certified(row, .005f, 1.1f));
    CHECK(!nc_row_certified(row, .003f, 1.f));
    CHECK(!nc_row_certified(row, .005f, 0.f));
    CHECK(!nc_row_certified(row, 0.f, 1.f));
    const auto tail = row.tail_bound;
    row.tail_bound = mx + std::log(.005f);
    CHECK(!nc_row_certified(row, .005f, 1.f));
    row.tail_bound = tail;
    SamplingParams sp{};
    sp.temperature = 1.f;
    sp.min_p = .005f;
    sp.top_p = 1.f;
    sp.top_k = 0;
    const int ids[] = {1, 2, 0, 3, 5, 6, 4};
    for (int seed : {42, 143, 244}) {
        Sampler wide(seed), tight(seed);
        std::vector<int> wi, ti;
        std::vector<float> wp, tp;
        const int a = wide.sample_topk_with_probs(row.val, ids, 7, sp, wi, wp);
        const int b = tight.sample_topk_with_probs(row.val, ids, row.count, sp, ti, tp);
        CHECK(a == b && wi.size() == 4 && wi == ti && wp == tp);
    }
    // A real Min-P boundary: 64 survivors, with an optional 65th score
    // inside only the wide window. A retry preserves the baseline sampler.
    std::array<float, 65> logits;
    logits.fill(-1.f);
    logits[63] = 0.f;
    for (float last : {-6.f, -20.f}) {
        logits[64] = last;
        int counts[2] = {1, 0}, calls = 0;
        const float width = nc_verify_gather(5.5f, counts, 2, 64, [&](float w) {
            ++calls;
            counts[1] = (int)std::count_if(logits.begin(), logits.end(), [w](float x) { return x >= -w; });
        });
        CHECK(width == 8.f && calls == 2 && counts[1] == (last == -6.f ? 65 : 64));
    }
    for (int count : {63, 65}) {
        int calls = 0;
        CHECK(nc_verify_gather(5.5f, &count, 1, 64, [&](float) { ++calls; }) == 5.5f && calls == 1);
    }
    int full = 64, calls = 0;
    CHECK(nc_verify_gather(8.f, &full, 1, 64, [&](float) { ++calls; }) == 8.f && calls == 1);
}

static void test_verify_slices() {
    // A non-commutative recurrence plus the last three inputs exercise the
    // two histories kept by GDP. Every prefix, including zero and all rows,
    // must survive for a possible rollback before the next forward.
    struct State {
        uint32_t s = 7;
        std::array<int, 3> c = {-2, -1, 0};
        void step(int t) {
            s = 31u * s + (uint32_t)(c[0] + 3 * c[1] + 5 * c[2] + t);
            c = {c[1], c[2], t};
        }
    };
    for (int slots = 5; slots <= 17; ++slots) {
        for (int start = 0; start < slots; ++start) {
            for (int rows = 1; rows < slots; ++rows) {
                State ring[17];
                int visited = 0;
                nc_verify_slices(slots, start, rows, [&](int first, int n, int live, int dst) {
                    CHECK(first == visited && n > 0 && n <= 5);
                    CHECK(live == (start + first) % slots);
                    CHECK(dst == (live + 1) % slots && dst + n <= slots);
                    State st = ring[live];
                    for (int i = 0; i < n; ++i) {
                        CHECK(dst + i != start);
                        st.step(++visited);
                        ring[dst + i] = st;
                    }
                });
                CHECK(visited == rows);
                State serial;
                for (int keep = 0; keep <= rows; ++keep) {
                    const State& actual = ring[(start + keep) % slots];
                    CHECK(actual.s == serial.s && actual.c == serial.c);
                    serial.step(keep + 1);
                }
            }
        }
    }
    auto invalid = [](int slots, int live, int rows) {
        try { nc_verify_slices(slots, live, rows, [](int, int, int, int) {}); }
        catch (const std::logic_error&) { return true; }
        return false;
    };
    CHECK(invalid(4, 0, 3));
    CHECK(invalid(18, 0, 16));
    CHECK(invalid(9, -1, 1));
    CHECK(invalid(9, 9, 1));
    CHECK(invalid(9, 1, 0));
    CHECK(invalid(9, 1, 9));
}

static void test_chunks() {
    CHECK(nc_row_chunks(0).empty());
    for (int M = 1; M <= kNemoChonkSlotRowsMax; ++M) {
        const auto ch = nc_row_chunks(M);
        int next = 0;
        for (size_t i = 0; i < ch.size(); ++i) {
            CHECK(ch[i].r0 == next);                    // in order, no gap, no overlap
            CHECK(ch[i].n >= 1 && ch[i].n <= kNemoChonkRowChunk);
            if (i + 1 < ch.size()) CHECK(ch[i].n == kNemoChonkRowChunk);  // only the last chunk is short
            next += ch[i].n;
        }
        CHECK(next == M);
        CHECK((int)ch.size() == (M + kNemoChonkRowChunk - 1) / kNemoChonkRowChunk);
        // M <= 4 is one chunk: the #225 path dispatches exactly as before.
        if (M <= kNemoChonkRowChunk) CHECK(ch.size() == 1 && ch[0].n == M);
    }
    const auto c13 = nc_row_chunks(13);
    CHECK(c13.size() == 4 && c13[3].r0 == 12 && c13[3].n == 1);
}

// A token-conditioned gate would yield 60/40 here even though p is uniform.
// Draw from q=(0.8, 0.2) with the actual sampler and verify against p=(0.5, 0.5).
static void test_sampled_proposal_gate() {
    CHECK(nc_confident_proposal({0.8f, 0.2f}, 0.5f));
    CHECK(nc_confident_proposal({0.2f, 0.8f}, 0.5f));
    CHECK(nc_confident_proposal({0.5f, 0.5f}, 0.5f));
    CHECK(!nc_confident_proposal({0.3f, 0.4f, 0.3f}, 0.5f));
    CHECK(!nc_confident_proposal({}, 0.f));

    SamplingParams sp{};
    sp.temperature = 1.f;
    sp.min_p = 0.f;
    sp.top_p = 1.f;
    sp.top_k = 2;
    const int ids[] = {0, 1};
    const float proposal[] = {std::log(4.f), 0.f}, target[] = {0.f, 0.f};
    constexpr int n = 50000;
    Sampler sampler(42);
    int zeroes = 0;
    std::vector<int> qi;
    std::vector<float> q;
    for (int i = 0; i < n; ++i) {
        const int draft = sampler.sample_topk_with_probs(proposal, ids, 2, sp, qi, q);
        int next = -1;
        if (!nc_confident_proposal(q, .5f)) {
            next = sampler.sample_from_topk(target, ids, 2, sp);
        } else if (sampler.verify_draft_token_dist_topk(target, ids, 2, draft, qi.data(), q.data(), (int)q.size(), sp, next)) {
            next = draft;
        }
        CHECK(next == 0 || next == 1);
        zeroes += next == 0;
    }
    CHECK(std::abs(zeroes - n / 2) < n / 50);

    // Continue only after a high-probability accepted first draw. Both
    // positions must still follow the uniform target, including after rejection.
    int joint[4] = {};
    for (int i = 0; i < n; ++i) {
        int first = -1, second = -1;
        const int d0 = sampler.sample_with_probs(proposal, 2, sp, qi, q);
        const bool more = d0 == 0;  // q(0) = .8 passes the continuation threshold
        const bool ok = sampler.verify_draft_token_dist(target, 2, d0, qi.data(), q.data(), (int)q.size(), sp, first);
        if (ok) first = d0;
        if (ok && more) {
            const int d1 = sampler.sample_with_probs(proposal, 2, sp, qi, q);
            if (sampler.verify_draft_token_dist(target, 2, d1, qi.data(), q.data(), (int)q.size(), sp, second)) second = d1;
        } else {
            second = sampler.sample_one(target, 2, sp);
        }
        CHECK((first == 0 || first == 1) && (second == 0 || second == 1));
        ++joint[2 * first + second];
    }
    for (int count : joint) CHECK(std::abs(count - n / 4) < n / 50);
}

static void test_draft_policy() {
    struct Row {
        int count = 2;
        float val[2] = {-0.5f, 0.0f};
        float tail_bound = -8.0f;
    } row;
    CHECK(nc_row_certified(row, .005f, 1.f));
    row.tail_bound = std::log(.005f);
    CHECK(!nc_row_certified(row, .005f, 1.f));
    row.tail_bound = std::nextafter(row.tail_bound, -INFINITY);
    CHECK(nc_row_certified(row, .005f, 1.f));
    CHECK(!nc_row_certified(row, .005f, 2.f));
    CHECK(!nc_row_certified(row, 0.f, 1.f));
    row.tail_bound = NAN;
    CHECK(!nc_row_certified(row, .005f, 1.f));
    row.count = 3;
    row.tail_bound = -8.0f;
    CHECK(!nc_row_certified(row, .005f, 1.f));
    row.count = 0;
    CHECK(!nc_row_certified(row, .005f, 1.f));

    // Two requests with one draft each. The second request's target and
    // bonus occupy global rows 2 and 3. Never reuse their logits on a later step.
    std::vector<Row> batch(4);
    batch[0].tail_bound = batch[2].tail_bound = batch[3].tail_bound = 0.f;
    NcStepOutput<Row> left, right;
    right.min_p = .005f;
    std::vector<int> reads;
    auto read = [&](int id, std::vector<float>& out) {
        reads.push_back(id);
        out.assign(1, (float)id);
    };
    left.capture(batch, 0, 1, read);   // non-Min-P sibling
    right.capture(batch, 2, 1, read);
    CHECK((reads == std::vector<int>{2, 3}));
    CHECK(right.full[0] == std::vector<float>{2.f});
    CHECK(right.full[1] == std::vector<float>{3.f});
    right.capture(batch, 1, 0, read);
    CHECK(right.full[0].empty() && right.full[1].empty());
    CHECK(right.shared == 2 && right.draft_rows == 1 && right.fallbacks == 2);
    bool rejected = false;
    try { right.capture(batch, 3, 1, read); }
    catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected && reads.size() == 2);
    batch[2].tail_bound = -8.f;
    right.capture(batch, 2, 1, read);
    CHECK(right.full[0].empty() && right.full[1] == std::vector<float>{3.f});
    CHECK((reads == std::vector<int>{2, 3, 3}));
    // Inside a tool call the grammar masks the rows later: certified rows keep their full logits too.
    right.keep_full = true;
    right.capture(batch, 2, 1, read);
    CHECK(right.full[0] == std::vector<float>{2.f} && right.full[1] == std::vector<float>{3.f});
    right.keep_full = false;
    right.capture(batch, 2, 1, read);
    CHECK(right.full[0].empty());

    // T=2 admits -8.5 below the GPU gather margin of 8, even with Min-P .005.
    batch[0].count = 1;
    batch[0].val[0] = 0.f;
    batch[0].tail_bound = -8.f;
    CHECK(!nc_row_certified(batch[0], 0.f, 2.f, 40));
    CHECK(!nc_row_certified(batch[0], .005f, 2.f, 40));
    CHECK(nc_row_certified(batch[0], .005f, 1.f, 40));
    CHECK(nc_row_certified(batch[0], 0.f, 2.f, 1));
    left.top_k = 40;
    left.temperature = 2.f;
    left.capture(batch, 0, 0, read);
    CHECK(left.full[0] == std::vector<float>{0.f});
    batch[0].count = 2;
    batch[0].val[1] = -8.f;
    CHECK(!nc_row_certified(batch[0], 0.f, 2.f, 2));
    batch[0].val[1] = -7.f;
    CHECK(nc_row_certified(batch[0], 0.f, 2.f, 2));

    // Distinct logits can tie after FP32 exp. The full sampler breaks
    // ties by token ID, so a lower ID outside the compact row could win.
    batch[0].val[1] = batch[0].tail_bound = -1.e-8f;
    CHECK(std::exp(-2.e-8f) == 1.f);
    CHECK(!nc_row_certified(batch[0], 0.f, 1.f, 1));
    CHECK(!nc_row_certified(batch[0], .005f, 1.f, 1));
    batch[0].tail_bound = -1.f;
    CHECK(nc_row_certified(batch[0], 0.f, 1.f, 1));

    CHECK(!nc_slot_step_drafts(0));
    CHECK(nc_slot_step_drafts(1));
    CHECK(nc_slot_step_drafts(2));     // 2 writers x (token + draft) = 4 rows, one chunk (as in #225)
    for (size_t w = 3; w <= 16; ++w) CHECK(!nc_slot_step_drafts(w));
}

// The layout gate is the same for both checkpoints; what differs (EXL3 streams experts, the official checkpoint needs
// them resident) is nc_slots_residency_error's job.
static NcSlotsConfig cfg(int slots, int tp, int ep) {
    NcSlotsConfig c;
    c.slots = slots;
    c.tp_size = tp;
    c.ep_size = ep;  // the engine passes 1 with --tp 2 (the expert split inside --tp is not --ep)
    c.block_begin = 0;
    c.block_end = 40;
    c.num_blocks = 40;
    return c;
}

static void test_config_gate() {
    CHECK(nc_slots_config_error(cfg(1, 2, 1)).empty());     // one slot: never gated here
    CHECK(nc_slots_config_error(cfg(4, 1, 1)).empty());     // one GPU (#225)
    CHECK(nc_slots_config_error(cfg(16, 1, 1)).empty());
    CHECK(nc_slots_config_error(cfg(4, 2, 1)).empty());     // --tp 2: official checkpoint, or EXL3 (PR #245 split)
    CHECK(nc_slots_config_error(cfg(16, 2, 1)).empty());    // ... with up to 16 rows
    CHECK(!nc_slots_config_error(cfg(17, 1, 1)).empty());
    CHECK(!nc_slots_config_error(cfg(4, 1, 2)).empty());    // pure --ep
    CHECK(!nc_slots_config_error(cfg(4, 4, 1)).empty());    // beyond --tp 2
    NcSlotsConfig pp = cfg(4, 1, 1);
    pp.block_end = 20;                                            // first stage of a --pp split
    CHECK(!nc_slots_config_error(pp).empty());
    pp.block_begin = 20;
    pp.block_end = 40;
    CHECK(!nc_slots_config_error(pp).empty());

    CHECK(nc_slots_residency_error(1, false, true).empty());
    CHECK(nc_slots_residency_error(4, true, true).empty());       // EXL3 streams experts by design (#225)
    CHECK(nc_slots_residency_error(4, false, false).empty());
    CHECK(!nc_slots_residency_error(4, false, true).empty());

    // EXL3 without the tier: one slot by default, several only on request, never without the kernels or when forced off.
    CHECK(nc_exl3_can_reside(true, 1, false, false));
    CHECK(!nc_exl3_can_reside(true, 4, false, false));
    CHECK(nc_exl3_can_reside(true, 4, true, false));
    for (int slots : {1, 4}) {
        CHECK(!nc_exl3_can_reside(true, slots, true, true));
        CHECK(!nc_exl3_can_reside(false, slots, true, false));
    }
}

// Two ranks with the same slot layout; each maps tokens from its own pool. A slot that is not the requester can be
// freed (make_room) on both ranks at once, as the pipeline's callback does.
struct FakeRank {
    int capacity = 0;
    std::vector<int> mapped;
    int calls = 0;
    int used() const {
        int u = 0;
        for (int m : mapped) u += m;
        return u;
    }
    bool fits(int slot, int tokens) {
        ++calls;
        if (tokens <= mapped[(size_t)slot]) return true;
        if (used() - mapped[(size_t)slot] + tokens > capacity) return false;
        mapped[(size_t)slot] = tokens;
        return true;
    }
};

using Slot = NemoChonkSlot<LineagePrefixCache<int>>;

static void test_slot_reclaim() {
    struct Pages {
        FakeRank rank{1000, {0, 0}};
        std::vector<int> freed;
        bool tp2() const { return false; }
        bool slot_memory_fits(int slot, int tokens) { return rank.fits(slot, tokens); }
        void release_slot_memory(int slot) {
            freed.push_back(slot);
            rank.mapped[slot] = 0;
        }
    } pipe;
    Slot::List slots;
    slots.push_back(std::make_unique<Slot>(false, 0));
    slots.push_back(std::make_unique<Slot>(true, 64));
    auto& a = *slots[0];
    auto& b = *slots[1];
    uint64_t clock = 0;
    const std::vector<int> key{1, 2, 3};

    // Two consecutive requests each fit in the pool, but not together.
    // The first has no prefix to evict, yet still owns physical pages.
    a.reserve();
    a.finish(clock, false);
    CHECK(clock == 0 && !Slot::reclaim(slots, pipe));
    a.reserve();
    a.awaiting_admission = false;
    CHECK(a.try_map(pipe, 0, 700));
    a.finish(clock, true);
    CHECK(a.cache.held_tokens() == 0 && Slot::pick(slots, key) == 1);
    b.reserve();
    b.awaiting_admission = false;
    CHECK(!b.try_map(pipe, 1, 600));
    CHECK(Slot::reclaim(slots, pipe) && pipe.freed == std::vector<int>{0});
    CHECK(b.try_map(pipe, 1, 600) && pipe.rank.used() == 600);
    b.cache.set_live(key, false);
    b.finish(clock, true);
    CHECK(Slot::pick(slots, {1, 2, 3, 4}) == 1);

    // Cancelling before admission must preserve the previous conversation.
    b.reserve();
    b.finish(clock, false);
    CHECK(clock == 2 && b.last_used == 2 && b.cache.live_valid() && b.may_hold_pages);
    a.reserve();
    a.awaiting_admission = false;
    CHECK(a.try_map(pipe, 0, 300));
    a.finish(clock, true);
    CHECK(Slot::reclaim(slots, pipe) && pipe.freed.back() == 0 && b.cache.live_valid());

    // A writer can grow while another slot waits for its first engine turn.
    // The waiter's old KV may be dropped, but its reservation must survive.
    a.reserve();
    a.awaiting_admission = false;
    CHECK(a.try_map(pipe, 0, 300));
    b.reserve();
    CHECK(Slot::pick(slots, key) == -1 && !a.try_map(pipe, 0, 800));
    CHECK(Slot::reclaim(slots, pipe) && pipe.freed.back() == 1);
    CHECK(!b.cache.live_valid() && a.try_map(pipe, 0, 800));
    CHECK(!Slot::reclaim(slots, pipe) && Slot::pick(slots, key) == -1);
    b.finish(clock, false);
    CHECK(!b.may_hold_pages && !b.awaiting_admission && !b.busy);
    a.finish(clock, true);
    CHECK(Slot::reclaim(slots, pipe) && !Slot::reclaim(slots, pipe));
    CHECK((pipe.freed == std::vector<int>{0, 0, 1, 0}));
}

// KV rows of several slots as token ids: row p of a slot is valid for a prompt when it holds that prompt's token p.
struct FakeKv {
    std::vector<std::vector<int>> rows;
    std::vector<int> mapped;
    int copies = 0;
    FakeKv(int slots, int len) : rows((size_t)slots, std::vector<int>((size_t)len, -1)), mapped((size_t)slots, len) {}
    bool tp2() const { return false; }
    void release_slot_memory(int s) {
        mapped[(size_t)s] = 0;
        std::fill(rows[(size_t)s].begin(), rows[(size_t)s].end(), -1);
    }
    bool slot_prefix_mapped(int s, int n) const { return n <= mapped[(size_t)s]; }
    void copy_slot_prefix(int src, int dst, int n) {
        ++copies;
        std::copy_n(rows[(size_t)src].begin(), n, rows[(size_t)dst].begin());
    }
    void write(int s, const std::vector<int>& key, int from, int to) {
        for (int p = from; p < to; ++p) rows[(size_t)s][(size_t)p] = key[(size_t)p];
    }
    bool holds(int s, const std::vector<int>& key, int n) const {
        return std::equal(key.begin(), key.begin() + n, rows[(size_t)s].begin());
    }
};

static std::vector<int> prompt_of(int system_id, int system_len, int tail_id, int tail_len) {
    std::vector<int> t((size_t)system_len, system_id);
    t.insert(t.end(), (size_t)tail_len, tail_id);
    return t;
}

static void test_share_prefix() {
    CHECK(nc_share_prefix_enabled(nullptr) && nc_share_prefix_enabled("1") && nc_share_prefix_enabled("00"));
    CHECK(!nc_share_prefix_enabled("0"));
    auto make = [](int n) {
        Slot::List l;
        for (int i = 0; i < n; ++i) l.push_back(std::make_unique<Slot>(true, 64));
        return l;
    };
    const auto A = prompt_of(7, 10, 1, 4), B = prompt_of(7, 10, 2, 4), other = prompt_of(8, 10, 3, 4);
    const std::vector<int> sys(A.begin(), A.begin() + 10);
    // A busy source serves another slot; the taker becomes a source itself.
    {
        auto l = make(3);
        FakeKv kv(3, 32);
        l[0]->reserve();
        CHECK(Slot::find_source(l, 1, B, false).slot == -1);
        kv.write(0, A, 0, 14);
        l[0]->cache.record_checkpoint(sys, false, 8, 42);
        const auto src = Slot::find_source(l, 1, B, false);
        CHECK(src.slot == 0 && src.len == 10 && src.wait < 0);
        CHECK(Slot::find_source(l, 1, B, true).slot == -1);        // checkpoint without MTP state
        CHECK(Slot::find_source(l, 1, other, false).slot == -1);
        CHECK(Slot::find_source(l, 1, sys, false).slot == -1);     // one token must remain to compute
        CHECK(Slot::take_prefix(l, kv, 1, src, B, false) && kv.holds(1, B, 10));
        int snap = 0;
        const auto m = l[1]->cache.match_and_prepare(B, false, &snap);
        CHECK(m.matched_len == 10 && snap == 42);
        l[0]->cache.invalidate_all();
        CHECK(Slot::find_source(l, 2, A, false).slot == 1);
        CHECK(Slot::find_source(l, 1, B, false).slot == -1);       // own prefix is as long
    }
    // Refusals leave the slot's own prefix alone.
    {
        auto l = make(2);
        FakeKv kv(2, 32);
        l[0]->cache.record_checkpoint(sys, false, 8, 42);
        l[1]->cache.record_checkpoint({7, 7}, false, 8, 5);
        const auto src = Slot::find_source(l, 1, B, false);
        for (int unmapped : {0, 1}) {
            kv.mapped = {32, 32};
            kv.mapped[(size_t)unmapped] = 9;
            CHECK(!Slot::take_prefix(l, kv, 1, src, B, false));
        }
        kv.mapped = {32, 32};
        l[0]->cache.invalidate_all();                              // source gone since the search
        CHECK(!Slot::take_prefix(l, kv, 1, src, B, false));
        CHECK(kv.copies == 0 && l[1]->cache.reusable_len(B) == 2);
        Slot::List off;
        off.push_back(std::make_unique<Slot>(true, 64));
        off.push_back(std::make_unique<Slot>(false, 0));
        off[0]->cache.record_checkpoint(sys, false, 8, 42);
        CHECK(Slot::find_source(off, 1, B, false).slot == -1);     // cache off
    }
    // Same prefix in computation: wait, unless it is no use; a request that ends or gives up releases the others.
    {
        auto l = make(2);
        uint64_t clock = 0;
        l[0]->reserve();
        l[0]->computing = sys;
        CHECK(Slot::find_source(l, 1, B, false).wait == 0 && Slot::find_source(l, 0, A, false).wait < 0);
        CHECK(Slot::find_source(l, 1, B, true).wait < 0 && Slot::find_source(l, 1, other, false).wait < 0);
        CHECK(Slot::find_source(l, 1, sys, false).wait < 0);
        l[0]->computing_spec = true;
        CHECK(Slot::find_source(l, 1, B, true).wait == 0);
        l[0]->finish(clock, true);
        CHECK(Slot::find_source(l, 1, B, true).wait < 0);
    }
    // Slot choice: a shared system prompt is no reason to push a conversation out, its continuation still is.
    {
        auto l = make(2);
        uint64_t clock = 0;
        l[0]->cache.record_checkpoint(sys, false, 8, 1);
        l[0]->cache.set_live(A, false);
        l[0]->finish(clock, true);
        auto next = A;
        next.push_back(9);
        CHECK(Slot::pick(l, B) == 0 && Slot::pick(l, B, 10) == 1);
        CHECK(Slot::pick(l, next, 10) == 0);
        CHECK(Slot::pick(l, next, 15) == 0);                       // breakpoint placed behind the last turn
        l[1]->reserve();
        CHECK(Slot::pick(l, B, 10) == 0);
    }
    // Memory: the source goes last, but it does go.
    {
        auto l = make(3);
        FakeKv kv(3, 32);
        uint64_t clock = 0;
        for (int i = 0; i < 3; ++i) {
            l[(size_t)i]->cache.set_live({i, i}, false);
            l[(size_t)i]->finish(clock, true);
        }
        l[2]->reserve();
        l[2]->awaiting_admission = false;
        CHECK(Slot::reclaim(l, kv, 0) && kv.mapped[1] == 0 && kv.mapped[0] == 32);
        CHECK(Slot::reclaim(l, kv, 0) && kv.mapped[0] == 0 && !Slot::reclaim(l, kv, 0));
    }
}

// Requests that start, write, end, abort and lose their memory in random order: what a slot reuses, copied or its own,
// is always its own prompt.
static void test_share_prefix_random() {
    constexpr int kSlots = 5, kLen = 64;
    uint32_t x = 1;
    auto rnd = [&](int n) {
        x = x * 1664525u + 1013904223u;
        return (int)((x >> 8) % (uint32_t)n);
    };
    Slot::List l;
    for (int i = 0; i < kSlots; ++i) l.push_back(std::make_unique<Slot>(true, 24)); // three checkpoints
    FakeKv kv(kSlots, kLen);
    std::vector<std::vector<int>> run((size_t)kSlots);
    uint64_t clock = 0;
    long shared = 0, wrong = 0;
    for (int it = 0; it < 200000; ++it) {
        const int op = rnd(8);
        if (op < 4) {
            const int sys_len = 8 + 8 * rnd(3);
            const auto key = prompt_of(rnd(3), sys_len, 10 + rnd(4), 1 + rnd(12));
            const bool spec = rnd(4) == 0;
            const int s = Slot::pick(l, key, sys_len);
            if (s < 0) continue;
            auto& me = *l[(size_t)s];
            me.reserve();
            me.awaiting_admission = false;
            kv.mapped[(size_t)s] = kLen;
            const auto src = Slot::find_source(l, s, key, spec);
            if (src.slot >= 0) {
                if (!Slot::take_prefix(l, kv, s, src, key, spec)) ++wrong;
                ++shared;
            }
            int snap = 0;
            const auto m = me.cache.match_and_prepare(key, spec, &snap);
            if (src.slot >= 0 && m.matched_len != src.len) ++wrong;
            if (!kv.holds(s, key, m.matched_len)) ++wrong;
            if (m.kind == LineagePrefixCache<int>::MatchKind::Snapshot && snap != m.matched_len) ++wrong;
            int at = m.matched_len;
            const int stop = rnd(5) == 0 ? rnd(sys_len) : kLen;    // aborted while computing the system prompt
            if (sys_len > at) {
                kv.write(s, key, at, std::min(sys_len, std::max(at, stop)));
                if (stop < sys_len) {
                    me.cache.invalidate_all();
                    me.finish(clock, true);
                    continue;
                }
                me.cache.record_checkpoint(std::vector<int>(key.begin(), key.begin() + sys_len), spec, 8, sys_len);
                at = sys_len;
            }
            kv.write(s, key, at, (int)key.size());
            me.cache.record_checkpoint(key, spec, 8, (int)key.size());
            run[(size_t)s] = key;
        } else if (op < 7) {
            const int s = rnd(kSlots);
            auto& me = *l[(size_t)s];
            if (!me.busy) continue;
            auto& t = run[(size_t)s];
            if ((int)t.size() < kLen && rnd(3)) {
                t.push_back(20 + rnd(5));
                kv.write(s, t, (int)t.size() - 1, (int)t.size());
                continue;
            }
            if (rnd(4) == 0) me.cache.invalidate_all();
            else me.cache.set_live(t, false);
            me.finish(clock, true);
        } else if (rnd(10) == 0) {
            (void)Slot::reclaim(l, kv, rnd(kSlots + 1) - 1);
        }
    }
    CHECK(wrong == 0);
    CHECK(shared > 1000 && kv.copies == shared);
}

// Two ranks that stop where they are told to always stop at the same block, whatever moment the client leaves.
static void test_rank_abort() {
    CHECK(!*NcRankAbort({}).rank(0) && !*NcRankAbort({}).rank(1));
    int stopped = 0;
    for (int round = 0; round < 2000; ++round) {
        std::atomic<int> asked{0};
        const int leave = 1 + round % 60;
        const std::function<bool()> gone = [&] { return ++asked >= leave; }; // turns true between two questions
        NcRankAbort both(gone);
        int blocks[2] = {0, 0};
        auto run = [&](int r) {
            for (; blocks[r] < 40; ++blocks[r]) if ((*both.rank(r))()) return;
        };
        std::thread other([&] { run(1); });
        run(0);
        other.join();
        CHECK(blocks[0] == blocks[1] && blocks[0] == std::min(leave - 1, 40));
        stopped += blocks[0] < 40;
    }
    CHECK(stopped > 0);
}

static void test_reserve() {
    // The requester can be cancelled after just one TP rank mapped its KV.
    {
        struct Pair {
            FakeRank a{1000, {0, 300}}, b{1000, {0, 600}};
            bool tp2() const { return true; }
            bool slot_memory_fits(int slot, int tokens) {
                return nc_reserve_all_ranks(2, [&](int r) { return (r ? b : a).fits(slot, tokens); },
                                            [] { return false; });
            }
            void release_slot_memory(int slot) { a.mapped[slot] = b.mapped[slot] = 0; }
        } pipe;
        Slot::List slots;
        slots.push_back(std::make_unique<Slot>(false, 0));
        auto& slot = *slots.front();
        uint64_t clock = 0;
        slot.reserve();
        slot.awaiting_admission = false;
        CHECK(!slot.try_map(pipe, 0, 500));
        CHECK(pipe.a.mapped[0] == 500 && pipe.b.mapped[0] == 0);
        slot.finish(clock, false);
        CHECK(clock == 0 && Slot::reclaim(slots, pipe));
        CHECK(pipe.a.used() == 300 && pipe.b.used() == 600);
        CHECK(!Slot::reclaim(slots, pipe));
    }
    // Room on both ranks: no make_room.
    {
        FakeRank a{1000, {0, 0, 0}}, b{1000, {0, 0, 0}};
        int rooms = 0;
        const bool ok = nc_reserve_all_ranks(2, [&](int r) { return (r ? b : a).fits(0, 500); }, [&] { ++rooms; return false; });
        CHECK(ok && rooms == 0 && a.mapped[0] == 500 && b.mapped[0] == 500);
    }
    // Rank 1 is short (the ranks can drift by rounding); every iteration asks both ranks.
    {
        FakeRank a{1000, {0, 300, 0}}, b{1000, {0, 600, 0}};
        int rooms = 0;
        const bool ok = nc_reserve_all_ranks(
            2, [&](int r) { return (r ? b : a).fits(0, 500); },
            [&] {
                ++rooms;
                if (a.mapped[1] == 0 && b.mapped[1] == 0) return false;
                a.mapped[1] = b.mapped[1] = 0;                    // idle slot 1 released on both ranks
                return true;
            });
        CHECK(ok && rooms == 1);
        CHECK(a.calls == 2 && b.calls == 2);                      // no short-circuit past a failing rank
        CHECK(a.mapped[0] == 500 && b.mapped[0] == 500);
    }
    // Nothing to free: fail-closed, and rank 1 was still asked after rank 0 failed.
    {
        FakeRank a{1000, {0, 900, 0}}, b{1000, {0, 900, 0}};
        int order = 0, rank0_seen = -1, rank1_seen = -1;
        const bool ok = nc_reserve_all_ranks(
            2,
            [&](int r) {
                (r ? rank1_seen : rank0_seen) = order++;
                return (r ? b : a).fits(2, 200);
            },
            [] { return false; });
        CHECK(!ok && rank0_seen == 0 && rank1_seen == 1);
    }
    // A make_room that claims progress but frees nothing cannot loop forever.
    {
        FakeRank a{10, {0}}, b{10, {0}};
        long rooms = 0;
        const bool ok = nc_reserve_all_ranks(2, [&](int r) { return (r ? b : a).fits(0, 50); }, [&] { ++rooms; return true; });
        CHECK(!ok && rooms == (1 << 16));
    }
    // One rank only (single GPU) behaves like the plain check.
    {
        FakeRank a{100, {0}};
        CHECK(nc_reserve_all_ranks(1, [&](int) { return a.fits(0, 100); }, [] { return false; }));
        CHECK(!nc_reserve_all_ranks(1, [&](int) { return a.fits(0, 101); }, [] { return false; }));
    }
}

static void test_exl3_wide_rows() {
    // Nano 95B at the default strip size. The old 32K sweep held a single
    // accumulator per token. Ordered reduction needs all ten BF16 outputs.
    constexpr size_t arena = 256782336;  // 2048-row GDP projection, convolution and WY scratch
    constexpr size_t latent_rows = 2048 * 10;
    constexpr size_t per_row = 10 * (768 * 2 + 4 + 4);
    CHECK(nc_exl3_wide_rows(32768, arena, latent_rows, 768, 10) == 16384);
    CHECK(nc_exl3_wide_rows(8192, arena, latent_rows, 768, 10) == 8192);
    CHECK(nc_exl3_wide_rows(8191, arena, latent_rows, 768, 10) == 6144);
    CHECK(nc_exl3_wide_rows(32768, 8192 * per_row, 8192, 768, 10) == 8192);
    CHECK(nc_exl3_wide_rows(32768, 8192 * per_row - 1, 8192, 768, 10) == 6144);
    CHECK(nc_exl3_wide_rows(32768, 8192 * per_row, 8191, 768, 10) == 6144);
    CHECK(nc_exl3_wide_rows(32768, 2048 * per_row - 1, 8192, 768, 10) == 0);
    CHECK(nc_exl3_wide_rows(32768, arena, 2047, 768, 10) == 0);
    CHECK(nc_exl3_wide_rows(32768, arena, latent_rows, 0, 10) == 0);
    CHECK(nc_exl3_wide_rows(32768, arena, latent_rows, 768, 0) == 0);
    CHECK(nc_exl3_wide_rows(2048, arena, latent_rows, 768, 32) == 2048);
    CHECK(nc_exl3_wide_rows(2047, arena, latent_rows, 768, 10) == 0);
    bool rejected = false;
    try { (void)nc_exl3_wide_rows(32768, arena, latent_rows, 768, 33); }
    catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);  // the existing kernel owns at most 32 routes
}

// Slot-mode scratch: sized at load for the largest forward a request can run, never grown later.
static void test_scratch_sizing() {
    // Same rule as the pipeline's prefill step.
    CHECK(nc_prefill_step(0, 0, false, false) == 1024);
    CHECK(nc_prefill_step(0, 0, false, true) == 4096);
    CHECK(nc_prefill_step(0, 0, true, true) == 2048);
    CHECK(nc_prefill_step(0, 0, false, false, /*exl3=*/true) == 2048);  // resident EXL3 on one GPU or --pp
    CHECK(nc_prefill_step(0, 0, false, true, true) == 4096);
    CHECK(nc_prefill_step(0, 512, false, false, true) == 512);
    CHECK(nc_prefill_step(0, 512, false, true) == 512);
    CHECK(nc_prefill_step(0, 8192, false, true) == 4096);
    CHECK(nc_prefill_step(0, 8192, true, false) == 2048);
    CHECK(nc_prefill_step(16384, 512, false, true) == 16384);   // XE_NC_PREFILL_CHUNK wins
    // Worst case over prefill chunk, MTP catch-up (64 hidden states) and a shared / verify step (16 rows).
    CHECK(nc_slot_scratch_rows(4096, 64, 16) == 4096);
    CHECK(nc_slot_scratch_rows(32, 64, 16) == 64);
    CHECK(nc_slot_scratch_rows(8, 0, 16) == 16);
    // The wide sweep runs 2048-row strips even with --prefill-chunk 512 / XE_NC_PREFILL_CHUNK=256.
    CHECK(nc_slot_scratch_rows(512, 64, 16, true) == kNcWideStrip);
    CHECK(nc_slot_scratch_rows(256, 64, 16, true) == 2048);
    CHECK(nc_slot_scratch_rows(4096, 64, 16, true) == 4096);
    CHECK(nc_slot_scratch_rows(512, 64, 16, false) == 512);
    const uint64_t GiB = 1ULL << 30, MiB = 1ULL << 20;
    // Reserve after the experts: the driver margin once, plus the buffers the load allocates after the experts.
    CHECK(nc_slot_vram_reserve(GiB, 0) == GiB);
    CHECK(nc_slot_vram_reserve(2 * GiB, 61 * MiB) == 2 * GiB + 61 * MiB);
    // One GPU: one 512-entry int32 slot map per MoE layer and the 64-byte position buffer.
    CHECK(nc_slot_after_experts_bytes(0, 512, false, 3072, 768, 4096) == 64);
    CHECK(nc_slot_after_experts_bytes(33, 512, false, 3072, 768, 4096) == 33ULL * 2048 + 64);
    // Nano on --tp 2: two 4096-row all-reduce slots of max(3072 BF16, 768 F32) = 6144 B, the INT8 pack of
    // 4096 x 3072 B plus 4096 F32 scales, 64 B flags, 256 B sync word, two 16 B peer tables: ~60 MiB.
    const uint64_t peer = 2ULL * 4096 * 6144 + (4096ULL * 3072 + 4096 * 4) + 64 + 256 + 16 + 16;
    CHECK(nc_slot_after_experts_bytes(33, 512, true, 3072, 768, 4096) == 33ULL * 2048 + 64 + peer);
    CHECK(peer < 61 * MiB);
    // The load error names what to lower.
    const std::string e = nc_slots_residency_error(16, false, true, 20.5, 19.75);
    CHECK(e.find("20.50 GiB") != std::string::npos && e.find("19.75 GiB") != std::string::npos);
    for (const char* knob : {"--max-seq", "XE_NC_KV_POOL_TOKENS", "--max-concurrent", "--mtp-k 0"}) {
        CHECK(e.find(knob) != std::string::npos);
    }
}

// The slots' KV layout: every array of a slot in one range, in 128-token blocks.
static void test_kv_layout() {
    const uint64_t MiB = 1ULL << 20, page = 2 * MiB;
    // Nano: 8 DSA layers (FP8 KV 528 B, indexer keys 128 B, key scales 4 B), MTP (BF16 KV 1024 B, 128, 4).
    std::vector<uint64_t> rows;
    for (int l = 0; l < 8; ++l) rows.insert(rows.end(), {528, 128, 4});
    const NcKvLayout no_mtp = nc_kv_layout(rows);
    rows.insert(rows.end(), {1024, 128, 4});
    const NcKvLayout lay = nc_kv_layout(rows);
    CHECK(no_mtp.row_sum() == 8 * 660);
    CHECK(lay.row_sum() == 8 * 660 + 1156);
    CHECK(lay.block == 128ULL * (8 * 660 + 1156));
    // Every array of every block starts 512-byte aligned.
    for (size_t a = 0; a < rows.size(); ++a) CHECK(lay.off[a] % 512 == 0);
    CHECK(lay.bytes_for(0) == 0 && lay.bytes_for(1) == lay.block && lay.bytes_for(128) == lay.block &&
          lay.bytes_for(129) == 2 * lay.block);
    // An array of its own (block = 128 * row) is addressed exactly as [max_seq, row].
    for (uint64_t row : {4ULL, 128ULL, 528ULL, 1024ULL}) {
        for (int pos : {0, 1, 127, 128, 129, 4095, 32767, 1048575}) CHECK(nc_kv_off(pos, 128 * row, row) == (uint64_t)pos * row);
    }
    // In the grouped range the arrays never overlap and every row stays inside bytes_for(pos + 1).
    {
        const int T = 1000;
        std::vector<uint8_t> owner(lay.bytes_for(T), 0xFF);
        bool overlap = false, outside = false;
        for (int pos = 0; pos < T; ++pos) {
            for (size_t a = 0; a < rows.size(); ++a) {
                const uint64_t at = lay.off[a] + nc_kv_off(pos, lay.block, rows[a]);
                if (at + rows[a] > lay.bytes_for(pos + 1)) outside = true;
                for (uint64_t b = 0; b < rows[a]; ++b) {
                    overlap = overlap || owner[at + b] != 0xFF;
                    owner[at + b] = (uint8_t)a;
                }
            }
        }
        CHECK(!overlap && !outside);
    }
    // Fail-closed rows.
    bool threw = false;
    try { (void)nc_kv_layout({528, 6}); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // The pool guarantee: pool_tokens tokens fit in the pool's pages however the slots split them.
    {
        const int slots = 16, T = 32768;
        const uint64_t pool_tokens = (uint64_t)T * slots;
        const uint64_t chunks = nc_kv_pool_bytes(pool_tokens, lay, slots, page) / page;
        uint32_t x = 12345;
        for (int trial = 0; trial < 2000; ++trial) {
            uint64_t left = pool_tokens, used = 0;
            for (int s = 0; s < slots; ++s) {
                x = x * 1664525u + 1013904223u;
                const uint64_t t = (s == slots - 1) ? std::min<uint64_t>(left, T) : std::min<uint64_t>({left, (uint64_t)T, x % (T + 1)});
                left -= t;
                used += nc_kv_slot_pages(lay, (int)t, page);
            }
            CHECK(used <= chunks);
        }
        // Every slot full at once (the default pool of a 32K context).
        CHECK((uint64_t)slots * nc_kv_slot_pages(lay, T, page) <= chunks);
    }
    // Pages of 16 full 32K slots, separate arrays (each rounded to 2 MiB) vs one range per slot.
    auto separate = [&](const std::vector<uint64_t>& r, int T) {
        uint64_t p = 0;
        for (uint64_t row : r) p += ((uint64_t)T * row + page - 1) / page;
        return p;
    };
    std::vector<uint64_t> rows_no_mtp(rows.begin(), rows.begin() + 24);
    CHECK(16 * separate(rows_no_mtp, 32768) == 1536);              // 3.00 GiB (--mtp-k 0)
    CHECK(16 * nc_kv_slot_pages(no_mtp, 32768, page) == 1328);       // 2.59 GiB: 416 MiB less
    CHECK(16 * separate(rows, 32768) == 1840);                       // 3.59 GiB (MTP on)
    CHECK(16 * nc_kv_slot_pages(lay, 32768, page) == 1616);          // 3.16 GiB: 448 MiB less
}

// The wide 3-tier prefill adds experts with float atomics (scheduling-dependent bits): it must not run when every
// expert is in VRAM, so a serial run and a shared batch take the same chunked prefill.
static void test_wide_prefill_gate() {
    // nc_wide_sweep_enabled(tier_active, all_vram, slots, env_off, env_force)
    CHECK(nc_wide_sweep_enabled(true, false, 1, false, false));     // one slot, experts stream: the sweep pays
    CHECK(!nc_wide_sweep_enabled(true, true, 1, false, false));     // all in VRAM: chunked, exact
    CHECK(!nc_wide_sweep_enabled(true, false, 2, false, false));    // several slots, even streaming: chunked, exact
    CHECK(!nc_wide_sweep_enabled(true, false, 16, false, false));
    CHECK(nc_wide_sweep_enabled(true, true, 1, false, true));       // XE_NC_WIDE_PREFILL=1 forces it
    CHECK(nc_wide_sweep_enabled(true, false, 16, false, true));     // ... also with slots (no exactness then)
    CHECK(!nc_wide_sweep_enabled(true, false, 1, true, false));     // XE_NC_NO_WIDE_PREFILL=1
    CHECK(!nc_wide_sweep_enabled(true, false, 1, true, true));      // "never" wins over "force"
    CHECK(!nc_wide_sweep_enabled(false, false, 1, false, true));    // no 3-tier pool

    // EXL3 on one GPU reduces in router order: also with several slots, still not with every expert in VRAM.
    CHECK(nc_wide_sweep_enabled(true, false, 16, false, false, NcWideReduce::Ordered));
    CHECK(!nc_wide_sweep_enabled(true, true, 1, false, false, NcWideReduce::Ordered));
    CHECK(!nc_wide_sweep_enabled(true, false, 16, true, false, NcWideReduce::Ordered));
    // EXL3 across ranks has no reduction for the sweep: never, not even forced.
    CHECK(!nc_wide_sweep_enabled(true, false, 1, false, false, NcWideReduce::None));
    CHECK(!nc_wide_sweep_enabled(true, false, 1, false, true, NcWideReduce::None));

    // nc_use_wide_prefill(every_stage_enabled, ep_mode, rem_toks, scratch_rows)
    CHECK(nc_use_wide_prefill(true, false, 4096));
    CHECK(!nc_use_wide_prefill(false, false, 4096));                // one stage disabled: no rank runs it
    CHECK(!nc_use_wide_prefill(true, false, 2048));                 // short prompts: chunked
    CHECK(nc_use_wide_prefill(true, false, 2049));
    CHECK(!nc_use_wide_prefill(true, true, 32768));                 // pure --ep
    // A frozen slot-mode scratch smaller than one 2048-row strip rules the sweep out, on every rank alike.
    CHECK(nc_use_wide_prefill(true, false, 4096, 0));               // nothing frozen: grows on demand
    CHECK(nc_use_wide_prefill(true, false, 4096, 2048));            // frozen with a whole strip
    CHECK(!nc_use_wide_prefill(true, false, 4096, 512));            // --prefill-chunk 512 frozen
}

// INT8 P2P prompt collectives only when asked (or by default without the flag); BF16 matches the host relay.
static void test_tp_collective_dtype() {
    CHECK(nc_tp_i8_collectives(nullptr, -1));   // no flag, no env: INT8 as before
    CHECK(!nc_tp_i8_collectives(nullptr, 0));   // --tp-collective-dtype bf16
    CHECK(nc_tp_i8_collectives(nullptr, 1));    // --tp-collective-dtype int8
    CHECK(nc_tp_i8_collectives("", 0) == false);
    CHECK(!nc_tp_i8_collectives("0", 1));       // XE_NC_TP_I8_AR wins
    CHECK(!nc_tp_i8_collectives("off", -1));
    CHECK(nc_tp_i8_collectives("1", 0));
}

int main() {
    test_mtp_append();
    test_mtp_sync_boundaries();
    test_mtp_fp8_projection();
    test_forward_replay_key();
    test_verify_chains();
    test_verify_gather();
    test_widen_topk_rows();
    test_verify_slices();
    test_tp_collective_dtype();
    test_wide_prefill_gate();
    test_exl3_wide_rows();
    test_scratch_sizing();
    test_chunks();
    test_draft_policy();
    test_sampled_proposal_gate();
    test_config_gate();
    test_slot_reclaim();
    test_share_prefix();
    test_share_prefix_random();
    test_rank_abort();
    test_reserve();
    test_kv_layout();
    if (g_fail) {
        std::fprintf(stderr, "test_nemochonk_slot_rows_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_slot_rows_cpu: PASS\n");
    return 0;
}
