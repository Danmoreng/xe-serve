// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual B70 check: compare every committed logit against single-token
// decode, including after a rejected suffix in either slot. The MTP proposal
// is compared separately against the serial proposer over the entire vocabulary.
// Usage: check_nemochonk_pair_gpu <model_dir> <kernel_dir> [rounds] [first_length] [second_length] [gaps]
// Build with cmake --build build --target check_nemochonk_pair_gpu.
// The default test fills the hidden-state buffer during rejected speculation.
// Add "gaps" after the lengths to resume proposals after 5 or 8 skipped rounds.
// Also try 48 4088 32758 and 60 24568 131050 to cross indexer boundaries.
// Use a tiered EXL3 model with its native MTP head and the same projection
// for single and shared proposals. Run without speculative head overrides.

#include "nemochonk_model.hpp"
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace xe2;
using Row = NemoChonkTopKRow;
using Ids = std::vector<int32_t>;
using Logits = std::vector<float>;

static Ids tokens(int seed, int n) {
    Ids t(n);
    uint32_t x = 77777u + 977u * seed;
    for (auto& v : t) {
        x = x * 1664525u + 1013904223u;
        v = (int32_t)(1000 + (x >> 8) % 20000);
    }
    return t;
}

struct Round {
    int width[2], keep[2];
};

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
    const bool gaps = argc == 7 && std::strcmp(argv[6], "gaps") == 0;
    check(argc >= 3 && (argc <= 6 || gaps), "expected model, kernels, optional rounds, lengths and gaps");
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 156;
    const int len[] = {argc > 4 ? std::atoi(argv[4]) : 73, argc > 5 ? std::atoi(argv[5]) : 176};
    check(rounds >= (gaps ? 20 : 8) && rounds <= 256, "round count out of range");
    std::vector<Round> plan;
    int total[2]{}, width_counts[5]{}, rollbacks = 0;
    // Start with full rejection and full acceptance. Then cycle through
    // (2,2), (1,2), (2,1) and (1,1) while alternating batch order.
    for (int i = 0; i < rounds; ++i) {
        Round r{};
        for (int s : {0, 1}) {
            r.width[s] = 2 - (i < 2 ? 0 : ((i - 2) >> s) & 1);
            if (gaps && i >= 2) r.width[s] = i % (s ? 9 : 6) == 0 ? 2 : 1;
            r.keep[s] = i == 0 ? 1 : (i == 1 ? r.width[s] : 1 + ((i + 3 * s + i / 5) % r.width[s]));
            total[s] += r.keep[s];
            rollbacks += r.keep[s] < r.width[s];
        }
        ++width_counts[r.width[0] + r.width[1]];
        plan.push_back(r);
    }
    NemoChonkPipelineOptions po;
    po.model.kernel_dir = argv[2];
    po.model.max_seq_len = 409600;
    po.model.prefill_chunk = 2048;
    po.model.slots = 2;
    po.model.rollback = true;
    po.host_budget_bytes = 24ULL << 30;
    for (int s : {0, 1}) check(len[s] > 4 && len[s] < po.model.max_seq_len - total[s] - 1, "invalid length");
    NemoChonkPipeline p(argv[1], po);
    check(p.has_mtp(), "missing MTP");
    Ids prompt[2], seq[2], hist[2];
    std::vector<Logits> ref[2];
    std::vector<Row> proposal[2];
    std::vector<Logits> draft_ref[2];
    auto fill = [&] {
        for (int s : {0, 1}) {
            prompt[s] = tokens(s, len[s]);
            seq[s] = tokens(s + 50, total[s] + 1);
            hist[s] = prompt[s];
            p.activate_slot(s);
            p.reset();
            p.prefill_from(prompt[s], 0, po.model.prefill_chunk, nullptr, true);
        }
    };
    fill();
    for (int s : {0, 1}) {
        p.activate_slot(s);
        ref[s].resize(total[s]);
        proposal[s].resize(rounds);
        draft_ref[s].resize(rounds);
        int i = 0;
        for (int a = 0; a < rounds; ++a) {
            for (int j = 0; j < plan[a].keep[s]; ++j, ++i) {
                hist[s].push_back(seq[s][i]);
                // Advance the reference MTP once per forced token. A single-row target
                // forward only keeps its own hidden state for the next proposal.
                {
                    Ids drafts;
                    std::vector<std::vector<int>> qi;
                    std::vector<Logits> qp;
                    auto take = [&](const Row& row, std::vector<int>&, Logits&) {
                        check(row.count > 0, "missing reference draft");
                        if (j == 0 && plan[a].width[s] == 2) {
                            proposal[s][a] = row;
                            p.read_last_logits_row(0, draft_ref[s][a]);
                        }
                        return row.idx[0];
                    };
                    const int n = p.mtp_propose_sampled_topk(hist[s], len[s] + i, 1, take, drafts, qi, qp);
                    check(n == 1, "short reference draft");
                }
                std::vector<Row> one;
                p.forward_topk({seq[s][i]}, len[s] + i, false, one);
                p.read_last_logits_row(0, ref[s][i]);
                check((int)ref[s][i].size() == p.config().vocab_size, "short reference row");
            }
        }
    }
    fill();
    int at[2]{}, mismatch = 0, draft_mismatch = 0, draft_top = 0, proposals = 0, top = 0;
    uint64_t ndiff = 0, checked = 0, draft_checked = 0;
    int wider_gathers = 0;
    float worst = 0;
    for (int a = 0; a < rounds; ++a) {
        const auto& r = plan[a];
        const int order[] = {a % 2, 1 - a % 2};
        std::vector<NemoChonkSlotDraft> ask;
        for (int s : order) {
            hist[s].push_back(seq[s][at[s]]);
            if (r.width[s] == 2) ask.push_back({s, &hist[s], len[s] + at[s]});
        }
        if (!ask.empty()) {
            std::vector<Row> q;
            std::vector<bool> ok;
            p.mtp_propose_slots(ask, q, ok);
            check(q.size() == ask.size() && ok.size() == ask.size(), "incomplete proposal batch");
            for (size_t j = 0; j < ask.size(); ++j) {
                int s = ask[j].slot;
                check(ok[j] && q[j].count > 0, "missing proposal");
                const auto& x = proposal[s][a];
                ++proposals;
                draft_top += q[j].idx[0] != x.idx[0];
                // An overflowing min-p gather may widen the batch to top-k.
                // Require identical full logits and common candidates, allowing only
                // extra candidates below the smaller gather's tail bound.
                const auto& expected = draft_ref[s][a];
                Logits got;
                p.read_last_logits_row((int)j, got);
                check((int)expected.size() == p.config().vocab_size && got.size() == expected.size(),
                      "incomplete proposal logits");
                for (float v : got) check(std::isfinite(v), "non-finite proposal logit");
                draft_checked += got.size();
                const int common = std::min(q[j].count, x.count);
                if (x.count != q[j].count) {
                    const Row& shorter = x.count == common ? x : q[j];
                    const Row& longer = x.count == common ? q[j] : x;
                    check(longer.val[common] <= shorter.tail_bound, "missing proposal above tail bound");
                    ++wider_gathers;
                }
                if (std::memcmp(expected.data(), got.data(), sizeof(float) * got.size()) ||
                    std::memcmp(x.val, q[j].val, sizeof(float) * common) ||
                    std::memcmp(x.idx, q[j].idx, sizeof(int) * common)) {
                    if (++draft_mismatch <= 5)
                        std::printf("draft round=%d slot=%d ref=%d/%.7g got=%d/%.7g\n",
                                    a, s, x.idx[0], x.val[0], q[j].idx[0], q[j].val[0]);
                }
            }
        }
        std::vector<NemoChonkSlotRow> rows;
        std::vector<Row> output;
        for (int s : order) for (int j = 0; j < r.width[s]; ++j)
            rows.push_back({s, j < r.keep[s] ? seq[s][at[s] + j] : 42 + j, len[s] + at[s] + j});
        p.forward_slots_topk(rows, output);
        check(rows.size() == output.size(), "wrong output size");
        int start = 0;
        for (int s : order) {
            for (int j = 0; j < r.keep[s]; ++j) {
                const auto& x = ref[s][at[s] + j];
                Logits got;
                p.read_last_logits_row(start + j, got);
                check(got.size() == x.size(), "incomplete logits");
                const auto before = ndiff;
                float delta = 0;
                for (size_t h = 0; h < x.size(); ++h) {
                    check(std::isfinite(x[h]) && std::isfinite(got[h]), "non-finite logits");
                    ndiff += std::memcmp(&x[h], &got[h], sizeof(float)) != 0;
                    delta = std::max(delta, std::abs(x[h] - got[h]));
                }
                checked += x.size();
                if (ndiff > before) {
                    worst = std::max(worst, delta);
                    top += (std::max_element(x.begin(), x.end()) - x.begin()) !=
                           (std::max_element(got.begin(), got.end()) - got.begin());
                    if (++mismatch <= 8)
                        std::printf("target round=%d width=%zu slot=%d row=%d pos=%d ndiff=%llu max=%g\n",
                                    a, rows.size(), s, start + j, len[s] + at[s] + j,
                                    (unsigned long long)(ndiff - before), delta);
                }
                if (j) hist[s].push_back(seq[s][at[s] + j]);
            }
            at[s] += r.keep[s];
            start += r.width[s];
        }
        for (int s : order)
            if (r.keep[s] < r.width[s]) p.rollback_slot(s, len[s] + at[s]);
    }
    check(width_counts[2] && width_counts[3] && width_counts[4] && rollbacks, "incomplete coverage");
    std::printf("rounds=%d widest=%d rollbacks=%d proposals=%d draft_diff=%d draft_argmax=%d rows=%d "
                "mismatch=%d argmax=%d ndiff=%llu checked=%llu max=%g\n", rounds, width_counts[4],
                rollbacks, proposals, draft_mismatch, draft_top, at[0] + at[1], mismatch, top,
                (unsigned long long)ndiff, (unsigned long long)checked, worst);
    std::printf("draft_checked=%llu wider_gathers=%d\n", (unsigned long long)draft_checked, wider_gathers);
    return mismatch || draft_mismatch;
} catch (const std::exception& e) {
    std::fprintf(stderr, "check failed: %s\n", e.what());
    return 2;
}
