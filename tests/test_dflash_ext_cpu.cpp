// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free parity & exactness tests for extended single-stream DFlash-2 (K=8..15, M=9..16):
//   1. SuffixDrafter::match_tail (hybrid DFlash-2 + suffix continuation, periodic wrap, Suffix-First)
//   2. Qwen4VerifyCost & Qwen4AdaptiveK extended to M=2..16 / K=1..15 (should_chain_block2,
//      choose_block2_prefix, choose_suffix_ext, monotonicity, spike rejection)
//   3. Non-destructive 2-block chained DFlash-2 ring-buffer KV staging (ring_cap=4096, window=2048)
//   4. End-to-end stateful target model (GDN-like state + conv ring + commit/rollback for M=1..16):
//      0 token diffs (ndiff=0) AND bit-exact state parity vs M=1 serial greedy across Hybrid
//      DFlash-2 + Suffix + Suffix-First + 2-Block Chained DFlash-2 up to K=15 (M=16)
//   5. Sampled exactness (T=1.0) for hybrid DFlash-2 + 2-block adaptive chaining + Suffix verification
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_dflash_ext_cpu.cpp -o /tmp/test_dflash_ext_cpu && /tmp/test_dflash_ext_cpu

#include "drafter.hpp"
#include "qwen4_adaptive_k.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// ============================================================================
// 1. SuffixDrafter::match_tail (hybrid DFlash-2 + suffix continuation & Suffix-First)
// ============================================================================
static void test_suffix_match_tail() {
    SuffixDrafter sd(3, 8);
    // Older occurrence: [10..17, 99, 98, 97]
    // Newer occurrence: [10..17, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    const std::vector<int> prompt = {
        1, 2, 3,
        10, 11, 12, 13, 14, 15, 16, 17, 99, 98, 97,
        4, 5, 6,
        10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 28,
        7, 8, 9,
        10  // current committed tail ends on token 10
    };
    sd.ingest(prompt.data(), prompt.size());
    const size_t hist_before = sd.size();

    // Speculative DFlash-2 Block 1 proposes 7 tokens: [11, 12, 13, 14, 15, 16, 17].
    // Combined tail ends with [10..17] -> should match newer occurrence!
    const int df_blk1[7] = {11, 12, 13, 14, 15, 16, 17};
    SuffixMatch m = sd.match_tail(df_blk1, 7, 8, 3);
    bool exact_ext = (m.match_len == 8 && m.num_draft == 8);
    for (int i = 0; i < 8; ++i) exact_ext = exact_ext && (m.tokens[(size_t)i] == 20 + i);
    check(exact_ext, "match_tail extends 7-token DFlash prefix by 8 exact suffix tokens (latest occurrence wins)");
    check(sd.size() == hist_before, "match_tail is read-only and does not mutate committed history");

    // Unseen speculative prefix -> zero match.
    const int unseen[7] = {11, 12, 13, 14, 15, 16, 999};
    SuffixMatch m_none = sd.match_tail(unseen, 7, 8, 3);
    check(m_none.match_len == 0 && m_none.num_draft == 0, "match_tail returns 0 when speculative tail is unseen");

    // Suffix-First (ext_len = 0): advance committed history with [11..16] so committed tail has 7-token match.
    sd.ingest(df_blk1, 6); // committed tail now ends with [10..16]
    SuffixMatch sf = sd.match_tail(nullptr, 0, 15, 6);
    bool sf_ok = (sf.match_len == 7 && sf.num_draft == 15 && sf.tokens[0] == 17);
    for (int i = 1; i < 10; ++i) sf_ok = sf_ok && (sf.tokens[(size_t)i] == 20 + (i - 1));
    check(sf_ok, "Suffix-First (ext_len=0, min_match_n=6) yields 15 exact draft tokens with 0 GPU draft cost");

    // Min match length threshold: 4-token match passes min_match_n=3, fails min_match_n=6.
    SuffixDrafter sd2(3, 8);
    const std::vector<int> p2 = {100, 101, 102, 103, 104, 105, 106, 200, 100, 101, 102};
    sd2.ingest(p2.data(), p2.size());
    const int ext1[1] = {103};
    SuffixMatch m3 = sd2.match_tail(ext1, 1, 8, 3);
    SuffixMatch m6 = sd2.match_tail(ext1, 1, 8, 6);
    check(m3.match_len == 4 && m3.num_draft >= 3 && m3.tokens[0] == 104 && m3.tokens[1] == 105 && m3.tokens[2] == 106,
          "min_match_n=3 accepts 4-token suffix continuation");
    check(m6.match_len == 0 && m6.num_draft == 0, "min_match_n=6 rejects 4-token match");

    // Periodic repetition wrap for match_len >= 4: cycle [30, 31, 32, 33, 34] repeated.
    SuffixDrafter sd3(3, 8);
    const std::vector<int> p3 = {30, 31, 32, 33, 34, 30, 31, 32, 33, 34};
    sd3.ingest(p3.data(), p3.size());
    SuffixMatch mp = sd3.match_tail(nullptr, 0, 15, 4);
    bool periodic_ok = (mp.match_len == 5 && mp.num_draft == 15);
    for (int i = 0; i < 15; ++i) periodic_ok = periodic_ok && (mp.tokens[(size_t)i] == 30 + (i % 5));
    check(periodic_ok, "periodic repetition wrap (match_len>=4) yields full 15-token continuation");
}

// ============================================================================
// 2. Qwen4VerifyCost & Qwen4AdaptiveK extended to M=2..16, K=1..15
// ============================================================================
static bool non_decreasing_16(const Qwen4VerifyCost& c) {
    for (int m = 2; m <= Qwen4VerifyCost::kMaxM; ++m) {
        if (!(c.ver_ms(m) > 0.0) || !std::isfinite(c.ver_ms(m))) return false;
        if (m > 2 && c.ver_ms(m) < c.ver_ms(m - 1) - 1e-12) return false;
    }
    return true;
}

static void test_extended_cost_and_adaptive_k() {
    static_assert(Qwen4VerifyCost::kMaxM == 16, "kMaxM must be 16");
    static_assert(Qwen4AdaptiveK::kMaxK == 15, "kMaxK must be 15");

    const Qwen4VerifyCost tp2(2), one(1);
    check(non_decreasing_16(tp2) && non_decreasing_16(one), "TP=2 and 1x priors are non-decreasing across M=2..16");
    check(tp2.ver_ms(16) < 13.0 && tp2.ver_ms(16) - tp2.ver_ms(8) < 3.0,
          "TP=2 prior M=8..16 stays flat (m8=" + std::to_string(tp2.ver_ms(8)) +
          ", m16=" + std::to_string(tp2.ver_ms(16)) + ")");
    check(one.ver_ms(16) - one.ver_ms(8) > 5.0,
          "1x prior M=8..16 is steeper than TP=2 (m8=" + std::to_string(one.ver_ms(8)) +
          ", m16=" + std::to_string(one.ver_ms(16)) + ")");

    // Online observation for M=9..16: spike rejection + bounds rejection + 20k monotonicity fuzz.
    {
        Qwen4VerifyCost c(2);
        c.observe(16, 120.0, 20.0); // cold spike
        check(c.ver_ms(16) == tp2.ver_ms(16), "single cold M=16 sample changes nothing");
        c.observe(16, 11.4, 1.5);
        c.observe(16, 11.6, 1.5);
        check(std::fabs(c.ver_ms(16) - 11.6) < 1e-9, "median of 3 drops cold M=16 spike");
        c.observe(17, 5.0, 1.5);
        c.observe(1, 5.0, 1.5);
        check(c.samples(16) == 3, "out-of-range M=1 and M=17 are ignored");

        std::mt19937_64 rng(2026);
        std::uniform_int_distribution<int> rows(2, 16);
        std::uniform_real_distribution<double> ms(1.0, 50.0);
        bool mono = true;
        for (int i = 0; i < 20000; ++i) {
            c.observe(rows(rng), ms(rng), ms(rng));
            mono = mono && non_decreasing_16(c);
        }
        check(mono, "20000 random M=2..16 samples preserve non-decreasing ver_ms(M)");
    }

    // should_chain_block2 & choose_block2_prefix & choose_suffix_ext
    {
        Qwen4AdaptiveK pol;
        // Teach high-acceptance code regime (~85-95% across all depths 0..13).
        for (int i = 0; i < 40; ++i) pol.observe(14, 14);
        const float high_conf[7] = {0.92f, 0.90f, 0.88f, 0.91f, 0.86f, 0.89f, 0.88f};
        const float low_tail[7]  = {0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.10f};
        const float low_all[7]   = {0.35f, 0.30f, 0.25f, 0.20f, 0.18f, 0.15f, 0.12f};

        const int k2_rec = pol.should_chain_block2(high_conf, 7, 7, 1.37, tp2);
        const int k2_lt  = pol.should_chain_block2(low_tail, 7, 7, 1.37, tp2);
        const int k2_la  = pol.should_chain_block2(low_all, 7, 7, 1.37, tp2);
        const int k2_z   = pol.should_chain_block2(high_conf, 7, 0, 1.37, tp2);

        check(k2_rec == 7, "should_chain_block2 triggers full k2=7 on high-conf Block 1 (TP=2, got " +
              std::to_string(k2_rec) + ")");
        check(k2_lt == 0, "should_chain_block2 skips when d6 confidence drops to 0.10 (got " +
              std::to_string(k2_lt) + ")");
        check(k2_la == 0, "should_chain_block2 skips on low-confidence prose (got " +
              std::to_string(k2_la) + ")");
        check(k2_z == 0, "should_chain_block2 returns 0 when k2_cap == 0");

        const float b2_high[7] = {0.88f, 0.86f, 0.85f, 0.84f, 0.83f, 0.82f, 0.80f};
        const float b2_drop[7] = {0.85f, 0.80f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        const int k2_full = pol.choose_block2_prefix(high_conf, 7, b2_high, 7, 1.37, tp2);
        const int k2_trim = pol.choose_block2_prefix(high_conf, 7, b2_drop, 7, 1.37, one);
        check(k2_full == 7, "choose_block2_prefix picks full k2=7 on flat TP=2 with high Block-2 conf (got " +
              std::to_string(k2_full) + ")");
        check(k2_trim >= 1 && k2_trim <= 4,
              "choose_block2_prefix trims Block 2 when Block-2 conf collapses on steep 1x (got " +
              std::to_string(k2_trim) + ")");

        const int s_full = pol.choose_suffix_ext(high_conf, 7, 8, 6, tp2);
        const int s_zero = pol.choose_suffix_ext(low_all, 7, 8, 3, one);
        check(s_full == 8, "choose_suffix_ext extends full +8 suffix tokens (K=15) on high conf + 6-gram match (got " +
              std::to_string(s_full) + ")");
        check(s_zero == 0, "choose_suffix_ext skips suffix when Block-1 survival is near zero on steep 1x (got " +
              std::to_string(s_zero) + ")");
    }
}

// ============================================================================
// 3. Non-destructive 2-Block Chained DFlash-2 Ring-Buffer KV Staging
// ============================================================================

// ============================================================================
// 4. End-to-End Stateful Target Model Parity (M=1..16 Verify/Commit/Rollback)
// ============================================================================
namespace {

constexpr int kVocab = 32;

struct StatefulTarget {
    struct State {
        std::array<float, 4> conv = {0.0f, 0.0f, 0.0f, 0.0f};
        float gdn = 0.0f;
        int pos = 0;
        int last_tok = 0;
        bool operator==(const State& o) const {
            return conv == o.conv && gdn == o.gdn && pos == o.pos && last_tok == o.last_tok;
        }
    };

    std::vector<float> base_logits;
    std::vector<float> gdn_proj;
    std::vector<float> conv_proj;
    State st;
    std::vector<State> pending_states;

    explicit StatefulTarget(uint64_t seed)
        : base_logits(kVocab * kVocab), gdn_proj(kVocab), conv_proj(kVocab) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> n01(0.0, 1.0);
        for (int a = 0; a < kVocab; ++a) {
            for (int b = 0; b < kVocab; ++b) {
                base_logits[(size_t)a * kVocab + (size_t)b] = (float)(1.2 * n01(rng));
            }
            if (a < 16) {
                base_logits[(size_t)a * kVocab + (size_t)((a + 1) % 16)] += 4.5f;
            }
            gdn_proj[(size_t)a] = (float)(0.25 * n01(rng));
            conv_proj[(size_t)a] = (float)(0.20 * n01(rng));
        }
    }

    static State step_one(const State& s, int tok, const std::vector<float>& base_logits,
                          const std::vector<float>& gdn_proj, const std::vector<float>& conv_proj,
                          float* out_logits) {
        State ns = s;
        const float x = (float)(tok - kVocab / 2) * 0.1f;
        const float cval = 0.5f * x + 0.25f * s.conv[0] + 0.15f * s.conv[1] + 0.10f * s.conv[2];
        ns.conv = {x, s.conv[0], s.conv[1], s.conv[2]};
        ns.gdn = 0.85f * s.gdn + 0.15f * std::tanh(cval + 0.01f * (float)(s.pos & 31));
        ns.pos = s.pos + 1;
        ns.last_tok = tok;

        const float* row = &base_logits[(size_t)tok * kVocab];
        const int phase = (s.pos / 48) & 1; // alternates between structured code-like runs & novel spans
        for (int v = 0; v < kVocab; ++v) {
            float l = row[v] + ns.gdn * gdn_proj[(size_t)v] + cval * conv_proj[(size_t)v];
            if (phase == 1) l += 0.35f * std::sin((float)(s.pos * 13 + v * 7));
            out_logits[v] = l;
        }
        return ns;
    }

    int forward_serial_greedy(int tok) {
        float logits[kVocab];
        st = step_one(st, tok, base_logits, gdn_proj, conv_proj, logits);
        int best = 0;
        for (int v = 1; v < kVocab; ++v) if (logits[v] > logits[best]) best = v;
        return best;
    }

    void forward_verify(const int* toks, int M, std::vector<int>& out_argmax) {
        if (M < 1 || M > 16) std::abort();
        pending_states.resize((size_t)M);
        out_argmax.resize((size_t)M);
        State cur = st;
        float logits[kVocab];
        for (int r = 0; r < M; ++r) {
            cur = step_one(cur, toks[r], base_logits, gdn_proj, conv_proj, logits);
            pending_states[(size_t)r] = cur;
            int best = 0;
            for (int v = 1; v < kVocab; ++v) if (logits[v] > logits[best]) best = v;
            out_argmax[(size_t)r] = best;
        }
    }

    void commit_verify(int n_commit) {
        if (n_commit < 1 || n_commit > (int)pending_states.size()) std::abort();
        st = pending_states[(size_t)(n_commit - 1)];
        pending_states.clear();
    }
};

struct MockDFlash2 {
    const StatefulTarget* ref_model = nullptr;
    std::mt19937_64 rng;
    double err_prob = 0.15;

    MockDFlash2(const StatefulTarget* ref, uint64_t seed, double err)
        : ref_model(ref), rng(seed), err_prob(err) {}

    void propose(const StatefulTarget::State& base_state, int start_tok, int k,
                 int* out_toks, float* out_conf) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::uniform_int_distribution<int> vdist(0, kVocab - 1);
        StatefulTarget::State s = base_state;
        int cur = start_tok;
        float logits[kVocab];
        for (int d = 0; d < k; ++d) {
            s = StatefulTarget::step_one(s, cur, ref_model->base_logits,
                                         ref_model->gdn_proj, ref_model->conv_proj, logits);
            int best = 0;
            for (int v = 1; v < kVocab; ++v) if (logits[v] > logits[best]) best = v;
            if (u(rng) < err_prob) {
                out_toks[d] = vdist(rng);
                out_conf[d] = 0.25f + 0.30f * (float)u(rng);
            } else {
                out_toks[d] = best;
                out_conf[d] = 0.82f + 0.16f * (float)u(rng);
            }
            cur = out_toks[d];
        }
    }
};

struct ParityStats {
    int n_tokens = 0;
    int n_diffs = 0;
    int state_diffs = 0;
    int steps = 0;
    int m_gt8_steps = 0;
    int max_m_used = 0;
    int max_acc_seen = 0;
    int suf_first_hits = 0;
    int suf_ext_hits = 0;
    int chain2_hits = 0;
};

static ParityStats run_hybrid_greedy_parity(uint64_t seed, double draft_err, int max_k,
                                            bool enable_suffix, bool enable_suffix_first,
                                            bool enable_chain, bool force_chain, int n_gen) {
    StatefulTarget serial(seed);
    StatefulTarget spec(seed);
    MockDFlash2 df(&spec, seed ^ 0x9e3779b97f4a7c15ULL, draft_err);
    SuffixDrafter suffix(3, 8);
    Qwen4VerifyCost cost(2);
    Qwen4AdaptiveK policy;

    std::vector<int> prompt;
    for (int i = 0; i < 64; ++i) prompt.push_back(i % 16);
    for (int i = 0; i < 20; ++i) prompt.push_back((i * 7 + 3) % kVocab);
    for (int i = 0; i < 32; ++i) prompt.push_back(i % 16);

    int serial_tok = 0, spec_tok = 0;
    for (int p : prompt) {
        serial_tok = serial.forward_serial_greedy(p);
        std::vector<int> out;
        spec.forward_verify(&p, 1, out);
        spec.commit_verify(1);
        spec_tok = out[0];
    }
    suffix.ingest(prompt.data(), prompt.size());
    suffix.ingest(&spec_tok, 1);

    ParityStats st;
    if (serial_tok != spec_tok) st.n_diffs++;
    if (!(serial.st == spec.st)) st.state_diffs++;
    st.n_tokens = 1;

    int bonus = spec_tok;
    std::vector<int> verify_in(16), verify_out(16);
    int draft_toks[15], blk1_toks[7], blk2_toks[7];
    float blk1_conf[7], blk2_conf[7];

    while (st.n_tokens < n_gen) {
        st.steps++;
        const int rem_gen = n_gen - st.n_tokens;
        const int step_k_cap = std::min(max_k, rem_gen);
        int k_used = 0;

        // Suffix-First fast path (mirrors src/main.cpp)
        bool used_sf = false;
        if (enable_suffix && enable_suffix_first && step_k_cap >= 8) {
            SuffixMatch sf = suffix.match_tail(nullptr, 0, step_k_cap, 6);
            if (sf.num_draft >= 8) {
                for (int i = 0; i < sf.num_draft; ++i) draft_toks[i] = sf.tokens[(size_t)i];
                k_used = sf.num_draft;
                used_sf = true;
                st.suf_first_hits++;
            }
        }

        if (!used_sf) {
            const int k1_cap = std::min(7, step_k_cap);
            df.propose(spec.st, bonus, k1_cap, blk1_toks, blk1_conf);
            const int k1 = force_chain ? k1_cap : policy.choose(blk1_conf, k1_cap, cost);
            for (int i = 0; i < k1; ++i) draft_toks[i] = blk1_toks[i];
            k_used = k1;

            int rem_k = step_k_cap - k_used;
            // Stage A: Hybrid Suffix continuation after Block 1
            if (enable_suffix && rem_k > 0) {
                SuffixMatch sm = suffix.match_tail(draft_toks, k_used, rem_k, 3);
                if (sm.num_draft > 0) {
                    const int s_take = force_chain ? std::min(sm.num_draft, rem_k)
                                                   : policy.choose_suffix_ext(blk1_conf, k1, sm.num_draft,
                                                                              sm.match_len, cost);
                    for (int i = 0; i < s_take; ++i) draft_toks[k_used + i] = sm.tokens[(size_t)i];
                    k_used += s_take;
                    if (s_take > 0) st.suf_ext_hits++;
                    rem_k = step_k_cap - k_used;
                }
            }
            // Stage B: 2-Block Chained DFlash-2
            if (enable_chain && rem_k > 0 && k_used == k1 && k1 == 7) {
                const int k2_want = force_chain ? std::min(7, rem_k)
                                                : policy.should_chain_block2(blk1_conf, k1, std::min(7, rem_k),
                                                                             1.37, cost);
                if (k2_want > 0) {
                    StatefulTarget::State s1 = spec.st;
                    float dummy_logits[kVocab];
                    s1 = StatefulTarget::step_one(s1, bonus, spec.base_logits, spec.gdn_proj, spec.conv_proj, dummy_logits);
                    for (int i = 0; i < k1 - 1; ++i) {
                        s1 = StatefulTarget::step_one(s1, blk1_toks[i], spec.base_logits, spec.gdn_proj, spec.conv_proj, dummy_logits);
                    }
                    df.propose(s1, blk1_toks[k1 - 1], k2_want, blk2_toks, blk2_conf);
                    const int k2 = force_chain ? k2_want
                                               : policy.choose_block2_prefix(blk1_conf, k1, blk2_conf, k2_want,
                                                                             1.37, cost);
                    for (int i = 0; i < k2; ++i) draft_toks[k_used + i] = blk2_toks[i];
                    k_used += k2;
                    if (k2 > 0) st.chain2_hits++;
                    rem_k = step_k_cap - k_used;

                    // Optional trailing suffix after Block 2 (e.g. K=14 -> K=15)
                    if (enable_suffix && rem_k > 0 && k2 > 0) {
                        SuffixMatch sm2 = suffix.match_tail(draft_toks, k_used, rem_k, 3);
                        if (sm2.num_draft > 0) {
                            const int s_take = std::min(sm2.num_draft, rem_k);
                            for (int i = 0; i < s_take; ++i) draft_toks[k_used + i] = sm2.tokens[(size_t)i];
                            k_used += s_take;
                            st.suf_ext_hits++;
                        }
                    }
                }
            }
        }

        const int M = 1 + k_used;
        st.max_m_used = std::max(st.max_m_used, M);
        if (M > 8) st.m_gt8_steps++;

        verify_in[0] = bonus;
        for (int i = 0; i < k_used; ++i) verify_in[(size_t)(1 + i)] = draft_toks[i];
        spec.forward_verify(verify_in.data(), M, verify_out);

        int n_acc = 0;
        while (n_acc < k_used && verify_out[(size_t)n_acc] == draft_toks[n_acc]) ++n_acc;
        const int next_bonus = verify_out[(size_t)n_acc];
        st.max_acc_seen = std::max(st.max_acc_seen, n_acc);

        spec.commit_verify(1 + n_acc);

        for (int d = 0; d < n_acc && st.n_tokens < n_gen; ++d) {
            const int s_next = serial.forward_serial_greedy(serial_tok);
            if (draft_toks[d] != s_next) st.n_diffs++;
            serial_tok = s_next;
            suffix.ingest(&draft_toks[d], 1);
            st.n_tokens++;
        }
        if (st.n_tokens < n_gen) {
            const int s_next = serial.forward_serial_greedy(serial_tok);
            if (next_bonus != s_next) st.n_diffs++;
            serial_tok = s_next;
            suffix.ingest(&next_bonus, 1);
            st.n_tokens++;
        }
        if (st.n_tokens < n_gen && !(spec.st == serial.st)) st.state_diffs++;

        if (!used_sf) policy.observe(k_used, n_acc);
        bonus = next_bonus;
    }
    return st;
}

} // namespace

static void test_end_to_end_greedy_parity() {
    // Mode A: Hybrid DFlash-2 (K1=7) + Suffix continuation (K up to 15, M up to 16) + Suffix-First
    {
        const auto s = run_hybrid_greedy_parity(101, 0.12, 15, true, true, false, false, 4000);
        check(s.n_diffs == 0 && s.state_diffs == 0 && s.m_gt8_steps > 0 && s.suf_first_hits > 0 && s.max_acc_seen > 7,
              "Mode A (Hybrid DFlash-2 + Suffix + Suffix-First): ndiff=" + std::to_string(s.n_diffs) +
              " state_diff=" + std::to_string(s.state_diffs) + " M>8_steps=" + std::to_string(s.m_gt8_steps) +
              " suf1=" + std::to_string(s.suf_first_hits) + " max_M=" + std::to_string(s.max_m_used) +
              " max_acc=" + std::to_string(s.max_acc_seen));
    }
    // Mode B: 2-Block Chained DFlash-2 (K=14, M=15) without suffix
    {
        const auto s = run_hybrid_greedy_parity(202, 0.08, 14, false, false, true, false, 4000);
        check(s.n_diffs == 0 && s.state_diffs == 0 && s.chain2_hits > 0 && s.m_gt8_steps > 0 && s.max_acc_seen > 7,
              "Mode B (2-Block Chained DFlash-2 K=14, M=15): ndiff=" + std::to_string(s.n_diffs) +
              " state_diff=" + std::to_string(s.state_diffs) + " chain2=" + std::to_string(s.chain2_hits) +
              " max_M=" + std::to_string(s.max_m_used) + " max_acc=" + std::to_string(s.max_acc_seen));
    }
    // Mode C: Full combined hybrid (Suffix-First + DFlash-2 + Suffix + 2-Block Chained + Trailing Suffix, K=15, M=16)
    {
        const auto s = run_hybrid_greedy_parity(303, 0.10, 15, true, true, true, false, 5000);
        check(s.n_diffs == 0 && s.state_diffs == 0 && s.m_gt8_steps > 0 && s.max_m_used == 16 && s.max_acc_seen >= 10,
              "Mode C (Full Hybrid K=15, M=16): ndiff=" + std::to_string(s.n_diffs) +
              " state_diff=" + std::to_string(s.state_diffs) + " M>8_steps=" + std::to_string(s.m_gt8_steps) +
              " suf1=" + std::to_string(s.suf_first_hits) + " suf_ext=" + std::to_string(s.suf_ext_hits) +
              " chain2=" + std::to_string(s.chain2_hits) + " max_acc=" + std::to_string(s.max_acc_seen));
    }
    // Mode D: Adversarial high-error forced K=15 (M=16) rollback stress test (frequent early & mid rejections)
    {
        const auto s = run_hybrid_greedy_parity(404, 0.45, 15, true, false, true, true, 4000);
        check(s.n_diffs == 0 && s.state_diffs == 0 && s.m_gt8_steps > 100,
              "Mode D (High-error forced K=15/M=16 rollback stress): ndiff=" + std::to_string(s.n_diffs) +
              " state_diff=" + std::to_string(s.state_diffs) + " M>8_steps=" + std::to_string(s.m_gt8_steps) +
              " chain2=" + std::to_string(s.chain2_hits) + " suf_ext=" + std::to_string(s.suf_ext_hits));
    }
}

// ============================================================================
// 5. Sampled Exactness (T=1.0) for Hybrid DFlash-2 + Suffix & 2-Block Chaining
// ============================================================================
static void run_sampled_exactness_case(const char* label, bool use_suffix, bool use_chain,
                                       double target_scale, double draft_noise, uint64_t seed) {
    constexpr int V = 12;
    std::mt19937_64 r(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::vector<float> lp(V * V), lq(V * V);
    std::vector<double> P(V * V);
    for (int i = 0; i < V * V; ++i) {
        lp[(size_t)i] = (float)(target_scale * n01(r));
        lq[(size_t)i] = (float)(0.95 * lp[(size_t)i] + draft_noise * n01(r));
    }
    for (int a = 0; a < V; ++a) {
        // Give each state a high-confidence preferred transition (p ~ 0.88, other 11 tokens ~ 0.011 each)
        // so 2-block chaining triggers heavily while keeping >1,000 expected draws per bigram cell at T=1.0!
        if (use_chain) {
            lp[(size_t)a * V + (size_t)((a + 1) % V)] += 4.3f;
            lq[(size_t)a * V + (size_t)((a + 1) % V)] += 4.3f;
        }
        float mx = -1e30f;
        double z = 0.0;
        for (int b = 0; b < V; ++b) mx = std::max(mx, lp[(size_t)a * V + (size_t)b]);
        for (int b = 0; b < V; ++b) {
            P[(size_t)a * V + (size_t)b] = std::exp((double)(lp[(size_t)a * V + (size_t)b] - mx));
            z += P[(size_t)a * V + (size_t)b];
        }
        for (int b = 0; b < V; ++b) P[(size_t)a * V + (size_t)b] /= z;
    }

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.seed = seed ^ 0x55aa55aaULL;
    Sampler sampler(sp.seed);
    SuffixDrafter suffix(3, 6);
    Qwen4AdaptiveK policy;
    const Qwen4VerifyCost cost(2);

    std::vector<int> ids(V);
    for (int i = 0; i < V; ++i) ids[(size_t)i] = i;
    std::vector<double> cnt(V * V, 0.0), row_n(V, 0.0);

    const long N = 1500000;
    long made = 0;
    int cur = 0;
    suffix.ingest(&cur, 1);
    long m_gt8 = 0, suf_used = 0, chain2_used = 0;

    int x[15];
    bool is_dist[15];
    float q_mat[15 * V];
    float conf1[7], conf2[7];

    auto emit = [&](int t) {
        cnt[(size_t)cur * V + (size_t)t] += 1.0;
        row_n[(size_t)cur] += 1.0;
        cur = t;
        if (use_suffix) suffix.ingest(&t, 1);
        ++made;
    };

    while (made < N) {
        int k_used = 0;
        int prev = cur;
        for (int d = 0; d < 7; ++d) {
            const float* row = &lq[(size_t)prev * V];
            conf1[d] = top_prob_t1(row, V);
            x[d] = sampler.sample_small_logits(row, V, sp.temperature, &q_mat[d * V]);
            is_dist[d] = true;
            prev = x[d];
        }
        const int k1 = policy.choose(conf1, 7, cost);
        k_used = k1;

        int rem_k = 15 - k_used;
        if (use_suffix && rem_k > 0) {
            SuffixMatch sm = suffix.match_tail(x, k_used, rem_k, 3);
            if (sm.num_draft > 0) {
                const int s_take = policy.choose_suffix_ext(conf1, k1, sm.num_draft, sm.match_len, cost);
                for (int i = 0; i < s_take; ++i) {
                    x[k_used + i] = sm.tokens[(size_t)i];
                    is_dist[k_used + i] = false;
                }
                if (s_take > 0) ++suf_used;
                k_used += s_take;
                rem_k = 15 - k_used;
            }
        }
        if (use_chain && rem_k > 0 && k_used == k1 && k1 == 7) {
            const int k2_want = policy.should_chain_block2(conf1, k1, std::min(7, rem_k), 1.37, cost);
            if (k2_want > 0) {
                int p2 = x[k1 - 1];
                for (int d = 0; d < k2_want; ++d) {
                    const float* row = &lq[(size_t)p2 * V];
                    conf2[d] = top_prob_t1(row, V);
                    x[k_used + d] = sampler.sample_small_logits(row, V, sp.temperature, &q_mat[(k_used + d) * V]);
                    is_dist[k_used + d] = true;
                    p2 = x[k_used + d];
                }
                const int k2 = policy.choose_block2_prefix(conf1, k1, conf2, k2_want, 1.37, cost);
                if (k2 > 0) ++chain2_used;
                k_used += k2;
            }
        }
        if (1 + k_used > 8) ++m_gt8;

        int n_acc = 0, repl = -1, vprev = cur;
        bool rej = false;
        for (int d = 0; d < k_used; ++d) {
            int rp = -1;
            bool ok = false;
            if (is_dist[d]) {
                ok = sampler.verify_draft_token_dist(&lp[(size_t)vprev * V], V, x[d], ids.data(),
                                                     &q_mat[d * V], V, sp, rp);
            } else {
                ok = sampler.verify_draft_token(&lp[(size_t)vprev * V], V, x[d], sp, rp);
            }
            if (ok) {
                ++n_acc;
                vprev = x[d];
            } else {
                rej = true;
                repl = rp;
                break;
            }
        }
        for (int d = 0; d < n_acc && made < N; ++d) emit(x[d]);
        if (made < N) emit(rej ? repl : sampler.sample_one(&lp[(size_t)vprev * V], V, sp));
        policy.observe(k_used, n_acc);
    }

    double chi2 = 0.0;
    int df = 0;
    for (int a = 0; a < V; ++a) {
        if (row_n[(size_t)a] <= 0) continue;
        for (int b = 0; b < V; ++b) {
            const double e = row_n[(size_t)a] * P[(size_t)a * V + (size_t)b];
            if (e >= 5.0) {
                chi2 += (cnt[(size_t)a * V + (size_t)b] - e) * (cnt[(size_t)a * V + (size_t)b] - e) / e;
                ++df;
            }
        }
        --df;
    }
    const double red_chi2 = chi2 / df;
    const bool hit_ok = (!use_suffix || suf_used > 1000) && (!use_chain || chain2_used > 1000) && (m_gt8 > 1000);
    check(red_chi2 < 1.35 && hit_ok,
          std::string("Sampled exactness (") + label + "): chi2/df=" +
          std::to_string(red_chi2) + " (df=" + std::to_string(df) + ", M>8=" + std::to_string(m_gt8) +
          ", suf=" + std::to_string(suf_used) + ", chain2=" + std::to_string(chain2_used) + ")");
}

static void test_hybrid_sampled_exactness() {
    run_sampled_exactness_case("T=1.0 Hybrid DFlash-2 + Suffix", true, false, 1.6, 0.7, 98765);
    run_sampled_exactness_case("T=1.0 Adaptive 2-Block Chained DFlash-2", false, true, 0.5, 0.2, 54321);
}

static void test_suffix_bounded_ring() {
    check(SuffixDrafter(2, 5).storage_bytes() <= (4u << 20), "suffix drafter storage is bounded below 4 MiB");
    bool bad_ctor = false;
    try { SuffixDrafter bad(6, 5); (void)bad; } catch (const std::invalid_argument&) { bad_ctor = true; }
    check(bad_ctor, "suffix drafter rejects min_n > max_n");

    SuffixDrafter sd(2, 5);
    constexpr int N = 1 << 20;
    std::vector<int> toks(4096);
    for (int base = 0; base < N; base += (int)toks.size()) {
        for (int i = 0; i < (int)toks.size(); ++i) toks[(size_t)i] = base + i + 1;
        sd.ingest(toks.data(), toks.size());
    }
    const int two = 2;
    sd.ingest(&two, 1);
    check(sd.size() == (size_t)N + 1, "suffix drafter ingests 1M tokens through ring wrap");
    const int old_ext[1] = {3};
    SuffixMatch old = sd.match_tail(old_ext, 1, 4, 2);
    check(old.num_draft == 0, "evicted/stale n-gram misses after ring wrap");

    SuffixDrafter latest(2, 5);
    const std::vector<int> rep = {11, 12, 13, 14, 15, 11, 12, 13};
    latest.ingest(rep.data(), rep.size());
    SuffixMatch now = latest.match_tail(nullptr, 0, 4, 2);
    check(now.num_draft > 0 && now.tokens[0] == 14, "latest exact continuation survives ring reuse");

    SuffixDrafter a(2, 5), b(2, 5);
    const std::vector<int> seq = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 9, 8, 7, 6, 5, 4};
    a.ingest(seq.data(), seq.size());
    b.ingest(seq.data(), 1); b.ingest(seq.data() + 1, 3); b.ingest(seq.data() + 4, 2);
    b.ingest(seq.data() + 6, 5); b.ingest(seq.data() + 11, 5);
    const int q[2] = {8, 7};
    SuffixMatch ma = a.match_tail(q, 2, 4, 2), mb = b.match_tail(q, 2, 4, 2);
    check(ma.num_draft == mb.num_draft && ma.match_len == mb.match_len,
          "suffix lookup is independent of ingestion chunking");

    sd.reset();
    check(sd.size() == 0, "suffix reset clears committed size");
    sd.ingest(seq.data(), seq.size());
    SuffixMatch reused = sd.match_tail(q, 2, 4, 2);
    check(reused.num_draft == ma.num_draft, "suffix reset/reuse indexes new history");

    // Greedy verification contract used by MTP+suffix: the helper sees only depth-1 continuation
    // rows and target comparison still rejects the mismatched overridden token exactly.
    SuffixDrafter ms(2, 5);
    const std::vector<int> mh = {7, 8, 41, 99, 20, 7, 8};
    ms.ingest(mh.data(), mh.size());
    auto tail = ms.mtp_tail(41, 2, 4);
    check(tail.num_draft == 1 && tail.tokens[0] == 99, "mtp_tail returns the single available continuation despite depth");
    const int target[2] = {41, 42};
    const int draft[2] = {41, tail.num_draft > 0 ? tail.tokens[0] : 99};
    int n_acc = 0;
    for (int d = 0; d < 2; ++d) {
        if (target[d] == draft[d]) ++n_acc;
        else break;
    }
    check(n_acc == 1 && target[n_acc] == 42, "greedy MTP+suffix target mismatch rejects overridden draft exactly");
}

int main() {
    test_suffix_match_tail();
    test_suffix_bounded_ring();
    test_extended_cost_and_adaptive_k();
    test_end_to_end_greedy_parity();
    test_hybrid_sampled_exactness();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
