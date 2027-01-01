// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free oracle for the GLM-5.3-Flash speculative decode plan and driver (src/glm5_spec.hpp) and the draft-block
// bookkeeping it relies on (src/glm5_mtp_seq.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_glm5_spec_cpu.cpp -o t_glm5_spec && ./t_glm5_spec
//
// A mock target stands in for the engine: its logits after a token sequence are a fixed function of that sequence, so
// a verify row holds exactly what a serial step at that position would hold (the M-invariance contract of the
// engine). The mock enforces the state contract of every call: a forward starts exactly at the committed end, a
// rollback keeps a position inside the last verify span, a verify never exceeds 16 rows or max_seq, and the committed
// tokens always equal the serial run's.
//
//   1. Plan resolution: XE_GLM5_SOLOSPEC / _K / _ADAPTIVE_K, --solospec / --solospec-k / --mtp-k, fail-closed.
//   2. Greedy losslessness (ndiff = 0) of the driver against an independent serial loop, many configurations, plus
//      the no-regression property on prose (a target no n-gram predicts) and a real gain on repeating text.
//   3. Sampled losslessness: one pick per emitted token, the same RNG stream, the same tokens.
//   4. MTP protocol on top of Glm5MtpSeq: ring capture, lazy catch-up, speculative rows that leave no trace,
//      restart, cached, ring wrap, prefill chunking; hybrid stacking with SoloSpec.
#include "../src/glm5_spec.hpp"
#include "../src/sampler.hpp"

#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

static int g_failed = 0;
static int g_checks = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("[FAIL] %s\n", what.c_str());
}
static void pass(const std::string& what) { std::printf("[PASS] %s\n", what.c_str()); }

template <class Fn>
static bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
template <class Fn>
static std::string what_of(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Plan resolution
// ---------------------------------------------------------------------------------------------------------------

static Glm5SpecPlan plan_of(const Glm5SpecCli& c, const char* mode = nullptr, const char* k = nullptr,
                            const char* adaptive = nullptr) {
    return glm5_resolve_spec_plan(c, mode, k, adaptive);
}

static void test_plan() {
    const int before = g_failed;
    Glm5SpecCli c;
    {
        const Glm5SpecPlan p = plan_of(c);
        check(p.mode == Glm5SoloMode::Auto && p.solo_on() && p.conservative(), "default mode is auto");
        check(p.solo_k == kSoloSpecDefaultDraft && p.solo_k == 7, "default K is 7");
        check(p.adaptive, "adaptive cost model on by default");
        check(p.mtp_k == 0 && !p.mtp_on(), "no block: no MTP");
        check(p.needs_rollback(), "auto SoloSpec needs rollback snapshots");
    }
    for (const char* e : {"", "auto"}) {
        const Glm5SpecPlan p = plan_of(c, e);
        check(p.mode == Glm5SoloMode::Auto, std::string("XE_GLM5_SOLOSPEC='") + e + "' is auto");
    }
    {
        const Glm5SpecPlan p = plan_of(c, "1");
        check(p.mode == Glm5SoloMode::On && !p.conservative() && p.solo_k == 7, "XE_GLM5_SOLOSPEC=1 is on (no gate)");
        const Glm5SpecPlan q = plan_of(c, "0");
        check(q.mode == Glm5SoloMode::Off && !q.solo_on() && q.solo_k == 0, "XE_GLM5_SOLOSPEC=0 is off");
        check(!q.needs_rollback(), "off without a block needs no rollback");
    }
    for (const char* bad : {"yes", "2", "AUTO", " 1", "on", "true", "1 ", "-1", "off"}) {
        const std::string msg = what_of([&] { plan_of(c, bad); });
        check(msg == std::string("Fail-closed: XE_GLM5_SOLOSPEC must be auto, 0 or 1 (got '") + bad + "')",
              std::string("XE_GLM5_SOLOSPEC='") + bad + "' fails closed: " + msg);
    }
    // K from the environment.
    for (int k = 1; k <= 15; ++k) {
        const std::string s = std::to_string(k);
        check(plan_of(c, nullptr, s.c_str()).solo_k == k, "XE_GLM5_SOLOSPEC_K=" + s);
    }
    check(plan_of(c, nullptr, "").solo_k == 7, "XE_GLM5_SOLOSPEC_K='' keeps the default");
    for (const char* bad : {"0", "16", "-1", "3x", "abc", " 3", "3 ", "1e1", "0x5", "3.0", "99999999999", "+", "-"}) {
        const std::string msg = what_of([&] { plan_of(c, nullptr, bad); });
        check(msg.find("Fail-closed: XE_GLM5_SOLOSPEC_K must be an integer in 1..15") == 0,
              std::string("XE_GLM5_SOLOSPEC_K='") + bad + "' fails closed");
    }
    // A malformed K fails closed even when SoloSpec is off.
    check(throws([&] { plan_of(c, "0", "99"); }), "bad K with SoloSpec off still fails");
    check(plan_of(c, "0", "5").solo_k == 0, "good K with SoloSpec off is ignored");
    // Adaptive.
    check(plan_of(c, nullptr, nullptr, "0").adaptive == false, "ADAPTIVE_K=0");
    check(plan_of(c, nullptr, nullptr, "1").adaptive == true, "ADAPTIVE_K=1");
    check(plan_of(c, nullptr, nullptr, "").adaptive == true, "ADAPTIVE_K=''");
    for (const char* bad : {"2", "true", "auto", " 0"})
        check(throws([&] { plan_of(c, nullptr, nullptr, bad); }), std::string("ADAPTIVE_K='") + bad + "' fails closed");

    // Command line.
    {
        Glm5SpecCli f;
        f.solospec = true;
        check(plan_of(f).mode == Glm5SoloMode::On, "--solospec forces mode 1");
        check(plan_of(f, "auto").mode == Glm5SoloMode::On, "--solospec beats auto");
        check(plan_of(f, "0").mode == Glm5SoloMode::On, "--solospec beats XE_GLM5_SOLOSPEC=0 (command line wins)");
        check(throws([&] { plan_of(f, "bogus"); }), "--solospec does not hide a bad XE_GLM5_SOLOSPEC");
    }
    for (int k = 1; k <= 15; ++k) {
        Glm5SpecCli f;
        f.solospec_k_set = true;
        f.solospec_k = k;
        check(plan_of(f).solo_k == k && plan_of(f).mode == Glm5SoloMode::Auto, "--solospec-k " + std::to_string(k));
        check(plan_of(f, "1", "5").solo_k == k, "--solospec-k beats XE_GLM5_SOLOSPEC_K");
    }
    for (int k : {0, 16, -3, 100}) {
        Glm5SpecCli f;
        f.solospec = true;
        f.solospec_k_set = true;
        f.solospec_k = k;
        const std::string msg = what_of([&] { plan_of(f); });
        check(msg == "--solospec-k must be in 1..15 (got " + std::to_string(k) + ")", "--solospec-k " + std::to_string(k) + " rejected");
    }
    {
        Glm5SpecCli f;
        f.solospec_k_set = true;
        f.solospec_k = 4;
        check(throws([&] { plan_of(f, "0"); }), "--solospec-k without SoloSpec (XE_GLM5_SOLOSPEC=0) fails closed");
        check(plan_of(f, nullptr).solo_k == 4, "--solospec-k with auto is fine");
        check(plan_of(f, "1").solo_k == 4, "--solospec-k with 1 is fine");
        f.solospec = true;
        check(plan_of(f, "0").solo_k == 4, "--solospec --solospec-k wins over =0");
    }
    // --mtp-k.
    {
        Glm5SpecCli m;
        m.have_block = false;
        check(plan_of(m).mtp_k == 0, "no block, no --mtp-k: 0");
        m.mtp_k_set = true;
        m.mtp_k = 0;
        check(plan_of(m).mtp_k == 0, "no block, --mtp-k 0: 0");
        for (int k : {1, 2, 3, 4}) {
            m.mtp_k = k;
            const std::string msg = what_of([&] { plan_of(m); });
            check(msg.find("--mtp-k needs the layer-45 draft block") == 0, "--mtp-k " + std::to_string(k) + " without a block fails closed");
        }
        for (int k : {-1, 5, 7, 100}) {
            m.mtp_k = k;
            check(throws([&] { plan_of(m); }), "--mtp-k " + std::to_string(k) + " out of range (no block)");
        }
        m.have_block = true;
        for (int k : {-1, 5, 7}) {
            m.mtp_k = k;
            check(throws([&] { plan_of(m); }), "--mtp-k " + std::to_string(k) + " out of range (block)");
        }
        for (int k = 0; k <= 4; ++k) {
            m.mtp_k = k;
            check(plan_of(m).mtp_k == k, "--mtp-k " + std::to_string(k) + " with a block");
        }
        Glm5SpecCli d;
        d.have_block = true;
        check(plan_of(d).mtp_k == 2 && plan_of(d).mtp_k == kGlm5MtpDefaultK, "block without --mtp-k drafts 2");
        check(plan_of(d).have_block, "plan remembers the block");
    }
    // needs_rollback truth table.
    for (int mode = 0; mode < 3; ++mode) {
        for (int mtp = 0; mtp <= 4; ++mtp) {
            Glm5SpecPlan p;
            p.mode = mode == 0 ? Glm5SoloMode::Off : (mode == 1 ? Glm5SoloMode::Auto : Glm5SoloMode::On);
            p.mtp_k = mtp;
            check(p.needs_rollback() == (mode != 0 || mtp > 0),
                  "needs_rollback mode=" + std::to_string(mode) + " mtp=" + std::to_string(mtp));
        }
    }
    {
        Glm5SpecCli d;
        d.have_block = true;
        check(plan_of(d, "0").needs_rollback(), "SoloSpec off, MTP on: rollback needed");
        d.mtp_k_set = true;
        d.mtp_k = 0;
        check(!plan_of(d, "0").needs_rollback(), "SoloSpec off, --mtp-k 0: no rollback");
        check(plan_of(d).needs_rollback(), "auto SoloSpec, --mtp-k 0: rollback");
    }
    {
        Glm5SpecCli d;
        d.have_block = true;
        check(plan_of(d).describe() == "solospec=auto k=7 adaptive=1, mtp=layer45 k=2", "describe: " + plan_of(d).describe());
        check(plan_of(Glm5SpecCli{}, "0").describe() == "solospec=off, mtp=off", "describe off: " + plan_of(Glm5SpecCli{}, "0").describe());
        check(plan_of(Glm5SpecCli{}, "1", "3", "0").describe() == "solospec=on k=3 adaptive=0, mtp=off", "describe on");
    }
    check(glm5_spec_request_ok(false, false, false), "plain request may speculate");
    check(!glm5_spec_request_ok(true, false, false), "structured output disables speculation");
    check(!glm5_spec_request_ok(false, true, false), "thinking budget disables speculation");
    check(!glm5_spec_request_ok(false, false, true), "logprobs disable speculation");
    if (g_failed == before) pass("plan resolution (env, CLI, fail-closed, rollback table)");
}

static void test_backoff_and_gate() {
    const int before = g_failed;
    Glm5SpecBackoff b;
    check(!b.blocked(), "fresh back-off is open");
    b.on_round(0);
    check(!b.blocked(), "one failure does not block");
    b.on_round(0);
    check(b.blocked() && b.cool() == 8, "two failures: cool-down 8");
    for (int i = 0; i < 8; ++i) {
        check(b.blocked(), "blocked during cool-down");
        b.tick();
    }
    check(!b.blocked(), "open after 8 rounds");
    const int expect[] = {16, 32, 64, 64, 64};
    for (int e : expect) {
        b.on_round(0);
        check(b.blocked() && b.cool() == e, "doubling cool-down " + std::to_string(e) + " got " + std::to_string(b.cool()));
        for (int i = 0; i < e; ++i) b.tick();
        check(!b.blocked(), "open again");
    }
    b.on_round(1);
    check(!b.blocked(), "an accepted draft keeps it open");
    b.on_round(0);
    check(!b.blocked(), "reset: one failure after a success does not block");
    b.on_round(0);
    check(b.blocked() && b.cool() == 8, "reset: cool-down restarts at 8");

    // Gate. adaptive off so num_draft is the whole chain.
    {
        SoloSpecDrafter s(7, false, false);
        const int prompt[] = {1, 2, 3, 4, 5, 9, 1, 2, 3};
        s.ingest_prompt(prompt, 9);
        const SoloDraft d = s.propose(7);
        check(d.tree.num_draft >= 1 && d.tree.tokens[1] == 4, "order-3 match proposes the continuation");
        check(d.tag[1] >= 4 && glm5_solospec_gate(d, s), "order >= 3 match passes the gate");
    }
    {
        SoloSpecDrafter s(7, false, false);
        const int prompt[] = {10, 11, 12, 13, 14, 15, 16, 20, 11};
        s.ingest_prompt(prompt, 9);
        const SoloDraft d = s.propose(7);
        check(d.tree.num_draft >= 1 && d.tag[1] == 0 && !glm5_solospec_gate(d, s), "order-1 unconfirmed match fails the gate");
    }
    {
        SoloSpecDrafter s(7, false, false);
        const int prompt[] = {10, 11, 12, 13, 14, 11, 12, 15, 16, 20, 11};
        s.ingest_prompt(prompt, 11);  // [11] -> 12 twice: confirmed order-1 entry
        const SoloDraft d = s.propose(7);
        check(d.tree.num_draft >= 1 && (d.tag[1] & 1) == 1 && glm5_solospec_gate(d, s), "confirmed echo entry passes the gate");
    }
    {
        SoloSpecDrafter s(7, false, false);
        const SoloDraft d = s.propose(7);
        check(d.tree.num_draft == 0 && !glm5_solospec_gate(d, s), "empty chain fails the gate");
    }
    if (g_failed == before) pass("back-off schedule and conservative gate");
}

// ---------------------------------------------------------------------------------------------------------------
// Mock language model, target, sampler, draft block
// ---------------------------------------------------------------------------------------------------------------

constexpr int V = 256;
constexpr int kEos = 3;

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}
static uint64_t H(uint64_t a, uint64_t b) { return mix(a * 0x9E3779B97F4A7C15ULL + b + 0x1234567ULL); }
static uint64_t ph_step(uint64_t prev, int tok) { return mix(prev ^ ((uint64_t)(tok + 1) * 0x9E3779B97F4A7C15ULL)); }

enum class Lm { NGram, Noise, Mixed };

struct MockLm {
    Lm kind = Lm::NGram;
    uint64_t salt = 1;
    int eos_mod = 0;  // 0: the target never says EOS
    // The target's next token after a context whose prefix hash is ph and whose last two tokens are t1, t2.
    int next(uint64_t ph, int t1, int t2) const {
        const uint64_t g = mix(salt ^ ((uint64_t)t1 << 8) ^ ((uint64_t)t2 << 20));
        const uint64_t n = mix(salt * 31 + ph);
        const bool ngram = kind == Lm::NGram || (kind == Lm::Mixed && (mix(ph ^ salt) % 100) < 85);
        const uint64_t h = ngram ? g : n;
        if (eos_mod > 0 && (h % (uint64_t)eos_mod) == 0) return kEos;
        // The n-gram part writes from a small alphabet, so its bigram walk cycles within a few dozen tokens; the noise
        // part writes from the whole vocabulary.
        return 4 + (int)((h >> 8) % (uint64_t)(ngram ? 40 : V - 4));
    }
    int next_of(const std::vector<int32_t>& ctx) const {
        uint64_t ph = 0;
        for (int32_t t : ctx) ph = ph_step(ph, t);
        const size_t n = ctx.size();
        return next(ph, ctx[n - 1], n > 1 ? ctx[n - 2] : 0);
    }
};

struct MockTarget {
    const MockLm* lm = nullptr;
    int max_seq = 0;
    std::vector<int> toks;
    std::vector<uint64_t> ph;
    const std::vector<int>* ref = nullptr;  // the serial run's full stream: committed tokens must match it
    std::function<void(int, const std::vector<uint64_t>&)> on_forward;
    int last_pos = -1, last_m = 0;
    bool last_all = false;
    long long forwards = 0, verifies = 0, verify_rows = 0, rollbacks = 0, rollback_keep_min = 1 << 30;
    double clock = 0.0;
    size_t checked = 0;

    int forward(const std::vector<int32_t>& t, int pos, std::vector<float>* logits, bool all) {
        const int M = (int)t.size();
        check(M >= 1, "forward has rows");
        check(pos == (int)toks.size(), "forward starts exactly at the committed end (pos " + std::to_string(pos) + " committed " + std::to_string(toks.size()) + ")");
        check(pos + M <= max_seq, "forward stays inside max_seq");
        if (all) {
            check(M <= 16, "verify has at most 16 rows");
            ++verifies;
            verify_rows += M;
        }
        if (ref) {
            for (; checked < toks.size() && checked < ref->size(); ++checked)
                check(toks[checked] == (*ref)[checked], "committed token equals the serial stream at " + std::to_string(checked));
            if (pos < (int)ref->size()) check(t[0] == (*ref)[(size_t)pos], "the pending token is the serial stream's");
        }
        ++forwards;
        std::vector<uint64_t> hid((size_t)M);
        if (logits) logits->assign((size_t)(all ? M : 1) * V, 0.0f);
        int last_next = 0;
        for (int i = 0; i < M; ++i) {
            toks.push_back(t[(size_t)i]);
            ph.push_back(ph_step(ph.empty() ? 0 : ph.back(), t[(size_t)i]));
            hid[(size_t)i] = ph.back();
            const size_t n = toks.size();
            const int nx = lm->next(ph.back(), toks[n - 1], n > 1 ? toks[n - 2] : 0);
            last_next = nx;
            if (logits && (all || i == M - 1)) {
                float* row = logits->data() + (size_t)(all ? i : 0) * V;
                for (int v = 0; v < V; ++v) row[v] = (float)((mix(ph.back() ^ ((uint64_t)v << 17)) >> 40) & 0xFFFF) / 65536.0f;
                row[nx] += 3.0f;
            }
        }
        if (on_forward) on_forward(pos, hid);
        last_pos = pos;
        last_m = M;
        last_all = all;
        clock += 10.0 + 0.9 * M;
        return last_next;
    }
    void rollback(int keep) {
        check(last_all && last_m >= 2, "rollback follows a verify");
        check(keep > last_pos && keep < last_pos + last_m, "rollback keep_pos is inside the last verify span");
        rollback_keep_min = std::min<long long>(rollback_keep_min, keep - last_pos);
        ++rollbacks;
        if (keep > 0 && keep <= (int)toks.size()) {
            toks.resize((size_t)keep);
            ph.resize((size_t)keep);
        }
        last_all = false;
        last_m = 0;
    }
};

struct RngPick {
    uint64_t state;
    long long draws = 0;
    explicit RngPick(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ULL + 7) {}
    uint64_t draw() {
        state += 0x9E3779B97F4A7C15ULL;
        ++draws;
        return mix(state);
    }
    int operator()(const float* row) {
        int a = 0, b = -1, c = -1;
        for (int v = 1; v < V; ++v) {
            if (row[v] > row[a]) {
                c = b;
                b = a;
                a = v;
            } else if (b < 0 || row[v] > row[b]) {
                c = b;
                b = v;
            } else if (c < 0 || row[v] > row[c]) {
                c = v;
            }
        }
        const uint64_t u = draw() % 100;
        return u < 70 ? a : (u < 90 ? b : c);
    }
};

// --- draft block mock ------------------------------------------------------------------------------------------
// Row p (the block's row for absolute position p) = H(token[p + 1], hidden[p]) with hidden[p] the target's prefix hash
// at p. idx is the indexer-like running state of the committed rows. The output of the last committed row gives the
// first draft; every further draft runs one speculative step that writes a scratch row and moves idx, and idx is
// restored afterwards.
struct MockBlock {
    Glm5MtpSeq seq;
    const MockLm* lm = nullptr;
    int acc_pct = 100;
    std::vector<uint64_t> ring, rows;
    uint64_t idx = 0;
    const std::vector<int>* ref = nullptr;
    std::vector<uint64_t> ref_ph;
    double* clock = nullptr;
    long long proposes = 0, cached = 0, restarts = 0, capture_wraps = 0, catchup_wraps = 0, batches = 0, big_captures = 0;
    std::vector<int> propose_k;

    MockBlock(int context, int batch) : seq(context, batch), ring((size_t)seq.ring_rows(), 0), rows(8192, 0) {}

    void set_ref(const std::vector<int>& r) {
        ref = &r;
        ref_ph.assign(r.size(), 0);
        uint64_t p = 0;
        for (size_t i = 0; i < r.size(); ++i) ref_ph[i] = p = ph_step(p, r[i]);
    }
    void begin(int n_prompt) { seq.begin(n_prompt); }
    void capture(int start_pos, const std::vector<uint64_t>& hid) {
        Glm5MtpSeq::Seg segs[2];
        const int n = seq.plan_capture(start_pos, (int)hid.size(), segs);
        if ((int)hid.size() > seq.ring_rows()) ++big_captures;
        if (n == 2) ++capture_wraps;
        for (int s = 0; s < n; ++s)
            for (int i = 0; i < segs[s].n; ++i) ring[(size_t)segs[s].slot + (size_t)i] = hid[(size_t)segs[s].row + (size_t)i];
    }
    int choose(uint64_t o, const std::vector<int32_t>& pre) const {
        const int right = lm->next_of(pre);
        if ((int)(o % 100) < acc_pct) return right;
        return 4 + (right - 4 + 1 + (V - 4)) % (V - 4);
    }
    // The same drafts, recomputed from the serial stream alone (no state of the block).
    std::vector<int32_t> oracle(const std::vector<int32_t>& hist, int base, int pos, int k) const {
        auto rowval = [&](int p) { return H((uint64_t)(*ref)[(size_t)p + 1], ref_ph[(size_t)p]); };
        uint64_t chain = 0;
        for (int p = base; p < pos; ++p) chain = H(chain, rowval(p));
        uint64_t o = H(rowval(pos - 1), chain);
        std::vector<int32_t> pre(hist.begin(), hist.begin() + pos + 1), out;
        for (int j = 0; j < k; ++j) {
            const int d = choose(o, pre);
            out.push_back(d);
            pre.push_back(d);
            if (j + 1 < k) {
                const uint64_t rv = H((uint64_t)d, o);
                chain = H(chain, rv);
                o = H(rv, chain);
            }
        }
        return out;
    }
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out) {
        ++proposes;
        propose_k.push_back(k);
        check((int)hist.size() == pos + 1, "mtp_propose history holds pos + 1 tokens");
        check(k >= 1 && k <= kGlm5MtpMaxK, "mtp_propose k in 1..4");
        if (ref) {
            for (int p = 0; p <= pos; ++p) {
                if (hist[(size_t)p] != (*ref)[(size_t)p]) {
                    check(false, "mtp_propose history equals the serial stream");
                    break;
                }
            }
        }
        const Glm5MtpSeq::Plan plan = seq.plan_catchup(pos);
        if (plan.restart) {
            ++restarts;
            idx = 0;
        }
        if (plan.cached) ++cached;
        for (const Glm5MtpSeq::Batch& b : plan.batches) {
            ++batches;
            std::vector<uint64_t> h((size_t)b.rows);
            if (b.n_src == 2) ++catchup_wraps;
            int got = 0;
            for (int s = 0; s < b.n_src; ++s) {
                check(b.src[s].row == got, "catch-up segments are in row order");
                for (int i = 0; i < b.src[s].n; ++i) h[(size_t)b.src[s].row + (size_t)i] = ring[(size_t)b.src[s].slot + (size_t)i];
                got += b.src[s].n;
            }
            check(got == b.rows, "catch-up segments cover the batch");
            for (int r = 0; r < b.rows; ++r) {
                const int p = b.first_pos + r;
                const uint64_t rv = H((uint64_t)hist[(size_t)p + 1], h[(size_t)r]);
                rows[(size_t)(b.local_pos + r)] = rv;
                idx = H(idx, rv);
            }
        }
        seq.commit(plan);
        check(seq.committed() == pos - seq.base(), "committed rows end right before pos");
        check(seq.base() >= 0 && seq.base() <= pos && pos - seq.base() < (int)rows.size() - 32, "the block window stays inside its cache");
        if (ref) {
            // Every committed row equals the row an all-serial run builds, and so does the indexer state.
            uint64_t chain = 0;
            bool rows_ok = true;
            for (int l = 0; l < seq.committed(); ++l) {
                const int p = seq.base() + l;
                const uint64_t want = H((uint64_t)(*ref)[(size_t)p + 1], ref_ph[(size_t)p]);
                if (rows[(size_t)l] != want) rows_ok = false;
                chain = H(chain, want);
            }
            check(rows_ok, "every committed block row equals the serial run's (pos " + std::to_string(pos) + ")");
            check(chain == idx, "the indexer state equals the serial run's (pos " + std::to_string(pos) + ")");
        }
        const int committed = seq.committed();
        uint64_t o = H(rows[(size_t)committed - 1], idx);
        std::vector<int32_t> pre(hist.begin(), hist.end());
        const uint64_t saved = idx;
        const size_t n0 = out.size();
        for (int j = 0; j < k; ++j) {
            const int d = choose(o, pre);
            out.push_back(d);
            pre.push_back(d);
            if (j + 1 < k) {
                const uint64_t rv = H((uint64_t)d, o);
                rows[(size_t)(committed + j)] = rv;  // scratch row past the committed ones
                idx = H(idx, rv);
                o = H(rv, idx);
            }
        }
        idx = saved;
        if (clock) *clock += 1.0 + 0.5 * k;
        if (ref) {
            const std::vector<int32_t> want = oracle(hist, seq.base(), pos, k);
            check(std::vector<int32_t>(out.begin() + (long)n0, out.end()) == want, "drafts equal the oracle's (pos " + std::to_string(pos) + ")");
        }
        return (int)(out.size() - n0);
    }
};

struct Run {
    std::vector<int> gen, out;
    long long draws = 0;
    Glm5SpecStats st;
    std::vector<int> toks;
    std::vector<uint64_t> ph;
    long long rollbacks = 0, verifies = 0, verify_rows = 0, rollback_keep_min = 0;
};

struct Setup {
    MockLm lm;
    std::vector<int> prompt;
    int max_tokens = 64;
    int max_seq = 4096;
    bool stop_on_eos = true;
    bool greedy = true;
    uint64_t seed = 1;
    int chunk = 64;
};

static int prefill(MockTarget& tg, const Setup& s, std::vector<float>& logits) {
    int tok = 0;
    for (size_t p = 0; p < s.prompt.size(); p += (size_t)s.chunk) {
        const size_t n = std::min((size_t)s.chunk, s.prompt.size() - p);
        const bool last = p + n == s.prompt.size();
        std::vector<int32_t> chunk(s.prompt.begin() + (long)p, s.prompt.begin() + (long)(p + n));
        tok = tg.forward(chunk, (int)p, last ? &logits : nullptr, false);
    }
    return tok;
}

// The reference: the loop of run_glm5_session without speculation, written independently of the driver.
static Run serial_run(const Setup& s) {
    MockTarget tg;
    tg.lm = &s.lm;
    tg.max_seq = s.max_seq;
    RngPick pick(s.seed);
    Run r;
    std::vector<float> logits;
    const int argmax0 = prefill(tg, s, logits);
    int tok = s.greedy ? argmax0 : pick(logits.data());
    bool hit_eos = false;
    r.gen.push_back(tok);
    auto emit = [&](int t) {
        if (s.stop_on_eos && t == kEos) {
            hit_eos = true;
            return;
        }
        r.out.push_back(t);
    };
    emit(tok);
    int pos = (int)s.prompt.size();
    while (!hit_eos && (int)r.gen.size() < s.max_tokens && pos < s.max_seq) {
        const int a = tg.forward({(int32_t)tok}, pos, s.greedy ? nullptr : &logits, false);
        tok = s.greedy ? a : pick(logits.data());
        ++pos;
        r.gen.push_back(tok);
        emit(tok);
    }
    r.draws = pick.draws;
    r.toks = tg.toks;
    r.ph = tg.ph;
    return r;
}

static Run spec_run(const Setup& s, const Glm5SpecPlan& plan, MockBlock* blk, const std::vector<int>* ref_full,
                    std::function<bool()> abort = {}, bool short_backoff = false) {
    MockTarget tg;
    tg.lm = &s.lm;
    tg.max_seq = s.max_seq;
    tg.ref = ref_full;
    RngPick pick(s.seed);
    Run r;
    std::vector<float> logits;
    if (blk) {
        blk->clock = &tg.clock;
        blk->lm = &s.lm;
        tg.on_forward = [&](int pos, const std::vector<uint64_t>& hid) { blk->capture(pos, hid); };
        blk->begin((int)s.prompt.size());
    }
    const int argmax0 = prefill(tg, s, logits);
    int tok = s.greedy ? argmax0 : pick(logits.data());
    bool hit_eos = false;
    r.gen.push_back(tok);
    auto emit = [&](int t, bool& hit) {
        if (s.stop_on_eos && t == kEos) {
            hit = true;
            return;
        }
        r.out.push_back(t);
    };
    emit(tok, hit_eos);
    std::set<int> eos{kEos};
    Glm5SpecConfig cfg;
    cfg.plan = plan;
    if (short_backoff) cfg.mtp_backoff = Glm5SpecBackoff(5, 2, 4);
    cfg.max_tokens = s.max_tokens;
    cfg.max_seq = s.max_seq;
    cfg.vocab = V;
    cfg.greedy = s.greedy;
    cfg.eos = &eos;
    cfg.abort = abort;
    cfg.clock_ms = [&] { return tg.clock; };
    int committed = (int)s.prompt.size();
    long long single_steps = 0;
    cfg.before_single = [&](const std::vector<int32_t>& history) {
        ++single_steps;
        check((int)tg.toks.size() == committed, "single-step hook precedes the target forward");
        check((int)history.size() == committed + 1 && history.back() == r.gen.back(), "pending root is available");
    };
    cfg.commit_rows = [&](int pos, int rows) {
        check(pos == committed && tg.last_pos == pos && rows > 0, "drafter sees a contiguous prefix of the last forward");
        committed += rows;
        check(committed == (int)tg.toks.size(), "drafter only ingests rows retained after target rollback");
    };
    Glm5NoMtp none;
    if (blk) r.st = glm5_spec_decode(tg, *blk, pick, emit, cfg, s.prompt, r.gen, hit_eos, argmax0);
    else r.st = glm5_spec_decode(tg, none, pick, emit, cfg, s.prompt, r.gen, hit_eos, argmax0);
    check(single_steps == r.st.serial_steps, "exactly one hook per single-token forward");
    check(committed == (int)tg.toks.size(), "drafter caught up on all serial and speculative steps");
    r.draws = pick.draws;
    r.toks = tg.toks;
    r.ph = tg.ph;
    r.rollbacks = tg.rollbacks;
    r.verifies = tg.verifies;
    r.verify_rows = tg.verify_rows;
    r.rollback_keep_min = tg.rollback_keep_min;
    return r;
}

static std::vector<int> full_stream(const Setup& s, const Run& serial) {
    std::vector<int> f = s.prompt;
    f.insert(f.end(), serial.gen.begin(), serial.gen.end());
    return f;
}

static bool same_as_serial(const Run& a, const Run& b, const std::string& tag) {
    bool ok = true;
    auto chk = [&](bool c, const char* what) {
        check(c, tag + ": " + what);
        ok = ok && c;
    };
    chk(a.gen == b.gen, "generated tokens equal the serial run's (ndiff = 0)");
    chk(a.out == b.out, "emitted tokens equal the serial run's");
    chk(a.draws == b.draws, "sampler draws equal the serial run's");
    chk(a.toks == b.toks, "committed tokens equal the serial run's");
    chk(a.ph == b.ph, "committed states equal the serial run's");
    return ok;
}

static std::vector<int> make_prompt(const MockLm& lm, std::mt19937_64& rng, int n, bool from_lm) {
    std::vector<int> p;
    for (int i = 0; i < n; ++i) p.push_back(4 + (int)(rng() % (uint64_t)(V - 4)));
    if (from_lm && n > 2) {
        // Text the target itself would write: SoloSpec indexes it and copies from it.
        std::vector<int32_t> ctx(p.begin(), p.begin() + 2);
        for (int i = 2; i < n; ++i) {
            int t = lm.next_of(ctx);
            if (t == kEos) t = 4;
            ctx.push_back(t);
            p[(size_t)i] = t;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Greedy losslessness
// ---------------------------------------------------------------------------------------------------------------

static void test_greedy_lossless() {
    const int before = g_failed;
    std::mt19937_64 rng(0xC0FFEE);
    long long cases = 0, rounds = 0, drafted = 0, accepted = 0, rolls = 0, serial_steps = 0, gen_tokens = 0;
    long long ngram_rounds = 0, ngram_acc = 0, ngram_drafted = 0;
    for (int it = 0; it < 900; ++it) {
        Setup s;
        s.lm.kind = (Lm)(rng() % 3);
        s.lm.salt = 1 + rng() % 1000;
        s.lm.eos_mod = (rng() % 3 == 0) ? 0 : (int)(40 + rng() % 200);
        const int lens[] = {1, 2, 3, 5, 17, 30, 100};
        s.prompt = make_prompt(s.lm, rng, lens[rng() % 7], rng() % 2 == 0);
        const int mts[] = {1, 2, 3, 4, 17, 60, 150, 220};
        s.max_tokens = mts[rng() % 8];
        s.max_seq = (rng() % 4 == 0) ? (int)s.prompt.size() + 1 + (int)(rng() % 40) : 4096;
        s.stop_on_eos = rng() % 2 == 0;
        s.greedy = true;
        s.chunk = (int)(1 + rng() % 70);
        Glm5SpecPlan plan;
        plan.mode = rng() % 2 == 0 ? Glm5SoloMode::Auto : Glm5SoloMode::On;
        const int ks[] = {1, 2, 3, 7, 15};
        plan.solo_k = ks[rng() % 5];
        plan.adaptive = rng() % 2 == 0;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        const Run got = spec_run(s, plan, nullptr, &full);
        const std::string tag = "greedy case " + std::to_string(it);
        if (!same_as_serial(got, ref, tag)) {
            std::printf("  kind=%d plen=%zu max_tokens=%d max_seq=%d eos=%d K=%d mode=%d adaptive=%d\n", (int)s.lm.kind,
                        s.prompt.size(), s.max_tokens, s.max_seq, s.stop_on_eos, plan.solo_k, (int)plan.mode, plan.adaptive);
            break;
        }
        check((int)got.gen.size() <= s.max_tokens, tag + ": respects max_tokens");
        check((long long)got.st.steps() <= (long long)got.gen.size(), tag + ": never more steps than tokens");
        check(got.st.accepted <= got.st.drafted, tag + ": accepted <= drafted");
        check(got.st.verify_rows == got.verify_rows, tag + ": row accounting");
        if (got.rollbacks > 0) check(got.rollback_keep_min >= 1, tag + ": rollback keeps at least the pending token");
        ++cases;
        rounds += got.st.rounds;
        drafted += got.st.drafted;
        accepted += got.st.accepted;
        rolls += got.rollbacks;
        serial_steps += got.st.serial_steps;
        gen_tokens += (long long)got.gen.size();
        if (s.lm.kind == Lm::NGram && s.prompt.size() >= 17 && s.max_tokens >= 60) {
            ngram_rounds += got.st.rounds;
            ngram_acc += got.st.accepted;
            ngram_drafted += got.st.drafted;
        }
    }
    check(rounds > 0 && accepted > 0, "the sweep exercised verify rounds with accepted drafts");
    check(rolls > 0, "the sweep exercised rollback");
    check(ngram_rounds > 0 && ngram_drafted > 0 && ngram_acc * 10 >= ngram_drafted * 7,
          "repeating text drafts are mostly accepted (" + std::to_string(ngram_acc) + "/" + std::to_string(ngram_drafted) + ")");
    std::printf("  greedy sweep: %lld cases, %lld verify rounds, drafted %lld accepted %lld, %lld rollbacks, %lld serial steps / %lld tokens\n",
                cases, rounds, drafted, accepted, rolls, serial_steps, gen_tokens);
    if (g_failed == before) pass("greedy ndiff = 0 against the serial loop (900 configurations)");

    // The serial-only plan of the driver is the serial loop.
    for (int it = 0; it < 20; ++it) {
        Setup s;
        s.lm.kind = Lm::Mixed;
        s.lm.salt = 5 + (uint64_t)it;
        s.prompt = make_prompt(s.lm, rng, 10 + it, true);
        s.max_tokens = 50;
        s.greedy = it % 2 == 0;
        s.seed = (uint64_t)it;
        Glm5SpecPlan off;
        off.mode = Glm5SoloMode::Off;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        const Run got = spec_run(s, off, nullptr, &full);
        same_as_serial(got, ref, "driver serial-only " + std::to_string(it));
        check(got.st.rounds == 0 && got.rollbacks == 0 && got.st.serial_steps == (long long)got.gen.size() - 1, "serial-only plan runs only serial steps");
    }
    pass("serial-only plan");
}

static void test_prose_and_repeat() {
    const int before = g_failed;
    std::mt19937_64 rng(77);
    // Prose: no n-gram predicts the target. The auto policy must (almost) never verify.
    long long rounds = 0, rows = 0, toks = 0, solo_serial = 0;
    for (int it = 0; it < 12; ++it) {
        Setup s;
        s.lm.kind = Lm::Noise;
        s.lm.salt = 11 + (uint64_t)it;
        s.prompt = make_prompt(s.lm, rng, 40 + it * 5, false);
        s.max_tokens = 400;
        Glm5SpecPlan plan;
        plan.mode = Glm5SoloMode::Auto;
        plan.solo_k = 7;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        const Run got = spec_run(s, plan, nullptr, &full);
        same_as_serial(got, ref, "prose " + std::to_string(it));
        rounds += got.st.rounds;
        rows += got.verify_rows;
        toks += (long long)got.gen.size();
        solo_serial += got.st.serial_steps;
        check(got.st.accepted * 4 <= got.st.drafted + 4, "prose: almost nothing to accept");
    }
    std::printf("  prose (auto): %lld verify rounds, %lld verify rows, %lld serial steps for %lld tokens\n", rounds, rows, solo_serial, toks);
    check(solo_serial + rounds <= toks, "prose: never more steps than tokens");
    check(rows * 100 <= toks * 3, "prose: verify rows are <= 3% of the tokens (zero-regression guard)");
    check(rounds * 100 <= toks * 2, "prose: verify rounds are <= 2% of the tokens");
    // The back-off alone (mode 1, no gate) also bounds the waste.
    {
        long long r1 = 0, rw1 = 0, t1 = 0;
        for (int it = 0; it < 12; ++it) {
            Setup s;
            s.lm.kind = Lm::Noise;
            s.lm.salt = 11 + (uint64_t)it;
            s.prompt = make_prompt(s.lm, rng, 40 + it * 5, false);
            s.max_tokens = 400;
            Glm5SpecPlan plan;
            plan.mode = Glm5SoloMode::On;
            plan.solo_k = 7;
            const Run ref = serial_run(s);
            const std::vector<int> full = full_stream(s, ref);
            const Run got = spec_run(s, plan, nullptr, &full);
            same_as_serial(got, ref, "prose mode 1 " + std::to_string(it));
            r1 += got.st.rounds;
            rw1 += got.verify_rows;
            t1 += (long long)got.gen.size();
        }
        std::printf("  prose (mode 1): %lld verify rounds, %lld verify rows for %lld tokens\n", r1, rw1, t1);
        check(rw1 * 100 <= t1 * 12, "prose, mode 1: the back-off keeps verify rows <= 12% of the tokens");
    }
    // Repeating text: a real gain, in steps.
    long long steps = 0, gen = 0, acc = 0, drafted = 0;
    for (int it = 0; it < 12; ++it) {
        Setup s;
        s.lm.kind = Lm::NGram;
        s.lm.salt = 21 + (uint64_t)it;
        s.prompt = make_prompt(s.lm, rng, 60, true);
        s.max_tokens = 300;
        s.stop_on_eos = false;
        Glm5SpecPlan plan;
        plan.mode = Glm5SoloMode::Auto;
        plan.solo_k = 7;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        const Run got = spec_run(s, plan, nullptr, &full);
        same_as_serial(got, ref, "repeat " + std::to_string(it));
        steps += got.st.steps();
        gen += (long long)got.gen.size();
        acc += got.st.accepted;
        drafted += got.st.drafted;
    }
    std::printf("  repeating text (auto): %lld steps for %lld tokens, accepted %lld / %lld\n", steps, gen, acc, drafted);
    check(steps * 2 < gen, "repeating text: fewer than half as many target steps as tokens");
    check(acc * 10 >= drafted * 8, "repeating text: >= 80% of the drafts are accepted");
    if (g_failed == before) pass("prose: no regression; repeating text: fewer steps");
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Sampled losslessness
// ---------------------------------------------------------------------------------------------------------------

static void test_sampled_lossless() {
    const int before = g_failed;
    std::mt19937_64 rng(4242);
    long long accepted = 0, rounds = 0;
    for (int it = 0; it < 500; ++it) {
        Setup s;
        s.lm.kind = (Lm)(rng() % 3);
        s.lm.salt = 1 + rng() % 500;
        s.lm.eos_mod = (rng() % 3 == 0) ? 0 : (int)(60 + rng() % 200);
        const int lens[] = {1, 4, 20, 60};
        s.prompt = make_prompt(s.lm, rng, lens[rng() % 4], rng() % 2 == 0);
        const int mts[] = {1, 2, 5, 40, 120, 200};
        s.max_tokens = mts[rng() % 6];
        s.max_seq = (rng() % 5 == 0) ? (int)s.prompt.size() + 2 + (int)(rng() % 30) : 4096;
        s.stop_on_eos = rng() % 2 == 0;
        s.greedy = false;
        s.seed = rng();
        s.chunk = (int)(1 + rng() % 40);
        Glm5SpecPlan plan;
        plan.mode = rng() % 2 == 0 ? Glm5SoloMode::Auto : Glm5SoloMode::On;
        const int ks[] = {1, 3, 7, 15};
        plan.solo_k = ks[rng() % 4];
        plan.adaptive = rng() % 2 == 0;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        const Run got = spec_run(s, plan, nullptr, &full);
        const std::string tag = "sampled case " + std::to_string(it);
        if (!same_as_serial(got, ref, tag)) break;
        check(got.draws == (long long)got.gen.size(), tag + ": exactly one draw per generated token");
        accepted += got.st.accepted;
        rounds += got.st.rounds;
    }
    check(rounds > 0 && accepted > 0, "the sampled sweep exercised accepted drafts (" + std::to_string(accepted) + ")");
    if (g_failed == before) pass("sampled: same stream, one RNG draw per emitted token (500 configurations)");
}

// ---------------------------------------------------------------------------------------------------------------
// 4. MTP protocol
// ---------------------------------------------------------------------------------------------------------------

static void test_mtp_protocol() {
    const int before = g_failed;
    std::mt19937_64 rng(99);
    struct Geo {
        int context, batch, max_k;
    };
    const Geo geos[] = {{3, 16, 15}, {5, 16, 15}, {16, 16, 15}, {64, 16, 15}, {5, 4, 3}, {1, 16, 15}, {1024, 16, 15}};
    long long restarts = 0, cached = 0, capw = 0, catw = 0, big = 0, proposes = 0, mtp_rounds = 0, batches = 0, solo_rounds = 0;
    long long dis_greedy = 0;
    for (int it = 0; it < 420; ++it) {
        const Geo g = geos[rng() % 7];
        Setup s;
        s.lm.kind = (Lm)(rng() % 3);
        s.lm.salt = 1 + rng() % 300;
        s.lm.eos_mod = (rng() % 3 == 0) ? 0 : (int)(80 + rng() % 200);
        const int lens[] = {1, 2, 4, 9, 40, 130};
        s.prompt = make_prompt(s.lm, rng, lens[rng() % 6], rng() % 2 == 0);
        const int mts[] = {2, 7, 30, 90, 200};
        s.max_tokens = mts[rng() % 5];
        s.max_seq = (rng() % 6 == 0) ? (int)s.prompt.size() + 2 + (int)(rng() % 30) : 4096;
        s.stop_on_eos = rng() % 2 == 0;
        s.greedy = rng() % 2 == 0;
        s.seed = rng();
        const int chunks[] = {1, 7, 64, 256};
        s.chunk = chunks[rng() % 4];
        Glm5SpecPlan plan;
        const int modes = (int)(rng() % 3);
        plan.mode = modes == 0 ? Glm5SoloMode::Off : (modes == 1 ? Glm5SoloMode::Auto : Glm5SoloMode::On);
        const int sks[] = {1, 3, 7, 15};
        plan.solo_k = plan.solo_on() ? std::min(g.max_k, sks[rng() % 4]) : 0;
        plan.adaptive = rng() % 2 == 0;
        plan.mtp_k = 1 + (int)(rng() % 4);
        plan.mtp_k = std::min(plan.mtp_k, g.max_k);
        plan.have_block = true;
        const int accs[] = {0, 50, 100};
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        MockBlock blk(g.context, g.batch);
        blk.acc_pct = accs[rng() % 3];
        blk.set_ref(full);
        const Run got = spec_run(s, plan, &blk, &full);
        const std::string tag = "mtp case " + std::to_string(it) + " (ctx " + std::to_string(g.context) + " acc " + std::to_string(blk.acc_pct) + ")";
        if (!same_as_serial(got, ref, tag)) {
            std::printf("  kind=%d plen=%zu max_tokens=%d greedy=%d mode=%d mtp_k=%d solo_k=%d chunk=%d\n", (int)s.lm.kind, s.prompt.size(),
                        s.max_tokens, s.greedy, (int)plan.mode, plan.mtp_k, plan.solo_k, s.chunk);
            break;
        }
        if (s.greedy) ++dis_greedy;
        check(got.st.mtp_accepted <= got.st.mtp_drafted, tag + ": mtp accepted <= drafted");
        check(got.st.accepted <= got.st.drafted, tag + ": accepted <= drafted");
        for (int k : blk.propose_k) {
            check(k >= 1 && k <= plan.mtp_k, tag + ": proposal k within --mtp-k");
        }
        restarts += blk.restarts;
        cached += blk.cached;
        capw += blk.capture_wraps;
        catw += blk.catchup_wraps;
        big += blk.big_captures;
        proposes += blk.proposes;
        batches += blk.batches;
        mtp_rounds += got.st.mtp_rounds;
        solo_rounds += got.st.solo_rounds;
    }
    std::printf("  mtp sweep: %lld proposals, %lld mtp rounds, %lld solo rounds, %lld restarts, %lld cached, %lld catch-up batches, "
                "%lld capture wraps, %lld catch-up wraps, %lld big-chunk captures\n",
                proposes, mtp_rounds, solo_rounds, restarts, cached, batches, capw, catw, big);
    check(proposes > 0 && mtp_rounds > 0 && solo_rounds > 0, "both drafters ran in the sweep");
    check(restarts > 0, "the sweep restarted the block window (gap > context)");
    check(capw > 0 && catw > 0, "the sweep wrapped the ring in capture and in catch-up");
    check(big > 0, "the sweep captured prefill chunks larger than the ring");
    check(dis_greedy > 0, "the sweep ran greedy");
    if (g_failed == before) pass("MTP: block rows == serial rows, drafts == oracle, ndiff = 0 (420 configurations)");
}

// Direct protocol checks on the block mock: cached, restart, short prompt.
static void test_block_direct() {
    const int before = g_failed;
    MockLm lm;
    lm.kind = Lm::NGram;
    lm.salt = 3;
    std::mt19937_64 rng(5);
    // A serial-greedy stream gives the reference.
    Setup s;
    s.lm = lm;
    s.prompt = make_prompt(lm, rng, 12, true);
    s.max_tokens = 120;
    s.stop_on_eos = false;
    const Run ref = serial_run(s);
    const std::vector<int> full = full_stream(s, ref);

    MockTarget tg;
    tg.lm = &lm;
    tg.max_seq = 4096;
    MockBlock blk(8, 16);
    blk.lm = &lm;
    blk.acc_pct = 100;
    blk.set_ref(full);
    blk.clock = &tg.clock;
    tg.on_forward = [&](int pos, const std::vector<uint64_t>& hid) { blk.capture(pos, hid); };
    blk.begin((int)s.prompt.size());
    std::vector<float> logits;
    s.chunk = 5;
    prefill(tg, s, logits);
    std::vector<int32_t> hist(full.begin(), full.begin() + (long)s.prompt.size() + 1);
    int pos = (int)s.prompt.size();
    std::vector<int32_t> a, b;
    check(blk.mtp_propose(hist, pos, 3, a) == 3, "first proposal drafts 3");
    check(blk.cached == 0, "first proposal is not cached");
    check(blk.mtp_propose(hist, pos, 3, b) == 3, "second proposal at the same pos drafts 3");
    check(blk.cached == 1, "second proposal at the same pos is cached");
    check(a == b, "a cached proposal drafts the same tokens");
    // Serial steps for 5 positions (short gap), then propose.
    for (int i = 0; i < 5; ++i) {
        tg.forward({hist.back()}, pos, nullptr, false);
        ++pos;
        hist.push_back(full[(size_t)pos]);
    }
    a.clear();
    check(blk.mtp_propose(hist, pos, 2, a) == 2, "proposal after a short gap");
    check(blk.restarts == 0, "a gap within the window does not restart");
    // A long serial stretch: the window restarts.
    for (int i = 0; i < 40; ++i) {
        tg.forward({hist.back()}, pos, nullptr, false);
        ++pos;
        hist.push_back(full[(size_t)pos]);
    }
    a.clear();
    check(blk.mtp_propose(hist, pos, 4, a) == 4, "proposal after a long gap");
    check(blk.restarts == 1 && blk.seq.base() == glm5_mtp_align_base(pos - 8),
          "a gap longer than the window restarts at pos - context (base aligned to 4)");
    check((blk.seq.base() & 3) == 0, "restarted window base is a multiple of 4");
    // A prompt shorter than the context: the window starts at 0.
    Glm5MtpSeq q(64, 16);
    q.begin(5);
    check(q.base() == 0 && q.committed() == 0, "short prompt: base 0");
    Glm5MtpSeq dflt;
    check(dflt.context() == 512 && kGlm5MtpDefaultContext == 512, "default MTP context is 512");
    Glm5MtpSeq aln(64, 16);
    aln.begin(70);
    check(aln.base() == 4 && (aln.base() & 3) == 0, "window base rounds down to a multiple of 4");
    const Glm5MtpSeq::Plan p = q.plan_catchup(5);
    check(p.batches.size() == 1 && p.batches[0].first_pos == 0 && p.batches[0].rows == 5 && !p.restart, "short prompt: one batch of 5 rows");
    check(throws([&] { Glm5MtpSeq z(64, 16); z.plan_catchup(3); }), "proposal without begin() throws");
    check(throws([&] { Glm5MtpSeq z(0, 16); }) && throws([&] { Glm5MtpSeq z(2000, 16); }), "context range enforced");
    // plan_capture geometry.
    Glm5MtpSeq cap(5, 16);  // ring 24
    Glm5MtpSeq::Seg sg[2];
    cap.begin(10);
    check(cap.ring_rows() == 24, "ring keeps context + batch + 3 rows for base alignment");
    check(cap.plan_capture(22, 4, sg) == 2 && sg[0].slot == 22 && sg[0].n == 2 && sg[1].slot == 0 && sg[1].row == 2 && sg[1].n == 2, "capture wraps in two segments");
    check(cap.plan_capture(0, 100, sg) >= 1 && sg[0].row + sg[0].n <= 100, "capture of a huge chunk keeps only the last ring_rows rows");
    int total = 0;
    const int nseg = cap.plan_capture(0, 100, sg);
    for (int i = 0; i < nseg; ++i) total += sg[i].n;
    check(total == 24 && sg[0].row == 76, "huge chunk: the last 24 rows (row0 = 76)");
    if (g_failed == before) pass("draft-block protocol: cached, restart, short prompt, ring geometry");
}

// Hybrid stacking: SoloSpec chains of >= 4 beat MTP, MTP covers the rest, and the drafter stays in step.
static void test_hybrid() {
    const int before = g_failed;
    std::mt19937_64 rng(2024);
    long long mtp_calls = 0, rounds_total = 0, solo_rounds = 0, mtp_rounds = 0, steps = 0, gen = 0, skipped_calls = 0;
    for (int it = 0; it < 24; ++it) {
        Setup s;
        s.lm.kind = it % 2 == 0 ? Lm::NGram : Lm::Mixed;
        s.lm.salt = 40 + (uint64_t)it;
        s.prompt = make_prompt(s.lm, rng, 50, true);
        s.max_tokens = 300;
        s.stop_on_eos = false;
        s.greedy = it % 3 != 0;
        s.seed = rng();
        Glm5SpecPlan plan;
        plan.mode = Glm5SoloMode::Auto;
        plan.solo_k = 7;
        plan.mtp_k = 2;
        plan.have_block = true;
        const Run ref = serial_run(s);
        const std::vector<int> full = full_stream(s, ref);
        MockBlock blk(64, 16);
        blk.acc_pct = it % 4 == 0 ? 50 : 100;
        blk.set_ref(full);
        const Run got = spec_run(s, plan, &blk, &full);
        same_as_serial(got, ref, "hybrid " + std::to_string(it));
        mtp_calls += blk.proposes;
        rounds_total += got.st.rounds;
        solo_rounds += got.st.solo_rounds;
        mtp_rounds += got.st.mtp_rounds;
        steps += got.st.steps();
        gen += (long long)got.gen.size();
        skipped_calls += got.st.steps() - blk.proposes;
    }
    std::printf("  hybrid: %lld rounds (solo %lld, mtp %lld), %lld mtp_propose calls, %lld steps for %lld tokens\n", rounds_total, solo_rounds,
                mtp_rounds, mtp_calls, steps, gen);
    check(solo_rounds > 0 && mtp_rounds > 0, "hybrid: both SoloSpec chains and MTP chains are verified");
    check(skipped_calls > 0, "hybrid: a long SoloSpec chain skips the draft block (fewer mtp_propose calls than steps)");
    check(steps * 2 < gen, "hybrid: under half of the tokens cost a target step on a repeating / mostly repeating target");

    // MTP alone (SoloSpec off) at 100% draft accuracy beats serial; at 0% the back-off bounds the waste.
    long long r100 = 0, g100 = 0, rows0 = 0, g0 = 0, skips0 = 0;
    for (int it = 0; it < 8; ++it) {
        for (int acc : {100, 0}) {
            Setup s;
            s.lm.kind = Lm::NGram;
            s.lm.salt = 60 + (uint64_t)it;
            s.prompt = make_prompt(s.lm, rng, 30, true);
            s.max_tokens = 200;
            s.stop_on_eos = false;
            Glm5SpecPlan plan;
            plan.mode = Glm5SoloMode::Off;
            plan.mtp_k = 3;
            plan.have_block = true;
            const Run ref = serial_run(s);
            const std::vector<int> full = full_stream(s, ref);
            MockBlock blk(64, 16);
            blk.acc_pct = acc;
            blk.set_ref(full);
            const Run got = spec_run(s, plan, &blk, &full);
            same_as_serial(got, ref, "mtp-only " + std::to_string(it) + " acc " + std::to_string(acc));
            check(got.st.solo_rounds == 0, "mtp-only: no SoloSpec chains");
            if (acc == 100) {
                r100 += got.st.steps();
                g100 += (long long)got.gen.size();
                check(got.st.mtp_accepted == got.st.mtp_drafted || got.st.mtp_accepted + 3 >= got.st.mtp_drafted, "100% drafter is (nearly) always accepted");
            } else {
                rows0 += got.verify_rows;
                g0 += (long long)got.gen.size();
                skips0 += got.st.mtp_backoff_skips;
                MockBlock retry(64, 16);
                retry.acc_pct = 0;
                retry.set_ref(full);
                const Run shorter = spec_run(s, plan, &retry, &full, {}, true);
                same_as_serial(shorter, ref, "short back-off preserves the serial stream");
                check(shorter.st.mtp_backoff_skips > 0 && shorter.st.mtp_backoff_skips < got.st.mtp_backoff_skips,
                      "short back-off retries earlier after repeated rejections");
                check(got.st.mtp_accepted == 0 || got.st.mtp_accepted * 8 < got.st.mtp_drafted + 8, "0% drafter is rejected");
            }
        }
    }
    std::printf("  mtp-only: acc100 %lld steps / %lld tokens; acc0 %lld verify rows / %lld tokens, %lld back-off skips\n", r100, g100, rows0, g0, skips0);
    check(r100 * 3 < g100 * 2, "mtp-only at 100%: well under 2/3 of the tokens cost a step");
    check(skips0 > 0, "mtp-only at 0%: the zero-accept back-off engaged");
    check(rows0 * 100 <= g0 * 40, "mtp-only at 0%: the back-off keeps the verify rows <= 40% of the tokens");
    if (g_failed == before) pass("hybrid stacking and MTP-only back-off");
}

// The abort probe ends the session between rounds and a stop callback ends it inside a span.
static void test_abort_and_stop() {
    const int before = g_failed;
    std::mt19937_64 rng(8);
    Setup s;
    s.lm.kind = Lm::NGram;
    s.lm.salt = 9;
    s.prompt = make_prompt(s.lm, rng, 40, true);
    s.max_tokens = 200;
    s.stop_on_eos = false;
    Glm5SpecPlan plan;
    plan.mode = Glm5SoloMode::On;
    plan.solo_k = 7;
    const Run ref = serial_run(s);
    const std::vector<int> full = full_stream(s, ref);
    int polls = 0;
    const Run got = spec_run(s, plan, nullptr, &full, [&] { return ++polls > 5; });
    check(got.gen.size() < 200 && got.st.steps() <= 6, "abort ends the session within one round");
    check(std::equal(got.gen.begin(), got.gen.end(), ref.gen.begin()), "an aborted run is a prefix of the serial stream");

    // A client that leaves mid-span: emit returns hit_eos after 9 tokens.
    for (int stop_at : {1, 2, 5, 9, 31}) {
        MockTarget tg;
        tg.lm = &s.lm;
        tg.max_seq = 4096;
        tg.ref = &full;
        RngPick pick(1);
        std::vector<float> logits;
        Setup s2 = s;
        s2.chunk = 64;
        const int argmax0 = prefill(tg, s2, logits);
        std::vector<int> gen{argmax0};
        bool hit = false;
        int count = 1;
        Glm5SpecConfig cfg;
        cfg.plan = plan;
        cfg.max_tokens = 200;
        cfg.max_seq = 4096;
        cfg.vocab = V;
        cfg.clock_ms = [&] { return tg.clock; };
        Glm5NoMtp none;
        auto emit = [&](int, bool& h) {
            if (++count >= stop_at) h = true;
        };
        glm5_spec_decode(tg, none, pick, emit, cfg, s.prompt, gen, hit, argmax0);
        check(hit && (int)gen.size() == std::max(stop_at, 2) && std::equal(gen.begin(), gen.end(), ref.gen.begin()),
              "client stop after " + std::to_string(stop_at) + " tokens: serial prefix");
        check((int)tg.toks.size() == (int)s.prompt.size() + (int)gen.size() - 1, "client stop: committed state ends at the last emitted token");
    }
    // Fail-closed driver contracts.
    {
        MockTarget tg;
        tg.lm = &s.lm;
        tg.max_seq = 4096;
        Glm5SpecConfig cfg;
        cfg.plan = plan;
        cfg.max_tokens = 10;
        cfg.max_seq = 4096;
        cfg.vocab = V;
        Glm5NoMtp none;
        RngPick pick(1);
        std::vector<int> gen{1, 2};
        bool hit = false;
        auto emit = [](int, bool&) {};
        check(throws([&] { glm5_spec_decode(tg, none, pick, emit, cfg, s.prompt, gen, hit, 0); }), "driver needs exactly the first token");
    }
    if (g_failed == before) pass("abort probe, client stop inside a span, driver contracts");
}

static void test_mtp_rejection_sampling() {
    const int before = g_failed;
    Setup s;
    s.lm = {Lm::Mixed, 777, 0};
    s.prompt = {10, 11, 12, 13, 14, 15, 16, 17};
    s.max_tokens = 80;
    s.greedy = false;

    MockTarget tg;
    tg.lm = &s.lm;
    tg.max_seq = 4096;
    std::vector<float> logits;
    const int argmax0 = prefill(tg, s, logits);
    Sampler sampler(42);
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 0;

    std::vector<int> gen{sampler.sample_one(logits.data(), V, sp)};
    bool hit = false;
    Glm5SpecConfig cfg;
    cfg.plan.mode = Glm5SoloMode::Off;
    cfg.plan.mtp_k = 3;
    cfg.plan.have_block = true;
    cfg.max_tokens = s.max_tokens;
    cfg.max_seq = 4096;
    cfg.vocab = V;
    cfg.greedy = false;
    cfg.clock_ms = [&] { return tg.clock; };
    // Oracle drafter: drafts from the exact target logits distribution using sample_with_probs -> Leviathan
    // rejection sampling must achieve 100.0% acceptance even at T=1.0!
    cfg.mtp_propose_dist = [&](const std::vector<int32_t>& hist, int /*pos*/, int k_req,
                               std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                               std::vector<std::vector<float>>& q_probs) {
        std::vector<int32_t> cur(hist.begin(), hist.end());
        std::vector<float> row(V);
        for (int j = 0; j < k_req; ++j) {
            uint64_t phv = 0;
            for (int32_t t : cur) phv = ph_step(phv, t);
            const size_t n = cur.size();
            const int nx = s.lm.next(phv, cur[n - 1], n > 1 ? cur[n - 2] : 0);
            for (int v = 0; v < V; ++v)
                row[(size_t)v] = (float)((mix(phv ^ ((uint64_t)v << 17)) >> 40) & 0xFFFF) / 65536.0f;
            row[(size_t)nx] += 3.0f;
            std::vector<int> qi;
            std::vector<float> qp;
            const int dtok = sampler.sample_with_probs(row.data(), V, sp, qi, qp);
            out_d.push_back(dtok);
            q_ids.push_back(std::move(qi));
            q_probs.push_back(std::move(qp));
            cur.push_back(dtok);
        }
        return k_req;
    };
    cfg.verify_dist = [&](const float* row, int draft_tok, const int* q_ids, const float* q_probs,
                          int n_q, int& repl) {
        return sampler.verify_draft_token_dist(row, V, draft_tok, q_ids, q_probs, n_q, sp, repl);
    };
    Glm5NoMtp dummy_mtp;
    auto pick = [&](const float* row) { return sampler.sample_one(row, V, sp); };
    auto emit = [&](int, bool&) {};
    const Glm5SpecStats st = glm5_spec_decode(tg, dummy_mtp, pick, emit, cfg, s.prompt, gen, hit, argmax0);
    check(st.mtp_drafted > 30 && st.mtp_accepted == st.mtp_drafted,
          "oracle Leviathan rejection sampling at T=1.0 accepts 100% (" + std::to_string(st.mtp_accepted) + "/" +
              std::to_string(st.mtp_drafted) + ")");
    check((int)gen.size() == s.max_tokens, "emitted exact requested token count");
    check((int)tg.toks.size() == (int)s.prompt.size() + (int)gen.size() - 1, "committed state matches emitted tokens");
    if (g_failed == before) pass("GLM-5.3 Layer-45 MTP lossless Leviathan rejection sampling");
}

void test_mtp_sampled_eos_no_duplicate() {
    const int before = g_failed;
    // Regression for P0 duplicate-EOS bug in glm5_spec.hpp when stop_on_eos == false (--ignore-eos):
    // when drafts[d] is accepted and is in eos, it must be emitted once (as bonus), not twice.
    struct MiniTarget {
        int pos = 0;
        void rollback(int next_pos) { pos = next_pos; }
        int forward(const std::vector<int32_t>& toks, int, std::vector<float>* out, bool) {
            const int n = (int)toks.size();
            pos += n;
            if (out) {
                out->assign((size_t)n * 8u, 0.0f);
                for (int i = 0; i < n; ++i) (*out)[(size_t)i * 8u + 3u] = 10.0f;
            }
            return 3;
        }
    } tg;
    Glm5SpecConfig cfg{};
    cfg.plan.mode = Glm5SoloMode::Off;
    cfg.plan.mtp_k = 2;
    cfg.plan.have_block = true;
    cfg.greedy = false;
    cfg.max_tokens = 4;
    cfg.max_seq = 64;
    cfg.vocab = 8;
    const std::set<int> eos_set = {2};
    cfg.eos = &eos_set;
    int round = 0;
    cfg.mtp_propose_dist = [&](std::span<const int32_t>, int, int k_req,
                               std::vector<int32_t>& out_d, std::vector<std::vector<int>>& q_ids,
                               std::vector<std::vector<float>>& q_probs) {
        if (round++ == 0) {
            out_d = {1, 2};
            q_ids = {{1}, {2}};
            q_probs = {{1.0f}, {1.0f}};
            return 2;
        }
        (void)k_req;
        return 0;
    };
    cfg.verify_dist = [&](const float*, int, const int*, const float*, int, int&) {
        return true; // accept both draft 1 and draft 2 (EOS)
    };
    Glm5NoMtp dummy_mtp;
    auto pick = [&](const float*) { return 3; };
    std::vector<int> emitted_seq;
    auto emit = [&](int t, bool& hit_eos) {
        emitted_seq.push_back(t);
        hit_eos = false; // --ignore-eos: stopping disabled
    };
    std::vector<int32_t> prompt = {0};
    std::vector<int> gen = {0};
    bool hit = false;
    glm5_spec_decode(tg, dummy_mtp, pick, emit, cfg, prompt, gen, hit, 0);
    const std::vector<int> expected = {1, 2, 3};
    check(emitted_seq == expected, "sampled MTP with ignore-eos emits accepted EOS once (no duplicate)");
    if (g_failed == before) pass("GLM-5.3 sampled MTP no duplicate EOS");
}

int main() {
    test_plan();
    test_backoff_and_gate();
    test_greedy_lossless();
    test_prose_and_repeat();
    test_sampled_lossless();
    test_mtp_protocol();
    test_block_direct();
    test_hybrid();
    test_abort_and_stop();
    test_mtp_rejection_sampling();
    test_mtp_sampled_eos_no_duplicate();
    std::printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
