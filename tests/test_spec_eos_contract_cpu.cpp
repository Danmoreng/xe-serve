// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Universal speculative accepted-draft-EOS and KV/prefix-cache commit contract tests (GPU-free).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_spec_eos_contract_cpu.cpp -o /tmp/test_spec_eos_contract && /tmp/test_spec_eos_contract
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -Isrc tests/test_spec_eos_contract_cpu.cpp -o /tmp/test_spec_eos_contract_asan && /tmp/test_spec_eos_contract_asan
//
// Verifies the universal invariants enforced across all speculative verify / emission loops:
//   1. Accepted-draft EOS (d == 0, mid, last): clamps accepted=d, bonus=drafts[d], n_commit=1+d;
//      never emits trailing drafts or a phantom bonus token after EOS; stop_reason is eos.
//   2. Bonus EOS: commits 1+accepted rows (anchor + accepted non-EOS drafts), never writes the
//      uncommitted bonus EOS into KV / prefix-cache history; pos == history.size().
//   3. Mid-draft non-EOS stop (stop-string / callback / guard): breaks immediately, emits no
//      trailing draft or bonus, and invalidates live prefix-cache state cleanly (fail-closed).
//   4. stop_on_eos == false (--ignore-eos) and max_tokens boundary interactions.
//   5. Shared helpers: clamp_spec_accepted / clamp_spec_accepted_tokens, xe_verify_choice_match,
//      solospec_verify, and glm5_spec_decode end-to-end KV rollback + history invariant.

#include "glm5_spec.hpp"
#include "solospec.hpp"
#include "spec_adaptive_backoff.hpp"
#include "xe_core/spec_verify.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

using namespace xe2;

static constexpr int kEos1 = 2;
static constexpr int kEos2 = 151645;

// Reference speculative round model matching the engine contract:
// verify [anchor, drafts[0..k-1]], clamp before commit, commit n_commit rows to KV & prefix cache,
// emit accepted drafts + bonus, and invalidate live cache if a non-EOS callback stops mid-span.
struct RoundOutcome {
    std::vector<int> emitted;
    std::vector<int> kv_history;
    int pos = 0;
    bool hit_eos = false;
    bool live_cache_valid = true;
    std::string stop_reason;
};

template <class Callback>
static RoundOutcome run_spec_round(const std::vector<int>& prefix,
                                   int anchor,
                                   const std::vector<int>& drafts,
                                   int raw_accepted,
                                   int raw_bonus,
                                   int emitted_so_far,
                                   int max_tokens,
                                   bool stop_on_eos,
                                   const std::set<int>& eos_ids,
                                   Callback&& cb_keep) {
    RoundOutcome out;
    out.kv_history = prefix;
    out.pos = (int)prefix.size();

    int n_acc = raw_accepted;
    int bonus = raw_bonus;
    const int n_commit = clamp_spec_accepted_tokens(
        drafts.data(), n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);

    // Commit strictly [anchor, drafts[0..n_acc-1]] (n_commit == 1 + n_acc rows) to KV.
    std::vector<int> v_toks;
    v_toks.push_back(anchor);
    for (int d : drafts) v_toks.push_back(d);
    for (int c = 0; c < n_commit; ++c) out.kv_history.push_back(v_toks[(size_t)c]);
    out.pos += n_commit;

    bool mid_span_cb_stop = false;
    int gen_count = emitted_so_far;
    for (int d = 0; d < n_acc && !out.hit_eos && gen_count < max_tokens; ++d) {
        const int tok = drafts[(size_t)d];
        out.emitted.push_back(tok);
        ++gen_count;
        const bool is_eos = stop_on_eos && (eos_ids.count(tok) > 0);
        const bool keep = !is_eos && cb_keep(tok);
        if (is_eos || !keep) {
            out.hit_eos = true;
            out.stop_reason = is_eos ? "eos" : "stop";
            if (!is_eos) mid_span_cb_stop = true;
            break;
        }
    }
    if (!out.hit_eos && gen_count < max_tokens) {
        out.emitted.push_back(bonus);
        ++gen_count;
        const bool is_eos = stop_on_eos && (eos_ids.count(bonus) > 0);
        const bool keep = !is_eos && cb_keep(bonus);
        if (is_eos || !keep) {
            out.hit_eos = true;
            out.stop_reason = is_eos ? "eos" : "stop";
        }
    }
    if (!out.hit_eos && gen_count >= max_tokens) {
        out.stop_reason = "length";
    }
    if (mid_span_cb_stop) {
        out.live_cache_valid = false;
    }
    return out;
}

static void test_accepted_draft_eos() {
    const std::set<int> eos = {kEos1, kEos2};
    const std::vector<int> prefix = {10, 11, 12};
    auto always_keep = [](int) { return true; };

    // Case A: accepted draft EOS at d == 0 (all 3 drafts accepted, phantom bonus = 999)
    {
        const auto r = run_spec_round(prefix, /*anchor=*/13, /*drafts=*/{kEos1, 20, 21},
                                      /*raw_acc=*/3, /*raw_bonus=*/999,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, true, eos, always_keep);
        check("accepted-draft EOS at d==0 emits only EOS (no trailing draft or phantom bonus)",
              r.emitted == std::vector<int>({kEos1}) && r.hit_eos && r.stop_reason == "eos");
        check("accepted-draft EOS at d==0 commits only anchor to KV and keeps pos == history.size()",
              r.kv_history == std::vector<int>({10, 11, 12, 13}) && r.pos == 4 &&
              (int)r.kv_history.size() == r.pos && r.live_cache_valid);
    }

    // Case B: accepted draft EOS at d == 1 (middle of span)
    {
        const auto r = run_spec_round(prefix, /*anchor=*/13, /*drafts=*/{14, kEos2, 22, 23},
                                      /*raw_acc=*/4, /*raw_bonus=*/888,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, true, eos, always_keep);
        check("accepted-draft EOS at mid (d==1) emits [14, kEos2] and drops trailing drafts + bonus",
              r.emitted == std::vector<int>({14, kEos2}) && r.hit_eos && r.stop_reason == "eos");
        check("accepted-draft EOS at mid (d==1) commits [anchor, 14] and excludes kEos2 from KV",
              r.kv_history == std::vector<int>({10, 11, 12, 13, 14}) && r.pos == 5 &&
              (int)r.kv_history.size() == r.pos && r.live_cache_valid);
    }

    // Case C: accepted draft EOS at d == raw_acc - 1 (last accepted draft)
    {
        const auto r = run_spec_round(prefix, /*anchor=*/13, /*drafts=*/{14, 15, kEos1},
                                      /*raw_acc=*/3, /*raw_bonus=*/777,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, true, eos, always_keep);
        check("accepted-draft EOS at last (d==2) emits [14, 15, kEos1] with no phantom bonus 777",
              r.emitted == std::vector<int>({14, 15, kEos1}) && r.hit_eos && r.stop_reason == "eos");
        check("accepted-draft EOS at last (d==2) commits [anchor, 14, 15] only",
              r.kv_history == std::vector<int>({10, 11, 12, 13, 14, 15}) && r.pos == 6 &&
              (int)r.kv_history.size() == r.pos && r.live_cache_valid);
    }
}

static void test_bonus_eos_and_ignore_eos() {
    const std::set<int> eos = {kEos1, kEos2};
    const std::vector<int> prefix = {10, 11};
    auto always_keep = [](int) { return true; };

    // Bonus token is EOS; accepted drafts are non-EOS
    {
        const auto r = run_spec_round(prefix, /*anchor=*/12, /*drafts=*/{13, 14},
                                      /*raw_acc=*/2, /*raw_bonus=*/kEos2,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, true, eos, always_keep);
        check("bonus EOS emits all accepted drafts + bonus EOS and stops with eos",
              r.emitted == std::vector<int>({13, 14, kEos2}) && r.hit_eos && r.stop_reason == "eos");
        check("bonus EOS never records uncommitted bonus EOS in KV history (pos == history.size())",
              r.kv_history == std::vector<int>({10, 11, 12, 13, 14}) && r.pos == 5 &&
              (int)r.kv_history.size() == r.pos && r.live_cache_valid);
    }

    // stop_on_eos == false (--ignore-eos) must not clamp on EOS draft
    {
        const auto r = run_spec_round(prefix, /*anchor=*/12, /*drafts=*/{kEos1, 14},
                                      /*raw_acc=*/2, /*raw_bonus=*/15,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, /*stop_on_eos=*/false, eos, always_keep);
        check("stop_on_eos==false does not clamp EOS draft and emits full span + bonus",
              r.emitted == std::vector<int>({kEos1, 14, 15}) && !r.hit_eos);
        check("stop_on_eos==false commits [anchor, kEos1, 14] and keeps pos == history.size()",
              r.kv_history == std::vector<int>({10, 11, 12, kEos1, 14}) && r.pos == 5 &&
              (int)r.kv_history.size() == r.pos);
    }
}

static void test_mid_draft_stop_and_max_tokens() {
    const std::set<int> eos = {kEos1};
    const std::vector<int> prefix = {10, 11};

    // Mid-draft non-EOS stop (stop-string / callback / guard on token 14)
    {
        auto stop_on_14 = [](int tok) { return tok != 14; };
        const auto r = run_spec_round(prefix, /*anchor=*/12, /*drafts=*/{13, 14, 15},
                                      /*raw_acc=*/3, /*raw_bonus=*/16,
                                      /*emitted_so_far=*/1, /*max_tokens=*/64, true, eos, stop_on_14);
        check("mid-draft stop-string breaks immediately without emitting trailing draft or bonus",
              r.emitted == std::vector<int>({13, 14}) && r.hit_eos && r.stop_reason == "stop");
        check("mid-draft stop-string invalidates live prefix cache cleanly",
              !r.live_cache_valid && (int)r.kv_history.size() == r.pos);
    }

    // max_tokens reached mid-draft
    {
        auto always_keep = [](int) { return true; };
        const auto r = run_spec_round(prefix, /*anchor=*/12, /*drafts=*/{13, 14, 15},
                                      /*raw_acc=*/3, /*raw_bonus=*/16,
                                      /*emitted_so_far=*/8, /*max_tokens=*/10, true, eos, always_keep);
        check("max_tokens mid-draft clamps accepted to 1 and emits [13, 14] with length stop",
              r.emitted == std::vector<int>({13, 14}) && !r.hit_eos && r.stop_reason == "length");
        check("max_tokens mid-draft commits only [anchor, 13] and keeps pos == history.size()",
              r.kv_history == std::vector<int>({10, 11, 12, 13}) && r.pos == 4 &&
              (int)r.kv_history.size() == r.pos);
    }
}

static void test_choice_match_and_solospec_verify() {
    const std::set<int> eos = {kEos1};
    const int drafts[] = {100, kEos1, 102};

    // xe_verify_choice_match (NemotronH / LFM3)
    {
        int picks = 0;
        const auto vr = xe2::core::xe_verify_choice_match(
            drafts, 3, /*gen_size=*/1, /*max_tokens=*/64,
            [&](int r) {
                ++picks;
                return r < 3 ? drafts[r] : 999;
            },
            [&](int t) { return eos.count(t) > 0; });
        check("xe_verify_choice_match stops at accepted-draft EOS without probing later rows",
              vr.accepted == 1 && vr.bonus == kEos1 && picks == 2);
    }

    // solospec_verify (GLM-5.3 / SoloSpec)
    {
        int picks = 0;
        const SoloVerdict v = solospec_verify(
            drafts, 3,
            [&](int r) {
                ++picks;
                return r < 3 ? drafts[r] : 999;
            },
            eos);
        check("solospec_verify stops at accepted-draft EOS as bonus without probing later rows",
              v.accepted == 1 && v.bonus == kEos1 && !v.forced && picks == 2);
    }
}

static void test_glm5_spec_decode_kv_history_invariant() {
    // End-to-end check on glm5_spec_decode: draft[1] is EOS; target accepts [40, kEos1, 42]
    // and would have predicted 99 on row 3. Verify no phantom bonus and exact KV rollback.
    struct FakeTarget {
        int vocab = 64;
        std::vector<int> kv;
        int forward(const std::vector<int32_t>& t, int at, std::vector<float>* logits, bool all) {
            kv.resize((size_t)at);
            for (int32_t id : t) kv.push_back((int)id);
            const int rows = all ? (int)t.size() : 1;
            if (logits) {
                logits->assign((size_t)rows * (size_t)vocab, -10.0f);
                for (int r = 0; r < rows; ++r) {
                    const int pred = predict(at + r);
                    (*logits)[(size_t)r * (size_t)vocab + (size_t)pred] = 10.0f;
                }
            }
            return predict(at + (int)t.size() - 1);
        }
        void rollback(int keep) {
            if (keep >= 0 && (size_t)keep < kv.size()) kv.resize((size_t)keep);
        }
        static int predict(int pos) {
            if (pos == 3) return 40;
            if (pos == 4) return kEos1;
            if (pos == 5) return 42;
            return 55;
        }
    };
    struct FakeMtp {
        int mtp_propose(const std::vector<int32_t>&, int, int k, std::vector<int32_t>& out) {
            const int seq[] = {40, kEos1, 42};
            const int n = std::min(k, 3);
            out.assign(seq, seq + n);
            return n;
        }
    };

    FakeTarget target;
    target.kv = {10, 11, 12};
    FakeMtp mtp;
    Glm5SpecConfig cfg;
    cfg.plan.mode = Glm5SoloMode::Off;
    cfg.plan.mtp_k = 3;
    cfg.max_tokens = 32;
    cfg.max_seq = 64;
    cfg.vocab = 64;
    cfg.greedy = true;
    const std::set<int> eos = {kEos1};
    cfg.eos = &eos;

    const std::vector<int> prompt = {10, 11, 12};
    std::vector<int> gen = {30};
    bool hit_eos = false;
    std::vector<int> emitted_stream;
    auto pick = [](const float*) { return 0; };
    auto emit = [&](int tok, bool& hit) {
        emitted_stream.push_back(tok);
        if (eos.count(tok)) hit = true;
    };

    (void)glm5_spec_decode(target, mtp, pick, emit, cfg, prompt, gen, hit_eos, 30);
    check("glm5_spec_decode breaks on accepted-draft EOS without emitting trailing draft or bonus",
          hit_eos && gen == std::vector<int>({30, 40, kEos1}) &&
          emitted_stream == std::vector<int>({40, kEos1}));
    check("glm5_spec_decode rolls back KV to committed [prompt, 30, 40] (excludes uncommitted EOS)",
          target.kv == std::vector<int>({10, 11, 12, 30, 40}));
}

int main() {
    test_accepted_draft_eos();
    test_bonus_eos_and_ignore_eos();
    test_mid_draft_stop_and_max_tokens();
    test_choice_match_and_solospec_verify();
    test_glm5_spec_decode_kv_history_invariant();
    if (g_failed != 0) {
        std::printf("\nFAILED: %d check(s)\n", g_failed);
        return 1;
    }
    std::printf("\nALL PASS\n");
    return 0;
}
