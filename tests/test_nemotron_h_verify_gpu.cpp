// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: NemotronH speculative verify + Mamba state commit against serial decode, on the real checkpoint.
//
// Serial reference: prompt, then K + 2 greedy decode steps (forward_batch M = 1); the Mamba conv + SSM state is read
// after every step. Then, for every j in 0..K, a fake drafter proposes the serial continuation with a known wrong
// token at draft position j (j == K: every draft right). One verify of the anchor + K drafts must give the serial
// tokens on rows 0..j, commit_verify(j + 1) must leave the recurrent state byte-identical to the serial state after
// j + 1 steps, and the next serial step must give the serial token (the rejected rows' K/V are overwritten).
// Negative controls: committing one row more (the wrong token) must give a different state, and the state after
// j + 1 rows must differ from the one after j + 2 (the comparison can fail).
// Prompt lengths cross the split-attention buckets (verify rows at positions 124..131 straddle 128).
// Sampled decoding: every verify row whose inputs match serial decode must give the serial step's full FP32 logit
// row, GPU top-k list and GPU top-64 + softmax mass bit for bit, so any sampler draw on that row is serial's draw.
//
//   cmake --build build --target test_nemotron_h_verify_gpu
//   flock /tmp/xe-gpu0.lock build/test_nemotron_h_verify_gpu <kernel_dir> <model_dir> [device_idx=0]
#include "../src/l0_runtime.hpp"
#include "../src/nemotron_h_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static void prefill(NemotronHEngine& e, const std::vector<int>& prompt, int& first) {
    std::vector<int> pos(prompt.size()), out(prompt.size());
    for (size_t i = 0; i < prompt.size(); ++i) pos[i] = (int)i;
    e.forward_batch(prompt.data(), pos.data(), (int)prompt.size(), out.data(), true);
    first = out.back();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <kernel_dir> <model_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1], mdir = argv[2];
    const int dev = argc > 3 ? std::atoi(argv[3]) : 0;
    L0Runtime l0(dev);
    NemotronHEngine e(l0, kdir, mdir, 4096);
    constexpr int K = NemotronHEngine::kMaxVerifyRows - 1;
    std::mt19937 rng(20261210);

    for (int n : {40, 124, 2044}) {
        std::vector<int> prompt((size_t)n);
        for (int& t : prompt) t = 1000 + (int)(rng() % 60000u);
        // Serial reference: t[0] from the prompt, t[s + 1] from the step at position n + s; S[s] after s steps.
        std::vector<int> t((size_t)K + 3);
        std::vector<std::vector<uint8_t>> S((size_t)K + 3);
        // Serial row data of the step at position n + s (the row verify row s must reproduce).
        struct RowData {
            std::vector<float> logits;
            float tk_v[20];
            int tk_i[20];
            GpuTop64Mass t64[2];
        };
        const int V = e.cfg_.vocab_size;
        const float temps[2] = {1.0f, 0.6f};
        std::vector<RowData> R((size_t)K + 2);
        prefill(e, prompt, t[0]);
        S[0] = e.read_recurrent_state();
        for (int s = 0; s <= K + 1; ++s) {
            int p = n + s;
            e.forward_batch(&t[(size_t)s], &p, 1, &t[(size_t)s + 1], true);
            S[(size_t)s + 1] = e.read_recurrent_state();
            RowData& rd = R[(size_t)s];
            rd.logits.resize((size_t)V);
            e.read_all_logits(rd.logits.data(), 1);
            e.read_topk_logits(1, 20, rd.tk_v, rd.tk_i);
            for (int q = 0; q < 2; ++q) e.read_top64_and_mass(temps[q], rd.t64[q]);
        }
        CHECK(S[1] != S[2], "n=%d: consecutive serial states are equal (the comparison would be blind)", n);

        for (int j = 0; j <= K; ++j) {
            for (int extra = 0; extra <= (j < K ? 1 : 0); ++extra) {
                int first = 0;
                prefill(e, prompt, first);
                CHECK(first == t[0], "n=%d: prefill token differs on repeat", n);
                std::vector<int> v((size_t)K + 1), out((size_t)K + 1, -1);
                for (int r = 0; r <= K; ++r) v[(size_t)r] = t[(size_t)r];
                if (j < K) v[(size_t)j + 1] = (t[(size_t)j + 1] + 7919) % e.cfg_.vocab_size;  // the wrong draft
                e.verify_rows(v.data(), n, K + 1, out.data());
                bool rows_ok = true;
                for (int r = 0; r <= j; ++r) rows_ok = rows_ok && out[(size_t)r] == t[(size_t)r + 1];
                CHECK(rows_ok, "n=%d j=%d: verify rows 0..j differ from serial decode", n, j);
                if (extra == 0) {
                    std::vector<float> lg((size_t)V);
                    for (int r = 0; r <= j; ++r) {
                        const RowData& rd = R[(size_t)r];
                        e.read_verify_logits(r, lg.data());
                        CHECK(std::memcmp(lg.data(), rd.logits.data(), (size_t)V * 4) == 0,
                              "n=%d j=%d row %d: FP32 logits differ from the serial step", n, j, r);
                        float tv[20];
                        int ti[20];
                        e.read_verify_topk(r, 20, tv, ti);
                        CHECK(std::memcmp(tv, rd.tk_v, sizeof tv) == 0 && std::memcmp(ti, rd.tk_i, sizeof ti) == 0,
                              "n=%d j=%d row %d: GPU top-20 differs from the serial step", n, j, r);
                        for (int q = 0; q < 2; ++q) {
                            GpuTop64Mass g;
                            e.read_verify_top64_and_mass(r, temps[q], g);
                            CHECK(std::memcmp(g.val, rd.t64[q].val, sizeof g.val) == 0 &&
                                      std::memcmp(g.idx, rd.t64[q].idx, sizeof g.idx) == 0 &&
                                      std::memcmp(&g.mass, &rd.t64[q].mass, 4) == 0 &&
                                      g.row_has_nan == rd.t64[q].row_has_nan,
                                  "n=%d j=%d row %d T=%.1f: GPU top-64 + mass differ from the serial step", n, j, r, temps[q]);
                        }
                    }
                }
                const int commit = j + 1 + extra;  // extra == 1: the negative control also commits the wrong row
                e.commit_verify(commit);
                const std::vector<uint8_t> st = e.read_recurrent_state();
                if (extra == 0) {
                    CHECK(st == S[(size_t)commit], "n=%d j=%d: state after commit(%d) != serial state", n, j, commit);
                    if (j + 2 <= K + 2) {
                        CHECK(st != S[(size_t)commit + 1], "n=%d j=%d: state equals the one a row later", n, j);
                    }
                    int p = n + commit, nxt = -1;
                    e.forward_batch(&t[(size_t)commit], &p, 1, &nxt, true);
                    CHECK(nxt == t[(size_t)commit + 1], "n=%d j=%d: serial step after the commit gives %d, serial %d", n, j, nxt,
                          t[(size_t)commit + 1]);
                    CHECK(e.read_recurrent_state() == S[(size_t)commit + 1], "n=%d j=%d: state after the next step differs", n, j);
                } else {
                    CHECK(st != S[(size_t)commit], "n=%d j=%d: committing the wrong row still matched (control)", n, j);
                }
            }
        }
        // M = 1 (no drafts) and a short verify.
        for (int m : {1, 3}) {
            int first = 0;
            prefill(e, prompt, first);
            std::vector<int> out((size_t)m);
            e.verify_rows(t.data(), n, m, out.data());
            bool ok = true;
            for (int r = 0; r < m; ++r) ok = ok && out[(size_t)r] == t[(size_t)r + 1];
            CHECK(ok, "n=%d M=%d: verify rows differ from serial", n, m);
            e.commit_verify(m);
            CHECK(e.read_recurrent_state() == S[(size_t)m], "n=%d M=%d: state after full commit differs", n, m);
        }
        std::printf("n=%d: serial tokens", n);
        for (int x : t) std::printf(" %d", x);
        std::printf("\n");
    }
    // Fail-closed API checks.
    {
        int first = 0;
        std::vector<int> prompt(16, 1234);
        prefill(e, prompt, first);
        int out[8];
        bool threw = false;
        try { int p = 15; e.verify_rows(&first, p, 1, out); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "verify at a stale position did not throw");
        e.verify_rows(&first, 16, 1, out);
        threw = false;
        try { int p = 17; e.forward_batch(&first, &p, 1, out, true); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "forward_batch during a pending verify did not throw");
        threw = false;
        try { e.commit_verify(2); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "commit of more rows than verified did not throw");
        e.commit_verify(1);
    }
    std::printf("test_nemotron_h_verify_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
