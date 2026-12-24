// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Muse Glimmer draft policy (src/muse_spec_policy.hpp): context-copy lookup, draft length rule, and a simulated decode
// that checks the output law. The toy target is a Markov chain over 6 tokens; the toy drafter is wrong on purpose.

#include "muse_spec_policy.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace xe2;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

void test_copy() {
    MuseContextCopy c;
    std::vector<int32_t> out;
    check(c.find(8, out) == 0 && out.empty(), "empty context has no match");
    const std::vector<int> a{1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 50, 51, 1, 2, 3, 4};
    c.append(a.data(), a.size());
    check(c.find(4, out) == 4 && out == std::vector<int32_t>{5, 6, 7, 8}, "the longest match wins over a later, shorter one");
    c.append(99);
    check(c.find(4, out) == 0 && out.empty(), "an unseen token ends the match");

    MuseContextCopy p;
    for (int i = 0; i < 9; ++i) p.append(10 + i % 3);
    check(p.find(7, out) == 6 && out == std::vector<int32_t>{10, 11, 12, 10, 11, 12, 10}, "a match that reaches the tail repeats its period");

    MuseContextCopy l;
    for (int i = 0; i < 40; ++i) l.append(i);
    l.append(1000);
    for (int i = 0; i < 40; ++i) l.append(i);
    check(l.find(2, out) == MuseContextCopy::kMaxMatch && out == std::vector<int32_t>{1000, 0}, "match length is capped");
    check(l.find(0, out) == 0 && out.empty(), "no budget, no copy");
}

void test_verify_len() {
    MuseSpecPolicy pol(15);
    std::array<float, 15> hi{}, lo{};
    hi.fill(0.99f);
    lo.fill(0.01f);
    check(pol.verify_len(hi.data(), 15) == 15, "confident drafts are all verified");
    check(pol.verify_len(lo.data(), 15) <= 2, "hopeless drafts are cut");
    check(pol.verify_len(lo.data(), 1) == 1, "one draft is always verified");

    // A stopping rule: the decision to stop before draft d may read conf[0..d] only.
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    bool ok = true;
    for (int t = 0; t < 20000; ++t) {
        std::array<float, 15> c{};
        for (float& x : c) x = u(rng);
        const int v = pol.verify_len(c.data(), 15);
        ok &= v >= 1 && v <= 15;
        for (int d = v + 1; d < 15; ++d) c[(size_t)d] = u(rng);
        ok &= pol.verify_len(c.data(), 15) == v;
    }
    check(ok, "verify_len does not look past the draft it decides on");
}

constexpr int V = 6;
using Row = std::array<double, V>;

int draw(const Row& p, std::mt19937& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (int i = 0; i < V - 1; ++i) {
        if (u < p[(size_t)i]) return i;
        u -= p[(size_t)i];
    }
    return V - 1;
}
// Leviathan / Chen acceptance of a draft x ~ q; replacement from (p - q)+.
bool accept(const Row& p, const Row& q, int x, std::mt19937& rng, int& repl) {
    if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) * q[(size_t)x] < p[(size_t)x]) return true;
    Row r{};
    double s = 0;
    for (int i = 0; i < V; ++i) s += r[(size_t)i] = std::max(0.0, p[(size_t)i] - q[(size_t)i]);
    for (double& e : r) e /= s;
    repl = draw(r, rng);
    return false;
}

void test_output_law() {
    std::array<Row, V> P{}, Q{};
    std::mt19937 g(11);
    for (int a = 0; a < V; ++a) {
        double sp = 0, sq = 0;
        for (int b = 0; b < V; ++b) {
            const double w = b == (a + 1) % V ? 6.0 : 0.2 + std::uniform_real_distribution<double>(0.0, 1.0)(g);
            sp += P[(size_t)a][(size_t)b] = w;
            sq += Q[(size_t)a][(size_t)b] = a % 2 ? w : 0.3 + std::uniform_real_distribution<double>(0.0, 2.0)(g);
        }
        for (int b = 0; b < V; ++b) {
            P[(size_t)a][(size_t)b] /= sp;
            Q[(size_t)a][(size_t)b] /= sq;
        }
    }
    std::array<std::array<double, V>, V> n{};
    std::mt19937 rng(5);
    long copies = 0, drafts = 0, total = 0;
    for (int run = 0; run < 400; ++run) {
        MuseSpecPolicy pol(7);
        int cur = 0;
        pol.observe(cur);
        for (int made = 0; made < 1500;) {
            std::vector<int32_t> d;
            std::vector<Row> q;
            std::vector<float> conf;
            pol.propose_copy(15, d);
            const bool copy = !d.empty();
            int k = (int)d.size();
            if (copy) {
                for (int32_t t : d) { q.push_back({}); q.back()[(size_t)t] = 1.0; }
            } else {
                for (int a = cur, i = 0; i < 7; ++i) {
                    q.push_back(Q[(size_t)a]);
                    conf.push_back((float)*std::max_element(Q[(size_t)a].begin(), Q[(size_t)a].end()));
                    d.push_back(a = draw(Q[(size_t)a], rng));
                }
                k = pol.verify_len(conf.data(), 7);
            }
            int acc = 0, bonus = -1, a = cur;
            std::vector<int> out;
            while (acc < k && accept(P[(size_t)a], q[(size_t)acc], d[(size_t)acc], rng, bonus)) {
                out.push_back(a = d[(size_t)acc]);
                ++acc;
            }
            if (acc == k) bonus = draw(P[(size_t)a], rng);
            out.push_back(bonus);
            if (copy) pol.on_copy_round(k, acc);
            else pol.on_draft_round(conf.data(), k, acc);
            (copy ? copies : drafts) += 1;
            for (int t : out) {
                n[(size_t)cur][(size_t)t] += 1;
                cur = t;
                ++total;
            }
            pol.observe(out.data(), out.size());
            made += (int)out.size();
        }
    }
    check(copies > 1000 && drafts > 1000, "the simulation uses both draft sources");
    double chi2 = 0;
    for (int a = 0; a < V; ++a) {
        double s = 0;
        for (double x : n[(size_t)a]) s += x;
        for (int b = 0; b < V; ++b) {
            const double e = s * P[(size_t)a][(size_t)b];
            chi2 += (n[(size_t)a][(size_t)b] - e) * (n[(size_t)a][(size_t)b] - e) / e;
        }
    }
    std::printf("output law: %ld tokens, %ld copy rounds, %ld draft rounds, chi2 = %.1f (30 degrees of freedom)\n", total, copies, drafts, chi2);
    check(chi2 < 59.7, "transitions follow the target law (p > 0.001)");
}
} // namespace

int main() {
    test_copy();
    test_verify_len();
    test_output_law();
    std::printf(g_fail ? "%d check(s) failed\n" : "all Muse draft policy checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
