// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "../src/mtp_depth_gate.hpp"

#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// Drafts made in one round of at most `cap` when every draft is drawn with probability q.
static int depth(xe2::MtpDepthGate& g, float q, int cap) {
    g.begin();
    int d = 1;
    while (d < cap && g.keep_going(q)) ++d;
    return d;
}

int main() {
    using G = xe2::MtpDepthGate;
    CHECK(G::bucket(0.0f) == 0 && G::bucket(0.2f) == 1 && G::bucket(0.7f) == 2 && G::bucket(0.9f) == 3);
    CHECK(G::bucket(0.99f) == 4 && G::bucket(1.0f) == 4);
    {   // Sure drafts run to the limit, unsure ones stop early.
        G g;
        CHECK(depth(g, 1.0f, 7) == 7);
        CHECK(depth(g, 0.5f, 7) == 2);
        CHECK(depth(g, 0.05f, 7) <= 2);
        CHECK(depth(g, 1.0f, 1) == 1);
    }
    {   // "Sure" drafts that keep failing are trusted less, and more again once they are right.
        G g;
        const std::vector<float> q(7, 1.0f);
        for (int i = 0; i < 400; ++i) g.on_round(q.data(), 7, 0);
        CHECK(g.rate(4) < 0.2);
        CHECK(depth(g, 1.0f, 7) == 1);
        for (int i = 0; i < 400; ++i) g.on_round(q.data(), 7, 7);
        CHECK(g.rate(4) > 0.95);
        CHECK(depth(g, 1.0f, 7) == 7);
    }
    {   // Drafts behind the first rejection were never judged.
        G g;
        const double before = g.rate(0);
        const float q[3] = {1.0f, 1.0f, 0.1f};
        g.on_round(q, 3, 1);
        CHECK(g.rate(0) == before);
        CHECK(g.rate(4) < 0.95);
    }
    {
        const float flat[4] = {1, 1, 1, 1}, peak[4] = {0, 50, 0, 0};
        CHECK(std::abs(xe2::top1_softmax(flat, 4) - 0.25f) < 1e-6f);
        CHECK(xe2::top1_softmax(peak, 4) > 0.999f);
    }
    std::printf(fails ? "%d FAILED\n" : "mtp depth gate: all passed\n", fails);
    return fails != 0;
}
