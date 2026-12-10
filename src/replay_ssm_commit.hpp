// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// ReplaySSM selective commit for hybrid targets (gated delta-rule recurrence + causal conv ring).
//
// Verify runs rows 0 .. M-1 of a draft block or tree without writing recurrent state: the conv ring is left as is,
// the recurrence runs with commit_state = 0, and each row's raw conv input and gates are saved (raw_qkv_save,
// ab_save). Commit then replays only the accepted rows, root first, from the committed state. A rejected sibling
// never reaches S or the conv ring, and no state is copied per tree node.
//
// Row contract (enqueue_commit(n_commit, rows, n_rows)):
//   rows == nullptr  rows {0 .. n_commit-1}: block verify, today's enqueue_commit(n_commit). A tree (parent given)
//                    must name its rows: its rows 0..n-1 can form a chain that is not the accepted path.
//   rows != nullptr  n_rows == n_commit accepted verify rows in causal order. With a parent vector (tree verify,
//                    parent[r] < r or -1 for a root) rows[0] is a root and parent[rows[j]] == rows[j-1]. Without
//                    one (block verify: row r follows row r-1) rows must be {0 .. n-1}.
// Anything else throws: a commit never guesses an order.
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

[[noreturn]] inline void replay_commit_fail(const std::string& why) {
    throw std::invalid_argument("ReplaySSM commit: " + why + " (fail-closed)");
}

// Validated replay order for one commit. parent may be nullptr (block verify).
inline std::vector<int> replay_commit_rows(int n_commit, const int* rows, int n_rows, int n_verify, const int* parent) {
    if (n_verify < 1) replay_commit_fail("verify ran no rows");
    if (n_commit < 0 || n_commit > n_verify) {
        replay_commit_fail("n_commit " + std::to_string(n_commit) + " outside [0, " + std::to_string(n_verify) + "]");
    }
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n_commit));
    if (rows == nullptr) {
        if (n_rows != 0) replay_commit_fail("n_rows without a rows vector");
        // Rows 0..n-1 may form a chain inside a tree and still not be the accepted path: a tree names its rows.
        if (parent != nullptr) replay_commit_fail("a tree commit must pass its accepted rows");
        for (int r = 0; r < n_commit; ++r) order.push_back(r);
        return order;
    }
    if (n_rows != n_commit) {
        replay_commit_fail("n_rows " + std::to_string(n_rows) + " != n_commit " + std::to_string(n_commit));
    }
    for (int j = 0; j < n_rows; ++j) {
        const int r = rows[j];
        if (r < 0 || r >= n_verify) replay_commit_fail("row " + std::to_string(r) + " outside the verify rows");
        const int want_parent = (j == 0) ? -1 : rows[j - 1];
        const int have_parent = (parent != nullptr) ? parent[r] : r - 1;
        if (parent != nullptr && (have_parent < -1 || have_parent >= r)) {
            replay_commit_fail("parent of row " + std::to_string(r) + " is not an earlier row");
        }
        if (have_parent != want_parent) {
            replay_commit_fail("row " + std::to_string(r) + " at depth " + std::to_string(j) + " does not follow " +
                               (j == 0 ? std::string("the committed state") : "row " + std::to_string(want_parent)));
        }
        order.push_back(r);
    }
    return order; // a valid parent chain visits each row once, so no duplicate check is needed
}

// CPU reference of what a commit replays, per head: a width-W causal conv over the raw inputs (ring of the last
// W - 1 committed inputs) whose output splits into k [d_k] and v [d_v], then the gated delta rule
//   S <- alpha * S;  S <- S + beta * (v - S k) k^T     (S: [d_v, d_k] FP32)
// Every FP operation has a fixed order, so the same accepted inputs give the same bits.
struct ReplaySsmRef {
    int d_k = 0;
    int d_v = 0;
    int conv_w = 0;
    std::vector<float> taps; // [conv_w, d_k + d_v], tap conv_w - 1 multiplies the newest input
    std::vector<float> ring; // [conv_w - 1, d_k + d_v], oldest first
    std::vector<float> S;    // [d_v, d_k]

    ReplaySsmRef(int dk, int dv, int w, std::vector<float> conv_taps)
        : d_k(dk), d_v(dv), conv_w(w), taps(std::move(conv_taps)),
          ring(static_cast<size_t>((w - 1) * (dk + dv)), 0.0f), S(static_cast<size_t>(dv * dk), 0.0f) {
        if (dk < 1 || dv < 1 || w < 1 || taps.size() != static_cast<size_t>(w * (dk + dv))) {
            replay_commit_fail("bad reference geometry");
        }
    }

    int d_raw() const { return d_k + d_v; }

    // Commit one token: raw [d_k + d_v] conv input, alpha / beta gates.
    void step(const float* raw, float alpha, float beta) {
        const int D = d_raw();
        std::vector<float> c(static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
            float acc = 0.0f;
            for (int t = 0; t < conv_w - 1; ++t) acc += taps[static_cast<size_t>(t * D + i)] * ring[static_cast<size_t>(t * D + i)];
            acc += taps[static_cast<size_t>((conv_w - 1) * D + i)] * raw[i];
            c[static_cast<size_t>(i)] = acc;
        }
        if (conv_w > 1) {
            for (int t = 0; t + 1 < conv_w - 1; ++t) {
                for (int i = 0; i < D; ++i) ring[static_cast<size_t>(t * D + i)] = ring[static_cast<size_t>((t + 1) * D + i)];
            }
            for (int i = 0; i < D; ++i) ring[static_cast<size_t>((conv_w - 2) * D + i)] = raw[i];
        }
        const float* k = c.data();
        const float* v = c.data() + d_k;
        for (float& x : S) x *= alpha;
        for (int r = 0; r < d_v; ++r) {
            float sk = 0.0f;
            for (int j = 0; j < d_k; ++j) sk += S[static_cast<size_t>(r * d_k + j)] * k[j];
            const float e = beta * (v[r] - sk);
            for (int j = 0; j < d_k; ++j) S[static_cast<size_t>(r * d_k + j)] += e * k[j];
        }
    }

    // Replay a verify's saved rows: raw_save [n_verify, d_k + d_v], ab_save [n_verify, 2] {alpha, beta}.
    void commit(int n_commit, const int* rows, int n_rows, int n_verify, const int* parent,
                const std::vector<float>& raw_save, const std::vector<float>& ab_save) {
        if (raw_save.size() != static_cast<size_t>(n_verify * d_raw()) || ab_save.size() != static_cast<size_t>(n_verify * 2)) {
            replay_commit_fail("saved verify rows do not match n_verify");
        }
        for (const int r : replay_commit_rows(n_commit, rows, n_rows, n_verify, parent)) {
            step(raw_save.data() + static_cast<size_t>(r * d_raw()), ab_save[static_cast<size_t>(2 * r)],
                 ab_save[static_cast<size_t>(2 * r + 1)]);
        }
    }
};

} // namespace xe2
