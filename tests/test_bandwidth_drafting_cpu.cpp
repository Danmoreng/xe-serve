// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bandwidth-saving drafting: CPU checks of the three host-visible pieces. No GPU.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_bandwidth_drafting_cpu.cpp -o /tmp/t && /tmp/t
//
//   1. Block-indexed INT8 draft lm_head (q4df_i8_lm_head_inplace_m8 / _m16). A CPU model that follows the kernel's
//      addressing word by word (VNNI dwords, table entry -> block, DPAS rows, row >= M masking, slot >= V masking)
//      equals a dense per-row reference bit for bit; a table of copied blocks equals the 8-row slices of
//      qwen4_lm_head_i8_vnni_dpas; m16 at M = 9..16 equals two m8 slices; m8 at M <= 8 equals m16.
//   2. Block table planning (plan_in_place_blocks, widen_map_in_place, head_block_table) and its fail-closed edges,
//      plus the compact state make_dflash_compact_state builds from a widened map.
//   3. Suffix-seeded cascade (SuffixCascade): config, thresholds, backoff, and greedy output = serial output.
//   4. C = 1 locality ceiling (plan_locality_k, Qwen4LocalityKCeiling): every gate, lift/drop hysteresis, and
//      greedy output = serial output for any ceiling sequence.
//   5. peek_dflash2_block_size.
#include "draft_head_blocks.hpp"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_suffix_cascade.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

using namespace xe2;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_fail;
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// [N, K] row-major INT8 -> [N/16, K/32, 8, 16] uint32 (the layout of pack_i8_to_vnni in src/qwen4_model.cpp).
std::vector<uint32_t> pack_vnni(const std::vector<int8_t>& w, int N, int K) {
    std::vector<uint32_t> d((size_t)(N / 16) * (K / 32) * 128);
    for (int nb = 0; nb < N / 16; ++nb)
        for (int kb = 0; kb < K / 32; ++kb)
            for (int c = 0; c < 16; ++c)
                for (int r = 0; r < 8; ++r) {
                    uint32_t v;
                    std::memcpy(&v, &w[(size_t)(nb * 16 + c) * K + kb * 32 + r * 4], 4);
                    d[((size_t)nb * (K / 32) + kb) * 128 + r * 16 + c] = v;
                }
    return d;
}

int8_t byte_of(uint32_t v, int i) { return (int8_t)(uint8_t)(v >> (8 * i)); }

// One DPAS k32 step of one lane: acc[r] += sum_k A[r][k] * B[k][lane], B = the lane's 8 dwords (block_read8).
// A rows come from the 2D block read at row y0 with height M: rows >= M read as zero.
void dpas_k32(const std::vector<int8_t>& X, int M, int H, int y0, int k0, const uint32_t* w_tile, int lane,
              int32_t acc[8]) {
    for (int r = 0; r < 8; ++r) {
        const int row = y0 + r;
        if (row >= M) continue;
        for (int d = 0; d < 8; ++d) {
            const uint32_t wv = w_tile[d * 16 + lane];
            for (int b = 0; b < 4; ++b) acc[r] += (int32_t)X[(size_t)row * H + k0 + d * 4 + b] * (int32_t)byte_of(wv, b);
        }
    }
}

// CPU model of q4df_lmh_blk (kernels/qwen4_dflash2.cl section 12), following its index math.
void model_lmh_blk(const std::vector<int8_t>& X, const std::vector<float>& sx, const std::vector<uint32_t>& W_tgt,
                   const std::vector<float>& sc_tgt, const std::vector<uint32_t>& W_cp, const std::vector<float>& sc_cp,
                   const std::vector<int32_t>& blk, std::vector<float>& logits, int M, int V, int H, bool two) {
    const int n_k64 = H >> 6;
    for (int b = 0; b * 16 < V; ++b) {
        const int e = blk[(size_t)b];
        const bool cp = e < 0;
        const int rb = cp ? -1 - e : e;
        const uint32_t* w_nb = (cp ? W_cp.data() : W_tgt.data()) + (size_t)rb * (H >> 5) * 128;
        for (int lane = 0; lane < 16; ++lane) {
            int32_t acc0[8] = {}, acc1[8] = {};
            for (int j = 0; j < n_k64; ++j) {
                dpas_k32(X, M, H, 0, j * 64, w_nb + (size_t)(j * 2 + 0) * 128, lane, acc0);
                dpas_k32(X, M, H, 0, j * 64 + 32, w_nb + (size_t)(j * 2 + 1) * 128, lane, acc0);
                if (two) {
                    dpas_k32(X, M, H, 8, j * 64, w_nb + (size_t)(j * 2 + 0) * 128, lane, acc1);
                    dpas_k32(X, M, H, 8, j * 64 + 32, w_nb + (size_t)(j * 2 + 1) * 128, lane, acc1);
                }
            }
            const int s = b * 16 + lane;
            if (s >= V) continue;
            const float wsc = cp ? sc_cp[(size_t)rb * 16 + lane] : sc_tgt[(size_t)rb * 16 + lane];
            for (int r = 0; r < 8; ++r) {
                if (r < M) logits[(size_t)r * V + s] = (float)acc0[r] * sx[(size_t)r] * wsc;
            }
            if (two) {
                for (int r = 0; r < 8; ++r) {
                    const int row = r + 8;
                    if (row < M) logits[(size_t)row * V + s] = (float)acc1[r] * sx[(size_t)row] * wsc;
                }
            }
        }
    }
}

struct HeadRows {
    std::vector<int8_t> w; // [rows, H]
    std::vector<float> sc;
    std::vector<uint32_t> vnni;
};

HeadRows make_head(int rows, int H, std::mt19937& rng) {
    HeadRows h;
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> s(0.001f, 0.05f);
    h.w.resize((size_t)rows * H);
    for (auto& v : h.w) v = (int8_t)q(rng);
    h.sc.resize((size_t)rows);
    for (auto& v : h.sc) v = s(rng);
    h.vnni = pack_vnni(h.w, rows, H);
    return h;
}

// Dense reference: logits[r][s] = (float)(sum_k X[r][k] W[row][k]) * sx[r] * sc[row] for the row slot s names.
float dense_logit(const std::vector<int8_t>& X, const std::vector<float>& sx, const HeadRows& h, int row, int r, int H) {
    int32_t acc = 0;
    for (int k = 0; k < H; ++k) acc += (int32_t)X[(size_t)r * H + k] * (int32_t)h.w[(size_t)row * H + k];
    return (float)acc * sx[(size_t)r] * h.sc[(size_t)row];
}

void test_block_head_kernel_model() {
    std::mt19937 rng(20261210);
    const int H = 128, T = 256; // target head rows
    const HeadRows tgt = make_head(T, H, rng);
    const std::vector<int32_t> in_place = {0, 1, 5, 9};       // target blocks read in place (scattered on purpose)
    const int ring = 20;                                         // copied rows (a partial last block)
    const HeadRows cp = make_head(32, H, rng);                   // padded copied block storage
    const std::vector<int32_t> table = head_block_table(in_place, ring);
    const int V = (int)in_place.size() * 16 + ring;              // 84 valid slots
    check(table.size() == 6 && table[4] == -1 && table[5] == -2, "head_block_table: 4 in-place blocks + 2 copied blocks");

    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> s(0.01f, 0.2f);
    bool all_ok = true, mask_ok = true, m8_m16_ok = true, slices_ok = true;
    for (int M = 1; M <= 16; ++M) {
        std::vector<int8_t> X((size_t)M * H);
        for (auto& v : X) v = (int8_t)q(rng);
        std::vector<float> sx((size_t)M);
        for (auto& v : sx) v = s(rng);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        // Rows past M and slots past V carry a sentinel the kernel must not overwrite.
        std::vector<float> out16((size_t)16 * V, nan);
        model_lmh_blk(X, sx, tgt.vnni, tgt.sc, cp.vnni, cp.sc, table, out16, M, V, H, true);
        for (int r = 0; r < 16; ++r) {
            for (int sl = 0; sl < V; ++sl) {
                const float got = out16[(size_t)r * V + sl];
                if (r >= M) {
                    mask_ok = mask_ok && std::isnan(got);
                    continue;
                }
                const HeadSlotRow hr = head_slot_row(table, sl);
                const float want = dense_logit(X, sx, hr.copied ? cp : tgt, hr.row, r, H);
                all_ok = all_ok && same_bits(got, want);
            }
        }
        if (M <= 8) {
            std::vector<float> out8((size_t)8 * V, nan);
            model_lmh_blk(X, sx, tgt.vnni, tgt.sc, cp.vnni, cp.sc, table, out8, M, V, H, false);
            for (int i = 0; i < M * V; ++i) m8_m16_ok = m8_m16_ok && same_bits(out8[(size_t)i], out16[(size_t)i]);
        } else {
            // The B = 16 head before this change: rows 0..7 and 8..M-1 as two 8-row launches into the same output.
            std::vector<float> sl0((size_t)8 * V, nan), sl1((size_t)8 * V, nan);
            std::vector<int8_t> X1(X.begin() + (size_t)8 * H, X.end());
            std::vector<float> sx1(sx.begin() + 8, sx.end());
            model_lmh_blk(X, sx, tgt.vnni, tgt.sc, cp.vnni, cp.sc, table, sl0, 8, V, H, false);
            model_lmh_blk(X1, sx1, tgt.vnni, tgt.sc, cp.vnni, cp.sc, table, sl1, M - 8, V, H, false);
            for (int i = 0; i < 8 * V; ++i) slices_ok = slices_ok && same_bits(sl0[(size_t)i], out16[(size_t)i]);
            for (int i = 0; i < (M - 8) * V; ++i) {
                slices_ok = slices_ok && same_bits(sl1[(size_t)i], out16[(size_t)8 * V + i]);
            }
        }
    }
    check(all_ok, "block head model == dense per-row reference, M = 1..16, in-place + copied blocks (bitwise)");
    check(mask_ok, "block head writes no row >= M and no slot >= V");
    check(m8_m16_ok, "m8 == m16 for M = 1..8 (bitwise)");
    check(slices_ok, "m16 single pass == two 8-row slices for M = 9..16 (bitwise)");

    // A table of copied blocks only is the copied compact head that qwen4_lm_head_i8_vnni_dpas reads (slot = row).
    std::vector<int8_t> X((size_t)8 * H);
    for (auto& v : X) v = (int8_t)q(rng);
    std::vector<float> sx(8, 0.05f);
    const int Vc = 30;
    const std::vector<int32_t> all_cp = head_block_table({}, Vc);
    std::vector<float> out((size_t)8 * Vc, 0.0f);
    model_lmh_blk(X, sx, tgt.vnni, tgt.sc, cp.vnni, cp.sc, all_cp, out, 8, Vc, H, false);
    bool cp_ok = true;
    for (int r = 0; r < 8; ++r)
        for (int sl = 0; sl < Vc; ++sl) cp_ok = cp_ok && same_bits(out[(size_t)r * Vc + sl], dense_logit(X, sx, cp, sl, r, H));
    check(cp_ok, "all-copied table == copied compact head (slot = row), the qwen4_lm_head_i8_vnni_dpas logits");

    // In place reads the target's own rows: the first-N table equals the target head restricted to [0, N).
    const int Vt = 64;
    std::vector<int32_t> first(4);
    for (int b = 0; b < 4; ++b) first[(size_t)b] = b;
    const std::vector<int32_t> tf = head_block_table(first, 0);
    std::vector<float> ot((size_t)8 * Vt, 0.0f);
    model_lmh_blk(X, sx, tgt.vnni, tgt.sc, cp.vnni, cp.sc, tf, ot, 8, Vt, H, false);
    bool t_ok = true;
    for (int r = 0; r < 8; ++r)
        for (int sl = 0; sl < Vt; ++sl) t_ok = t_ok && same_bits(ot[(size_t)r * Vt + sl], dense_logit(X, sx, tgt, sl, r, H));
    check(t_ok, "in-place first-N table == target head rows [0, N) (0 copied bytes)");
}

void test_block_planning() {
    std::vector<int32_t> first(65536);
    for (int i = 0; i < 65536; ++i) first[(size_t)i] = i;
    const InPlaceBlockPlan p = plan_in_place_blocks(first, 248320, 2.0);
    bool slots = p.slot_ids.size() == first.size();
    for (size_t i = 0; slots && i < first.size(); ++i) slots = p.slot_ids[i] == first[i];
    check(p.blocks.size() == 4096 && slots && p.read_amplification == 1.0,
          "first 65536 ids of V=248320: 4096 blocks, 1.0x rows per id, slots in id order");

    const std::vector<int32_t> scattered = {40, 3, 41};
    const InPlaceBlockPlan ps = plan_in_place_blocks(scattered, 256, 0.0);
    check(ps.blocks == std::vector<int32_t>({0, 2}) && ps.slot_ids.size() == 32 && ps.slot_ids[16] == 32,
          "scattered ids widen to their blocks, ascending");
    check(std::fabs(ps.read_amplification - 32.0 / 3.0) < 1e-12, "read amplification = rows read / ids asked");
    check(throws([&] { plan_in_place_blocks(scattered, 256, 2.0); }), "amplification above the limit stops (fail-closed)");
    check(throws([] { plan_in_place_blocks(std::vector<int32_t>{3, 3}, 256, 0.0); }), "duplicate id stops");
    check(throws([] { plan_in_place_blocks(std::vector<int32_t>{256}, 256, 0.0); }), "id outside the shard stops");
    check(throws([] { plan_in_place_blocks(std::vector<int32_t>{-1}, 256, 0.0); }), "negative id stops");
    check(throws([] { plan_in_place_blocks(std::vector<int32_t>{35}, 40, 0.0); }), "id in a partial last block stops");
    check(throws([] { plan_in_place_blocks(std::vector<int32_t>{}, 256, 0.0); }), "empty id set stops");
    check(throws([] { head_block_table(std::vector<int32_t>{-3}, 0); }), "negative target block in a table stops");
    check(throws([] { head_block_table({}, -1); }), "negative copied row count stops");
    const std::vector<int32_t> t = head_block_table(std::vector<int32_t>{7}, 17);
    check(t == std::vector<int32_t>({7, -1, -2}), "table: target block 7, then copied blocks 0 and 1");
    const HeadSlotRow a = head_slot_row(t, 5), b = head_slot_row(t, 16 + 3), c = head_slot_row(t, 32);
    check(!a.copied && a.row == 117 && b.copied && b.row == 3 && c.copied && c.row == 16, "slot -> row map of a table");
    check(throws([&] { head_slot_row(t, 48); }), "slot past the table stops");

    // A vocab map whose fixed prefix is scattered inside few blocks: widen, keep the rest of the map for the ring.
    const int V = 512;
    std::vector<int> map = {33, 34, 32, 40, 7, 300, 100, 12};
    // Fixed ids {33, 34, 32, 40, 7} -> blocks {0, 2} -> 32 slots; the rest of the map outside them: 300, 100 (12 sits
    // in block 0, so it is already fixed).
    const InPlaceMap w = widen_map_in_place(map, 5, 256, V, 8.0);
    bool layout = w.n_fixed == 32 && w.ids.size() == 34 && w.ids[32] == 300 && w.ids[33] == 100;
    for (int i = 0; layout && i < 16; ++i) layout = w.ids[(size_t)i] == i && w.ids[(size_t)(16 + i)] == 32 + i;
    check(layout, "widen_map_in_place: fixed ids -> aligned blocks, the remaining map ids keep their order");
    check(std::fabs(w.read_amplification - 32.0 / 5.0) < 1e-12, "widened map reports its amplification");
    check(throws([&] { widen_map_in_place(map, 5, 256, V, 2.0); }), "widened map over the amplification limit stops");
    check(throws([&] { widen_map_in_place(map, 9, 256, V, 0.0); }), "n_fixed past the map stops");
    check(throws([&] { widen_map_in_place(map, 0, 256, V, 0.0); }), "a fixed id past the shard (300) stops");

    // The compact state built from a widened map: fixed rows are the aligned blocks, the ring seeds from the map.
    const DflashCompactState st = make_dflash_compact_state(w.ids, w.n_fixed, 16, V);
    bool st_ok = st.static_n == 32 && st.ring_n == 16 && st.ring_init[0] == 300 && st.ring_init[1] == 100;
    for (int r = 0; st_ok && r < 32; r += 16) {
        const int id0 = st.slot_id[(size_t)r];
        st_ok = id0 % 16 == 0;
        for (int l = 0; st_ok && l < 16; ++l) st_ok = st.slot_id[(size_t)(r + l)] == id0 + l;
    }
    check(st_ok, "compact state: in-place rows are whole aligned blocks, ring starts with the next map ids");
    // Observing ids never rewrites an in-place row (they are fixed), only ring rows above static_n.
    DflashCompactState st2 = st;
    const std::vector<int> obs = {33, 450, 451};
    const std::vector<int> dirty = dflash_compact_observe(st2, obs.data(), (int)obs.size());
    bool ring_only = !dirty.empty();
    for (const int r : dirty) ring_only = ring_only && r >= st2.static_n;
    check(ring_only, "ring updates touch rows >= static_n only (the gather never writes an in-place row)");
}

// Toy deterministic target: greedy next token of a history. Repeats patterns often so a suffix matcher finds them.
int toy_next(const std::vector<int>& h) {
    const size_t n = h.size();
    const int a = h[n - 1], b = n > 1 ? h[n - 2] : 0;
    if ((a * 7 + b) % 5 == 0) return (a * 31 + 11) % 97;
    return (a * 3 + b + 1) % 41;
}

void test_suffix_cascade() {
    unsetenv("XE_DFLASH_SUFFIX_SKIP");
    const SuffixCascadeConfig off = suffix_cascade_config(0, false, false);
    check(!off.enabled, "cascade off without --suffix-draft and without the legacy fast path");
    const SuffixCascadeConfig legacy = suffix_cascade_config(0, true, false);
    check(legacy.enabled && legacy.min_match_n == 6 && legacy.min_draft == 8 && !legacy.backoff,
          "legacy suffix-first keeps its 6-gram / 8-token gate, no backoff");
    const SuffixCascadeConfig on = suffix_cascade_config(8, true, false);
    check(on.enabled && on.min_match_n == 4 && on.min_draft == 4 && on.backoff, "--suffix-draft: K_skip = 4 with backoff");
    check(suffix_cascade_config(2, false, false).min_draft == 2, "min_draft never exceeds --suffix-draft");
    check(!suffix_cascade_config(8, true, true).enabled, "XE_DFLASH_NO_SUFFIX_FIRST=1 turns the cascade off");
    setenv("XE_DFLASH_SUFFIX_SKIP", "6", 1);
    check(suffix_cascade_config(8, false, false).min_match_n == 6, "XE_DFLASH_SUFFIX_SKIP=6");
    setenv("XE_DFLASH_SUFFIX_SKIP", "9", 1);
    check(throws([] { suffix_cascade_config(8, false, false); }), "XE_DFLASH_SUFFIX_SKIP=9 stops (n-grams are 3..8)");
    setenv("XE_DFLASH_SUFFIX_SKIP", "4x", 1);
    check(throws([] { suffix_cascade_config(8, false, false); }), "XE_DFLASH_SUFFIX_SKIP=4x stops");
    unsetenv("XE_DFLASH_SUFFIX_SKIP");

    SuffixCascade c(on);
    check(c.budget(15, 8) == 8 && c.budget(3, 8) == 0 && c.budget(15, 3) == 0, "budget: min(k_cap, suffix cap) >= K_skip");
    SuffixMatch m;
    m.match_len = 4;
    m.num_draft = 4;
    check(c.take(m), "a 4-gram match with 4 tokens bypasses the GPU draft");
    m.match_len = 3;
    check(!c.take(m), "a 3-gram match does not");
    m.match_len = 5;
    m.num_draft = 3;
    check(!c.take(m), "a 3-token continuation does not");
    c.observe_bypass(8, 8);
    c.observe_bypass(8, 6);
    check(c.cooldown() == 0, "well-accepted bypass steps keep the cascade on");
    c.observe_bypass(8, 0);
    c.observe_bypass(8, 0);
    check(c.cooldown() == 0, "two rejected steps after good ones do not stand it down (EMA 0.53 >= 0.45)");
    c.observe_bypass(8, 0);
    check(c.cooldown() == SuffixCascade::kCooldownSteps && c.budget(15, 8) == 0 && !c.take(SuffixMatch{8, 6, {}}),
          "a third rejected step stands the cascade down (EMA 0.40)");
    for (int i = 0; i < SuffixCascade::kCooldownSteps; ++i) c.observe_gpu_step();
    check(c.cooldown() == 0 && c.budget(15, 8) == 8 && c.standdowns() == 1, "it tries again after the cooldown");
    SuffixCascade nb(legacy);
    nb.observe_bypass(8, 0);
    check(nb.cooldown() == 0, "the legacy gate has no backoff");

    // Greedy exactness: a cascade session emits the serial greedy stream. Drafts come from the suffix matcher when
    // it bypasses, else from a toy "GPU drafter" that is right except at every 5th position.
    const std::vector<int> prompt = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3};
    const int n_gen = 400;
    std::vector<int> serial = prompt;
    while ((int)serial.size() < (int)prompt.size() + n_gen) serial.push_back(toy_next(serial));

    SuffixDrafter suffix(3, 8);
    suffix.ingest(prompt.data(), prompt.size());
    SuffixCascade casc(on);
    std::vector<int> out = prompt;
    int bypass_steps = 0, steps = 0;
    while ((int)out.size() < (int)prompt.size() + n_gen) {
        const int k_cap = 7;
        std::vector<int> draft;
        bool bypass = false;
        if (const int sb = casc.budget(k_cap, 8); sb > 0) {
            const SuffixMatch sm = suffix.match_tail(nullptr, 0, sb, casc.config().min_match_n);
            if (casc.take(sm)) {
                draft.assign(sm.tokens.begin(), sm.tokens.begin() + sm.num_draft);
                bypass = true;
            }
        }
        if (!bypass) {
            std::vector<int> h = out;
            for (int d = 0; d < k_cap; ++d) {
                int t = toy_next(h);
                if ((h.size() + 1) % 5 == 0) t = (t + 1) % 97; // a wrong draft
                draft.push_back(t);
                h.push_back(t);
            }
        }
        // Greedy verify: accept the prefix the target agrees with, then its own token.
        std::vector<int> h = out;
        int n_acc = 0;
        while (n_acc < (int)draft.size() && toy_next(h) == draft[(size_t)n_acc]) h.push_back(draft[(size_t)n_acc++]);
        const int bonus = toy_next(h);
        for (int d = 0; d < n_acc; ++d) out.push_back(draft[(size_t)d]);
        out.push_back(bonus);
        suffix.ingest(draft.data(), (size_t)n_acc);
        suffix.ingest(&bonus, 1);
        if (bypass) {
            casc.observe_bypass((int)draft.size(), n_acc);
            ++bypass_steps;
        } else {
            casc.observe_gpu_step();
        }
        ++steps;
    }
    out.resize(serial.size());
    check(out == serial, "cascade greedy stream == serial greedy stream (ndiff = 0)");
    check(bypass_steps > 0, "the cascade bypassed the GPU drafter on " + std::to_string(bypass_steps) + " of " +
                                std::to_string(steps) + " steps");
}

void test_locality_ceiling() {
    LocalityKInputs in;
    in.mode = LocalityKMode::Auto;
    in.expert_union = true;
    in.adaptive_k = true;
    in.max_concurrent = 1;
    in.moe_cache = false;
    in.gpus = 1;
    in.block_size = 16;
    in.dflash_k = 7;
    const LocalityKPlan p = plan_locality_k(in);
    check(p.on() && p.base == 7 && p.full == 15 && p.why_off == nullptr, "C = 1, block 16, XE_ADAPTIVE_K_U=1: 7 -> 15");
    LocalityKInputs b8 = in;
    b8.block_size = 8;
    check(!plan_locality_k(b8).on(), "a block_size 8 drafter keeps K <= 7");
    LocalityKInputs b12 = in;
    b12.block_size = 12;
    check(plan_locality_k(b12).full == 11, "full ceiling = block_size - 1");
    const std::vector<std::pair<std::string, std::function<void(LocalityKInputs&)>>> gates = {
        {"XE_ADAPTIVE_K_U off", [](LocalityKInputs& x) { x.expert_union = false; }},
        {"adaptive K off", [](LocalityKInputs& x) { x.adaptive_k = false; }},
        {"C = 2", [](LocalityKInputs& x) { x.max_concurrent = 2; }},
        {"MoE expert cache", [](LocalityKInputs& x) { x.moe_cache = true; }},
        {"two GPUs", [](LocalityKInputs& x) { x.gpus = 2; }},
        {"--dflash-k pinned", [](LocalityKInputs& x) { x.dflash_k_set = true; }},
        {"XE_DFLASH_LOCALITY_K=0", [](LocalityKInputs& x) { x.mode = LocalityKMode::Off; }},
    };
    for (const auto& [name, f] : gates) {
        LocalityKInputs x = in;
        f(x);
        const LocalityKPlan q = plan_locality_k(x);
        check(!q.on() && q.base == 7 && q.full == 7 && q.why_off != nullptr, "auto stays off quietly: " + name);
        if (x.mode == LocalityKMode::Off) continue;
        x.mode = LocalityKMode::On;
        check(throws([&] { plan_locality_k(x); }), "XE_DFLASH_LOCALITY_K=1 stops when it cannot hold: " + name);
    }
    setenv("XE_DFLASH_LOCALITY_K", "2", 1);
    check(throws([] { locality_k_mode(); }), "XE_DFLASH_LOCALITY_K=2 stops");
    setenv("XE_DFLASH_LOCALITY_K", "1", 1);
    check(locality_k_mode() == LocalityKMode::On, "XE_DFLASH_LOCALITY_K=1");
    unsetenv("XE_DFLASH_LOCALITY_K");
    check(locality_k_mode() == LocalityKMode::Auto, "unset = auto");

    Qwen4LocalityKCeiling c(7, 15);
    for (int i = 0; i < Qwen4LocalityKCeiling::kMinSamples - 1; ++i) c.observe(7, 7, 0.55, i + 1);
    check(!c.lifted() && c.cap() == 7, "no lift before kMinSamples tail and rho samples");
    c.observe(7, 7, 0.55, Qwen4LocalityKCeiling::kMinSamples);
    check(c.lifted() && c.cap() == 15 && c.lifts() == 1, "lifts to 15 at rho 0.55 with full-block acceptance");
    c.observe(15, 12, 0.75, 20);
    check(c.lifted(), "rho between kRhoOn and kRhoOff keeps it lifted (hysteresis)");
    c.observe(15, 12, 0.85, 21);
    check(!c.lifted() && c.cap() == 7, "rho > 0.80 drops back to 7");
    Qwen4LocalityKCeiling hi_rho(7, 15);
    for (int i = 0; i < 20; ++i) hi_rho.observe(7, 7, 0.95, i + 1);
    check(!hi_rho.lifted(), "prose-like routing (rho 0.95) never lifts");
    Qwen4LocalityKCeiling low_acc(7, 15);
    for (int i = 0; i < 20; ++i) low_acc.observe(7, 2, 0.5, i + 1);
    check(!low_acc.lifted(), "short accepted prefixes never lift");
    Qwen4LocalityKCeiling drop(7, 15);
    for (int i = 0; i < 10; ++i) drop.observe(7, 7, 0.5, i + 1);
    for (int i = 0; i < 12 && drop.lifted(); ++i) drop.observe(15, 3, 0.5, 20 + i);
    check(!drop.lifted(), "falling acceptance (tail < 0.25) drops back");
    Qwen4LocalityKCeiling inert(7, 7);
    for (int i = 0; i < 20; ++i) inert.observe(7, 7, 0.3, i + 1);
    check(!inert.lifted() && inert.cap() == 7, "base == full is inert");
    Qwen4LocalityKCeiling short_k(7, 15);
    for (int i = 0; i < 20; ++i) short_k.observe(3, 3, 0.4, i + 1);
    check(!short_k.lifted(), "steps that verified < base drafts carry no tail sample");

    // Greedy exactness: any ceiling sequence emits the serial greedy stream. The ceiling here follows its own
    // policy on a toy target whose drafts are long-correct, so it lifts and later sees rejections.
    const std::vector<int> prompt = {3, 1, 4, 1, 5};
    const int n_gen = 300;
    std::vector<int> serial = prompt;
    while ((int)serial.size() < (int)prompt.size() + n_gen) serial.push_back(toy_next(serial));
    Qwen4LocalityKCeiling ceil(7, 15);
    std::vector<int> out = prompt;
    int max_k = 0, rho_n = 0;
    while ((int)out.size() < (int)prompt.size() + n_gen) {
        const int k = ceil.cap();
        max_k = std::max(max_k, k);
        std::vector<int> h = out, draft;
        for (int d = 0; d < k; ++d) {
            int t = toy_next(h);
            if (out.size() > 150 && (h.size() % 3) == 0) t = (t + 1) % 97; // later: drafts go wrong
            draft.push_back(t);
            h.push_back(t);
        }
        std::vector<int> v = out;
        int n_acc = 0;
        while (n_acc < k && toy_next(v) == draft[(size_t)n_acc]) v.push_back(draft[(size_t)n_acc++]);
        for (int d = 0; d < n_acc; ++d) out.push_back(draft[(size_t)d]);
        out.push_back(toy_next(v));
        ceil.observe(k, n_acc, 0.6, ++rho_n);
    }
    out.resize(serial.size());
    check(out == serial, "locality-ceiling greedy stream == serial greedy stream (ndiff = 0)");
    check(max_k == 15 && !ceil.lifted(), "the toy run lifted to 15, then dropped back when drafts went wrong");
}

void test_peek_block_size() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("xe_peek_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto write = [&](const std::string& body) {
        std::ofstream(dir / "config.json") << body;
    };
    write(R"({"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16}})");
    check(peek_dflash2_block_size(dir.string()) == 16, "peek: dflash_config.block_size 16");
    write(R"({"dflash_config":{"block_size":8}})");
    check(peek_dflash2_block_size(dir.string()) == 8, "peek: block_size 8");
    write(R"({"dflash_config":{"block_size":17}})");
    check(peek_dflash2_block_size(dir.string()) == 0, "peek: block_size 17 is left to the constructor (0)");
    write(R"({"block_size":16})");
    check(peek_dflash2_block_size(dir.string()) == 0, "peek: no dflash_config -> 0");
    write(R"({"dflash_config":{"block_size":"16"}})");
    check(peek_dflash2_block_size(dir.string()) == 0, "peek: non-integer block_size -> 0");
    write("{not json");
    check(throws([&] { peek_dflash2_block_size(dir.string()); }), "peek: unparsable config.json stops");
    fs::remove_all(dir);
    check(peek_dflash2_block_size(dir.string()) == 0, "peek: missing config.json -> 0");
}

} // namespace

int main() {
    test_block_head_kernel_model();
    test_block_planning();
    test_suffix_cascade();
    test_locality_ceiling();
    test_peek_block_size();
    std::printf("\n%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
