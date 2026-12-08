// GPU-free test of the Qwen3 hybrid geometry (src/qwen3_hybrid_layout.hpp): what each --tp rank loads from the fused
// projections, and the automatic prefill chunk.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_qwen3_hybrid_layout_cpu tests/test_qwen3_hybrid_layout_cpu.cpp && ./test_qwen3_hybrid_layout_cpu
//
// What a failure means: a rank would load the wrong weight columns (wrong output under --tp 2, with no load error), or the
// automatic chunk would not fit in VRAM and the load would fail.
#include "../src/qwen3_hybrid_layout.hpp"

#include <cstdio>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Every column of [0, n) is owned by exactly one rank.
template <class Fn>
static bool partitions(int n, int tp, Fn ranges_of) {
    std::vector<int> owners((size_t)n, 0);
    for (int r = 0; r < tp; ++r) {
        for (const auto& range : ranges_of(xe2::Q3Shard{r, tp})) {
            if (range.begin < 0 || range.count <= 0 || range.begin + range.count > n) return false;
            for (int c = range.begin; c < range.begin + range.count; ++c) ++owners[(size_t)c];
        }
    }
    for (int o : owners) if (o != 1) return false;
    return true;
}

template <class Fn>
static bool throws(Fn fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    using namespace xe2;
    // Qwen3.8-27B.
    const Q3Dims g{5120, 17408, 24, 4, 256, 16, 48};
    CHECK(g.in_proj_n() == 16480 && g.qkv_gate_n() == 14336, "global fused widths: %d %d", g.in_proj_n(), g.qkv_gate_n());

    // 1. One GPU owns everything.
    const Q3Dims one = q3_local_dims(g, {0, 1});
    CHECK(one.I == g.I && one.Hq == g.Hq && one.Hkv == g.Hkv && one.Hk == g.Hk && one.Hv == g.Hv, "tp=1 keeps global dims");
    CHECK(q3_range_total(q3_gdn_in_proj_cols(g, one, {0, 1})) == g.in_proj_n(), "tp=1 keeps every in_proj column");

    // 2. Two ranks split the heads and the MLP; H stays whole.
    const Q3Dims l = q3_local_dims(g, {1, 2});
    CHECK(l.H == 5120 && l.I == 8704 && l.Hq == 12 && l.Hkv == 2 && l.Hk == 8 && l.Hv == 24, "tp=2 local dims");

    // 3. The ranks' columns partition every fused projection, and their count is the local width.
    for (int tp : {1, 2, 4}) {
        const Q3Dims loc = q3_local_dims(g, {0, tp});
        CHECK(partitions(g.in_proj_n(), tp, [&](Q3Shard s) { return q3_gdn_in_proj_cols(g, loc, s); }), "in_proj partition tp=%d", tp);
        CHECK(partitions(g.qkv_gate_n(), tp, [&](Q3Shard s) { return q3_qkv_gate_cols(g, loc, s); }), "qkv_gate partition tp=%d", tp);
        CHECK(partitions(2 * g.I, tp, [&](Q3Shard s) { return q3_gate_up_cols(g, loc, s); }), "gate_up partition tp=%d", tp);
        for (int r = 0; r < tp; ++r) {
            CHECK(q3_range_total(q3_gdn_in_proj_cols(g, loc, {r, tp})) == loc.in_proj_n(), "in_proj width tp=%d r=%d", tp, r);
            CHECK(q3_range_total(q3_qkv_gate_cols(g, loc, {r, tp})) == loc.qkv_gate_n(), "qkv_gate width tp=%d r=%d", tp, r);
        }
    }

    // 4. Rank 1 of 2, spelled out: each segment starts half way into its global block.
    const auto in = q3_gdn_in_proj_cols(g, l, {1, 2});
    CHECK(in == (std::vector<Q3Range>{{1024, 1024}, {3072, 1024}, {7168, 3072}, {13312, 3072}, {16408, 24}, {16456, 24}}),
          "rank 1 in_proj ranges");
    const auto qkv = q3_qkv_gate_cols(g, l, {1, 2});
    CHECK(qkv == (std::vector<Q3Range>{{6144, 6144}, {12800, 512}, {13824, 512}}), "rank 1 qkv_gate ranges");
    CHECK(q3_gate_up_cols(g, l, {1, 2}) == (std::vector<Q3Range>{{8704, 8704}, {26112, 8704}}), "rank 1 gate_up ranges");

    // 5. Geometry that cannot be split fails at load.
    CHECK(throws([&] { q3_local_dims(g, {0, 3}); }), "17408 is not divisible by 3");
    CHECK(throws([&] { q3_local_dims(g, {2, 2}); }), "rank out of range");
    Q3Dims odd = g;
    odd.I = 17280;
    CHECK(throws([&] { q3_local_dims(odd, {0, 2}); }), "a K slice that is not 128-aligned breaks the Hadamard blocks");
    odd = g;
    odd.Hkv = 3;
    CHECK(throws([&] { q3_local_dims(odd, {0, 2}); }), "odd KV head count");

    // 6. Automatic chunk: the largest power of two in [128, 2048] whose scratch fits.
    const size_t row = q3_scratch_per_row(g).total();
    CHECK(row > 100000 && row < 400000, "scratch per token is %zu B", row);
    CHECK(q3_scratch_per_row(l).total() < row, "a TP rank needs less scratch per token");
    CHECK(q3_pick_prefill_chunk(0, row, (uint64_t)row * 4096) == 2048, "plenty of VRAM caps at 2048");
    CHECK(q3_pick_prefill_chunk(0, row, (uint64_t)row * 2048) == 2048, "exact fit");
    CHECK(q3_pick_prefill_chunk(0, row, (uint64_t)row * 2047) == 1024, "one row short of 2048");
    CHECK(q3_pick_prefill_chunk(0, row, (uint64_t)row * 300) == 256, "tight VRAM");
    CHECK(q3_pick_prefill_chunk(0, row, 1) == 128, "no headroom keeps the previous 128");
    CHECK(q3_pick_prefill_chunk(0, row, 0) == 512, "unknown VRAM");
    CHECK(q3_pick_prefill_chunk(4096, row, 1) == 4096, "an explicit request is honoured; the budget check decides");
    CHECK(q3_pick_prefill_chunk(100, row, 0) == 100, "an explicit request is not rounded");
    CHECK(throws([&] { q3_pick_prefill_chunk(4097, row, 0); }), "above the cap");
    CHECK(throws([&] { q3_pick_prefill_chunk(-1, row, 0); }), "negative");

    // 7. Sub-range of the chunked GDN path: whole 64-token WY chunks, never more than the batch.
    CHECK(q3_wy_sub_rows(2048, 0) == 512 && q3_wy_sub_rows(256, 0) == 256 && q3_wy_sub_rows(300, 0) == 256, "default sub-range");
    CHECK(q3_wy_sub_rows(2048, 1000) == 960 && q3_wy_sub_rows(2048, 1) == 64, "requested sub-range is rounded to 64");
    CHECK(q3_wy_sub_rows(63, 0) == 0, "batches below one WY chunk use the serial path");

    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
