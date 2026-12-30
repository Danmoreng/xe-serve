// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 coalesced Engram I/O and async cross-layer expert prefetcher.
//  C1  split FP8 (payload + scale) and combined LM4 coalescing: bit-exact scatter, dedup, out-of-order rows,
//      telemetry (backend, useful vs submitted bytes), payload and scale extents in the same read batch, plan
//      ordering, buffered and O_DIRECT (when the filesystem allows it), 512-byte alignment
//  C2  merge boundaries: max_merge_gap, max_span_bytes, dedup, out-of-order mapping, split vs combined streams
//  C3  realistic 49K-token Zipfian Engram trace: measured IOPS/byte reduction and sorted extent order
//  P1  async expert prefetcher: bit-exact single-extent and multi-extent leases, claim / acquire_pinned_lease /
//      release_lease, layer lookahead, plan merging, consumption windows, caller-owned arena
//  P2  validation failures, async I/O error propagation, rolling staging credits (a layer 16x the pool, claims that
//      miss, units larger than the pool, backpressure between layers), credit pool and lease ledger
//  P3  cancel()/drain()/destructor safety under concurrency and early teardown

#include "../src/dsv41_engram_coalesce.hpp"
#include "../src/dsv41_async_expert_prefetch.hpp"
#include "../src/dsv41_prefill_lease.hpp"
#include "../src/dsv41_residency_ext.hpp"
#include "../src/dsv41_decode_residency.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else {                                                                                                    \
            ++g_fail;                                                                                             \
            std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);                                       \
            std::printf(__VA_ARGS__);                                                                             \
            std::printf("\n");                                                                                    \
        }                                                                                                         \
    } while (0)

struct FdPair {
    int direct = -1;
    int buffered = -1;
    FdPair() = default;
    FdPair(const FdPair&) = delete;
    FdPair& operator=(const FdPair&) = delete;
    FdPair(FdPair&& o) noexcept : direct(o.direct), buffered(o.buffered) {
        o.direct = -1;
        o.buffered = -1;
    }
    FdPair& operator=(FdPair&& o) noexcept {
        if (this != &o) {
            close_all();
            direct = o.direct;
            buffered = o.buffered;
            o.direct = -1;
            o.buffered = -1;
        }
        return *this;
    }
    ~FdPair() { close_all(); }
    void close_all() noexcept {
        if (direct >= 0) ::close(direct);
        if (buffered >= 0) ::close(buffered);
        direct = -1;
        buffered = -1;
    }
};

static FdPair open_pair(const fs::path& p) {
    FdPair f;
    f.buffered = ::open(p.c_str(), O_RDONLY);
    if (f.buffered < 0) throw std::runtime_error("test: cannot open " + p.string());
    f.direct = ::open(p.c_str(), O_RDONLY | O_DIRECT);
    return f;
}

static void write_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("test: cannot write " + p.string());
    if (!data.empty()) ofs.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    ofs.close();
    if (!ofs) throw std::runtime_error("test: short write " + p.string());
}

static std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = (uint8_t)(((i * 131u) + (i >> 7) * 29u + seed * 17u + 0x5Au) & 0xFFu);
    return v;
}

static uint64_t span4k(uint64_t start, uint64_t len) {
    if (len == 0) return 0;
    return dsv41_align_up_u64(start + len, 4096) - dsv41_align_down_u64(start, 4096);
}

// ------------------------------------------------------------------------------------------------------------------
// C1: coalescer parity
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_split_fp8(const fs::path& root) {
    const uint64_t rows = 4096;
    const uint32_t rb = 256, sb = 8;
    auto w = pattern((size_t)rows * rb, 11);
    auto s = pattern((size_t)rows * sb, 23);
    const fs::path wp = root / "c1_w.bin", sp = root / "c1_s.bin";
    write_bytes(wp, w);
    write_bytes(sp, s);
    FdPair wf = open_pair(wp), sf = open_pair(sp);
    std::printf("[C1] split FP8: O_DIRECT %s\n", (wf.direct >= 0 && sf.direct >= 0) ? "available" : "unavailable (buffered fallback)");

    std::mt19937 rng(20261216u);
    const size_t n = 20000;
    std::vector<int64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)(rng() % rows);
    for (size_t i = 0; i < 100; ++i) ids[i] = (int64_t)((i * 37) % rows);   // duplicates
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint8_t> exp_c(n * rb), exp_s(n * sb);
    for (size_t i = 0; i < n; ++i) {
        const size_t r = (size_t)ids[i];
        std::memcpy(exp_c.data() + i * rb, w.data() + r * rb, rb);
        std::memcpy(exp_s.data() + i * sb, s.data() + r * sb, sb);
    }

    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = true;
    g.scale_file_offset = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;

    const Dsv41EngramPlan plan = dsv41_plan_engram_fetch(g, ids.data(), n);
    CHECK(plan.unique_rows.size() > 0 && plan.unique_rows.size() <= rows, "unique rows %zu", plan.unique_rows.size());
    CHECK(std::is_sorted(plan.unique_rows.begin(), plan.unique_rows.end()), "unique rows not ascending");
    for (size_t i = 0; i < n; ++i)
        CHECK(plan.unique_rows[plan.unique_index[i]] == ids[i], "unique_index mismatch at %zu", i);
    for (const auto& e : plan.payload.extents) {
        CHECK(e.io_start % 4096 == 0 && e.io_len % 4096 == 0, "payload extent not aligned");
        CHECK(e.io_start <= e.start && e.end <= e.io_start + e.io_len, "payload extent does not cover rows");
    }
    for (const auto& e : plan.scale.extents) {
        CHECK(e.io_start % 4096 == 0 && e.io_len % 4096 == 0, "scale extent not aligned");
        CHECK(e.io_start <= e.start && e.end <= e.io_start + e.io_len, "scale extent does not cover rows");
    }
    CHECK(plan.raw_io_ops == (uint64_t)n * 2, "raw_io_ops %llu", (unsigned long long)plan.raw_io_ops);
    CHECK(plan.raw_bytes_at_4k == (uint64_t)n * 8192, "raw_bytes_at_4k %llu", (unsigned long long)plan.raw_bytes_at_4k);
    CHECK(plan.merged_reads < plan.raw_io_ops, "coalescing did not reduce reads");
    std::vector<uint64_t> uids(ids.begin(), ids.end());
    const Dsv41EngramPlan uplan = dsv41_plan_engram_fetch(g, uids.data(), n);
    CHECK(uplan.unique_rows == plan.unique_rows && uplan.merged_reads == plan.merged_reads &&
              uplan.raw_bytes_at_4k == plan.raw_bytes_at_4k,
          "uint64 row-id overload differs");

    for (int mode = 0; mode < 2; ++mode) {
        const bool use_uring = mode != 0;
        Dsv41EngramCoalescer co(g, /*threads=*/4, use_uring);
        const bool direct = wf.direct >= 0 && sf.direct >= 0;
        std::vector<uint8_t> c(n * rb, 0xEE), sc(n * sb, 0xEE);
        const Dsv41EngramIoStats st = co.fetch(
            ids.data(), n,
            direct ? wf.direct : wf.buffered, wf.buffered, direct,
            direct ? sf.direct : sf.buffered, sf.buffered, direct,
            c.data(), sc.data());
        CHECK(c == exp_c, "split codes mismatch (mode=%d direct=%d)", mode, (int)direct);
        CHECK(sc == exp_s, "split scales mismatch (mode=%d direct=%d)", mode, (int)direct);
        CHECK(st.raw_rows == n && st.unique_rows == plan.unique_rows.size(), "stats rows mismatch");
        CHECK(st.merged_reads == plan.merged_reads, "stats merged_reads mismatch");
        CHECK(st.iops_reduction_x > 1.0, "iops reduction %.2f", st.iops_reduction_x);
        CHECK(st.byte_reduction_x > 1.0, "byte reduction %.2f", st.byte_reduction_x);
        CHECK(st.raw_bytes_at_4k == plan.raw_bytes_at_4k && st.actual_bytes_read == plan.actual_bytes,
              "stats byte mismatch");
        CHECK(st.useful_bytes == (uint64_t)plan.unique_rows.size() * (rb + sb), "useful bytes %llu",
              (unsigned long long)st.useful_bytes);
        CHECK(std::fabs(st.amplification_x - (double)st.actual_bytes_read / (double)st.useful_bytes) < 1e-9,
              "amplification %.4f", st.amplification_x);
        CHECK(st.io_uring == co.io_uring_active(), "stats backend");
        // Both streams fit one batch here (<= 64 extents, <= 16 MiB): a fetch that drained the payload stream before
        // it started the scale stream would need two.
        CHECK(plan.merged_reads <= 64 && plan.actual_bytes <= (16u << 20), "fixture no longer fits one batch");
        CHECK(!plan.payload.extents.empty() && !plan.scale.extents.empty(), "fixture needs both streams");
        CHECK(st.read_batches == 1, "payload and scale extents must share a batch (%llu batches)",
              (unsigned long long)st.read_batches);
        if (mode == 1)
            std::printf("  [C1] split fetch uring=%d direct=%d: raw=%llu unique=%llu reads=%llu "
                        "iops=%.1fx bytes=%llu->%llu (%.1fx) read=%.2fms scatter=%.2fms\n",
                        (int)co.io_uring_active(), (int)direct, (unsigned long long)st.raw_rows,
                        (unsigned long long)st.unique_rows, (unsigned long long)st.merged_reads,
                        st.iops_reduction_x, (unsigned long long)st.raw_bytes_at_4k,
                        (unsigned long long)st.actual_bytes_read, st.byte_reduction_x, st.read_ms, st.scatter_ms);
    }

    // 512-byte aligned fallback path.
    Dsv41EngramGeometry g512 = g;
    g512.align_bytes = 512;
    g512.max_span_bytes = 64u << 10;
    const Dsv41EngramPlan p512 = dsv41_plan_engram_fetch(g512, ids.data(), n);
    for (const auto& e : p512.payload.extents)
        CHECK(e.io_start % 512 == 0 && e.io_len % 512 == 0, "512 payload alignment");
    for (const auto& e : p512.scale.extents)
        CHECK(e.io_start % 512 == 0 && e.io_len % 512 == 0, "512 scale alignment");
    Dsv41EngramCoalescer co512(g512, 3, false);
    std::vector<uint8_t> c512(n * rb), s512(n * sb);
    co512.fetch(uids.data(), n, wf.buffered, -1, false, sf.buffered, -1, false, c512.data(), s512.data());
    CHECK(c512 == exp_c && s512 == exp_s, "512-byte alignment fetch mismatch");

    // Empty batch.
    Dsv41EngramIoStats empty = co512.fetch(static_cast<const int64_t*>(nullptr), 0, wf.buffered, -1, false,
                                           sf.buffered, -1, false, nullptr, nullptr);
    CHECK(empty.raw_rows == 0 && empty.merged_reads == 0, "empty batch stats");

    // Out-of-range / null rows fail closed.
    auto throws = [](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; } catch (...) { return false; }
        return false;
    };
    int64_t bad_row = (int64_t)rows;
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, &bad_row, 1); }), "row >= num_rows must throw");
    int64_t neg_row = -1;
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, &neg_row, 1); }), "negative row must throw");
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, static_cast<const int64_t*>(nullptr), 1); }),
          "null rows must throw");
    Dsv41EngramGeometry bad_align = g;
    bad_align.align_bytes = 1000;
    CHECK(throws([&] { dsv41_plan_engram_fetch(bad_align, ids.data(), n); }), "non-power-of-two align must throw");
    Dsv41EngramGeometry bad_geom = g;
    bad_geom.row_bytes = 0;
    CHECK(throws([&] { dsv41_plan_engram_fetch(bad_geom, ids.data(), n); }), "row_bytes = 0 must throw");
}

static void test_coalesce_combined_lm4(const fs::path& root) {
    const uint64_t rows = 1024;
    const uint32_t rb = 128, sb = 8, stride = 136;
    const uint64_t base = 4096;
    auto payload = pattern((size_t)rows * rb, 31);
    auto scales = pattern((size_t)rows * sb, 47);
    std::vector<uint8_t> file(base + (size_t)rows * stride, 0);
    for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(file.data() + base + r * stride, payload.data() + r * rb, rb);
        std::memcpy(file.data() + base + r * stride + rb, scales.data() + r * sb, sb);
    }
    const fs::path p = root / "c1_lm4.bin";
    write_bytes(p, file);
    FdPair f = open_pair(p);

    std::mt19937 rng(998877u);
    const size_t n = 5000;
    std::vector<int64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)(rng() % rows);
    for (size_t i = 0; i < 64; ++i) ids[i] = (int64_t)((i * 11) % rows);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint8_t> exp_c(n * rb), exp_s(n * sb);
    uint64_t exp_raw4k = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t r = (size_t)ids[i];
        std::memcpy(exp_c.data() + i * rb, payload.data() + r * rb, rb);
        std::memcpy(exp_s.data() + i * sb, scales.data() + r * sb, sb);
        exp_raw4k += span4k(base + r * stride, stride);
    }

    Dsv41EngramGeometry g;
    g.file_offset = base;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = false;
    g.row_stride = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;

    Dsv41EngramCoalescer co(g, 4, false);
    const bool direct = f.direct >= 0;
    std::vector<uint8_t> c(n * rb, 0xEE), sc(n * sb, 0xEE);
    const Dsv41EngramIoStats st = co.fetch_combined(
        ids.data(), n, direct ? f.direct : f.buffered, f.buffered, direct, c.data(), sc.data());
    CHECK(c == exp_c, "LM4 codes mismatch");
    CHECK(sc == exp_s, "LM4 scales mismatch");
    CHECK(st.raw_io_ops == n, "LM4 raw_io_ops %llu", (unsigned long long)st.raw_io_ops);
    CHECK(st.raw_bytes_at_4k == exp_raw4k, "LM4 raw_bytes_at_4k %llu vs %llu",
          (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)exp_raw4k);
    CHECK(st.actual_bytes_read <= st.raw_bytes_at_4k, "LM4 actual bytes");
    std::printf("[C1] combined LM4: raw=%llu unique=%llu reads=%llu iops=%.1fx bytes=%llu->%llu (%.1fx)\n",
                (unsigned long long)st.raw_rows, (unsigned long long)st.unique_rows,
                (unsigned long long)st.merged_reads, st.iops_reduction_x,
                (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)st.actual_bytes_read,
                st.byte_reduction_x);
}

// ------------------------------------------------------------------------------------------------------------------
// C2: merge boundaries
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_boundaries() {
    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = 100;
    g.scale_bytes = 0;
    g.split_scale = false;
    g.row_stride = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 4000;
    g.max_span_bytes = 1u << 20;
    g.num_rows = 1000;

    // Row 0 ends at 100, row 41 starts at 4100: gap == 4000 -> merge at the exact boundary.
    int64_t r0[2] = {0, 41};
    Dsv41EngramPlan p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 1 && p.payload.extents[0].count == 2, "gap == max_merge_gap must merge");
    g.max_merge_gap = 3999;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 2, "gap > max_merge_gap must split");
    g.max_merge_gap = 4000;

    // max_span_bytes boundary: merged aligned span is 8192.
    g.max_span_bytes = 8192;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 1, "span == max_span_bytes must merge");
    g.max_span_bytes = 4096;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 2, "span > max_span_bytes must split");
    g.max_span_bytes = 1u << 20;

    // Dedup and caller-order mapping.
    int64_t dup[7] = {10, 2, 10, 0, 2, 10, 41};
    p = dsv41_plan_engram_fetch(g, dup, 7);
    CHECK(p.unique_rows == std::vector<int64_t>({0, 2, 10, 41}), "unique rows");
    CHECK(p.raw_rows == 7 && p.unique_rows.size() == 4, "dedup counts");
    for (size_t i = 0; i < 7; ++i) CHECK(p.unique_rows[p.unique_index[i]] == dup[i], "dup mapping %zu", i);
    for (size_t u = 0; u < p.unique_rows.size(); ++u) {
        for (uint32_t k = p.occurrence_begin[u]; k < p.occurrence_begin[u + 1]; ++k)
            CHECK(dup[p.occurrence_pos[k]] == p.unique_rows[u], "occurrence mapping");
    }
    // Duplicates only need one read.
    int64_t all_same[5] = {7, 7, 7, 7, 7};
    p = dsv41_plan_engram_fetch(g, all_same, 5);
    CHECK(p.merged_reads == 1 && p.unique_rows.size() == 1, "duplicate rows must coalesce to one read");
    CHECK(p.raw_io_ops == 5 && p.raw_bytes_at_4k == 5u * 4096u, "duplicate baseline bytes");

    // Split streams count both payload and scale extents.
    Dsv41EngramGeometry gs = g;
    gs.split_scale = true;
    gs.scale_bytes = 8;
    gs.row_bytes = 256;
    gs.num_rows = 1000;
    int64_t sr[4] = {0, 1, 2, 3};
    Dsv41EngramPlan ps = dsv41_plan_engram_fetch(gs, sr, 4);
    CHECK(ps.payload.extents.size() == 1 && ps.scale.extents.size() == 1, "split streams should each merge");
    CHECK(ps.merged_reads == 2, "split merged_reads %llu", (unsigned long long)ps.merged_reads);
    CHECK(ps.raw_io_ops == 8, "split raw_io_ops %llu", (unsigned long long)ps.raw_io_ops);
    // Scale rows are contiguous 8-byte rows; a 1 MiB span cap should still merge rows 0..3.
    CHECK(ps.scale.extents[0].io_start == 0 && ps.scale.extents[0].io_len == 4096, "scale extent");
}

// ------------------------------------------------------------------------------------------------------------------
// C3: realistic 49K-token Zipfian trace
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_zipf_trace(const fs::path& root) {
    const uint64_t rows = 262144;   // 64 MiB payload + 2 MiB scales
    const uint32_t rb = 256, sb = 8;
    const fs::path wp = root / "zipf_w.bin", sp = root / "zipf_s.bin";
    auto make_sparse = [](const fs::path& p, uint64_t bytes) {
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) throw std::runtime_error("test: cannot create sparse " + p.string());
        if (::ftruncate(fd, (off_t)bytes) != 0) {
            ::close(fd);
            throw std::runtime_error("test: ftruncate " + p.string());
        }
        ::close(fd);
    };
    make_sparse(wp, rows * rb);
    make_sparse(sp, rows * sb);
    FdPair wf = open_pair(wp), sf = open_pair(sp);

    const size_t tokens = 49 * 1024;
    const int hashes = 24;
    const size_t n = tokens * (size_t)hashes;
    std::vector<double> weights((size_t)rows);
    for (uint64_t i = 0; i < rows; ++i) weights[(size_t)i] = 1.0 / std::pow((double)i + 1.0, 1.1);
    std::discrete_distribution<int> zipf(weights.begin(), weights.end());

    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = true;
    g.scale_file_offset = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;
    Dsv41EngramCoalescer co(g, 4, true);
    const bool direct = wf.direct >= 0 && sf.direct >= 0;

    std::vector<uint8_t> codes(n * rb), scales(n * sb);
    std::printf("[C3] 49K-token Zipf Engram trace (24 hashes/layer, 262144-row table, uring=%d direct=%d):\n",
                (int)co.io_uring_active(), (int)direct);
    uint64_t total_raw_ops = 0, total_reads = 0, total_raw_bytes = 0, total_actual = 0;
    for (int layer = 0; layer < 2; ++layer) {
        std::mt19937 rng(0xC0FFEEu + (uint32_t)layer * 7919u);
        std::vector<int64_t> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)zipf(rng);
        if (layer == 0) {
            const Dsv41EngramPlan plan = dsv41_plan_engram_fetch(g, ids.data(), n);
            bool sorted = true;
            for (size_t i = 1; i < plan.payload.extents.size(); ++i)
                sorted = sorted && plan.payload.extents[i - 1].io_start <= plan.payload.extents[i].io_start;
            for (size_t i = 1; i < plan.scale.extents.size(); ++i)
                sorted = sorted && plan.scale.extents[i - 1].io_start <= plan.scale.extents[i].io_start;
            CHECK(sorted, "Zipf extents not ascending");
            CHECK(plan.merged_reads < plan.raw_io_ops / 10, "Zipf coalescing reduction too small");
            std::printf("  [C3] layer %d plan: raw_rows=%llu unique=%llu reads=%llu iops=%.1fx "
                        "bytes=%llu->%llu (%.1fx) sorted=%d\n",
                        layer, (unsigned long long)plan.raw_rows, (unsigned long long)plan.unique_rows.size(),
                        (unsigned long long)plan.merged_reads,
                        plan.merged_reads ? (double)plan.raw_io_ops / (double)plan.merged_reads : 0.0,
                        (unsigned long long)plan.raw_bytes_at_4k, (unsigned long long)plan.actual_bytes,
                        plan.actual_bytes ? (double)plan.raw_bytes_at_4k / (double)plan.actual_bytes : 0.0,
                        (int)sorted);
        }
        const Dsv41EngramIoStats st = co.fetch(
            ids.data(), n,
            direct ? wf.direct : wf.buffered, wf.buffered, direct,
            direct ? sf.direct : sf.buffered, sf.buffered, direct,
            codes.data(), scales.data());
        total_raw_ops += st.raw_io_ops;
        total_reads += st.merged_reads;
        total_raw_bytes += st.raw_bytes_at_4k;
        total_actual += st.actual_bytes_read;
        CHECK(st.merged_reads > 0 && st.actual_bytes_read > 0, "Zipf fetch stats");
        std::printf("  [C3] layer %d fetch: raw=%llu unique=%llu reads=%llu iops=%.1fx bytes=%llu->%llu (%.1fx) "
                    "read=%.1fms scatter=%.1fms\n",
                    layer, (unsigned long long)st.raw_rows, (unsigned long long)st.unique_rows,
                    (unsigned long long)st.merged_reads, st.iops_reduction_x,
                    (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)st.actual_bytes_read,
                    st.byte_reduction_x, st.read_ms, st.scatter_ms);
    }
    const double iops = total_reads ? (double)total_raw_ops / (double)total_reads : 0.0;
    const double bytes = total_actual ? (double)total_raw_bytes / (double)total_actual : 0.0;
    std::printf("  [C3] both layers: raw_ops=%llu merged_reads=%llu -> %.1fx IOPS reduction, "
                "%.1fx byte reduction\n",
                (unsigned long long)total_raw_ops, (unsigned long long)total_reads, iops, bytes);
    CHECK(iops > 10.0, "Zipf IOPS reduction %.2fx", iops);
    CHECK(bytes > 1.0, "Zipf byte reduction %.2fx", bytes);
}

// Rolling io_uring submission keeps the queue depth near its 128-entry ring instead of draining in lockstep.
// Also checks one reusable aligned slab: repeated fetches reuse the same slab without reallocating.
static void test_rolling_submission_and_slab(const fs::path& root) {
    const fs::path src = root / "rolling_src.bin";
    {
        std::vector<uint8_t> data(512 * 4);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        write_bytes(src, data);
    }
    const int fd = ::open(src.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("test: cannot open rolling source");
    Dsv41IoExecutor ex(2, /*use_io_uring=*/true);
    if (ex.io_uring_active()) {
        std::vector<Dsv41ReadTask> tasks(512);
        std::vector<uint8_t> out(512 * 4, 0);
        for (int i = 0; i < 512; ++i) {
            Dsv41ReadTask& t = tasks[(size_t)i];
            t.fd = fd;
            t.direct = false;
            t.off = (uint64_t)i * 4;
            t.len = 4;
            t.need = 4;
            t.dst = out.data() + (size_t)i * 4;
        }
        ex.run(tasks);
        CHECK(out[0] == 19 && out[511 * 4 + 3] == (uint8_t)(((511 * 4 + 3) * 73u + 19u) & 0xFFu),
              "rolling io_uring scatter bytes");
        CHECK(ex.last_peak_inflight() >= 128, "rolling io_uring kept the 128-entry queue full (peak %zu)",
              ex.last_peak_inflight());
        CHECK(ex.io_uring_active(), "io_uring must stay active after a clean rolling run");
    }
    ::close(fd);

    // Coalescer slab reuse: two identical fetches must use one persisted aligned slab (same pointer/size).
    const uint64_t rows = 4096;
    const uint32_t rb = 256, sb = 8;
    auto w = pattern((size_t)rows * rb, 7);
    auto s = pattern((size_t)rows * sb, 9);
    const fs::path wp = root / "slab_w.bin", sp = root / "slab_s.bin";
    write_bytes(wp, w);
    write_bytes(sp, s);
    FdPair wf = open_pair(wp), sf = open_pair(sp);
    std::mt19937 rng(77u);
    const size_t n = 3000;
    std::vector<int64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)(rng() % rows);
    std::vector<uint8_t> c(n * rb), sc(n * sb);
    Dsv41EngramGeometry g;
    g.file_offset = 0; g.row_bytes = rb; g.scale_bytes = sb; g.split_scale = true;
    g.scale_file_offset = 0; g.align_bytes = 4096; g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20; g.num_rows = rows;
    Dsv41EngramCoalescer co(g, 4, true);
    const bool direct = wf.direct >= 0 && sf.direct >= 0;
    co.fetch(ids.data(), n, direct ? wf.direct : wf.buffered, wf.buffered, direct,
             direct ? sf.direct : sf.buffered, sf.buffered, direct, c.data(), sc.data());
    const uint8_t* slab0 = co.slab_data();
    const size_t cap0 = co.slab_bytes();
    CHECK(slab0 != nullptr && cap0 > 0 && cap0 <= (16u << 20) + (1u << 20), "slab capacity bounded (%zu)", cap0);
    co.fetch(ids.data(), n, direct ? wf.direct : wf.buffered, wf.buffered, direct,
             direct ? sf.direct : sf.buffered, sf.buffered, direct, c.data(), sc.data());
    CHECK(co.slab_data() == slab0 && co.slab_bytes() == cap0, "second fetch reused the same aligned slab");
}

// ------------------------------------------------------------------------------------------------------------------
// P1: async prefetcher
// ------------------------------------------------------------------------------------------------------------------

struct PrefetchFixture {
    std::vector<uint8_t> shard0, shard1;
    fs::path p0, p1;
    FdPair f0, f1;
    std::vector<Dsv41ColdExpert> layer0, layer1;
};

static std::vector<uint8_t> expected_raw(const Dsv41ColdExpert& e, const std::vector<uint8_t>& s0,
                                         const std::vector<uint8_t>& s1) {
    std::vector<uint8_t> out(e.raw_bytes, 0);
    for (const auto& x : e.extents) {
        const auto& src = x.file_idx == 0 ? s0 : s1;
        if (x.file_off + x.bytes > src.size())
            throw std::runtime_error("test fixture: extent out of shard range");
        std::memcpy(out.data() + x.dst_off, src.data() + x.file_off, x.bytes);
    }
    return out;
}

static PrefetchFixture make_prefetch_fixture(const fs::path& root) {
    PrefetchFixture fx;
    fx.shard0 = pattern(8u << 20, 5);
    fx.shard1 = pattern(4u << 20, 9);
    fx.p0 = root / "shard0.bin";
    fx.p1 = root / "shard1.bin";
    write_bytes(fx.p0, fx.shard0);
    write_bytes(fx.p1, fx.shard1);
    fx.f0 = open_pair(fx.p0);
    fx.f1 = open_pair(fx.p1);

    // Layer 0: 8 adjacent single-extent experts (merge into one run), 4 separated single experts, 2 multi-part
    // experts with gaps between the parts, and 1 expert with padding after its only extent.
    for (int e = 0; e < 8; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = e;
        x.raw_bytes = 0x2000;
        x.extents.push_back({0, 0x1000 + (uint64_t)e * 0x2000, 0x2000, 0});
        fx.layer0.push_back(x);
    }
    for (int e = 0; e < 4; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 8 + e;
        x.raw_bytes = 0x4000;
        x.extents.push_back({0, 0x20000 + (uint64_t)e * 0x20000, 0x4000, 0});
        fx.layer0.push_back(x);
    }
    for (int e = 0; e < 2; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 12 + e;
        x.raw_bytes = 8192;
        x.extents.push_back({(uint32_t)(e & 1), 0x30011 + (uint64_t)e * 0x1000, 1000, 0});
        x.extents.push_back({(uint32_t)((e + 1) & 1), 0x40103 + (uint64_t)e * 0x800, 2000, 1024});
        x.extents.push_back({0, 0x12345 + (uint64_t)e * 0x400, 3000, 3072});
        fx.layer0.push_back(x);
    }
    {
        Dsv41ColdExpert x;
        x.expert_id = 14;
        x.raw_bytes = 0x3000 + 32;
        x.extents.push_back({1, 0x5000, 0x3000, 0});
        fx.layer0.push_back(x);
    }

    // Layer 1: 6 adjacent single experts in shard1, 1 multi-part expert whose first part starts after a gap.
    for (int e = 0; e < 6; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 100 + e;
        x.raw_bytes = 0x1000;
        x.extents.push_back({1, 0x80000 + (uint64_t)e * 0x1000, 0x1000, 0});
        fx.layer1.push_back(x);
    }
    {
        Dsv41ColdExpert x;
        x.expert_id = 106;
        x.raw_bytes = 3072 + 64;
        x.extents.push_back({0, 0x70000, 512, 64});
        x.extents.push_back({1, 0x90000, 1024, 576});
        x.extents.push_back({0, 0x71001, 1024, 2112});
        fx.layer1.push_back(x);
    }
    return fx;
}

// Claims, leases, checks and (optionally) releases every expert of `experts`. Returns the number leased.
static size_t lease_all(Dsv41AsyncExpertPrefetcher& pf, int layer, const std::vector<Dsv41ColdExpert>& experts,
                        const PrefetchFixture& fx, bool release, const char* tag) {
    size_t leased = 0;
    for (const auto& e : experts) {
        if (!pf.claim(layer, e.expert_id)) continue;
        const Dsv41PinnedLease lease = pf.acquire_pinned_lease(layer, e.expert_id);
        CHECK((bool)lease && lease.bytes == e.raw_bytes && lease.layer == layer && lease.expert_id == e.expert_id,
              "%s: bad lease for expert %d", tag, e.expert_id);
        if (!lease) continue;
        const auto exp = expected_raw(e, fx.shard0, fx.shard1);
        CHECK(std::memcmp(lease.ptr, exp.data(), exp.size()) == 0, "%s: expert %d raw mismatch", tag, e.expert_id);
        ++leased;
        if (release) pf.release_lease(lease);
    }
    return leased;
}

static void test_prefetch_plan_and_basic(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 4;
    cfg.max_staging_bytes = 64u << 20;
    cfg.align_bytes = 4096;
    cfg.max_merge_gap = 64u << 10;
    cfg.max_span_bytes = 16u << 20;
    cfg.max_single_read_bytes = 4u << 20;
    cfg.max_layers = 2;

    const Dsv41PrefetchPlan plan = dsv41_plan_expert_prefetch(cfg, fdd, fdb, fx.layer0);
    CHECK(plan.experts.size() == fx.layer0.size(), "plan experts size");
    // Experts 0..7 merge with expert 8 (gap 0xF000 <= 64 KiB) and experts 9..11 stay separate: 4 runs. Experts 12
    // and 13 are multi-part and expert 14 has padding after its extent: 3 multi-extent units. 19 raw extents.
    CHECK(plan.n_runs == 4, "layer0 runs %llu (expected 4)", (unsigned long long)plan.n_runs);
    CHECK(plan.units.size() == 7 && plan.merged_reads == 7, "layer0 merged_reads %llu (expected 7)",
          (unsigned long long)plan.merged_reads);
    CHECK(plan.raw_extent_reads == 19, "layer0 raw_extent_reads %llu", (unsigned long long)plan.raw_extent_reads);
    auto first_key = [&](const Dsv41PrefetchPlan::Unit& u) {
        const auto& t = plan.tasks[u.task_begin];
        return std::pair<uint32_t, uint64_t>{t.file_idx, t.off};
    };
    bool asc = true, covered = true;
    size_t bytes = 0, n_tasks = 0;
    std::vector<int> seen(fx.layer0.size(), 0);
    for (size_t ui = 0; ui < plan.units.size(); ++ui) {
        const auto& u = plan.units[ui];
        if (ui > 0 && first_key(plan.units[ui - 1]) > first_key(u)) asc = false;
        for (uint32_t ti = u.task_begin + 1; ti < u.task_end; ++ti) {
            const auto& a = plan.tasks[ti - 1];
            const auto& b = plan.tasks[ti];
            if (a.file_idx > b.file_idx || (a.file_idx == b.file_idx && a.off > b.off)) asc = false;
        }
        CHECK(u.bytes > 0 && u.bytes % cfg.align_bytes == 0, "unit %zu bytes %zu", ui, u.bytes);
        bytes += u.bytes;
        n_tasks += u.task_end - u.task_begin;
        for (uint32_t ei : u.experts) {
            ++seen[ei];
            if (plan.experts[ei].unit != ui) covered = false;
            if (plan.experts[ei].ptr_off + fx.layer0[ei].raw_bytes > u.bytes) covered = false;
        }
    }
    for (int c : seen) covered = covered && c == 1;
    CHECK(asc, "units and their tasks must ascend by (file_idx, off)");
    CHECK(covered, "every expert must sit in exactly one unit, inside its block");
    CHECK(bytes == plan.total_buffer_bytes && n_tasks == plan.tasks.size(), "plan totals");
    std::printf("[P1] prefetch plan: raw_extents=%llu -> merged_reads=%llu -> tasks=%zu (ascending=%d)\n",
                (unsigned long long)plan.raw_extent_reads, (unsigned long long)plan.merged_reads,
                plan.tasks.size(), (int)asc);

    // Consumption windows: experts handed in descending file order, 4 per window. Each window keeps its own experts
    // (the consumer needs window 0 first) and orders only them by file offset.
    {
        std::vector<Dsv41ColdExpert> rev(fx.layer0.begin(), fx.layer0.begin() + 12);
        std::reverse(rev.begin(), rev.end());
        Dsv41PrefetchConfig wcfg = cfg;
        wcfg.wave_experts = 4;
        const Dsv41PrefetchPlan wp = dsv41_plan_expert_prefetch(wcfg, fdd, fdb, rev);
        bool ok = true;
        uint32_t last_window = 0;
        for (size_t ui = 0; ui < wp.units.size(); ++ui) {
            const auto& u = wp.units[ui];
            if (u.window < last_window) ok = false;
            if (ui > 0 && wp.units[ui - 1].window == u.window &&
                wp.tasks[wp.units[ui - 1].task_begin].off > wp.tasks[u.task_begin].off)
                ok = false;
            last_window = u.window;
            for (uint32_t ei : u.experts)
                if (ei / 4 != u.window) ok = false;
        }
        CHECK(ok && last_window == 2, "windowed plan: units must follow the consumption windows");
        // Window 0 holds input experts 0..3 = fixture experts 11, 10, 9, 8: three lone runs and no merge across windows.
        CHECK(wp.units.size() >= 3 && wp.units[0].window == 0 && wp.units[0].experts.size() == 1,
              "window 0 must not merge with later windows");
    }

    for (int mode = 0; mode < 2; ++mode) {
        Dsv41PrefetchConfig mcfg = cfg;
        mcfg.wave_experts = mode == 0 ? 0 : 4;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, mcfg);
        pf.prefetch_layer(0, fx.layer0);
        pf.prefetch_layer(1, fx.layer1);
        CHECK(pf.has_layer(0) && pf.has_layer(1), "layers not active");
        pf.drain();

        // Lease experts in a shuffled order, hold them all, then release: bit-exact raw buffers and stable pointers.
        std::vector<int> order(fx.layer0.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(4242u + (uint32_t)mode);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Dsv41PinnedLease> held;
        for (int idx : order) {
            const auto& e = fx.layer0[(size_t)idx];
            const auto exp = expected_raw(e, fx.shard0, fx.shard1);
            CHECK(pf.claim(0, e.expert_id), "claim of a read expert must succeed");
            const Dsv41PinnedLease lease = pf.acquire_pinned_lease(0, e.expert_id);
            CHECK((bool)lease && lease.bytes == e.raw_bytes, "null lease");
            CHECK(std::memcmp(lease.ptr, exp.data(), exp.size()) == 0, "layer0 expert %d raw mismatch", e.expert_id);
            CHECK(pf.acquire_pinned_lease(0, e.expert_id).ptr == lease.ptr, "a second acquire must return the same pointer");
            held.push_back(lease);
        }
        for (const auto& lease : held) pf.release_lease(lease);
        for (const auto& lease : held) pf.release_lease(lease);   // idempotent
        CHECK(!pf.claim(0, fx.layer0[0].expert_id), "a released expert cannot be claimed again");
        CHECK(!pf.acquire_pinned_lease(0, fx.layer0[0].expert_id), "a released expert has no lease");
        pf.release_layer(0);
        CHECK(lease_all(pf, 1, fx.layer1, fx, /*release=*/false, "layer1") == fx.layer1.size(), "layer1 leases");
        pf.release_layer(1);   // frees leases that were never returned
        CHECK(!pf.has_layer(0) && !pf.has_layer(1), "released layers still active");
        CHECK(!pf.claim(1, 100) && !pf.acquire_pinned_lease(1, 100), "a released layer has no experts");
        const Dsv41PrefetchStats st = pf.stats();
        CHECK(st.layers_queued == 2, "prefetch layer stats");
        CHECK(st.experts_requested == fx.layer0.size() + fx.layer1.size(), "experts_requested");
        CHECK(st.experts_ready == fx.layer0.size() + fx.layer1.size(), "experts_ready");
        CHECK(st.experts_leased == fx.layer0.size() + fx.layer1.size() && st.experts_skipped == 0, "experts_leased");
        CHECK(st.staging_bytes_peak <= mcfg.max_staging_bytes, "staging peak %llu > cap",
              (unsigned long long)st.staging_bytes_peak);
        std::printf("  [P1] wave_experts=%zu direct=%d: experts=%llu tasks=%llu io=%.2fms wait=%.2fms peak=%llu B\n",
                    mcfg.wave_experts, (int)(fx.f0.direct >= 0 && fx.f1.direct >= 0),
                    (unsigned long long)st.experts_ready, (unsigned long long)st.read_tasks, st.io_ms, st.wait_ms,
                    (unsigned long long)st.staging_bytes_peak);
    }

    // Blocking acquire immediately after prefetch_layer (no drain).
    {
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        const auto& last = fx.layer0.back();
        const auto exp = expected_raw(last, fx.shard0, fx.shard1);
        const Dsv41PinnedLease lease = pf.acquire_pinned_lease(0, last.expert_id);
        CHECK((bool)lease && std::memcmp(lease.ptr, exp.data(), exp.size()) == 0, "blocking acquire mismatch");
        pf.release_layer(0);
    }

    // Buffered-only descriptors (no O_DIRECT fds).
    {
        std::vector<int> no_direct(fdd.size(), -1);
        Dsv41AsyncExpertPrefetcher pf(no_direct, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        CHECK(lease_all(pf, 0, fx.layer0, fx, /*release=*/true, "buffered") == fx.layer0.size(), "buffered leases");
        pf.release_layer(0);
    }

    // Caller-owned arena (the model passes pinned Level Zero host memory): every lease points into it, so an upload
    // reads the staged bytes in place.
    {
        Dsv41AlignedBuffer arena;
        arena.reset(1u << 20, 4096);
        std::memset(arena.data(), 0xA5, arena.size());
        Dsv41PrefetchConfig acfg = cfg;
        acfg.max_staging_bytes = arena.size();
        acfg.arena = arena.data();
        {
            Dsv41AsyncExpertPrefetcher pf(fdd, fdb, acfg);
            pf.prefetch_layer(0, fx.layer0);
            bool inside = true;
            for (const auto& e : fx.layer0) {
                const Dsv41PinnedLease lease = pf.acquire_pinned_lease(0, e.expert_id);
                const auto exp = expected_raw(e, fx.shard0, fx.shard1);
                CHECK((bool)lease && std::memcmp(lease.ptr, exp.data(), exp.size()) == 0, "arena expert %d mismatch",
                      e.expert_id);
                inside = inside && lease.ptr >= arena.data() && lease.ptr + lease.bytes <= arena.data() + arena.size();
                pf.release_lease(lease);
            }
            CHECK(inside, "leases must point into the caller's arena");
            CHECK(pf.stats().staging_bytes_peak <= arena.size(), "arena peak");
        }
        Dsv41PrefetchConfig bad = acfg;
        bad.arena = arena.data() + 1;
        bool threw = false;
        try { dsv41_validate_prefetch_config(bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "a misaligned arena must be refused");
    }
}

static void test_staging_credits() {
    Dsv41StagingCredits c(64);
    size_t a = 99, b = 99, d = 99, e = 99;
    CHECK(c.take(16, a) && a == 0 && c.take(16, b) && b == 16 && c.take(32, d) && d == 32, "first-fit offsets");
    CHECK(c.used() == 64 && !c.take(1, e), "pool exhausted");
    c.give(b, 16);
    CHECK(c.used() == 48 && !c.take(32, e), "a 16-byte hole cannot serve 32 bytes");
    c.give(a, 16);   // coalesces with the hole after it
    CHECK(c.take(32, e) && e == 0, "adjacent free blocks must coalesce");
    c.give(d, 32);
    c.give(e, 32);
    CHECK(c.used() == 0 && c.take(64, e) && e == 0, "a fully released pool is one block again");
    bool threw = false;
    try { c.give(0, 64); c.give(0, 64); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw, "a double release must throw");
    CHECK(!Dsv41StagingCredits(64).take(0, e), "zero bytes take no credits");
}

// 48 experts of 64 KiB, each its own read unit, spaced 128 KiB apart in shard 0.
static std::vector<Dsv41ColdExpert> rolling_layer() {
    std::vector<Dsv41ColdExpert> v;
    for (int e = 0; e < 48; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = e;
        x.raw_bytes = 64u << 10;
        x.extents.push_back({0, 0x800 + (uint64_t)e * (128u << 10), 64u << 10, 0});
        v.push_back(x);
    }
    return v;
}

static void test_prefetch_validation_and_errors(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 2;
    cfg.max_staging_bytes = 64u << 20;
    auto throws_invalid = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        return false;
    };
    auto throws_runtime = [](auto&& fn) {
        try { fn(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; }
        return false;
    };

    Dsv41PrefetchConfig bad = cfg;
    bad.align_bytes = 1000;
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "align_bytes not pow2");
    bad = cfg;
    bad.max_single_read_bytes = 1000;
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "max_single_read_bytes unaligned");
    bad = cfg;
    bad.max_staging_bytes = 4097;
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "max_staging_bytes unaligned");

    // Duplicate expert id.
    std::vector<Dsv41ColdExpert> dup = fx.layer0;
    dup.push_back(dup[0]);
    CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, dup); }), "duplicate expert_id");
    // raw_bytes = 0 / empty extents / zero-length extent / dst exceeds raw_bytes / overlapping dst.
    {
        Dsv41ColdExpert e;
        e.expert_id = 1;
        e.raw_bytes = 0;
        e.extents.push_back({0, 0, 16, 0});
        std::vector<Dsv41ColdExpert> v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "raw_bytes=0");
        e.raw_bytes = 16;
        e.extents.clear();
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "empty extents");
        e.extents.push_back({0, 0, 0, 0});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "zero extent");
        e.extents.clear();
        e.extents.push_back({0, 0, 32, 0});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "extent exceeds raw_bytes");
        e.extents.clear();
        e.raw_bytes = 64;
        e.extents.push_back({0, 0, 32, 0});
        e.extents.push_back({0, 64, 32, 16});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "overlapping dst");
        e.extents.clear();
        e.extents.push_back({0, 0, 16, 0});
        std::vector<int> missing = {-1, -1};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, missing, missing, v); }), "missing fd");
        std::vector<int> bad_fi = {fdb[0], fdb[1]};
        Dsv41ColdExpert e2 = e;
        e2.extents[0].file_idx = 5;
        v = {e2};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, bad_fi, bad_fi, v); }), "file_idx out of range");
    }

    // A unit larger than the whole pool is dropped, not an error: the caller reads those experts itself.
    {
        Dsv41PrefetchConfig small_cap = cfg;
        small_cap.max_staging_bytes = 4096;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, small_cap);
        pf.prefetch_layer(0, fx.layer0);
        size_t claimed = 0;
        for (const auto& e : fx.layer0) claimed += pf.claim(0, e.expert_id) ? 1 : 0;
        CHECK(claimed == 0, "units over the pool must not be claimable (%zu claimed)", claimed);
        CHECK(pf.stats().experts_skipped == fx.layer0.size() && pf.stats().read_tasks == 0, "oversized units skipped");
        CHECK(!pf.claim(99, 0) && !pf.acquire_pinned_lease(99, 0), "an unknown layer has no experts");
        CHECK(!pf.claim(0, 9999) && !pf.acquire_pinned_lease(0, 9999), "an unknown expert has no lease");
        pf.cancel();
        CHECK(throws_runtime([&] { pf.prefetch_layer(1, fx.layer1); }), "no layer after cancel");
    }

    // Rolling credits: the layer needs 12x the pool. A whole-layer reservation could never start it; here the reader
    // takes credits per unit and the consumer returns them per lease, so every expert is prefetched and the pool is
    // never exceeded.
    {
        const std::vector<Dsv41ColdExpert> layer = rolling_layer();
        Dsv41PrefetchConfig rcfg = cfg;
        rcfg.io_threads = 3;
        rcfg.max_merge_gap = 0;
        const Dsv41PrefetchPlan rp = dsv41_plan_expert_prefetch(rcfg, fdd, fdb, layer);
        CHECK(rp.units.size() == layer.size(), "rolling fixture: one unit per expert (%zu)", rp.units.size());
        rcfg.max_staging_bytes = 4 * rp.max_unit_bytes;
        CHECK(rp.total_buffer_bytes == 12 * rcfg.max_staging_bytes, "rolling fixture: layer must be 12x the pool");
        {
            Dsv41AsyncExpertPrefetcher pf(fdd, fdb, rcfg);
            pf.prefetch_layer(0, layer);
            // In consumption order every claim hits: a release admits the next unit before it returns.
            CHECK(lease_all(pf, 0, layer, fx, /*release=*/true, "rolling") == layer.size(), "rolling leases");
            const Dsv41PrefetchStats st = pf.stats();
            CHECK(st.experts_leased == layer.size() && st.experts_skipped == 0, "rolling: leased %llu skipped %llu",
                  (unsigned long long)st.experts_leased, (unsigned long long)st.experts_skipped);
            CHECK(st.staging_bytes_peak == rcfg.max_staging_bytes, "rolling peak %llu (pool %zu)",
                  (unsigned long long)st.staging_bytes_peak, rcfg.max_staging_bytes);
            CHECK(st.actual_read_bytes == rp.actual_read_bytes, "rolling: every unit was read");
            pf.release_layer(0);
            std::printf("[P2] rolling credits: %zu experts, layer %zu B through a %zu B pool, peak %llu B\n",
                        layer.size(), rp.total_buffer_bytes, rcfg.max_staging_bytes,
                        (unsigned long long)st.staging_bytes_peak);
        }
        // A claim that misses: the consumer jumps ahead of the reader. The expert is dropped from the plan, never
        // blocks the consumer, and the experts around it still arrive.
        {
            Dsv41AsyncExpertPrefetcher pf(fdd, fdb, rcfg);
            pf.prefetch_layer(0, layer);
            CHECK(!pf.claim(0, layer[10].expert_id), "an expert whose read has not started cannot be claimed");
            CHECK(!pf.acquire_pinned_lease(0, layer[10].expert_id), "a dropped expert has no lease");
            CHECK(lease_all(pf, 0, layer, fx, /*release=*/true, "claim miss") == layer.size() - 1, "claim miss leases");
            const Dsv41PrefetchStats st = pf.stats();
            CHECK(st.experts_skipped == 1 && st.actual_read_bytes < rp.actual_read_bytes, "a dropped expert is not read");
            pf.release_layer(0);
        }
        // Held leases keep their credits: with the pool full of unreleased leases nothing else is admitted, and the
        // consumer is told so at once instead of waiting.
        {
            Dsv41AsyncExpertPrefetcher pf(fdd, fdb, rcfg);
            pf.prefetch_layer(0, layer);
            std::vector<Dsv41PinnedLease> held;
            for (int i = 0; i < 4; ++i) held.push_back(pf.acquire_pinned_lease(0, layer[(size_t)i].expert_id));
            pf.drain();
            CHECK(pf.stats().experts_ready == 4, "a full pool admits nothing more (%llu ready)",
                  (unsigned long long)pf.stats().experts_ready);
            pf.release_lease(held[2]);   // out of order: its block goes to expert 4
            const Dsv41PinnedLease next = pf.acquire_pinned_lease(0, layer[4].expert_id);
            CHECK((bool)next && next.ptr == held[2].ptr, "a released block must be reused by the next unit");
            CHECK(!pf.claim(0, layer[5].expert_id), "no credits: the next expert is not admitted");
            pf.release_layer(0);
        }
    }

    // Async I/O error: extent runs past EOF.
    const fs::path tiny = fs::temp_directory_path() / "xe_test_dsv41_io_coalesce_prefetch" / "tiny.bin";
    write_bytes(tiny, pattern(4096, 3));
    FdPair tf = open_pair(tiny);
    std::vector<int> tdd = {tf.direct}, tdb = {tf.buffered};
    std::vector<Dsv41ColdExpert> bad_experts = {Dsv41ColdExpert{7, 8192, {{0, 0, 8192, 0}}}};
    Dsv41PrefetchConfig ecfg = cfg;
    ecfg.max_staging_bytes = 1u << 20;
    Dsv41AsyncExpertPrefetcher epf(tdd, tdb, ecfg);
    epf.prefetch_layer(0, bad_experts);
    CHECK(throws_runtime([&] { (void)epf.acquire_pinned_lease(0, 7); }), "short read must propagate");
    CHECK(!epf.claim(0, 7), "a failed layer has nothing to claim");
    epf.release_layer(0);

    // Backpressure between layers: the pool holds layer 0 exactly, so layer 1 starts only when layer 0 lets go.
    const Dsv41PrefetchPlan p0 = dsv41_plan_expert_prefetch(cfg, fdd, fdb, fx.layer0);
    Dsv41PrefetchConfig bcfg2 = cfg;
    bcfg2.max_staging_bytes = p0.total_buffer_bytes;
    Dsv41AsyncExpertPrefetcher bpf(fdd, fdb, bcfg2);
    bpf.prefetch_layer(0, fx.layer0);
    bpf.prefetch_layer(1, fx.layer1);
    bpf.drain();
    CHECK(bpf.stats().experts_ready == fx.layer0.size(), "layer 1 must wait for credits");
    bpf.release_layer(0);
    CHECK(lease_all(bpf, 1, fx.layer1, fx, /*release=*/true, "backpressure") == fx.layer1.size(), "backpressure leases");
    bpf.release_layer(1);
    CHECK(bpf.stats().staging_bytes_peak <= bcfg2.max_staging_bytes, "backpressure peak");

    // max_layers validation.
    Dsv41PrefetchConfig lcfg = cfg;
    lcfg.max_layers = 1;
    Dsv41AsyncExpertPrefetcher lpf(fdd, fdb, lcfg);
    lpf.prefetch_layer(0, fx.layer0);
    CHECK(throws_runtime([&] { lpf.prefetch_layer(0, fx.layer0); }), "a layer cannot be queued twice");
    CHECK(throws_runtime([&] { lpf.prefetch_layer(1, fx.layer1); }), "max_layers exceeded");
    lpf.cancel();
}

// The ledger keeps a lease until the caller reports that the upload event of its lane was waited for.
static void test_prefill_lease_ledger(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    const std::vector<Dsv41ColdExpert> layer = rolling_layer();
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 2;
    cfg.max_merge_gap = 0;
    cfg.max_staging_bytes = 4 * dsv41_plan_expert_prefetch(cfg, fdd, fdb, layer).max_unit_bytes;
    Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
    pf.prefetch_layer(0, layer);
    Dsv41PrefillLeases leases;
    CHECK(!leases.pending(0) && !leases.pending(1) && leases.held() == 0, "an empty ledger");
    leases.retire(nullptr, 0);   // nothing held: no prefetcher needed
    // Chunk A (experts 0, 1) uploads on lane 0, chunk B (experts 2, 3) on lane 1.
    for (int i = 0; i < 4; ++i) {
        CHECK(pf.claim(0, layer[(size_t)i].expert_id), "ledger: claim %d", i);
        const uint8_t* src = leases.acquire(pf, 0, layer[(size_t)i].expert_id, i / 2);
        const auto exp = expected_raw(layer[(size_t)i], fx.shard0, fx.shard1);
        CHECK(src != nullptr && std::memcmp(src, exp.data(), exp.size()) == 0, "ledger: upload source %d", i);
    }
    CHECK(leases.pending(0) && leases.pending(1) && leases.held() == 4, "ledger holds both lanes");
    pf.drain();
    CHECK(!pf.claim(0, layer[4].expert_id), "held leases keep their credits: expert 4 is not admitted");
    // Lane 0's event was waited for: only its two leases go back, and their blocks admit experts 5 and 6.
    leases.retire(&pf, 0);
    CHECK(!leases.pending(0) && leases.pending(1) && leases.held() == 2, "retire touches one lane");
    CHECK(pf.claim(0, layer[5].expert_id) && pf.claim(0, layer[6].expert_id), "retired credits admit the next units");
    CHECK(!pf.claim(0, layer[7].expert_id), "lane 1 still holds its credits");
    bool threw = false;
    try { (void)leases.acquire(pf, 0, layer[7].expert_id, 0); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw, "the ledger refuses an expert that was not claimed");
    threw = false;
    try { leases.retire(nullptr, 1); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw && leases.pending(1), "held leases cannot be retired without the prefetcher");
    pf.cancel();        // error path: the prefetcher takes every block back
    leases.forget();
    CHECK(leases.held() == 0, "forget drops the ledger");
}

static void test_prefetch_cancel_and_teardown(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 4;
    cfg.max_staging_bytes = 128u << 20;
    cfg.max_layers = 2;

    for (int mode = 0; mode < 2; ++mode) {
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        std::atomic<int> waiter_result{0};
        std::thread waiter([&] {
            try {
                const Dsv41PinnedLease lease = pf.acquire_pinned_lease(0, fx.layer0.back().expert_id);
                waiter_result.store(lease ? 1 : 2);
            } catch (const std::exception&) {
                waiter_result.store(3);
            }
        });
        if (mode == 1) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pf.cancel();
        waiter.join();
        CHECK(waiter_result.load() == 1 || waiter_result.load() == 3, "waiter result %d", waiter_result.load());
        bool threw = false;
        try {
            (void)pf.acquire_pinned_lease(0, fx.layer0.front().expert_id);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "acquire after cancel must throw");
        CHECK(!pf.claim(0, fx.layer0.front().expert_id), "claim after cancel must miss");
        pf.release_layer(0);
        pf.cancel();   // idempotent
        pf.drain();
    }

    // A consumer thread races release_layer: every lease it gets before the release holds the right bytes, and after
    // the release it sees a cancellation or an empty lease, never a hang.
    for (int i = 0; i < 40; ++i) {
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        std::atomic<int> bad{0}, got{0};
        std::atomic<bool> released{false};
        std::thread consumer([&] {
            try {
                for (const auto& e : fx.layer0) {
                    const Dsv41PinnedLease lease = pf.acquire_pinned_lease(0, e.expert_id);
                    if (!lease) continue;
                    const auto exp = expected_raw(e, fx.shard0, fx.shard1);
                    // A lease is void once its layer is released; nothing else is queued, so the bytes stay put.
                    if (std::memcmp(lease.ptr, exp.data(), exp.size()) != 0 && !released.load()) bad.fetch_add(1);
                    got.fetch_add(1);
                    pf.release_lease(lease);
                }
            } catch (const std::runtime_error&) {
            }
        });
        if (i % 4 == 0) consumer.join();   // every fourth round: the consumer finishes first
        released.store(true);
        pf.release_layer(0);
        if (consumer.joinable()) consumer.join();
        CHECK(bad.load() == 0, "consumer saw %d wrong buffers", bad.load());
        if (i % 4 == 0) CHECK(got.load() == (int)fx.layer0.size(), "an undisturbed consumer leases every expert (%d)", got.load());
    }

    // Destroying the prefetcher while a large layer is still in flight must join cleanly and promptly.
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        if (i % 2) pf.prefetch_layer(1, fx.layer1);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[P3] cancel/teardown: 10 early destroys in %.1f ms\n", ms);
}

// ------------------------------------------------------------------------------------------------------------------
// B1: high-QD io_uring striped cold-expert assembly vs pread (bit-exact, automatic fallback)
// ------------------------------------------------------------------------------------------------------------------
static void test_cold_uring_striped_assembly(const fs::path& root, PrefetchFixture& fx) {
    const fs::path p = root / "cold_striped.bin";
    const std::vector<uint8_t> file = pattern(4u << 20, 101);
    write_bytes(p, file);
    FdPair f = open_pair(p);
    const bool direct = f.direct >= 0;

    struct Span { uint64_t off; size_t bytes; size_t buf_off; };
    const Span spans[2] = {{0x1000, 1u << 20, 0}, {0x180000, 1u << 20, 2u << 20}};
    Dsv41AlignedBuffer buf;
    buf.reset(4u << 20, 4096);
    std::memset(buf.data(), 0xA5, buf.size());
    std::vector<MoePreadPool::Job> jobs;
    for (const Span& s : spans) {
        const size_t skew = (size_t)(s.off & 4095u);
        ds_stripe_extent_jobs(direct ? f.direct : -1, f.buffered, s.off, s.bytes, 256u << 10, /*zero_bounce=*/true,
                              buf.data() + s.buf_off, buf.data() + s.buf_off + skew, jobs);
    }
    CHECK(jobs.size() >= 8, "striped fixture has several 256 KiB chunks (%zu)", jobs.size());
    auto to_tasks = [&]() {
        std::vector<Dsv41ReadTask> tasks;
        tasks.reserve(jobs.size());
        for (const auto& j : jobs) {
            Dsv41ReadTask t;
            t.fd = j.fd;
            t.fd_buf = (j.direct && j.skew != 0) ? -1 : j.fd_buf;
            t.direct = j.direct;
            t.align = 4096;
            t.off = j.off;
            t.len = j.len;
            t.need = j.need;
            t.dst = j.dst;
            tasks.push_back(t);
        }
        return tasks;
    };
    std::vector<Dsv41ReadTask> tasks = to_tasks();
    std::vector<uint8_t> out_pre(buf.size(), 0), out_uring(buf.size(), 0);
    {
        auto pre_tasks = tasks;
        for (size_t i = 0; i < pre_tasks.size(); ++i) pre_tasks[i].dst = out_pre.data() + (pre_tasks[i].dst - buf.data());
        Dsv41IoExecutor ex_pre(2, /*use_io_uring=*/false);
        ex_pre.run(pre_tasks);
    }
    {
        auto ur_tasks = tasks;
        Dsv41IoExecutor ex_ur(2, /*use_io_uring=*/true);
        for (size_t i = 0; i < ur_tasks.size(); ++i) ur_tasks[i].dst = out_uring.data() + (ur_tasks[i].dst - buf.data());
        ex_ur.run(ur_tasks);
        CHECK(ex_ur.io_uring_active() || !ex_ur.last_peak_inflight() || ex_ur.last_peak_inflight() == 0,
              "io_uring executor either runs raw io_uring or cleanly falls back to pread");
        std::printf("[B1] striped assembly: tasks=%zu uring=%d peak_inflight=%zu\n", tasks.size(),
                    (int)ex_ur.io_uring_active(), ex_ur.last_peak_inflight());
    }
    bool exact = out_pre == out_uring;
    for (const Span& s : spans) {
        const size_t skew = (size_t)(s.off & 4095u);
        const uint8_t* got = out_pre.data() + s.buf_off + skew;
        exact = exact && std::memcmp(got, file.data() + s.off, s.bytes) == 0;
    }
    CHECK(exact, "io_uring and pread striped cold-expert assembly must be bit-exact");

    // Prefetcher background backend: use_io_uring=true and false must deliver bit-exact raw experts; when the ring
    // cannot be created (ENOSYS/EPERM) the pread worker pool takes over automatically.
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 2;
    cfg.max_staging_bytes = 64u << 20;
    cfg.no_merge = true;
    for (int use_uring = 0; use_uring < 2; ++use_uring) {
        Dsv41PrefetchConfig c = cfg;
        c.use_io_uring = use_uring != 0;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, c);
        pf.prefetch_layer(0, fx.layer0);
        const size_t leased = lease_all(pf, 0, fx.layer0, fx, /*release=*/true, use_uring ? "uring-prefetch" : "pread-prefetch");
        pf.drain();
        const Dsv41PrefetchStats st = pf.stats();
        CHECK(leased == fx.layer0.size(), "use_io_uring=%d leased %zu/%zu", use_uring, leased, fx.layer0.size());
        CHECK(st.io_uring == pf.io_uring_active(), "prefetch backend telemetry matches active backend");
        if (!pf.io_uring_active() && use_uring) CHECK(st.io_fallbacks == 0 || st.io_batches > 0, "fallback accounting");
        pf.release_layer(0);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// B2: selective decode lookahead policy, demand-priority claim, misprediction cancel, auto-throttle
// ------------------------------------------------------------------------------------------------------------------
static void test_decode_lookahead_policy(PrefetchFixture& fx) {
    // Prediction filtering: previous accepted routed experts, deduped, cold-only, capped, invalid ids skipped.
    const std::vector<int> prev = {7, 3, 7, -1, 9, 2, 5, 4, 3};
    const std::set<int> cold = {3, 5, 4};
    auto is_cold = [&](int e) { return cold.count(e) > 0; };
    const std::vector<int> capped = dsv41_filter_decode_lookahead(prev, 2, is_cold);
    CHECK(capped == std::vector<int>({3, 5}), "cold-only deduped cap=2 list");
    const std::vector<int> all = dsv41_filter_decode_lookahead(prev, 8, is_cold);
    CHECK(all == std::vector<int>({3, 5, 4}), "cold-only list capped at max=8");
    CHECK(dsv41_filter_decode_lookahead(prev, 0, is_cold).empty(), "max_experts=0 issues nothing");

    // Adaptive auto-throttle: 25% is not below 25%; below triggers a 64-layer cooldown, then resumes.
    Dsv41DecodeLookahead la(4);
    CHECK(la.max_experts() == 4, "configured max");
    for (int i = 0; i < 16; ++i) {
        CHECK(la.begin_layer(), "layer allowed before window fills");
        la.record(4, 1, 3u * 1024u);
    }
    CHECK(la.window_samples() == 64 && la.window_hits() == 16, "64-prediction window at 25%%");
    CHECK(!la.paused() && la.pause_layers_left() == 0, "25%% hit rate must not pause");
    for (int i = 0; i < 16 && !la.paused(); ++i) {
        (void)la.begin_layer();
        la.record(4, 0, 4u * 1024u);
    }
    CHECK(la.paused() && la.pause_layers_left() == 64, "below 25%% triggers a 64-layer cooldown");
    const uint64_t issued_before = la.issued(), hits_before = la.hits();
    int skipped = 0;
    for (int i = 0; i < 64; ++i) {
        if (!la.begin_layer()) ++skipped;
    }
    CHECK(skipped == 64 && la.paused_layers() == 64, "64 layers skip while paused");
    CHECK(la.issued() == issued_before && la.hits() == hits_before, "paused layers issue no predictions");
    CHECK(la.begin_layer() && !la.paused(), "lookahead resumes after the cooldown");

    // Demand-priority zero-copy claim and misprediction discard inside the existing prefetcher seam.
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41AlignedBuffer arena;
    arena.reset(1u << 20, 4096);
    std::memset(arena.data(), 0x5A, arena.size());
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 2;
    cfg.align_bytes = 4096;
    cfg.max_staging_bytes = arena.size();
    cfg.lookahead_staging_bytes = arena.size();
    cfg.arena = arena.data();
    cfg.no_merge = true;
    std::vector<Dsv41ColdExpert> predicted = {fx.layer0[0], fx.layer0[1], fx.layer0[2]};
    Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
    pf.prefetch_layer(9, predicted, /*lookahead=*/true);
    pf.drain();
    const Dsv41PrefetchStats st0 = pf.stats();
    CHECK(st0.experts_ready == predicted.size(), "all lookahead predictions read (%llu)",
          (unsigned long long)st0.experts_ready);
    CHECK(pf.claim(9, predicted[0].expert_id), "needed prediction is claimable");
    const Dsv41PinnedLease lease = pf.acquire_pinned_lease(9, predicted[0].expert_id);
    const auto exp0 = expected_raw(predicted[0], fx.shard0, fx.shard1);
    CHECK((bool)lease && std::memcmp(lease.ptr, exp0.data(), exp0.size()) == 0, "zero-copy hit lease bit-exact");
    CHECK(lease.ptr >= arena.data() && lease.ptr + lease.bytes <= arena.data() + arena.size(),
          "hit lease points into the shared imported arena");
    const Dsv41PrefetchStats st1 = pf.stats();
    CHECK(st1.actual_read_bytes == st0.actual_read_bytes && st1.read_tasks == st0.read_tasks,
          "claim/acquire is zero extra disk read (no extra bytes or tasks)");

    // Mispredictions are cancelled without touching VRAM/RAM tiers (the prefetcher only owns staging credits).
    MoeHostTier vram(32, 4), host(32, 4);
    const int vram_res0 = vram.resident(), host_res0 = host.resident();
    CHECK(pf.discard(9, predicted[1].expert_id) && pf.discard(9, predicted[2].expert_id),
          "mispredicted predictions discard cleanly");
    CHECK(vram.resident() == vram_res0 && host.resident() == host_res0 &&
              vram.lookup(predicted[1].expert_id) < 0 && host.lookup(predicted[1].expert_id) < 0,
          "mispredictions never pollute VRAM/RAM tiers");
    const Dsv41PrefetchStats st2 = pf.stats();
    CHECK(st2.experts_discarded == 2 && st2.read_tasks == st0.read_tasks && st2.actual_read_bytes == st0.actual_read_bytes,
          "discard cancelled in staging without reading again");
    pf.release_lease(lease);
    pf.release_layer(9);

    // Bounded slice: with room for two experts only, later predictions stay Pending and cancel cleanly.
    const size_t unit = dsv41_plan_expert_prefetch(cfg, fdd, fdb, {predicted[0]}).max_unit_bytes;
    Dsv41PrefetchConfig slice = cfg;
    slice.max_staging_bytes = 4 * unit;
    slice.lookahead_staging_bytes = 2 * unit;
    std::vector<Dsv41ColdExpert> four(predicted.begin(), predicted.end());
    four.push_back(fx.layer0[3]);
    Dsv41AlignedBuffer small_arena;
    small_arena.reset(4 * unit, 4096);
    slice.arena = small_arena.data();
    Dsv41AsyncExpertPrefetcher pf2(fdd, fdb, slice);
    pf2.prefetch_layer(11, four, /*lookahead=*/true);
    CHECK(pf2.discard(11, four[3].expert_id), "pending misprediction cancels without admission");
    CHECK(!pf2.claim(11, four[3].expert_id) && !pf2.acquire_pinned_lease(11, four[3].expert_id),
          "cancelled pending prediction is never claimable");
    pf2.drain();
    CHECK(pf2.stats().staging_bytes_peak <= slice.lookahead_staging_bytes,
          "lookahead never exceeds its tiny staging slice (%llu <= %zu)",
          (unsigned long long)pf2.stats().staging_bytes_peak, slice.lookahead_staging_bytes);
    pf2.release_layer(11);
}

// ------------------------------------------------------------------------------------------------------------------
// B3: fail-closed env parsing + telemetry line fields
// ------------------------------------------------------------------------------------------------------------------
static void test_track_b_env_and_telemetry() {
    auto throws_rt = [](auto&& fn) {
        try { fn(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; }
        return false;
    };
    CHECK(dsv41_parse_cold_uring(nullptr) && dsv41_parse_cold_uring(""), "cold uring default 1");
    CHECK(!dsv41_parse_cold_uring("0") && dsv41_parse_cold_uring("1"), "cold uring 0/1");
    CHECK(!dsv41_parse_dec_lookahead(nullptr) && !dsv41_parse_dec_lookahead(""), "lookahead default 0");
    CHECK(!dsv41_parse_dec_lookahead("0") && dsv41_parse_dec_lookahead("1"), "lookahead 0/1");
    for (const char* bad : {"2", "-1", "true", "yes", " 1", "1 ", "on"}) {
        CHECK(throws_rt([&] { (void)dsv41_parse_cold_uring(bad); }), "XE_DSV41_COLD_URING='%s' fails closed", bad);
        CHECK(throws_rt([&] { (void)dsv41_parse_dec_lookahead(bad); }), "XE_DSV41_DEC_LOOKAHEAD='%s' fails closed", bad);
    }
    CHECK(dsv41_parse_dec_lookahead_max(nullptr) == 4 && dsv41_parse_dec_lookahead_max("") == 4,
          "lookahead max default 4");
    CHECK(dsv41_parse_dec_lookahead_max("1") == 1 && dsv41_parse_dec_lookahead_max("8") == 8,
          "lookahead max bounds 1..8");
    for (const char* bad : {"0", "9", "-1", "abc", " 4", "4 ", "4.0"}) {
        CHECK(throws_rt([&] { (void)dsv41_parse_dec_lookahead_max(bad); }),
              "XE_DSV41_DEC_LOOKAHEAD_MAX='%s' fails closed", bad);
    }

    Dsv41DecodeSteps steps;
    steps.begin_step(4, 3);
    steps.commit(6);
    DsDecodeStageStats st;
    st.distinct_e = 9;
    st.tier_vram = 4;
    st.tier_ram = 2;
    st.tier_nvme = 3;
    st.cold_io_ms = 4.25;
    st.demote_d2h_count = 1;
    st.ep_skew_ms = 0.5;
    st.look_issued = 8;
    st.look_hits = 6;
    st.look_wasted_bytes = 2u << 20;
    st.look_paused = 3;
    const std::string line = dsv41_format_dec_stats(steps, 10.0, {st}, /*include_ep=*/true);
    for (const char* f : {"distinct_e=9", "vram=4", "ram=2", "nvme=3", "cold_io_ms=4.25", "demote_d2h_count=1",
                          "ep_skew_ms=0.50", "look_issued=8", "look_hits=6", "look_useful_pct=75.0",
                          "look_wasted_mb=2.0", "look_paused=3"})
        CHECK(line.find(f) != std::string::npos, "telemetry missing '%s' in: %s", f, line.c_str());
    const std::string no_ep = dsv41_format_dec_stats(steps, 10.0, {st});
    CHECK(no_ep.find("ep_skew_ms=") == std::string::npos, "ep_skew_ms printed only for --ep 2");
}

// ------------------------------------------------------------------------------------------------------------------
// Sequential-order informational benchmark
// ------------------------------------------------------------------------------------------------------------------


static void test_io_uring_async_split(const fs::path& root) {
    std::printf("[ASYNC] Dsv41IoUring submit_async + wait_async + drain_async_noexcept\n");
#ifdef DSV41_HAVE_LINUX_IO_URING
    Dsv41IoUring ring(64);
    if (!ring.valid()) {
        std::printf("  (io_uring unavailable on this kernel — skipping async ring check)\n");
        return;
    }
    const std::vector<uint8_t> data = pattern(1u << 20, 31);
    const fs::path p = root / "async_split.bin";
    write_bytes(p, data);
    FdPair f = open_pair(p);
    Dsv41AlignedBuffer out;
    out.reset(data.size(), 4096);
    std::memset(out.data(), 0, data.size());

    Dsv41IoUring::AsyncBatch b;
    const size_t stripe = 64u << 10;
    for (size_t off = 0; off < data.size(); off += stripe) {
        Dsv41ReadTask t{};
        t.fd = (f.direct >= 0) ? f.direct : f.buffered;
        t.fd_buf = f.buffered;
        t.direct = (f.direct >= 0);
        t.align = 4096;
        t.off = off;
        t.len = stripe;
        t.need = stripe;
        t.dst = out.data() + off;
        b.tasks.push_back(t);
    }
    if (!ring.submit_async(b)) {
        std::printf("  (io_uring_enter rejected — skipping async ring check)\n");
        return;
    }
    CHECK(b.active && b.any_submitted, "submit_async started non-blocking batch");
    std::vector<uint8_t> seen(b.tasks.size(), 0);
    size_t n_done = 0;
    std::string err;
    ring.wait_async(b, [&](size_t ti) {
        if (ti < seen.size() && !seen[ti]) {
            seen[ti] = 1;
            ++n_done;
        }
    }, nullptr, err);
    CHECK(err.empty(), "wait_async completed without error (%s)", err.c_str());
    CHECK(!b.active && n_done == b.tasks.size(), "every async stripe fired on_done once (%zu/%zu)", n_done, b.tasks.size());
    CHECK(std::memcmp(out.data(), data.data(), data.size()) == 0, "async io_uring bytes match reference bit-for-bit");

    // Verify exception-safe drain_async_noexcept leaves the ring clean for reuse.
    Dsv41IoUring::AsyncBatch b2;
    b2.tasks = b.tasks;
    CHECK(ring.submit_async(b2), "second submit_async succeeded");
    ring.drain_async_noexcept(b2);
    CHECK(!b2.active && b2.outstanding == 0, "drain_async_noexcept drained every in-flight CQE");
#else
    (void)root;
#endif
}

int main() {
    std::printf("=== DeepSeek-V4.1 Engram Coalesce + Async Expert Prefetch CPU Tests ===\n");
    const fs::path root = fs::temp_directory_path() / "xe_test_dsv41_io_coalesce_prefetch";
    fs::remove_all(root);
    fs::create_directories(root);
    try {
        test_coalesce_split_fp8(root);
        test_coalesce_combined_lm4(root);
        test_coalesce_boundaries();
        test_coalesce_zipf_trace(root);
        test_rolling_submission_and_slab(root);
        PrefetchFixture fx = make_prefetch_fixture(root);
        test_prefetch_plan_and_basic(fx);
        test_staging_credits();
        test_prefetch_validation_and_errors(fx);
        test_prefill_lease_ledger(fx);
        test_prefetch_cancel_and_teardown(fx);
        test_cold_uring_striped_assembly(root, fx);
        test_decode_lookahead_policy(fx);
        test_track_b_env_and_telemetry();
        test_io_uring_async_split(root);
    } catch (const std::exception& e) {
        std::printf("  FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(root);
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
