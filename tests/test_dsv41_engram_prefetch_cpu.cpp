// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 Engram background row prefetch (DsEngramPrefetch):
//  E1  byte-exact staging of both Engram layers across token tiles (FP8 payload 256 and LM4 payload 128, mixed in
//      one store), with duplicate rows, a padded tail tile, and more distinct rows than the row cache holds
//  E2  wait_rows publishes progress per tile; done_rows is monotone; requesting an unknown layer or a row range
//      beyond the call fails closed
//  E3  a worker error (hashed row out of range) is rethrown by wait_rows on the layer that hit it
//  E4  constructor validation fails closed (null rows, bad geometry, null staging, unknown layer)
//  E5  destroying a prefetch while the worker is still fetching joins cleanly and promptly
//  E6  O_DIRECT row geometry: the 512 B / 4 KiB aligned span of every row shape, the 4x-8x read-volume cut, the
//      per-file alignment probe (512 B when accepted, 4096 fallback), byte-exact rows with 512 B and 4 KiB units,
//      and fail-closed rejection of an unsupported direct_align
//  E7  full-prompt prefill coalescing (one fetch per Engram layer) and the 16-row decoder threshold (24-row S=1 fetch
//      goes through the coalescer/io_uring instead of blocking per-row pread)

#include "../src/deepseek_v41_engram.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static void write_safetensors(const fs::path& path, const std::vector<std::string>& names,
                              const std::vector<std::string>& dtypes, const std::vector<std::vector<int64_t>>& shapes,
                              const std::vector<std::vector<uint8_t>>& data) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + names[i] + "\":{\"dtype\":\"" + dtypes[i] + "\",\"shape\":[";
        for (size_t d = 0; d < shapes[i].size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(shapes[i][d]);
        }
        const uint64_t end = off + data[i].size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() + 8) % 8 != 0) hdr.push_back(' ');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write " + path.string());
    const uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), (std::streamsize)hdr.size());
    for (const auto& d : data)
        if (!d.empty()) ofs.write(reinterpret_cast<const char*>(d.data()), (std::streamsize)d.size());
    ofs.close();
    if (!ofs) throw std::runtime_error("short write " + path.string());
}

// Deterministic table contents so the expected staged bytes can be computed independently of the store.
struct Tables {
    int rows1 = 900, rows14 = 500;          // engram layer 0 (model layer 1, FP8) / engram layer 1 (model layer 14, LM4)
    int n_tokens = 200, n_layers = 2, cols = 6;
    std::vector<uint8_t> fp8_w, fp8_s;      // [rows1, 256] / [rows1, 8]
    std::vector<uint8_t> lm4_w, lm4_s;      // [rows14, 128] / [rows14, 8]
    std::vector<int64_t> erows;             // [n_tokens, n_layers, cols]
    fs::path dir;

    explicit Tables(const fs::path& root) : dir(root) {
        auto fill = [](std::vector<uint8_t>& v, size_t n, uint32_t seed, uint32_t width) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)(((i * 37u + seed) ^ ((i / (size_t)width) * 11u)) & 0xFFu);
        };
        fill(fp8_w, (size_t)rows1 * 256, 0x51u, 256);
        fill(fp8_s, (size_t)rows1 * 8, 0x93u, 8);
        fill(lm4_w, (size_t)rows14 * 128, 0x27u, 128);
        fill(lm4_s, (size_t)rows14 * 8, 0xA5u, 8);
        std::mt19937 rng(20261114u);
        erows.resize((size_t)n_tokens * n_layers * cols);
        for (int t = 0; t < n_tokens; ++t)
            for (int l = 0; l < n_layers; ++l)
                for (int c = 0; c < cols; ++c) {
                    const int lim = l == 0 ? rows1 : rows14;
                    erows[((size_t)t * n_layers + l) * cols + c] = (int64_t)(rng() % (unsigned)lim);
                }
    }

    fs::path write() const {
        fs::create_directories(dir);
        write_safetensors(dir / "engram_fp8.safetensors",
                          {"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"},
                          {"F8_E4M3", "F8_E8M0"}, {{rows1, 256}, {rows1, 8}}, {fp8_w, fp8_s});
        // LM4 file for model layer 14
        DsEngramLm4Header h{};
        std::memcpy(h.magic, "XEDSLM4\0", 8);
        h.version = 1;
        h.format = 1;
        h.num_rows = (uint64_t)rows14;
        h.row_dim = 256;
        h.row_bytes = 136;
        h.block_size = 32;
        h.layer_id = 14;
        for (int i = 0; i < 16; ++i) h.centroids[i] = -1.5f + 0.2f * (float)i;
        h.nibble_order = 0;
        h.data_offset = sizeof(DsEngramLm4Header);
        const fs::path lm4 = dir / ds_engram_lm4_filename(14);
        std::ofstream ofs(lm4, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("cannot write " + lm4.string());
        ofs.write(reinterpret_cast<const char*>(&h), (std::streamsize)sizeof(h));
        std::vector<uint8_t> rowbuf((size_t)rows14 * 136);
        for (int r = 0; r < rows14; ++r) {
            std::memcpy(rowbuf.data() + (size_t)r * 136, lm4_w.data() + (size_t)r * 128, 128);
            std::memcpy(rowbuf.data() + (size_t)r * 136 + 128, lm4_s.data() + (size_t)r * 8, 8);
        }
        ofs.write(reinterpret_cast<const char*>(rowbuf.data()), (std::streamsize)rowbuf.size());
        ofs.close();
        if (!ofs) throw std::runtime_error("short write " + lm4.string());
        return dir;
    }

    // Expected staged bytes for engram layer li (0 = FP8 layer 1, 1 = LM4 layer 14) in row-list order.
    void expected(int li, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales) const {
        const int pb = li == 0 ? 256 : 128;
        const size_t nrows = (size_t)n_tokens * (size_t)cols;
        codes.resize(nrows * (size_t)pb);
        scales.resize(nrows * (size_t)DsEngramStore::kScaleBytes);
        for (int j = 0; j < (int)nrows; ++j) {
            const int t = j / cols, c = j % cols;
            const int64_t r = erows[((size_t)t * n_layers + li) * cols + c];
            if (li == 0) {
                std::memcpy(codes.data() + (size_t)j * pb, fp8_w.data() + (size_t)r * pb, (size_t)pb);
                std::memcpy(scales.data() + (size_t)j * 8, fp8_s.data() + (size_t)r * 8, 8);
            } else {
                std::memcpy(codes.data() + (size_t)j * pb, lm4_w.data() + (size_t)r * pb, (size_t)pb);
                std::memcpy(scales.data() + (size_t)j * 8, lm4_s.data() + (size_t)r * 8, 8);
            }
        }
    }
};

static std::unique_ptr<DsEngramStore> make_store_align(SafetensorsStore& st, const Tables& tb, size_t direct_align) {
    st.open_file((tb.dir / "engram_fp8.safetensors").string());
    return std::make_unique<DsEngramStore>(std::vector<const SafetensorsStore*>{&st}, std::vector<std::string>{tb.dir.string()},
                                           std::vector<int>{1, 14}, std::vector<int64_t>{tb.rows1, tb.rows14},
                                           DsEngramFormat::Auto, /*cache_rows=*/1024, /*threads=*/2, direct_align);
}

static std::unique_ptr<DsEngramStore> make_store(SafetensorsStore& st, const Tables& tb) {
    return make_store_align(st, tb, /*direct_align=*/0);
}

// True when a 512 B O_DIRECT read at offset 0 succeeds in dir (the probe the store uses).
static bool direct_512_supported(const fs::path& dir) {
    const fs::path p = dir / "odirect_probe.bin";
    {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        std::vector<char> data(4096, 0x5A);
        ofs.write(data.data(), (std::streamsize)data.size());
    }
    const int fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        fs::remove(p);
        return false;
    }
    void* buf = nullptr;
    bool ok = false;
    if (posix_memalign(&buf, 4096, 512) == 0) {
        const ssize_t n = ::pread(fd, buf, 512, 0);
        ok = n == 512;
        std::free(buf);
    }
    ::close(fd);
    fs::remove(p);
    return ok;
}

static void test_direct_span_geometry() {
    for (const size_t align : {(size_t)512, (size_t)4096}) {
        for (const size_t need : {(size_t)1, (size_t)8, (size_t)136, (size_t)256, (size_t)264}) {
            for (uint64_t off = 0; off < 10000; off += 97) {
                const auto sp = xe2::ds_engram_direct_span(off, need, align);
                CHECK(sp.off % align == 0, "align %zu: off %llu is not aligned", align, (unsigned long long)sp.off);
                CHECK(sp.off + sp.skew == off, "align %zu: off %llu + skew %zu != %llu", align, (unsigned long long)sp.off, sp.skew, (unsigned long long)off);
                CHECK(sp.skew < align, "align %zu: skew %zu >= align", align, sp.skew);
                CHECK(sp.len % align == 0, "align %zu: len %zu is not aligned", align, sp.len);
                CHECK(sp.skew + need <= sp.len && sp.len < sp.skew + need + align,
                      "align %zu: len %zu does not cover %zu bytes tightly", align, sp.len, sp.skew + need);
            }
        }
    }
    // Read volume over a tensor of rows at the real strides (weight 256 B, scale 8 B, LM4 row 136 B), starting at an
    // 8-byte-aligned safetensors data offset.
    auto total = [](uint64_t base, uint64_t stride, size_t need, int rows, size_t align) {
        size_t bytes = 0;
        for (int r = 0; r < rows; ++r) bytes += xe2::ds_engram_direct_span(base + (uint64_t)r * stride, need, align).len;
        return bytes;
    };
    const int rows = 4096;
    const size_t w512 = total(8, 256, 256, rows, 512), w4k = total(8, 256, 256, rows, 4096);
    const size_t s512 = total(1048584, 8, 8, rows, 512), s4k = total(1048584, 8, 8, rows, 4096);
    const size_t l512 = total(4096, 136, 136, rows, 512), l4k = total(4096, 136, 136, rows, 4096);
    const double fp8_ratio = (double)(w4k + s4k) / (double)(w512 + s512);
    const double lm4_ratio = (double)l4k / (double)l512;
    CHECK(fp8_ratio >= 4.0, "FP8 row + scale volume ratio %.2fx is below 4x", fp8_ratio);
    CHECK(fp8_ratio <= 8.0, "FP8 row + scale volume ratio %.2fx is above the expected 8x", fp8_ratio);
    CHECK(lm4_ratio >= 4.0, "LM4 row volume ratio %.2fx is below 4x", lm4_ratio);
    CHECK(lm4_ratio <= 8.0, "LM4 row volume ratio %.2fx is above the expected 8x", lm4_ratio);
}

static void test_direct_alignment_and_bytes(const Tables& tb) {
    test_direct_span_geometry();
    const bool can512 = direct_512_supported(tb.dir);
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const size_t want = can512 ? 512 : 4096;
    for (const int li : {0, 1}) {
        const auto& t = store->table(li);
        CHECK(t.align_w == want, "layer %d: probed align_w %zu, expected %zu (512 B supported: %s)", li, t.align_w, want,
              can512 ? "yes" : "no");
        if (li == 0) CHECK(t.align_s == want, "layer %d: probed align_s %zu, expected %zu", li, t.align_s, want);
    }
    // Forced 512 B and 4 KiB reads must both return the exact table rows, bit for bit.
    const int nt = 50, n = nt * tb.cols;
    std::vector<int64_t> r0((size_t)n), r1((size_t)n);
    for (int t = 0; t < nt; ++t)
        for (int c = 0; c < tb.cols; ++c) {
            r0[(size_t)t * tb.cols + c] = tb.erows[((size_t)t * tb.n_layers + 0) * tb.cols + c];
            r1[(size_t)t * tb.cols + c] = tb.erows[((size_t)t * tb.n_layers + 1) * tb.cols + c];
        }
    for (const size_t align : {(size_t)512, (size_t)4096}) {
        SafetensorsStore sa;
        auto s = make_store_align(sa, tb, align);
        std::vector<uint8_t> c0((size_t)n * 256), sc0((size_t)n * 8);
        std::vector<uint8_t> c1((size_t)n * 128), sc1((size_t)n * 8);
        s->fetch(0, r0.data(), (size_t)n, c0.data(), sc0.data());
        s->fetch(1, r1.data(), (size_t)n, c1.data(), sc1.data());
        size_t bad = 0;
        for (int i = 0; i < n; ++i) {
            bad += std::memcmp(c0.data() + (size_t)i * 256, tb.fp8_w.data() + (size_t)r0[(size_t)i] * 256, 256) != 0;
            bad += std::memcmp(sc0.data() + (size_t)i * 8, tb.fp8_s.data() + (size_t)r0[(size_t)i] * 8, 8) != 0;
            bad += std::memcmp(c1.data() + (size_t)i * 128, tb.lm4_w.data() + (size_t)r1[(size_t)i] * 128, 128) != 0;
            bad += std::memcmp(sc1.data() + (size_t)i * 8, tb.lm4_s.data() + (size_t)r1[(size_t)i] * 8, 8) != 0;
        }
        CHECK(bad == 0, "forced %zu B O_DIRECT: %zu fetched rows differ from the table", align, bad);
        // Coalesced I/O totals (XE_DSV41_ENGRAM_STATS): each layer fetched its misses in one coalesced call.
        const DsEngramIoTotals t0 = s->take_io_totals(0), t1 = s->take_io_totals(1);
        CHECK(t0.fetches == 1 && t1.fetches == 1, "one coalesced fetch per layer (%llu / %llu)",
              (unsigned long long)t0.fetches, (unsigned long long)t1.fetches);
        CHECK(t0.raw_rows + t1.raw_rows == s->misses() && t0.unique_rows == t0.raw_rows && t1.unique_rows == t1.raw_rows,
              "the coalesced rows are the distinct misses");
        CHECK(t0.useful_bytes == t0.unique_rows * (256 + 8) && t1.useful_bytes == t1.unique_rows * (128 + 8), "useful bytes");
        CHECK(t0.submitted_bytes >= t0.useful_bytes && t0.submitted_bytes % align == 0 &&
                  t1.submitted_bytes >= t1.useful_bytes && t1.submitted_bytes % align == 0,
              "submitted bytes are whole %zu B units covering the rows", align);
        CHECK(t0.merged_reads >= 2 && t1.merged_reads >= 1, "FP8 reads payload and scale extents, LM4 one stream");
        CHECK(t0.fetch_ms >= t0.read_ms && t0.read_ms > 0.0, "elapsed times");
        CHECK(s->take_io_totals(0).fetches == 0 && s->take_io_totals(1).raw_rows == 0, "take_io_totals resets");
        CHECK(!s->io_stats(), "XE_DSV41_ENGRAM_STATS is off by default");
    }
    {
        ::setenv("XE_DSV41_ENGRAM_STATS", "1", 1);
        SafetensorsStore so;
        CHECK(make_store(so, tb)->io_stats(), "XE_DSV41_ENGRAM_STATS=1 turns the I/O line on");
        ::setenv("XE_DSV41_ENGRAM_STATS", "yes", 1);
        SafetensorsStore sy;
        bool bad_flag = false;
        try { auto s = make_store(sy, tb); } catch (const std::runtime_error&) { bad_flag = true; }
        CHECK(bad_flag, "XE_DSV41_ENGRAM_STATS outside {0, 1} must fail closed");
        ::unsetenv("XE_DSV41_ENGRAM_STATS");
    }
    // Unsupported forced units fail closed at construction.
    SafetensorsStore sb;
    bool threw = false;
    try { auto s = make_store_align(sb, tb, 1234); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "direct_align outside {0, 512, 4096} must fail closed");
}

static void test_staging_byte_exact(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256, 0xEE), s0((size_t)nrows * 8, 0xEE);
    std::vector<uint8_t> c1((size_t)nrows * 128, 0xEE), s1((size_t)nrows * 8, 0xEE);
    std::vector<uint8_t> xc0, xs0, xc1, xs1;
    tb.expected(0, xc0, xs0);
    tb.expected(1, xc1, xs1);
    {
        std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
        DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
        CHECK(pf.row_count() == (size_t)nrows, "row_count %zu", pf.row_count());
        const int tile = 7;
        for (int s0t = 0; s0t < tb.n_tokens; s0t += tile) {
            const int ss = std::min(tile, tb.n_tokens - s0t);
            const size_t row0 = (size_t)s0t * tb.cols, row_end = row0 + (size_t)ss * tb.cols;
            pf.wait_rows(0, row_end);
            CHECK(pf.done_rows(0) >= row_end, "layer 0 published %zu rows, needed %zu", pf.done_rows(0), row_end);
            CHECK(std::memcmp(c0.data() + row0 * 256, xc0.data() + row0 * 256, (row_end - row0) * 256) == 0,
                  "layer 0 codes mismatch at tile %d", s0t);
            CHECK(std::memcmp(s0.data() + row0 * 8, xs0.data() + row0 * 8, (row_end - row0) * 8) == 0,
                  "layer 0 scales mismatch at tile %d", s0t);
        }
        for (int s0t = 0; s0t < tb.n_tokens; s0t += tile) {
            const int ss = std::min(tile, tb.n_tokens - s0t);
            const size_t row0 = (size_t)s0t * tb.cols, row_end = row0 + (size_t)ss * tb.cols;
            pf.wait_rows(1, row_end);
            CHECK(std::memcmp(c1.data() + row0 * 128, xc1.data() + row0 * 128, (row_end - row0) * 128) == 0,
                  "layer 1 codes mismatch at tile %d", s0t);
            CHECK(std::memcmp(s1.data() + row0 * 8, xs1.data() + row0 * 8, (row_end - row0) * 8) == 0,
                  "layer 1 scales mismatch at tile %d", s0t);
        }
        // The whole staging buffer must match end to end, including the padded tail tile (200 = 28 * 7 + 4).
        CHECK(pf.done_rows(0) == (size_t)nrows && pf.done_rows(1) == (size_t)nrows, "prefetch did not complete");
        CHECK(c0 == xc0 && s0 == xs0, "layer 0 staging differs from the table rows");
        CHECK(c1 == xc1 && s1 == xs1, "layer 1 staging differs from the table rows");
        CHECK(pf.done_rows(7) == 0, "unknown layer must report 0 rows");
    }
}

static void test_wait_rows_contract(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
    DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
    pf.wait_rows(0, (size_t)tb.cols);   // first token of layer 0
    CHECK(pf.done_rows(0) >= (size_t)tb.cols, "first tile must publish at least one token of rows");
    pf.wait_rows(0, 0);                 // trivially satisfied
    bool threw = false;
    try { pf.wait_rows(1, (size_t)nrows + 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "wait_rows beyond the call's rows must fail closed");
    threw = false;
    try { pf.wait_rows(3, 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "wait_rows for a layer that was not requested must fail closed");
    pf.wait_rows(1, (size_t)nrows);
    CHECK(pf.done_rows(1) == (size_t)nrows, "layer 1 must complete");
}

static void test_worker_error_propagates(const Tables& tb) {
    // Out-of-range hashed row on engram layer 1 only: layer 0 must still complete, layer 1 must rethrow.
    Tables bad = tb;
    bad.erows[((size_t)5 * bad.n_layers + 1) * bad.cols + 2] = bad.rows14;   // == table rows -> out of range
    SafetensorsStore st;
    auto store = make_store(st, bad);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
    DsEngramPrefetch pf(*store, layers, bad.erows.data(), bad.n_tokens, bad.n_layers, bad.cols, /*tile=*/7);
    pf.wait_rows(0, (size_t)nrows);
    CHECK(pf.done_rows(0) == (size_t)nrows, "layer 0 must finish before layer 1 fails");
    bool threw = false;
    std::string msg;
    try { pf.wait_rows(1, (size_t)nrows); } catch (const std::exception& e) { threw = true; msg = e.what(); }
    CHECK(threw && msg.find("out of range") != std::string::npos, "layer 1 error must propagate (got \"%s\")", msg.c_str());
}

static void test_ctor_validation(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    std::vector<uint8_t> c((size_t)tb.n_tokens * tb.cols * 256), s((size_t)tb.n_tokens * tb.cols * 8);
    auto throws = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        return false;
    };
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, nullptr, tb.n_tokens, tb.n_layers, tb.cols); }),
          "null rows must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), -1, tb.n_layers, tb.cols); }),
          "negative token count must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, 0); }),
          "zero columns must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, 0); }),
          "zero tile must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "empty layer list must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{2, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "layer index >= n_layers must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{-1, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "negative layer index must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, nullptr, s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "null codes staging must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), nullptr}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "null scales staging must fail closed");
}

static void test_early_destroy_joins(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) {
        std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
        DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
        if (i % 2) pf.wait_rows(0, 7);
        // destroyed while the worker may still be fetching the remaining tiles
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 10000.0, "early destroy must stop the worker promptly (%.1f ms for 20 prefetches)", ms);
}

static void test_full_prompt_and_decode_coalesce(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    std::vector<uint8_t> xc0, xs0, xc1, xs1;
    tb.expected(0, xc0, xs0);
    tb.expected(1, xc1, xs1);
    {
        // Prefill full-prompt coalescing: tile == n_tokens means one fetch/plan per layer, not one per token tile.
        std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
        DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/tb.n_tokens);
        pf.wait_rows(0, (size_t)nrows);
        const DsEngramIoTotals io0 = store->take_io_totals(0);
        CHECK(io0.fetches == 1, "full-prompt layer 0 must coalesce into one fetch (got %llu)",
              (unsigned long long)io0.fetches);
        CHECK(io0.raw_rows > 0 && io0.raw_rows <= (uint64_t)nrows && io0.unique_rows == io0.raw_rows,
              "full-prompt layer 0 raw rows %llu unique %llu", (unsigned long long)io0.raw_rows,
              (unsigned long long)io0.unique_rows);
        pf.wait_rows(1, (size_t)nrows);
        const DsEngramIoTotals io1 = store->take_io_totals(1);
        CHECK(io1.fetches == 1, "full-prompt layer 1 must coalesce into one fetch (got %llu)",
              (unsigned long long)io1.fetches);
        CHECK(c0 == xc0 && s0 == xs0 && c1 == xc1 && s1 == xs1, "full-prompt coalesced staging bit-exact");
    }
    {
        // S=1 decode has cols=6 here; a 24-row fetch is the released model's one-token Engram shape and must take the
        // coalescer (io_uring when available) rather than blocking per-row pread.
        SafetensorsStore st2;
        auto store2 = make_store(st2, tb);
        std::vector<int64_t> rows24;
        for (int t = 0; t < 2; ++t)
            for (int l = 0; l < tb.n_layers; ++l)
                for (int c = 0; c < tb.cols; ++c)
                    rows24.push_back(tb.erows[((size_t)t * tb.n_layers + l) * tb.cols + c]);
        std::vector<uint8_t> cc((size_t)rows24.size() * 256), sc((size_t)rows24.size() * 8);
        store2->fetch(0, rows24.data(), rows24.size(), cc.data(), sc.data(), /*n_tokens_hint=*/1);
        const DsEngramIoTotals io = store2->take_io_totals(0);
        CHECK(io.fetches == 1, "24-row decode fetch must use the coalescer (fetches %llu)",
              (unsigned long long)io.fetches);
        CHECK(io.raw_rows > 0 && io.raw_rows <= 24 && io.unique_rows == io.raw_rows,
              "24-row decode coalescer rows %llu unique %llu", (unsigned long long)io.raw_rows,
              (unsigned long long)io.unique_rows);
        CHECK(!io.io_uring || io.fetches == 1, "io_uring flag is reported when active");
    }
}

static void test_full_cache_eviction_linear(const Tables& tb) {
    // Issue #491: DsEngramStore clamps cache_rows to >= 1024, so build a 2500-row FP8 table (~660 KiB)
    // to exercise full-cache eviction across two disjoint 1024-row fetches and verify O(cap_) scan work
    // (<= 64 steps/miss, vs >1,000,000 quadratic steps before the fix).
    const int64_t R = 2500;
    const size_t cap = 1024;
    std::vector<uint8_t> w((size_t)R * 256), s((size_t)R * 8);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)(((i * 41u + 0x17u) ^ ((i / 256u) * 13u)) & 0xFFu);
    for (size_t i = 0; i < s.size(); ++i) s[i] = (uint8_t)(((i * 29u + 0x63u) ^ ((i / 8u) * 7u)) & 0xFFu);
    const fs::path ev_dir = tb.dir / "eviction_e8";
    fs::create_directories(ev_dir);
    const fs::path sf = ev_dir / "engram_evict.safetensors";
    write_safetensors(sf, {"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"},
                      {"F8_E4M3", "F8_E8M0"}, {{R, 256}, {R, 8}}, {w, s});

    SafetensorsStore st;
    st.open_file(sf.string());
    DsEngramStore store({&st}, {ev_dir.string()}, {1}, {R}, DsEngramFormat::Auto, cap, /*threads=*/2, 0);

    std::vector<int64_t> batch_a(cap), batch_b(cap);
    for (size_t i = 0; i < cap; ++i) {
        batch_a[i] = (int64_t)i;
        batch_b[i] = (int64_t)(cap + i);
    }
    std::vector<uint8_t> codes(cap * 256), scales(cap * 8);

    auto verify_batch = [&](const std::vector<int64_t>& ids, const char* label) {
        size_t bad = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const size_t r = (size_t)ids[i];
            bad += std::memcmp(codes.data() + i * 256, w.data() + r * 256, 256) != 0;
            bad += std::memcmp(scales.data() + i * 8, s.data() + r * 8, 8) != 0;
        }
        CHECK(bad == 0, "%s: %zu rows differ from table", label, bad);
    };

    // Call 1 fills all 1024 slots with zero evictions.
    store.fetch(0, batch_a.data(), cap, codes.data(), scales.data(), /*n_tokens_hint=*/42);
    verify_batch(batch_a, "E8 fill");
    CHECK(store.eviction_steps() == 0, "fill must perform 0 eviction scans (got %llu)",
          (unsigned long long)store.eviction_steps());

    // Call 2 evicts all 1024 slots in one fetch(): advancing hand_ keeps scan steps strictly <= cap * 64.
    store.fetch(0, batch_b.data(), cap, codes.data(), scales.data(), /*n_tokens_hint=*/42);
    verify_batch(batch_b, "E8 full-cache replacement");
    const uint64_t steps_replace = store.eviction_steps();
    CHECK(steps_replace >= (uint64_t)cap && steps_replace <= (uint64_t)cap * 64ull,
          "full-cache replacement scan steps %llu outside linear range [%llu, %llu]",
          (unsigned long long)steps_replace, (unsigned long long)cap, (unsigned long long)((uint64_t)cap * 64ull));

    // Call 3 interleaves 512 hits from batch_b (stamped clock_) with 512 new misses (256 from batch_a + 256 fresh
    // [2048..2303]) so hand_ must advance past contiguous current-call runs without degenerating.
    std::vector<int64_t> mixed(cap);
    for (size_t i = 0; i < 512; ++i) mixed[i] = batch_b[i];
    for (size_t i = 0; i < 256; ++i) mixed[512 + i] = batch_a[i];
    for (size_t i = 0; i < 256; ++i) mixed[768 + i] = (int64_t)(2048 + i);
    const uint64_t steps_before_mixed = store.eviction_steps();
    store.fetch(0, mixed.data(), cap, codes.data(), scales.data(), /*n_tokens_hint=*/42);
    verify_batch(mixed, "E8 mixed hit+miss");
    const uint64_t steps_mixed = store.eviction_steps() - steps_before_mixed;
    CHECK(steps_mixed >= 512ull && steps_mixed <= 512ull * 64ull + (uint64_t)cap * 2ull,
          "mixed hit+miss scan steps %llu outside linear range", (unsigned long long)steps_mixed);

    // Fail-closed guard: when coalescing is disabled (no cap_ auto-grow) and distinct rows exceed cap_,
    // take_slot() must still throw instead of overwriting a slot needed by the current call.
    ::setenv("XE_DSV41_ENGRAM_COALESCE", "0", 1);
    bool threw_cap = false;
    std::string cap_msg;
    try {
        SafetensorsStore st_small;
        st_small.open_file(sf.string());
        DsEngramStore fixed({&st_small}, {ev_dir.string()}, {1}, {R}, DsEngramFormat::Auto, cap, /*threads=*/1, 0);
        std::vector<int64_t> rows_over(cap + 1);
        for (size_t i = 0; i < cap + 1; ++i) rows_over[i] = (int64_t)i;
        std::vector<uint8_t> c_over((cap + 1) * 256), s_over((cap + 1) * 8);
        fixed.fetch(0, rows_over.data(), rows_over.size(), c_over.data(), s_over.data(), /*n_tokens_hint=*/1);
    } catch (const std::runtime_error& e) {
        threw_cap = true;
        cap_msg = e.what();
    }
    ::unsetenv("XE_DSV41_ENGRAM_COALESCE");
    CHECK(threw_cap && cap_msg.find("smaller than one forward call") != std::string::npos,
          "oversized single-call fetch must fail closed (got \"%s\")", cap_msg.c_str());
}

int main() {
    std::printf("=== DeepSeek-V4.1 Engram Prefetch CPU Tests ===\n");
    const fs::path root = fs::temp_directory_path() / "xe_test_dsv41_engram_prefetch";
    fs::remove_all(root);
    try {
        Tables tb(root);
        tb.write();
        test_staging_byte_exact(tb);
        test_wait_rows_contract(tb);
        test_worker_error_propagates(tb);
        test_ctor_validation(tb);
        test_early_destroy_joins(tb);
        test_direct_alignment_and_bytes(tb);
        test_full_prompt_and_decode_coalesce(tb);
        test_full_cache_eviction_linear(tb);
    } catch (const std::exception& e) {
        std::printf("  FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(root);
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
