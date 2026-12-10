// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact INT8_ROW128 PLE decode (AVX-512 / AVX2 / scalar) and gather_multi_positions.
// No GPU. Compile and run three ways:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Isrc -march=native        tests/test_ple_simd_cpu.cpp -o /tmp/test_ple_simd_native -lpthread
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Isrc -mavx2 -mno-avx512f  tests/test_ple_simd_cpu.cpp -o /tmp/test_ple_simd_avx2   -lpthread
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Isrc -mno-avx2            tests/test_ple_simd_cpu.cpp -o /tmp/test_ple_simd_scalar -lpthread
// AVX-512 on a CPU without it: compile with -mavx512f (do not execute; it will SIGILL).
#include "../src/qwen4_ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static const char* active_isa() { return Qwen4NgramTable::active_int8_isa_name(); }
#define kIsa active_isa()

// Independent of Qwen4NgramTable::f32_to_bf16_rn so a shared bug cannot hide.
static uint16_t ref_rne(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

__attribute__((optimize("no-tree-vectorize")))
static void scalar_int8_row(const uint8_t* src, uint16_t* dst, int hd) {
    uint16_t sb;
    std::memcpy(&sb, src + hd, 2);
    const float sc = Qwen4NgramTable::bf16_to_f32(sb);
    const int8_t* q = reinterpret_cast<const int8_t*>(src);
    for (int i = 0; i < hd; ++i) dst[i] = ref_rne((float)q[i] * sc);
}

static uint64_t check_width(int hd) {
    Qwen4NgramTable t;
    t.format = Qwen4NgramFormat::INT8_ROW128;
    t.head_dim = (uint32_t)hd;
    std::vector<uint8_t> src(std::max<size_t>((size_t)hd + 2, 66), 0);
    std::vector<uint16_t> got((size_t)hd), exp((size_t)hd);
    uint64_t diffs = 0, elems = 0;
    int printed = 0;
    for (uint32_t s = 0; s < 65536u; ++s) {
        const uint16_t scale = (uint16_t)s;
        for (int covered = 0; covered < 256; covered += hd) {
            for (int i = 0; i < hd; ++i) src[(size_t)i] = (uint8_t)((covered + i) & 255);
            std::memcpy(src.data() + hd, &scale, 2);
            std::memset(got.data(), 0x5A, got.size() * sizeof(uint16_t));
            t.decode_raw_to_bf16(src.data(), got.data());
            scalar_int8_row(src.data(), exp.data(), hd);
            for (int i = 0; i < hd; ++i) {
                ++elems;
                if (got[(size_t)i] == exp[(size_t)i]) continue;
                if (printed < 8) {
                    const int q = (int)reinterpret_cast<const int8_t*>(src.data())[i];
                    std::fprintf(stderr,
                                 "DIFF isa=%s hd=%d scale=0x%04x q=%d idx=%d got=0x%04x exp=0x%04x\n",
                                 kIsa, hd, scale, q, i, got[(size_t)i], exp[(size_t)i]);
                    ++printed;
                }
                ++diffs;
            }
        }
    }
    std::printf("[PASS] int8 decode isa=%s hd=%d elems=%llu diffs=%llu\n",
                kIsa, hd, (unsigned long long)elems, (unsigned long long)diffs);
    CHECK(diffs == 0);
    return diffs;
}

// Locked products. scale 0x3F80 is 1.0; the integer formula is applied to the f32 product.
static void check_locked_products() {
    Qwen4NgramTable t;
    t.format = Qwen4NgramFormat::INT8_ROW128;
    t.head_dim = 16;
    uint8_t src[18];
    std::memset(src, 0, sizeof(src));
    const int8_t qs[8] = {0, 1, 2, -1, -128, 127, 3, -2};
    for (int i = 0; i < 8; ++i) src[i] = (uint8_t)qs[i];
    const uint16_t scale = 0x3F80;
    std::memcpy(src + 16, &scale, 2);
    uint16_t got[16];
    t.decode_raw_to_bf16(src, got);
    const uint16_t want[8] = {0x0000, 0x3F80, 0x4000, 0xBF80, 0xC300, 0x42FE, 0x4040, 0xC000};
    for (int i = 0; i < 8; ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "LOCKED q=%d got=0x%04x want=0x%04x\n", (int)qs[i], got[i], want[i]);
        }
        CHECK(got[i] == want[i]);
    }
    CHECK(Qwen4NgramTable::f32_to_bf16_rn(0.0f) == 0x0000);
    CHECK(Qwen4NgramTable::f32_to_bf16_rn(-0.0f) == 0x8000);
    CHECK(Qwen4NgramTable::f32_to_bf16_rn(1.0f) == ref_rne(1.0f));
}

static void write_table(const std::string& path, uint32_t fmt, uint32_t hd, uint32_t row_bytes, uint64_t num_rows, int version) {
    std::vector<uint8_t> file(Qwen4NgramTable::kDataOffset + (size_t)num_rows * row_bytes, 0);
    const int nh = 16;
    if (version == 1) {
        Qwen4NgramHeader hdr{};
        std::memcpy(hdr.magic, "XE4NGR1\0", 8);
        hdr.version = 1;
        hdr.format = fmt;
        hdr.num_rows = num_rows;
        hdr.head_dim = hd;
        hdr.row_bytes = row_bytes;
        hdr.eos_token_id = 248044;
        hdr.multipliers[0] = 1000003;
        hdr.multipliers[1] = 1000033;
        hdr.multipliers[2] = 1000037;
        for (int h = 0; h < nh; ++h) {
            hdr.vocab_sizes[h] = num_rows / (uint64_t)nh;
            hdr.offsets[h] = (uint64_t)h * (num_rows / (uint64_t)nh);
        }
        if (fmt == (uint32_t)Qwen4NgramFormat::LM4_GLOBAL_ROW128) {
            float c[16];
            for (int i = 0; i < 16; ++i) c[i] = -0.15f + 0.02f * (float)i;
            std::memcpy(hdr.reserved, c, sizeof(c));
        }
        std::memcpy(file.data(), &hdr, sizeof(hdr));
    } else {
        Qwen4NgramHeaderV2 hdr{};
        std::memcpy(hdr.magic, "XE4NGR1\0", 8);
        hdr.version = 2;
        hdr.format = fmt;
        hdr.num_rows = num_rows;
        hdr.head_dim = hd;
        hdr.row_bytes = row_bytes;
        hdr.eos_token_id = 248044;
        hdr.multipliers[0] = 1000003;
        hdr.multipliers[1] = 1000033;
        hdr.multipliers[2] = 1000037;
        hdr.num_heads = (uint32_t)nh;
        hdr.heads_per_ngram = 8;
        for (int h = 0; h < nh; ++h) {
            hdr.vocab_sizes[h] = num_rows / (uint64_t)nh;
            hdr.offsets[h] = (uint64_t)h * (num_rows / (uint64_t)nh);
        }
        std::memcpy(file.data(), &hdr, sizeof(hdr));
    }
    std::mt19937_64 rng(42 + fmt + hd);
    uint8_t* rows = file.data() + Qwen4NgramTable::kDataOffset;
    const size_t total = (size_t)num_rows * row_bytes;
    for (size_t i = 0; i + 8 <= total; i += 8) {
        uint64_t v = rng();
        std::memcpy(rows + i, &v, 8);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(file.data()), (std::streamsize)file.size());
    CHECK(ofs.good());
}

static uint64_t mismatch(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
    uint64_t d = 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++d;
    return d;
}

static void check_multi(const std::string& dir, const char* label, uint32_t fmt, uint32_t hd,
                        uint32_t row_bytes, int version, const char* residency) {
    constexpr uint64_t kRows = 65536;
    const std::string path = dir + "/ple_" + label + ".bin";
    write_table(path, fmt, hd, row_bytes, kRows, version);
    Qwen4NgramTable table;
    table.load(path, false, residency, 32);
    const int width = table.row_width();
    CHECK(width == 16 * (int)hd);

    std::mt19937 rng(1234 + fmt + hd);
    auto make_hist = [&](int n, uint32_t seed) {
        std::mt19937 r(seed);
        std::vector<int32_t> h(n);
        for (int i = 0; i < n; ++i) h[i] = (int32_t)(r() % 50000);
        return h;
    };

    const int Ms[] = {1, 2, 3, 8, 16, 17, 32, 65};
    for (int M : Ms) {
        std::vector<std::vector<int32_t>> hists((size_t)M);
        std::vector<const int32_t*> ptrs((size_t)M);
        std::vector<int> pos((size_t)M);
        for (int m = 0; m < M; ++m) {
            hists[(size_t)m] = make_hist(80, (uint32_t)(1000 * M + m + fmt));
            pos[(size_t)m] = (int)(rng() % 60) + 2;
            ptrs[(size_t)m] = hists[(size_t)m].data();
        }
        std::vector<uint16_t> multi((size_t)M * width, 0x1111);
        std::vector<uint16_t> seq((size_t)M * width, 0x2222);
        table.gather_multi_positions(ptrs.data(), pos.data(), M, multi.data());
        for (int m = 0; m < M; ++m) {
            table.gather_batch(ptrs[(size_t)m], pos[(size_t)m], 1, seq.data() + (size_t)m * width);
        }
        const uint64_t d = mismatch(multi, seq, (size_t)M * width);
        if (d) std::fprintf(stderr, "MULTI DIFF %s M=%d diffs=%llu\n", label, M, (unsigned long long)d);
        CHECK(d == 0);

        std::vector<uint16_t> again((size_t)M * width, 0);
        table.gather_multi_positions(ptrs.data(), pos.data(), M, again.data());
        CHECK(mismatch(multi, again, (size_t)M * width) == 0);
    }

    // One shared history, consecutive positions: multi == gather_batch(M) and == per-slot M=1.
    {
        auto hist = make_hist(256, 99);
        const int pos0 = 4;
        const int M = 24;
        std::vector<const int32_t*> ptrs((size_t)M, hist.data());
        std::vector<int> pos((size_t)M);
        for (int m = 0; m < M; ++m) pos[(size_t)m] = pos0 + m;
        std::vector<uint16_t> multi((size_t)M * width), batch((size_t)M * width), seq((size_t)M * width);
        table.gather_multi_positions(ptrs.data(), pos.data(), M, multi.data());
        table.gather_batch(hist.data(), pos0, M, batch.data());
        for (int m = 0; m < M; ++m) table.gather_batch(hist.data(), pos[(size_t)m], 1, seq.data() + (size_t)m * width);
        CHECK(mismatch(multi, batch, (size_t)M * width) == 0);
        CHECK(mismatch(multi, seq, (size_t)M * width) == 0);
    }

    // Monotonic per-slot writes, then one multi gather, matches gather-after-each-write.
    {
        const int M = 8;
        std::vector<std::vector<int32_t>> seq_h(2), bat_h(2);
        std::vector<int> slot(M), tok(M), pos(M);
        for (int m = 0; m < M; ++m) {
            slot[m] = m % 2;
            pos[m] = 3 + m / 2;
            tok[m] = 1000 + m * 17;
        }
        std::vector<uint16_t> seq_out((size_t)M * width), bat_out((size_t)M * width);
        for (int m = 0; m < M; ++m) {
            auto& h = seq_h[(size_t)slot[m]];
            if ((int)h.size() < pos[m]) h.resize((size_t)pos[m], 248044);
            if ((int)h.size() == pos[m]) h.push_back(tok[m]);
            else h[(size_t)pos[m]] = tok[m];
            table.gather_batch(h.data(), pos[m], 1, seq_out.data() + (size_t)m * width);
        }
        for (int m = 0; m < M; ++m) {
            auto& h = bat_h[(size_t)slot[m]];
            if ((int)h.size() < pos[m]) h.resize((size_t)pos[m], 248044);
            if ((int)h.size() == pos[m]) h.push_back(tok[m]);
            else h[(size_t)pos[m]] = tok[m];
        }
        std::vector<const int32_t*> ptrs((size_t)M);
        for (int m = 0; m < M; ++m) ptrs[(size_t)m] = bat_h[(size_t)slot[m]].data();
        table.gather_multi_positions(ptrs.data(), pos.data(), M, bat_out.data());
        CHECK(mismatch(seq_out, bat_out, (size_t)M * width) == 0);
    }

    table.close();
    std::filesystem::remove(path);
    std::printf("[PASS] gather_multi_positions %s (%s)\n", label, residency);
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static uint64_t bench_scalar(const uint8_t* src, uint16_t* dst, int rows, int hd, int rb) {
    uint64_t sink = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = src + (size_t)r * rb;
        uint16_t* out = dst + (size_t)r * hd;
        uint16_t sb;
        std::memcpy(&sb, row + hd, 2);
        const float sc = Qwen4NgramTable::bf16_to_f32(sb);
        const int8_t* q = reinterpret_cast<const int8_t*>(row);
        for (int i = 0; i < hd; ++i) out[i] = ref_rne((float)q[i] * sc);
        sink += out[0];
    }
    return sink;
}

__attribute__((noinline))
static uint64_t bench_lib(Qwen4NgramTable& t, const uint8_t* src, uint16_t* dst, int rows, int hd, int rb) {
    uint64_t sink = 0;
    for (int r = 0; r < rows; ++r) {
        t.decode_raw_to_bf16(src + (size_t)r * rb, dst + (size_t)r * hd);
        sink += dst[(size_t)r * hd];
    }
    return sink;
}

static void bench_decode() {
    constexpr int kHd = 128;
    constexpr int kRb = 130;
    constexpr int kRows = 8192;
    constexpr int kReps = 40;
    Qwen4NgramTable t;
    t.format = Qwen4NgramFormat::INT8_ROW128;
    t.head_dim = kHd;
    std::vector<uint8_t> src((size_t)kRows * kRb);
    std::mt19937 rng(7);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)rng();
    std::vector<uint16_t> dst((size_t)kRows * kHd);
    bench_scalar(src.data(), dst.data(), 64, kHd, kRb);
    bench_lib(t, src.data(), dst.data(), 64, kHd, kRb);
    const auto ts0 = std::chrono::steady_clock::now();
    uint64_t ss = 0;
    for (int i = 0; i < kReps; ++i) ss += bench_scalar(src.data(), dst.data(), kRows, kHd, kRb);
    const auto ts1 = std::chrono::steady_clock::now();
    uint64_t ls = 0;
    for (int i = 0; i < kReps; ++i) ls += bench_lib(t, src.data(), dst.data(), kRows, kHd, kRb);
    const auto ts2 = std::chrono::steady_clock::now();
    const double scalar_s = std::chrono::duration<double>(ts1 - ts0).count();
    const double lib_s = std::chrono::duration<double>(ts2 - ts1).count();
    const double nrows = (double)kRows * kReps;
    const double scalar_ns = scalar_s * 1e9 / nrows;
    const double lib_ns = lib_s * 1e9 / nrows;
    const double speedup = scalar_s / lib_s;
    const double gib_s = (nrows * kHd * 2.0) / lib_s / (1024.0 * 1024.0 * 1024.0);
    std::printf("[BENCH] isa=%s hd=%d rows=%d reps=%d scalar_ns=%.2f lib_ns=%.2f speedup=%.2fx out_GiB/s=%.2f sink=%llu/%llu\n",
                kIsa, kHd, kRows, kReps, scalar_ns, lib_ns, speedup, gib_s,
                (unsigned long long)ss, (unsigned long long)ls);
    CHECK(ss != 0 || ls != 0);
}

static void bench_gather(const std::string& dir) {
    constexpr uint64_t kRows = 65536;
    const std::string path = dir + "/ple_bench_int8.bin";
    write_table(path, (uint32_t)Qwen4NgramFormat::INT8_ROW128, 128, 130, kRows, 1);
    Qwen4NgramTable table;
    table.load(path, false, "ram", 32);
    constexpr int M = 8;
    constexpr int kReps = 200;
    std::vector<int32_t> hist(128);
    for (int i = 0; i < 128; ++i) hist[i] = 50 + i * 3;
    std::vector<const int32_t*> ptrs((size_t)M, hist.data());
    std::vector<int> pos(M);
    for (int m = 0; m < M; ++m) pos[m] = 2 + m;
    const int width = table.row_width();
    std::vector<uint16_t> a((size_t)M * width), b((size_t)M * width);
    for (int i = 0; i < 5; ++i) {
        table.gather_multi_positions(ptrs.data(), pos.data(), M, a.data());
        for (int m = 0; m < M; ++m) table.gather_batch(hist.data(), pos[m], 1, b.data() + (size_t)m * width);
    }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t sink_m = 0;
    for (int i = 0; i < kReps; ++i) {
        table.gather_multi_positions(ptrs.data(), pos.data(), M, a.data());
        sink_m += a[0];
    }
    const auto t1 = std::chrono::steady_clock::now();
    uint64_t sink_s = 0;
    for (int i = 0; i < kReps; ++i) {
        for (int m = 0; m < M; ++m) table.gather_batch(hist.data(), pos[m], 1, b.data() + (size_t)m * width);
        sink_s += b[0];
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double multi_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kReps;
    const double seq_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / kReps;
    std::printf("[BENCH] gather M=%d isa=%s threads=%d multi_us=%.2f sequential_us=%.2f speedup=%.2fx sink=%llu/%llu\n",
                M, kIsa, Qwen4NgramTable::worker_threads(), multi_us, seq_us, seq_us / multi_us,
                (unsigned long long)sink_m, (unsigned long long)sink_s);
    CHECK(mismatch(a, b, (size_t)M * width) == 0);
    table.close();
    std::filesystem::remove(path);
}

int main() {
#if defined(__SSE__)
    const unsigned mx = _mm_getcsr();
    _mm_setcsr(mx & ~0x8040u); // FTZ|DAZ off: subnormal scales must stay IEEE
    std::printf("[INFO] isa=%s mxcsr=0x%04x (FTZ/DAZ cleared)\n", kIsa, mx & 0x8040u);
#else
    std::printf("[INFO] isa=%s\n", kIsa);
#endif
    const size_t expect = std::clamp<size_t>(std::thread::hardware_concurrency(), 8, 16);
    CHECK(ngram_worker_thread_count() == (int)expect);
    CHECK(ngram_worker_thread_count(0) == (int)expect);
    CHECK(ngram_worker_thread_count(4) == 4);
    CHECK(ngram_worker_thread_count(32) == 32);
    {
        NgramWorkerPool custom(4);
        CHECK(custom.size() == 4);
    }
    CHECK(Qwen4NgramTable::worker_threads() == (int)expect);
    std::printf("[PASS] worker threads=%d (hardware_concurrency clamp 8..16)\n", Qwen4NgramTable::worker_threads());

    check_locked_products();
    check_width(128);
    check_width(160);
    check_width(20);  // tail: 16+4 on AVX-512, 8+8+4 on AVX2
    check_width(8);
    check_width(1);

    const std::string dir = "/tmp/xe_ple_simd_" + std::to_string((long long)::getpid());
    std::filesystem::create_directories(dir);
    check_multi(dir, "int8_128_ram", (uint32_t)Qwen4NgramFormat::INT8_ROW128, 128, 130, 1, "ram");
    check_multi(dir, "int8_160_ram", (uint32_t)Qwen4NgramFormat::INT8_ROW128, 160, 162, 2, "ram");
    check_multi(dir, "bf16_ram", (uint32_t)Qwen4NgramFormat::BF16, 128, 256, 1, "ram");
    check_multi(dir, "lm4_ram", (uint32_t)Qwen4NgramFormat::LM4_GLOBAL_ROW128, 128, 64, 1, "ram");
    check_multi(dir, "int4_ram", (uint32_t)Qwen4NgramFormat::INT4_HAD128_ROW128, 128, 66, 1, "ram");
    check_multi(dir, "int8_128_nvme", (uint32_t)Qwen4NgramFormat::INT8_ROW128, 128, 130, 1, "nvme");
    bench_decode();
    bench_gather(dir);
    std::filesystem::remove_all(dir);

    std::printf("ALL PLE SIMD TESTS (%s): %d passed, %d failed\n", kIsa, g_pass, g_fail);
    return g_fail ? 1 : 0;
}
