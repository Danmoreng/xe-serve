// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Unit & fuzz test for Qwen4NgramTable O_DIRECT NVMe residency (LM4_GLOBAL_ROW128 & INT8_ROW128).
// Verifies bit-exact parity between NVME (gather_nvme_prefill + decode_row_to_bf16) and RAM across
// small/large chunk sizes (M=1..512), non-power-of-two cache slot counts, page-straddling rows,
// repeated n-grams, and heavy cache eviction.
#include "qwen4_ngram.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

void write_table(const std::string& path, uint32_t fmt, uint32_t row_bytes, uint64_t num_rows) {
    xe2::Qwen4NgramHeader hdr{};
    std::memcpy(hdr.magic, "XE4NGR1\0", 8);
    hdr.version = 1;
    hdr.format = fmt;
    hdr.num_rows = num_rows;
    hdr.head_dim = 128;
    hdr.row_bytes = row_bytes;
    hdr.eos_token_id = 248044;
    hdr.multipliers[0] = 1000003;
    hdr.multipliers[1] = 1000033;
    hdr.multipliers[2] = 1000037;
    for (int h = 0; h < 16; ++h) {
        hdr.vocab_sizes[h] = num_rows / 16;
        hdr.offsets[h] = (uint64_t)h * (num_rows / 16);
    }
    if (fmt == static_cast<uint32_t>(xe2::Qwen4NgramFormat::LM4_GLOBAL_ROW128)) {
        float c[16];
        for (int i = 0; i < 16; ++i) c[i] = -0.15f + 0.02f * (float)i;
        std::memcpy(hdr.reserved, c, sizeof(c));
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    std::vector<uint8_t> page(4096, 0);
    std::memcpy(page.data(), &hdr, sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(page.data()), 4096);

    std::mt19937_64 rng(42 + fmt);
    const size_t total = (size_t)(num_rows * row_bytes);
    std::vector<uint8_t> buf(total);
    for (size_t i = 0; i + 8 <= total; i += 8) {
        uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, 8);
    }
    for (size_t i = (total & ~size_t(7)); i < total; ++i) buf[i] = (uint8_t)(rng() & 0xFF);
    if (fmt == static_cast<uint32_t>(xe2::Qwen4NgramFormat::INT8_ROW128)) {
        // Set valid non-NaN BF16 scales (0x3C00 = 0.5) at offset 128 of every 130-byte row.
        for (uint64_t r = 0; r < num_rows; ++r) {
            uint16_t sc = 0x3C00;
            std::memcpy(buf.data() + r * row_bytes + 128, &sc, 2);
        }
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
    ofs.flush();
    CHECK(ofs.good());
}

void run_format_test(const std::string& dir, const char* label, uint32_t fmt, uint32_t row_bytes, size_t cache_mb) {
    const std::string path = dir + "/ngram_test_" + std::string(label) + ".bin";
    constexpr uint64_t kRows = 65536; // 4 MiB (LM4) or 8.1 MiB (INT8)
    write_table(path, fmt, row_bytes, kRows);

    xe2::Qwen4NgramTable t_ram, t_nvme;
    t_ram.load(path, /*require_mlock=*/false, "ram", 64);
    t_nvme.load(path, /*require_mlock=*/false, "nvme", cache_mb);
    CHECK(t_nvme.cache_slots() >= (size_t{1} << 16));
    CHECK((t_nvme.cache_slots() % xe2::Qwen4NgramTable::kNumCacheShards) == 0);

    std::mt19937 rng(98765 + fmt);
    constexpr int kSeq = 4096;
    std::vector<int32_t> hist(kSeq);
    for (int i = 0; i < kSeq; ++i) {
        // Mix repeated hot tokens (cache hits + duplicates inside same prefill span) and random cold tokens.
        hist[i] = (i % 5 == 0) ? (i % 29) : (int32_t)(rng() % 150000);
    }

    std::vector<uint16_t> out_ram(512 * 16 * 128), out_nvme(512 * 16 * 128);
    const int chunks[] = {1, 4, 16, 17, 63, 64, 128, 256, 512};
    int pos = 0, ci = 0;
    uint64_t mismatches = 0;
    while (pos < kSeq) {
        const int M = std::min(chunks[ci++ % 9], kSeq - pos);
        std::fill(out_ram.begin(), out_ram.begin() + (size_t)M * 16 * 128, 0xDEAD);
        std::fill(out_nvme.begin(), out_nvme.begin() + (size_t)M * 16 * 128, 0xBEEF);
        t_ram.gather_batch(hist.data(), pos, M, out_ram.data());
        t_nvme.gather_batch(hist.data(), pos, M, out_nvme.data());
        for (size_t i = 0; i < (size_t)M * 16 * 128; ++i) {
            if (out_ram[i] != out_nvme[i]) ++mismatches;
        }
        pos += M;
    }
    // Second pass exercises warm cache hits + eviction collisions.
    pos = 0;
    while (pos < kSeq) {
        const int M = std::min(chunks[ci++ % 9], kSeq - pos);
        t_ram.gather_batch(hist.data(), pos, M, out_ram.data());
        t_nvme.gather_batch(hist.data(), pos, M, out_nvme.data());
        for (size_t i = 0; i < (size_t)M * 16 * 128; ++i) {
            if (out_ram[i] != out_nvme[i]) ++mismatches;
        }
        pos += M;
    }
    CHECK(mismatches == 0);
    CHECK(t_nvme.nvme_reads() > 0);
    std::printf("[PASS] ngram NVMe vs RAM (%s, row_bytes=%u, cache_slots=%zu, reads=%llu, mismatches=%llu)\n",
                label, row_bytes, t_nvme.cache_slots(),
                (unsigned long long)t_nvme.nvme_reads(), (unsigned long long)mismatches);

    t_ram.close();
    t_nvme.close();
    std::filesystem::remove(path);
}

} // namespace

int main() {
    const std::string dir = "/tmp/xe_ngram_nvme_test_" + std::to_string((long long)::getpid());
    std::filesystem::create_directories(dir);
    // 1. LM4_GLOBAL_ROW128 (64 B/row, page-aligned) with non-power-of-two cache (7 MiB -> 101952 slots)
    run_format_test(dir, "lm4_7mb", static_cast<uint32_t>(xe2::Qwen4NgramFormat::LM4_GLOBAL_ROW128), 64, 7);
    // 2. LM4_GLOBAL_ROW128 with tight 1 MiB cache (heavy evictions)
    run_format_test(dir, "lm4_1mb", static_cast<uint32_t>(xe2::Qwen4NgramFormat::LM4_GLOBAL_ROW128), 64, 1);
    // 3. INT8_ROW128 (130 B/row, crosses 4 KiB page boundaries!) with non-power-of-two cache (11 MiB)
    run_format_test(dir, "int8_11mb", static_cast<uint32_t>(xe2::Qwen4NgramFormat::INT8_ROW128), 130, 11);
    std::filesystem::remove_all(dir);

    std::printf("ALL NGRAM NVME TESTS: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
