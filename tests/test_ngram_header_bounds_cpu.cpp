// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression test: the Qwen4 n-gram PLE table header must not let an untrusted `num_rows` reach a
// multiply that wraps. Before the fix, a 4096-byte file declaring num_rows = 2^63 with row_bytes = 66 made
// `kDataOffset + num_rows * row_bytes` wrap to 4096, so the truncation check passed, mmap() mapped a single
// page, and every later gather indexed out to 2^63 * 66 bytes.
//
// Build & run (no GPU, no Level Zero):
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_ngram_header_bounds_cpu.cpp -o /tmp/test_ngram_header_bounds_cpu
//   /tmp/test_ngram_header_bounds_cpu
#include "qwen4_ngram.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
    }
}

// Writes a table with the requested header fields and `payload_bytes` bytes of data after the 4096-byte
// header. Nothing is validated here: the point is to hand the loader a self-consistent-looking lie.
std::string write_table(const std::string& name, uint32_t format, uint32_t head_dim, uint32_t row_bytes,
                        uint64_t num_rows, size_t payload_bytes, bool v2 = false) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-ngram-bounds";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / name).string();

    std::vector<uint8_t> buf(xe2::Qwen4NgramTable::kDataOffset + payload_bytes, 0);
    if (v2) {
        xe2::Qwen4NgramHeaderV2 h{};
        std::memcpy(h.magic, "XE4NGR1\0", 8);
        h.version = 2;
        h.format = format;
        h.num_rows = num_rows;
        h.head_dim = head_dim;
        h.row_bytes = row_bytes;
        h.num_heads = 2;
        h.heads_per_ngram = 1;
        // Two heads, each covering the whole table, so the offset+vocab <= num_rows check never fires first.
        h.offsets[0] = 0;
        h.vocab_sizes[0] = num_rows;
        h.offsets[1] = 0;
        h.vocab_sizes[1] = num_rows;
        std::memcpy(buf.data(), &h, sizeof(h));
    } else {
        xe2::Qwen4NgramHeader h{};
        std::memcpy(h.magic, "XE4NGR1\0", 8);
        h.version = 1;
        h.format = format;
        h.num_rows = num_rows;
        h.head_dim = head_dim;
        h.row_bytes = row_bytes;
        for (int i = 0; i < 16; ++i) {
            h.offsets[i] = 0;
            h.vocab_sizes[i] = num_rows;
        }
        std::memcpy(buf.data(), &h, sizeof(h));
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
    out.close();
    return path;
}

// Returns the loader's rejection message, or "" when the file was accepted.
std::string try_load(const std::string& path) {
    xe2::Qwen4NgramTable t;
    try {
        t.load(path, /*require_mlock=*/false, "mmap", 16);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "non-std exception";
    }
    return "";
}

void test_wrapping_num_rows_rejected() {
    // INT4_HAD128_ROW128 (format 2, head_dim 128) -> row_bytes 66. 2^63 * 66 == 33 * 2^64 == 0 (mod 2^64),
    // so the pre-fix expected_bytes wrapped to exactly kDataOffset and a 4096-byte file looked complete.
    const uint64_t rows = 1ULL << 63;
    const std::string p = write_table("wrap_2p63.rmp", 2, 128, 66, rows, 0);
    const std::string err = try_load(p);
    check(!err.empty(), "num_rows = 2^63 with row_bytes 66 is rejected (was: accepted, then OOB gather)");
    check(err.find("num_rows") != std::string::npos, "rejection names num_rows: " + err);

    const std::string p2 = write_table("wrap_2p63_v2.rmp", 2, 128, 66, rows, 0, /*v2=*/true);
    const std::string err2 = try_load(p2);
    check(!err2.empty(), "same wrap in the v2 header is rejected");
}

void test_overflow_sized_table_rejected() {
    // num_rows * row_bytes just below 2^64 but far above any real file: must not be multiplied blindly.
    const uint64_t rows = (std::numeric_limits<uint64_t>::max() / 128) + 1;
    const std::string p = write_table("huge_rows.rmp", 0, 128, 256, rows, 4096);
    const std::string err = try_load(p);
    check(!err.empty(), "num_rows near UINT64_MAX/row_bytes is rejected");
}

void test_zero_rows_rejected() {
    const std::string p = write_table("zero_rows.rmp", 0, 128, 256, 0, 4096);
    const std::string err = try_load(p);
    check(!err.empty(), "num_rows == 0 is rejected");
}

void test_rows_exceeding_file_rejected() {
    // 4 rows of 256 bytes claimed, 256 data bytes present.
    const std::string p = write_table("short_rows.rmp", 0, 128, 256, 4, 256);
    const std::string err = try_load(p);
    check(!err.empty(), "num_rows that need more bytes than the file holds is rejected");
    check(err.find("truncated") != std::string::npos || err.find("needs more bytes") != std::string::npos,
          "rejection names the size mismatch: " + err);
}

void test_valid_table_still_loads() {
    // 8 rows x 256 bytes (BF16 head_dim 128). Must keep loading: the fix must not break real tables.
    const std::string p = write_table("valid.rmp", 0, 128, 256, 8, 8 * 256);
    const std::string err = try_load(p);
    check(err.empty(), "a size-consistent table still loads: " + err);
}

} // namespace

int main() {
    test_wrapping_num_rows_rejected();
    test_overflow_sized_table_rejected();
    test_zero_rows_rejected();
    test_rows_exceeding_file_rejected();
    test_valid_table_still_loads();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
