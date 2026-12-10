// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression test: a safetensors header must fail closed on malformed field types instead of
// coercing them into a plausible-looking tensor. Before the fix, `JsonVal::as_int()` returned 0 for a
// non-number and truncated a fractional number, so `"shape":128` (not an array) produced a rank-0 scalar,
// `"shape":["128"]` produced a 0-element tensor, and `"shape":[128.9]` produced 128.
//
// Build & run (no GPU, no Level Zero):
//   g++ -std=c++20 -O2 -Wall -Wextra -DXE_SAFETENSORS_CPU_ONLY -Isrc
//       tests/test_safetensors_header_cpu.cpp src/safetensors.cpp -o /tmp/test_safetensors_header_cpu
//   /tmp/test_safetensors_header_cpu
#include "safetensors.hpp"

#include <cstdint>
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

// Writes a safetensors file whose header is exactly `header_json` and whose data section is `data_bytes`
// zero bytes. No validation: the caller decides whether the header is legal.
std::string write_shard(const std::string& name, const std::string& header_json, size_t data_bytes) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-st-header";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / name).string();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const uint64_t hlen = (uint64_t)header_json.size();
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(header_json.data(), (std::streamsize)hlen);
    std::vector<char> zeros(data_bytes, 0);
    if (data_bytes) out.write(zeros.data(), (std::streamsize)data_bytes);
    out.close();
    return path;
}

// "" when the header was accepted, else the rejection message.
std::string try_open(const std::string& path) {
    xe2::SafetensorsStore st;
    try {
        st.open_file(path);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "non-std exception";
    }
    return "";
}

void expect_reject(const std::string& label, const std::string& header, size_t data_bytes) {
    static int n = 0;
    const std::string p = write_shard("bad_" + std::to_string(n++) + ".safetensors", header, data_bytes);
    const std::string err = try_open(p);
    check(!err.empty(), label + " is rejected");
    if (!err.empty()) std::printf("       -> %s\n", err.c_str());
}

void expect_accept(const std::string& label, const std::string& header, size_t data_bytes) {
    static int n = 0;
    const std::string p = write_shard("ok_" + std::to_string(n++) + ".safetensors", header, data_bytes);
    const std::string err = try_open(p);
    check(err.empty(), label + " is accepted: " + err);
}

void test_dtype_must_be_string() {
    expect_reject("numeric dtype", R"({"w":{"dtype":17,"shape":[2,2],"data_offsets":[0,16]}})", 16);
    expect_reject("empty dtype", R"({"w":{"dtype":"","shape":[2,2],"data_offsets":[0,16]}})", 16);
    expect_reject("array dtype", R"({"w":{"dtype":["F32"],"shape":[2,2],"data_offsets":[0,16]}})", 16);
}

void test_shape_must_be_an_array() {
    // Pre-fix: .arr is empty for a non-array, so numel stayed 1 and the tensor became a rank-0 scalar.
    expect_reject("scalar shape field", R"({"w":{"dtype":"F32","shape":4,"data_offsets":[0,4]}})", 4);
    expect_reject("string shape field", R"({"w":{"dtype":"F32","shape":"[2,2]","data_offsets":[0,16]}})", 16);
}

void test_shape_dims_must_be_integers() {
    // Pre-fix: as_int() returned 0 for a string dim -> numel 0 -> accepted as a 0-element tensor.
    expect_reject("string dim", R"({"w":{"dtype":"F32","shape":["2",2],"data_offsets":[0,0]}})", 0);
    // Pre-fix: (int64_t)128.9 == 128 -> accepted as shape [128] with 512 bytes.
    expect_reject("fractional dim", R"({"w":{"dtype":"F32","shape":[128.9],"data_offsets":[0,512]}})", 512);
    expect_reject("bool dim", R"({"w":{"dtype":"F32","shape":[true],"data_offsets":[0,4]}})", 4);
    expect_reject("null dim", R"({"w":{"dtype":"F32","shape":[null],"data_offsets":[0,4]}})", 4);
}

void test_data_offsets_must_be_integers() {
    expect_reject("string offsets", R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":["0","16"]}})", 16);
    expect_reject("fractional offset", R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0.5,16]}})", 16);
    expect_reject("offsets not an array", R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":16}})", 16);
    expect_reject("three offsets", R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8,16]}})", 16);
}

void test_header_must_be_an_object() {
    expect_reject("array header", R"([])", 0);
    expect_reject("number header", R"(5)", 0);
    expect_reject("string header", R"("nope")", 0);
}

void test_tensor_entry_must_be_an_object() {
    expect_reject("array tensor entry", R"({"w":[1,2,3]})", 0);
}

void test_valid_shard_still_loads() {
    // 2x2 F32: 16 bytes. An integral-but-floating dim (2.0) is still an integer and must be accepted.
    expect_accept("valid F32 2x2", R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})", 16);
    expect_accept("valid F32 2x2 with 2.0 dims", R"({"w":{"dtype":"F32","shape":[2.0,2.0],"data_offsets":[0,16]}})", 16);
    expect_accept("valid shard with __metadata__",
                  R"({"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 16);
}

} // namespace

int main() {
    test_dtype_must_be_string();
    test_shape_must_be_an_array();
    test_shape_dims_must_be_integers();
    test_data_offsets_must_be_integers();
    test_header_must_be_an_object();
    test_tensor_entry_must_be_an_object();
    test_valid_shard_still_loads();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
