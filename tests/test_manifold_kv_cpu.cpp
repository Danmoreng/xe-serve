// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU contract for the ManifoldKV row geometry and quantization names.
#include "qwen4_model.hpp"

#include <cstdio>
#include <string>

using xe2::Q4KvQuant;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static void test_rows_and_names() {
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold2b, 256).data == 64);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold3b, 256).data == 96);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold4b, 256).data == 128);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold5b, 256).data == 160);
    for (Q4KvQuant q : {Q4KvQuant::Manifold2b, Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b}) {
        CHECK(xe2::q4_kv_is_manifold(q));
        CHECK(xe2::q4_kv_row(q, 256).scale == sizeof(float));
    }
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Bf16));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int8));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int4));
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold2b) == 2);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold3b) == 3);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold4b) == 4);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold5b) == 5);
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold2b)) == "manifold_2b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold3b)) == "manifold_3b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold4b)) == "manifold_4b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold5b)) == "manifold_5b");
}


int main() {
    test_rows_and_names();
    if (g_fail == 0) std::printf("ALL PASSED: %d checks passed, 0 failed\n", g_pass);
    else std::printf("FAILED: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
