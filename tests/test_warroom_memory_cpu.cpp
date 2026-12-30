// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the War Room memory-footprint crusher:
//   - DeepSeek-V4.1 prefill/decode scratch headroom (256 MiB keep-free double count reclaimed for the expert slab)
//   - DeepSeek-V4.1 grouped wo_a scratch moved out of the load-time VRAM budget into the lent prefill scratch
//   - DeepSeek-V4.1 demote staging lane count
//   - source contracts of the engine changes (no GPU / no Level Zero device needed)
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_warroom_memory_cpu.cpp
//       src/deepseek_v41_model.cpp src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp
//       -lze_loader -lpthread

#include "deepseek_v41_model.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL %s\n", what);
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

uint64_t align1m(uint64_t v) { return (v + (1ull << 20) - 1) / (1ull << 20) * (1ull << 20); }

DeepseekV41Config fixture_cfg() {
    DeepseekV41Config c;
    c.H = 5120; c.inter = 2304; c.vocab = 129280; c.n_layers = 40;
    c.head_dim = 512; c.rope_dim = 64; c.n_heads = 64; c.q_lora = 1280; c.o_lora = 1024; c.o_groups = 8;
    c.window = 128; c.idx_heads = 32; c.idx_dim = 128; c.idx_topk = 512; c.hc = 4;
    c.E = 384; c.top_k = 6; c.engram_heads = 8; c.engram_dim = 256; c.engram_max_ngram = 4;
    c.compress_ratios.assign(40, 2); c.kv_src = {2}; c.idx_src = {2};
    c.dspark_block_size = 5; c.dspark_target_layers = {37, 38, 39}; c.dspark_markov_rank = 64;
    c.dspark_E = 128; c.dspark_top_k = 3; c.dspark_n_layers = 2;
    return c;
}

}  // namespace

int main() {
    const DeepseekV41Config c = fixture_cfg();
    DsScratchParams q;
    q.cfg = &c; q.max_top_k = 6; q.max_experts = 384;
    q.exl3_moe = true; q.largest_exl3_slot = 10ull << 20; q.has_engram = true; q.use_bcs = true;
    q.ctx_end = 131072; q.dspark_layers = true; q.dspark_taps = true;
    q.rows = 16; q.chunked = true;
    const uint64_t b16 = ds_scratch_bound_bytes(q);
    const uint64_t h16 = ds_scratch_headroom_bytes(q, 16);

    // 1. Headroom = aligned verify scratch bound (+ extra logits rows), with no duplicate keep-free margin.
    {
        const uint64_t extra = 15ull * ((uint64_t)c.vocab * 4 + 2 * (uint64_t)c.H * 2);
        const uint64_t expected = align1m(b16 + extra);
        check(h16 == expected, "headroom equals align1M(bound16 + verify logits rows)");
        check(h16 > b16 && (h16 % (1ull << 20)) == 0, "headroom still exceeds the bound and is MiB aligned");
        const uint64_t old = align1m(b16 + extra + kDsLoanKeepFreeBytes);
        check(old - h16 == kDsLoanKeepFreeBytes, "removing the duplicate keep-free term frees exactly 256 MiB");
        // Decode headroom is ~451 MiB (345 MiB baseline + 40 MiB EXL3 L2 strip + 64 MiB geometric scratch growth
        // budget), still exactly 256 MiB below the old double-counted ~707 MiB.
        check(h16 < (470ull << 20), "decode headroom stays bounded (~451 MiB incl. 40 MiB strip + 64 MiB growth budget)");
        check(h16 >= (400ull << 20), "decode headroom still covers the 16-row verify scratch + strip + growth budget");
    }
    // 2. Bound monotonic and grouped prefill still accounted (and includes the grouped wo_a scratch, s > 16 only).
    {
        DsScratchParams p = q;
        p.rows = 1; const uint64_t b1 = ds_scratch_bound_bytes(p);
        p.rows = 17; const uint64_t b17 = ds_scratch_bound_bytes(p);
        p.rows = 32768; const uint64_t b32k = ds_scratch_bound_bytes(p);
        check(b1 < b16 && b16 < b17 && b17 <= b32k, "DS scratch bound stays monotonic in rows");
        check(b17 - b16 >= (25ull << 20), "rows 17+ add the grouped MoE + grouped wo_a prefill scratch bound");
        p.rows = 16; p.chunked = false;
        check(ds_scratch_bound_bytes(p) <= b16, "non-chunked 16-row bound is no larger than the chunked one");
    }
    // 3. Source contracts of the DeepSeek footprint changes.
    {
        const std::string hpp = read_file("src/deepseek_v41_model.hpp");
        const std::string cpp = read_file("src/deepseek_v41_model.cpp");
        // kDsLoanKeepFreeBytes must not be added in the headroom or loan-need computations anymore.
        const size_t ho = cpp.find("uint64_t ds_scratch_headroom_bytes(");
        const size_t ho_end = cpp.find('}', ho);
        check(ho != std::string::npos && ho_end != std::string::npos, "ds_scratch_headroom_bytes found");
        check(cpp.substr(ho, ho_end - ho).find("kDsLoanKeepFreeBytes") == std::string::npos,
              "ds_scratch_headroom_bytes no longer adds kDsLoanKeepFreeBytes");
        const size_t ln = cpp.find("prefill_loan_need_bytes(int rows");
        const size_t ln_end = cpp.find("\n}", ln);
        check(ln != std::string::npos && ln_end != std::string::npos, "prefill_loan_need_bytes found");
        const std::string ln_body = cpp.substr(ln, ln_end - ln);
        check(ln_body.find("kDsLoanKeepFreeBytes") == std::string::npos,
              "prefill_loan_need_bytes no longer adds kDsLoanKeepFreeBytes");
        check(ln_body.find("scratch - free_b : 0") != std::string::npos,
              "prefill loan need is the exact free-VRAM shortfall");
        // Grouped wo_a scratch is lazily allocated through buf() (lent during prefill) instead of at load time.
        check(cpp.find("wo_a_slot_scratch_ = dev_alloc") == std::string::npos,
              "wo_a slot scratch is not allocated at load time");
        check(cpp.find("wo_a_tab_dev_ = dev_alloc") == std::string::npos,
              "wo_a table buffer is not allocated at load time");
        check(cpp.find("buf(\"woa_slot\", need_slot)") != std::string::npos,
              "wo_a slot scratch is allocated lazily through buf()");
        check(cpp.find("buf(\"woa_tab\", wo_a_tab_cap_)") != std::string::npos,
              "wo_a table buffer is allocated lazily through buf()");
        check(cpp.find("wo_a_slot_scratch_ = nullptr;   // may live in the loan") != std::string::npos &&
                  cpp.find("wo_a_tab_dev_ = nullptr;") != std::string::npos,
              "wo_a cached pointers reset when lent scratch is dropped");
        // Grouped wo_a bound is only part of the prefill (>16 rows) bound, never the decode headroom.
        const size_t wb = cpp.find("Grouped wo_a prefill (rows > 16 only)");
        check(wb != std::string::npos, "grouped wo_a prefill bound documented and present");
        check(hpp.find("static constexpr int kDemoteStageSlots = 4;") != std::string::npos,
              "demote staging lanes reduced 8 -> 4 (4 more permanent VRAM expert slots)");
    }
    // 4. GLM arena planner conversion table: the compact layout is exactly the documented MiB figures.
    {
        check(kDsLoanKeepFreeBytes == (256ull << 20), "keep-free constant retained for the prefill slack contract");
    }

    std::printf("test_warroom_memory_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
