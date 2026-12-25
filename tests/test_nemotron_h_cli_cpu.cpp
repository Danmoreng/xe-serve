// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test: NemotronH CLI rules (src/nemotron_h_cli.hpp).
//   - Flags the engine does not implement are refused, including --eval-seq-logits.
//   - An explicit --prefix-cache or --prefix-cache-mb N > 0 is accepted by serial serve, with or without --dflash (the
//     drafter follows the lineage); CLI runs and multi-slot serve refuse it.
//   - --max-concurrent 2..max_slots needs serve mode and excludes --dflash; more slots, or a non-serve run, fail closed.
//   - --dflash falls back to serial decode for logprobs, --dump-logits, structured output and a thinking budget,
//     decided before the drafter loads.
//   - Serial and DFlash runs prefill the prompt in the same chunks: --prefill-chunk when set, at most kMaxChunk.
//   - A DFlash round drafts up to the last cache row (pos + k <= max_seq - 1) and within the token budget.
//   - Sampled --dflash: top_k outside 1..64 stays refused on every engine except Gemma-4 and NemotronH.
#include "nemotron_h_cli.hpp"

#include <cstdio>
#include <string>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) { ++g_pass; } else { ++g_fail; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } \
    } while (0)

static NemotronHCliRequest dflash_ok() {
    NemotronHCliRequest r;
    r.dflash = true;
    r.dflash_dir = true;
    r.dflash_k = 7;
    r.dflash_max_k = 7;
    return r;
}

static bool refused(const NemotronHCliRequest& r, const char* needle) {
    return nemotron_h_cli_refusal(r).find(needle) != std::string::npos;
}

int main() {
    // Accepted shapes.
    CHECK(nemotron_h_cli_refusal(NemotronHCliRequest{}).empty(), "plain serial run accepted");
    CHECK(nemotron_h_cli_refusal(dflash_ok()).empty(), "--dflash K=7 accepted");

    // --eval-seq-logits fails closed (the engine has no sequence-logits path).
    {
        NemotronHCliRequest r;
        r.eval_seq_logits = true;
        CHECK(refused(r, "--eval-seq-logits"), "--eval-seq-logits refused");
        NemotronHCliRequest d = dflash_ok();
        d.eval_seq_logits = true;
        CHECK(refused(d, "--eval-seq-logits"), "--eval-seq-logits refused with --dflash");
    }
    // Prefix-cache flags: only serve mode has a lineage to reuse (serial serve, with or without --dflash).
    {
        CHECK(!nemotron_h_prefix_cache_requested(false, -1), "global default (auto) is not a request");
        CHECK(!nemotron_h_prefix_cache_requested(false, 0), "--no-prefix-cache is not a request");
        CHECK(nemotron_h_prefix_cache_requested(true, -1), "--prefix-cache is a request");
        CHECK(nemotron_h_prefix_cache_requested(false, 512), "--prefix-cache-mb 512 is a request");
        NemotronHCliRequest r;
        r.prefix_cache = nemotron_h_prefix_cache_requested(true, -1);
        CHECK(refused(r, "--prefix-cache"), "--prefix-cache refused outside serve");
        r.serve = true;
        CHECK(nemotron_h_cli_refusal(r).empty(), "--prefix-cache accepted by serial serve");
        NemotronHCliRequest d = dflash_ok();
        d.prefix_cache = nemotron_h_prefix_cache_requested(false, 512);
        CHECK(refused(d, "--prefix-cache"), "--prefix-cache-mb 512 refused by CLI --dflash");
        d.serve = true;
        CHECK(nemotron_h_cli_refusal(d).empty(), "--prefix-cache-mb 512 accepted by DFlash serve (the drafter follows the lineage)");
        d.prefix_cache = nemotron_h_prefix_cache_requested(false, 0);
        CHECK(nemotron_h_cli_refusal(d).empty(), "--no-prefix-cache accepted with --dflash");
        NemotronHCliRequest c;
        c.serve = true;
        c.max_concurrent = 4;
        c.max_slots = 8;
        c.prefix_cache = nemotron_h_prefix_cache_requested(true, -1);
        CHECK(refused(c, "--prefix-cache"), "--prefix-cache refused with --max-concurrent 4");
    }
    // Multi-slot serve: 2..max_slots slots, no drafter.
    {
        NemotronHCliRequest r;
        r.serve = true;
        r.max_slots = 16;
        for (int c : {2, 3, 8, 16}) {
            r.max_concurrent = c;
            CHECK(nemotron_h_cli_refusal(r).empty(), "--max-concurrent 2..16 accepted by serve");
        }
        r.max_concurrent = 17;
        CHECK(refused(r, "at most 16"), "--max-concurrent 17 refused");
        r.max_concurrent = 32;
        CHECK(refused(r, "at most 16"), "--max-concurrent 32 refused");
        r.max_concurrent = 4;
        r.serve = false;
        CHECK(refused(r, "needs serve mode"), "--max-concurrent 4 outside serve refused");
        r.serve = true;
        NemotronHCliRequest d = dflash_ok();
        d.serve = true;
        d.max_concurrent = 4;
        CHECK(refused(d, "--dflash verifies one sequence"), "--dflash with --max-concurrent 4");
        NemotronHCliRequest t;
        t.serve = true;
        t.max_concurrent = 2;
        t.tp = 2;
        CHECK(refused(t, "--tp and --pp"), "--tp with --max-concurrent 2");
        NemotronHCliRequest lim;
        lim.serve = true;
        lim.max_slots = 4;
        lim.max_concurrent = 5;
        CHECK(refused(lim, "at most 4"), "--max-concurrent 5 refused when the engine has 4 slots");
    }
    // Other refusals.
    {
        NemotronHCliRequest r = dflash_ok();
        r.max_concurrent = 2;
        CHECK(refused(r, "--dflash verifies one sequence"), "--dflash with --max-concurrent 2");
        r = dflash_ok();
        r.dflash_dir = false;
        CHECK(refused(r, "drafter directory"), "--dflash without a drafter directory");
        r = dflash_ok();
        r.dflash_k = 8;
        CHECK(refused(r, "1..7"), "--dflash-k 8");
        r = dflash_ok();
        r.dflash_k = 0;
        CHECK(refused(r, "1..7"), "--dflash-k 0");
        r = dflash_ok();
        r.dflash_vocab_map = true;
        CHECK(refused(r, "--dflash-vocab-map"), "--dflash-vocab-map");
        r = dflash_ok();
        r.dflash2 = true;
        CHECK(refused(r, "--dflash2"), "--dflash2");
        r = NemotronHCliRequest{};
        r.serve = true;
        CHECK(nemotron_h_cli_refusal(r).empty(), "serial serve accepted");
        r = dflash_ok();
        r.serve = true;
        CHECK(xe2::nemotron_h_cli_refusal(r).empty(), "serve with --dflash accepted");
        r = NemotronHCliRequest{};
        r.suffix_k = 4;
        CHECK(refused(r, "--suffix-draft"), "--suffix-draft");
        r = NemotronHCliRequest{};
        r.kv_quant = "int8";
        CHECK(refused(r, "BF16 KV"), "--kv-quant int8");
        r = NemotronHCliRequest{};
        r.mtp_k = 2;
        CHECK(refused(r, "--mtp-k"), "--mtp-k");
        r = NemotronHCliRequest{};
        r.lora = true;
        CHECK(refused(r, "XE_LORA"), "XE_LORA");
    }

    // DFlash bypass, checked before the drafter is constructed.
    CHECK(nemotron_h_dflash_bypass(false, false, false, false) == nullptr, "no bypass");
    CHECK(std::string(nemotron_h_dflash_bypass(true, false, false, false)) == "logprobs", "logprobs bypass");
    CHECK(std::string(nemotron_h_dflash_bypass(false, true, false, false)) == "--dump-logits", "--dump-logits bypass");
    CHECK(std::string(nemotron_h_dflash_bypass(false, false, true, false)) == "structured output", "structured output bypass");
    CHECK(std::string(nemotron_h_dflash_bypass(false, false, false, true)) == "thinking budget", "thinking budget bypass");

    // Prefill chunk.
    CHECK(nemotron_h_prefill_chunk(0, 1024) == 1024, "default chunk = kMaxChunk");
    CHECK(nemotron_h_prefill_chunk(1, 1024) == 1, "--prefill-chunk 1 honored");
    CHECK(nemotron_h_prefill_chunk(256, 1024) == 256, "--prefill-chunk 256 honored");
    CHECK(nemotron_h_prefill_chunk(4096, 1024) == 1024, "--prefill-chunk above kMaxChunk clamps");

    // Round depth.
    CHECK(nemotron_h_dflash_round_k(7, 128, 1, 32768, 100) == 7, "full depth mid-sequence");
    CHECK(nemotron_h_dflash_round_k(7, 128, 125, 32768, 100) == 2, "token budget: 3 left -> 2 drafts + bonus");
    CHECK(nemotron_h_dflash_round_k(7, 128, 127, 32768, 100) == 0, "token budget: 1 left -> no drafts");
    CHECK(nemotron_h_dflash_round_k(7, 4096, 1, 32768, 32760) == 7, "rows 32760..32767 fit: pos + 7 = max_seq - 1");
    CHECK(nemotron_h_dflash_round_k(7, 4096, 1, 32768, 32761) == 6, "one row short of the end");
    CHECK(nemotron_h_dflash_round_k(7, 4096, 1, 32768, 32767) == 0, "last row: verify the anchor only");

    // Sampled --dflash rule (model card sampling: temperature 1.0, top_p 0.95, top_k 0).
    for (const char* mt : {"qwen4_moe", "qwen3_5", "qwen3_5_text", "qwen3", "llama", "unknown"}) {
        CHECK(dflash_sampled_needs_topk64(mt, 1.0f, false, 0), (std::string(mt) + ": top_k 0 refused").c_str());
        CHECK(dflash_sampled_needs_topk64(mt, 1.0f, false, 65), (std::string(mt) + ": top_k 65 refused").c_str());
        CHECK(!dflash_sampled_needs_topk64(mt, 1.0f, false, 20), (std::string(mt) + ": top_k 20 allowed").c_str());
        CHECK(!dflash_sampled_needs_topk64(mt, 0.0f, false, 0), (std::string(mt) + ": greedy allowed").c_str());
    }
    for (const char* mt : {"nemotron_h", "gemma4", "gemma4_text"}) {
        CHECK(!dflash_sampled_needs_topk64(mt, 1.0f, false, 0), (std::string(mt) + ": top_k 0 allowed").c_str());
    }

    std::printf("test_nemotron_h_cli_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
