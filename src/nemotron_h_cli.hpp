// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH CLI rules (pure host code; tests/test_nemotron_h_cli_cpu.cpp): which flags the engine refuses, when
// --dflash falls back to serial decode, the prompt chunk size and the draft depth of one DFlash round; plus the CLI's
// sampled --dflash rule for every engine, which names NemotronH as an exception.
// Serve modes: serial (one sequence; DFlash and the lineage prefix cache combine), or multi-slot (--max-concurrent
// 2..max_slots: every slot owns its Mamba state and K/V, no DFlash and no prefix cache).
#include <algorithm>
#include <string>

namespace xe2 {

struct NemotronHCliRequest {
    bool serve = false;
    bool images = false;
    int suffix_k = 0;
    bool moe_cache = false;
    bool prefix_cache = false;  // --prefix-cache or a positive --prefix-cache-mb (the global default is not a request)
    std::string kv_dtype = "bf16", kv_quant = "bf16";
    int tp = 1, pp = 1, max_concurrent = 1;
    int max_slots = 16;  // the engine's slot limit for --max-concurrent
    int mtp_k = 0;
    bool loop = false;
    bool ngram_table = false;
    bool lora = false;
    bool eval_seq_logits = false;
    bool dflash = false;
    bool dflash_dir = false;
    int dflash_k = 0;
    int dflash_max_k = 0;  // the drafter's largest depth
    bool dflash_vocab_map = false;
    bool dflash2 = false;
};

// The reason a NemotronH run is refused, or "" when the engine runs it.
inline std::string nemotron_h_cli_refusal(const NemotronHCliRequest& r) {
    if (r.images) return "--image is not supported (text-only model)";
    if (r.suffix_k > 0) return "--suffix-draft is not supported (the Mamba state cannot rewind a rejected draft)";
    if (r.moe_cache) return "--moe-cache-slots is not supported yet (every expert is resident)";
    if (r.prefix_cache && !r.serve) return "--prefix-cache and --prefix-cache-mb > 0 need serve mode (--no-prefix-cache is accepted)";
    if (r.kv_dtype != "bf16" || r.kv_quant != "bf16") return "only BF16 KV is supported (--kv-dtype bf16, no --kv-quant)";
    if (r.tp != 1 || r.pp != 1) return "one GPU only (--tp and --pp are refused)";
    if (r.max_concurrent != 1) {
        if (r.dflash) return "--dflash verifies one sequence (serial serve: --max-concurrent 1)";
        if (!r.serve) return "--max-concurrent > 1 needs serve mode";
        if (r.max_concurrent < 0 || r.max_concurrent > r.max_slots) {
            return "--max-concurrent must be at most " + std::to_string(r.max_slots) + " (one decode row per slot)";
        }
        if (r.prefix_cache) {
            return "--prefix-cache and --prefix-cache-mb > 0 need serial serve (--max-concurrent 1): the Mamba state cannot rewind inside a slot";
        }
    }
    if (r.mtp_k > 0 || r.loop || r.ngram_table) return "--mtp-k, --loop and --ngram-table are not supported (use --dflash <drafter dir>)";
    if (r.eval_seq_logits) return "--eval-seq-logits is not supported";
    if (r.lora) return "--lora / XE_LORA is not supported";
    if (r.dflash) {
        if (!r.dflash_dir) return "--dflash needs the drafter directory";
        if (r.dflash_k < 1 || r.dflash_k > r.dflash_max_k) return "--dflash-k must be in 1.." + std::to_string(r.dflash_max_k);
        if (r.dflash_vocab_map) return "--dflash-vocab-map is not supported";
        if (r.dflash2) return "--dflash2 is not supported (use --dflash)";
    }
    return "";
}

// Whether the prefix-cache flags ask for a cache: --prefix-cache (asked) or --prefix-cache-mb N > 0. The global
// default (mb -1, auto), --no-prefix-cache (mb 0) and --prefix-cache-mb 0 do not.
inline bool nemotron_h_prefix_cache_requested(bool asked, long long prefix_cache_mb) { return asked || prefix_cache_mb > 0; }

// Why a --dflash run decodes serially instead (checked before the drafter loads), or nullptr.
inline const char* nemotron_h_dflash_bypass(bool logprobs, bool dump_logits, bool structured_output, bool thinking_budget) {
    if (logprobs) return "logprobs";
    if (dump_logits) return "--dump-logits";
    if (structured_output) return "structured output";
    if (thinking_budget) return "thinking budget";
    return nullptr;
}

// Prompt rows per forward: --prefill-chunk when set, at most kMaxChunk (the drafter's tap buffer holds one chunk).
// Serial and DFlash runs share it, so both prefill the prompt in the same chunks.
inline int nemotron_h_prefill_chunk(int prefill_chunk_flag, int max_chunk) {
    return prefill_chunk_flag > 0 ? std::min(prefill_chunk_flag, max_chunk) : max_chunk;
}

// Drafts in one DFlash round at position pos: verify writes rows pos..pos+k (pos + k <= max_seq - 1), and the round
// emits at most k + 1 tokens of the max_tokens budget (generated so far: n_gen).
inline int nemotron_h_dflash_round_k(int k_max, int max_tokens, int n_gen, int max_seq, int pos) {
    return std::max(0, std::min({k_max, max_tokens - n_gen - 1, max_seq - pos - 1}));
}

// Sampled --dflash needs top_k in 1..64 on every engine whose sampled verify draws from the GPU top-64 list (Qwen4
// DFlash-2, the rule since v0.3.2) and is refused otherwise. Gemma-4 and NemotronH are exempt: their verify rows
// choose each token with the call serial decode makes at that position (NemotronH: top-k, top-p from the GPU top-64
// with a full-row fallback, or the full row; rows are bit-identical to serial steps, tests/test_nemotron_h_verify_gpu).
inline bool dflash_sampled_needs_topk64(const std::string& model_type, float temperature, bool penalties, int top_k) {
    if (model_type == "gemma4" || model_type == "gemma4_text" || model_type == "nemotron_h" ||
        model_type == "muse_glimmer" || model_type == "muse_glimmer_text") return false;
    return temperature > 0.0f && !penalties && (top_k < 1 || top_k > 64);
}

} // namespace xe2
