// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// The GPU top-64 pass is only worth its kernels when the sampler reads it back (read_topk_logits).
// run_qwen4_session passes SamplingParams::uses_gpu_topk() as compute_topk, so this table is the contract:
// greedy decode skips the pass, and every request that samples from the GPU list still gets it.
#include "../src/sampling_params.hpp"

#include <cstdio>
#include <cstdlib>

using xe2::SamplingParams;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    SamplingParams greedy;
    expect(!greedy.uses_gpu_topk(), "greedy argmax needs no GPU top-64");
    expect(!greedy.needs_cpu_selection(), "greedy argmax is picked on the GPU");

    SamplingParams greedy_topk = greedy;
    greedy_topk.top_k = 40;
    expect(!greedy_topk.uses_gpu_topk(), "temperature 0 ignores top_k");

    for (int k : {1, 40, 64}) {
        SamplingParams s;
        s.temperature = 0.7f;
        s.top_k = k;
        expect(s.uses_gpu_topk(), "temperature>0 with top_k in 1..64 samples from the GPU top-64");
        expect(s.needs_cpu_selection(), "a GPU top-64 sampler is a CPU-selected request");
    }

    for (int k : {0, 65, 1000}) {
        SamplingParams s;
        s.temperature = 0.7f;
        s.top_k = k;
        expect(!s.uses_gpu_topk(), "top_k outside 1..64 reads the full logits row");
        expect(s.needs_cpu_selection(), "top_k outside 1..64 still samples on the CPU");
    }

    SamplingParams lp = greedy;
    lp.logprob_top = 5;
    expect(!lp.uses_gpu_topk() && lp.needs_cpu_selection(), "greedy logprobs read the full logits row");
    lp.temperature = 0.7f;
    lp.top_k = 40;
    expect(!lp.uses_gpu_topk() && lp.needs_cpu_selection(), "sampled logprobs read the full logits row");

    SamplingParams pen = greedy;
    pen.presence_penalty = 0.5f;
    expect(!pen.uses_gpu_topk() && pen.needs_cpu_selection(), "penalties read the full logits row");
    pen.temperature = 0.7f;
    pen.top_k = 40;
    expect(!pen.uses_gpu_topk() && pen.needs_cpu_selection(), "sampled penalties read the full logits row");

    if (failures != 0) return EXIT_FAILURE;
    std::puts("test_sampling_topk_need_cpu: OK");
    return EXIT_SUCCESS;
}
