// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual single-GPU check with the TensorFold Nano draft. Run once with
// XE_NC_DFLASH_KV_I8=1 and again with XE_NC_DFLASH_KV_I8=0.
// check_nemochonk_dflash_prefix_gpu <model_dir> <kernel_dir> <dflash2_dir>

#include "nemochonk_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace xe2;

namespace {
constexpr int kChunk = 2048, kDraft = 7, kWindow = 4096;
using Tokens = std::vector<int32_t>;
using Logits = std::vector<float>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void append(Tokens& ids, uint32_t seed, int n) {
    uint32_t x = 32313u + 917u * seed;
    for (int i = 0; i < n; ++i) {
        x = 1664525u * x + 1013904223u;
        ids.push_back(1024 + int((x >> 8) % 20000));
    }
}

struct Probe {
    int first;
    Logits target;
    std::array<Logits, kDraft> draft;
    std::vector<int> ids;
    std::vector<float> scores;
    NcDFlashTree plan;
};

Probe probe(NemoChonkPipeline& pipe, const Tokens& ids, int start) {
    Probe z;
    z.first = pipe.prefill_from(ids, start, kChunk, &z.target);
    check(z.first >= 0, "prefill failed");
    auto draw = [&](const float* scores, const int* candidates, int n) {
        check(n == 32, "unexpected TensorFold selector width");
        z.scores.insert(z.scores.end(), scores, scores + n);
        z.ids.insert(z.ids.end(), candidates, candidates + n);
        return candidates[std::max_element(scores, scores + n) - scores];
    };
    z.plan = pipe.dflash_plan(7473, int(ids.size()), kDraft, false, 1.f, draw);
    check(z.plan.count > 0 && z.plan.count <= kDraft && int(z.ids.size()) == z.plan.count * 32,
          "incomplete selector output");
    for (int j = 0; j < kDraft; ++j) pipe.read_last_logits_row(j, z.draft[j]);
    return z;
}

void same(const Logits& a, const Logits& b, size_t n) {
    check(n && a.size() == n && b.size() == n, "unexpected row size");
    check(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }), "non-finite scores");
    check(std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0, "row differs after restore");
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 4, "expected model, kernels and TensorFold draft directories");
    NemoChonkPipelineOptions opt;
    opt.model.kernel_dir = argv[2];
    opt.model.dflash2_dir = argv[3];
    opt.model.max_seq_len = 409600;
    opt.model.slots = 1;
    opt.model.prefill_chunk = kChunk;
    opt.model.rollback = true;
    opt.model.mtp_disable = true;
    opt.model.verify_rows = kDraft + 1;
    opt.host_budget_bytes = 24ULL << 30;
    NemoChonkPipeline pipe(argv[1], opt);
    check(pipe.has_dflash() && !pipe.has_mtp(), "expected DFlash2");
    pipe.dflash_sampling(1.f, .005f);
    const size_t vocab = pipe.config().vocab_size;
    int probes = 0;
    for (int depth : {73, 2047, 2048, 2049, 4095, 4096, 4097, 8201, 32778, 131050}) {
        for (int suffix : {1, 53, 2061}) {
            // Each reference starts from fresh state, never a restored snapshot.
            pipe.reset();
            Tokens ids;
            append(ids, depth, depth);
            pipe.prefill_from(ids, 0, kChunk, nullptr, false, {}, true);
            const auto snap = pipe.capture_prefix_snapshot();
            check(snap.stages.size() == 1 && !snap.has_mtp, "unexpected stage or MTP state");
            const auto& d = snap.stages.front().draft;
            // Four sliding layers, K and V, eight heads per row. INT8 carries one scale per head.
            const size_t head_bytes = d.layout.int8 ? 128 + sizeof(float) : 128 * sizeof(uint16_t);
            const size_t bytes = size_t(std::min(depth, kWindow)) * 4 * 2 * 8 * head_bytes;
            check(d.layout.pos == depth && d.data.size() == bytes && snap.bytes() > bytes, "snapshot layout");

            append(ids, depth * 5 + suffix, suffix);
            const Probe ref = probe(pipe, ids, depth);
            Tokens churn = ids;
            append(churn, 2342 + suffix, kWindow + 163);
            pipe.prefill_from(churn, int(ids.size()), kChunk, nullptr, false, {}, true);
            pipe.restore_prefix_snapshot(snap);
            const Probe got = probe(pipe, ids, depth);

            check(ref.first == got.first && ref.plan.count == got.plan.count &&
                  ref.plan.tokens == got.plan.tokens && ref.ids == got.ids &&
                  std::memcmp(ref.plan.probs.data(), got.plan.probs.data(), ref.plan.count * sizeof(float)) == 0,
                  "selector or first token differs");
            same(ref.scores, got.scores, ref.scores.size());
            same(ref.target, got.target, vocab);
            for (int j = 0; j < kDraft; ++j) same(ref.draft[j], got.draft[j], vocab);
            ++probes;
            std::printf("depth=%d suffix=%d int8=%d draft_bytes=%zu OK\n", depth, suffix, int(d.layout.int8), bytes);
            std::fflush(stdout);
        }
    }
    std::printf("PASS probes=%d target_logits=%zu draft_logits=%zu\n", probes, probes * vocab, probes * kDraft * vocab);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "DFlash2 prefix test failed: %s\n", e.what());
    return 1;
}
