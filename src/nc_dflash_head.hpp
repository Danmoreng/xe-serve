// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_flag.hpp"
#include "l0_runtime.hpp"
#include "nc_dflash_layout.hpp"
#include "nc_dflash_selector.hpp"
#include "nemochonk_model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// The selector needs 32 *unfiltered* candidates even for greedy decoding.
// Reuse the shared two-pass exact sampler. Its merge checks the largest
// excluded entry per chunk, refills unsafe lists, and writes the winners
// straight to the pinned readback buffers. No extra D2H dispatches.
class NcDFlashHead {
    using Clock = std::chrono::steady_clock;
    static constexpr int K = nc_dflash_detail::kTop;
    static constexpr int V = nc_dflash_detail::kVocab;
    static constexpr int chunks = (V + 2047) / 2048;
    static constexpr int width = 64;
    static constexpr int capacity = NemoChonkModel::kMaxVerify;
    static_assert(chunks == 128 && width == NemoChonkTopKRow::kShardK && K <= width);
    ze_kernel_handle_t fast1_ = nullptr, fast2_ = nullptr, unchecked_merge_ = nullptr;
    uint64_t checked_ = 0, fallback_ = 0, calls_ = 0;
    double fast_us_ = 0., reference_us_ = 0.;

    void report() const {
        std::fprintf(stderr, "[nc-dflash2-head] calls=%llu checked_rows=%llu fallback_rows=%llu "
                     "ndiff=0 fast_us/call=%.2f reference_us/call=%.2f\n",
                     (unsigned long long)calls_, (unsigned long long)checked_, (unsigned long long)fallback_,
                     fast_us_ / calls_, reference_us_ / calls_);
    }

    // Diagnostic only. Read the *uncorrected* 64th score so the same test as
    // qwen4_topk64_s2_fast counts rows requiring at least one exact refill.
    // Run the previous 32-way sort on the same logits for a bitwise check.
    void audit(L0Runtime& rt, int n, int vocab, int n_chunks, void* logits, void* pv, void* pi, void* wv, void* wi,
               void* ov, void* oi, ze_kernel_handle_t ref1, ze_kernel_handle_t ref2,
               float* values, int* ids) {
        std::array<float, capacity * chunks> witness_v;
        std::array<int, capacity * chunks> witness_i;
        std::array<float, capacity * width> v;
        std::array<int, capacity * width> i;
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.launch(unchecked_merge_, 1, n, 1, 256, 1, 1, pv, pi, ov, oi, n_chunks, width);
        rt.d2h(witness_v.data(), wv, n * n_chunks * sizeof(float));
        rt.d2h(witness_i.data(), wi, n * n_chunks * sizeof(int));
        rt.d2h(v.data(), ov, n * width * sizeof(float));
        rt.d2h(i.data(), oi, n * width * sizeof(int));
        rt.sync();
        for (int r = 0; r < n; ++r) {
            const int last = (r + 1) * width - 1;
            for (int p = r * n_chunks; p < (r + 1) * n_chunks; ++p) {
                if (nc_topk_better(witness_v[p], witness_i[p], v[last], i[last])) {
                    ++fallback_;
                    break;
                }
            }
        }
        // Use the same pinned buffers as the control path for both readbacks.
        std::copy_n(values, n * K, v.data());
        std::copy_n(ids, n * K, i.data());
        const auto start = Clock::now();
        rt.launch(ref1, n_chunks, n, 1, 256, 1, 1, logits, pv, pi, vocab, K, n_chunks);
        rt.launch(ref2, 1, n, 1, 256, 1, 1, pv, pi, ov, oi, n_chunks * K, K, vocab);
        rt.d2h(values, ov, n * K * sizeof(float));
        rt.d2h(ids, oi, n * K * sizeof(int));
        rt.sync();
        reference_us_ += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        for (int p = 0; p < n * K; ++p) {
            if (i[p] != ids[p] || std::bit_cast<uint32_t>(v[p]) != std::bit_cast<uint32_t>(values[p]))
                throw std::runtime_error("NemoChonk DFlash2: fused candidate mismatch at row " +
                                         std::to_string(p / K) + ", rank " + std::to_string(p % K));
        }
        checked_ += n;
        ++calls_;
        if ((calls_ & (calls_ - 1)) == 0) report();
    }

public:
    void init(L0Runtime& rt, ze_module_handle_t q128) {
        const bool check = env_flag_on("XE_NC_DFLASH_HEAD_CHECK");
        const char* raw = std::getenv("XE_NC_DFLASH_FUSED_HEAD");
        const bool explicit_on = raw != nullptr && raw[0] != '\0' && env_bool("XE_NC_DFLASH_FUSED_HEAD");
        const bool want = nc_dflash_default_on("XE_NC_DFLASH_FUSED_HEAD");
        if (!want) {
            if (check) throw std::invalid_argument("XE_NC_DFLASH_HEAD_CHECK requires XE_NC_DFLASH_FUSED_HEAD");
            return;
        }
        fast1_ = rt.try_get_kernel(q128, "qwen4_topk64_s1_fast");
        fast2_ = rt.try_get_kernel(q128, "qwen4_topk64_s2_fast");
        if (!fast1_ || !fast2_) {
            fast1_ = nullptr;
            fast2_ = nullptr;
            if (explicit_on || check)
                throw std::runtime_error("XE_NC_DFLASH_FUSED_HEAD requires qwen4_topk64_s1_fast/s2_fast in qwen4_ops_decode128");
            return;
        }
        if (check) unchecked_merge_ = rt.get_kernel(q128, "qwen4_topk64_s2");
        std::fprintf(stderr, "[nc-dflash2-head] exact top-%d, pinned output, check=%d\n", K, (int)check);
    }
    ~NcDFlashHead() { if (calls_) report(); }
    bool enabled() const { return fast2_ != nullptr; }

    // Scratch is borrowed only during proposal. The target's 128 x 64
    // candidates and 256 argmax slots per row cover the lists and witnesses.
    void collect(L0Runtime& rt, int n, int vocab, int offset, void* logits, void* pv, void* pi,
                 void* wv, void* wi, void* ov, void* oi, ze_kernel_handle_t ref1, ze_kernel_handle_t ref2,
                 float* values, int* ids, std::vector<NemoChonkTopKRow>& out) {
        const int n_chunks = (vocab + 2047) / 2048;
        if (vocab <= 0 || vocab > V || (vocab % 2048) != 0 || (n_chunks % 4) != 0 ||
            offset < 0 || offset + vocab > V || n < 1 || n > capacity || !values || !ids)
            throw std::logic_error("NemoChonk DFlash2: invalid fused head layout");
        Clock::time_point start{};
        if (unchecked_merge_) { rt.sync(); start = Clock::now(); }
        rt.launch(fast1_, n_chunks / 4, n, 1, 64, 1, 1, logits, pv, pi, wv, wi, vocab, n_chunks);
        rt.launch(fast2_, 1, n, 1, 256, 1, 1, pv, pi, wv, wi, logits, values, ids, vocab, n_chunks, K);
        rt.sync();
        if (unchecked_merge_) {
            fast_us_ += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            audit(rt, n, vocab, n_chunks, logits, pv, pi, wv, wi, ov, oi, ref1, ref2, values, ids);
        }
        out.resize((size_t)n);
        for (int r = 0; r < n; ++r) {
            auto& dst = out[(size_t)r];
            dst.count = K;
            std::copy_n(values + r * K, K, dst.val);
            for (int j = 0; j < K; ++j) dst.idx[j] = ids[r * K + j] + offset;
            dst.tail_bound = dst.val[K - 1];
        }
    }
};

} // namespace xe2
