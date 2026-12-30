// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-wait unfiltered sampling (Moonshot M1): T > 0 with top_k = 0, top_p = 1, min_p = 0 and no
// request-local logit edits used to copy the whole vocabulary row (512 KiB - 1 MiB) to the host and run a
// CPU softmax per token (the #575 cliff). This header wires GpuZeroWaitSamplerDevice's position-keyed
// Coupled Gumbel-Max kernels (xe2_sample_gumbel_argmax_s1/s2) into the serial decode step: two launches
// on the device logits, one 64-byte packet back.
//
// Contract:
//   * Distribution: argmax_i(logit_i / T + g_i), g_i = -log(-log(u_i)) is an exact draw from
//     softmax(logit / T) over the finite logits (the CPU sampler additionally drops weights below
//     exp(-30) ~ 9.4e-14, below FP32 resolution of the normalised mass).
//   * Single unified law & canonical position key: every unfiltered T > 0 draw in a session —
//     first generated token after prefill, serial decode steps, AND speculative verify/bonus rows —
//     uses Coupled Gumbel-Max keyed by (zero_wait_gumbel_key(seed), gen_pos, token_id), where
//     gen_pos = input_pos + 1 is the generated token's absolute sequence index:
//       - First token (last prompt token at n_prompt - 1): gen_pos = n_prompt
//       - Serial decode (cur_tok at pos):                  gen_pos = pos + 1
//       - Speculative verify row r (input at pos + r):     gen_pos = pos + 1 + r
//     Therefore first-token + serial decode and first-token + speculative verify/bonus produce
//     bit-for-bit identical token streams (ndiff = 0) at T > 0 for the same seed and logits.
//   * Every fallback uses the identical CPU formula on the host row (core::coupled_gumbel_argmax), so a
//     device that is missing, disabled (XE_GPU_SAMPLE_DRAW=0) or reports a non-finite row never changes
//     the stream.
//   * Greedy (T = 0) never enters this path: argmax parity is untouched.
//   * XE_ZERO_WAIT_SAMPLER=0 or XE_DISABLE_ZERO_WAIT_SAMPLER=1 restores the legacy mt19937 inverse-CDF
//     law across the entire request (first token, serial decode, and speculative verify/bonus).

#include "env_num.hpp"
#include "gpu_sampler_filter.hpp"
#include "sampling_params.hpp"
#include "xe_core/coupled_gumbel.hpp"
#include "xe_core/step_graph_key.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace xe2 {

// "XeZWGumb": separates the zero-wait key stream from the Muse tree-spec stream keyed by the same seed.
inline constexpr uint64_t kZeroWaitGumbelSalt = 0x58655a5747756d62ULL;

inline constexpr uint64_t zero_wait_gumbel_key(uint64_t seed) noexcept {
    return core::splitmix64(seed ^ kZeroWaitGumbelSalt);
}

// Canonical Coupled Gumbel-Max position keys (generated token's absolute sequence index).
inline constexpr uint64_t zero_wait_first_token_pos(int n_prompt) noexcept {
    return static_cast<uint64_t>(n_prompt);
}

inline constexpr uint64_t zero_wait_gen_pos_from_input(int input_pos) noexcept {
    return static_cast<uint64_t>(input_pos) + 1ULL;
}

// Default on; XE_ZERO_WAIT_SAMPLER=0 or XE_DISABLE_ZERO_WAIT_SAMPLER=1 is the rollback switch.
inline bool zero_wait_sampler_enabled() {
    if (env_int("XE_DISABLE_ZERO_WAIT_SAMPLER", 0, 0, 1) != 0) return false;
    return env_int("XE_ZERO_WAIT_SAMPLER", 1, 0, 1) != 0;
}

// Exactly the settings where the legacy path draws from the whole vocabulary row without any truncation
// and without request-local logit edits (penalties, logit_bias, suppressed token, grammar, logprobs).
inline bool zero_wait_unfiltered_eligible(const SamplingParams& sp, bool structured) noexcept {
    if (structured || !(sp.temperature > 0.0f)) return false;
    if (!std::isfinite(1.0f / sp.temperature)) return false; // denormal T: the CPU sampler goes greedy
    return sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f && !sp.has_penalties() &&
           !sp.reports_logprobs() && sp.suppressed_token_id < 0;
}

// Engine-side shape guard: either a single device holds the whole fp32 vocabulary row in d_logits_,
// or a multi-GPU group (Qwen4TPGroup / Qwen4PPGroup / Qwen4EPGroup) exposes a rank-0 / final-stage
// full-vocab device logits path via zero_wait_device_ready() + zero_wait_device_logits(rows).
template <class Engine>
bool engine_zero_wait_logits_ok(const Engine& engine) noexcept {
    if constexpr (requires { engine.zero_wait_device_ready(); }) {
        return engine.zero_wait_device_ready();
    } else if constexpr (requires { engine.d_logits_; engine.l0_; }) {
        if (!engine.d_logits_) return false;
        if constexpr (requires { engine.tp_size_; }) {
            if (engine.tp_size_ != 1) return false;
        }
        if constexpr (requires { engine.shard_.size; }) {
            if (engine.shard_.size != 1) return false;
        }
        if constexpr (requires { engine.peers_; }) {
            if (!engine.peers_.empty()) return false;
        }
        if constexpr (requires { engine.vocab_local_; engine.cfg_.vocab_size; }) {
            if (engine.vocab_local_ != engine.cfg_.vocab_size) return false;
        }
        if constexpr (requires { engine.exl3_deferred_softcap(); }) {
            if (engine.exl3_deferred_softcap()) return false;
        }
        return true;
    }
    return false;
}

// Host fallback with the device formula (lowest token id wins ties; no finite logit -> token 0, as the
// CPU sampler's build_dist does).
inline int zero_wait_gumbel_host(const float* logits, int vocab, float temperature, uint64_t key,
                                 uint64_t abs_pos) noexcept {
    if (!logits || vocab <= 0 || !(temperature > 0.0f)) return 0;
    const core::CoupledGumbelPick pick =
        core::coupled_gumbel_argmax(logits, vocab, 1.0f / temperature, key, abs_pos);
    return std::isfinite(pick.score) ? pick.token_id : 0;
}

inline bool zero_wait_packet_ok(const core::XeSamplerOutDev& p, int vocab) noexcept {
    return p.flags == 0u && p.token_id >= 0 && p.token_id < vocab && std::isfinite(p.row_max);
}

struct ZeroWaitSamplerStats {
    uint64_t device_rows = 0;     // rows answered by the 64 B packet
    uint64_t host_fallbacks = 0;  // rows that needed the full host row
    uint64_t d2h_bytes = 0;       // bytes the sampler copied to the host
};

// One serial row (row 0 of the latest LM-head result). `sync` must retire the immediate list (the packet
// copy); `read_full_row(std::vector<float>&)` must fill the full fp32 row on the host (D2H + sync).
template <class Dev, class SyncFn, class ReadRowFn>
int zero_wait_sample_unfiltered_row(Dev* dev, const void* d_logits, int vocab, int row_stride,
                                    float temperature, uint64_t key, uint64_t abs_pos, SyncFn&& sync,
                                    ReadRowFn&& read_full_row, std::vector<float>& host_row,
                                    ZeroWaitSamplerStats* stats = nullptr) {
    if (dev && dev->available() &&
        dev->enqueue_coupled_gumbel_rows(d_logits, 1, vocab, row_stride, temperature, key, abs_pos)) {
        dev->enqueue_readback_packets(1);
        sync();
        if (stats) stats->d2h_bytes += sizeof(core::XeSamplerOutDev);
        const core::XeSamplerOutDev& p = dev->host_packets()[0];
        if (zero_wait_packet_ok(p, vocab)) {
            if (stats) ++stats->device_rows;
            return p.token_id;
        }
    }
    if ((int)host_row.size() < vocab) host_row.resize((size_t)vocab);
    read_full_row(host_row);
    if (stats) {
        ++stats->host_fallbacks;
        stats->d2h_bytes += (uint64_t)vocab * sizeof(float);
    }
    return zero_wait_gumbel_host(host_row.data(), vocab, temperature, key, abs_pos);
}

// Multi-row form (verify rows m = 0..rows-1 at positions base_pos + m), for engines that verify with
// coupled draws. Rows whose packet is not usable are recomputed from the full host rows.
template <class Dev, class SyncFn, class ReadRowsFn>
void zero_wait_sample_unfiltered_rows(Dev* dev, const void* d_logits, int rows, int vocab, int row_stride,
                                      float temperature, uint64_t key, uint64_t base_pos, SyncFn&& sync,
                                      ReadRowsFn&& read_rows, std::vector<float>& host_rows,
                                      int* out_tokens, ZeroWaitSamplerStats* stats = nullptr) {
    if (rows <= 0 || !out_tokens) return;
    bool need_host = true;
    if (dev && dev->available() && rows <= dev->max_rows() &&
        dev->enqueue_coupled_gumbel_rows(d_logits, rows, vocab, row_stride, temperature, key, base_pos)) {
        dev->enqueue_readback_packets(rows);
        sync();
        if (stats) stats->d2h_bytes += (uint64_t)rows * sizeof(core::XeSamplerOutDev);
        need_host = false;
        for (int m = 0; m < rows; ++m) {
            const core::XeSamplerOutDev& p = dev->host_packets()[m];
            if (!zero_wait_packet_ok(p, vocab)) { need_host = true; break; }
            out_tokens[m] = p.token_id;
        }
        if (!need_host && stats) stats->device_rows += (uint64_t)rows;
    }
    if (!need_host) return;
    if (host_rows.size() < (size_t)rows * (size_t)vocab) host_rows.resize((size_t)rows * (size_t)vocab);
    read_rows(host_rows, rows);
    for (int m = 0; m < rows; ++m) {
        out_tokens[m] = zero_wait_gumbel_host(host_rows.data() + (size_t)m * (size_t)vocab, vocab, temperature,
                                              key, base_pos + (uint64_t)m);
    }
    if (stats) {
        stats->host_fallbacks += (uint64_t)rows;
        stats->d2h_bytes += (uint64_t)rows * (uint64_t)vocab * sizeof(float);
    }
}

// Builds the device for an engine (or multi-GPU group) that owns xe2_ops (mod_ops_/mod_xe2_ + optional
// decode128 twin). Returns nullptr when the engine shape cannot use it; the caller then always runs the
// identical CPU Coupled Gumbel-Max formula on host logits.
template <class Runtime, class Module, class Engine>
std::unique_ptr<GpuZeroWaitSamplerDevice<Runtime, Module>> make_engine_zero_wait_sampler(Engine& engine,
                                                                                         int max_rows = 8) {
    using DevT = GpuZeroWaitSamplerDevice<Runtime, Module>;
    if (!engine_zero_wait_logits_ok(engine)) return nullptr;
    std::unique_ptr<DevT> dev;
    if constexpr (requires { engine.zero_wait_l0(); engine.zero_wait_mod_ops(); engine.zero_wait_mod_ops_128(); }) {
        dev = std::make_unique<DevT>(engine.zero_wait_l0(), engine.zero_wait_mod_ops(),
                                     engine.zero_wait_mod_ops_128(), max_rows);
    } else {
        Module m128{};
        if constexpr (requires { engine.mod_ops_128_; }) m128 = engine.mod_ops_128_;
        else if constexpr (requires { engine.mod_xe2_128_; }) m128 = engine.mod_xe2_128_;
        if constexpr (requires { engine.l0_; engine.mod_ops_; }) {
            dev = std::make_unique<DevT>(engine.l0_, engine.mod_ops_, m128, max_rows);
        } else if constexpr (requires { engine.l0_; engine.mod_xe2_; }) {
            dev = std::make_unique<DevT>(engine.l0_, engine.mod_xe2_, m128, max_rows);
        }
    }
    if (dev && !dev->available()) dev.reset();
    return dev;
}

// Multi-row decode/verify sampler for any engine or multi-GPU group with read_all_logits():
// runs the 64 B/row GPU packet path when `dev` exists and device logits are available, else the
// bit-identical host Coupled Gumbel-Max formula at positions base_pos + 0 .. base_pos + rows - 1.
template <class Dev, class Engine>
void engine_zero_wait_sample_rows(Engine& engine, Dev* dev, int rows, int vocab, float temperature, uint64_t key,
                                  uint64_t base_pos, std::vector<float>& host_rows, int* out_tokens,
                                  ZeroWaitSamplerStats* stats = nullptr) {
    auto read_rows = [&](std::vector<float>& dst, int r) { engine.read_all_logits(dst.data(), r); };
    if constexpr (requires { engine.zero_wait_device_logits(rows); engine.zero_wait_l0().sync(); }) {
        const void* d_lg = (dev && dev->available() && rows <= dev->max_rows())
                               ? engine.zero_wait_device_logits(rows)
                               : nullptr;
        zero_wait_sample_unfiltered_rows(d_lg ? dev : static_cast<Dev*>(nullptr), d_lg, rows, vocab, vocab,
                                         temperature, key, base_pos, [&] { engine.zero_wait_l0().sync(); },
                                         read_rows, host_rows, out_tokens, stats);
    } else if constexpr (requires { engine.d_logits_; engine.l0_.sync(); }) {
        zero_wait_sample_unfiltered_rows(dev, engine.d_logits_, rows, vocab, vocab, temperature, key, base_pos,
                                         [&] { engine.l0_.sync(); }, read_rows, host_rows, out_tokens, stats);
    } else {
        zero_wait_sample_unfiltered_rows(static_cast<Dev*>(nullptr), nullptr, rows, vocab, vocab, temperature,
                                         key, base_pos, [] {}, read_rows, host_rows, out_tokens, stats);
    }
}

// Serial decode row for any engine or multi-GPU group with read_all_logits(): 64 B GPU packet when
// available, else the identical host formula. Same token either way.
template <class Dev, class Engine>
int engine_zero_wait_sample_last_row(Engine& engine, Dev* dev, int vocab, float temperature, uint64_t key,
                                     uint64_t abs_pos, std::vector<float>& host_row,
                                     ZeroWaitSamplerStats* stats = nullptr) {
    int out_tok = 0;
    engine_zero_wait_sample_rows(engine, dev, 1, vocab, temperature, key, abs_pos, host_row, &out_tok, stats);
    return out_tok;
}

} // namespace xe2
