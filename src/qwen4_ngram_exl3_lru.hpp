// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Supporting primitives for exl3_ngram_trellis sidecars (Qwen3.8-Flash-Next PLE):
//   1. Exl3PleLruCache: bounded, lock-sharded 8-way set-associative exact LRU cache of raw
//      trellis rows keyed by (head, row_id), with zero heap allocations after init().
//   2. Bit-exact 0-ULP scalar / AVX2 / AVX-512 tail-biting mul1 ring decoders.

#include "qwen4_exl3.hpp"
#include "qwen4_ngram.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace xe2 {

class Exl3PleLruCache {
public:
    static constexpr size_t kWays = 8;
    static constexpr size_t kShards = 64;
    static constexpr uint64_t kMaxRowId = (uint64_t{1} << 60) - 2;

    void reset() {
        keys_.clear();
        keys_.shrink_to_fit();
        ranks_.clear();
        ranks_.shrink_to_fit();
        vals_.clear();
        vals_.shrink_to_fit();
        num_sets_ = 0;
        row_bytes_ = 0;
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
    }

    void init_sets(size_t num_sets, size_t row_bytes) {
        reset();
        if (num_sets == 0 || row_bytes == 0) return;
        num_sets_ = num_sets;
        row_bytes_ = row_bytes;
        const size_t total_slots = num_sets_ * kWays;
        keys_.assign(total_slots, 0);
        ranks_.resize(total_slots);
        for (size_t s = 0; s < num_sets_; ++s) {
            for (size_t w = 0; w < kWays; ++w) ranks_[s * kWays + w] = (uint8_t)w;
        }
        vals_.assign(total_slots * row_bytes_, 0);
    }

    void init_bytes(size_t budget_bytes, size_t row_bytes) {
        if (budget_bytes == 0 || row_bytes == 0) {
            reset();
            return;
        }
        const size_t bytes_per_slot = sizeof(uint64_t) + sizeof(uint8_t) + row_bytes;
        const size_t sets = budget_bytes / (kWays * bytes_per_slot);
        init_sets(std::max<size_t>(1, sets), row_bytes);
    }

    bool enabled() const noexcept { return num_sets_ != 0; }
    size_t num_sets() const noexcept { return num_sets_; }
    size_t num_slots() const noexcept { return num_sets_ * kWays; }
    size_t memory_bytes() const noexcept {
        return keys_.size() * sizeof(uint64_t) + ranks_.size() * sizeof(uint8_t) + vals_.size();
    }
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }

    bool get(int head, uint64_t row_id, uint8_t* out_raw) const noexcept {
        if (num_sets_ == 0 || head < 0 || head >= 16 || row_id > kMaxRowId) return false;
        const uint64_t key = make_key(head, row_id);
        const size_t set = set_index(key);
        const size_t base = set * kWays;
        std::lock_guard<std::mutex> lk(mu_[set & (kShards - 1)]);
        for (size_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == key) {
                promote_locked(base, w);
                std::memcpy(out_raw, vals_.data() + (base + w) * row_bytes_, row_bytes_);
                hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void put(int head, uint64_t row_id, const uint8_t* raw) const noexcept {
        if (num_sets_ == 0 || head < 0 || head >= 16 || row_id > kMaxRowId) return;
        const uint64_t key = make_key(head, row_id);
        const size_t set = set_index(key);
        const size_t base = set * kWays;
        std::lock_guard<std::mutex> lk(mu_[set & (kShards - 1)]);
        size_t victim = kWays;
        size_t lru_way = 0;
        for (size_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == key) {
                promote_locked(base, w);
                std::memcpy(vals_.data() + (base + w) * row_bytes_, raw, row_bytes_);
                return;
            }
            if (victim == kWays && keys_[base + w] == 0) victim = w;
            if (ranks_[base + w] == kWays - 1) lru_way = w;
        }
        if (victim == kWays) victim = lru_way;
        keys_[base + victim] = key;
        promote_locked(base, victim);
        std::memcpy(vals_.data() + (base + victim) * row_bytes_, raw, row_bytes_);
    }

private:
    static uint64_t make_key(int head, uint64_t row_id) noexcept {
        return ((row_id + 1u) << 4) | (uint64_t)(head & 0xFu);
    }

    size_t set_index(uint64_t key) const noexcept {
        const uint64_t h = key * 0x9E3779B97F4A7C15ULL;
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned __int64 hi = 0;
        (void)_umul128(h, static_cast<unsigned __int64>(num_sets_), &hi);
        return static_cast<size_t>(hi);
#else
        return (size_t)(((__uint128_t)h * num_sets_) >> 64);
#endif
    }

    void promote_locked(size_t base, size_t w) const noexcept {
        const uint8_t old_r = ranks_[base + w];
        if (old_r == 0) return;
        for (size_t j = 0; j < kWays; ++j) {
            if (ranks_[base + j] < old_r) ++ranks_[base + j];
        }
        ranks_[base + w] = 0;
    }

    size_t num_sets_ = 0;
    size_t row_bytes_ = 0;
    mutable std::vector<uint64_t> keys_;
    mutable std::vector<uint8_t> ranks_;
    mutable std::vector<uint8_t> vals_;
    mutable std::array<std::mutex, kShards> mu_;
    mutable std::atomic<uint64_t> hits_{0};
    mutable std::atomic<uint64_t> misses_{0};
};

// ---- Bit-exact 0-ULP tail-biting mul1 ring decoders (scalar / AVX2 / AVX-512) ----

__attribute__((optimize("fp-contract=off")))
inline void exl3_ngram_unpack_ring_states(const uint8_t* row, int row_dim, int K, uint16_t* states) noexcept {
    const int stream_bytes = row_dim * K / 8;
    uint8_t pad[260];
    std::memcpy(pad, row + 2, (size_t)stream_bytes);
    pad[stream_bytes] = 0;
    pad[stream_bytes + 1] = 0;
    const uint32_t mask = (1u << K) - 1u;
    auto get_sym = [&](int pos) -> uint32_t {
        const int bp = pos * K;
        uint16_t w = 0;
        std::memcpy(&w, pad + (bp >> 3), 2);
        return ((uint32_t)w >> (bp & 7)) & mask;
    };
    const int warmup = (16 + K - 1) / K;
    uint32_t s = 0;
    for (int t = row_dim - warmup; t < row_dim; ++t) {
        s = ((s << K) | get_sym(t)) & 0xFFFFu;
    }
    for (int i = 0; i < row_dim; ++i) {
        s = ((s << K) | get_sym(i)) & 0xFFFFu;
        states[i] = (uint16_t)s;
    }
}

__attribute__((optimize("fp-contract=off")))
inline void exl3_ngram_decode_raw_scalar(const uint8_t* row, int row_dim, int K,
                                         const float* bias_f32, uint16_t* dst) noexcept {
    const auto& lut = exl3_mul1_lut();
    uint16_t scale_h = 0;
    std::memcpy(&scale_h, row, 2);
    const float scale = exl3_f16_to_f32(scale_h);
    alignas(32) uint16_t states[256];
    exl3_ngram_unpack_ring_states(row, row_dim, K, states);
    for (int i = 0; i < row_dim; ++i) {
        dst[i] = Qwen4NgramTable::f32_to_bf16_rn(lut[states[i]] * scale + bias_f32[i]);
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx512f"), optimize("fp-contract=off")))
inline void exl3_ngram_decode_raw_avx512(const uint8_t* row, int row_dim, int K,
                                         const float* bias_f32, uint16_t* dst) noexcept {
    const auto& lut = exl3_mul1_lut();
    uint16_t scale_h = 0;
    std::memcpy(&scale_h, row, 2);
    const float scale = exl3_f16_to_f32(scale_h);
    alignas(32) uint16_t states[256];
    exl3_ngram_unpack_ring_states(row, row_dim, K, states);
    const __m512 scv = _mm512_set1_ps(scale);
    const __m512i rnd = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    int i = 0;
    for (; i + 16 <= row_dim; i += 16) {
        const __m256i st16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + i));
        const __m512i idx = _mm512_cvtepu16_epi32(st16);
        const __m512 w = _mm512_i32gather_ps(idx, lut.data(), 4);
        const __m512 bv = _mm512_loadu_ps(bias_f32 + i);
        const __m512 v = _mm512_add_ps(_mm512_mul_ps(w, scv), bv);
        const __m512i bits0 = _mm512_castps_si512(v);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits0, 16), one);
        const __m512i bits = _mm512_add_epi32(bits0, _mm512_add_epi32(rnd, lsb));
        const __m256i packed = _mm512_cvtusepi32_epi16(_mm512_srli_epi32(bits, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    for (; i < row_dim; ++i) {
        dst[i] = Qwen4NgramTable::f32_to_bf16_rn(lut[states[i]] * scale + bias_f32[i]);
    }
}

__attribute__((noinline, target("avx2"), optimize("fp-contract=off")))
inline void exl3_ngram_decode_raw_avx2(const uint8_t* row, int row_dim, int K,
                                       const float* bias_f32, uint16_t* dst) noexcept {
    const auto& lut = exl3_mul1_lut();
    uint16_t scale_h = 0;
    std::memcpy(&scale_h, row, 2);
    const float scale = exl3_f16_to_f32(scale_h);
    alignas(32) uint16_t states[256];
    exl3_ngram_unpack_ring_states(row, row_dim, K, states);
    const __m256 scv = _mm256_set1_ps(scale);
    const __m256i rnd = _mm256_set1_epi32(0x7FFF);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    int i = 0;
    for (; i + 8 <= row_dim; i += 8) {
        const __m128i st16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + i));
        const __m256i idx = _mm256_cvtepu16_epi32(st16);
        const __m256 w = _mm256_i32gather_ps(lut.data(), idx, 4);
        const __m256 bv = _mm256_loadu_ps(bias_f32 + i);
        const __m256 v = _mm256_add_ps(_mm256_mul_ps(w, scv), bv);
        const __m256i bits0 = _mm256_castps_si256(v);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits0, 16), one);
        const __m256i bits = _mm256_add_epi32(bits0, _mm256_add_epi32(rnd, lsb));
        const __m256i hi = _mm256_srli_epi32(bits, 16);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(hi, shuf), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(packed));
    }
    for (; i < row_dim; ++i) {
        dst[i] = Qwen4NgramTable::f32_to_bf16_rn(lut[states[i]] * scale + bias_f32[i]);
    }
}

using Exl3NgramDecodeRawFn = void(*)(const uint8_t*, int, int, const float*, uint16_t*) noexcept;
inline Exl3NgramDecodeRawFn exl3_ngram_select_decode_fn() noexcept {
    const char* force_sc = std::getenv("XE_PLE_SCALAR");
    if (force_sc && std::atoi(force_sc) != 0) return &exl3_ngram_decode_raw_scalar;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return &exl3_ngram_decode_raw_avx512;
    if (__builtin_cpu_supports("avx2")) return &exl3_ngram_decode_raw_avx2;
    return &exl3_ngram_decode_raw_scalar;
}

inline const char* exl3_ngram_active_isa_name() noexcept {
    const Exl3NgramDecodeRawFn fn = exl3_ngram_select_decode_fn();
    if (fn == &exl3_ngram_decode_raw_avx512) return "avx512";
    if (fn == &exl3_ngram_decode_raw_avx2) return "avx2";
    return "scalar";
}
#else
inline const char* exl3_ngram_active_isa_name() noexcept { return "scalar"; }
#endif

} // namespace xe2
