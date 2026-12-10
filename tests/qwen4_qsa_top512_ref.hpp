// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU reference and adversarial score rows for the QSA top-512 selector
// (kernels/qwen4_ops.cl: qwen4_qsa_topk512_hist + qwen4_qsa_topk512_select).
// Used by tests/test_qwen4_qsa_top512_cpu.cpp and the GPU test tests/test_qwen4_qsa_top512.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace qsa_ref {

constexpr int kTop = 512;
constexpr int kCand = 2048;  // SLM candidate bound of the select kernel
constexpr int kWholeRow = 4096;  // rows up to this many groups sit whole in the select kernel's SLM

using Selection = std::array<int, kTop>;

// Key order: the score's IEEE-754 bits as uint32, with every sign-bit word ranked as +0.0 (key 0).
// Real indexer scores are ReLU sums with sign bit 0, so on them the key is the raw bit pattern.
inline uint32_t key(uint32_t bits) { return (bits & 0x80000000u) ? 0u : bits; }

inline int comp_groups(int position) { return (position + 1) >> 2; }

// Contract: the kTop groups with the largest keys (equal keys: smaller group index first), in ascending
// group order. Rows with comp_g <= kTop select 0..comp_g-1 and pad with -1.
inline Selection top512_spec(const uint32_t* row, int comp_g) {
    Selection out;
    out.fill(-1);
    if (comp_g <= kTop) {
        for (int i = 0; i < std::max(comp_g, 0); ++i) out[i] = i;
        return out;
    }
    std::vector<int> idx(comp_g);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return key(row[a]) > key(row[b]); });
    std::sort(idx.begin(), idx.begin() + kTop);
    std::copy(idx.begin(), idx.begin() + kTop, out.begin());
    return out;
}

// Which branch of the select kernel a row takes.
enum class Path { Short, WholeRow, SlmLevel0, SlmLevel1, SlmLevel2, SlmExact, StreamTies };

inline const char* path_name(Path p) {
    switch (p) {
        case Path::Short: return "short";
        case Path::WholeRow: return "whole-row-slm";
        case Path::SlmLevel0: return "slm-after-11bit";
        case Path::SlmLevel1: return "slm-after-21bit";
        case Path::SlmLevel2: return "slm-after-31bit";
        case Path::SlmExact: return "slm-exact";
        case Path::StreamTies: return "stream-ties";
    }
    return "?";
}

struct Find { uint32_t bin = 0, above = 0, ge = 0; };

// Descending scan of a histogram: the bin where the running count from the top first reaches `need`.
inline Find find_desc(const std::vector<uint32_t>& hist, uint32_t need) {
    uint32_t cur = 0;
    for (int b = (int)hist.size() - 1; b >= 0; --b) {
        if (cur + hist[b] >= need) return {(uint32_t)b, cur, cur + hist[b]};
        cur += hist[b];
    }
    throw std::logic_error("histogram holds fewer entries than need");
}

// Step-for-step model of the select kernel's radix levels, candidate bound and emission order. It must agree
// with top512_spec on every row; the CPU test checks that, the GPU test checks the kernel against the spec.
inline Selection top512_radix_model(const uint32_t* row, int comp_g, Path* path = nullptr) {
    if (comp_g <= kTop) {
        if (path) *path = Path::Short;
        return top512_spec(row, comp_g);
    }
    std::vector<uint32_t> hist(2048, 0);
    for (int g = 0; g < comp_g; ++g) ++hist[key(row[g]) >> 20];
    Find f = find_desc(hist, kTop);
    uint32_t prefix = f.bin << 20, above = f.above, n_ge = f.ge;
    int level = 1;
    auto level_shift = [](int l) { return l == 1 ? 10 : 0; };
    auto level_mask = [](int l) { return l == 1 ? 0xFFF00000u : 0xFFFFFC00u; };
    const bool whole = comp_g <= kWholeRow;
    while (!whole && n_ge > (uint32_t)kCand && level <= 2) {
        std::vector<uint32_t> h(1024, 0);
        for (int g = 0; g < comp_g; ++g) {
            const uint32_t k = key(row[g]);
            if ((k & level_mask(level)) == prefix) ++h[(k >> level_shift(level)) & 0x3FFu];
        }
        f = find_desc(h, kTop - above);
        prefix |= f.bin << level_shift(level);
        n_ge = above + f.ge;
        above += f.above;
        ++level;
    }
    Selection out;
    out.fill(-1);
    if (whole || n_ge <= (uint32_t)kCand) {
        // Rows of <= kWholeRow groups sit whole in SLM, keys below the prefix included; longer rows keep key >= prefix.
        if (path) *path = whole ? Path::WholeRow : level == 1 ? Path::SlmLevel0 : level == 2 ? Path::SlmLevel1 : Path::SlmLevel2;
        std::vector<std::pair<uint32_t, int>> cand;  // ascending group order
        for (int g = 0; g < comp_g; ++g)
            if (whole || key(row[g]) >= prefix) cand.push_back({key(row[g]), g});
        if (!whole && cand.size() != n_ge) throw std::logic_error("candidate count differs from histogram count");
        for (; level <= 2; ++level) {
            std::vector<uint32_t> h(1024, 0);
            for (const auto& [k, g] : cand)
                if ((k & level_mask(level)) == prefix) ++h[(k >> level_shift(level)) & 0x3FFu];
            f = find_desc(h, kTop - above);
            prefix |= f.bin << level_shift(level);
            above += f.above;
        }
        const uint32_t need = kTop - above;
        uint32_t eq = 0;
        int o = 0;
        for (const auto& [k, g] : cand) {
            const bool sel = k > prefix || (k == prefix && eq < need);
            eq += (k == prefix);
            if (sel) out.at(o++) = g;
        }
        if (o != kTop) throw std::logic_error("emitted count != 512");
        return out;
    }
    if (path) *path = Path::StreamTies;
    const uint32_t need = kTop - above;
    uint32_t eq = 0;
    int o = 0;
    for (int g = 0; g < comp_g; ++g) {
        const uint32_t k = key(row[g]);
        const bool sel = k > prefix || (k == prefix && eq < need);
        eq += (k == prefix);
        if (sel) out.at(o++) = g;
    }
    if (o != kTop) throw std::logic_error("emitted count != 512");
    return out;
}

// True when every word in [0, comp_g) has sign bit 0: the rows the indexer score kernels can produce.
inline bool row_is_clean(const uint32_t* row, int comp_g) {
    for (int g = 0; g < comp_g; ++g)
        if (row[g] & 0x80000000u) return false;
    return true;
}

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Adversarial row shapes. Each fills row[0, comp_g) only.
enum class Shape {
    AllZero, AllEqual, FewValues, Uniform, ReluSum, OneBin11, OneBin21, TieAt512, TieAt512Huge,
    PositiveNaNInf, Subnormal, Descending, Ascending, SignPoison, SignPoisonMostly, kCount
};

inline const char* shape_name(Shape s) {
    static const char* names[] = {"all-zero", "all-equal", "few-values", "uniform", "relu-sum", "one-11bit-bin",
                                  "one-21bit-prefix", "tie-at-512", "tie-at-512-huge", "pos-nan-inf", "subnormal",
                                  "descending", "ascending", "sign-poison", "sign-poison-mostly"};
    return names[(int)s];
}

inline bool shape_is_clean(Shape s) { return s != Shape::SignPoison && s != Shape::SignPoisonMostly; }

inline void fill_row(uint32_t* row, int comp_g, Shape shape, std::mt19937& prng) {
    std::uniform_real_distribution<float> uni(0.0f, 4.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    auto u32 = [&]() { return (uint32_t)prng(); };
    switch (shape) {
        case Shape::AllZero:
            for (int g = 0; g < comp_g; ++g) row[g] = 0u;
            break;
        case Shape::AllEqual: {
            const uint32_t v = f2u(0.75f);
            for (int g = 0; g < comp_g; ++g) row[g] = v;
            break;
        }
        case Shape::FewValues:
            for (int g = 0; g < comp_g; ++g) row[g] = f2u((float)(u32() % 5u) * 0.25f);
            break;
        case Shape::Uniform:
            for (int g = 0; g < comp_g; ++g) row[g] = f2u(uni(prng));
            break;
        case Shape::ReluSum:
            // Four heads of ReLU(q.k) summed and scaled like qwen4_qsa_indexer_score_f32; heavy mass at 0.
            for (int g = 0; g < comp_g; ++g) {
                float s = 0.0f;
                for (int h = 0; h < 4; ++h) s += std::max(0.0f, 3.0f * gauss(prng) - 1.0f);
                row[g] = f2u(s * 0.08838834764831845f);
            }
            break;
        case Shape::OneBin11:
            // Every key shares the top 11 bits (1.0 <= x < 1.125): forces the level-1 row histogram.
            for (int g = 0; g < comp_g; ++g) row[g] = 0x3F800000u | (u32() & 0x000FFFFFu);
            break;
        case Shape::OneBin21:
            // Every key shares the top 21 bits: forces the level-2 row histogram; low 10 bits random (many ties).
            for (int g = 0; g < comp_g; ++g) row[g] = 0x3F800000u | (u32() & 0x3FFu);
            break;
        case Shape::TieAt512: {
            // 400 large unique keys, then 300 copies of the 512th key spread over the row, rest small.
            for (int g = 0; g < comp_g; ++g) row[g] = f2u(0.01f * uni(prng));
            std::vector<int> pos(comp_g);
            std::iota(pos.begin(), pos.end(), 0);
            std::shuffle(pos.begin(), pos.end(), prng);
            for (int i = 0; i < std::min(400, comp_g); ++i) row[pos[i]] = f2u(2.0f + (float)i);
            for (int i = 400; i < std::min(700, comp_g); ++i) row[pos[i]] = f2u(1.5f);
            break;
        }
        case Shape::TieAt512Huge: {
            // 300 large keys, all others tie: more than 2048 groups equal to the exact 512th key.
            for (int g = 0; g < comp_g; ++g) row[g] = f2u(1.0f);
            for (int i = 0; i < std::min(300, comp_g); ++i) row[(int)(u32() % (uint32_t)comp_g)] = f2u(5.0f + (float)(u32() % 7u));
            break;
        }
        case Shape::PositiveNaNInf:
            for (int g = 0; g < comp_g; ++g) {
                const uint32_t r = u32() % 16u;
                row[g] = r == 0 ? 0x7FC00000u : r == 1 ? 0x7F800000u : r == 2 ? (0x7F800001u + (u32() & 0x3FFFFFu))
                                                                     : f2u(uni(prng));
            }
            break;
        case Shape::Subnormal:
            for (int g = 0; g < comp_g; ++g) row[g] = (u32() % 4u == 0) ? f2u(uni(prng)) : (u32() & 0x007FFFFFu);
            break;
        case Shape::Descending:
            for (int g = 0; g < comp_g; ++g) row[g] = f2u((float)(comp_g - g));
            break;
        case Shape::Ascending:
            for (int g = 0; g < comp_g; ++g) row[g] = f2u((float)g);
            break;
        case Shape::SignPoison:
            // Scratch words with the sign bit set (-0.0, negative NaN, all-ones, negative finite) among real scores.
            for (int g = 0; g < comp_g; ++g) {
                const uint32_t r = u32() % 8u;
                row[g] = r == 0 ? 0x80000000u : r == 1 ? 0xFFFFFFFFu : r == 2 ? 0xFFC00000u
                       : r == 3 ? (f2u(uni(prng)) | 0x80000000u) : f2u(uni(prng));
            }
            break;
        case Shape::SignPoisonMostly:
            // Fewer than 512 clean scores: sign-bit words (key 0) must fill the rest by group index.
            for (int g = 0; g < comp_g; ++g) row[g] = (u32() % 64u == 0) ? f2u(uni(prng)) : (0x80000000u | u32());
            break;
        case Shape::kCount:
            break;
    }
}

}  // namespace qsa_ref
