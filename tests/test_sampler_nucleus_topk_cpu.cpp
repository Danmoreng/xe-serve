// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Sampler::sample_nucleus_from_topk draws top-p (top_k = 0) from the GPU top-64 plus the float softmax mass, so the
// full row stays on the GPU unless the draw cannot be proven identical. This test emulates what the GPU returns and
// checks every draw against ReferenceSampler (the full-sort sampler), for many seeds and consecutive draws:
//   - masses: the exact double sum cast to float; an emulated kernel sum (lane-strided float sums, 16-wide
//     butterflies, every weight moved by up to 3 ulp as OpenCL exp may); the double sum moved down and up by 90% of
//     logit_mass_rel_bound;
//   - top-64 tie order: ties by lower id (topk_f32) and by higher id (an order the sampler must not depend on);
//   - rows: sharp to flat Gaussian rows at V = 32768, plateau rows at V = 131072 whose nucleus (65..5,000 tokens)
//     forces the fallback, a weight tie across the 64 boundary (expf(-1e-8f) == 1.0f), an 87-logit row whose true
//     nucleus is 65 tokens while a rounded mass says 64, and rows with NaN / +inf logits.
// A draw may fall back to the full row when it could not be proven (counted); it may never differ.
#include "sampler_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace xe2;

namespace {

int failures = 0;

void check(bool ok, const char* what, long detail) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s (%ld)\n", what, detail);
}

constexpr int K = GpuTop64Mass::K;

#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAsanBuild = true;
#elif defined(__has_feature)
constexpr bool kAsanBuild = __has_feature(address_sanitizer);
#else
constexpr bool kAsanBuild = false;
#endif

// What the reference keeps: the double mass in weight-sorted order and the nucleus size at top_p.
struct RefCut {
    double mass = 0.0;
    int nucleus = 0;
};

RefCut reference_cut(const std::vector<float>& row, const SamplingParams& p) {
    float mx = -INFINITY;
    for (float v : row) if (std::isfinite(v) && v > mx) mx = v;
    const float inv_t = 1.0f / p.temperature, cutoff = mx - 30.0f * p.temperature;
    std::vector<float> w;
    for (float v : row) if (std::isfinite(v) && v > cutoff) w.push_back(std::exp((v - mx) * inv_t));
    std::sort(w.begin(), w.end(), std::greater<float>());
    RefCut r;
    for (float x : w) r.mass += x;
    double cum = 0.0;
    while (r.nucleus < (int)w.size() && cum < (double)p.top_p * r.mass) cum += w[(size_t)r.nucleus++];
    return r;
}

// The top-64 list the GPU kernels return: value descending, ties by lower id (or by higher id when asked).
GpuTop64Mass gpu_top64(const std::vector<float>& row, bool ties_high_first) {
    GpuTop64Mass g{};
    std::vector<int> order(row.size());
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return std::isnan(row[(size_t)i]) ? -INFINITY : row[(size_t)i]; };
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        return key(a) != key(b) ? key(a) > key(b) : (ties_high_first ? a > b : a < b);
    });
    for (int i = 0; i < K; ++i) { g.val[i] = row[(size_t)order[(size_t)i]]; g.idx[i] = order[(size_t)i]; }
    for (float v : row) g.row_has_nan |= std::isnan(v);
    return g;
}

float butterfly16(const float* x) {
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = x[i];
    for (int off = 1; off < 16; off *= 2) {
        float b[16];
        for (int j = 0; j < 16; ++j) b[j] = a[j] + a[j ^ off];
        for (int j = 0; j < 16; ++j) a[j] = b[j];
    }
    return a[0];
}

// logit_mass_f32_stage1/2 in float, with every weight moved by a random 0..3 ulp (OpenCL exp is within 3 ulp).
float emulated_gpu_mass(const std::vector<float>& row, const SamplingParams& p, std::mt19937& g) {
    constexpr int nwg = GpuTop64Mass::kMassWorkGroups;
    float mx = -INFINITY;
    for (float v : row) if (std::isfinite(v) && v > mx) mx = v;
    const float inv_t = 1.0f / p.temperature, cutoff = mx - 30.0f * p.temperature;
    std::uniform_int_distribution<int> ulps(-3, 3);
    std::vector<float> lane((size_t)nwg * 256, 0.0f);
    for (size_t i = 0; i < row.size(); ++i) {
        const float v = row[i];
        if (!(std::isfinite(v) && v > cutoff)) continue;
        float w = std::exp((v - mx) * inv_t);
        for (int k = ulps(g); k != 0; k += k > 0 ? -1 : 1) w = std::nextafter(w, k > 0 ? 2.0f : 0.0f);
        lane[i % lane.size()] += w;
    }
    std::vector<float> part((size_t)nwg);
    for (int wg = 0; wg < nwg; ++wg) {
        float sg[16];
        for (int s = 0; s < 16; ++s) sg[s] = butterfly16(&lane[(size_t)wg * 256 + (size_t)s * 16]);
        part[(size_t)wg] = butterfly16(sg);
    }
    float l2[256] = {};
    for (int i = 0; i < nwg; ++i) l2[i] = part[(size_t)i];
    float sg[16];
    for (int s = 0; s < 16; ++s) sg[s] = butterfly16(l2 + 16 * s);
    return butterfly16(sg);
}

struct Counts {
    long rows = 0, draws = 0, accepted = 0, fallbacks = 0, fit_fallbacks = 0;
    int min_wide = 1 << 30, max_wide = 0;
};

// One speculative round per seed: a proposal from the certified row, then its verification against the same row. Both must
// match sample_with_probs / verify_draft_token_dist on the full row in tokens, probabilities and RNG state. `s1` is the
// second --tp 2 shard or null.
void check_spec_row(const std::vector<float>& row, const std::vector<float>& draft_row, const GpuTop64Mass& s0, int V0,
                    const GpuTop64Mass* s1, int V1, SamplingParams p, uint64_t seed, const char* what) {
    const int V = (int)row.size();
    Sampler full(seed), top(seed);
    std::vector<int> fi, ti;
    std::vector<float> fp, tp;
    int tt = -1;
    const int ft = full.sample_with_probs(row.data(), V, p, fi, fp);
    if (!top.sample_nucleus_with_probs(s0, V0, s1, V1, p, ti, tp, tt)) tt = top.sample_with_probs(row.data(), V, p, ti, tp);
    check(tt == ft && ti == fi && tp == fp, what, (long)seed);
    // A proposal from another distribution, so that acceptance, rejection and the residual draw all occur.
    std::vector<int> qi;
    std::vector<float> qp;
    Sampler q(seed + 17);
    const int spec_rounds = kAsanBuild ? 2 : 4;
    for (int round = 0; round < spec_rounds; ++round) {
        const int d = q.sample_with_probs(draft_row.data(), V, p, qi, qp);
        int fr = -1, tr = -1;
        bool ta = false;
        const bool fa = full.verify_draft_token_dist(row.data(), V, d, qi.data(), qp.data(), (int)qi.size(), p, fr);
        if (!top.verify_draft_nucleus(s0, V0, s1, V1, p, d, qi.data(), qp.data(), (int)qi.size(), ta, tr)) {
            ta = top.verify_draft_token_dist(row.data(), V, d, qi.data(), qp.data(), (int)qi.size(), p, tr);
        }
        check(ta == fa && (fa || tr == fr), what, (long)seed * 10 + round);
    }
    check(top.sample_one(row.data(), V, p) == full.sample_one(row.data(), V, p), "same RNG state after a speculative round", (long)seed);
}

std::vector<float> perturbed(const std::vector<float>& row) {
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> out(row);
    for (auto& v : out) v += nd(rng);
    return out;
}

// Every mass variant and tie order, `draws` consecutive draws per seed, each compared with the reference draw.
void check_row(const std::vector<float>& row, SamplingParams p, int seeds, int draws, std::mt19937& gen, Counts& c,
               const char* what) {
    const int V = (int)row.size();
    if (kAsanBuild && V >= 4096) {
        seeds = std::min(seeds, 2);
        draws = std::min(draws, 2);
    }
    const RefCut ref = reference_cut(row, p);
    const bool fits = ref.nucleus <= K;
    if (!fits) { c.min_wide = std::min(c.min_wide, ref.nucleus); c.max_wide = std::max(c.max_wide, ref.nucleus); }
    ++c.rows;
    const double err = logit_mass_rel_bound(V);
    const std::vector<float> draft_row = perturbed(row);
    for (int ties_high = 0; ties_high < 2; ++ties_high) {
        GpuTop64Mass base = gpu_top64(row, ties_high != 0);
        std::vector<float> masses = {(float)ref.mass, emulated_gpu_mass(row, p, gen), (float)(ref.mass * (1.0 - 0.9 * err)),
                                     (float)(ref.mass * (1.0 + 0.9 * err))};
        for (size_t mi = 0; mi < masses.size(); ++mi) {
            GpuTop64Mass g = base;
            g.mass = masses[mi];
            for (int seed = 0; seed < seeds; ++seed) {
                p.seed = (uint64_t)seed;
                ReferenceSampler full(p, {});
                Sampler top((uint64_t)seed);
                for (int d = 0; d < draws; ++d) {
                    const int want = full.sample_one(row.data(), V, p);
                    int got = -1;
                    const bool ok = top.sample_nucleus_from_topk(g, V, p, got);
                    if (ok) {
                        ++c.accepted;
                        check(fits, what, ref.nucleus);  // accepted only when the nucleus lies in the 64
                    } else {
                        ++c.fallbacks;
                        c.fit_fallbacks += fits;
                        got = top.sample_one(row.data(), V, p);  // the caller's fallback
                    }
                    if (got != want) {
                        check(false, what, seed);
                    }
                    ++c.draws;
                }
                if (!kAsanBuild || (ties_high == 0 && mi == 1 && seed == 0)) {
                    check_spec_row(row, draft_row, g, V, nullptr, 0, p, (uint64_t)seed, "speculative round from the top-64");
                }
            }
        }
    }
}

void report(const char* name, const Counts& c) {
    std::printf("%s: %ld rows, %ld draws identical to the full-sort sampler (%ld from the top-64, %ld full-row "
                "fallbacks, %ld of them where the nucleus fit)", name, c.rows, c.draws, c.accepted, c.fallbacks,
                c.fit_fallbacks);
    if (c.max_wide > 0) std::printf("; wide nucleus sizes %d..%d", c.min_wide, c.max_wide);
    std::printf("\n");
}

}  // namespace

int main() {
    std::mt19937 gen(20261210);
    SamplingParams card;
    card.temperature = 1.0f; card.top_p = 0.95f; card.top_k = 0;

    // Row shapes from sharp (nucleus of 1-3 tokens) to flat (nucleus of thousands), plus exact ties at the top.
    Counts grid;
    {
        constexpr int V = 32768;
        const int grid_reps = kAsanBuild ? 1 : 3;
        for (float scale : {12.0f, 8.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f}) {
            for (int rep = 0; rep < grid_reps; ++rep) {
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> row(V);
                for (auto& v : row) v = nd(gen) * scale;
                if (rep == grid_reps - 1) { row[77] = row[5000] = row[30000] = 9.0f * scale; }  // three-way tie for the maximum
                for (float tp : {0.95f, 0.8f}) {
                    SamplingParams p = card;
                    p.top_p = tp;
                    check(Sampler::nucleus_from_topk_ok(p), "card settings are eligible", 0);
                    check_row(row, p, 3, 4, gen, grid, "gaussian row: same token as the full-sort sampler");
                }
            }
        }
    }
    check(grid.accepted > grid.draws / 2, "most fitting rows draw from the top-64", grid.accepted);

    // Fallback rows at the NemotronH vocabulary: a plateau of P tokens with logits in [0, 1) over a background whose
    // mass is about 2% of the plateau's, so the nucleus is a little below P; quantized plateaus add ties at the cut.
    Counts wide;
    {
        constexpr int V = 131072;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::uniform_int_distribution<int> pick(0, V - 1);
        const int wide_reps = kAsanBuild ? 1 : 2;
        for (int plateau : {72, 80, 100, 400, 1000, 2500, 5300}) {
            for (int rep = 0; rep < wide_reps; ++rep) {
                const float sigma = 1.5f;
                const float mu = std::log(0.02f * 1.72f * (float)plateau / (float)(V - plateau)) - 0.5f * sigma * sigma;
                std::normal_distribution<float> bg(mu, sigma);
                std::vector<float> row(V);
                for (auto& v : row) v = bg(gen);
                for (int i = 0; i < plateau; ++i) {
                    const float u = ud(gen);
                    row[(size_t)pick(gen)] = rep == 1 ? std::round(u * 8.0f) / 8.0f : u;
                }
                check_row(row, card, 2, 2, gen, wide, "plateau row: same token as the full-sort sampler");
            }
        }
    }
    check(wide.accepted == 0, "plateau rows never draw from the top-64", wide.accepted);
    check(wide.min_wide >= 65 && wide.min_wide <= 80 && wide.max_wide >= 4500 && wide.max_wide <= 5000,
          "plateau rows span nucleus sizes 65..5000", wide.min_wide * 100000L + wide.max_wide);

    // Review reproducer 1: token 0 has logit -1e-8, tokens 1..64 have 0; all 65 weigh exactly 1.0f, so the reference
    // keeps token 0 first (lowest id) although it is not in the logit top-64.
    Counts tie;
    {
        std::vector<float> row(65, 0.0f);
        row[0] = -1e-8f;
        check(std::exp(row[0]) == 1.0f, "the tie row has equal weights", 0);
        check_row(row, card, 50, 4, gen, tie, "weight tie across the 64 boundary");
    }

    // Review reproducer 2: 87 logits, true nucleus 65, the top-64 holds 0.95 x mass to within 9.1e-9 (relative to
    // the mass), so a float-rounded mass alone would call it a fit.
    Counts edge;
    {
        const std::vector<float> row{
            0.0f, -0.00140041113f, -0.0124217868f, -0.0132282972f, -0.0167657733f, -0.0309431553f, -0.0511379242f,
            -0.0586582422f, -0.100627065f, -0.104504466f, -0.140356421f, -0.146988869f, -0.159485936f, -0.160428047f,
            -0.166225791f, -0.170431018f, -0.175759822f, -0.181572467f, -0.249090075f, -0.251085907f, -0.261868924f,
            -0.267442942f, -0.27093485f, -0.277564317f, -0.303962141f, -0.309097588f, -0.3270877f, -0.329951465f,
            -0.330601782f, -0.344152778f, -0.363859355f, -0.368947387f, -0.385392159f, -0.396065444f, -0.411337078f,
            -0.411777705f, -0.431517988f, -0.437329233f, -0.466268718f, -0.467829347f, -0.471358657f, -0.47428602f,
            -0.475222945f, -0.487643421f, -0.494048953f, -0.502692699f, -0.514795423f, -0.518528044f, -0.521622419f,
            -0.530957103f, -0.541160464f, -0.547237992f, -0.551412284f, -0.559343994f, -0.564552665f, -0.566570282f,
            -0.5806036f, -0.584179521f, -0.590796769f, -0.597036004f, -0.607379019f, -0.642935097f, -0.645413101f,
            -0.660782039f, -2.21858573f, -2.31693125f, -2.06127357f, -2.25129962f, -2.41569042f, -3.05333614f,
            -2.46939278f, -2.03459692f, -2.21561146f, -2.69025397f, -2.34641051f, -1.59429681f, -2.5328958f,
            -1.8519311f, -2.82847238f, -2.96830916f, -2.9547708f, -2.21280932f, -2.14363861f, -2.4497261f,
            -2.18621278f, -2.84994531f, -1.33552039f};
        check(reference_cut(row, card).nucleus == 65, "the edge row's nucleus is 65", reference_cut(row, card).nucleus);
        check_row(row, card, 100, 4, gen, edge, "nucleus 65 with a mass that rounds to 64");
    }

    // A cut inside the 64 that the rounding of the mass moves: top_p is the float just above cum_k / M for a prefix
    // k < 64, so the reference keeps k + 1 tokens while the float-rounded mass (below M) says k are enough. Searched
    // over rows and k; only the error bound keeps the top-64 draw from taking k.
    Counts inner;
    {
        bool found = false;
        for (int s = 0; s < 400 && !found; ++s) {
            std::mt19937 rg(1000u + (unsigned)s);
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::vector<float> row(300);
            for (auto& v : row) v = nd(rg);
            std::vector<float> w;
            float mx = -INFINITY;
            for (float v : row) mx = std::max(mx, v);
            for (float v : row) w.push_back(std::exp(v - mx));
            std::sort(w.begin(), w.end(), std::greater<float>());
            double m = 0.0;
            for (float x : w) m += x;
            const float fm = (float)m;
            if (!((double)fm < m)) continue;
            double cum = 0.0;
            for (int k = 1; k < 50 && !found; ++k) {
                cum += w[(size_t)k - 1];
                const float tp = std::nextafter((float)(cum / m), 1.0f);
                if (!((double)tp * m > cum && (double)tp * (double)fm <= cum)) continue;
                if (!(cum + w[(size_t)k] >= (double)tp * m)) continue;  // the reference keeps exactly k + 1
                SamplingParams p = card;
                p.top_p = tp;
                check(reference_cut(row, p).nucleus == k + 1, "inner edge row keeps k + 1", k);
                check_row(row, p, 100, 4, gen, inner, "cut moved by the rounding of the mass");
                found = true;
            }
        }
        check(found, "found a row whose float mass moves the cut inside the 64", 0);
    }

    // Non-finite logits: a NaN anywhere goes to the full row. A listed +inf (the real top-k kernels drop it, this checks the
    // host guard) is refused too. -inf entries are ordinary.
    Counts odd;
    {
        std::normal_distribution<float> nd(0.0f, 4.0f);
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<float> row(4096);
            for (auto& v : row) v = nd(gen);
            if (kind == 0) row[1234] = NAN;
            if (kind == 1) row[17] = INFINITY;
            if (kind == 2) for (int i = 0; i < 4096; i += 3) row[(size_t)i] = -INFINITY;
            const long before = odd.accepted;
            check_row(row, card, 4, 3, gen, odd, "non-finite logits: same token as the full-sort sampler");
            if (kind < 2) check(odd.accepted == before, "NaN or +inf rows never draw from the top-64", kind);
        }
    }

    // Ineligible settings are refused, never silently approximated.
    SamplingParams q; q.temperature = 1.0f; q.top_p = 0.95f;
    q.top_k = 20; check(!Sampler::nucleus_from_topk_ok(q), "top_k > 0 is not this path", 20);
    q.top_k = 0; q.top_p = 1.0f; check(!Sampler::nucleus_from_topk_ok(q), "top_p = 1 keeps the whole tail", 1);
    q.top_p = 0.95f; q.min_p = 0.05f; check(Sampler::nucleus_from_topk_ok(q), "min_p in [0,1] is supported on the certified top-k path", 5);
    q.min_p = 1.0f; check(Sampler::nucleus_from_topk_ok(q), "min_p == 1 is supported on the certified top-k path", 10);
    q.min_p = 1.1f; check(!Sampler::nucleus_from_topk_ok(q), "min_p > 1 is not this path", 11);
    q.min_p = -0.1f; check(!Sampler::nucleus_from_topk_ok(q), "negative min_p is not this path", -1);
    q.min_p = 0.0f; q.temperature = 0.0f; check(!Sampler::nucleus_from_topk_ok(q), "greedy is not sampling", 0);
    q.temperature = 1.0f; q.top_p = 0.0f; check(!Sampler::nucleus_from_topk_ok(q), "top_p = 0 keeps nothing", 0);
    q.top_p = -0.5f; check(!Sampler::nucleus_from_topk_ok(q), "negative top_p keeps nothing", 0);
    q.top_p = 0.95f;
    q.temperature = 1.0f; q.repetition_penalty = 1.1f; check(!Sampler::nucleus_from_topk_ok(q), "penalties edit logits", 11);

    // Dual-shard (--tp 2) certified top-p: merge two shard top-64 lists + per-shard float masses (different local maxes).
    Counts tp2;
    {
        auto check_tp2_row = [&](const std::vector<float>& row, int V0, SamplingParams p, int seeds, int draws,
                                 const char* what) {
            const int V = (int)row.size(), V1 = V - V0;
            std::vector<float> r0(row.begin(), row.begin() + V0), r1(row.begin() + V0, row.end());
            auto mk_shard = [&](const std::vector<float>& sub, int off, bool ties_high_first) {
                GpuTop64Mass sh{};
                std::vector<int> ord(sub.size());
                std::iota(ord.begin(), ord.end(), 0);
                auto key = [&](int i) { return std::isnan(sub[(size_t)i]) ? -INFINITY : sub[(size_t)i]; };
                const int lim = std::min<int>(K, (int)sub.size());
                std::partial_sort(ord.begin(), ord.begin() + lim, ord.end(), [&](int a, int b) {
                    return key(a) != key(b) ? key(a) > key(b) : (ties_high_first ? a > b : a < b);
                });
                for (int i = 0; i < K; ++i) {
                    if (i < lim) { sh.val[i] = sub[(size_t)ord[(size_t)i]]; sh.idx[i] = ord[(size_t)i] + off; }
                    else { sh.val[i] = -INFINITY; sh.idx[i] = 0; }
                }
                for (float v : sub) sh.row_has_nan |= std::isnan(v);
                sh.mass = emulated_gpu_mass(sub, p, gen);
                return sh;
            };
            const RefCut ref = reference_cut(row, p);
            const std::vector<float> draft_row = perturbed(row);
            ++tp2.rows;
            for (int variant = 0; variant < 2; ++variant) {
                const GpuTop64Mass s0 = mk_shard(r0, 0, variant == 1);
                const GpuTop64Mass s1 = mk_shard(r1, V0, variant == 1);
                for (int seed = 1; seed <= seeds; ++seed) {
                    p.seed = (uint64_t)seed * 31337ULL + (uint64_t)variant;
                    ReferenceSampler full(p, {});
                    Sampler top(p.seed);
                    for (int d = 0; d < draws; ++d) {
                        int got = -1;
                        const bool ok = top.sample_nucleus_from_tp2_topk(s0, V0, s1, V1, p, got);
                        const int want = full.sample_one(row.data(), V, p);
                        ++tp2.draws;
                        if (ok) { ++tp2.accepted; check(got == want, what, (long)got * 1000000L + want); }
                        else {
                            ++tp2.fallbacks;
                            if (ref.nucleus <= K) ++tp2.fit_fallbacks;
                            check(top.sample_one(row.data(), V, p) == want, "tp2 fallback draw matches reference", d);
                        }
                    }
                    check_spec_row(row, draft_row, s0, V0, &s1, V1, p, p.seed, "tp2 speculative round from the top-64");
                }
            }
        };
        // Normal Gaussian rows split evenly, unequal shard maxes (mx0 < mx1 and mx0 > mx1), large mx + small T,
        // one entire shard -inf, NaN in shard 1, and cross-shard weight tie at boundary 64.
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (float sigma : {1.2f, 2.5f, 4.0f}) {
            std::normal_distribution<float> g(0.0f, sigma);
            std::vector<float> row(4096);
            for (auto& v : row) v = g(gen);
            row[3000] += 8.0f;  // shard 1 dominates (mx0 < mx1, within 30*T)
            check_tp2_row(row, 2048, card, 4, 3, "tp2 shard1-max gaussian");
            row[3000] += 40.0f; // shard 0 < mx - 30*T
            check_tp2_row(row, 2048, card, 4, 3, "tp2 shard0-below-cutoff");
            row[3000] -= 48.0f;
            row[10] += 10.0f;   // shard 0 dominates (mx0 == mx)
            check_tp2_row(row, 2048, card, 4, 3, "tp2 shard0-max gaussian");
        }
        {
            std::vector<float> row(4096);
            for (auto& v : row) v = nd(gen) + 25.0f;
            row[100] = 35.0f;
            row[2500] = 34.5f;
            SamplingParams pt = card;
            pt.temperature = 0.6f;
            check_tp2_row(row, 2048, pt, 4, 3, "tp2 shifted-mx T=0.6");
            pt.temperature = 0.05f;
            row[100] = 200.0f;
            row[2500] = 199.9f;
            check_tp2_row(row, 2048, pt, 4, 2, "tp2 huge-mx tiny-T");
        }
        {
            std::vector<float> row(2048, -INFINITY);
            for (int i = 1024; i < 1120; ++i) row[(size_t)i] = nd(gen);
            check_tp2_row(row, 1024, card, 4, 3, "tp2 shard0 all -inf");
            row[1050] = NAN;
            const long before = tp2.accepted;
            check_tp2_row(row, 1024, card, 2, 2, "tp2 NaN in shard1");
            check(tp2.accepted == before, "tp2 NaN in shard1 forces fallback", tp2.accepted - before);
        }
        {
            std::vector<float> row(130, 0.0f);
            row[0] = -1e-8f;
            for (int i = 65; i < 130; ++i) row[(size_t)i] = -50.0f;
            check_tp2_row(row, 65, card, 20, 3, "tp2 cross-boundary weight tie");
        }
        {
            // Complete support (< 64 finite logits across both shards)
            std::vector<float> row(256, -INFINITY);
            for (int i = 0; i < 12; ++i) row[(size_t)(i * 17)] = nd(gen);
            check_tp2_row(row, 128, card, 10, 3, "tp2 complete support < 64 finite");
        }
    }

    report("gaussian rows", grid);
    report("plateau rows", wide);
    report("weight-tie row", tie);
    report("mass-edge row", edge);
    report("inner mass-edge row", inner);
    report("non-finite rows", odd);
    report("tp2 dual-shard rows", tp2);
    std::printf("mass error bound: %.3g (V = 131072), %.3g (V = 248320)\n", logit_mass_rel_bound(131072),
                logit_mass_rel_bound(248320));
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
