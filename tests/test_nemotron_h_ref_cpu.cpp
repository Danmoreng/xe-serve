// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the NemotronH CPU reference math (src/nemotron_h_ref.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_nemotron_h_ref_cpu.cpp -o /tmp/t_nh_ref && /tmp/t_nh_ref
//
// Hand-derived values pin each rule (RMSNorm, gated group RMSNorm, relu2 expert, sigmoid router with correction bias,
// MoE combine, one Mamba-2 recurrence step). Randomised checks prove the chunked SSD scan equals the sequential
// recurrence (to rounding: the reduction order differs), across chunk sizes, tail chunks, a nonzero start state and a
// prefill -> decode state handoff. What a failure means: a later kernel would be tested against a wrong oracle.
#include "../src/nemotron_h_ref.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using namespace xe2::nemotron_h_ref;

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

template <class T>
static double max_rel(const std::vector<T>& a, const std::vector<T>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]) / (1.0 + std::fabs((double)b[i])));
    return m;
}

template <class T>
static std::vector<T> rnd(std::mt19937& g, size_t n, double lo, double hi) {
    std::uniform_real_distribution<double> u(lo, hi);
    std::vector<T> v(n);
    for (auto& x : v) x = (T)u(g);
    return v;
}

static void test_norms() {
    // x = [3, 4], w = [1, 2], eps = 0: rms = sqrt(12.5) -> [3/3.5355, 2 * 4/3.5355] = [0.848528, 2.262742].
    const double x[2] = {3, 4}, w[2] = {1, 2};
    double y[2];
    rmsnorm(x, w, y, 2, 0.0);
    CHECK(near(y[0], 0.8485281374, 1e-9) && near(y[1], 2.2627416998, 1e-9), "rmsnorm %f %f", y[0], y[1]);

    // Gated, group 2: z = 0 -> silu(0) = 0 -> output 0 (eps > 0 keeps it finite).
    const double gx[4] = {1, 2, 3, 4}, gw[4] = {1, 1, 1, 1}, z0[4] = {0, 0, 0, 0};
    double gy[4];
    rmsnorm_gated(gx, z0, gw, gy, 4, 2, 1e-5);
    CHECK(gy[0] == 0 && gy[1] == 0 && gy[2] == 0 && gy[3] == 0, "gate 0 -> 0");
    // Constant gate z = 1: silu(1) = 0.731059 scales every channel equally, so with eps = 0 the per-group RMS removes it.
    // Groups [1,2] and [3,4] normalise separately: [1,2]/sqrt(2.5), [3,4]/sqrt(12.5).
    const double z1[4] = {1, 1, 1, 1};
    rmsnorm_gated(gx, z1, gw, gy, 4, 2, 0.0);
    CHECK(near(gy[0], 0.6324555320, 1e-9) && near(gy[1], 1.2649110641, 1e-9) &&
          near(gy[2], 0.8485281374, 1e-9) && near(gy[3], 1.1313708499, 1e-9), "per-group %f %f %f %f", gy[0], gy[1], gy[2], gy[3]);
    // One group of 4 gives a different answer: [1,2,3,4]/sqrt(7.5).
    rmsnorm_gated(gx, z1, gw, gy, 4, 4, 0.0);
    CHECK(near(gy[0], 0.3651483717, 1e-9) && near(gy[3], 1.4605934867, 1e-9), "single group %f %f", gy[0], gy[3]);
    // The gate is applied before the norm: a per-channel gate changes the normalised shape.
    const double zv[4] = {0, 0, 2, 0};  // only channel 2 passes: silu(2) = 1.761594
    rmsnorm_gated(gx, zv, gw, gy, 4, 4, 0.0);
    CHECK(gy[0] == 0 && near(gy[2], 2.0, 1e-9), "gate before norm: %f", gy[2]);  // one nonzero of 4 -> sqrt(4) = 2
    bool threw = false;
    try { rmsnorm_gated(gx, z1, gw, gy, 4, 3, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "group size must divide n");
}

static void test_relu2_mlp() {
    // up = [[1,-1],[2,0],[-1,0]], x = [3,1] -> up x = [2, 6, -3] -> relu2 = [4, 36, 0];
    // down = [[1, 0.5, 100]] -> 4 + 18 + 0 = 22. The 100 proves the negative pre-activation contributes nothing.
    const double up[6] = {1, -1, 2, 0, -1, 0}, down[3] = {1, 0.5, 100}, x[2] = {3, 1};
    double y[1];
    relu2_mlp(up, down, x, y, 2, 3);
    CHECK(y[0] == 22.0, "relu2 mlp %f", y[0]);
    CHECK(relu2(-0.0) == 0.0 && relu2(3.0) == 9.0 && relu2(-2.0) == 0.0, "relu2 scalar");
}

static void test_router() {
    // logits [0, 1, -1, 2], bias [0, 0, 5, 0], top 2:
    //   scores = sigmoid = [0.5, 0.731059, 0.268941, 0.880797]; choice = [0.5, 0.731059, 5.268941, 0.880797]
    //   -> experts {2, 3} (the bias promotes expert 2), weights from the UNBIASED scores [0.268941, 0.880797]
    //   -> normalised [0.233915, 0.766085] -> x 2.5 = [0.584788, 1.915212].
    const float logits[4] = {0, 1, -1, 2}, bias[4] = {0, 0, 5, 0};
    RouterChoice rc = route_sigmoid_topk(logits, bias, 4, 2, true, 2.5f);
    CHECK(rc.experts.size() == 2 && rc.experts[0] == 2 && rc.experts[1] == 3, "bias selects");
    CHECK(near(rc.weights[0], 0.584788, 1e-5) && near(rc.weights[1], 1.915212, 1e-5), "weights %f %f", rc.weights[0], rc.weights[1]);
    CHECK(near(rc.weights[0] + rc.weights[1], 2.5, 1e-6), "normalised sum == routed_scaling_factor");
    // Without normalisation: scores x 2.5 = [0.672353, 2.201994].
    rc = route_sigmoid_topk(logits, bias, 4, 2, false, 2.5f);
    CHECK(near(rc.weights[0], 0.672353, 1e-5) && near(rc.weights[1], 2.201994, 1e-5), "no norm %f %f", rc.weights[0], rc.weights[1]);
    // Zero bias: plain top-2 of the scores = {1, 3}.
    const float zb[4] = {0, 0, 0, 0};
    rc = route_sigmoid_topk(logits, zb, 4, 2, true, 1.0f);
    CHECK(rc.experts[0] == 1 && rc.experts[1] == 3, "no bias");
    // Ties: equal choice values keep the lower index (reference rule, unverified upstream).
    const float tie[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    rc = route_sigmoid_topk(tie, zb, 4, 2, true, 1.0f);
    CHECK(rc.experts[0] == 0 && rc.experts[1] == 1 && near(rc.weights[0], 0.5, 1e-6), "ties");
    // Randomised: the selected set is the top-k of choice; weights sum to the scaling factor.
    std::mt19937 g(7);
    for (int it = 0; it < 2000; ++it) {
        auto l = rnd<float>(g, 128, -6, 6), b = rnd<float>(g, 128, -0.1, 0.1);
        rc = route_sigmoid_topk(l.data(), b.data(), 128, 6, true, 2.5f);
        float kth = 1e30f, s = 0.0f;
        for (size_t k = 0; k < rc.experts.size(); ++k) { kth = std::min(kth, sigmoid(l[(size_t)rc.experts[k]]) + b[(size_t)rc.experts[k]]); s += rc.weights[k]; }
        int above = 0;
        for (int e = 0; e < 128; ++e) above += (sigmoid(l[(size_t)e]) + b[(size_t)e]) > kth;
        if (above > 5 || !near(s, 2.5, 1e-5) || !std::is_sorted(rc.experts.begin(), rc.experts.end())) {
            CHECK(false, "random route %d: above=%d sum=%f", it, above, s);
            break;
        }
    }
    ++g_checks;
}

static void test_moe_block() {
    // 2 experts, hidden 1, inter 1: expert e: up = [u_e], down = [d_e]; shared up 2, down 3.
    // x = 1. expert 0: relu2(1*1)=1 *2 = 2; expert 1: relu2(1*-1)=0. weights [0.75, 0.25] (given).
    // shared: relu2(2)=4 * 3 = 12. out = 0.75*2 + 0.25*0 + 12 = 13.5.
    const double u0 = 1, d0 = 2, u1 = -1, d1 = 5, su = 2, sd = 3, x = 1;
    RouterChoice rc;
    rc.experts = {0, 1};
    rc.weights = {0.75f, 0.25f};
    double y = 0;
    moe_block<double>(&x, rc, {&u0, &u1}, {&d0, &d1}, &su, &sd, &y, 1, 1, 1);
    CHECK(y == 13.5, "moe %f", y);
}

static void test_ssm_hand() {
    // H = P = N = G = 1, A_log = 0 -> A = -1, dt = 1, D = 0.5, B = C = 1, x = [1, 2]:
    //   h1 = 0*e^-1 + 1*1*1 = 1,          y1 = 1 + 0.5*1 = 1.5
    //   h2 = 1*e^-1 + 1*1*2 = 2.367879,   y2 = 2.367879 + 0.5*2 = 3.367879
    Mamba2Dims d{1, 1, 1, 1, 4};
    const double x[2] = {1, 2}, B[2] = {1, 1}, C[2] = {1, 1}, dt[2] = {1, 1}, A[1] = {-1}, D[1] = {0.5};
    double y[2];
    std::vector<double> h(1, 0.0);
    ssm_scan_sequential(d, 2, x, B, C, dt, A, D, y, h);
    CHECK(near(y[0], 1.5, 1e-12) && near(y[1], 3.3678794412, 1e-9) && near(h[0], 2.3678794412, 1e-9), "seq %f %f", y[0], y[1]);
    std::vector<double> hc(1, 0.0);
    double yc[2];
    ssm_scan_chunked(d, 2, 2, x, B, C, dt, A, D, yc, hc);
    CHECK(near(yc[0], 1.5, 1e-12) && near(yc[1], 3.3678794412, 1e-9) && near(hc[0], 2.3678794412, 1e-9), "chunk %f %f", yc[0], yc[1]);
    // softplus(log(e - 1)) = 1: the dt path that yields dt = 1 above.
    CHECK(near(softplus(std::log(std::exp(1.0) - 1.0)), 1.0, 1e-12) && softplus(30.0) == 30.0, "softplus");
}

// Random scan inputs with realistic signs: dt > 0, A < 0.
template <class T>
struct ScanCase {
    Mamba2Dims d;
    int T_len;
    std::vector<T> x, B, C, dt, A, D, h0;
    ScanCase(Mamba2Dims dd, int t, uint32_t seed) : d(dd), T_len(t) {
        std::mt19937 g(seed);
        x = rnd<T>(g, (size_t)t * d.inner(), -2, 2);
        B = rnd<T>(g, (size_t)t * d.groups * d.state, -1, 1);
        C = rnd<T>(g, (size_t)t * d.groups * d.state, -1, 1);
        dt = rnd<T>(g, (size_t)t * d.heads, 0.001, 0.3);
        A = rnd<T>(g, (size_t)d.heads, -8, -0.5);
        D = rnd<T>(g, (size_t)d.heads, -1, 1);
        h0 = rnd<T>(g, (size_t)d.inner() * d.state, -1, 1);
    }
    template <class U> ScanCase<U> as() const {
        ScanCase<U> o(d, 0, 0);
        o.T_len = T_len;
        auto cv = [](const std::vector<T>& v) { return std::vector<U>(v.begin(), v.end()); };
        o.x = cv(x); o.B = cv(B); o.C = cv(C); o.dt = cv(dt); o.A = cv(A); o.D = cv(D); o.h0 = cv(h0);
        return o;
    }
};

static void test_ssm_chunked_vs_sequential() {
    const Mamba2Dims d{4, 3, 2, 5, 4};  // 4 heads x 3, 2 groups (heads 0-1 -> group 0, 2-3 -> group 1), state 5
    for (int T_len : {1, 5, 64, 130, 257}) {
        for (int chunk : {1, 3, 16, 128}) {
            ScanCase<double> c(d, T_len, 1000u + (uint32_t)T_len * 7u + (uint32_t)chunk);
            std::vector<double> ys((size_t)T_len * d.inner()), yc(ys.size());
            std::vector<double> hs = c.h0, hc = c.h0;
            ssm_scan_sequential(d, T_len, c.x.data(), c.B.data(), c.C.data(), c.dt.data(), c.A.data(), c.D.data(), ys.data(), hs);
            ssm_scan_chunked(d, T_len, chunk, c.x.data(), c.B.data(), c.C.data(), c.dt.data(), c.A.data(), c.D.data(), yc.data(), hc);
            const double ey = max_rel(yc, ys), eh = max_rel(hc, hs);
            CHECK(ey < 1e-12 && eh < 1e-12, "fp64 T=%d chunk=%d: y %.3g h %.3g", T_len, chunk, ey, eh);

            // FP32 chunked vs the FP64 sequential oracle.
            ScanCase<float> f = c.as<float>();
            std::vector<float> yf(ys.size()), hf = f.h0;
            ssm_scan_chunked(d, T_len, chunk, f.x.data(), f.B.data(), f.C.data(), f.dt.data(), f.A.data(), f.D.data(), yf.data(), hf);
            std::vector<double> yfd(yf.begin(), yf.end()), hfd(hf.begin(), hf.end());
            const double fy = max_rel(yfd, ys), fh = max_rel(hfd, hs);
            CHECK(fy < 2e-5 && fh < 2e-5, "fp32 T=%d chunk=%d: y %.3g h %.3g", T_len, chunk, fy, fh);
        }
    }
    // Group mapping: heads 0 and 1 share B/C, so with equal x/dt/A/D/h0 their outputs are equal; head 2 differs.
    {
        ScanCase<double> c(d, 9, 42);
        for (int t = 0; t < 9; ++t) {
            for (int p = 0; p < 3; ++p) c.x[(size_t)t * 12 + 3 + p] = c.x[(size_t)t * 12 + p];
            c.dt[(size_t)t * 4 + 1] = c.dt[(size_t)t * 4];
        }
        c.A[1] = c.A[0]; c.D[1] = c.D[0];
        std::copy(c.h0.begin(), c.h0.begin() + 15, c.h0.begin() + 15);
        std::vector<double> y((size_t)9 * 12), h = c.h0;
        ssm_scan_sequential(d, 9, c.x.data(), c.B.data(), c.C.data(), c.dt.data(), c.A.data(), c.D.data(), y.data(), h);
        bool same01 = true;
        for (int t = 0; t < 9; ++t) for (int p = 0; p < 3; ++p) same01 &= y[(size_t)t * 12 + p] == y[(size_t)t * 12 + 3 + p];
        CHECK(same01, "heads 0 and 1 read group 0");
        CHECK(d.group_of(0) == 0 && d.group_of(1) == 0 && d.group_of(2) == 1 && d.group_of(3) == 1, "group_of");
    }
}

static Mamba2Dims mixer_dims() { return Mamba2Dims{4, 3, 2, 5, 4}; }

struct MixerWeights {
    std::vector<float> in_proj, conv_w, conv_b, dt_bias, A_log, D, norm_w, out_proj;
    xe2::nemotron_h_ref::Mamba2Weights view() const {
        return {in_proj.data(), conv_w.data(), conv_b.data(), dt_bias.data(), A_log.data(), D.data(), norm_w.data(), out_proj.data()};
    }
};

static void test_conv_and_mixer() {
    const Mamba2Dims d = mixer_dims();
    const int hidden = 6;
    std::mt19937 g(99);
    MixerWeights w;
    w.in_proj = rnd<float>(g, (size_t)d.in_proj_n() * hidden, -0.5, 0.5);
    w.conv_w = rnd<float>(g, (size_t)d.conv_dim() * d.conv_k, -0.5, 0.5);
    w.conv_b = rnd<float>(g, (size_t)d.conv_dim(), -0.1, 0.1);
    w.dt_bias = rnd<float>(g, (size_t)d.heads, -3, -1);
    w.A_log = rnd<float>(g, (size_t)d.heads, 0, 2);
    w.D = rnd<float>(g, (size_t)d.heads, -1, 1);
    w.norm_w = rnd<float>(g, (size_t)d.inner(), 0.5, 1.5);
    w.out_proj = rnd<float>(g, (size_t)hidden * d.inner(), -0.5, 0.5);
    CHECK(d.in_proj_n() == 12 + 32 + 4 && d.conv_dim() == 32, "toy in_proj split [z 12 | xBC 32 | dt 4]");

    // Conv: whole sequence vs one row at a time with the carried state -> identical bytes.
    {
        const int T_len = 11, C = d.conv_dim();
        auto in = rnd<float>(g, (size_t)T_len * C, -1, 1);
        std::vector<float> a((size_t)T_len * C), b(a.size());
        std::vector<float> sa((size_t)(d.conv_k - 1) * C, 0.0f), sb = sa;
        causal_conv_silu(in.data(), a.data(), T_len, C, d.conv_k, w.conv_w.data(), w.conv_b.data(), sa);
        for (int t = 0; t < T_len; ++t) {
            causal_conv_silu(in.data() + (size_t)t * C, b.data() + (size_t)t * C, 1, C, d.conv_k, w.conv_w.data(), w.conv_b.data(), sb);
        }
        CHECK(a == b && sa == sb, "conv streaming == whole sequence (bit-exact)");
        // Hand value: channel 0, row 0 sees only zeros of history: silu(bias + w[3] * in[0]).
        const float want = silu(w.conv_b[0] + w.conv_w[3] * in[0]);
        CHECK(a[0] == want, "conv row 0 uses only the newest tap");
    }

    // Mixer: chunked prefill == sequential, then sequential decode from both states agrees.
    for (int chunk : {4, 128}) {
        const int T_len = 37, T_dec = 5;
        auto u = rnd<float>(g, (size_t)(T_len + T_dec) * hidden, -1, 1);
        Mamba2State s_seq, s_chk;
        s_seq.reset(d);
        s_chk.reset(d);
        std::vector<float> o_seq((size_t)(T_len + T_dec) * hidden), o_chk(o_seq.size());
        mamba2_mixer(d, w.view(), hidden, T_len, u.data(), o_seq.data(), s_seq, 0, 0.0f, INFINITY, 1e-5f);
        mamba2_mixer(d, w.view(), hidden, T_len, u.data(), o_chk.data(), s_chk, chunk, 0.0f, INFINITY, 1e-5f);
        CHECK(s_seq.conv == s_chk.conv, "conv state equal after prefill (chunk %d)", chunk);
        for (int t = 0; t < T_dec; ++t) {
            const size_t off = (size_t)(T_len + t) * hidden;
            mamba2_mixer(d, w.view(), hidden, 1, u.data() + off, o_seq.data() + off, s_seq, 0, 0.0f, INFINITY, 1e-5f);
            mamba2_mixer(d, w.view(), hidden, 1, u.data() + off, o_chk.data() + off, s_chk, 0, 0.0f, INFINITY, 1e-5f);
        }
        const double e = max_rel(o_chk, o_seq), es = max_rel(s_chk.ssm, s_seq.ssm);
        CHECK(e < 1e-4 && es < 1e-4, "mixer chunk %d: out %.3g state %.3g", chunk, e, es);
        // One call over T_len + T_dec rows equals prefill + row-by-row decode (same sequential arithmetic).
        Mamba2State s_all;
        s_all.reset(d);
        std::vector<float> o_all(o_seq.size());
        mamba2_mixer(d, w.view(), hidden, T_len + T_dec, u.data(), o_all.data(), s_all, 0, 0.0f, INFINITY, 1e-5f);
        CHECK(o_all == o_seq && s_all.ssm == s_seq.ssm, "sequential prefill + decode == one pass (bit-exact)");
    }

    // dt clamp: an upper limit below every softplus value changes the output.
    {
        auto u = rnd<float>(g, (size_t)8 * hidden, -1, 1);
        Mamba2State s1, s2;
        s1.reset(d);
        s2.reset(d);
        std::vector<float> o1((size_t)8 * hidden), o2(o1.size());
        mamba2_mixer(d, w.view(), hidden, 8, u.data(), o1.data(), s1, 0, 0.0f, INFINITY, 1e-5f);
        mamba2_mixer(d, w.view(), hidden, 8, u.data(), o2.data(), s2, 0, 0.0f, 1e-4f, 1e-5f);
        CHECK(o1 != o2, "time_step_limit max is applied");
    }
}

int main() {
    test_norms();
    test_relu2_mlp();
    test_router();
    test_moe_block();
    test_ssm_hand();
    test_ssm_chunked_vs_sequential();
    test_conv_and_mixer();
    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
