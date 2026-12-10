// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// CPU reference math for NemotronH blocks: RMSNorm, gated group RMSNorm, the non-gated relu2 expert MLP, the sigmoid
// top-k router with score-correction bias, the MoE combine, and the Mamba-2 mixer (causal depthwise conv, sequential
// selective scan, chunked SSD scan). These are oracles for later kernels: plain loops, no SIMD, no threading.
// T is float or double; every function computes in T. Linear weights are row-major [out][in] like torch nn.Linear.
//
// Every rule is taken from the public model code:
//   [NANO] https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/modeling_nemotron_h.py
//   [HF]   https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/modeling_nemotron_h.py
//   [ACT]  https://github.com/huggingface/transformers/blob/main/src/transformers/activations.py
//   [LNG]  https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/layernorm_gated.py
//   [SSD]  Mamba-2 paper, https://arxiv.org/abs/2405.21060 (state space duality, chunked form)
// Not covered by the public code, so not verified:
//   - top-k tie order: torch.topk(sorted=False) leaves ties unspecified; this reference breaks ties by lower index.
//   - BF16 round trips: the model rounds the residual stream and norm outputs to BF16 between ops; these references
//     do not, so they are math oracles, not bit oracles for a BF16 engine.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace xe2::nemotron_h_ref {

template <class T> inline T silu(T v) { return v / (T(1) + std::exp(-v)); }
template <class T> inline T sigmoid(T v) { return T(1) / (T(1) + std::exp(-v)); }
// softplus as torch.nn.functional.softplus (beta 1, threshold 20: identity above 20).
template <class T> inline T softplus(T v) { return v > T(20) ? v : std::log1p(std::exp(v)); }
// [ACT] ReLUSquaredActivation: square(relu(x)).
template <class T> inline T relu2(T v) { return v > T(0) ? v * v : T(0); }

// y[o] = sum_i W[o][i] x[i]; summed in index order.
template <class T>
inline void linear(const T* W, const T* x, T* y, int out, int in) {
    for (int o = 0; o < out; ++o) {
        T acc = T(0);
        for (int i = 0; i < in; ++i) acc += W[(size_t)o * in + i] * x[i];
        y[o] = acc;
    }
}

// [NANO]/[HF] NemotronHRMSNorm: weight * (x * rsqrt(mean(x^2) + eps)). The weight multiplies directly (not 1 + w).
template <class T>
inline void rmsnorm(const T* x, const T* w, T* y, int n, T eps) {
    T ss = T(0);
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const T r = T(1) / std::sqrt(ss / T(n) + eps);
    for (int i = 0; i < n; ++i) y[i] = w[i] * (x[i] * r);
}

// [LNG] rmsnorm_fn(norm_before_gate=False) and [HF] NemotronHRMSNormGated: g = x * silu(z), then RMS over each group of
// `group_size` consecutive channels (eps inside the sqrt), then times weight. Mixer: group_size = inner / n_groups.
template <class T>
inline void rmsnorm_gated(const T* x, const T* z, const T* w, T* y, int n, int group_size, T eps) {
    if (group_size <= 0 || n % group_size != 0) throw std::invalid_argument("rmsnorm_gated: n % group_size != 0");
    std::vector<T> g((size_t)n);
    for (int i = 0; i < n; ++i) g[(size_t)i] = x[i] * silu(z[i]);
    for (int g0 = 0; g0 < n; g0 += group_size) {
        T ss = T(0);
        for (int i = g0; i < g0 + group_size; ++i) ss += g[(size_t)i] * g[(size_t)i];
        const T r = T(1) / std::sqrt(ss / T(group_size) + eps);
        for (int i = g0; i < g0 + group_size; ++i) y[i] = (g[(size_t)i] * r) * w[i];
    }
}

// [NANO] NemotronHMLP without gate_proj: down_proj(act(up_proj(x))), act = relu2. up [I][H], down [H][I].
template <class T>
inline void relu2_mlp(const T* up, const T* down, const T* x, T* y, int hidden, int inter) {
    std::vector<T> h((size_t)inter);
    linear(up, x, h.data(), inter, hidden);
    for (T& v : h) v = relu2(v);
    linear(down, h.data(), y, hidden, inter);
}

struct RouterChoice {
    std::vector<int> experts;  // ascending expert index (the order the MoE combine visits them)
    std::vector<float> weights;  // per selected expert, after normalisation and routed_scaling_factor
};

// [NANO] NemotronHTopkRouter with n_group == topk_group == 1 (the only grouping the config parser accepts):
//   scores  = sigmoid(logits)                                    (logits in float32)
//   choice  = scores + e_score_correction_bias                   (bias only selects)
//   idx     = topk(choice, top_k)
//   w       = scores[idx]                                        (unbiased)
//   w      /= sum(w) + 1e-20     when norm_topk_prob
//   w      *= routed_scaling_factor                              (after normalisation)
// With one group, group masking keeps every expert; [NANO] masks with 0.0 and [HF] with -inf, which only differ for
// n_group > 1. Ties in `choice`: lower expert index wins (unverified, see header).
inline RouterChoice route_sigmoid_topk(const float* logits, const float* bias, int n_experts, int top_k,
                                       bool norm_topk_prob, float routed_scaling_factor) {
    if (top_k <= 0 || top_k > n_experts) throw std::invalid_argument("route_sigmoid_topk: bad top_k");
    std::vector<float> score((size_t)n_experts), choice((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) {
        score[(size_t)e] = sigmoid(logits[e]);
        choice[(size_t)e] = score[(size_t)e] + bias[e];
    }
    std::vector<int> order((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) order[(size_t)e] = e;
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        if (choice[(size_t)a] != choice[(size_t)b]) return choice[(size_t)a] > choice[(size_t)b];
        return a < b;
    });
    RouterChoice rc;
    rc.experts.assign(order.begin(), order.begin() + top_k);
    std::sort(rc.experts.begin(), rc.experts.end());
    float sum = 0.0f;
    for (int e : rc.experts) {
        rc.weights.push_back(score[(size_t)e]);
        sum += score[(size_t)e];
    }
    for (float& w : rc.weights) {
        if (norm_topk_prob) w /= (sum + 1e-20f);
        w *= routed_scaling_factor;
    }
    return rc;
}

// [NANO] NemotronHMOE: out = sum over selected experts (ascending index) of w_e * expert_e(x), then + shared(x).
// The shared expert sees the same normalised input and is added unscaled.
// up/down: per routed expert pointers; shared_up [S][H], shared_down [H][S].
template <class T>
inline void moe_block(const T* x, const RouterChoice& rc, const std::vector<const T*>& up,
                      const std::vector<const T*>& down, const T* shared_up, const T* shared_down, T* y,
                      int hidden, int inter, int shared_inter) {
    std::vector<T> acc((size_t)hidden, T(0)), tmp((size_t)hidden);
    for (size_t k = 0; k < rc.experts.size(); ++k) {
        const int e = rc.experts[k];
        relu2_mlp(up.at((size_t)e), down.at((size_t)e), x, tmp.data(), hidden, inter);
        for (int i = 0; i < hidden; ++i) acc[(size_t)i] += tmp[(size_t)i] * T(rc.weights[k]);
    }
    relu2_mlp(shared_up, shared_down, x, tmp.data(), hidden, shared_inter);
    for (int i = 0; i < hidden; ++i) y[i] = acc[(size_t)i] + tmp[(size_t)i];
}

// ---------------------------------------------------------------------------------------------------------------
// Mamba-2.

struct Mamba2Dims {
    int heads = 0;      // mamba_num_heads
    int head_dim = 0;   // mamba_head_dim (P)
    int groups = 0;     // n_groups (G); head h reads group h / (heads / groups)  ([NANO] repeat_interleave)
    int state = 0;      // ssm_state_size (N)
    int conv_k = 0;     // conv_kernel
    int inner() const { return heads * head_dim; }
    int conv_dim() const { return inner() + 2 * groups * state; }   // xBC = [x | B | C]
    int in_proj_n() const { return inner() + conv_dim() + heads; }  // [z | xBC | dt]
    int group_of(int h) const { return h / (heads / groups); }
};

// Causal depthwise conv over a sequence of `T_len` rows of `C` channels with left history `state` of conv_k - 1 rows
// (oldest first; zeros at sequence start), then SiLU ([NANO] act(conv1d(..., padding=k-1)[..., :seq_len])).
//   out[t][c] = silu(bias[c] + sum_j w[c][j] * in[t - (k-1) + j][c])
// Updates `state` to the last conv_k - 1 inputs. Summation order j = 0..k-1 is fixed, so one call over a sequence and
// row-at-a-time calls give identical bytes.
template <class T>
inline void causal_conv_silu(const T* in, T* out, int T_len, int C, int conv_k, const T* w, const T* bias,
                             std::vector<T>& state) {
    const int hist = conv_k - 1;
    if ((int)state.size() != hist * C) throw std::invalid_argument("causal_conv_silu: state size != (k-1) * C");
    std::vector<T> win((size_t)(hist + T_len) * C);
    std::copy(state.begin(), state.end(), win.begin());
    std::copy(in, in + (size_t)T_len * C, win.begin() + (size_t)hist * C);
    for (int t = 0; t < T_len; ++t) {
        for (int c = 0; c < C; ++c) {
            T acc = bias[c];
            for (int j = 0; j < conv_k; ++j) acc += w[(size_t)c * conv_k + j] * win[(size_t)(t + j) * C + c];
            out[(size_t)t * C + c] = silu(acc);
        }
    }
    std::copy(win.end() - (ptrdiff_t)hist * C, win.end(), state.begin());
}

// Per-token scan inputs after the conv: x [T][H*P], B [T][G*N], C [T][G*N], dt [T][H] (already softplus + clamp).
// SSM state h [H][P][N].

// Sequential recurrence ([NANO] decode step):
//   dA = exp(dt * A_h),  h = h * dA + dt * B_g ⊗ x,  y = h · C_g + D_h * x,   A_h = -exp(A_log_h)
template <class T>
inline void ssm_scan_sequential(const Mamba2Dims& d, int T_len, const T* x, const T* B, const T* C, const T* dt,
                                const T* A, const T* D, T* y, std::vector<T>& h) {
    const int H = d.heads, P = d.head_dim, N = d.state, GN = d.groups * N;
    if ((int)h.size() != H * P * N) throw std::invalid_argument("ssm_scan_sequential: state size");
    for (int t = 0; t < T_len; ++t) {
        for (int hh = 0; hh < H; ++hh) {
            const int g = d.group_of(hh);
            const T dtv = dt[(size_t)t * H + hh];
            const T dA = std::exp(dtv * A[hh]);
            const T* Bt = B + (size_t)t * GN + (size_t)g * N;
            const T* Ct = C + (size_t)t * GN + (size_t)g * N;
            for (int p = 0; p < P; ++p) {
                const T xv = x[(size_t)t * H * P + (size_t)hh * P + p];
                T* hs = h.data() + ((size_t)hh * P + p) * N;
                T acc = T(0);
                for (int n = 0; n < N; ++n) {
                    hs[n] = hs[n] * dA + dtv * Bt[n] * xv;
                    acc += hs[n] * Ct[n];
                }
                y[(size_t)t * H * P + (size_t)hh * P + p] = acc + D[hh] * xv;
            }
        }
    }
}

// Chunked SSD form ([SSD]; the [NANO] torch_forward prefill path with segment_sum). Within a chunk starting at t0,
// with a_s = dt_s * A_h and cum_t = sum_{s=t0..t} a_s:
//   y_t   = exp(cum_t) * (C_t · h_in)  +  sum_{s=t0..t} (C_t · B_s) * exp(cum_t - cum_s) * dt_s * x_s  +  D * x_t
//   h_out = exp(cum_last) * h_in  +  sum_{s} exp(cum_last - cum_s) * dt_s * B_s ⊗ x_s
// Mathematically equal to the sequential form; the reduction order differs, so results agree to rounding only.
template <class T>
inline void ssm_scan_chunked(const Mamba2Dims& d, int T_len, int chunk, const T* x, const T* B, const T* C,
                             const T* dt, const T* A, const T* D, T* y, std::vector<T>& h) {
    const int H = d.heads, P = d.head_dim, N = d.state, GN = d.groups * N;
    if ((int)h.size() != H * P * N) throw std::invalid_argument("ssm_scan_chunked: state size");
    if (chunk <= 0) throw std::invalid_argument("ssm_scan_chunked: chunk <= 0");
    std::vector<T> cum((size_t)chunk), hin((size_t)P * N);
    for (int t0 = 0; t0 < T_len; t0 += chunk) {
        const int L = std::min(chunk, T_len - t0);
        for (int hh = 0; hh < H; ++hh) {
            const int g = d.group_of(hh);
            T run = T(0);
            for (int s = 0; s < L; ++s) {
                run += dt[(size_t)(t0 + s) * H + hh] * A[hh];
                cum[(size_t)s] = run;
            }
            T* hs = h.data() + (size_t)hh * P * N;
            std::copy(hs, hs + (size_t)P * N, hin.begin());
            auto Bp = [&](int s) { return B + (size_t)(t0 + s) * GN + (size_t)g * N; };
            auto Cp = [&](int s) { return C + (size_t)(t0 + s) * GN + (size_t)g * N; };
            auto xv = [&](int s, int p) { return x[(size_t)(t0 + s) * H * P + (size_t)hh * P + p]; };
            for (int t = 0; t < L; ++t) {
                const T* Ct = Cp(t);
                for (int p = 0; p < P; ++p) {
                    T inter = T(0);
                    for (int n = 0; n < N; ++n) inter += Ct[n] * hin[(size_t)p * N + n];
                    T intra = T(0);
                    for (int s = 0; s <= t; ++s) {
                        const T* Bs = Bp(s);
                        T cb = T(0);
                        for (int n = 0; n < N; ++n) cb += Ct[n] * Bs[n];
                        intra += cb * std::exp(cum[(size_t)t] - cum[(size_t)s]) * dt[(size_t)(t0 + s) * H + hh] * xv(s, p);
                    }
                    y[(size_t)(t0 + t) * H * P + (size_t)hh * P + p] =
                        std::exp(cum[(size_t)t]) * inter + intra + D[hh] * xv(t, p);
                }
            }
            const T last = cum[(size_t)L - 1];
            for (int p = 0; p < P; ++p) {
                for (int n = 0; n < N; ++n) {
                    T acc = std::exp(last) * hin[(size_t)p * N + n];
                    for (int s = 0; s < L; ++s) {
                        acc += std::exp(last - cum[(size_t)s]) * dt[(size_t)(t0 + s) * H + hh] * Bp(s)[n] * xv(s, p);
                    }
                    hs[(size_t)p * N + n] = acc;
                }
            }
        }
    }
}

struct Mamba2Weights {
    const float* in_proj = nullptr;   // [in_proj_n][hidden]
    const float* conv_w = nullptr;    // [conv_dim][conv_k]  (checkpoint conv1d.weight [conv_dim, 1, k])
    const float* conv_b = nullptr;    // [conv_dim]
    const float* dt_bias = nullptr;   // [heads]
    const float* A_log = nullptr;     // [heads]
    const float* D = nullptr;         // [heads]
    const float* norm_w = nullptr;    // [inner]
    const float* out_proj = nullptr;  // [hidden][inner]
};

struct Mamba2State {
    std::vector<float> conv;  // [(conv_k - 1)][conv_dim]
    std::vector<float> ssm;   // [heads][head_dim][state]
    void reset(const Mamba2Dims& d) {
        conv.assign((size_t)(d.conv_k - 1) * d.conv_dim(), 0.0f);
        ssm.assign((size_t)d.inner() * d.state, 0.0f);
    }
};

// Full Mamba-2 mixer over T_len rows of already-normalised input u [T][hidden] ([NANO] NemotronHMamba2Mixer):
//   zxbcdt = in_proj(u) -> z [inner] | xBC [conv_dim] | dt [heads]
//   xBC = silu(causal_conv(xBC));  x | B | C = split(xBC, [inner, G*N, G*N])
//   dt = clamp(softplus(dt + dt_bias), dt_min, dt_max);  A = -exp(A_log)
//   y = scan(x, B, C, dt, A) + D * x
//   out = out_proj(rmsnorm_gated(y, z, group_size = inner / G))
// chunk <= 0 selects the sequential scan; chunk > 0 the chunked SSD form.
inline void mamba2_mixer(const Mamba2Dims& d, const Mamba2Weights& w, int hidden, int T_len, const float* u,
                         float* out, Mamba2State& st, int chunk, float dt_min, float dt_max, float eps) {
    const int I = d.inner(), CD = d.conv_dim(), NP = d.in_proj_n(), H = d.heads, GN = d.groups * d.state;
    std::vector<float> z((size_t)T_len * I), xbc((size_t)T_len * CD), dt((size_t)T_len * H), proj((size_t)NP);
    for (int t = 0; t < T_len; ++t) {
        linear(w.in_proj, u + (size_t)t * hidden, proj.data(), NP, hidden);
        std::copy(proj.begin(), proj.begin() + I, z.begin() + (size_t)t * I);
        std::copy(proj.begin() + I, proj.begin() + I + CD, xbc.begin() + (size_t)t * CD);
        for (int hh = 0; hh < H; ++hh) {
            const float v = softplus(proj[(size_t)(I + CD + hh)] + w.dt_bias[hh]);
            dt[(size_t)t * H + hh] = std::min(std::max(v, dt_min), dt_max);
        }
    }
    std::vector<float> conv_out((size_t)T_len * CD);
    causal_conv_silu(xbc.data(), conv_out.data(), T_len, CD, d.conv_k, w.conv_w, w.conv_b, st.conv);
    std::vector<float> xs((size_t)T_len * I), Bs((size_t)T_len * GN), Cs((size_t)T_len * GN);
    for (int t = 0; t < T_len; ++t) {
        const float* r = conv_out.data() + (size_t)t * CD;
        std::copy(r, r + I, xs.begin() + (size_t)t * I);
        std::copy(r + I, r + I + GN, Bs.begin() + (size_t)t * GN);
        std::copy(r + I + GN, r + I + 2 * GN, Cs.begin() + (size_t)t * GN);
    }
    std::vector<float> A((size_t)H);
    for (int hh = 0; hh < H; ++hh) A[(size_t)hh] = -std::exp(w.A_log[hh]);
    std::vector<float> y((size_t)T_len * I);
    if (chunk > 0) {
        ssm_scan_chunked(d, T_len, chunk, xs.data(), Bs.data(), Cs.data(), dt.data(), A.data(), w.D, y.data(), st.ssm);
    } else {
        ssm_scan_sequential(d, T_len, xs.data(), Bs.data(), Cs.data(), dt.data(), A.data(), w.D, y.data(), st.ssm);
    }
    std::vector<float> normed((size_t)I);
    for (int t = 0; t < T_len; ++t) {
        rmsnorm_gated(y.data() + (size_t)t * I, z.data() + (size_t)t * I, w.norm_w, normed.data(), I, I / d.groups, eps);
        linear(w.out_proj, normed.data(), out + (size_t)t * hidden, hidden, I);
    }
}

} // namespace xe2::nemotron_h_ref
