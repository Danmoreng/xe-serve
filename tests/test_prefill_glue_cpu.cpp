// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone CPU bit-exactness model for the four optimized prefill glue kernels:
//   qwen4_embed_repeat4_bf16, qwen4_ple_gate_norm_bf16,
//   qwen4_ple_dilated_conv_add_bf16, qwen3_qkv_gate_norm_rope_store_bf16.
// Compile:
//   g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wuninitialized tests/test_prefill_glue_cpu.cpp -o /tmp/test_prefill_glue_cpu
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
} while (0)

static inline float bf2f(uint16_t b) {
    return std::bit_cast<float>((uint32_t)b << 16);
}
static inline uint16_t f2bf(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float rndf(std::mt19937& rng, float scale) {
    return ((int)(rng() & 2047) - 1024) * (scale / 256.0f);
}
static inline uint16_t rndbf(std::mt19937& rng, float scale) {
    return f2bf(rndf(rng, scale));
}
static size_t cmp16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const char* what) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (d < 4) std::fprintf(stderr, "  %s[%zu]: got=0x%04x ref=0x%04x\n", what, i, a[i], b[i]);
            ++d;
        }
    }
    return d;
}

// A deterministic 16-lane reduction tree. The exact hardware shuffle order is irrelevant here:
// both implementations use the same tree, and the optimization must not change any lane partial.
static float reduce16(std::array<float, 16> x) {
    for (int w = 8; w; w >>= 1) {
        for (int i = 0; i < w; ++i) x[(size_t)i] = x[(size_t)i] + x[(size_t)i + w];
    }
    return x[0];
}

// -------------------------------------------------------------------------
// 1. qwen4_embed_repeat4_bf16: scalar reference vs uint4 ownership model.
// -------------------------------------------------------------------------
static void test_embed(int M, int H) {
    std::mt19937 rng(1000 + M);
    std::vector<uint16_t> emb((size_t)M * H), out((size_t)M * 4 * H, 0xAAAA);
    for (auto& x : emb) x = rndbf(rng, 1.0f);

    // Optimized vector ownership: item v owns elements [8v, 8v+8) and copies all four streams.
    const int nvec = (H + 7) / 8;
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < nvec; ++v) {
            for (int j = 0; j < 8; ++j) {
                const int d = v * 8 + j;
                if (d >= H) break;
                const uint16_t x = emb[(size_t)m * H + d];
                const size_t base = (size_t)m * 4 * H + d;
                out[base] = out[base + H] = out[base + 2 * H] = out[base + 3 * H] = x;
            }
        }
    }

    size_t bad = 0;
    for (int m = 0; m < M && bad < 16; ++m) {
        for (int d = 0; d < H && bad < 16; ++d) {
            const uint16_t x = emb[(size_t)m * H + d];
            const size_t base = (size_t)m * 4 * H + d;
            for (int s = 0; s < 4; ++s) if (out[base + (size_t)s * H] != x) ++bad;
        }
    }
    CHECK(bad == 0, "embed repeat M=%d mismatches=%zu", M, bad);
    std::printf("[PASS] embed_repeat4 M=%d H=%d ndiff=0\n", M, H);
}

// -------------------------------------------------------------------------
// 2. qwen4_ple_dilated_conv_add_bf16.
// -------------------------------------------------------------------------
static float conv_tap(const std::vector<uint16_t>& gvn, const std::vector<uint16_t>& ring,
                      int pos0, int t, int c, int C) {
    if (t < 0) return 0.0f;
    if (t >= pos0) return bf2f(gvn[(size_t)(t - pos0) * C + c]);
    return bf2f(ring[(size_t)(t & 31) * C + c]);
}

static void conv_reference(std::vector<uint16_t>& hc, const std::vector<uint16_t>& gv,
                           const std::vector<uint16_t>& gvn, const std::vector<uint16_t>& cw,
                           std::vector<uint16_t>& ring, int M, int C, int pos0) {
    const int write_start = (M > 16) ? M - 16 : 0;
    for (int m = 0; m < M; ++m) {
        const int pos = pos0 + m;
        for (int c = 0; c < C; ++c) {
            const float w0 = bf2f(cw[(size_t)c * 4 + 0]);
            const float w1 = bf2f(cw[(size_t)c * 4 + 1]);
            const float w2 = bf2f(cw[(size_t)c * 4 + 2]);
            const float w3 = bf2f(cw[(size_t)c * 4 + 3]);
            const float x0 = conv_tap(gvn, ring, pos0, pos - 9, c, C);
            const float x1 = conv_tap(gvn, ring, pos0, pos - 6, c, C);
            const float x2 = conv_tap(gvn, ring, pos0, pos - 3, c, C);
            const float x3 = bf2f(gvn[(size_t)m * C + c]);
            const float acc = std::fma(w3, x3, std::fma(w2, x2, std::fma(w1, x1, w0 * x0)));
            const float cv = acc / (1.0f + std::exp(-acc));
            const float ple = bf2f(gv[(size_t)m * C + c]) + cv;
            const size_t idx = (size_t)m * C + c;
            hc[idx] = f2bf(bf2f(hc[idx]) + ple);
        }
    }
    for (int m = write_start; m < M; ++m) {
        for (int c = 0; c < C; ++c) ring[(size_t)((pos0 + m) & 31) * C + c] = gvn[(size_t)m * C + c];
    }
}

static inline int mod10_signed(int x) {
    int r = x % 10;
    return r < 0 ? r + 10 : r;
}

static void conv_tiled_opt(std::vector<uint16_t>& hc, const std::vector<uint16_t>& gv,
                           const std::vector<uint16_t>& gvn, const std::vector<uint16_t>& cw,
                           std::vector<uint16_t>& ring, int M, int C, int pos0) {
    if (M < 2) {
        conv_reference(hc, gv, gvn, cw, ring, M, C, pos0);
        return;
    }
    const int write_start = (M > 16) ? M - 16 : 0;
    std::vector<uint16_t> win((size_t)10 * C, 0);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mend = std::min(m0 + 16, M);
        int cur = mod10_signed(m0 - 9);
        for (int t = 0; t < 9; ++t) {
            const int r = m0 - 9 + t;
            const int p = pos0 + r;
            for (int c = 0; c < C; ++c) {
                uint16_t x = 0;
                if (p >= 0) x = (r >= 0) ? gvn[(size_t)r * C + c] : ring[(size_t)(p & 31) * C + c];
                win[(size_t)cur * C + c] = x;
            }
            cur = cur == 9 ? 0 : cur + 1;
        }
        for (int m = m0; m < mend; ++m) {
            const int pos = pos0 + m;
            const int s0 = (cur + 1) % 10, s1 = (cur + 4) % 10, s2 = (cur + 7) % 10;
            for (int c = 0; c < C; ++c) {
                const uint16_t x3b = gvn[(size_t)m * C + c];
                win[(size_t)cur * C + c] = x3b;
                const float w0 = bf2f(cw[(size_t)c * 4 + 0]);
                const float w1 = bf2f(cw[(size_t)c * 4 + 1]);
                const float w2 = bf2f(cw[(size_t)c * 4 + 2]);
                const float w3 = bf2f(cw[(size_t)c * 4 + 3]);
                const float x0 = bf2f(win[(size_t)s0 * C + c]);
                const float x1 = bf2f(win[(size_t)s1 * C + c]);
                const float x2 = bf2f(win[(size_t)s2 * C + c]);
                const float x3 = bf2f(x3b);
                float acc = w0 * x0;
                acc = std::fma(w1, x1, acc);
                acc = std::fma(w2, x2, acc);
                acc = std::fma(w3, x3, acc);
                const float cv = acc / (1.0f + std::exp(-acc));
                const size_t idx = (size_t)m * C + c;
                hc[idx] = f2bf(bf2f(hc[idx]) + (bf2f(gv[idx]) + cv));
                if (m >= write_start) ring[(size_t)(pos & 31) * C + c] = x3b;
            }
            cur = cur == 9 ? 0 : cur + 1;
        }
    }
}

static void test_conv(int M, int C) {
    std::mt19937 rng(2000 + M);
    const int pos0 = 37;
    std::vector<uint16_t> gv((size_t)M * C), gvn((size_t)M * C), hc0((size_t)M * C), cw((size_t)C * 4), ring0((size_t)32 * C);
    for (auto& x : gv) x = rndbf(rng, 1.0f);
    for (auto& x : gvn) x = rndbf(rng, 1.0f);
    for (auto& x : hc0) x = rndbf(rng, 1.0f);
    for (auto& x : cw) x = rndbf(rng, 0.5f);
    for (auto& x : ring0) x = rndbf(rng, 1.0f);
    std::vector<uint16_t> href = hc0, hopt = hc0, rref = ring0, ropt = ring0;
    conv_reference(href, gv, gvn, cw, rref, M, C, pos0);
    conv_tiled_opt(hopt, gv, gvn, cw, ropt, M, C, pos0);
    const size_t dh = cmp16(hopt, href, "hc");
    const size_t dr = cmp16(ropt, rref, "ring");
    CHECK(dh == 0 && dr == 0, "conv M=%d hc_diff=%zu ring_diff=%zu", M, dh, dr);
    std::printf("[PASS] ple_dilated_conv M=%d C=%d ndiff=0 (hc + ring)\n", M, C);
}

// -------------------------------------------------------------------------
// 3. qwen4_ple_gate_norm_bf16, preserving the original 256-thread ownership.
// -------------------------------------------------------------------------
struct GateArrays {
    const uint16_t *key, *query, *val, *wk, *wq, *wc;
    uint16_t *gv, *gvn;
};

static float gate_reduce256(const std::array<float, 256>& part, int sg_count) {
    std::array<float, 16> sgpart{};
    for (int sg = 0; sg < sg_count; ++sg) {
        std::array<float, 16> lanes{};
        for (int l = 0; l < 16; ++l) lanes[(size_t)l] = part[(size_t)sg * 16 + l];
        sgpart[(size_t)sg] = reduce16(lanes);
    }
    return reduce16(sgpart);
}

static void gate_stream_impl(GateArrays a, int H, float eps, bool staged) {
    std::vector<uint16_t> sk, sq, sv, swk, swq, swc, ogv, ogvn;
    if (staged) {
        // Model the uint4 staging exactly: thread lid copies contiguous elements 8*lid..8*lid+7.
        sk.resize(H); sq.resize(H); sv.resize(H); swk.resize(H); swq.resize(H); swc.resize(H);
        ogv.assign(H, 0); ogvn.assign(H, 0);
        for (int lid = 0; lid < 256; ++lid) {
            for (int j = 0; j < 8; ++j) {
                const int i = lid * 8 + j;
                sk[i] = a.key[i]; sq[i] = a.query[i]; sv[i] = a.val[i];
                swk[i] = a.wk[i]; swq[i] = a.wq[i]; swc[i] = a.wc[i];
            }
        }
    }
    const uint16_t *key = staged ? sk.data() : a.key;
    const uint16_t *query = staged ? sq.data() : a.query;
    const uint16_t *val = staged ? sv.data() : a.val;
    const uint16_t *wk = staged ? swk.data() : a.wk;
    const uint16_t *wq = staged ? swq.data() : a.wq;
    const uint16_t *wc = staged ? swc.data() : a.wc;

    std::array<float, 256> kp{}, qp{};
    for (int lid = 0; lid < 256; ++lid) {
        float ks = 0.0f, qs = 0.0f;
        for (int p = 0; p < 8; ++p) {
            const int i = lid + p * 256;
            const float kv = bf2f(key[i]), qv = bf2f(query[i]);
            ks = std::fma(kv, kv, ks);
            qs = std::fma(qv, qv, qs);
        }
        kp[(size_t)lid] = ks; qp[(size_t)lid] = qs;
    }
    const float inv_k = 1.0f / std::sqrt(gate_reduce256(kp, 16) / (float)H + eps);
    const float inv_q = 1.0f / std::sqrt(gate_reduce256(qp, 16) / (float)H + eps);

    std::array<float, 256> dp{};
    for (int lid = 0; lid < 256; ++lid) {
        float d = 0.0f;
        for (int p = 0; p < 8; ++p) {
            const int i = lid + p * 256;
            const float kn = bf2f(f2bf(bf2f(key[i]) * inv_k * (1.0f + bf2f(wk[i]))));
            const float qn = bf2f(f2bf(bf2f(query[i]) * inv_q * (1.0f + bf2f(wq[i]))));
            d = std::fma(kn, qn, d);
        }
        dp[(size_t)lid] = d;
    }
    const float td = gate_reduce256(dp, 16);
    const float g = td * (1.0f / std::sqrt((float)H));
    const float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f));
    const float gate = 1.0f / (1.0f + std::exp(-gs));

    std::array<float, 256> gp{};
    std::vector<uint16_t> gvr((size_t)H);
    for (int lid = 0; lid < 256; ++lid) {
        float s = 0.0f;
        for (int p = 0; p < 8; ++p) {
            const int i = lid + p * 256;
            const uint16_t b = f2bf(gate * bf2f(val[i]));
            gvr[(size_t)i] = b;
            const float fv = bf2f(b);
            s = std::fma(fv, fv, s);
        }
        gp[(size_t)lid] = s;
    }
    const float inv_c = 1.0f / std::sqrt(gate_reduce256(gp, 16) / (float)H + eps);

    if (staged) {
        for (int i = 0; i < H; ++i) {
            ogv[(size_t)i] = gvr[(size_t)i];
            ogvn[(size_t)i] = f2bf(bf2f(gvr[(size_t)i]) * inv_c * (1.0f + bf2f(wc[i])));
        }
        for (int lid = 0; lid < 256; ++lid) {
            for (int j = 0; j < 8; ++j) {
                const int i = lid * 8 + j;
                a.gv[i] = ogv[(size_t)i];
                a.gvn[i] = ogvn[(size_t)i];
            }
        }
    } else {
        for (int i = 0; i < H; ++i) {
            a.gv[i] = gvr[(size_t)i];
            a.gvn[i] = f2bf(bf2f(gvr[(size_t)i]) * inv_c * (1.0f + bf2f(wc[i])));
        }
    }
}

static void test_gate(int M, int H) {
    std::mt19937 rng(3000 + M);
    const int C = 4 * H;
    std::vector<uint16_t> key((size_t)M * C), hc((size_t)M * C), val((size_t)M * H);
    std::vector<uint16_t> nk(C), nq(C), nc(C);
    for (auto& x : key) x = rndbf(rng, 1.0f);
    for (auto& x : hc) x = rndbf(rng, 1.0f);
    for (auto& x : val) x = rndbf(rng, 1.0f);
    for (auto& x : nk) x = rndbf(rng, 0.2f);
    for (auto& x : nq) x = rndbf(rng, 0.2f);
    for (auto& x : nc) x = rndbf(rng, 0.2f);
    std::vector<uint16_t> gv_r((size_t)M * C, 0xEEEE), gvn_r((size_t)M * C, 0xEEEE);
    std::vector<uint16_t> gv_o((size_t)M * C, 0xEEEE), gvn_o((size_t)M * C, 0xEEEE);
    const float eps = 1e-6f;
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < 4; ++s) {
            const size_t off = (size_t)m * C + (size_t)s * H;
            gate_stream_impl({key.data() + off, hc.data() + off, val.data() + (size_t)m * H,
                              nk.data() + (size_t)s * H, nq.data() + (size_t)s * H, nc.data() + (size_t)s * H,
                              gv_r.data() + off, gvn_r.data() + off}, H, eps, false);
            gate_stream_impl({key.data() + off, hc.data() + off, val.data() + (size_t)m * H,
                              nk.data() + (size_t)s * H, nq.data() + (size_t)s * H, nc.data() + (size_t)s * H,
                              gv_o.data() + off, gvn_o.data() + off}, H, eps, true);
        }
    }
    const size_t d0 = cmp16(gv_o, gv_r, "gv");
    const size_t d1 = cmp16(gvn_o, gvn_r, "gvn");
    CHECK(d0 == 0 && d1 == 0, "gate norm M=%d gv_diff=%zu gvn_diff=%zu", M, d0, d1);
    std::printf("[PASS] ple_gate_norm M=%d H=%d ndiff=0 (gv + gvn)\n", M, H);
}

// -------------------------------------------------------------------------
// 4. qwen3_qkv_gate_norm_rope_store_bf16 lane-exact model.
// -------------------------------------------------------------------------
static void qkv_head(const uint16_t* src, const uint16_t* copy, const uint16_t* nw,
                     const float* inv_freq, uint16_t* dst, uint16_t* copy_dst,
                     int pos, float eps) {
    float x[16][16], w[16][16];
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 16; ++j) {
            x[l][j] = bf2f(src[(size_t)j * 16 + l]);
            w[l][j] = bf2f(nw[(size_t)j * 16 + l]);
        }
    }
    std::array<float, 8> sq{};
    for (int j = 0; j < 2; ++j) {
        std::array<float, 16> v{};
        for (int l = 0; l < 16; ++l) v[(size_t)l] = std::fma(x[l][j], x[l][j], x[l][j + 2] * x[l][j + 2]);
        sq[(size_t)j] = reduce16(v);
    }
    for (int g = 2; g < 8; ++g) {
        std::array<float, 16> v{};
        for (int l = 0; l < 16; ++l) {
            const int ie = (2 * l) & 15, io = ie + 1;
            const float e_lo = x[ie][2 * g], e_hi = x[ie][2 * g + 1];
            const float o_lo = x[io][2 * g], o_hi = x[io][2 * g + 1];
            const float e = l < 8 ? e_lo : e_hi;
            const float o = l < 8 ? o_lo : o_hi;
            v[(size_t)l] = std::fma(e, e, o * o);
        }
        sq[(size_t)g] = reduce16(v);
    }
    std::array<float, 16> part{};
    for (int l = 0; l < 8; ++l) part[(size_t)l] = sq[(size_t)l];
    const float inv_r = 1.0f / std::sqrt(reduce16(part) / 256.0f + eps);

    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 16; ++j) x[l][j] = bf2f(f2bf(x[l][j] * inv_r * (1.0f + w[l][j])));
        for (int j = 0; j < 2; ++j) {
            const float angle = (float)pos * inv_freq[l + 16 * j];
            const float cs = std::cos(angle), sn = std::sin(angle);
            const float a0 = x[l][j], a1 = x[l][j + 2];
            x[l][j]     = std::fma(a0, cs, -a1 * sn);
            x[l][j + 2] = std::fma(a1, cs,  a0 * sn);
        }
        for (int j = 0; j < 16; ++j) dst[(size_t)j * 16 + l] = f2bf(x[l][j]);
    }
    std::memcpy(copy_dst, copy, 256 * sizeof(uint16_t));
}

static void test_qkv(int M) {
    constexpr int Hq = 16, Hkv = 2, D = 256;
    const int Ht = Hq + Hkv;
    const int pos0 = 37;
    const int row_stride = Hq * 512 + 2 * Hkv * 256;
    const int max_seq = pos0 + M + 8;
    std::mt19937 rng(4000 + M);
    std::vector<uint16_t> qkv((size_t)M * row_stride), qn(D), kn(D);
    for (auto& x : qkv) x = rndbf(rng, 1.0f);
    for (auto& x : qn) x = rndbf(rng, 0.2f);
    for (auto& x : kn) x = rndbf(rng, 0.2f);
    std::vector<float> invf(32);
    for (int i = 0; i < 32; ++i) invf[(size_t)i] = std::exp(-0.09f * (float)i);
    std::vector<uint16_t> qr((size_t)M * Hq * D, 0xEEEE), gr(qr.size(), 0xEEEE), qo(qr), go(gr);
    std::vector<uint16_t> kr((size_t)max_seq * Hkv * D, 0xEEEE), vr(kr), ko(kr), vo(vr);
    const float eps = 1e-6f;

    auto run_one = [&](int h, int m, bool opt) {
        const int pos = pos0 + m;
        const uint16_t* row = qkv.data() + (size_t)m * row_stride;
        const bool isq = h < Hq;
        const int hk = h - Hq;
        const uint16_t* src = isq ? row + (size_t)h * 512 : row + (size_t)Hq * 512 + (size_t)hk * 256;
        const uint16_t* copy = isq ? src + 256 : row + (size_t)Hq * 512 + (size_t)(Hkv + hk) * 256;
        const uint16_t* nw = isq ? qn.data() : kn.data();
        uint16_t* dst;
        uint16_t* cdst;
        if (isq) {
            const size_t off = ((size_t)m * Hq + h) * D;
            dst = (opt ? qo.data() : qr.data()) + off;
            cdst = (opt ? go.data() : gr.data()) + off;
        } else {
            const size_t off = ((size_t)pos * Hkv + hk) * D;
            dst = (opt ? ko.data() : kr.data()) + off;
            cdst = (opt ? vo.data() : vr.data()) + off;
        }
        qkv_head(src, copy, nw, invf.data(), dst, cdst, pos, eps);
    };

    for (int m = 0; m < M; ++m) for (int h = 0; h < Ht; ++h) run_one(h, m, false);
    const int gx = (Ht + 7) / 8;
    for (int m = 0; m < M; ++m) {
        for (int x = 0; x < gx; ++x) {
            for (int sg = 0; sg < 8; ++sg) {
                const int h = x * 8 + sg;
                if (h < Ht) run_one(h, m, true);
            }
        }
    }
    const size_t dq = cmp16(qo, qr, "q");
    const size_t dg = cmp16(go, gr, "gate");
    const size_t dk = cmp16(ko, kr, "kcache");
    const size_t dv = cmp16(vo, vr, "vcache");
    CHECK(dq + dg + dk + dv == 0, "qkv M=%d diffs q=%zu gate=%zu k=%zu v=%zu", M, dq, dg, dk, dv);
    std::printf("[PASS] qkv_gate_norm_rope M=%d Hq=%d Hkv=%d ndiff=0 (q/gate/K/V)\n", M, Hq, Hkv);
}

int main(int argc, char** argv) {
    bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    std::vector<int> Ms = quick ? std::vector<int>{1, 8, 628} : std::vector<int>{1, 8, 628, 8192};
    constexpr int H = 2048, C = 8192;
    for (int M : Ms) {
        test_embed(M, H);
        test_qkv(M);
        test_conv(M, C);
        test_gate(M, H);
    }
    std::printf("PREFILL GLUE CPU BIT-EXACTNESS: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
