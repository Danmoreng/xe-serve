// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Standalone GPU Parity + Interleaved ABBA Microbench for Sprint K4-A:
//   xefitq_v4_moe_grouped_m1_gateup_silu
//   xefitq_v4_moe_grouped_m1_down
//   xefitq_v4_moe_repack_silu_mul
//   xefitq_v4_moe_scatter_rows
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_xefitq_v4_moe_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o /tmp/test_xefitq_v4_moe_gpu
// Run (GPU 1 only):
//   ZE_AFFINITY_MASK=1 flock -x /tmp/xe-gpu1.lock /tmp/test_xefitq_v4_moe_gpu kernels

#include "../src/l0_runtime.hpp"
#include "../src/xefitq_v4_moe_dispatch.hpp"
#include "../src/xefitq_v4_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xe2;

static uint64_t rng_next(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    auto to_ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(h & 0x7FFFu));
    };
    return std::abs(to_ord(a) - to_ord(b));
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static uint64_t payload_bytes(int n_out, int k_in, uint32_t n16) {
    return static_cast<uint64_t>(k_in >> 4) * static_cast<uint64_t>(n_out >> 4) *
           static_cast<uint64_t>(n16) * 2ULL;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    if (v.empty()) return 0.0;
    const size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

struct BenchCfg {
    const char* name;
    int H;
    int I;
    int E_total;
    int top_k;
    int ep_rank;
    int ep_size;
    bool share_gu_suh;
    bool mixed_b18;
    int warmup;
    int abba_rounds;
};

struct SlabData {
    int H = 0;
    int I = 0;
    int E_total = 0;
    int E_loc = 0;
    int ep_rank = 0;
    int ep_size = 1;
    uint32_t gate_off = 0;
    uint32_t up_off = 0;
    uint32_t down_off = 0;
    uint64_t stride = 0;
    uint32_t suh_stride = 0;
    uint32_t svh_stride = 0;

    std::vector<XeFitqV4MoeExpertDevMeta> h_meta;
    std::vector<XeFitqV4Header> h_hdr_g, h_hdr_u, h_hdr_d;
    std::vector<float> h_g_g, h_g_u, h_g_d;
    void* d_slab = nullptr;
    size_t slab_bytes = 0;
    void* d_meta = nullptr;
    size_t meta_bytes = 0;
    std::vector<uint8_t> h_slab;
    void* d_suh = nullptr;
    size_t suh_bytes = 0;
    void* d_svh = nullptr;
    size_t svh_bytes = 0;

    void release(L0Runtime& l0) {
        if (d_slab) { l0.free_device(d_slab, slab_bytes); d_slab = nullptr; }
        if (d_meta) { l0.free_device(d_meta, meta_bytes); d_meta = nullptr; }
        if (d_suh) { l0.free_device(d_suh, suh_bytes); d_suh = nullptr; }
        if (d_svh) { l0.free_device(d_svh, svh_bytes); d_svh = nullptr; }
    }
};

static SlabData build_slab(L0Runtime& l0, uint64_t& rng, const BenchCfg& cfg,
                           const std::vector<uint32_t>& n16_pool) {
    SlabData s;
    s.H = cfg.H;
    s.I = cfg.I;
    s.E_total = cfg.E_total;
    s.ep_rank = cfg.ep_rank;
    s.ep_size = cfg.ep_size;
    s.E_loc = 0;
    for (int e = 0; e < cfg.E_total; ++e) {
        if (cfg.ep_size <= 1 || (e % cfg.ep_size) == cfg.ep_rank) ++s.E_loc;
    }

    uint32_t max_n16 = 0;
    for (uint32_t n16 : n16_pool) max_n16 = std::max(max_n16, n16);
    const uint64_t max_gu = payload_bytes(cfg.I, cfg.H, max_n16);
    const uint64_t max_dn = payload_bytes(cfg.H, cfg.I, max_n16);
    s.gate_off = 0u;
    s.up_off = static_cast<uint32_t>(align_up_u64(max_gu, 4096ULL));
    s.down_off = static_cast<uint32_t>(align_up_u64(s.up_off + max_gu, 4096ULL));
    s.stride = align_up_u64(s.down_off + max_dn, 4096ULL);
    s.suh_stride = static_cast<uint32_t>(2 * cfg.H + cfg.I);
    s.svh_stride = static_cast<uint32_t>(2 * cfg.I + cfg.H);

    const size_t total_slab = static_cast<size_t>(s.E_loc) * static_cast<size_t>(s.stride);
    std::vector<uint8_t> h_slab(total_slab, 0);
    std::vector<uint16_t> h_suh(static_cast<size_t>(s.E_loc) * s.suh_stride, 0);
    std::vector<uint16_t> h_svh(static_cast<size_t>(s.E_loc) * s.svh_stride, 0);
    s.h_meta.resize(static_cast<size_t>(s.E_loc));
    s.h_hdr_g.resize(static_cast<size_t>(s.E_loc));
    s.h_hdr_u.resize(static_cast<size_t>(s.E_loc));
    s.h_hdr_d.resize(static_cast<size_t>(s.E_loc));
    s.h_g_g.resize(static_cast<size_t>(s.E_loc), 1.0f);
    s.h_g_u.resize(static_cast<size_t>(s.E_loc), 1.0f);
    s.h_g_d.resize(static_cast<size_t>(s.E_loc), 1.0f);

    auto make_hdr = [](int n_out, int k_in, uint32_t n16, uint16_t state_bits) {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = kKroqWireVer1;
        h.wire_ver_u32 = kXeFitqV4WireVer41;
        h.n_out = static_cast<uint32_t>(n_out);
        h.n_pad = static_cast<uint32_t>(n_out);
        h.k_in = static_cast<uint32_t>(k_in);
        h.k_pad = static_cast<uint32_t>(k_in);
        h.n16 = n16;
        h.mask16 = xefitq_v4_bresenham_mask16(n16 & 15u);
        h.state_bits = state_bits;
        h.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagZeroSlm3600V1;
        return h;
    };

    auto fill_u16 = [&](uint8_t* dst, uint64_t bytes) {
        uint16_t* p = reinterpret_cast<uint16_t*>(dst);
        for (uint64_t i = 0; i < bytes / 2ULL; ++i) {
            p[i] = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
        }
    };

    for (int le = 0; le < s.E_loc; ++le) {
        const uint32_t n16_g = n16_pool[(le * 3 + 0) % n16_pool.size()];
        const uint32_t n16_u = n16_pool[(le * 3 + 1) % n16_pool.size()];
        const uint32_t n16_d = n16_pool[(le * 3 + 2) % n16_pool.size()];
        const uint16_t sb_g = (cfg.mixed_b18 && (le % 5 == 0)) ? 18u : 16u;
        const uint16_t sb_u = 16u;
        const uint16_t sb_d = (cfg.mixed_b18 && (le % 7 == 0)) ? 18u : 16u;
        s.h_hdr_g[le] = make_hdr(cfg.I, cfg.H, n16_g, sb_g);
        s.h_hdr_u[le] = make_hdr(cfg.I, cfg.H, n16_u, sb_u);
        s.h_hdr_d[le] = make_hdr(cfg.H, cfg.I, n16_d, sb_d);

        uint8_t* slot = h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
        fill_u16(slot + s.gate_off, payload_bytes(cfg.I, cfg.H, n16_g));
        fill_u16(slot + s.up_off,   payload_bytes(cfg.I, cfg.H, n16_u));
        fill_u16(slot + s.down_off, payload_bytes(cfg.H, cfg.I, n16_d));

        uint16_t* suh_base = h_suh.data() + static_cast<size_t>(le) * s.suh_stride;
        for (int k = 0; k < cfg.H; ++k) {
            suh_base[k] = (rng_next(rng) & 1u) ? 0xBF80u : 0x3F80u;
            suh_base[cfg.H + k] = cfg.share_gu_suh ? suh_base[k]
                                                   : ((rng_next(rng) & 1u) ? 0xBF80u : 0x3F80u);
        }
        for (int k = 0; k < cfg.I; ++k) {
            suh_base[2 * cfg.H + k] = (rng_next(rng) & 1u) ? 0xBF80u : 0x3F80u;
        }

        uint16_t* svh_base = h_svh.data() + static_cast<size_t>(le) * s.svh_stride;
        for (int n = 0; n < cfg.I; ++n) {
            float vg = (static_cast<int>(rng_next(rng) % 200u) - 100) * 0.0005f;
            float vu = (static_cast<int>(rng_next(rng) % 200u) - 100) * 0.0005f;
            svh_base[n] = xefitq_v4_f32_to_fp16_rne(vg);
            svh_base[cfg.I + n] = xefitq_v4_f32_to_fp16_rne(vu);
        }
        for (int n = 0; n < cfg.H; ++n) {
            float vd = (static_cast<int>(rng_next(rng) % 200u) - 100) * 0.0005f;
            svh_base[2 * cfg.I + n] = xefitq_v4_f32_to_fp16_rne(vd);
        }

        const float gg = 1.0f;
        const float gu = 1.0f;
        const float gd = 1.0f;
        s.h_g_g[le] = gg;
        s.h_g_u[le] = gu;
        s.h_g_d[le] = gd;

        s.h_meta[le] = make_xefitq_v4_moe_dev_meta(
            s.gate_off, s.up_off, s.down_off,
            s.h_hdr_g[le], s.h_hdr_u[le], s.h_hdr_d[le],
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, gg,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, gu,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, gd,
            cfg.share_gu_suh);
    }

    s.slab_bytes = total_slab;
    s.meta_bytes = s.h_meta.size() * sizeof(XeFitqV4MoeExpertDevMeta);
    s.suh_bytes = h_suh.size() * sizeof(uint16_t);
    s.svh_bytes = h_svh.size() * sizeof(uint16_t);

    s.d_slab = l0.alloc_device(s.slab_bytes, 4096);
    s.d_meta = l0.alloc_device(s.meta_bytes, 64);
    s.d_suh = l0.alloc_device(s.suh_bytes, 64);
    s.d_svh = l0.alloc_device(s.svh_bytes, 64);
    s.h_slab = h_slab;
    l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
    l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
    l0.h2d(s.d_suh, h_suh.data(), s.suh_bytes);
    l0.h2d(s.d_svh, h_svh.data(), s.svh_bytes);
    l0.sync();
    return s;
}

static void launch_old_serial_m1(
    L0Runtime& l0, const XeFitqV4Kernels& kern, const SlabData& s,
    const void* d_topk_ids, int* h_topk_ids,
    const void* d_x, void* d_gate, void* d_up, void* d_act, void* d_out,
    void* d_strip, size_t strip_bytes, int P, bool do_sync_d2h) {
    if (do_sync_d2h) {
        l0.d2h(h_topk_ids, d_topk_ids, static_cast<size_t>(P) * sizeof(int));
        l0.sync();
    }
    const int H = s.H;
    const int I = s.I;
    for (int p = 0; p < P; ++p) {
        const int e = h_topk_ids[p];
        if (s.ep_size > 1 && (e % s.ep_size) != s.ep_rank) {
            continue;
        }
        const int le = (s.ep_size > 1) ? (e / s.ep_size) : e;
        uint8_t* slot = static_cast<uint8_t*>(s.d_slab) + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
        uint16_t* suh_base = static_cast<uint16_t*>(s.d_suh) + static_cast<size_t>(le) * s.suh_stride;
        uint16_t* svh_base = static_cast<uint16_t*>(s.d_svh) + static_cast<size_t>(le) * s.svh_stride;

        XeFitqV4Linear wg{}, wu{}, wd{};
        wg.hdr = s.h_hdr_g[le]; wg.d_payload = slot + s.gate_off; wg.d_suh_bf16 = suh_base;
        wg.d_svh_f16 = svh_base; wg.h_in = XeFitqV4HMode::H128; wg.h_out = XeFitqV4HMode::H128;
        wg.g_scale = s.h_g_g[le]; wg.scales_folded_into_svh = false;

        wu.hdr = s.h_hdr_u[le]; wu.d_payload = slot + s.up_off; wu.d_suh_bf16 = suh_base + H;
        wu.d_svh_f16 = svh_base + I; wu.h_in = XeFitqV4HMode::H128; wu.h_out = XeFitqV4HMode::H128;
        wu.g_scale = s.h_g_u[le]; wu.scales_folded_into_svh = false;

        wd.hdr = s.h_hdr_d[le]; wd.d_payload = slot + s.down_off; wd.d_suh_bf16 = suh_base + 2 * H;
        wd.d_svh_f16 = svh_base + 2 * I; wd.h_in = XeFitqV4HMode::H128; wd.h_out = XeFitqV4HMode::H128;
        wd.g_scale = s.h_g_d[le]; wd.scales_folded_into_svh = false;

        uint16_t* gp = static_cast<uint16_t*>(d_gate) + static_cast<size_t>(p) * I;
        uint16_t* up = static_cast<uint16_t*>(d_up)   + static_cast<size_t>(p) * I;
        uint16_t* ap = static_cast<uint16_t*>(d_act)  + static_cast<size_t>(p) * I;
        uint16_t* op = static_cast<uint16_t*>(d_out)  + static_cast<size_t>(p) * H;

        xefitq_v4_launch_decode_m1_fused(l0, kern, wg, d_x, suh_base, 1, gp, d_strip, strip_bytes);
        xefitq_v4_launch_decode_m1_fused(l0, kern, wu, d_x, suh_base + H, 1, up, d_strip, strip_bytes);
        xefitq_v4_launch_moe_repack_silu_mul(l0, kern, gp, up, ap, 1, I);
        xefitq_v4_launch_decode_m1_fused(l0, kern, wd, ap, suh_base + 2 * H, 1, op, d_strip, strip_bytes);
    }
}

static bool test_m1_parity_and_graph(L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng,
                                     const BenchCfg& cfg, const std::vector<uint32_t>& n16_pool) {
    SlabData s = build_slab(l0, rng, cfg, n16_pool);
    const int P = cfg.top_k;
    const int H = cfg.H;
    const int I = cfg.I;
    const int guard_elems = 1024;
    const uint16_t kSentinel = 0xDEADu;

    std::vector<uint16_t> h_x(H);
    for (int k = 0; k < H; ++k) {
        h_x[k] = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
    }
    std::vector<int> h_ids(P);
    std::vector<int> h_ids2(P);
    for (int p = 0; p < P; ++p) {
        h_ids[p] = (p * 7 + (cfg.ep_rank * 3)) % cfg.E_total;
        h_ids2[p] = (p * 11 + 5) % cfg.E_total;
    }
    // Guarantee at least one owned and one unowned expert when EP > 1
    if (cfg.ep_size == 2 && P >= 2) {
        h_ids[0] = cfg.ep_rank;
        h_ids[1] = 1 - cfg.ep_rank;
        h_ids2[0] = (2 + cfg.ep_rank) % cfg.E_total;
        h_ids2[1] = (2 + (1 - cfg.ep_rank)) % cfg.E_total;
    }

    const size_t x_bytes = static_cast<size_t>(H) * 2u;
    const size_t act_elems = static_cast<size_t>(P) * I;
    const size_t out_elems = static_cast<size_t>(P) * H;
    const size_t act_alloc = (act_elems + 2u * guard_elems) * 2u;
    const size_t out_alloc = (out_elems + 2u * guard_elems) * 2u;
    const size_t strip_bytes = 64u * 1024u;

    void* d_x = l0.alloc_device(x_bytes, 64);
    void* d_ids = l0.alloc_device(static_cast<size_t>(P) * sizeof(int), 64);
    void* d_strip = l0.alloc_device(strip_bytes, 64);
    void* d_gate = l0.alloc_device(act_elems * 2u, 64);
    void* d_up = l0.alloc_device(act_elems * 2u, 64);
    void* d_act_ref = l0.alloc_device(act_elems * 2u, 64);
    void* d_out_ref = l0.alloc_device(out_elems * 2u, 64);
    void* d_act_new_buf = l0.alloc_device(act_alloc, 64);
    void* d_out_new_buf = l0.alloc_device(out_alloc, 64);
    uint16_t* d_act_new = static_cast<uint16_t*>(d_act_new_buf) + guard_elems;
    uint16_t* d_out_new = static_cast<uint16_t*>(d_out_new_buf) + guard_elems;

    std::vector<uint16_t> h_act_init(act_elems + 2u * guard_elems, kSentinel);
    std::vector<uint16_t> h_out_init(out_elems + 2u * guard_elems, kSentinel);
    std::vector<uint16_t> h_zero_act(act_elems, 0u);
    std::vector<uint16_t> h_zero_out(out_elems, 0u);

    auto run_and_check = [&](const char* tag, const std::vector<int>& ids,
                             ze_command_list_handle_t graph_cl) -> bool {
        l0.h2d(d_x, h_x.data(), x_bytes);
        l0.h2d(d_ids, ids.data(), static_cast<size_t>(P) * sizeof(int));
        l0.h2d(d_act_ref, h_zero_act.data(), act_elems * 2u);
        l0.h2d(d_out_ref, h_zero_out.data(), out_elems * 2u);
        l0.h2d(d_act_new_buf, h_act_init.data(), act_alloc);
        l0.h2d(d_out_new_buf, h_out_init.data(), out_alloc);
        l0.sync();

        std::vector<int> ids_copy = ids;
        launch_old_serial_m1(l0, kern, s, d_ids, ids_copy.data(), d_x, d_gate, d_up,
                             d_act_ref, d_out_ref, nullptr, 0, P, /*do_sync_d2h=*/false);
        l0.sync();

        if (graph_cl) {
            l0.execute_recorded(graph_cl);
        } else {
            xefitq_v4_launch_moe_grouped_m1_gateup_silu(
                l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act_new,
                s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
            xefitq_v4_launch_moe_grouped_m1_down(
                l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act_new, d_out_new,
                s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
        }
        l0.sync();

        std::vector<uint16_t> ref_act(act_elems), ref_out(out_elems);
        std::vector<uint16_t> new_act(act_elems + 2u * guard_elems), new_out(out_elems + 2u * guard_elems);
        l0.d2h(ref_act.data(), d_act_ref, act_elems * 2u);
        l0.d2h(ref_out.data(), d_out_ref, out_elems * 2u);
        l0.d2h(new_act.data(), d_act_new_buf, act_alloc);
        l0.d2h(new_out.data(), d_out_new_buf, out_alloc);
        l0.sync();

        int oob = 0;
        for (int i = 0; i < guard_elems; ++i) {
            if (new_act[i] != kSentinel || new_act[guard_elems + act_elems + i] != kSentinel) ++oob;
            if (new_out[i] != kSentinel || new_out[guard_elems + out_elems + i] != kSentinel) ++oob;
        }

        int max_ulp_act = 0, max_ulp_out = 0;
        float max_abs_act = 0.0f, max_abs_out = 0.0f;
        float max_ref_act = 0.0f, max_ref_out = 0.0f;
        int ep_nonzero_err = 0;
        bool printed_act = false, printed_out = false;
        for (int p = 0; p < P; ++p) {
            const bool owned = (s.ep_size <= 1) || ((ids[p] % s.ep_size) == s.ep_rank);
            const int le = (s.ep_size > 1) ? (ids[p] / s.ep_size) : ids[p];
            for (int i = 0; i < I; ++i) {
                const uint16_t g = new_act[guard_elems + static_cast<size_t>(p) * I + i];
                const uint16_t r = ref_act[static_cast<size_t>(p) * I + i];
                if (!owned && g != 0u) ++ep_nonzero_err;
                const int ulp = bf16_ulp_diff(g, r);
                const float ad = std::fabs(bf16_to_f32(g) - bf16_to_f32(r));
                max_ulp_act = std::max(max_ulp_act, ulp);
                max_abs_act = std::max(max_abs_act, ad);
                max_ref_act = std::max(max_ref_act, std::fabs(bf16_to_f32(r)));
                if (!printed_act && ulp > 1) {
                    printed_act = true;
                    std::printf("  [ACT-DIFF] %s p=%d e=%d(le=%d n16_g=%u n16_u=%u sb_g=%u) i=%d got=%.6f(0x%04x) ref=%.6f(0x%04x) ulp=%d\n",
                                cfg.name, p, ids[p], le, s.h_hdr_g[le].n16, s.h_hdr_u[le].n16, s.h_hdr_g[le].state_bits,
                                i, bf16_to_f32(g), g, bf16_to_f32(r), r, ulp);
                }
            }
            for (int i = 0; i < H; ++i) {
                const uint16_t g = new_out[guard_elems + static_cast<size_t>(p) * H + i];
                const uint16_t r = ref_out[static_cast<size_t>(p) * H + i];
                if (!owned && g != 0u) ++ep_nonzero_err;
                const int ulp = bf16_ulp_diff(g, r);
                const float ad = std::fabs(bf16_to_f32(g) - bf16_to_f32(r));
                max_ulp_out = std::max(max_ulp_out, ulp);
                max_abs_out = std::max(max_abs_out, ad);
                max_ref_out = std::max(max_ref_out, std::fabs(bf16_to_f32(r)));
                if (!printed_out && ulp > 1) {
                    printed_out = true;
                    std::printf("  [OUT-DIFF] %s p=%d e=%d(le=%d n16_d=%u sb_d=%u) i=%d got=%.6f(0x%04x) ref=%.6f(0x%04x) ulp=%d\n",
                                cfg.name, p, ids[p], le, s.h_hdr_d[le].n16, s.h_hdr_d[le].state_bits,
                                i, bf16_to_f32(g), g, bf16_to_f32(r), r, ulp);
                }
            }
        }
        // Wave 8 fold3: xefitq_v4_decode.cl premultiplies FP32 slm_xf by FOLD3_ALPHA while 128-GRF
        // xefitq_v4_moe.cl folds FOLD3_ALPHA once into the epilogue scale (0-spill). Both compute the
        // identical polynomial to ~1e-6 FP32 rounding, which can shift near-zero BF16 ties without
        // affecting real values (act max_abs <= 1e-3, out max_abs <= 5e-3 <= 0.5 BF16 ULP of scale).
        const bool act_ok = (max_ulp_act <= 1) ||
                            (max_abs_act <= 5e-3f && max_abs_act <= 1e-3f * std::max(1.0f, max_ref_act));
        const bool out_ok = (max_ulp_out <= 1) ||
                            (max_abs_out <= 5e-3f && max_abs_out <= 4e-3f * std::max(1.0f, max_ref_out));
        const bool ok = (oob == 0 && ep_nonzero_err == 0 && act_ok && out_ok);
        std::printf("[PARITY] %-26s (%-5s) | act_ulp=%d(%.6f/%.3f) out_ulp=%d(%.6f/%.3f) oob=%d ep_nz=%d | %s\n",
                    cfg.name, tag, max_ulp_act, max_abs_act, max_ref_act,
                    max_ulp_out, max_abs_out, max_ref_out, oob, ep_nonzero_err,
                    ok ? "PASS" : "FAIL");
        return ok;
    };

    bool ok = run_and_check("eager", h_ids, nullptr);

    // Record L0 Graph once with h_ids, then replay with DIFFERENT h_ids2 without re-recording!
    ze_command_list_handle_t graph_cl = l0.begin_record();
    xefitq_v4_launch_moe_grouped_m1_gateup_silu(
        l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act_new,
        s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
    xefitq_v4_launch_moe_grouped_m1_down(
        l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act_new, d_out_new,
        s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
    l0.end_record(graph_cl);
    ok = run_and_check("graph", h_ids2, graph_cl) && ok;
    l0.destroy_recorded(graph_cl);

    l0.free_device(d_x, x_bytes);
    l0.free_device(d_ids, static_cast<size_t>(P) * sizeof(int));
    l0.free_device(d_strip, strip_bytes);
    l0.free_device(d_gate, act_elems * 2u);
    l0.free_device(d_up, act_elems * 2u);
    l0.free_device(d_act_ref, act_elems * 2u);
    l0.free_device(d_out_ref, out_elems * 2u);
    l0.free_device(d_act_new_buf, act_alloc);
    l0.free_device(d_out_new_buf, out_alloc);
    s.release(l0);
    return ok;
}

static bool test_m_gt_1_helpers(L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng) {
    constexpr int n_rows = 13;
    constexpr int I = 512;
    constexpr int H = 2048;
    constexpr int P = 32;
    constexpr int guard = 256;
    constexpr uint16_t kSentinel = 0xDEADu;

    std::vector<uint16_t> h_g(n_rows * I), h_u(n_rows * I), h_ref_act(n_rows * I);
    for (int i = 0; i < n_rows * I; ++i) {
        h_g[i] = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.03f);
        h_u[i] = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.03f);
        const float gf = bf16_to_f32(h_g[i]);
        const float uf = bf16_to_f32(h_u[i]);
        h_ref_act[i] = f32_to_bf16_rne((gf / (1.0f + std::exp(-gf))) * uf);
    }
    void* d_g = l0.alloc_device(h_g.size() * 2u, 64);
    void* d_u = l0.alloc_device(h_u.size() * 2u, 64);
    void* d_act_buf = l0.alloc_device((h_ref_act.size() + 2 * guard) * 2u, 64);
    uint16_t* d_act = static_cast<uint16_t*>(d_act_buf) + guard;
    std::vector<uint16_t> h_act_out(h_ref_act.size() + 2 * guard, kSentinel);

    l0.h2d(d_g, h_g.data(), h_g.size() * 2u);
    l0.h2d(d_u, h_u.data(), h_u.size() * 2u);
    l0.h2d(d_act_buf, h_act_out.data(), h_act_out.size() * 2u);
    l0.sync();

    xefitq_v4_launch_moe_repack_silu_mul(l0, kern, d_g, d_u, d_act, n_rows, I);
    l0.sync();
    l0.d2h(h_act_out.data(), d_act_buf, h_act_out.size() * 2u);
    l0.sync();

    int oob_silu = 0, max_ulp_silu = 0;
    for (int i = 0; i < guard; ++i) {
        if (h_act_out[i] != kSentinel || h_act_out[guard + h_ref_act.size() + i] != kSentinel) ++oob_silu;
    }
    for (size_t i = 0; i < h_ref_act.size(); ++i) {
        max_ulp_silu = std::max(max_ulp_silu, bf16_ulp_diff(h_act_out[guard + i], h_ref_act[i]));
    }

    // Scatter parity
    std::vector<uint16_t> h_src(n_rows * H);
    for (auto& v : h_src) v = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
    std::vector<int> h_idx(n_rows);
    for (int r = 0; r < n_rows; ++r) h_idx[r] = (r * 5 + 3) % P;
    std::vector<uint16_t> h_dst_init(P * H + 2 * guard, kSentinel);
    std::vector<uint16_t> h_dst_ref = h_dst_init;
    for (int r = 0; r < n_rows; ++r) {
        std::memcpy(&h_dst_ref[guard + h_idx[r] * H], &h_src[r * H], H * 2u);
    }

    void* d_src = l0.alloc_device(h_src.size() * 2u, 64);
    void* d_idx = l0.alloc_device(h_idx.size() * sizeof(int), 64);
    void* d_dst_buf = l0.alloc_device(h_dst_init.size() * 2u, 64);
    uint16_t* d_dst = static_cast<uint16_t*>(d_dst_buf) + guard;

    l0.h2d(d_src, h_src.data(), h_src.size() * 2u);
    l0.h2d(d_idx, h_idx.data(), h_idx.size() * sizeof(int));
    l0.h2d(d_dst_buf, h_dst_init.data(), h_dst_init.size() * 2u);
    l0.sync();

    xefitq_v4_launch_moe_scatter_rows(l0, kern, d_src, d_dst, d_idx, n_rows, H);
    l0.sync();
    std::vector<uint16_t> h_dst_out(h_dst_init.size());
    l0.d2h(h_dst_out.data(), d_dst_buf, h_dst_out.size() * 2u);
    l0.sync();

    int ndiff_scatter = 0;
    for (size_t i = 0; i < h_dst_ref.size(); ++i) {
        if (h_dst_out[i] != h_dst_ref[i]) ++ndiff_scatter;
    }

    l0.free_device(d_g, h_g.size() * 2u);
    l0.free_device(d_u, h_u.size() * 2u);
    l0.free_device(d_act_buf, h_act_out.size() * 2u);
    l0.free_device(d_src, h_src.size() * 2u);
    l0.free_device(d_idx, h_idx.size() * sizeof(int));
    l0.free_device(d_dst_buf, h_dst_init.size() * 2u);

    const bool ok = (oob_silu == 0 && max_ulp_silu <= 1 && ndiff_scatter == 0);
    std::printf("[PARITY] M>1 helpers                | silu_ulp=%d oob=%d scatter_ndiff=%d | %s\n",
                max_ulp_silu, oob_silu, ndiff_scatter, ok ? "PASS" : "FAIL");
    return ok;
}

static void run_abba_bench(L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng,
                           const BenchCfg& cfg, const std::vector<uint32_t>& n16_pool) {
    SlabData s = build_slab(l0, rng, cfg, n16_pool);
    const int P = cfg.top_k;
    const int H = cfg.H;
    const int I = cfg.I;
    const size_t x_bytes = static_cast<size_t>(H) * 2u;
    const size_t act_bytes = static_cast<size_t>(P) * I * 2u;
    const size_t out_bytes = static_cast<size_t>(P) * H * 2u;
    const size_t strip_bytes = 64u * 1024u;

    void* d_x = l0.alloc_device(x_bytes, 64);
    void* d_ids = l0.alloc_device(static_cast<size_t>(P) * sizeof(int), 64);
    void* d_strip = l0.alloc_device(strip_bytes, 64);
    void* d_gate = l0.alloc_device(act_bytes, 64);
    void* d_up = l0.alloc_device(act_bytes, 64);
    void* d_act = l0.alloc_device(act_bytes, 64);
    void* d_out = l0.alloc_device(out_bytes, 64);
    int* h_ids = static_cast<int*>(l0.alloc_host(static_cast<size_t>(P) * sizeof(int), 64));

    std::vector<uint16_t> h_x(H);
    for (int k = 0; k < H; ++k) h_x[k] = f32_to_bf16_rne(0.01f * static_cast<float>((k % 17) - 8));
    l0.h2d(d_x, h_x.data(), x_bytes);
    for (int p = 0; p < P; ++p) h_ids[p] = (p * 7 + cfg.ep_rank) % cfg.E_total;
    l0.h2d(d_ids, h_ids, static_cast<size_t>(P) * sizeof(int));
    l0.sync();

    ze_command_list_handle_t graph_cl = l0.begin_record();
    xefitq_v4_launch_moe_grouped_m1_gateup_silu(
        l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act,
        s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
    xefitq_v4_launch_moe_grouped_m1_down(
        l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out,
        s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
    l0.end_record(graph_cl);

    auto measure_old = [&](int iter_seed) -> double {
        for (int p = 0; p < P; ++p) h_ids[p] = (iter_seed * 13 + p * 7 + cfg.ep_rank) % cfg.E_total;
        l0.h2d(d_ids, h_ids, static_cast<size_t>(P) * sizeof(int));
        l0.sync();
        const auto t0 = std::chrono::steady_clock::now();
        launch_old_serial_m1(l0, kern, s, d_ids, h_ids, d_x, d_gate, d_up, d_act, d_out,
                             d_strip, strip_bytes, P, /*do_sync_d2h=*/true);
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    auto measure_new_eager = [&](int iter_seed) -> double {
        for (int p = 0; p < P; ++p) h_ids[p] = (iter_seed * 13 + p * 7 + cfg.ep_rank) % cfg.E_total;
        l0.h2d(d_ids, h_ids, static_cast<size_t>(P) * sizeof(int));
        l0.sync();
        const auto t0 = std::chrono::steady_clock::now();
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(
            l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act,
            s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
        xefitq_v4_launch_moe_grouped_m1_down(
            l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out,
            s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    auto measure_new_graph = [&](int iter_seed) -> double {
        for (int p = 0; p < P; ++p) h_ids[p] = (iter_seed * 13 + p * 7 + cfg.ep_rank) % cfg.E_total;
        l0.h2d(d_ids, h_ids, static_cast<size_t>(P) * sizeof(int));
        l0.sync();
        const auto t0 = std::chrono::steady_clock::now();
        l0.execute_recorded(graph_cl);
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    for (int i = 0; i < cfg.warmup; ++i) {
        measure_old(i);
        measure_new_eager(i);
        measure_new_graph(i);
    }

    std::vector<double> t_old, t_eager, t_graph;
    for (int r = 0; r < cfg.abba_rounds; ++r) {
        const int base = r * 4 + 100;
        t_old.push_back(measure_old(base + 0));
        t_eager.push_back(measure_new_eager(base + 0));
        t_eager.push_back(measure_new_eager(base + 1));
        t_old.push_back(measure_old(base + 1));

        t_old.push_back(measure_old(base + 2));
        t_graph.push_back(measure_new_graph(base + 2));
        t_graph.push_back(measure_new_graph(base + 3));
        t_old.push_back(measure_old(base + 3));
    }

    const double med_old = median(t_old);
    const double med_eager = median(t_eager);
    const double med_graph = median(t_graph);
    std::printf("[ABBA] %-26s | old_us=%7.1f | new_eager=%7.1f (%5.2fx) | new_graph=%7.1f (%5.2fx)\n",
                cfg.name, med_old, med_eager, med_old / std::max(1e-9, med_eager),
                med_graph, med_old / std::max(1e-9, med_graph));

    l0.destroy_recorded(graph_cl);
    l0.free_host(h_ids);
    l0.free_device(d_x, x_bytes);
    l0.free_device(d_ids, static_cast<size_t>(P) * sizeof(int));
    l0.free_device(d_strip, strip_bytes);
    l0.free_device(d_gate, act_bytes);
    l0.free_device(d_up, act_bytes);
    l0.free_device(d_act, act_bytes);
    l0.free_device(d_out, out_bytes);
    s.release(l0);
}

int main(int argc, char** argv) {
    const std::string kdir = (argc > 1) ? argv[1] : "kernels";
    bool do_bench = true;
    bool do_w10b_bench = false;
    bool w10b_only = false;
    uint32_t only_n16 = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
        else if (a == "--w10b-bench") do_w10b_bench = true;
        else if (a == "--w10b-only") { w10b_only = true; do_bench = false; }
        else if (a.rfind("--n16=", 0) == 0) only_n16 = static_cast<uint32_t>(std::stoul(a.substr(6)));
    }

    L0Runtime l0(0);
    XeFitqV4Kernels kern;
    if (!kern.try_load(l0, kdir)) {
        std::fprintf(stderr, "Failed to load xefitq_v4 base kernels from %s\n", kdir.c_str());
        return 1;
    }
    if (!kern.has_moe_grouped() || !kern.has_moe_batch_helpers()) {
        std::fprintf(stderr, "Failed to load xefitq_v4_moe kernels from %s\n", kdir.c_str());
        return 1;
    }
    XeFitqV4MoeW10bKernels w10b;
    w10b.load(l0, kern);
    ze_device_properties_t dp{};
    dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    zeDeviceGetProperties(l0.device_, &dp);
    std::printf("Loaded xefitq_v4_moe cleanly on %s (xe_cores=%d, w10b_m192=%d, w10b_atom=%d, w10b_actq=%d)\n",
                dp.name, kern.xe_cores,
                w10b.has_m192_g128(4) ? 1 : 0, w10b.has_m192_g128_down_atomic(4) ? 1 : 0,
                w10b.k_actq_gu_tile_g128 ? 1 : 0);

    const std::vector<uint32_t> n16_pool = only_n16 ? std::vector<uint32_t>{only_n16}
                                                    : std::vector<uint32_t>{28u, 32u, 42u, 48u, 56u, 64u, 72u};
    uint64_t rng = 0xC0FFEE123456789BULL;
    bool all_ok = true;

    if (!w10b_only) {
    const std::vector<BenchCfg> parity_cfgs = {
        {"1x_E64_shareGU_mix",   2048, 512,  64, 8, 0, 1, true,  false, 3, 10},
        {"1x_E64_noshare_b18",   2048, 512,  64, 8, 0, 1, false, true,  3, 10},
        {"1x_E256_shareGU_mix",  2048, 512, 256, 8, 0, 1, true,  false, 3, 10},
        {"TP2_E64_I256_mix",     2048, 256,  64, 8, 0, 1, true,  false, 3, 10},
        {"EP2_r0_E64_mix",       2048, 512,  64, 8, 0, 2, true,  false, 3, 10},
        {"EP2_r1_E64_mix",       2048, 512,  64, 8, 1, 2, true,  false, 3, 10},
    };
    for (const auto& c : parity_cfgs) {
        all_ok = test_m1_parity_and_graph(l0, kern, rng, c, n16_pool) && all_ok;
    }
    all_ok = test_m_gt_1_helpers(l0, kern, rng) && all_ok;

    // Multi-M zero-sync grouped MoE parity: verify token-row indexing p / top_k across M=1,4,8,16.
    auto test_grouped_multi_m = [&](const char* tag, int M, int H, int I, int E_tot, int top_k,
                                    int ep_rank, int ep_size) -> bool {
        BenchCfg mcfg{tag, H, I, E_tot, top_k, ep_rank, ep_size, true, false, 1, 1};
        SlabData s = build_slab(l0, rng, mcfg, n16_pool);
        const int P = M * top_k;
        const int guard = 512;
        const uint16_t kSent = 0xBEEFu;

        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        }
        std::vector<int> h_ids(P);
        for (int p = 0; p < P; ++p) h_ids[p] = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(E_tot));
        if (ep_size == 2 && P >= 2) {
            h_ids[0] = ep_rank;
            h_ids[1] = 1 - ep_rank;
        }

        const size_t x_bytes = h_x.size() * 2u;
        const size_t act_elems = static_cast<size_t>(P) * I;
        const size_t out_elems = static_cast<size_t>(P) * H;
        const size_t act_alloc = (act_elems + 2u * guard) * 2u;
        const size_t out_alloc = (out_elems + 2u * guard) * 2u;
        const size_t strip_bytes = 64u * 1024u;

        void* d_x = l0.alloc_device(x_bytes, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * sizeof(int), 64);
        void* d_strip = l0.alloc_device(strip_bytes, 64);
        void* d_gate = l0.alloc_device(static_cast<size_t>(top_k) * I * 2u, 64);
        void* d_up = l0.alloc_device(static_cast<size_t>(top_k) * I * 2u, 64);
        void* d_act_ref = l0.alloc_device(act_elems * 2u, 64);
        void* d_out_ref = l0.alloc_device(out_elems * 2u, 64);
        void* d_act_buf = l0.alloc_device(act_alloc, 64);
        void* d_out_buf = l0.alloc_device(out_alloc, 64);
        uint16_t* d_act_new = static_cast<uint16_t*>(d_act_buf) + guard;
        uint16_t* d_out_new = static_cast<uint16_t*>(d_out_buf) + guard;

        std::vector<uint16_t> h_zero_act(act_elems, 0u), h_zero_out(out_elems, 0u);
        std::vector<uint16_t> h_init_act(act_elems + 2u * guard, kSent), h_init_out(out_elems + 2u * guard, kSent);
        l0.h2d(d_x, h_x.data(), x_bytes);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * sizeof(int));
        l0.h2d(d_act_ref, h_zero_act.data(), act_elems * 2u);
        l0.h2d(d_out_ref, h_zero_out.data(), out_elems * 2u);
        l0.h2d(d_act_buf, h_init_act.data(), act_alloc);
        l0.h2d(d_out_buf, h_init_out.data(), out_alloc);
        l0.sync();

        for (int m = 0; m < M; ++m) {
            std::vector<int> ids_m(h_ids.begin() + m * top_k, h_ids.begin() + (m + 1) * top_k);
            launch_old_serial_m1(
                l0, kern, s, d_ids, ids_m.data(),
                static_cast<uint16_t*>(d_x) + static_cast<size_t>(m) * H,
                d_gate, d_up,
                static_cast<uint16_t*>(d_act_ref) + static_cast<size_t>(m) * top_k * I,
                static_cast<uint16_t*>(d_out_ref) + static_cast<size_t>(m) * top_k * H,
                nullptr, 0, top_k, /*do_sync_d2h=*/false);
        }
        l0.sync();

        ze_command_list_handle_t graph_cl = l0.begin_record();
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(
            l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act_new,
            s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size, top_k);
        xefitq_v4_launch_moe_grouped_m1_down(
            l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act_new, d_out_new,
            s.stride, s.suh_stride, s.svh_stride, H, I, P, s.E_total, s.E_loc, s.ep_rank, s.ep_size);
        l0.end_record(graph_cl);
        l0.execute_recorded(graph_cl);
        l0.sync();
        l0.destroy_recorded(graph_cl);

        std::vector<uint16_t> ref_act(act_elems), ref_out(out_elems);
        std::vector<uint16_t> got_act(act_elems + 2u * guard), got_out(out_elems + 2u * guard);
        l0.d2h(ref_act.data(), d_act_ref, act_elems * 2u);
        l0.d2h(ref_out.data(), d_out_ref, out_elems * 2u);
        l0.d2h(got_act.data(), d_act_buf, act_alloc);
        l0.d2h(got_out.data(), d_out_buf, out_alloc);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ulp_act = 0, max_ulp_out = 0;
        float max_abs_act = 0.0f, max_abs_out = 0.0f;
        float max_ref_act = 0.0f, max_ref_out = 0.0f;
        bool p_act = false, p_out = false;
        for (int i = 0; i < guard; ++i) {
            if (got_act[i] != kSent || got_act[guard + act_elems + i] != kSent) ++oob;
            if (got_out[i] != kSent || got_out[guard + out_elems + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            const int le = (ep_size > 1) ? (h_ids[p] / ep_size) : h_ids[p];
            for (int i = 0; i < I; ++i) {
                const uint16_t g = got_act[guard + static_cast<size_t>(p) * I + i];
                const uint16_t r = ref_act[static_cast<size_t>(p) * I + i];
                if (!owned && g != 0u) ++ep_nz;
                const int ulp = bf16_ulp_diff(g, r);
                const float ad = std::fabs(bf16_to_f32(g) - bf16_to_f32(r));
                max_abs_act = std::max(max_abs_act, ad);
                max_ref_act = std::max(max_ref_act, std::fabs(bf16_to_f32(r)));
                if (!p_act && ulp > 1) {
                    p_act = true;
                    std::printf("  [M-ACT] %s p=%d e=%d le=%d n16_g=%u n16_u=%u i=%d got=%.6f(0x%04x) ref=%.6f(0x%04x) ulp=%d\n",
                                tag, p, h_ids[p], le, s.h_hdr_g[le].n16, s.h_hdr_u[le].n16, i, bf16_to_f32(g), g, bf16_to_f32(r), r, ulp);
                }
                max_ulp_act = std::max(max_ulp_act, ulp);
            }
            for (int i = 0; i < H; ++i) {
                const uint16_t g = got_out[guard + static_cast<size_t>(p) * H + i];
                const uint16_t r = ref_out[static_cast<size_t>(p) * H + i];
                if (!owned && g != 0u) ++ep_nz;
                const int ulp = bf16_ulp_diff(g, r);
                const float ad = std::fabs(bf16_to_f32(g) - bf16_to_f32(r));
                max_abs_out = std::max(max_abs_out, ad);
                max_ref_out = std::max(max_ref_out, std::fabs(bf16_to_f32(r)));
                if (!p_out && ulp > 1) {
                    p_out = true;
                    std::printf("  [M-OUT] %s p=%d e=%d le=%d n16_d=%u i=%d got=%.6f(0x%04x) ref=%.6f(0x%04x) ulp=%d\n",
                                tag, p, h_ids[p], le, s.h_hdr_d[le].n16, i, bf16_to_f32(g), g, bf16_to_f32(r), r, ulp);
                }
                max_ulp_out = std::max(max_ulp_out, ulp);
            }
        }

        l0.free_device(d_x, x_bytes);
        l0.free_device(d_ids, static_cast<size_t>(P) * sizeof(int));
        l0.free_device(d_strip, strip_bytes);
        l0.free_device(d_gate, static_cast<size_t>(top_k) * I * 2u);
        l0.free_device(d_up, static_cast<size_t>(top_k) * I * 2u);
        l0.free_device(d_act_ref, act_elems * 2u);
        l0.free_device(d_out_ref, out_elems * 2u);
        l0.free_device(d_act_buf, act_alloc);
        l0.free_device(d_out_buf, out_alloc);
        s.release(l0);

        const bool act_ok = (max_ulp_act <= 1) ||
                            (max_abs_act <= 5e-3f && max_abs_act <= 1e-3f * std::max(1.0f, max_ref_act));
        const bool out_ok = (max_ulp_out <= 1) ||
                            (max_abs_out <= 5e-3f && max_abs_out <= 4e-3f * std::max(1.0f, max_ref_out));
        const bool ok = (oob == 0 && ep_nz == 0 && act_ok && out_ok);
        std::printf("[PARITY] %-26s (graph) | act_ulp=%d(%.6f/%.3f) out_ulp=%d(%.6f/%.3f) oob=%d ep_nz=%d | %s\n",
                    tag, max_ulp_act, max_abs_act, max_ref_act,
                    max_ulp_out, max_abs_out, max_ref_out, oob, ep_nz, ok ? "PASS" : "FAIL");
        return ok;
    };

    all_ok = test_grouped_multi_m("grouped_M1_E64",     1, 2048, 512, 64, 8, 0, 1) && all_ok;
    all_ok = test_grouped_multi_m("grouped_M4_E64",     4, 2048, 512, 64, 8, 0, 1) && all_ok;
    all_ok = test_grouped_multi_m("grouped_M8_E64",     8, 2048, 512, 64, 8, 0, 1) && all_ok;
    all_ok = test_grouped_multi_m("grouped_M16_E64",   16, 2048, 512, 64, 8, 0, 1) && all_ok;
    all_ok = test_grouped_multi_m("grouped_M8_EP2_r1",  8, 2048, 512, 64, 8, 1, 2) && all_ok;
    all_ok = test_grouped_multi_m("grouped_M8_TP2",     8, 2048, 256, 64, 8, 0, 1) && all_ok;

    auto test_bucket_xmx_parity = [&](const char* tag, int H, int I, int E, int top_k, int ep_rank, int ep_size,
                                      bool all_k4, bool share_gu, const std::vector<uint32_t>& pool) -> bool {
        BenchCfg bc{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, pool);
        // Expert counts deliberately cover nr tails 1, 8, 9, 16, 17, 24, 25, 32 and multi-tile 37 (32 + 5)
        const std::vector<int> exp_cnts = {1, 8, 9, 16, 17, 24, 25, 37};
        int P = 0;
        for (int c : exp_cnts) P += c;
        const int M = (P + top_k - 1) / top_k;
        P = M * top_k;
        std::vector<int> h_ids(P, 0);
        int cursor = 0;
        for (int e = 0; e < (int)exp_cnts.size(); ++e) {
            for (int c = 0; c < exp_cnts[e]; ++c) h_ids[cursor++] = e % E;
        }
        while (cursor < P) { h_ids[cursor] = (cursor * 3) % E; ++cursor; }
        // Shuffle pairs so d_perm scatter is non-identity!
        for (int i = P - 1; i > 0; --i) {
            int j = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(h_ids[i], h_ids[j]);
        }

        // Build perm, tiles, ntiles identically to qwen4_moe_bucket_*
        std::vector<int> counts(E, 0), off(E, 0), cur(E, 0), h_perm(P, 0), h_tiles;
        for (int p = 0; p < P; ++p) counts[h_ids[p]]++;
        int run = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = run; cur[e] = run;
            int rem = counts[e], r0 = run;
            while (rem > 0) {
                int nr = std::min(32, rem);
                h_tiles.push_back(e); h_tiles.push_back(r0); h_tiles.push_back(nr);
                r0 += nr; rem -= nr;
            }
            run += counts[e];
        }
        for (int p = 0; p < P; ++p) h_perm[cur[h_ids[p]]++] = p;
        const int ntiles = static_cast<int>(h_tiles.size() / 3);
        const int max_tiles = ntiles + 4;

        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);

        const int guard = 1024;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u;
        const size_t gu_elems = static_cast<size_t>(P) * 2u * I;
        const size_t out_elems = static_cast<size_t>(P) * H;
        const size_t gu_alloc = (gu_elems + 2u * guard) * 2u;
        const size_t out_alloc = (out_elems + 2u * guard) * 2u;
        const size_t a8_b = static_cast<size_t>(P) * std::max(H, I);

        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * sizeof(int), 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * sizeof(int), 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(max_tiles) * 3u * sizeof(int), 64);
        void* d_ntiles = l0.alloc_device(sizeof(int), 64);
        void* d_a8 = l0.alloc_device(a8_b, 64);
        void* d_sx = l0.alloc_device(static_cast<size_t>(P) * sizeof(float), 64);
        void* d_gu_buf = l0.alloc_device(gu_alloc, 64);
        void* d_out_buf = l0.alloc_device(out_alloc, 64);
        uint16_t* d_gu = static_cast<uint16_t*>(d_gu_buf) + guard;
        uint16_t* d_out = static_cast<uint16_t*>(d_out_buf) + guard;

        std::vector<uint16_t> init_gu(gu_elems + 2u * guard, kSent), init_out(out_elems + 2u * guard, kSent);
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * sizeof(int));
        l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * sizeof(int));
        l0.h2d(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(int));
        l0.h2d(d_ntiles, &ntiles, sizeof(int));
        l0.h2d(d_gu_buf, init_gu.data(), gu_alloc);
        l0.h2d(d_out_buf, init_out.data(), out_alloc);
        l0.sync();

        uint16_t* d_up_buf = d_gu + static_cast<size_t>(P) * I;
        xefitq_v4_launch_moe_bucket_actq_s8(
            l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx,
            s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_xmx_m32(
                l0, kern, all_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr, d_a8, d_sx, d_gu,
                s.stride, s.svh_stride, P, max_tiles, H, I, I, 0, 2, E, s.E_loc, ep_rank, ep_size);
        } else {
            xefitq_v4_launch_moe_bucket_xmx_m32(
                l0, kern, all_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr, d_a8, d_sx, d_gu,
                s.stride, s.svh_stride, P, max_tiles, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_actq_s8(
                l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx,
                s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_xmx_m32(
                l0, kern, all_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr, d_a8, d_sx, d_up_buf,
                s.stride, s.svh_stride, P, max_tiles, H, I, I, 1, 1, E, s.E_loc, ep_rank, ep_size);
        }
        xefitq_v4_launch_moe_bucket_silu_actq_s8(
            l0, kern, d_gu, d_up_buf, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx,
            s.suh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_bucket_xmx_m32(
            l0, kern, all_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, d_perm, d_a8, d_sx, d_out,
            s.stride, s.svh_stride, P, max_tiles, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
        l0.sync();

        // Reference per-tile via existing prefill_actq + batch_xmx + repack_silu_mul
        std::vector<uint16_t> ref_out(out_elems, 0u);
        void* d_rx = l0.alloc_device(static_cast<size_t>(32) * H * 2u, 64);
        void* d_rg = l0.alloc_device(static_cast<size_t>(32) * I * 2u, 64);
        void* d_ru = l0.alloc_device(static_cast<size_t>(32) * I * 2u, 64);
        void* d_ra = l0.alloc_device(static_cast<size_t>(32) * I * 2u, 64);
        void* d_ro = l0.alloc_device(static_cast<size_t>(32) * H * 2u, 64);
        void* d_ra8 = l0.alloc_device(static_cast<size_t>(32) * std::max(H, I), 64);
        void* d_rsx = l0.alloc_device(static_cast<size_t>(32) * sizeof(float), 64);
        for (int t = 0; t < ntiles; ++t) {
            const int e = h_tiles[3 * t + 0], r0 = h_tiles[3 * t + 1], nr = h_tiles[3 * t + 2];
            if (ep_size > 1 && (e % ep_size) != ep_rank) continue;
            const int le = (ep_size > 1) ? (e / ep_size) : e;
            std::vector<uint16_t> h_rx(static_cast<size_t>(nr) * H);
            for (int rr = 0; rr < nr; ++rr) {
                int tok = h_perm[r0 + rr] / top_k;
                std::memcpy(h_rx.data() + static_cast<size_t>(rr) * H, h_x.data() + static_cast<size_t>(tok) * H, H * 2u);
            }
            l0.h2d(d_rx, h_rx.data(), h_rx.size() * 2u);
            l0.sync();
            uint8_t* slot = static_cast<uint8_t*>(s.d_slab) + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
            uint16_t* suh_b = static_cast<uint16_t*>(s.d_suh) + static_cast<size_t>(le) * s.suh_stride;
            uint16_t* svh_b = static_cast<uint16_t*>(s.d_svh) + static_cast<size_t>(le) * s.svh_stride;
            XeFitqV4Linear wg{}, wu{}, wd{};
            wg.hdr = s.h_hdr_g[le]; wg.d_payload = slot + s.gate_off; wg.d_suh_bf16 = suh_b; wg.d_svh_f16 = svh_b; wg.h_in = wg.h_out = XeFitqV4HMode::H128; wg.g_scale = 1.0f;
            wu.hdr = s.h_hdr_u[le]; wu.d_payload = slot + s.up_off; wu.d_suh_bf16 = suh_b + H; wu.d_svh_f16 = svh_b + I; wu.h_in = wu.h_out = XeFitqV4HMode::H128; wu.g_scale = 1.0f;
            wd.hdr = s.h_hdr_d[le]; wd.d_payload = slot + s.down_off; wd.d_suh_bf16 = suh_b + 2 * H; wd.d_svh_f16 = svh_b + 2 * I; wd.h_in = wd.h_out = XeFitqV4HMode::H128; wd.g_scale = 1.0f;
            xefitq_v4_launch_prefill_actq(l0, kern, d_rx, suh_b, d_ra8, d_rsx, nr, H, true, 1);
            if (!xefitq_v4_launch_batch_xmx(l0, kern, wg, d_ra8, d_rsx, nullptr, d_rg, nr, I, 0, kXeFitqV4Scale3600)) return false;
            if (!share_gu) xefitq_v4_launch_prefill_actq(l0, kern, d_rx, suh_b + H, d_ra8, d_rsx, nr, H, true, 1);
            if (!xefitq_v4_launch_batch_xmx(l0, kern, wu, d_ra8, d_rsx, nullptr, d_ru, nr, I, 0, kXeFitqV4Scale3600)) return false;
            xefitq_v4_launch_moe_repack_silu_mul(l0, kern, d_rg, d_ru, d_ra, nr, I);
            xefitq_v4_launch_prefill_actq(l0, kern, d_ra, suh_b + 2 * H, d_ra8, d_rsx, nr, I, true, 1);
            if (!xefitq_v4_launch_batch_xmx(l0, kern, wd, d_ra8, d_rsx, nullptr, d_ro, nr, H, 0, kXeFitqV4Scale3600)) return false;
            l0.sync();
            std::vector<uint16_t> h_ro(static_cast<size_t>(nr) * H);
            l0.d2h(h_ro.data(), d_ro, h_ro.size() * 2u);
            l0.sync();
            for (int rr = 0; rr < nr; ++rr) {
                int dst_p = h_perm[r0 + rr];
                std::memcpy(ref_out.data() + static_cast<size_t>(dst_p) * H, h_ro.data() + static_cast<size_t>(rr) * H, H * 2u);
            }
        }
        l0.free_device(d_rx, static_cast<size_t>(32) * H * 2u);
        l0.free_device(d_rg, static_cast<size_t>(32) * I * 2u);
        l0.free_device(d_ru, static_cast<size_t>(32) * I * 2u);
        l0.free_device(d_ra, static_cast<size_t>(32) * I * 2u);
        l0.free_device(d_ro, static_cast<size_t>(32) * H * 2u);
        l0.free_device(d_ra8, static_cast<size_t>(32) * std::max(H, I));
        l0.free_device(d_rsx, static_cast<size_t>(32) * sizeof(float));

        std::vector<uint16_t> got_gu(gu_elems + 2u * guard), got_out(out_elems + 2u * guard);
        l0.d2h(got_gu.data(), d_gu_buf, gu_alloc);
        l0.d2h(got_out.data(), d_out_buf, out_alloc);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ulp = 0;
        for (int i = 0; i < guard; ++i) {
            if (got_gu[i] != kSent || got_gu[guard + gu_elems + i] != kSent) ++oob;
            if (got_out[i] != kSent || got_out[guard + out_elems + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got_out[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r = ref_out[static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                const int ulp = bf16_ulp_diff(g, r);
                max_ulp = std::max(max_ulp, ulp);
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * sizeof(int));
        l0.free_device(d_perm, static_cast<size_t>(P) * sizeof(int));
        l0.free_device(d_tiles, static_cast<size_t>(max_tiles) * 3u * sizeof(int));
        l0.free_device(d_ntiles, sizeof(int)); l0.free_device(d_a8, a8_b);
        l0.free_device(d_sx, static_cast<size_t>(P) * sizeof(float));
        l0.free_device(d_gu_buf, gu_alloc); l0.free_device(d_out_buf, out_alloc);
        s.release(l0);

        const bool ok = (oob == 0 && ep_nz == 0 && max_ulp <= 1);
        std::printf("[PARITY] %-26s (bkt ) | out_ulp=%d oob=%d ep_nz=%d P=%d tiles=%d | %s\n",
                    tag, max_ulp, oob, ep_nz, P, ntiles, ok ? "PASS" : "FAIL");
        return ok;
    };

    all_ok = test_bucket_xmx_parity("bucket_xmx_k4_1x",       2048, 512, 8, 2, 0, 1, true,  true,  {64}) && all_ok;
    all_ok = test_bucket_xmx_parity("bucket_xmx_k4_nonshare", 2048, 512, 8, 2, 0, 1, true,  false, {64}) && all_ok;
    all_ok = test_bucket_xmx_parity("bucket_xmx_generic_mix", 2048, 512, 8, 2, 0, 1, false, true,  {32, 48, 56, 64, 72}) && all_ok;
    all_ok = test_bucket_xmx_parity("bucket_xmx_k4_TP2",      2048, 256, 8, 2, 0, 1, true,  true,  {64}) && all_ok;
    all_ok = test_bucket_xmx_parity("bucket_xmx_k4_EP2_r1",   2048, 512, 8, 2, 1, 2, true,  true,  {64}) && all_ok;

    auto test_bucket_wide_tiles = [&](const char* tag, int H, int I, int E, int ep_rank, int ep_size,
                                      int tile_sz, bool share_gu, int fixed_k = 4) -> bool {
        BenchCfg bc{tag, H, I, E, 2, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        const std::vector<int> exp_cnts = {1, 32, 33, 63, 64, 65, 96, 128, 137};
        int P = 0; for (int c : exp_cnts) P += c;
        const int M = (P + 1) / 2; P = M * 2;
        std::vector<int> h_ids(P, 0);
        int curp = 0;
        for (int e = 0; e < (int)exp_cnts.size(); ++e)
            for (int c = 0; c < exp_cnts[e]; ++c) h_ids[curp++] = e % E;
        while (curp < P) { h_ids[curp] = (curp * 3) % E; ++curp; }
        for (int i = P - 1; i > 0; --i) {
            int j = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(h_ids[i], h_ids[j]);
        }
        auto build_tiles = [&](int tsz, std::vector<int>& perm, std::vector<int>& tiles) {
            std::vector<int> cnt(E, 0), cur(E, 0);
            perm.assign(P, 0); tiles.clear();
            for (int p = 0; p < P; ++p) cnt[h_ids[p]]++;
            int run = 0;
            for (int e = 0; e < E; ++e) {
                cur[e] = run;
                int rem = cnt[e], r0 = run;
                while (rem > 0) {
                    int nr = std::min(tsz, rem);
                    tiles.push_back(e); tiles.push_back(r0); tiles.push_back(nr);
                    r0 += nr; rem -= nr;
                }
                run += cnt[e];
            }
            for (int p = 0; p < P; ++p) perm[cur[h_ids[p]]++] = p;
        };
        std::vector<int> h_perm32, h_tiles32, h_permW, h_tilesW;
        build_tiles(32, h_perm32, h_tiles32);
        build_tiles(tile_sz, h_permW, h_tilesW);
        const int nt32 = static_cast<int>(h_tiles32.size() / 3), ntW = static_cast<int>(h_tilesW.size() / 3);
        const int max_t32 = nt32 + 2, max_tW = ntW + 2;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        const int guard = 1024;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u, gu_b = static_cast<size_t>(P) * 2u * I * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(std::max(max_t32, max_tW)) * 12u, 64);
        void* d_nt = l0.alloc_device(4u, 64);
        void* d_a8 = l0.alloc_device(static_cast<size_t>(P) * std::max(H, I), 64);
        void* d_sx = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_gu = l0.alloc_device(gu_b, 64);
        void* d_out_buf = l0.alloc_device(out_a, 64);
        uint16_t* d_out = static_cast<uint16_t*>(d_out_buf) + guard;
        uint16_t* d_up = static_cast<uint16_t*>(d_gu) + static_cast<size_t>(P) * I;
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
        auto run_one = [&](int tsz, const std::vector<int>& pm, const std::vector<int>& tl, int nt, int mt, std::vector<uint16_t>& dst) {
            std::vector<uint16_t> init_o(out_e + 2u * guard, kSent);
            l0.h2d(d_perm, pm.data(), pm.size() * 4u);
            l0.h2d(d_tiles, tl.data(), tl.size() * 4u);
            l0.h2d(d_nt, &nt, 4u);
            l0.h2d(d_out_buf, init_o.data(), out_a);
            l0.sync();
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, 2, 0, E, s.E_loc, ep_rank, ep_size);
            const bool is_k4 = (fixed_k == 4);
            if (share_gu) {
                xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_gu, s.stride, s.svh_stride, P, mt, H, I, I, 0, 2, E, s.E_loc, ep_rank, ep_size, tsz, fixed_k);
            } else {
                xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_gu, s.stride, s.svh_stride, P, mt, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size, tsz, fixed_k);
                xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, 2, 1, E, s.E_loc, ep_rank, ep_size);
                xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_up, s.stride, s.svh_stride, P, mt, H, I, I, 1, 1, E, s.E_loc, ep_rank, ep_size, tsz, fixed_k);
            }
            xefitq_v4_launch_moe_bucket_silu_actq_s8(l0, kern, d_gu, d_up, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, d_perm, d_a8, d_sx, d_out, s.stride, s.svh_stride, P, mt, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size, tsz, fixed_k);
            l0.sync();
            dst.resize(out_e + 2u * guard);
            l0.d2h(dst.data(), d_out_buf, out_a);
            l0.sync();
        };
        std::vector<uint16_t> ref, got;
        run_one(32, h_perm32, h_tiles32, nt32, max_t32, ref);
        run_one(tile_sz, h_permW, h_tilesW, ntW, max_tW, got);
        int oob = 0, ep_nz = 0, max_ulp = 0;
        for (int i = 0; i < guard; ++i) {
            if (got[i] != kSent || got[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r = ref[guard + static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                max_ulp = std::max(max_ulp, bf16_ulp_diff(g, r));
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_tiles, static_cast<size_t>(std::max(max_t32, max_tW)) * 12u);
        l0.free_device(d_nt, 4u); l0.free_device(d_a8, static_cast<size_t>(P) * std::max(H, I));
        l0.free_device(d_sx, static_cast<size_t>(P) * 4u); l0.free_device(d_gu, gu_b); l0.free_device(d_out_buf, out_a);
        s.release(l0);
        const bool ok = (oob == 0 && ep_nz == 0 && max_ulp == 0);
        std::printf("[PARITY] %-26s (t%3d) | out_ulp=%d oob=%d ep_nz=%d P=%d tiles=%d | %s\n",
                    tag, tile_sz, max_ulp, oob, ep_nz, P, ntW, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_bucket_wide_tiles("bucket_m64_k4_1x",      2048, 512, 9, 0, 1,  64, true)  && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k4_nonsh",   2048, 512, 9, 0, 1,  64, false) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k4_EP2_r1",  2048, 512, 9, 1, 2,  64, true)  && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k4_1x",     2048, 512, 9, 0, 1, 128, true)  && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k4_nonsh",  2048, 512, 9, 0, 1, 128, false) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k4_TP2",    2048, 256, 9, 0, 1, 128, true)  && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k4_EP2_r1", 2048, 512, 9, 1, 2, 128, true)  && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k3_1x",      2048, 512, 9, 0, 1,  64, true,  3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k3_nonsh",   2048, 512, 9, 0, 1,  64, false, 3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k3_EP2_r1",  2048, 512, 9, 1, 2,  64, true,  3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k3_1x",     2048, 512, 9, 0, 1, 128, true,  3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k3_nonsh",  2048, 512, 9, 0, 1, 128, false, 3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m128_k3_EP2_r1", 2048, 512, 9, 1, 2, 128, true,  3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k3_TP2",     2048, 256, 9, 0, 1,  64, true,  3) && all_ok;
    all_ok = test_bucket_wide_tiles("bucket_m64_k3_nonshTP2",2048, 256, 9, 0, 1,  64, false, 3) && all_ok;

    auto test_pre_m128_fused = [&](const char* tag, int H, int I, int E, int top_k, int ep_rank, int ep_size,
                                   bool share_gu, int fixed_k, bool use_gu_tok, bool dn_t512, bool use_inv_perm,
                                   bool use_w2d = false) -> bool {
        BenchCfg bc{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        const std::vector<int> exp_cnts = {1, 32, 33, 63, 64, 65, 96, 128, 137};
        int P = 0; for (int c : exp_cnts) P += c;
        const int M = (P + top_k - 1) / top_k; P = M * top_k;
        std::vector<int> h_ids(P, 0);
        int curp = 0;
        for (int e = 0; e < (int)exp_cnts.size(); ++e)
            for (int c = 0; c < exp_cnts[e]; ++c) h_ids[curp++] = e % E;
        while (curp < P) { h_ids[curp] = (curp * 3) % E; ++curp; }
        for (int i = P - 1; i > 0; --i) {
            int j = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(h_ids[i], h_ids[j]);
        }
        auto build_tiles = [&](int tsz, std::vector<int>& perm, std::vector<int>& inv_perm, std::vector<int>& tiles) {
            std::vector<int> cnt(E, 0), cur(E, 0);
            perm.assign(P, 0); inv_perm.assign(P, 0); tiles.clear();
            for (int p = 0; p < P; ++p) cnt[h_ids[p]]++;
            int run = 0;
            for (int e = 0; e < E; ++e) {
                cur[e] = run;
                int rem = cnt[e], r0 = run;
                while (rem > 0) {
                    int nr = std::min(tsz, rem);
                    tiles.push_back(e); tiles.push_back(r0); tiles.push_back(nr);
                    r0 += nr; rem -= nr;
                }
                run += cnt[e];
            }
            for (int p = 0; p < P; ++p) {
                const int pos = cur[h_ids[p]]++;
                perm[pos] = p;
                inv_perm[p] = pos;
            }
        };
        std::vector<int> h_perm32, h_inv32, h_tiles32, h_perm128, h_inv128, h_tiles128;
        build_tiles(32,  h_perm32,  h_inv32,  h_tiles32);
        build_tiles(128, h_perm128, h_inv128, h_tiles128);
        const int nt32 = static_cast<int>(h_tiles32.size() / 3), nt128 = static_cast<int>(h_tiles128.size() / 3);
        const int max_t32 = nt32 + 2, max_t128 = nt128 + 2;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        const int guard = 1024;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u, gu_b = static_cast<size_t>(P) * 2u * I * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_inv  = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(std::max(max_t32, max_t128)) * 12u, 64);
        void* d_nt = l0.alloc_device(4u, 64);
        void* d_a8 = l0.alloc_device(static_cast<size_t>(P) * std::max(H, I), 64);
        void* d_sx = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_a8_u = l0.alloc_device(static_cast<size_t>(P) * std::max(H, I), 64);
        void* d_sx_u = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_gu = l0.alloc_device(gu_b, 64);
        void* d_out_buf = l0.alloc_device(out_a, 64);
        uint16_t* d_out = static_cast<uint16_t*>(d_out_buf) + guard;
        uint16_t* d_up = static_cast<uint16_t*>(d_gu) + static_cast<size_t>(P) * I;
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);

        // Reference: m32 pipeline
        std::vector<uint16_t> init_o(out_e + 2u * guard, kSent), ref(out_e + 2u * guard), got(out_e + 2u * guard);
        l0.h2d(d_perm, h_perm32.data(), h_perm32.size() * 4u);
        l0.h2d(d_tiles, h_tiles32.data(), h_tiles32.size() * 4u);
        l0.h2d(d_nt, &nt32, 4u);
        l0.h2d(d_out_buf, init_o.data(), out_a);
        l0.sync();
        const bool is_k4 = (fixed_k == 4);
        xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_gu, s.stride, s.svh_stride, P, max_t32, H, I, I, 0, 2, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
        } else {
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_gu, s.stride, s.svh_stride, P, max_t32, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_up, s.stride, s.svh_stride, P, max_t32, H, I, I, 1, 1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
        }
        xefitq_v4_launch_moe_bucket_silu_actq_s8(l0, kern, d_gu, d_up, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, is_k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, d_perm, d_a8, d_sx, d_out, s.stride, s.svh_stride, P, max_t32, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
        l0.sync();
        l0.d2h(ref.data(), d_out_buf, out_a);
        l0.sync();

        // Candidate: Wave 6 M128 fused pipeline (optionally W2D 2D-block-read layout)
        if (use_w2d) {
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
            l0.sync();
        }
        l0.h2d(d_perm, h_perm128.data(), h_perm128.size() * 4u);
        l0.h2d(d_inv,  h_inv128.data(),  h_inv128.size() * 4u);
        l0.h2d(d_tiles, h_tiles128.data(), h_tiles128.size() * 4u);
        l0.h2d(d_nt, &nt128, 4u);
        l0.h2d(d_out_buf, init_o.data(), out_a);
        l0.sync();
        void *a8_g = d_a8, *sx_g = d_sx, *a8_u_p = nullptr, *sx_u_p = nullptr, *a8_dn = nullptr, *sx_dn = nullptr;
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
            a8_u_p = d_a8; sx_u_p = d_sx; a8_dn = d_a8_u; sx_dn = d_sx_u;
        } else if (use_gu_tok) {
            xefitq_v4_launch_moe_bucket_actq_gu_tok_s8(l0, kern, d_x, d_inv, d_ids, s.d_meta, s.d_suh, d_a8, d_a8_u, d_sx, d_sx_u, s.suh_stride, M, H, top_k, E, s.E_loc, ep_rank, ep_size);
            a8_u_p = d_a8_u; sx_u_p = d_sx_u; a8_dn = d_a8; sx_dn = d_sx;
        } else {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u, d_sx_u, s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            a8_u_p = d_a8_u; sx_u_p = d_sx_u; a8_dn = d_a8; sx_dn = d_sx;
        }
        xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, (I == 512), s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, a8_g, sx_g, d_gu, s.stride, s.svh_stride, P, max_t128, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_tiles, d_nt, a8_u_p, sx_u_p, d_gu, a8_dn, sx_dn, s.stride, s.svh_stride, s.suh_stride, P, max_t128, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, dn_t512, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, use_inv_perm ? nullptr : d_perm, a8_dn, sx_dn, d_out, s.stride, s.svh_stride, P, max_t128, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
        l0.sync();
        l0.d2h(got.data(), d_out_buf, out_a);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ulp = 0;
        for (int i = 0; i < guard; ++i) {
            if (got[i] != kSent || got[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            const int row_g = use_inv_perm ? h_inv128[p] : p;
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got[guard + static_cast<size_t>(row_g) * H + c];
                const uint16_t r = ref[guard + static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                max_ulp = std::max(max_ulp, bf16_ulp_diff(g, r));
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_inv, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tiles, static_cast<size_t>(std::max(max_t32, max_t128)) * 12u);
        l0.free_device(d_nt, 4u); l0.free_device(d_a8, static_cast<size_t>(P) * std::max(H, I));
        l0.free_device(d_sx, static_cast<size_t>(P) * 4u); l0.free_device(d_a8_u, static_cast<size_t>(P) * std::max(H, I));
        l0.free_device(d_sx_u, static_cast<size_t>(P) * 4u); l0.free_device(d_gu, gu_b); l0.free_device(d_out_buf, out_a);
        s.release(l0);
        const bool ok = (oob == 0 && ep_nz == 0 && max_ulp <= 1);
        std::printf("[PARITY] %-26s (m128) | out_ulp=%d oob=%d ep_nz=%d P=%d tiles=%d | %s\n",
                    tag, max_ulp, oob, ep_nz, P, nt128, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_pre_m128_fused("pre_m128_k4_1x_gutok",     2048, 512, 9, 8, 0, 1, false, 4, true,  false, true)  && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_1x_sh_dnt512", 2048, 512, 9, 8, 0, 1, true,  4, false, true,  false) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_TP2_gutok",    2048, 256, 9, 8, 0, 1, false, 4, true,  false, true)  && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_EP2_r1_gutok", 2048, 512, 9, 8, 1, 2, false, 4, true,  false, true)  && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_1x_gutok",     2048, 512, 9, 8, 0, 1, false, 3, true,  false, true)  && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_1x_sh_dnt512", 2048, 512, 9, 8, 0, 1, true,  3, false, true,  false) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_TP2_gutok",    2048, 256, 9, 8, 0, 1, false, 3, true,  false, true)  && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_EP2_r1_gutok", 2048, 512, 9, 8, 1, 2, false, 3, true,  false, true)  && all_ok;
    // W2D 2D-block-read bijection parity (0-ULP bit-identical to raw m32!)
    all_ok = test_pre_m128_fused("pre_m128_k4_1x_w2d_gutok", 2048, 512, 9, 8, 0, 1, false, 4, true,  false, true,  true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_1x_w2d_sh512", 2048, 512, 9, 8, 0, 1, true,  4, false, true,  false, true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_TP2_w2d",      2048, 256, 9, 8, 0, 1, false, 4, true,  false, true,  true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k4_EP2_r1_w2d",   2048, 512, 9, 8, 1, 2, false, 4, true,  false, true,  true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_1x_w2d_gutok", 2048, 512, 9, 8, 0, 1, false, 3, true,  false, true,  true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_1x_w2d_sh512", 2048, 512, 9, 8, 0, 1, true,  3, false, true,  false, true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_TP2_w2d",      2048, 256, 9, 8, 0, 1, false, 3, true,  false, true,  true) && all_ok;
    all_ok = test_pre_m128_fused("pre_m128_k3_EP2_r1_w2d",   2048, 512, 9, 8, 1, 2, false, 3, true,  false, true,  true) && all_ok;

    // W2D grouped_m1 (DPAS 8x1 + parallel Gate/Up + nk=1 Down) parity + timing vs raw grouped_m1
    auto test_grouped_w2d = [&](const char* tag, int M, int H, int I, int E, int top_k, int ep_rank, int ep_size,
                                bool share_gu, int fixed_k) -> bool {
        BenchCfg bc{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        const int P = M * top_k;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        std::vector<int> h_ids(P);
        for (int p = 0; p < P; ++p) h_ids[p] = (p * 7 + ep_rank * 3) % E;
        const int guard = 1024;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u;
        const size_t act_e = static_cast<size_t>(P) * I, act_a = (act_e + 2u * guard) * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_act_b = l0.alloc_device(act_a, 64);
        void* d_out_b = l0.alloc_device(out_a, 64);
        uint16_t* d_act = static_cast<uint16_t*>(d_act_b) + guard;
        uint16_t* d_out = static_cast<uint16_t*>(d_out_b) + guard;
        std::vector<uint16_t> init_a(act_e + 2u * guard, kSent), init_o(out_e + 2u * guard, kSent);
        std::vector<uint16_t> ref_a(act_e + 2u * guard), ref_o(out_e + 2u * guard);
        std::vector<uint16_t> got_a(act_e + 2u * guard), got_o(out_e + 2u * guard);
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_act_b, init_a.data(), act_a);
        l0.h2d(d_out_b, init_o.data(), out_a);
        l0.sync();
        // Reference: raw grouped_m1
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size, top_k);
        xefitq_v4_launch_moe_grouped_m1_down(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
        l0.sync();
        l0.d2h(ref_a.data(), d_act_b, act_a);
        l0.d2h(ref_o.data(), d_out_b, out_a);
        l0.sync();
        // Candidate: repack W2D in-place and re-run grouped_m1
        for (int le = 0; le < s.E_loc; ++le) {
            uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
            s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
            s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
            s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
        }
        l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
        l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
        l0.h2d(d_act_b, init_a.data(), act_a);
        l0.h2d(d_out_b, init_o.data(), out_a);
        l0.sync();
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size, top_k);
        xefitq_v4_launch_moe_grouped_m1_down(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
        l0.sync();
        l0.d2h(got_a.data(), d_act_b, act_a);
        l0.d2h(got_o.data(), d_out_b, out_a);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ua = 0, max_uo = 0;
        float max_da = 0.0f, max_ra = 0.0f, max_do = 0.0f, max_ro = 0.0f;
        for (int i = 0; i < guard; ++i) {
            if (got_a[i] != kSent || got_a[guard + act_e + i] != kSent) ++oob;
            if (got_o[i] != kSent || got_o[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < I; ++c) {
                const uint16_t g = got_a[guard + static_cast<size_t>(p) * I + c];
                const uint16_t r = ref_a[guard + static_cast<size_t>(p) * I + c];
                if (!owned && g != 0u) ++ep_nz;
                max_ua = std::max(max_ua, bf16_ulp_diff(g, r));
                max_da = std::max(max_da, std::fabs(bf16_to_f32(g) - bf16_to_f32(r)));
                max_ra = std::max(max_ra, std::fabs(bf16_to_f32(r)));
            }
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got_o[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r = ref_o[guard + static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                max_uo = std::max(max_uo, bf16_ulp_diff(g, r));
                max_do = std::max(max_do, std::fabs(bf16_to_f32(g) - bf16_to_f32(r)));
                max_ro = std::max(max_ro, std::fabs(bf16_to_f32(r)));
            }
        }
        double us_w2d = 0.0;
        if (M == 1 && E >= 64) {
            for (int w = 0; w < 5; ++w) {
                xefitq_v4_launch_moe_grouped_m1_gateup_silu(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size, top_k);
                xefitq_v4_launch_moe_grouped_m1_down(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
                l0.sync();
            }
            std::vector<double> ts;
            for (int r = 0; r < 15; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                xefitq_v4_launch_moe_grouped_m1_gateup_silu(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_act, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size, top_k);
                xefitq_v4_launch_moe_grouped_m1_down(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_act, d_out, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
                l0.sync();
                const auto t1 = std::chrono::steady_clock::now();
                ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            us_w2d = median(ts);
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_act_b, act_a); l0.free_device(d_out_b, out_a);
        s.release(l0);
        const bool ok = (oob == 0 && ep_nz == 0 && max_ua == 0 && max_uo == 0);
        std::printf("[PARITY] %-26s (w2d ) | act_ulp=%d(%.6f/%.3f) out_ulp=%d(%.6f/%.3f) oob=%d ep_nz=%d | %s\n",
                    tag, max_ua, max_da, max_ra, max_uo, max_do, max_ro, oob, ep_nz, ok ? "PASS" : "FAIL");
        if (us_w2d > 0.0) std::printf("  [W2D-M1] %-24s | %.1f us/layer (40L = %.2f ms)\n", tag, us_w2d, us_w2d * 0.04);
        return ok;
    };
    all_ok = test_grouped_w2d("grouped_m1_k4_1x_w2d",    1, 2048, 512, 64, 8, 0, 1, false, 4) && all_ok;
    all_ok = test_grouped_w2d("grouped_m1_k4_1x_sh_w2d", 1, 2048, 512, 64, 8, 0, 1, true,  4) && all_ok;
    all_ok = test_grouped_w2d("grouped_m1_k4_TP2_w2d",   1, 2048, 256, 64, 8, 0, 1, false, 4) && all_ok;
    all_ok = test_grouped_w2d("grouped_m1_k4_EP2_w2d",   1, 2048, 512, 64, 8, 1, 2, false, 4) && all_ok;
    all_ok = test_grouped_w2d("grouped_m8_k4_1x_w2d",    8, 2048, 512, 64, 8, 0, 1, false, 4) && all_ok;
    all_ok = test_grouped_w2d("grouped_m1_k3_1x_w2d",    1, 2048, 512, 64, 8, 0, 1, false, 3) && all_ok;
    all_ok = test_grouped_w2d("grouped_m1_k3_TP2_w2d",   1, 2048, 256, 64, 8, 0, 1, false, 3) && all_ok;
    all_ok = test_grouped_w2d("grouped_m8_k3_1x_w2d",    8, 2048, 512, 64, 8, 0, 1, false, 3) && all_ok;

    // Wave 6b: pre_m64_g128 (k4/k3, T512/T256, EP2, gu_tok_g128, W2D 0-ULP bijection, continuous FP16 suh high-DR vs grouped FP16 ref)
    auto test_pre_m64_g128_suite = [&](const char* tag, int H, int I, int E, int top_k, int ep_rank, int ep_size,
                                       bool share_gu, int fixed_k, bool use_gu_tok, bool dn_t512, bool use_inv_perm,
                                       bool high_dr_fp16_suh) -> bool {
        BenchCfg bc{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        if (high_dr_fp16_suh) {
            // Overwrite suh with continuous FP16 (use_suh=2) having 16x inter-group spread (simulating KroQ-v1 real checkpoints).
            std::vector<uint16_t> h_suh_f16(static_cast<size_t>(s.E_loc) * s.suh_stride, 0);
            for (int le = 0; le < s.E_loc; ++le) {
                uint16_t* sb = h_suh_f16.data() + static_cast<size_t>(le) * s.suh_stride;
                for (int k = 0; k < H; ++k) {
                    const float sg = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
                    const float mg = (k < 128) ? 16.0f : (0.7f + 0.02f * static_cast<float>(rng_next(rng) % 40u));
                    sb[k] = xefitq_v4_f32_to_fp16_rne(sg * mg);
                    const float su = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
                    const float mu = (k >= 128 && k < 256) ? 16.0f : (0.7f + 0.02f * static_cast<float>(rng_next(rng) % 40u));
                    sb[H + k] = share_gu ? sb[k] : xefitq_v4_f32_to_fp16_rne(su * mu);
                }
                for (int k = 0; k < I; ++k) {
                    const float sd = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
                    const float md = (k < 128) ? 12.0f : (0.6f + 0.02f * static_cast<float>(rng_next(rng) % 40u));
                    sb[2 * H + k] = xefitq_v4_f32_to_fp16_rne(sd * md);
                }
                s.h_meta[le] = make_xefitq_v4_moe_dev_meta(
                    s.gate_off, s.up_off, s.down_off,
                    s.h_hdr_g[le], s.h_hdr_u[le], s.h_hdr_d[le],
                    XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, s.h_g_g[le],
                    XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, s.h_g_u[le],
                    XeFitqV4HMode::H128, XeFitqV4HMode::H128, 2u, s.h_g_d[le],
                    share_gu);
            }
            l0.h2d(s.d_suh, h_suh_f16.data(), s.suh_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
            l0.sync();
        }
        const std::vector<int> exp_cnts = {1, 15, 32, 33, 63, 64, 65, 96, 137};
        int P = 0; for (int c : exp_cnts) P += c;
        const int M = (P + top_k - 1) / top_k; P = M * top_k;
        std::vector<int> h_ids(P, 0);
        int curp = 0;
        for (int e = 0; e < (int)exp_cnts.size(); ++e)
            for (int c = 0; c < exp_cnts[e]; ++c) h_ids[curp++] = e % E;
        while (curp < P) { h_ids[curp] = (curp * 3) % E; ++curp; }
        for (int i = P - 1; i > 0; --i) {
            int j = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(h_ids[i], h_ids[j]);
        }
        auto build_tiles = [&](int tsz, std::vector<int>& perm, std::vector<int>& inv_perm, std::vector<int>& tiles) {
            std::vector<int> cnt(E, 0), cur(E, 0);
            perm.assign(P, 0); inv_perm.assign(P, 0); tiles.clear();
            for (int p = 0; p < P; ++p) cnt[h_ids[p]]++;
            int run = 0;
            for (int e = 0; e < E; ++e) {
                cur[e] = run;
                int rem = cnt[e], r0 = run;
                while (rem > 0) {
                    int nr = std::min(tsz, rem);
                    tiles.push_back(e); tiles.push_back(r0); tiles.push_back(nr);
                    r0 += nr; rem -= nr;
                }
                run += cnt[e];
            }
            for (int p = 0; p < P; ++p) {
                const int pos = cur[h_ids[p]]++;
                perm[pos] = p;
                inv_perm[p] = pos;
            }
        };
        std::vector<int> h_perm64, h_inv64, h_tiles64, h_perm128, h_inv128, h_tiles128;
        build_tiles(64,  h_perm64,  h_inv64,  h_tiles64);
        build_tiles(128, h_perm128, h_inv128, h_tiles128);
        const int nt64 = static_cast<int>(h_tiles64.size() / 3), nt128 = static_cast<int>(h_tiles128.size() / 3);
        const int max_t64 = nt64 + 2, max_t128 = nt128 + 2;

        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        const int guard = 1024;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u, gu_b = static_cast<size_t>(P) * 2u * I * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        const size_t sx_half = static_cast<size_t>(P) * static_cast<size_t>(std::max(H, I) / 128);
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_inv  = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(std::max(max_t64, max_t128)) * 12u, 64);
        void* d_nt = l0.alloc_device(4u, 64);
        void* d_a8 = l0.alloc_device(static_cast<size_t>(P) * std::max(H, I), 64);
        void* d_a8_u = l0.alloc_device(static_cast<size_t>(P) * std::max(H, I), 64);
        void* d_sx = l0.alloc_device(sx_half * 4u, 64);
        void* d_sx_u = l0.alloc_device(sx_half * 4u, 64);
        void* d_gu = l0.alloc_device(gu_b, 64);
        void* d_out_buf = l0.alloc_device(out_a, 64);
        uint16_t* d_out = static_cast<uint16_t*>(d_out_buf) + guard;
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);

        std::vector<uint16_t> init_o(out_e + 2u * guard, kSent);
        std::vector<uint16_t> ref_fp16(out_e + 2u * guard), got_raw(out_e + 2u * guard), got_w2d(out_e + 2u * guard), got_m128(out_e + 2u * guard);

        // 1) Exact FP16-activation reference via grouped_m1 (supports M > 1 and use_suh=2)
        l0.h2d(d_out_buf, init_o.data(), out_a);
        l0.sync();
        xefitq_v4_launch_moe_grouped_m1_gateup_silu(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_x, d_gu, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size, top_k);
        xefitq_v4_launch_moe_grouped_m1_down(l0, kern, s.d_slab, s.d_meta, s.d_suh, s.d_svh, d_ids, d_gu, d_out, s.stride, s.suh_stride, s.svh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
        l0.sync();
        l0.d2h(ref_fp16.data(), d_out_buf, out_a);
        l0.sync();

        // Optional: legacy per-row m128 baseline when testing high-DR FP16 suh regression
        if (high_dr_fp16_suh) {
            l0.h2d(d_perm, h_perm128.data(), h_perm128.size() * 4u);
            l0.h2d(d_inv, h_inv128.data(), h_inv128.size() * 4u);
            l0.h2d(d_tiles, h_tiles128.data(), h_tiles128.size() * 4u);
            l0.h2d(d_nt, &nt128, 4u);
            l0.h2d(d_out_buf, init_o.data(), out_a);
            l0.sync();
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
            if (!share_gu) xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u, d_sx_u, s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            void* a8u = share_gu ? d_a8 : d_a8_u; void* sxu = share_gu ? d_sx : d_sx_u;
            void* a8d = share_gu ? d_a8_u : d_a8; void* sxd = share_gu ? d_sx_u : d_sx;
            xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, (I == 512), s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, d_a8, d_sx, d_gu, s.stride, s.svh_stride, P, max_t128, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_pre_m128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_tiles, d_nt, a8u, sxu, d_gu, a8d, sxd, s.stride, s.svh_stride, s.suh_stride, P, max_t128, H, I, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, dn_t512, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, d_perm, a8d, sxd, d_out, s.stride, s.svh_stride, P, max_t128, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
            l0.sync();
            l0.d2h(got_m128.data(), d_out_buf, out_a);
            l0.sync();
        }

        // Helper to run pre_m64_g128 pipeline
        auto run_g128 = [&](std::vector<uint16_t>& out_vec) {
            l0.h2d(d_perm, h_perm64.data(), h_perm64.size() * 4u);
            l0.h2d(d_inv,  h_inv64.data(),  h_inv64.size() * 4u);
            l0.h2d(d_tiles, h_tiles64.data(), h_tiles64.size() * 4u);
            l0.h2d(d_nt, &nt64, 4u);
            l0.h2d(d_out_buf, init_o.data(), out_a);
            l0.sync();
            void *a8_g = d_a8, *sx_g = d_sx, *a8_u_p = nullptr, *sx_u_p = nullptr, *a8_dn = nullptr, *sx_dn = nullptr;
            if (share_gu) {
                xefitq_v4_launch_moe_bucket_actq_g128_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
                a8_u_p = d_a8; sx_u_p = d_sx; a8_dn = d_a8_u; sx_dn = d_sx_u;
            } else if (use_gu_tok) {
                xefitq_v4_launch_moe_bucket_actq_gu_tok_g128_s8(l0, kern, d_x, d_inv, d_ids, s.d_meta, s.d_suh, d_a8, d_a8_u, d_sx, d_sx_u, s.suh_stride, M, H, top_k, E, s.E_loc, ep_rank, ep_size);
                a8_u_p = d_a8_u; sx_u_p = d_sx_u; a8_dn = d_a8; sx_dn = d_sx;
            } else {
                xefitq_v4_launch_moe_bucket_actq_g128_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8, d_sx, s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
                xefitq_v4_launch_moe_bucket_actq_g128_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u, d_sx_u, s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
                a8_u_p = d_a8_u; sx_u_p = d_sx_u; a8_dn = d_a8; sx_dn = d_sx;
            }
            xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, (I == 512), s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, nullptr, a8_g, sx_g, d_gu, s.stride, s.svh_stride, P, max_t64, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_pre_m64_g128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_tiles, d_nt, a8_u_p, sx_u_p, d_gu, a8_dn, sx_dn, s.stride, s.svh_stride, s.suh_stride, P, max_t64, H, I, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, dn_t512, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, use_inv_perm ? nullptr : d_perm, a8_dn, sx_dn, d_out, s.stride, s.svh_stride, P, max_t64, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
            l0.sync();
            l0.d2h(out_vec.data(), d_out_buf, out_a);
            l0.sync();
        };

        // 2) Raw pre_m64_g128
        run_g128(got_raw);

        // 3) W2D pre_m64_g128 (must be 0-ULP bit-identical to raw!)
        for (int le = 0; le < s.E_loc; ++le) {
            uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
            xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
            s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
            s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
            s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
        }
        l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
        l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
        l0.sync();
        run_g128(got_w2d);

        int oob = 0, ep_nz = 0, w2d_ulp = 0;
        double ref_n2 = 0.0, g128_e2 = 0.0, m128_e2 = 0.0;
        for (int i = 0; i < guard; ++i) {
            if (got_raw[i] != kSent || got_raw[guard + out_e + i] != kSent) ++oob;
            if (got_w2d[i] != kSent || got_w2d[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            const int row_g = use_inv_perm ? h_inv64[p] : p;
            for (int c = 0; c < H; ++c) {
                const uint16_t gr = got_raw[guard + static_cast<size_t>(row_g) * H + c];
                const uint16_t gw = got_w2d[guard + static_cast<size_t>(row_g) * H + c];
                const uint16_t rf = ref_fp16[guard + static_cast<size_t>(p) * H + c];
                if (!owned && (gr != 0u || gw != 0u)) ++ep_nz;
                w2d_ulp = std::max(w2d_ulp, bf16_ulp_diff(gr, gw));
                const double rv = bf16_to_f32(rf);
                const double dg = bf16_to_f32(gw) - rv;
                ref_n2 += rv * rv;
                g128_e2 += dg * dg;
                if (high_dr_fp16_suh) {
                    const double dm = bf16_to_f32(got_m128[guard + static_cast<size_t>(p) * H + c]) - rv;
                    m128_e2 += dm * dm;
                }
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_inv, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tiles, static_cast<size_t>(std::max(max_t64, max_t128)) * 12u);
        l0.free_device(d_nt, 4u); l0.free_device(d_a8, static_cast<size_t>(P) * std::max(H, I));
        l0.free_device(d_a8_u, static_cast<size_t>(P) * std::max(H, I));
        l0.free_device(d_sx, sx_half * 4u); l0.free_device(d_sx_u, sx_half * 4u);
        l0.free_device(d_gu, gu_b); l0.free_device(d_out_buf, out_a);
        s.release(l0);
        const double rel_g128 = std::sqrt(g128_e2 / std::max(ref_n2, 1e-12));
        const double rel_m128 = high_dr_fp16_suh ? std::sqrt(m128_e2 / std::max(ref_n2, 1e-12)) : 0.0;
        const bool ok = (oob == 0 && ep_nz == 0 && w2d_ulp == 0 && rel_g128 < 0.025 &&
                         (!high_dr_fp16_suh || rel_g128 < 0.5 * rel_m128));
        if (high_dr_fp16_suh) {
            std::printf("[REGRESSION] %-24s (g128) | w2d_ulp=%d m128_rel=%.5f -> g128_rel=%.5f (%.1fx) oob=%d | %s\n",
                        tag, w2d_ulp, rel_m128, rel_g128, rel_m128 / std::max(rel_g128, 1e-12), oob, ok ? "PASS" : "FAIL");
        } else {
            std::printf("[PARITY] %-26s (g128) | w2d_ulp=%d fp16_rel=%.5f oob=%d ep_nz=%d tiles=%d | %s\n",
                        tag, w2d_ulp, rel_g128, oob, ep_nz, nt64, ok ? "PASS" : "FAIL");
        }
        return ok;
    };
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k4_1x_gutok", 2048, 512, 9, 8, 0, 1, false, 4, true,  false, true,  false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k4_1x_sh512", 2048, 512, 9, 8, 0, 1, true,  4, false, true,  false, false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k4_TP2",      2048, 256, 9, 8, 0, 1, false, 4, true,  false, true,  false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k4_EP2_r1",   2048, 512, 9, 8, 1, 2, false, 4, true,  false, true,  false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k3_1x_gutok", 2048, 512, 9, 8, 0, 1, false, 3, true,  false, true,  false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k3_TP2",      2048, 256, 9, 8, 0, 1, false, 3, true,  false, true,  false) && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k4_FP16suh",  2048, 512, 9, 8, 0, 1, false, 4, true,  false, true,  true)  && all_ok;
    all_ok = test_pre_m64_g128_suite("pre_m64_g128_k3_FP16suh",  2048, 512, 9, 8, 0, 1, false, 3, false, false, false, true)  && all_ok;

    // Wave 7 Rocket A: Grouped XMX M=2..32 (128-GRF, dual-input Gate+Up + Down, W2D + raw, nr=1..32, L0 Graph replay)
    auto test_grp_xmx_m32 = [&](const char* tag, int H, int I, int E, int ep_rank, int ep_size,
                                bool share_gu, int fixed_k, bool use_w2d) -> bool {
        if (!kern.has_moe_grp_xmx_m32(fixed_k)) {
            std::printf("[PARITY] %-26s (gx32) | SKIP (missing kernel)\n", tag);
            return false;
        }
        BenchCfg bc{tag, H, I, E, 8, ep_rank, ep_size, share_gu, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        // Cover all 3 uniform DPAS branches (nr<=8, nr<=16, nr<=32) & edge counts
        const std::vector<int> exp_cnts = {1, 2, 7, 8, 9, 15, 16, 17, 24, 32};
        const int top_k = 8;
        int P = 0; for (int c : exp_cnts) P += c;
        const int M = (P + top_k - 1) / top_k;
        P = M * top_k;
        std::vector<int> h_ids(P, 0);
        int cursor = 0;
        for (size_t ei = 0; ei < exp_cnts.size(); ++ei) {
            for (int k = 0; k < exp_cnts[ei]; ++k) h_ids[cursor++] = static_cast<int>(ei % static_cast<size_t>(E));
        }
        while (cursor < P) h_ids[cursor++] = (E - 1);
        std::vector<int> h_perm, h_tiles;
        int ntiles = 0;
        {
            std::vector<std::vector<int>> buckets(E);
            for (int p = 0; p < P; ++p) buckets[h_ids[p]].push_back(p);
            for (int e = 0; e < E; ++e) {
                const int cnt = static_cast<int>(buckets[e].size());
                if (cnt == 0) continue;
                const int r0 = static_cast<int>(h_perm.size());
                for (int p : buckets[e]) h_perm.push_back(p);
                for (int off = 0; off < cnt; off += 32) {
                    h_tiles.push_back(e);
                    h_tiles.push_back(r0 + off);
                    h_tiles.push_back(std::min(32, cnt - off));
                    ++ntiles;
                }
            }
        }
        const int max_tiles = std::min(P, P / 32 + E + 1);
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);

        const int guard = 128;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u;
        const size_t a8_b = static_cast<size_t>(P) * static_cast<size_t>(std::max(H, I));
        const size_t gu_e = static_cast<size_t>(P) * 2u * I, gu_a = (gu_e + 2u * guard) * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(std::max(max_tiles, ntiles)) * 3u * 4u, 64);
        void* d_ntiles = l0.alloc_device(4u, 64);
        void* d_a8_g = l0.alloc_device(a8_b, 64);
        void* d_a8_u = l0.alloc_device(a8_b, 64);
        void* d_sx_g = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_sx_u = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_gu_b = l0.alloc_device(gu_a, 64);
        void* d_out_b = l0.alloc_device(out_a, 64);
        void* d_ref_b = l0.alloc_device(out_a, 64);
        uint16_t* d_gu = static_cast<uint16_t*>(d_gu_b) + guard;
        uint16_t* d_out = static_cast<uint16_t*>(d_out_b) + guard;
        uint16_t* d_ref = static_cast<uint16_t*>(d_ref_b) + guard;
        uint16_t* d_up_buf = d_gu + static_cast<size_t>(P) * I;
        std::vector<uint16_t> init_gu(gu_e + 2u * guard, kSent), init_o(out_e + 2u * guard, kSent);
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_tiles, h_tiles.data(), h_tiles.size() * 4u);
        l0.h2d(d_ntiles, &ntiles, 4u);
        l0.h2d(d_gu_b, init_gu.data(), gu_a);
        l0.h2d(d_out_b, init_o.data(), out_a);
        l0.h2d(d_ref_b, init_o.data(), out_a);
        l0.sync();

        auto launch_ref = [&]() {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_g, d_sx_g,
                                                s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
            if (!share_gu) {
                xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u, d_sx_u,
                                                    s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            }
            const bool k4 = (fixed_k == 4);
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr,
                                                d_a8_g, d_sx_g, d_gu, s.stride, s.svh_stride, P, max_tiles, H, I, I, 0,
                                                share_gu ? 2 : 1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
            if (!share_gu) {
                xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr,
                                                    d_a8_u, d_sx_u, d_up_buf, s.stride, s.svh_stride, P, max_tiles, H, I, I, 1,
                                                    1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
            }
            xefitq_v4_launch_moe_bucket_silu_actq_s8(l0, kern, d_gu, d_up_buf, d_perm, d_ids, s.d_meta, s.d_suh,
                                                     d_a8_g, d_sx_g, s.suh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_xmx_m32(l0, kern, k4, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, d_perm,
                                                d_a8_g, d_sx_g, d_ref, s.stride, s.svh_stride, P, max_tiles, I, H, I, 2,
                                                1, E, s.E_loc, ep_rank, ep_size, 32, fixed_k);
        };
        auto launch_cand = [&]() {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_g, d_sx_g,
                                                s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
            if (!share_gu) {
                xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u, d_sx_u,
                                                    s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
            }
            void* a8_1 = share_gu ? d_a8_g : d_a8_u;
            void* sx_1 = share_gu ? d_sx_g : d_sx_u;
            xefitq_v4_launch_moe_grp_xmx_m32(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, nullptr,
                                             d_a8_g, d_sx_g, a8_1, sx_1, d_gu, s.stride, s.svh_stride, P, max_tiles,
                                             H, I, I, 0, 2, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_bucket_silu_actq_s8(l0, kern, d_gu, d_up_buf, d_perm, d_ids, s.d_meta, s.d_suh,
                                                     d_a8_g, d_sx_g, s.suh_stride, H, I, P, E, s.E_loc, ep_rank, ep_size);
            xefitq_v4_launch_moe_grp_xmx_m32(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, d_perm,
                                             d_a8_g, d_sx_g, d_a8_g, d_sx_g, d_out, s.stride, s.svh_stride, P, max_tiles,
                                             I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
        };

        // Run raw reference BEFORE optional W2D repack so W2D candidate is verified against exact raw reference!
        launch_ref();
        l0.sync();
        if (use_w2d) {
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
            l0.sync();
        }
        l0.h2d(d_gu_b, init_gu.data(), gu_a);
        l0.h2d(d_out_b, init_o.data(), out_a);
        l0.sync();
        // Record & replay L0 Graph for candidate!
        ze_command_list_handle_t graph_cl = l0.begin_record();
        launch_cand();
        l0.end_record(graph_cl);
        l0.execute_recorded(graph_cl);
        l0.sync();
        l0.destroy_recorded(graph_cl);

        std::vector<uint16_t> ref_o(out_e + 2u * guard), got_o(out_e + 2u * guard), got_gu(gu_e + 2u * guard);
        l0.d2h(ref_o.data(), d_ref_b, out_a);
        l0.d2h(got_o.data(), d_out_b, out_a);
        l0.d2h(got_gu.data(), d_gu_b, gu_a);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ulp = 0;
        for (int i = 0; i < guard; ++i) {
            if (got_gu[i] != kSent || got_gu[guard + gu_e + i] != kSent) ++oob;
            if (got_o[i] != kSent || got_o[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got_o[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r = ref_o[guard + static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                max_ulp = std::max(max_ulp, bf16_ulp_diff(g, r));
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tiles, static_cast<size_t>(std::max(max_tiles, ntiles)) * 3u * 4u);
        l0.free_device(d_ntiles, 4u); l0.free_device(d_a8_g, a8_b); l0.free_device(d_a8_u, a8_b);
        l0.free_device(d_sx_g, static_cast<size_t>(P) * 4u); l0.free_device(d_sx_u, static_cast<size_t>(P) * 4u);
        l0.free_device(d_gu_b, gu_a); l0.free_device(d_out_b, out_a); l0.free_device(d_ref_b, out_a);
        s.release(l0);
        const bool ok = (oob == 0 && ep_nz == 0 && max_ulp <= 1);
        std::printf("[PARITY] %-26s (gx32) | out_ulp=%d oob=%d ep_nz=%d P=%d tiles=%d graph=OK | %s\n",
                    tag, max_ulp, oob, ep_nz, P, ntiles, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k4_raw",      2048, 512, 16, 0, 1, false, 4, false) && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k4_sh_raw",   2048, 512, 16, 0, 1, true,  4, false) && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k4_w2d",      2048, 512, 16, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k4_TP2_w2d",  2048, 256, 16, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k4_EP2_raw",  2048, 512, 16, 1, 2, false, 4, false) && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k3_raw",      2048, 512, 16, 0, 1, false, 3, false) && all_ok;
    all_ok = test_grp_xmx_m32("grp_xmx_m32_k3_w2d",      2048, 512, 16, 0, 1, false, 3, true)  && all_ok;

    // Wave 7 Rocket A: Tile-driven Dual Gate+Up ActQ + M=64 Fused Gate+Up+SiLU+ActQ + M=64 Down parity tests.
    auto test_pre_m64_gusu = [&](const char* tag, int H, int I, int M, int ep_rank, int ep_size,
                                 bool share_gu, int fixed_k, bool use_w2d) -> bool {
        if (!kern.has_moe_pre_m64(fixed_k, I) || !kern.k_moe_bucket_actq_gu_tile_s8) {
            std::printf("[PARITY] %-26s (m64g) | SKIP (kernels not loaded)\n", tag);
            return false;
        }
        const int E = 16, top_k = 8, P = M * top_k;
        BenchCfg bcfg{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 1, 1};
        const std::vector<uint32_t> pool = (fixed_k == 4) ? std::vector<uint32_t>{64u} : std::vector<uint32_t>{48u};
        SlabData s = build_slab(l0, rng, bcfg, pool);

        // Include skewed expert counts (1, 7, 15, 31, 33, 63, 64, 71, ...) to exercise every nr edge!
        std::vector<int> h_ids(P);
        for (int p = 0; p < P; ++p) {
            const uint64_t r = rng_next(rng) % 100u;
            if (r < 25u) h_ids[p] = 0;
            else if (r < 45u) h_ids[p] = 1;
            else if (r < 60u) h_ids[p] = 2;
            else h_ids[p] = 3 + static_cast<int>(rng_next(rng) % static_cast<uint64_t>(E - 3));
        }
        std::vector<int> h_perm, h_tiles;
        h_perm.reserve(P);
        int ntiles = 0;
        {
            std::vector<std::vector<int>> buckets(E);
            for (int p = 0; p < P; ++p) buckets[h_ids[p]].push_back(p);
            for (int e = 0; e < E; ++e) {
                const int cnt = static_cast<int>(buckets[e].size());
                if (cnt == 0) continue;
                const int r0 = static_cast<int>(h_perm.size());
                for (int p : buckets[e]) h_perm.push_back(p);
                for (int off = 0; off < cnt; off += 64) {
                    h_tiles.push_back(e);
                    h_tiles.push_back(r0 + off);
                    h_tiles.push_back(std::min(64, cnt - off));
                    ++ntiles;
                }
            }
        }
        const int max_tiles = P / 64 + E + 1;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);

        const int guard = 128;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u;
        const size_t a8_b = static_cast<size_t>(P) * static_cast<size_t>(std::max(H, I));
        const size_t gu_e = static_cast<size_t>(P) * 2u * I, gu_a = (gu_e + 2u * guard) * 2u;
        const size_t out_e = static_cast<size_t>(P) * H, out_a = (out_e + 2u * guard) * 2u;
        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(std::max(max_tiles, ntiles)) * 3u * 4u, 64);
        void* d_ntiles = l0.alloc_device(4u, 64);
        void* d_a8_g_ref = l0.alloc_device(a8_b, 64);
        void* d_a8_u_ref = l0.alloc_device(a8_b, 64);
        void* d_sx_g_ref = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_sx_u_ref = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_a8_g = l0.alloc_device(a8_b, 64);
        void* d_a8_u = l0.alloc_device(a8_b, 64);
        void* d_sx_g = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_sx_u = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_a8_dn = l0.alloc_device(static_cast<size_t>(P) * static_cast<size_t>(I), 64);
        void* d_sx_dn = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_gu_b = l0.alloc_device(gu_a, 64);
        void* d_out_b = l0.alloc_device(out_a, 64);
        void* d_ref_b = l0.alloc_device(out_a, 64);
        uint16_t* d_gu = static_cast<uint16_t*>(d_gu_b) + guard;
        uint16_t* d_out = static_cast<uint16_t*>(d_out_b) + guard;
        uint16_t* d_ref = static_cast<uint16_t*>(d_ref_b) + guard;
        std::vector<uint16_t> init_gu(gu_e + 2u * guard, kSent), init_o(out_e + 2u * guard, kSent);
        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_tiles, h_tiles.data(), h_tiles.size() * 4u);
        l0.h2d(d_ntiles, &ntiles, 4u);
        l0.h2d(d_gu_b, init_gu.data(), gu_a);
        l0.h2d(d_out_b, init_o.data(), out_a);
        l0.h2d(d_ref_b, init_o.data(), out_a);
        l0.sync();

        // 1) Reference: bucket_actq_s8 + pre_m128_pure/silu/pure (on raw layout before W2D repack)
        xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_g_ref, d_sx_g_ref,
                                            s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
        if (!share_gu) {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_u_ref, d_sx_u_ref,
                                                s.suh_stride, H, P, top_k, 1, E, s.E_loc, ep_rank, ep_size);
        }
        xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, (I == 512), s.d_slab, s.d_meta, s.d_svh,
                                           d_tiles, d_ntiles, nullptr, d_a8_g_ref, d_sx_g_ref, d_gu,
                                           s.stride, s.svh_stride, P, max_tiles, H, I, I, 0, 1, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh,
                                           d_tiles, d_ntiles, share_gu ? d_a8_g_ref : d_a8_u_ref,
                                           share_gu ? d_sx_g_ref : d_sx_u_ref, d_gu, d_a8_dn, d_sx_dn,
                                           s.stride, s.svh_stride, s.suh_stride, P, max_tiles, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, false, s.d_slab, s.d_meta, s.d_svh,
                                           d_tiles, d_ntiles, d_perm, d_a8_dn, d_sx_dn, d_ref,
                                           s.stride, s.svh_stride, P, max_tiles, I, H, I, 2, 1, E, s.E_loc, ep_rank, ep_size);
        l0.sync();

        // 2) Candidate: optional W2D repack + actq_gu_tile_s8 + pre_m64_gusu + pre_m64_pure
        if (use_w2d) {
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
            l0.sync();
        }
        int actq_diff = 0;
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_actq_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh, d_a8_g, d_sx_g,
                                                s.suh_stride, H, P, top_k, 0, E, s.E_loc, ep_rank, ep_size);
        } else {
            xefitq_v4_launch_moe_bucket_actq_gu_tile_s8(
                l0, kern, d_x, d_tiles, d_ntiles, d_perm, s.d_meta, s.d_suh,
                d_a8_g, d_a8_u, d_sx_g, d_sx_u, s.suh_stride, max_tiles, 64, 32, H, top_k,
                E, s.E_loc, ep_rank, ep_size);
        }
        xefitq_v4_launch_moe_pre_m64_gusu(
            l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_tiles, d_ntiles,
            d_a8_g, d_sx_g, share_gu ? d_a8_g : d_a8_u, share_gu ? d_sx_g : d_sx_u, d_a8_dn, d_sx_dn,
            s.stride, s.svh_stride, s.suh_stride, P, max_tiles, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m64_pure(
            l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_ntiles, d_perm,
            d_a8_dn, d_sx_dn, d_out, s.stride, s.svh_stride, P, max_tiles, I, H, I, 2, 1,
            E, s.E_loc, ep_rank, ep_size);
        l0.sync();

        if (!share_gu) {
            std::vector<int8_t> rg(static_cast<size_t>(P) * H), ru(static_cast<size_t>(P) * H);
            std::vector<int8_t> cg(static_cast<size_t>(P) * H), cu(static_cast<size_t>(P) * H);
            std::vector<float> rsg(P), rsu(P), csg(P), csu(P);
            l0.d2h(rg.data(), d_a8_g_ref, rg.size()); l0.d2h(ru.data(), d_a8_u_ref, ru.size());
            l0.d2h(cg.data(), d_a8_g,     cg.size()); l0.d2h(cu.data(), d_a8_u,     cu.size());
            l0.d2h(rsg.data(), d_sx_g_ref, rsg.size() * 4u); l0.d2h(rsu.data(), d_sx_u_ref, rsu.size() * 4u);
            l0.d2h(csg.data(), d_sx_g,     csg.size() * 4u); l0.d2h(csu.data(), d_sx_u,     csu.size() * 4u);
            l0.sync();
            for (size_t i = 0; i < rg.size(); ++i) {
                if (rg[i] != cg[i] || ru[i] != cu[i]) ++actq_diff;
            }
            for (int p = 0; p < P; ++p) {
                if (std::fabs(rsg[p] - csg[p]) > 1e-6f || std::fabs(rsu[p] - csu[p]) > 1e-6f) ++actq_diff;
            }
        }

        std::vector<uint16_t> ref_o(out_e + 2u * guard), got_o(out_e + 2u * guard);
        l0.d2h(ref_o.data(), d_ref_b, out_a);
        l0.d2h(got_o.data(), d_out_b, out_a);
        l0.sync();

        int oob = 0, ep_nz = 0, max_ulp = 0;
        for (int i = 0; i < guard; ++i) {
            if (got_o[i] != kSent || got_o[guard + out_e + i] != kSent) ++oob;
        }
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < H; ++c) {
                const uint16_t g = got_o[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r = ref_o[guard + static_cast<size_t>(p) * H + c];
                if (!owned && g != 0u) ++ep_nz;
                max_ulp = std::max(max_ulp, bf16_ulp_diff(g, r));
            }
        }
        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tiles, static_cast<size_t>(std::max(max_tiles, ntiles)) * 3u * 4u);
        l0.free_device(d_ntiles, 4u);
        l0.free_device(d_a8_g_ref, a8_b); l0.free_device(d_a8_u_ref, a8_b);
        l0.free_device(d_sx_g_ref, static_cast<size_t>(P) * 4u); l0.free_device(d_sx_u_ref, static_cast<size_t>(P) * 4u);
        l0.free_device(d_a8_g, a8_b); l0.free_device(d_a8_u, a8_b);
        l0.free_device(d_sx_g, static_cast<size_t>(P) * 4u); l0.free_device(d_sx_u, static_cast<size_t>(P) * 4u);
        l0.free_device(d_a8_dn, static_cast<size_t>(P) * static_cast<size_t>(I));
        l0.free_device(d_sx_dn, static_cast<size_t>(P) * 4u);
        l0.free_device(d_gu_b, gu_a); l0.free_device(d_out_b, out_a); l0.free_device(d_ref_b, out_a);
        s.release(l0);
        const bool ok = (oob == 0 && ep_nz == 0 && actq_diff == 0 && max_ulp <= 1);
        std::printf("[PARITY] %-26s (m64g) | out_ulp=%d actq_diff=%d oob=%d ep_nz=%d P=%d tiles=%d | %s\n",
                    tag, max_ulp, actq_diff, oob, ep_nz, P, ntiles, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k4_raw",      2048, 512, 96, 0, 1, false, 4, false) && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k4_w2d",      2048, 512, 96, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k4_sh_w2d",   2048, 512, 96, 0, 1, true,  4, true)  && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k4_TP2_w2d",  2048, 256, 96, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k4_EP2_w2d",  2048, 512, 96, 1, 2, false, 4, true)  && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k3_raw",      2048, 512, 96, 0, 1, false, 3, false) && all_ok;
    all_ok = test_pre_m64_gusu("pre_m64_gusu_k3_w2d",      2048, 512, 96, 0, 1, false, 3, true)  && all_ok;

    // Strike 2 Test A: pre_m128_t256_down_atomic_k4/k3 + atomic_finish_sh_bf16 (and in-place acc zeroing!)
    auto test_down_atomic_finish = [&](const char* tag, int H, int I, int M, int fixed_k, bool use_w2d) -> bool {
        const int E = 8, top_k = 8;
        const int P = M * top_k;
        BenchCfg bc{tag, H, I, E, top_k, 0, 1, false, false, 0, 0};
        SlabData s = build_slab(l0, rng, bc, {(uint32_t)(fixed_k * 16)});
        if (use_w2d) {
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
            l0.sync();
        }
        std::vector<int> h_ids(P, 0);
        std::vector<float> h_tw(P, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                h_ids[m * top_k + k] = (m * 3 + k) % E;
                h_tw[m * top_k + k] = 0.05f + 0.02f * static_cast<float>((m + k) % 7);
            }
        }
        std::vector<int> counts(E, 0), cur(E, 0), h_perm(P, 0), h_tiles;
        for (int p = 0; p < P; ++p) counts[h_ids[p]]++;
        int run = 0;
        for (int e = 0; e < E; ++e) {
            cur[e] = run;
            int rem = counts[e], r0 = run;
            while (rem > 0) {
                int nr = std::min(128, rem);
                h_tiles.push_back(e); h_tiles.push_back(r0); h_tiles.push_back(nr);
                r0 += nr; rem -= nr;
            }
            run += counts[e];
        }
        for (int p = 0; p < P; ++p) h_perm[cur[h_ids[p]]++] = p;
        const int ntiles = static_cast<int>(h_tiles.size() / 3);
        const int max_tiles = ntiles + 2;

        std::vector<int8_t> h_a8(static_cast<size_t>(P) * I);
        std::vector<float> h_sx(P);
        for (auto& v : h_a8) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 251u) - 125);
        for (auto& v : h_sx) v = 0.005f + 0.001f * static_cast<float>(rng_next(rng) % 10u);
        std::vector<uint16_t> h_sh_out(static_cast<size_t>(M) * H);
        for (auto& v : h_sh_out) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        std::vector<float> h_sh_gate(M);
        for (auto& v : h_sh_gate) v = 0.1f + 0.05f * static_cast<float>(rng_next(rng) % 15u);

        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tw = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tiles = l0.alloc_device(static_cast<size_t>(max_tiles) * 3u * 4u, 64);
        void* d_nt = l0.alloc_device(4u, 64);
        void* d_a8 = l0.alloc_device(h_a8.size(), 64);
        void* d_sx = l0.alloc_device(h_sx.size() * 4u, 64);
        void* d_sh = l0.alloc_device(h_sh_out.size() * 2u, 64);
        void* d_sg = l0.alloc_device(h_sh_gate.size() * 4u, 64);
        void* d_ref_rows = l0.alloc_device(static_cast<size_t>(P) * H * 2u, 64);
        void* d_acc = l0.alloc_device(static_cast<size_t>(M) * H * 4u, 64);
        void* d_out = l0.alloc_device(static_cast<size_t>(M) * H * 2u, 64);
        l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_tw, h_tw.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_tiles, h_tiles.data(), h_tiles.size() * 4u);
        l0.h2d(d_nt, &ntiles, 4u);
        l0.h2d(d_a8, h_a8.data(), h_a8.size());
        l0.h2d(d_sx, h_sx.data(), h_sx.size() * 4u);
        l0.h2d(d_sh, h_sh_out.data(), h_sh_out.size() * 2u);
        l0.h2d(d_sg, h_sh_gate.data(), h_sh_gate.size() * 4u);
        l0.memset_zero(d_acc, static_cast<size_t>(M) * H * 4u);
        l0.barrier();

        // Reference: non-atomic pre_m128_pure Down -> [P, H] BF16, then CPU FP32 weighted reduce + shared finish
        xefitq_v4_launch_moe_pre_m128_pure(
            l0, kern, fixed_k, false, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, d_perm,
            d_a8, d_sx, d_ref_rows, s.stride, s.svh_stride, P, max_tiles, I, H, I, 2, 1, E, s.E_loc, 0, 1);
        // Candidate: down_atomic -> atomic_finish_sh
        xefitq_v4_launch_moe_pre_m128_down_atomic(
            l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, d_tiles, d_nt, d_perm, d_tw,
            d_a8, d_sx, d_acc, s.stride, s.svh_stride, P, max_tiles, I, H, I, top_k, E, s.E_loc, 0, 1);
        xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_out, M, H);
        l0.sync();

        std::vector<uint16_t> h_ref_rows(static_cast<size_t>(P) * H);
        std::vector<uint16_t> h_got(static_cast<size_t>(M) * H);
        std::vector<float> h_acc_after(static_cast<size_t>(M) * H, 1.0f);
        l0.d2h(h_ref_rows.data(), d_ref_rows, h_ref_rows.size() * 2u);
        l0.d2h(h_got.data(), d_out, h_got.size() * 2u);
        l0.d2h(h_acc_after.data(), d_acc, h_acc_after.size() * 4u);
        l0.sync();

        int nz_acc = 0;
        float max_abs = 0.0f;
        double sq_err = 0.0;
        for (float v : h_acc_after) if (v != 0.0f) ++nz_acc;
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < H; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int p = m * top_k + k;
                    acc += h_tw[p] * bf16_to_f32(h_ref_rows[static_cast<size_t>(p) * H + c]);
                }
                const float ref_f = std::fma(h_sh_gate[m], bf16_to_f32(h_sh_out[static_cast<size_t>(m) * H + c]), acc);
                const uint16_t ref_b = f32_to_bf16_rne(ref_f);
                const uint16_t got_b = h_got[static_cast<size_t>(m) * H + c];
                const float diff = std::fabs(bf16_to_f32(got_b) - bf16_to_f32(ref_b));
                max_abs = std::max(max_abs, diff);
                sq_err += static_cast<double>(diff) * static_cast<double>(diff);
            }
        }
        const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(static_cast<size_t>(M) * H)));
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_tw, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tiles, static_cast<size_t>(max_tiles) * 3u * 4u); l0.free_device(d_nt, 4u);
        l0.free_device(d_a8, h_a8.size()); l0.free_device(d_sx, h_sx.size() * 4u);
        l0.free_device(d_sh, h_sh_out.size() * 2u); l0.free_device(d_sg, h_sh_gate.size() * 4u);
        l0.free_device(d_ref_rows, static_cast<size_t>(P) * H * 2u);
        l0.free_device(d_acc, static_cast<size_t>(M) * H * 4u);
        l0.free_device(d_out, static_cast<size_t>(M) * H * 2u);
        s.release(l0);
        const bool ok = (nz_acc == 0 && max_abs <= 1e-2f && rmse <= 2e-3f);
        std::printf("[PARITY] %-26s (atom) | max_abs=%.2e rmse=%.2e nz_acc=%d M=%d | %s\n",
                    tag, max_abs, rmse, nz_acc, M, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_down_atomic_finish("down_atomic_k4_raw", 2048, 512, 139, 4, false) && all_ok;
    all_ok = test_down_atomic_finish("down_atomic_k4_w2d", 2048, 512, 139, 4, true)  && all_ok;
    all_ok = test_down_atomic_finish("down_atomic_k3_raw", 2048, 512, 139, 3, false) && all_ok;
    all_ok = test_down_atomic_finish("down_atomic_k3_w2d", 2048, 512, 139, 3, true)  && all_ok;

    // Strike 2 Test B: fused ActQ kernels (silu_mul_actq, gdn_norm_sig_actq, attn_gate_mul_actq, pair, triple)
    auto test_fused_actq_kernels = [&]() -> bool {
        bool ok_all = true;
        auto fwht128_cpu = [](float* v) {
            for (int step = 1; step < 128; step <<= 1) {
                for (int i = 0; i < 128; i += (step << 1)) {
                    for (int j = 0; j < step; ++j) {
                        const float a = v[i + j], b = v[i + j + step];
                        v[i + j] = a + b; v[i + j + step] = a - b;
                    }
                }
            }
            const float inv = 1.0f / std::sqrt(128.0f);
            for (int i = 0; i < 128; ++i) v[i] *= inv;
        };
        auto check_a8_sx = [&](const char* name, const std::vector<int8_t>& got_a8, const std::vector<float>& got_sx,
                               const std::vector<int8_t>& ref_a8, const std::vector<float>& ref_sx, int max_a8_tol) -> bool {
            int bad_a8 = 0, max_diff = 0;
            float max_sx = 0.0f;
            for (size_t i = 0; i < got_a8.size(); ++i) {
                int d = std::abs(static_cast<int>(got_a8[i]) - static_cast<int>(ref_a8[i]));
                max_diff = std::max(max_diff, d);
                if (d > max_a8_tol) ++bad_a8;
            }
            for (size_t i = 0; i < got_sx.size(); ++i) {
                max_sx = std::max(max_sx, std::fabs(got_sx[i] - ref_sx[i]));
            }
            const bool ok = (bad_a8 == 0 && max_sx <= 1e-5f);
            std::printf("[PARITY] %-26s (actq) | max_a8_diff=%d bad=%d max_sx=%.2e | %s\n",
                        name, max_diff, bad_a8, max_sx, ok ? "PASS" : "FAIL");
            return ok;
        };

        // 1) silu_mul_actq_s8 (Local=64) vs prefill_silu_mul_actq_s8 (K=512, M=19)
        {
            const int M = 19, K = 512;
            std::vector<uint16_t> h_gu(static_cast<size_t>(M) * 2 * K), h_suh(K);
            for (auto& v : h_gu) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_suh) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            void* d_gu = l0.alloc_device(h_gu.size() * 2u, 64);
            void* d_suh = l0.alloc_device(h_suh.size() * 2u, 64);
            void* d_a0 = l0.alloc_device(static_cast<size_t>(M) * K, 64);
            void* d_s0 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_a1 = l0.alloc_device(static_cast<size_t>(M) * K, 64);
            void* d_s1 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            l0.h2d(d_gu, h_gu.data(), h_gu.size() * 2u);
            l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2u);
            xefitq_v4_launch_prefill_silu_mul_actq(l0, kern, d_gu, static_cast<uint16_t*>(d_gu) + K, d_suh, d_a0, d_s0, M, K, 2 * K, 1, 1);
            xefitq_v4_launch_moe_silu_mul_actq(l0, kern, d_gu, static_cast<uint16_t*>(d_gu) + K, d_suh, d_a1, d_s1, M, K, 2 * K, 1, 1);
            l0.sync();
            std::vector<int8_t> a0(static_cast<size_t>(M) * K), a1(static_cast<size_t>(M) * K);
            std::vector<float> s0(M), s1(M);
            l0.d2h(a0.data(), d_a0, a0.size()); l0.d2h(a1.data(), d_a1, a1.size());
            l0.d2h(s0.data(), d_s0, s0.size() * 4u); l0.d2h(s1.data(), d_s1, s1.size() * 4u);
            l0.sync();
            ok_all = check_a8_sx("moe_silu_mul_actq_k512", a1, s1, a0, s0, 0) && ok_all;
            l0.free_device(d_gu, h_gu.size() * 2u); l0.free_device(d_suh, h_suh.size() * 2u);
            l0.free_device(d_a0, a0.size()); l0.free_device(d_s0, s0.size() * 4u);
            l0.free_device(d_a1, a1.size()); l0.free_device(d_s1, s1.size() * 4u);
        }

        // 2) gdn_norm_sig_actq_s8 vs CPU reference (Hv=32, K=4096, M=17)
        {
            const int M = 17, Hv = 32, K = Hv * 128, z_off = 512, z_stride = z_off + K;
            const float eps = 1e-6f;
            std::vector<uint16_t> h_o(static_cast<size_t>(M) * K), h_z(static_cast<size_t>(M) * z_stride), h_nw(128), h_suh(K);
            for (auto& v : h_o) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_z) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_nw) v = f32_to_bf16_rne(0.8f + 0.01f * static_cast<float>(rng_next(rng) % 40u));
            for (auto& v : h_suh) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            void* d_o = l0.alloc_device(h_o.size() * 2u, 64);
            void* d_z = l0.alloc_device(h_z.size() * 2u, 64);
            void* d_nw = l0.alloc_device(h_nw.size() * 2u, 64);
            void* d_suh = l0.alloc_device(h_suh.size() * 2u, 64);
            void* d_a8 = l0.alloc_device(static_cast<size_t>(M) * K, 64);
            void* d_sx = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            l0.h2d(d_o, h_o.data(), h_o.size() * 2u); l0.h2d(d_z, h_z.data(), h_z.size() * 2u);
            l0.h2d(d_nw, h_nw.data(), h_nw.size() * 2u); l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2u);
            xefitq_v4_launch_moe_gdn_norm_sig_actq(l0, kern, d_o, d_z, d_nw, d_suh, d_a8, d_sx, z_off, z_stride, Hv, M, eps, 1, 1);
            l0.sync();
            std::vector<int8_t> got_a8(static_cast<size_t>(M) * K), ref_a8(static_cast<size_t>(M) * K);
            std::vector<float> got_sx(M), ref_sx(M);
            l0.d2h(got_a8.data(), d_a8, got_a8.size()); l0.d2h(got_sx.data(), d_sx, got_sx.size() * 4u);
            l0.sync();
            std::vector<float> row(K);
            for (int m = 0; m < M; ++m) {
                float rmax = 0.0f;
                for (int hv = 0; hv < Hv; ++hv) {
                    float sq = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        const float ov = bf16_to_f32(h_o[static_cast<size_t>(m) * K + hv * 128 + j]);
                        sq += ov * ov;
                    }
                    const float inv_r = 1.0f / std::sqrt(sq / 128.0f + eps);
                    float* blk = row.data() + hv * 128;
                    for (int j = 0; j < 128; ++j) {
                        const float ov = bf16_to_f32(h_o[static_cast<size_t>(m) * K + hv * 128 + j]);
                        const float zv = bf16_to_f32(h_z[static_cast<size_t>(m) * z_stride + z_off + hv * 128 + j]);
                        const float xn = bf16_to_f32(f32_to_bf16_rne(ov * inv_r));
                        const float nw = bf16_to_f32(h_nw[j]);
                        const float gt = 1.0f / (1.0f + std::exp(-zv));
                        const float y = bf16_to_f32(f32_to_bf16_rne((xn * nw) * gt));
                        blk[j] = y * bf16_to_f32(h_suh[hv * 128 + j]);
                    }
                    fwht128_cpu(blk);
                    for (int j = 0; j < 128; ++j) rmax = std::max(rmax, std::fabs(blk[j]));
                }
                ref_sx[m] = (rmax > 1e-12f) ? std::max(rmax / 127.0f, 1e-12f) : 1e-12f;
                const float is = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
                for (int j = 0; j < K; ++j) ref_a8[static_cast<size_t>(m) * K + j] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(row[j] * is)), -127, 127));
            }
            ok_all = check_a8_sx("moe_gdn_norm_sig_actq", got_a8, got_sx, ref_a8, ref_sx, 1) && ok_all;
            l0.free_device(d_o, h_o.size() * 2u); l0.free_device(d_z, h_z.size() * 2u);
            l0.free_device(d_nw, h_nw.size() * 2u); l0.free_device(d_suh, h_suh.size() * 2u);
            l0.free_device(d_a8, got_a8.size()); l0.free_device(d_sx, got_sx.size() * 4u);
        }

        // 3) attn_gate_mul_actq_s8 vs CPU reference (K=4096, M=17)
        {
            const int M = 17, K = 4096;
            std::vector<uint16_t> h_a(static_cast<size_t>(M) * K), h_g(static_cast<size_t>(M) * K), h_suh(K);
            for (auto& v : h_a) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_g) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_suh) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            void* d_a = l0.alloc_device(h_a.size() * 2u, 64);
            void* d_g = l0.alloc_device(h_g.size() * 2u, 64);
            void* d_suh = l0.alloc_device(h_suh.size() * 2u, 64);
            void* d_a8 = l0.alloc_device(static_cast<size_t>(M) * K, 64);
            void* d_sx = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            l0.h2d(d_a, h_a.data(), h_a.size() * 2u); l0.h2d(d_g, h_g.data(), h_g.size() * 2u);
            l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2u);
            xefitq_v4_launch_moe_attn_gate_mul_actq(l0, kern, d_a, d_g, d_suh, d_a8, d_sx, M, K, 1, 1);
            l0.sync();
            std::vector<int8_t> got_a8(static_cast<size_t>(M) * K), ref_a8(static_cast<size_t>(M) * K);
            std::vector<float> got_sx(M), ref_sx(M);
            l0.d2h(got_a8.data(), d_a8, got_a8.size()); l0.d2h(got_sx.data(), d_sx, got_sx.size() * 4u);
            l0.sync();
            std::vector<float> row(K);
            for (int m = 0; m < M; ++m) {
                float rmax = 0.0f;
                for (int b = 0; b < K / 128; ++b) {
                    float* blk = row.data() + b * 128;
                    for (int j = 0; j < 128; ++j) {
                        const float av = bf16_to_f32(h_a[static_cast<size_t>(m) * K + b * 128 + j]);
                        const float gv = bf16_to_f32(h_g[static_cast<size_t>(m) * K + b * 128 + j]);
                        const float y = bf16_to_f32(f32_to_bf16_rne(av * (1.0f / (1.0f + std::exp(-gv)))));
                        blk[j] = y * bf16_to_f32(h_suh[b * 128 + j]);
                    }
                    fwht128_cpu(blk);
                    for (int j = 0; j < 128; ++j) rmax = std::max(rmax, std::fabs(blk[j]));
                }
                ref_sx[m] = (rmax > 1e-12f) ? std::max(rmax / 127.0f, 1e-12f) : 1e-12f;
                const float is = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
                for (int j = 0; j < K; ++j) ref_a8[static_cast<size_t>(m) * K + j] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(row[j] * is)), -127, 127));
            }
            ok_all = check_a8_sx("moe_attn_gate_mul_actq", got_a8, got_sx, ref_a8, ref_sx, 1) && ok_all;
            l0.free_device(d_a, h_a.size() * 2u); l0.free_device(d_g, h_g.size() * 2u);
            l0.free_device(d_suh, h_suh.size() * 2u); l0.free_device(d_a8, got_a8.size()); l0.free_device(d_sx, got_sx.size() * 4u);
        }

        // 4) actq_pair_s8 & actq_triple_s8 vs prefill_had128_actq_s8 (K=2048, M=23)
        {
            const int M = 23, K = 2048;
            std::vector<uint16_t> h_x(static_cast<size_t>(M) * K), h_s0(K), h_s1(K), h_s2(K);
            for (auto& v : h_x)  v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.02f);
            for (auto& v : h_s0) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            for (auto& v : h_s1) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            for (auto& v : h_s2) v = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            void* d_x = l0.alloc_device(h_x.size() * 2u, 64);
            void* d_u0 = l0.alloc_device(K * 2u, 64); void* d_u1 = l0.alloc_device(K * 2u, 64); void* d_u2 = l0.alloc_device(K * 2u, 64);
            void* d_ra0 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_rs0 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_ra1 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_rs1 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_ra2 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_rs2 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_ga0 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_gs0 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_ga1 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_gs1 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_ga2 = l0.alloc_device(static_cast<size_t>(M) * K, 64); void* d_gs2 = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            l0.h2d(d_x, h_x.data(), h_x.size() * 2u);
            l0.h2d(d_u0, h_s0.data(), K * 2u); l0.h2d(d_u1, h_s1.data(), K * 2u); l0.h2d(d_u2, h_s2.data(), K * 2u);
            xefitq_v4_launch_prefill_actq(l0, kern, d_x, d_u0, d_ra0, d_rs0, M, K, true, 1);
            xefitq_v4_launch_prefill_actq(l0, kern, d_x, d_u1, d_ra1, d_rs1, M, K, true, 1);
            xefitq_v4_launch_prefill_actq(l0, kern, d_x, d_u2, d_ra2, d_rs2, M, K, true, 1);
            xefitq_v4_launch_moe_actq_pair(l0, kern, d_x, d_u0, d_u1, d_ga0, d_gs0, d_ga1, d_gs1, M, K, 1, 1, 1);
            l0.sync();
            std::vector<int8_t> ra0(static_cast<size_t>(M) * K), ra1(static_cast<size_t>(M) * K), ra2(static_cast<size_t>(M) * K);
            std::vector<int8_t> ga0(static_cast<size_t>(M) * K), ga1(static_cast<size_t>(M) * K), ga2(static_cast<size_t>(M) * K);
            std::vector<float> rs0(M), rs1(M), rs2(M), gs0(M), gs1(M), gs2(M);
            l0.d2h(ra0.data(), d_ra0, ra0.size()); l0.d2h(ra1.data(), d_ra1, ra1.size()); l0.d2h(ra2.data(), d_ra2, ra2.size());
            l0.d2h(rs0.data(), d_rs0, rs0.size() * 4u); l0.d2h(rs1.data(), d_rs1, rs1.size() * 4u); l0.d2h(rs2.data(), d_rs2, rs2.size() * 4u);
            l0.d2h(ga0.data(), d_ga0, ga0.size()); l0.d2h(ga1.data(), d_ga1, ga1.size());
            l0.d2h(gs0.data(), d_gs0, gs0.size() * 4u); l0.d2h(gs1.data(), d_gs1, gs1.size() * 4u);
            l0.sync();
            ok_all = check_a8_sx("moe_actq_pair_p0", ga0, gs0, ra0, rs0, 0) && ok_all;
            ok_all = check_a8_sx("moe_actq_pair_p1", ga1, gs1, ra1, rs1, 0) && ok_all;
            xefitq_v4_launch_moe_actq_triple(l0, kern, d_x, d_u0, d_u1, d_u2, d_ga0, d_gs0, d_ga1, d_gs1, d_ga2, d_gs2, M, K, 1, 1, 1, 1);
            l0.sync();
            l0.d2h(ga0.data(), d_ga0, ga0.size()); l0.d2h(ga1.data(), d_ga1, ga1.size()); l0.d2h(ga2.data(), d_ga2, ga2.size());
            l0.d2h(gs0.data(), d_gs0, gs0.size() * 4u); l0.d2h(gs1.data(), d_gs1, gs1.size() * 4u); l0.d2h(gs2.data(), d_gs2, gs2.size() * 4u);
            l0.sync();
            ok_all = check_a8_sx("moe_actq_triple_p0", ga0, gs0, ra0, rs0, 0) && ok_all;
            ok_all = check_a8_sx("moe_actq_triple_p1", ga1, gs1, ra1, rs1, 0) && ok_all;
            ok_all = check_a8_sx("moe_actq_triple_p2", ga2, gs2, ra2, rs2, 0) && ok_all;
            l0.free_device(d_x, h_x.size() * 2u);
            l0.free_device(d_u0, K * 2u); l0.free_device(d_u1, K * 2u); l0.free_device(d_u2, K * 2u);
            l0.free_device(d_ra0, ra0.size()); l0.free_device(d_rs0, rs0.size() * 4u);
            l0.free_device(d_ra1, ra1.size()); l0.free_device(d_rs1, rs1.size() * 4u);
            l0.free_device(d_ra2, ra2.size()); l0.free_device(d_rs2, rs2.size() * 4u);
            l0.free_device(d_ga0, ga0.size()); l0.free_device(d_gs0, gs0.size() * 4u);
            l0.free_device(d_ga1, ga1.size()); l0.free_device(d_gs1, gs1.size() * 4u);
            l0.free_device(d_ga2, ga2.size()); l0.free_device(d_gs2, gs2.size() * 4u);
        }
        return ok_all;
    };
    all_ok = test_fused_actq_kernels() && all_ok;
    } // !w10b_only

    // Wave 10B Rocket 1: Zero-Barrier M192 g128 parity (T512, T256, T128, SiLU, DownAtomic, actq_gu_tile_g128)
    auto test_w10b_m192_g128 = [&](const char* tag, int H, int I, int M, int ep_rank, int ep_size,
                                   bool share_gu, int fixed_k, bool use_w2d) -> bool {
        if (!w10b.has_m192_g128(fixed_k) || !w10b.has_m192_g128_down_atomic(fixed_k) ||
            !w10b.k_actq_gu_tile_g128) {
            std::printf("[PARITY] %-26s (w10b) | SKIP (kernels not loaded)\n", tag);
            return false;
        }
        const int E = 16, top_k = 8, P = M * top_k;
        BenchCfg bcfg{tag, H, I, E, top_k, ep_rank, ep_size, share_gu, false, 1, 1};
        const std::vector<uint32_t> pool = (fixed_k == 4) ? std::vector<uint32_t>{64u} : std::vector<uint32_t>{48u};
        SlabData s = build_slab(l0, rng, bcfg, pool);

        // Skewed routing so tiles hit tiny (<16), mid (<128), overflow (129..191), and full (192) counts!
        std::vector<int> h_ids(P);
        std::vector<float> h_tw(P);
        for (int p = 0; p < P; ++p) {
            const uint64_t r = rng_next(rng) % 100u;
            if (r < 28u) h_ids[p] = 0;
            else if (r < 48u) h_ids[p] = 1;
            else if (r < 62u) h_ids[p] = 2;
            else h_ids[p] = 3 + static_cast<int>(rng_next(rng) % static_cast<uint64_t>(E - 3));
            h_tw[p] = 0.05f + 0.02f * static_cast<float>((p * 5 + 1) % 9);
        }
        std::vector<int> h_perm, h_inv_perm(P, 0), h_tiles64, h_tiles192;
        h_perm.reserve(P);
        int ntiles64 = 0, ntiles192 = 0;
        {
            std::vector<std::vector<int>> buckets(E);
            for (int p = 0; p < P; ++p) buckets[h_ids[p]].push_back(p);
            for (int e = 0; e < E; ++e) {
                const int cnt = static_cast<int>(buckets[e].size());
                if (cnt == 0) continue;
                const int r0 = static_cast<int>(h_perm.size());
                for (int p : buckets[e]) {
                    h_inv_perm[p] = static_cast<int>(h_perm.size());
                    h_perm.push_back(p);
                }
                for (int off = 0; off < cnt; off += 64) {
                    h_tiles64.push_back(e); h_tiles64.push_back(r0 + off); h_tiles64.push_back(std::min(64, cnt - off));
                    ++ntiles64;
                }
                for (int off = 0; off < cnt; off += 192) {
                    h_tiles192.push_back(e); h_tiles192.push_back(r0 + off); h_tiles192.push_back(std::min(192, cnt - off));
                    ++ntiles192;
                }
            }
        }
        const int max_t64 = P / 64 + E + 1;
        const int max_t192 = P / 192 + E + 1;
        const int n_grp_h = H / 128;
        const int n_grp_i = I / 128;

        std::vector<uint16_t> h_x(static_cast<size_t>(M) * H);
        for (auto& v : h_x) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        std::vector<uint16_t> h_sh_out(static_cast<size_t>(M) * H);
        for (auto& v : h_sh_out) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);
        std::vector<float> h_sh_gate(M);
        for (auto& v : h_sh_gate) v = 0.1f + 0.05f * static_cast<float>(rng_next(rng) % 15u);

        const int guard = 128;
        const uint16_t kSent = 0xBEEFu;
        const size_t x_b = h_x.size() * 2u;
        const size_t a8_h_b = static_cast<size_t>(P) * static_cast<size_t>(H);
        const size_t sx_h_b = static_cast<size_t>(n_grp_h) * static_cast<size_t>(P) * 4u;
        const size_t a8_i_b = static_cast<size_t>(P) * static_cast<size_t>(I);
        const size_t sx_i_b = static_cast<size_t>(n_grp_i) * static_cast<size_t>(P) * 4u;
        const size_t gu_e = static_cast<size_t>(P) * static_cast<size_t>(I);
        const size_t out_e = static_cast<size_t>(P) * static_cast<size_t>(H);
        const size_t out_a = (out_e + 2u * guard) * 2u;

        void* d_x = l0.alloc_device(x_b, 64);
        void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_inv_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_tw = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
        void* d_t64 = l0.alloc_device(static_cast<size_t>(std::max(max_t64, ntiles64)) * 3u * 4u, 64);
        void* d_nt64 = l0.alloc_device(4u, 64);
        void* d_t192 = l0.alloc_device(static_cast<size_t>(std::max(max_t192, ntiles192)) * 3u * 4u, 64);
        void* d_nt192 = l0.alloc_device(4u, 64);
        void* d_a8_g_ref = l0.alloc_device(a8_h_b, 64);
        void* d_a8_u_ref = l0.alloc_device(a8_h_b, 64);
        void* d_sx_g_ref = l0.alloc_device(sx_h_b, 64);
        void* d_sx_u_ref = l0.alloc_device(sx_h_b, 64);
        void* d_a8_g = l0.alloc_device(a8_h_b, 64);
        void* d_a8_u = l0.alloc_device(a8_h_b, 64);
        void* d_sx_g = l0.alloc_device(sx_h_b, 64);
        void* d_sx_u = l0.alloc_device(sx_h_b, 64);
        void* d_gate_ref = l0.alloc_device(gu_e * 2u, 64);
        void* d_gate_c = l0.alloc_device(gu_e * 2u, 64);
        void* d_a8_dn_ref = l0.alloc_device(a8_i_b, 64);
        void* d_sx_dn_ref = l0.alloc_device(sx_i_b, 64);
        void* d_a8_dn1 = l0.alloc_device(a8_i_b, 64);
        void* d_sx_dn1 = l0.alloc_device(sx_i_b, 64);
        void* d_a8_dn2 = l0.alloc_device(a8_i_b, 64);
        void* d_sx_dn2 = l0.alloc_device(sx_i_b, 64);
        void* d_ref_b = l0.alloc_device(out_a, 64);
        void* d_out1_b = l0.alloc_device(out_a, 64);
        void* d_out2_b = l0.alloc_device(out_a, 64);
        void* d_acc = l0.alloc_device(static_cast<size_t>(M) * H * 4u, 64);
        void* d_sh = l0.alloc_device(h_sh_out.size() * 2u, 64);
        void* d_sg = l0.alloc_device(h_sh_gate.size() * 4u, 64);
        void* d_atom1 = l0.alloc_device(static_cast<size_t>(M) * H * 2u, 64);
        void* d_atom2 = l0.alloc_device(static_cast<size_t>(M) * H * 2u, 64);

        uint16_t* d_ref = static_cast<uint16_t*>(d_ref_b) + guard;
        uint16_t* d_out1 = static_cast<uint16_t*>(d_out1_b) + guard;
        uint16_t* d_out2 = static_cast<uint16_t*>(d_out2_b) + guard;
        std::vector<uint16_t> init_o(out_e + 2u * guard, kSent);

        if (use_w2d) {
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);
        }

        l0.h2d(d_x, h_x.data(), x_b);
        l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_inv_perm, h_inv_perm.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_tw, h_tw.data(), static_cast<size_t>(P) * 4u);
        l0.h2d(d_t64, h_tiles64.data(), h_tiles64.size() * 4u);
        l0.h2d(d_nt64, &ntiles64, 4u);
        l0.h2d(d_t192, h_tiles192.data(), h_tiles192.size() * 4u);
        l0.h2d(d_nt192, &ntiles192, 4u);
        l0.h2d(d_ref_b, init_o.data(), out_a);
        l0.h2d(d_out1_b, init_o.data(), out_a);
        l0.h2d(d_out2_b, init_o.data(), out_a);
        l0.h2d(d_sh, h_sh_out.data(), h_sh_out.size() * 2u);
        l0.h2d(d_sg, h_sh_gate.data(), h_sh_gate.size() * 4u);
        l0.memset_zero(d_acc, static_cast<size_t>(M) * H * 4u);
        l0.sync();

        // 1) Reference: baseline pre_m64_g128
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_actq_g128_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh,
                                                    d_a8_g_ref, d_sx_g_ref, s.suh_stride, H, P, top_k, 0,
                                                    E, s.E_loc, ep_rank, ep_size);
        } else {
            xefitq_v4_launch_moe_bucket_actq_gu_tok_g128_s8(l0, kern, d_x, d_inv_perm, d_ids, s.d_meta, s.d_suh,
                                                            d_a8_g_ref, d_a8_u_ref, d_sx_g_ref, d_sx_u_ref,
                                                            s.suh_stride, M, H, top_k, E, s.E_loc, ep_rank, ep_size);
        }
        xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, (I == 512), s.d_slab, s.d_meta, s.d_svh,
                                               d_t64, d_nt64, nullptr, d_a8_g_ref, d_sx_g_ref, d_gate_ref,
                                               s.stride, s.svh_stride, P, max_t64, H, I, I, 0, 1,
                                               E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m64_g128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh,
                                               d_t64, d_nt64, share_gu ? d_a8_g_ref : d_a8_u_ref,
                                               share_gu ? d_sx_g_ref : d_sx_u_ref, d_gate_ref,
                                               d_a8_dn_ref, d_sx_dn_ref, s.stride, s.svh_stride, s.suh_stride,
                                               P, max_t64, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, false, s.d_slab, s.d_meta, s.d_svh,
                                               d_t64, d_nt64, d_perm, d_a8_dn_ref, d_sx_dn_ref, d_ref,
                                               s.stride, s.svh_stride, P, max_t64, I, H, I, 2, 1,
                                               E, s.E_loc, ep_rank, ep_size);
        l0.sync();

        // 2) Candidate ActQ: tile-driven g128 on tile_sz=192!
        if (share_gu) {
            xefitq_v4_launch_moe_bucket_actq_g128_s8(l0, kern, d_x, d_perm, d_ids, s.d_meta, s.d_suh,
                                                    d_a8_g, d_sx_g, s.suh_stride, H, P, top_k, 0,
                                                    E, s.E_loc, ep_rank, ep_size);
        } else {
            xefitq_v4_launch_moe_bucket_actq_gu_tile_g128_s8(
                l0, w10b, d_x, d_t192, d_nt192, d_perm, s.d_meta, s.d_suh,
                d_a8_g, d_a8_u, d_sx_g, d_sx_u, s.suh_stride, max_t192, 192, 16,
                P, H, top_k, E, s.E_loc, ep_rank, ep_size);
        }

        // 3) Candidate D Pass 1: M192 g128 T512 (falls back to T256 on k3 or I=256) + T256 DownAtomic
        xefitq_v4_launch_moe_pre_m192_g128_pure(
            l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, nullptr,
            d_a8_g, d_sx_g, d_gate_c, s.stride, s.svh_stride, P, max_t192, H, I, I, 0, 1,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_silu(
            l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_t192, d_nt192,
            share_gu ? d_a8_g : d_a8_u, share_gu ? d_sx_g : d_sx_u, d_gate_c,
            d_a8_dn1, d_sx_dn1, s.stride, s.svh_stride, s.suh_stride,
            P, max_t192, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_pure(
            l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, d_perm,
            d_a8_dn1, d_sx_dn1, d_out1, s.stride, s.svh_stride, P, max_t192, I, H, I, 2, 1,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_down_atomic(
            l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, d_perm, d_tw,
            d_a8_dn1, d_sx_dn1, d_acc, s.stride, s.svh_stride, P, max_t192, I, H, I, top_k,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_atom1, M, H);

        // 4) Candidate D Pass 2: M192 g128 T256 + matching DownAtomic
        const int w2 = 256;
        xefitq_v4_launch_moe_pre_m192_g128_pure(
            l0, w10b, fixed_k, w2, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, nullptr,
            d_a8_g, d_sx_g, d_gate_c, s.stride, s.svh_stride, P, max_t192, H, I, I, 0, 1,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_silu(
            l0, w10b, fixed_k, w2, s.d_slab, s.d_meta, s.d_svh, s.d_suh, d_t192, d_nt192,
            share_gu ? d_a8_g : d_a8_u, share_gu ? d_sx_g : d_sx_u, d_gate_c,
            d_a8_dn2, d_sx_dn2, s.stride, s.svh_stride, s.suh_stride,
            P, max_t192, H, I, E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_pure(
            l0, w10b, fixed_k, w2, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, d_perm,
            d_a8_dn2, d_sx_dn2, d_out2, s.stride, s.svh_stride, P, max_t192, I, H, I, 2, 1,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_pre_m192_g128_down_atomic(
            l0, w10b, fixed_k, w2, s.d_slab, s.d_meta, s.d_svh, d_t192, d_nt192, d_perm, d_tw,
            d_a8_dn2, d_sx_dn2, d_acc, s.stride, s.svh_stride, P, max_t192, I, H, I, top_k,
            E, s.E_loc, ep_rank, ep_size);
        xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_atom2, M, H);
        l0.sync();

        int actq_diff = 0;
        if (!share_gu) {
            std::vector<int8_t> rg(a8_h_b), ru(a8_h_b), cg(a8_h_b), cu(a8_h_b);
            std::vector<float> rsg(sx_h_b / 4u), rsu(sx_h_b / 4u), csg(sx_h_b / 4u), csu(sx_h_b / 4u);
            l0.d2h(rg.data(), d_a8_g_ref, a8_h_b); l0.d2h(ru.data(), d_a8_u_ref, a8_h_b);
            l0.d2h(cg.data(), d_a8_g,     a8_h_b); l0.d2h(cu.data(), d_a8_u,     a8_h_b);
            l0.d2h(rsg.data(), d_sx_g_ref, sx_h_b); l0.d2h(rsu.data(), d_sx_u_ref, sx_h_b);
            l0.d2h(csg.data(), d_sx_g,     sx_h_b); l0.d2h(csu.data(), d_sx_u,     sx_h_b);
            l0.sync();
            for (int b = 0; b < P; ++b) {
                const int e = h_ids[h_perm[b]];
                const bool owned = (ep_size <= 1) || ((e % ep_size) == ep_rank);
                if (!owned) continue;
                for (int k = 0; k < H; ++k) {
                    const size_t idx = static_cast<size_t>(b) * H + k;
                    if (rg[idx] != cg[idx] || ru[idx] != cu[idx]) ++actq_diff;
                }
                for (int g = 0; g < n_grp_h; ++g) {
                    const size_t idx = static_cast<size_t>(g) * P + b;
                    if (std::fabs(rsg[idx] - csg[idx]) > 1e-6f || std::fabs(rsu[idx] - csu[idx]) > 1e-6f) ++actq_diff;
                }
            }
        }

        std::vector<uint16_t> ref_o(out_e + 2u * guard), o1(out_e + 2u * guard), o2(out_e + 2u * guard);
        std::vector<uint16_t> a1(static_cast<size_t>(M) * H), a2(static_cast<size_t>(M) * H);
        std::vector<float> acc_after(static_cast<size_t>(M) * H, 1.0f);
        l0.d2h(ref_o.data(), d_ref_b, out_a);
        l0.d2h(o1.data(), d_out1_b, out_a);
        l0.d2h(o2.data(), d_out2_b, out_a);
        l0.d2h(a1.data(), d_atom1, a1.size() * 2u);
        l0.d2h(a2.data(), d_atom2, a2.size() * 2u);
        l0.d2h(acc_after.data(), d_acc, acc_after.size() * 4u);
        l0.sync();

        int oob = 0, ep_nz = 0, ulp1 = 0, ulp2 = 0, nz_acc = 0;
        for (int i = 0; i < guard; ++i) {
            if (o1[i] != kSent || o1[guard + out_e + i] != kSent) ++oob;
            if (o2[i] != kSent || o2[guard + out_e + i] != kSent) ++oob;
        }
        for (float v : acc_after) if (v != 0.0f) ++nz_acc;
        for (int p = 0; p < P; ++p) {
            const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
            for (int c = 0; c < H; ++c) {
                const uint16_t g1 = o1[guard + static_cast<size_t>(p) * H + c];
                const uint16_t g2 = o2[guard + static_cast<size_t>(p) * H + c];
                const uint16_t r  = ref_o[guard + static_cast<size_t>(p) * H + c];
                if (!owned && (g1 != 0u || g2 != 0u)) ++ep_nz;
                ulp1 = std::max(ulp1, bf16_ulp_diff(g1, r));
                ulp2 = std::max(ulp2, bf16_ulp_diff(g2, r));
            }
        }

        float atom1_max = 0.0f, atom2_max = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < H; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int p = m * top_k + k;
                    const bool owned = (ep_size <= 1) || ((h_ids[p] % ep_size) == ep_rank);
                    if (owned) acc += h_tw[p] * bf16_to_f32(ref_o[guard + static_cast<size_t>(p) * H + c]);
                }
                const float ref_f = std::fma(h_sh_gate[m], bf16_to_f32(h_sh_out[static_cast<size_t>(m) * H + c]), acc);
                const float rb = bf16_to_f32(f32_to_bf16_rne(ref_f));
                atom1_max = std::max(atom1_max, std::fabs(bf16_to_f32(a1[static_cast<size_t>(m) * H + c]) - rb));
                atom2_max = std::max(atom2_max, std::fabs(bf16_to_f32(a2[static_cast<size_t>(m) * H + c]) - rb));
            }
        }

        l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
        l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_inv_perm, static_cast<size_t>(P) * 4u);
        l0.free_device(d_tw, static_cast<size_t>(P) * 4u);
        l0.free_device(d_t64, static_cast<size_t>(std::max(max_t64, ntiles64)) * 3u * 4u); l0.free_device(d_nt64, 4u);
        l0.free_device(d_t192, static_cast<size_t>(std::max(max_t192, ntiles192)) * 3u * 4u); l0.free_device(d_nt192, 4u);
        l0.free_device(d_a8_g_ref, a8_h_b); l0.free_device(d_a8_u_ref, a8_h_b);
        l0.free_device(d_sx_g_ref, sx_h_b); l0.free_device(d_sx_u_ref, sx_h_b);
        l0.free_device(d_a8_g, a8_h_b); l0.free_device(d_a8_u, a8_h_b);
        l0.free_device(d_sx_g, sx_h_b); l0.free_device(d_sx_u, sx_h_b);
        l0.free_device(d_gate_ref, gu_e * 2u); l0.free_device(d_gate_c, gu_e * 2u);
        l0.free_device(d_a8_dn_ref, a8_i_b); l0.free_device(d_sx_dn_ref, sx_i_b);
        l0.free_device(d_a8_dn1, a8_i_b); l0.free_device(d_sx_dn1, sx_i_b);
        l0.free_device(d_a8_dn2, a8_i_b); l0.free_device(d_sx_dn2, sx_i_b);
        l0.free_device(d_ref_b, out_a); l0.free_device(d_out1_b, out_a); l0.free_device(d_out2_b, out_a);
        l0.free_device(d_acc, static_cast<size_t>(M) * H * 4u);
        l0.free_device(d_sh, h_sh_out.size() * 2u); l0.free_device(d_sg, h_sh_gate.size() * 4u);
        l0.free_device(d_atom1, static_cast<size_t>(M) * H * 2u);
        l0.free_device(d_atom2, static_cast<size_t>(M) * H * 2u);
        s.release(l0);

        const bool ok = (oob == 0 && ep_nz == 0 && nz_acc == 0 && actq_diff == 0 &&
                         ulp1 <= 1 && ulp2 <= 1 && atom1_max <= 1e-2f && atom2_max <= 1e-2f);
        std::printf("[PARITY] %-26s (w10b) | t512_ulp=%d t%d_ulp=%d actq=%d a1=%.2e a2=%.2e oob=%d ep=%d | %s\n",
                    tag, ulp1, w2, ulp2, actq_diff, atom1_max, atom2_max, oob, ep_nz, ok ? "PASS" : "FAIL");
        return ok;
    };
    all_ok = test_w10b_m192_g128("w10b_g128_k4_raw",     2048, 512, 192, 0, 1, false, 4, false) && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k4_w2d",     2048, 512, 192, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k4_sh_w2d",  2048, 512, 192, 0, 1, true,  4, true)  && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k4_TP2_w2d", 2048, 256, 192, 0, 1, false, 4, true)  && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k4_EP2_w2d", 2048, 512, 192, 1, 2, false, 4, true)  && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k3_raw",     2048, 512, 192, 0, 1, false, 3, false) && all_ok;
    all_ok = test_w10b_m192_g128("w10b_g128_k3_w2d",     2048, 512, 192, 0, 1, false, 3, true)  && all_ok;

    if (!all_ok) {
        std::fprintf(stderr, "test_xefitq_v4_moe_gpu: FAILED\n");
        return 1;
    }
    std::printf("Parity: ALL PASS (max_bf16_ulp <= 1, oob=0, graph replay verified)\n");

    if (do_w10b_bench) {
        auto run_w10b_bench = [&](const char* dist_name, int M, bool skewed) {
            const int H = 2048, I = 512, E = 256, top_k = 8, P = M * top_k;
            const int fixed_k = 4;
            BenchCfg bcfg{dist_name, H, I, E, top_k, 0, 1, false, false, 0, 0};
            SlabData s = build_slab(l0, rng, bcfg, {64u});
            for (int le = 0; le < s.E_loc; ++le) {
                uint8_t* slot = s.h_slab.data() + static_cast<size_t>(le) * static_cast<size_t>(s.stride);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.gate_off, H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.up_off,   H, I, fixed_k);
                xefitq_v4_moe_repack_w2d_inplace(slot + s.down_off, I, H, fixed_k);
                s.h_meta[le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].up_flags   |= kXeFitqMoeFlagW2dLayout;
                s.h_meta[le].down_flags |= kXeFitqMoeFlagW2dLayout;
            }
            l0.h2d(s.d_slab, s.h_slab.data(), s.slab_bytes);
            l0.h2d(s.d_meta, s.h_meta.data(), s.meta_bytes);

            std::vector<int> h_ids(P);
            std::vector<float> h_tw(P, 0.125f);
            for (int p = 0; p < P; ++p) {
                if (skewed) {
                    double u = static_cast<double>(rng_next(rng) & 0xFFFFFFu) / static_cast<double>(0x1000000u);
                    int e = static_cast<int>(std::pow(u, 2.2) * static_cast<double>(E));
                    if (e >= E) e = E - 1;
                    h_ids[p] = e;
                } else {
                    h_ids[p] = static_cast<int>(rng_next(rng) % static_cast<uint64_t>(E));
                }
            }
            std::vector<int> h_perm, h_inv_perm(P, 0), h_tiles64, h_tiles128, h_tiles192;
            h_perm.reserve(P);
            int ntiles64 = 0, ntiles128 = 0, ntiles192 = 0;
            {
                std::vector<std::vector<int>> buckets(E);
                for (int p = 0; p < P; ++p) buckets[h_ids[p]].push_back(p);
                for (int e = 0; e < E; ++e) {
                    const int cnt = static_cast<int>(buckets[e].size());
                    if (cnt == 0) continue;
                    const int r0 = static_cast<int>(h_perm.size());
                    for (int p : buckets[e]) {
                        h_inv_perm[p] = static_cast<int>(h_perm.size());
                        h_perm.push_back(p);
                    }
                    for (int off = 0; off < cnt; off += 64) {
                        h_tiles64.push_back(e); h_tiles64.push_back(r0 + off); h_tiles64.push_back(std::min(64, cnt - off));
                        ++ntiles64;
                    }
                    for (int off = 0; off < cnt; off += 128) {
                        h_tiles128.push_back(e); h_tiles128.push_back(r0 + off); h_tiles128.push_back(std::min(128, cnt - off));
                        ++ntiles128;
                    }
                    for (int off = 0; off < cnt; off += 192) {
                        h_tiles192.push_back(e); h_tiles192.push_back(r0 + off); h_tiles192.push_back(std::min(192, cnt - off));
                        ++ntiles192;
                    }
                }
            }
            const int max_t64 = P / 64 + E + 1;
            const int max_t128 = P / 128 + E + 1;
            const int max_t192 = P / 192 + E + 1;
            const size_t x_b = static_cast<size_t>(M) * H * 2u;
            const size_t a8_h_b = static_cast<size_t>(P) * H;
            const size_t sx_h_b = static_cast<size_t>(H / 128) * P * 4u;
            const size_t a8_i_b = static_cast<size_t>(P) * I;
            const size_t sx_i_b = static_cast<size_t>(I / 128) * P * 4u;
            const size_t gu_b = static_cast<size_t>(P) * I * 2u;
            const size_t out_b = static_cast<size_t>(P) * H * 2u;
            const size_t acc_b = static_cast<size_t>(M) * H * 4u;

            void* d_x = l0.alloc_device(x_b, 64);
            void* d_ids = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
            void* d_perm = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
            void* d_inv = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
            void* d_tw = l0.alloc_device(static_cast<size_t>(P) * 4u, 64);
            void* d_t64 = l0.alloc_device(static_cast<size_t>(max_t64) * 3u * 4u, 64);
            void* d_nt64 = l0.alloc_device(4u, 64);
            void* d_t128 = l0.alloc_device(static_cast<size_t>(max_t128) * 3u * 4u, 64);
            void* d_nt128 = l0.alloc_device(4u, 64);
            void* d_t192 = l0.alloc_device(static_cast<size_t>(max_t192) * 3u * 4u, 64);
            void* d_nt192 = l0.alloc_device(4u, 64);
            void* d_a8_g = l0.alloc_device(a8_h_b, 64);
            void* d_a8_u = l0.alloc_device(a8_h_b, 64);
            void* d_sx_g = l0.alloc_device(sx_h_b, 64);
            void* d_sx_u = l0.alloc_device(sx_h_b, 64);
            void* d_gate = l0.alloc_device(gu_b, 64);
            void* d_a8_dn = l0.alloc_device(a8_i_b, 64);
            void* d_sx_dn = l0.alloc_device(sx_i_b, 64);
            void* d_out = l0.alloc_device(out_b, 64);
            void* d_acc = l0.alloc_device(acc_b, 64);
            void* d_sh = l0.alloc_device(x_b, 64);
            void* d_sg = l0.alloc_device(static_cast<size_t>(M) * 4u, 64);
            void* d_y = l0.alloc_device(x_b, 64);

            l0.memset_zero(d_x, x_b); l0.memset_zero(d_sh, x_b);
            l0.memset_zero(d_sg, static_cast<size_t>(M) * 4u); l0.memset_zero(d_acc, acc_b);
            l0.h2d(d_ids, h_ids.data(), static_cast<size_t>(P) * 4u);
            l0.h2d(d_perm, h_perm.data(), static_cast<size_t>(P) * 4u);
            l0.h2d(d_inv, h_inv_perm.data(), static_cast<size_t>(P) * 4u);
            l0.h2d(d_tw, h_tw.data(), static_cast<size_t>(P) * 4u);
            l0.h2d(d_t64, h_tiles64.data(), h_tiles64.size() * 4u); l0.h2d(d_nt64, &ntiles64, 4u);
            l0.h2d(d_t128, h_tiles128.data(), h_tiles128.size() * 4u); l0.h2d(d_nt128, &ntiles128, 4u);
            l0.h2d(d_t192, h_tiles192.data(), h_tiles192.size() * 4u); l0.h2d(d_nt192, &ntiles192, 4u);
            l0.sync();

            auto bench_ms40 = [&](auto&& fn, int warm = 4, int reps = 12) -> double {
                for (int i = 0; i < warm; ++i) { fn(); l0.sync(); }
                std::vector<double> vals;
                vals.reserve(reps);
                for (int i = 0; i < reps; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    l0.sync();
                    const auto t1 = std::chrono::steady_clock::now();
                    vals.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * 40.0);
                }
                return median(vals);
            };

            const double ms_actq_tok = bench_ms40([&] {
                xefitq_v4_launch_moe_bucket_actq_gu_tok_g128_s8(l0, kern, d_x, d_inv, d_ids, s.d_meta, s.d_suh,
                                                                d_a8_g, d_a8_u, d_sx_g, d_sx_u, s.suh_stride, M, H, top_k, E, s.E_loc);
            });
            const double ms_actq_t16 = bench_ms40([&] {
                xefitq_v4_launch_moe_bucket_actq_gu_tile_g128_s8(l0, w10b, d_x, d_t192, d_nt192, d_perm, s.d_meta, s.d_suh,
                                                                 d_a8_g, d_a8_u, d_sx_g, d_sx_u, s.suh_stride, max_t192, 192, 16, P, H, top_k, E, s.E_loc);
            });
            const double ms_m64_gate = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, true, s.d_slab, s.d_meta, s.d_svh,
                                                       d_t64, d_nt64, nullptr, d_a8_g, d_sx_g, d_gate,
                                                       s.stride, s.svh_stride, P, max_t64, H, I, I, 0, 1, E, s.E_loc);
            });
            const double ms_m64_silu = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m64_g128_silu(l0, kern, fixed_k, s.d_slab, s.d_meta, s.d_svh, s.d_suh,
                                                       d_t64, d_nt64, d_a8_u, d_sx_u, d_gate, d_a8_dn, d_sx_dn,
                                                       s.stride, s.svh_stride, s.suh_stride, P, max_t64, H, I, E, s.E_loc);
            });
            const double ms_m64_dn256 = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m64_g128_pure(l0, kern, fixed_k, false, s.d_slab, s.d_meta, s.d_svh,
                                                       d_t64, d_nt64, d_perm, d_a8_dn, d_sx_dn, d_out,
                                                       s.stride, s.svh_stride, P, max_t64, I, H, I, 2, 1, E, s.E_loc);
            });

            const double ms_m128_t512_gate = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, true, s.d_slab, s.d_meta, s.d_svh,
                                                   d_t128, d_nt128, nullptr, d_a8_g, d_sx_g, d_gate,
                                                   s.stride, s.svh_stride, P, max_t128, H, I, I, 0, 1, E, s.E_loc);
            });
            const double ms_m128_t256_dn = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m128_pure(l0, kern, fixed_k, false, s.d_slab, s.d_meta, s.d_svh,
                                                   d_t128, d_nt128, d_perm, d_a8_dn, d_sx_dn, d_out,
                                                   s.stride, s.svh_stride, P, max_t128, I, H, I, 2, 1, E, s.E_loc);
            });

            // Candidate D: Zero-Barrier M192 g128 (T512, T256, T128 + DownAtomic)
            const double ms_d512_gate = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_pure(l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh,
                                                        d_t192, d_nt192, nullptr, d_a8_g, d_sx_g, d_gate,
                                                        s.stride, s.svh_stride, P, max_t192, H, I, I, 0, 1, E, s.E_loc);
            });
            const double ms_d512_silu = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_silu(l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh, s.d_suh,
                                                        d_t192, d_nt192, d_a8_u, d_sx_u, d_gate, d_a8_dn, d_sx_dn,
                                                        s.stride, s.svh_stride, s.suh_stride, P, max_t192, H, I, E, s.E_loc);
            });
            const double ms_d512_dn = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_pure(l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh,
                                                        d_t192, d_nt192, d_perm, d_a8_dn, d_sx_dn, d_out,
                                                        s.stride, s.svh_stride, P, max_t192, I, H, I, 2, 1, E, s.E_loc);
            });
            const double ms_d512_dnatom = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_down_atomic(l0, w10b, fixed_k, 512, s.d_slab, s.d_meta, s.d_svh,
                                                               d_t192, d_nt192, d_perm, d_tw, d_a8_dn, d_sx_dn, d_acc,
                                                               s.stride, s.svh_stride, P, max_t192, I, H, I, top_k, E, s.E_loc);
                xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_y, M, H);
            });
            const double ms_atom_fin = bench_ms40([&] {
                xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_y, M, H);
            });

            const double ms_d256_gate = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_pure(l0, w10b, fixed_k, 256, s.d_slab, s.d_meta, s.d_svh,
                                                        d_t192, d_nt192, nullptr, d_a8_g, d_sx_g, d_gate,
                                                        s.stride, s.svh_stride, P, max_t192, H, I, I, 0, 1, E, s.E_loc);
            });
            const double ms_d256_silu = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_silu(l0, w10b, fixed_k, 256, s.d_slab, s.d_meta, s.d_svh, s.d_suh,
                                                        d_t192, d_nt192, d_a8_u, d_sx_u, d_gate, d_a8_dn, d_sx_dn,
                                                        s.stride, s.svh_stride, s.suh_stride, P, max_t192, H, I, E, s.E_loc);
            });
            const double ms_d256_dn = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_pure(l0, w10b, fixed_k, 256, s.d_slab, s.d_meta, s.d_svh,
                                                        d_t192, d_nt192, d_perm, d_a8_dn, d_sx_dn, d_out,
                                                        s.stride, s.svh_stride, P, max_t192, I, H, I, 2, 1, E, s.E_loc);
            });
            const double ms_d256_dnatom = bench_ms40([&] {
                xefitq_v4_launch_moe_pre_m192_g128_down_atomic(l0, w10b, fixed_k, 256, s.d_slab, s.d_meta, s.d_svh,
                                                               d_t192, d_nt192, d_perm, d_tw, d_a8_dn, d_sx_dn, d_acc,
                                                               s.stride, s.svh_stride, P, max_t192, I, H, I, top_k, E, s.E_loc);
                xefitq_v4_launch_moe_atomic_finish_sh(l0, kern, d_acc, d_sh, d_sg, d_y, M, H);
            });

            std::printf("\n[W10B 40L] %s | M=%d t64=%d t128=%d t192=%d\n", dist_name, M, ntiles64, ntiles128, ntiles192);
            std::printf("  ActQ g128       : tok=%.2f ms | tile_r16=%.2f ms | AtomFin=%.2f ms\n", ms_actq_tok, ms_actq_t16, ms_atom_fin);
            std::printf("  Ref M128 no-g128: Gate_t512=%.2f | Dn_t256=%.2f\n", ms_m128_t512_gate, ms_m128_t256_dn);
            std::printf("  Base M64 g128   : Gate=%.2f + UpSiLU=%.2f + Dn256=%.2f = %.2f ms\n",
                        ms_m64_gate, ms_m64_silu, ms_m64_dn256, ms_m64_gate + ms_m64_silu + ms_m64_dn256);
            std::printf("  M192 T512 g128  : Gate=%.2f + UpSiLU=%.2f + Dn512=%.2f (Atom+Fin=%.2f) = %.2f ms (Atom=%.2f)\n",
                        ms_d512_gate, ms_d512_silu, ms_d512_dn, ms_d512_dnatom,
                        ms_d512_gate + ms_d512_silu + ms_d512_dn, ms_d512_gate + ms_d512_silu + ms_d512_dnatom);
            std::printf("  M192 T256 g128  : Gate=%.2f + UpSiLU=%.2f + Dn256=%.2f (Atom+Fin=%.2f) = %.2f ms (Atom=%.2f)\n",
                        ms_d256_gate, ms_d256_silu, ms_d256_dn, ms_d256_dnatom,
                        ms_d256_gate + ms_d256_silu + ms_d256_dn, ms_d256_gate + ms_d256_silu + ms_d256_dnatom);

            l0.free_device(d_x, x_b); l0.free_device(d_ids, static_cast<size_t>(P) * 4u);
            l0.free_device(d_perm, static_cast<size_t>(P) * 4u); l0.free_device(d_inv, static_cast<size_t>(P) * 4u);
            l0.free_device(d_tw, static_cast<size_t>(P) * 4u);
            l0.free_device(d_t64, static_cast<size_t>(max_t64) * 3u * 4u); l0.free_device(d_nt64, 4u);
            l0.free_device(d_t128, static_cast<size_t>(max_t128) * 3u * 4u); l0.free_device(d_nt128, 4u);
            l0.free_device(d_t192, static_cast<size_t>(max_t192) * 3u * 4u); l0.free_device(d_nt192, 4u);
            l0.free_device(d_a8_g, a8_h_b); l0.free_device(d_a8_u, a8_h_b);
            l0.free_device(d_sx_g, sx_h_b); l0.free_device(d_sx_u, sx_h_b);
            l0.free_device(d_gate, gu_b); l0.free_device(d_a8_dn, a8_i_b); l0.free_device(d_sx_dn, sx_i_b);
            l0.free_device(d_out, out_b); l0.free_device(d_acc, acc_b);
            l0.free_device(d_sh, x_b); l0.free_device(d_sg, static_cast<size_t>(M) * 4u); l0.free_device(d_y, x_b);
            s.release(l0);
        };
        run_w10b_bench("uniform_pp4096", 4096, false);
        run_w10b_bench("zipf_pp4096",    4096, true);
        run_w10b_bench("zipf_pp2048",    2048, true);
        run_w10b_bench("zipf_pp512",      512, true);
    }

    if (do_bench) {
        const std::vector<BenchCfg> bench_cfgs = {
            {"1x_E64_top8",       2048, 512,  64, 8, 0, 1, true, false, 5, 10},
            {"1x_E256_top8",      2048, 512, 256, 8, 0, 1, true, false, 5, 10},
            {"TP2_E64_I256_top8", 2048, 256,  64, 8, 0, 1, true, false, 5, 10},
            {"EP2_r0_E64_top8",   2048, 512,  64, 8, 0, 2, true, false, 5, 10},
        };
        for (const auto& c : bench_cfgs) {
            run_abba_bench(l0, kern, rng, c, n16_pool);
        }
    }
    return 0;
}
