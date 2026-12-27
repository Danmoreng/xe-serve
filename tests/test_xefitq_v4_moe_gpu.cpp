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
    l0.h2d(s.d_slab, h_slab.data(), s.slab_bytes);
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
        const bool ok = (oob == 0 && ep_nonzero_err == 0 && max_ulp_act <= 1 && max_ulp_out <= 1);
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
    uint32_t only_n16 = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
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
    ze_device_properties_t dp{};
    dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    zeDeviceGetProperties(l0.device_, &dp);
    std::printf("Loaded xefitq_v4_moe cleanly on %s (xe_cores=%d)\n", dp.name, kern.xe_cores);

    const std::vector<uint32_t> n16_pool = only_n16 ? std::vector<uint32_t>{only_n16}
                                                    : std::vector<uint32_t>{28u, 32u, 42u, 48u, 56u, 64u, 72u};
    uint64_t rng = 0xC0FFEE123456789BULL;
    bool all_ok = true;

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

    if (!all_ok) {
        std::fprintf(stderr, "test_xefitq_v4_moe_gpu: FAILED\n");
        return 1;
    }
    std::printf("Parity: ALL PASS (max_bf16_ulp <= 1, oob=0, graph replay verified)\n");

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
