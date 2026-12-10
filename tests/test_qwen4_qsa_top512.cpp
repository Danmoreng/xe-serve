// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// QSA top-512 GPU test: qwen4_qsa_topk512_hist/_collect/_select (multi-WG) and _select alone (local mode) against the CPU spec in
// tests/qwen4_qsa_top512_ref.hpp, on adversarial rows from 0 to 262144 groups (a 1M-token context), aligned and
// unaligned strides, several rows per launch and poisoned words past comp_g.
// Build from the repository root with the Level Zero SDK:
//   g++ -std=c++20 -O2 -Isrc -Itests tests/test_qwen4_qsa_top512.cpp src/l0_runtime.cpp -lze_loader -pthread
//       -o /tmp/test_qwen4_qsa_top512
// Run with the rebuilt kernel pack:
//   /tmp/test_qwen4_qsa_top512 kernels [--device N] [--baseline <v0.12.0 kernel dir>] [--scores <file>] [--bench]
// --baseline also runs the v0.12.0 single-kernel selector and requires bit-identical output on every clean row.
// --scores reads rows dumped from a live run: repeated {int32 comp_g, comp_g x float32}.
// --bench times old (with --baseline) and new kernels with GPU timestamps, interleaved, 5 blocks.
#include "l0_runtime.hpp"
#include "qwen4_qsa_top512_ref.hpp"
#include "qwen4_qsa_topk.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace qsa_ref;

namespace {

struct Kernels {
    ze_kernel_handle_t hist = nullptr, collect = nullptr, select = nullptr, baseline = nullptr;
};

constexpr int kHistGroups = 32;  // the engine's qwen4_qsa_topk512_hist grid for one row

struct Bufs {
    xe2::L0Runtime& rt;
    size_t score_bytes = 0, rows = 0;
    void *scores = nullptr, *positions = nullptr, *out = nullptr, *ghist = nullptr, *cand = nullptr, *cnt = nullptr;
    Bufs(xe2::L0Runtime& r, size_t floats, size_t nrows) : rt(r), score_bytes(floats * 4), rows(nrows) {
        scores = rt.alloc_device(score_bytes);
        positions = rt.alloc_device(nrows * 4);
        out = rt.alloc_device(nrows * kTop * 4);
        ghist = rt.alloc_device(nrows * 2048 * 4);
        rt.memset_zero(ghist, nrows * 2048 * 4);
        cand = rt.alloc_device((size_t)128 * 2048 * 4);
        cnt = rt.alloc_device(128 * 4);
        rt.sync();
    }
    ~Bufs() {
        rt.free_device(cnt, 128 * 4);
        rt.free_device(cand, (size_t)128 * 2048 * 4);
        rt.free_device(ghist, rows * 2048 * 4);
        rt.free_device(out, rows * kTop * 4);
        rt.free_device(positions, rows * 4);
        rt.free_device(scores, score_bytes);
    }
};

enum class Mode { Local, Ghist, Baseline };

void launch(xe2::L0Runtime& rt, const Kernels& k, Bufs& b, Mode mode, int m, int stride, int hist_groups) {
    if (mode == Mode::Baseline) {
        rt.launch(k.baseline, (uint32_t)m, 1, 1, 256, 1, 1, b.scores, b.positions, b.out, stride);
    } else if (mode == Mode::Local) {
        rt.launch(k.select, (uint32_t)m, 1, 1, 256, 1, 1, b.scores, b.positions, b.ghist, b.cand, b.cnt, b.out, stride, 0);
    } else {
        if (hist_groups == 0) {  // the engine's routing for short strides: select alone
            rt.launch(k.select, (uint32_t)m, 1, 1, 256, 1, 1, b.scores, b.positions, b.ghist, b.cand, b.cnt, b.out, stride, 0);
            return;
        }
        rt.launch(k.hist, (uint32_t)hist_groups, (uint32_t)m, 1, 256, 1, 1, b.scores, b.positions, b.ghist, stride);
        rt.launch(k.collect, (uint32_t)hist_groups, (uint32_t)m, 1, 256, 1, 1, b.scores, b.positions, b.ghist, b.cand, b.cnt, stride);
        rt.launch(k.select, (uint32_t)m, 1, 1, 256, 1, 1, b.scores, b.positions, b.ghist, b.cand, b.cnt, b.out, stride, hist_groups);
    }
}

std::vector<int> run(xe2::L0Runtime& rt, const Kernels& k, Bufs& b, Mode mode, int m, int stride, int hist_groups) {
    std::vector<int> out((size_t)m * kTop, -7);
    rt.h2d(b.out, out.data(), out.size() * 4);
    rt.sync();
    launch(rt, k, b, mode, m, stride, hist_groups);
    rt.d2h(out.data(), b.out, out.size() * 4);
    rt.sync();
    if (mode == Mode::Ghist) {
        std::vector<uint32_t> gh((size_t)m * 2048);
        rt.d2h(gh.data(), b.ghist, gh.size() * 4);
        rt.sync();
        for (const uint32_t v : gh)
            if (v != 0u) throw std::runtime_error("ghist not re-zeroed by qwen4_qsa_topk512_select");
    }
    return out;
}

int bucket_stride(int comp_g) {
    const int pos = 4 * comp_g - 1;
    if (pos < 2051) return 512;
    if (pos < 8192) return 2048;
    if (pos < 32768) return 8192;
    if (pos < 65536) return 16384;
    return 262144;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("usage: test_qwen4_qsa_top512 <kernel_dir> [--device N] [--baseline dir] [--scores file] [--bench]");
    std::string kdir = argv[1], base_dir, scores_file;
    int device = 0;
    bool bench = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (a == "--baseline" && i + 1 < argc) base_dir = argv[++i];
        else if (a == "--scores" && i + 1 < argc) scores_file = argv[++i];
        else if (a == "--bench") bench = true;
        else throw std::invalid_argument("unknown argument " + a);
    }
    if (bench) setenv("XE_SERVE_TS_PROFILE", "1", 1);
    xe2::L0Runtime rt(device);
    Kernels k;
    const auto mod = rt.load_module(kdir, "qwen4_ops_decode128");
    k.hist = rt.get_kernel(mod, "qwen4_qsa_topk512_hist");
    k.collect = rt.get_kernel(mod, "qwen4_qsa_topk512_collect");
    k.select = rt.get_kernel(mod, "qwen4_qsa_topk512_select");
    if (!base_dir.empty()) k.baseline = rt.get_kernel(rt.load_module(base_dir, "qwen4_ops_decode128"), "qwen4_qsa_topk512_select");

    // Real rows from a live run, if given.
    std::vector<std::vector<uint32_t>> real_rows;
    if (!scores_file.empty()) {
        std::ifstream f(scores_file, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + scores_file);
        int32_t n = 0;
        while (f.read(reinterpret_cast<char*>(&n), 4)) {
            if (n < 0 || n > 262144) throw std::runtime_error("bad comp_g in scores file");
            std::vector<uint32_t> r(n);
            if (!f.read(reinterpret_cast<char*>(r.data()), (std::streamsize)n * 4)) throw std::runtime_error("short scores file");
            real_rows.push_back(std::move(r));
        }
        std::printf("loaded %zu real rows from %s\n", real_rows.size(), scores_file.c_str());
    }

    if (bench) {
        struct Cell { std::string name; std::vector<uint32_t> row; };
        std::vector<Cell> cells;
        for (const int n : {500, 2048, 2050, 4096, 6000, 8192, 32768, 262144}) {
            std::mt19937 prng(7u + (uint32_t)n);
            Cell c{"relu-sum n=" + std::to_string(n), std::vector<uint32_t>(n)};
            fill_row(c.row.data(), n, Shape::ReluSum, prng);
            cells.push_back(std::move(c));
        }
        for (size_t i = 0; i < real_rows.size(); ++i)  // first real row of each size
            if (i == 0 || real_rows[i].size() != real_rows[i - 1].size())
                cells.push_back({"real#" + std::to_string(i) + " n=" + std::to_string(real_rows[i].size()), real_rows[i]});
        for (const auto& c : cells) {
            const int n = (int)c.row.size();
            const int stride = std::max(bucket_stride(n), n);
            Bufs b(rt, (size_t)stride, 1);
            std::vector<uint32_t> host(stride, 0u);
            std::copy(c.row.begin(), c.row.end(), host.begin());
            const int pos = 4 * n - 1;
            rt.h2d(b.scores, host.data(), (size_t)stride * 4);
            rt.h2d(b.positions, &pos, 4);
            rt.sync();
            const int hg = xe2::qwen4_qsa_topk_hist_groups(1, stride);  // the engine's routing for one decode row
            constexpr int kBlocks = 5, kReps = 40;
            std::vector<double> blk_old, blk_g, blk_g_span, blk_l, blk_k1, blk_kc, blk_k2;
            for (int blk = 0; blk < kBlocks; ++blk) {
                std::vector<double> t_old, t_g, t_g_span, t_l, t_k1, t_kc, t_k2;
                for (int r = 0; r < kReps; ++r) {
                    rt.ts_begin();
                    if (k.baseline) launch(rt, k, b, Mode::Baseline, 1, stride, kHistGroups);
                    launch(rt, k, b, Mode::Ghist, 1, stride, hg);
                    launch(rt, k, b, Mode::Local, 1, stride, 0);
                    rt.sync();
                    std::vector<ze_kernel_timestamp_result_t> ts(rt.ts_cursor_);
                    for (size_t e = 0; e < rt.ts_cursor_; ++e) zeEventQueryKernelTimestamp(rt.ts_events_[e], &ts[e]);
                    auto us = [&](size_t e) { return (double)((ts[e].global.kernelEnd - ts[e].global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3; };
                    size_t e = 0;
                    if (k.baseline) t_old.push_back(us(e++));
                    const size_t nk = hg ? 3 : 1;
                    t_g.push_back(hg ? us(e) + us(e + 1) + us(e + 2) : us(e));
                    t_k1.push_back(hg ? us(e) : 0.0);
                    t_kc.push_back(hg ? us(e + 1) : 0.0);
                    t_k2.push_back(us(e + nk - 1));
                    t_g_span.push_back((double)((ts[e + nk - 1].global.kernelEnd - ts[e].global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
                    e += nk;
                    t_l.push_back(us(e));
                    rt.ts_recording_ = false;
                }
                auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
                blk_old.push_back(med(t_old));
                blk_g.push_back(med(t_g));
                blk_g_span.push_back(med(t_g_span));
                blk_l.push_back(med(t_l));
                blk_k1.push_back(med(t_k1));
                blk_kc.push_back(med(t_kc));
                blk_k2.push_back(med(t_k2));
            }
            auto summ = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%7.2f us [%6.2f..%6.2f]", v[v.size() / 2], v.front(), v.back());
                return std::string(buf);
            };
            std::printf("BENCH %-22s stride=%-6d old=%s | new (engine routing): sum=%s span=%s (hist=%s collect=%s select=%s) | new local=%s\n",
                        c.name.c_str(), stride, k.baseline ? summ(blk_old).c_str() : "n/a", summ(blk_g).c_str(),
                        summ(blk_g_span).c_str(), summ(blk_k1).c_str(), summ(blk_kc).c_str(), summ(blk_k2).c_str(),
                        summ(blk_l).c_str());
        }
        return 0;
    }

    // Correctness: three rows per launch (comp_g n, n - 3, n - 1 + a position offset), aligned and unaligned
    // strides, words past comp_g poisoned, local mode and the multi-WG histogram at several grid widths.
    const int counts[] = {0, 1, 511, 512, 513, 514, 1023, 1024, 1025, 2047, 2048, 2049, 2051, 3000, 4095, 4096, 4097, 8191,
                          8192, 16384, 32768, 81920, 262144};
    int checked = 0, base_checked = 0, base_poison_diff = 0, base_poison_rows = 0;
    auto check_launch = [&](std::vector<std::vector<uint32_t>>& rows, const std::string& what, bool aligned) -> bool {
        const int m = (int)rows.size();
        int max_n = 0;
        for (const auto& r : rows) max_n = std::max(max_n, (int)r.size());
        const int stride = aligned ? ((max_n + 3) & ~3) + 4 : ((max_n + 3) & ~3) + 1;
        Bufs b(rt, (size_t)stride * m, (size_t)m);
        std::vector<uint32_t> host((size_t)stride * m, 0u);
        std::vector<int> pos(m);
        for (int r = 0; r < m; ++r) {
            const int n = (int)rows[r].size();
            std::copy(rows[r].begin(), rows[r].end(), host.begin() + (size_t)r * stride);
            for (int g = n; g < stride; ++g) host[(size_t)r * stride + g] = (g & 1) ? 0x7F7FFFFFu : 0xFFFFFFFFu;
            pos[r] = 4 * n - 1 + (r % 4);  // comp_g = (pos + 1) >> 2 = n for every offset 0..3
            if (n == 0) pos[r] = -1 - r;
        }
        rt.h2d(b.scores, host.data(), host.size() * 4);
        rt.h2d(b.positions, pos.data(), pos.size() * 4);
        rt.sync();
        std::vector<std::vector<int>> outs;
        outs.push_back(run(rt, k, b, Mode::Local, m, stride, 0));
        for (const int nc : {1, 7, kHistGroups}) outs.push_back(run(rt, k, b, Mode::Ghist, m, stride, nc));
        for (int r = 0; r < m; ++r) {
            const int n = (int)rows[r].size();
            const Selection spec = top512_spec(rows[r].data(), n);
            for (size_t o = 0; o < outs.size(); ++o) {
                if (!std::equal(spec.begin(), spec.end(), outs[o].begin() + (size_t)r * kTop)) {
                    std::fprintf(stderr, "FAIL %s aligned=%d row=%d n=%d variant=%zu\n", what.c_str(), (int)aligned, r, n, o);
                    return false;
                }
            }
            ++checked;
        }
        if (k.baseline) {
            const auto old = run(rt, k, b, Mode::Baseline, m, stride, 0);
            for (int r = 0; r < m; ++r) {
                const int n = (int)rows[r].size();
                const bool same = std::equal(outs[0].begin() + (size_t)r * kTop, outs[0].begin() + (size_t)(r + 1) * kTop,
                                             old.begin() + (size_t)r * kTop);
                if (row_is_clean(rows[r].data(), n)) {
                    if (!same) {
                        std::fprintf(stderr, "FAIL baseline differs on a clean row: %s aligned=%d row=%d n=%d\n",
                                     what.c_str(), (int)aligned, r, n);
                        return false;
                    }
                    ++base_checked;
                } else {
                    ++base_poison_rows;
                    base_poison_diff += same ? 0 : 1;
                }
            }
        }
        return true;
    };

    for (const int n : counts) {
        for (int s = 0; s < (int)Shape::kCount; ++s) {
            for (const bool aligned : {true, false}) {
                std::mt19937 prng(31u * (uint32_t)n + 101u * (uint32_t)s + (uint32_t)aligned);
                std::vector<std::vector<uint32_t>> rows;
                for (const int nn : {n, std::max(0, n - 3), std::max(0, n - 1)}) {
                    std::vector<uint32_t> r(nn);
                    fill_row(r.data(), nn, (Shape)s, prng);
                    rows.push_back(std::move(r));
                }
                if (!check_launch(rows, std::string(shape_name((Shape)s)) + " n=" + std::to_string(n), aligned)) return 1;
            }
        }
    }
    for (size_t i = 0; i < real_rows.size(); ++i) {
        std::vector<std::vector<uint32_t>> rows{real_rows[i]};
        for (const bool aligned : {true, false})
            if (!check_launch(rows, "real#" + std::to_string(i), aligned)) return 1;
    }
    std::printf("PASS: %d rows x 4 variants (local, multi-WG hist at 1/7/%d groups) == CPU spec\n", checked, kHistGroups);
    if (k.baseline)
        std::printf("PASS: v0.12.0 baseline bit-identical on %d clean rows; sign-bit poisoned rows: %d of %d differ (baseline is not defined there)\n",
                    base_checked, base_poison_diff, base_poison_rows);
    return 0;
}
