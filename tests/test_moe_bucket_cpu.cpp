// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU work-group emulator for the multi-work-group MoE bucketing in kernels/qwen4_moe_kernels.cl:
//   qwen4_moe_bucket_slm_hist + qwen4_moe_bucket_slm_scatter (Grid (NB, 1, 1), Local (256, 1, 1)).
//
// Each emulated kernel mirrors its OpenCL source: work-items run phase by phase between barriers, sub-groups of 16
// lanes run the sub-group scan and broadcast, and the SLM arrays are tracked per barrier interval. A word that one
// work-item writes and another reads or writes in the same interval (atomics excepted among themselves) is a race
// and fails the test.
//
// Checks, for E = 1..512, P = 1..131072, tile = 64 / 128, with and without InvPerm:
//   - Tiles and NTiles equal the formula the one-work-group qwen4_moe_bucket_slm wrote (and the GPU test checks);
//   - Perm is the stable counting sort (each bucket's pairs in ascending pair index), InvPerm its inverse;
//   - no SLM race in either kernel;
//   - the chunk size in the kernel source equals Qwen4Engine::kMoeBucketChunk in src/qwen4_model.hpp.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra tests/test_moe_bucket_cpu.cpp -o /tmp/test_moe_bucket_cpu
// Run from repository root:
//   /tmp/test_moe_bucket_cpu
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

constexpr int kLocal = 256;
constexpr int kSg = 16;
constexpr int kSlmMax = 513;  // Q4_BUCKET_SLM_MAX
int g_ppt = 0;                // Q4_BUCKET_PPT, read from the kernel source
int g_chunk = 0;              // Q4_BUCKET_CHUNK = 256 * Q4_BUCKET_PPT

// SLM array with per-interval access tracking. owner[i] is the work-item that wrote word i in this interval (-1:
// none, -2: several atomics), reader[i] the work-item that read it (-1: none, -2: several).
struct Slm {
    std::vector<int> v, writer, reader;
    std::vector<char> atomic_only;
    std::string name;
    int races = 0;
    Slm(const char* n, size_t size) : v(size, 0x5A5A5A5A), writer(size, -1), reader(size, -1), atomic_only(size, 0), name(n) {}
    void barrier() {
        std::fill(writer.begin(), writer.end(), -1);
        std::fill(reader.begin(), reader.end(), -1);
        std::fill(atomic_only.begin(), atomic_only.end(), 0);
    }
    int rd(size_t i, int item) {
        if (writer[i] != -1 && writer[i] != item) ++races;
        if (reader[i] == -1) reader[i] = item;
        else if (reader[i] != item) reader[i] = -2;
        return v[i];
    }
    void wr(size_t i, int item, int val) {
        if ((writer[i] != -1 && writer[i] != item) || (reader[i] != -1 && reader[i] != item)) ++races;
        writer[i] = item;
        atomic_only[i] = 0;
        v[i] = val;
    }
    int atomic_inc(size_t i, int item) {
        if (writer[i] != -1 && !atomic_only[i]) ++races;
        if (reader[i] != -1) ++races;
        if (writer[i] == -1) atomic_only[i] = 1;
        writer[i] = atomic_only[i] ? -2 : item;
        return v[i]++;
    }
};

int bucket_of(int e, int E) { return (e >= 0 && e < E) ? e : E; }

// qwen4_moe_bucket_slm_hist, one work-group.
int emulate_hist(const std::vector<int>& ids, std::vector<int>& counts, int E, int P, int w) {
    const int B = E + 1;
    Slm hist("hist", kSlmMax);
    std::vector<std::vector<int>> bk(kLocal, std::vector<int>(g_ppt));
    for (int lid = 0; lid < kLocal; ++lid) {
        const int p0 = w * g_chunk + lid;
        for (int i = 0; i < g_ppt; ++i) {
            const int p = p0 + i * 256;
            bk[lid][i] = (p < P) ? bucket_of(ids[p], E) : -1;
        }
        for (int i = lid; i < B; i += 256) hist.wr(i, lid, 0);
    }
    hist.barrier();
    for (int lid = 0; lid < kLocal; ++lid)
        for (int i = 0; i < g_ppt; ++i)
            if (bk[lid][i] >= 0) hist.atomic_inc(bk[lid][i], lid);
    hist.barrier();
    for (int lid = 0; lid < kLocal; ++lid)
        for (int i = lid; i < B; i += 256) counts[(size_t)w * B + i] = hist.rd(i, lid);
    return hist.races;
}

// qwen4_moe_bucket_slm_scatter, one work-group.
int emulate_scatter(const std::vector<int>& ids, const std::vector<int>& counts, std::vector<int>& tiles, int& ntiles,
                    std::vector<int>& perm, std::vector<int>* inv, int E, int P, int tile_size, int w, int NB) {
    const int B = E + 1;
    Slm tot("tot", kSlmMax), pre("pre", kSlmMax), sgb("sgb", 16 * kSlmMax), sg_c("sg_c", 16), sg_t("sg_t", 16),
        carry("carry", 2);
    Slm* all[] = {&tot, &pre, &sgb, &sg_c, &sg_t, &carry};
    auto barrier = [&] { for (Slm* s : all) s->barrier(); };

    std::vector<std::vector<int>> bk(kLocal, std::vector<int>(g_ppt));
    auto p0_of = [&](int lid) { return w * g_chunk + (lid >> 4) * (16 * g_ppt) + (lid & 15); };
    for (int lid = 0; lid < kLocal; ++lid) {
        const int p0 = p0_of(lid);
        for (int i = 0; i < g_ppt; ++i) {
            const int p = p0 + 16 * i;
            bk[lid][i] = (p < P) ? bucket_of(ids[p], E) : -1;
        }
        for (int i = lid; i < 16 * B; i += 256) sgb.wr(i, lid, 0);
        for (int b = lid; b < B; b += 256) {
            int q = 0;
            for (int c = 0; c < w; ++c) q += counts[(size_t)c * B + b];
            int t = q;
            for (int c = w; c < NB; ++c) t += counts[(size_t)c * B + b];
            pre.wr(b, lid, q);
            tot.wr(b, lid, t);
        }
        if (lid == 0) { carry.wr(0, lid, 0); carry.wr(1, lid, 0); }
    }
    barrier();

    for (int lid = 0; lid < kLocal; ++lid)
        for (int i = 0; i < g_ppt; ++i)
            if (bk[lid][i] >= 0) sgb.atomic_inc((size_t)(lid >> 4) * B + bk[lid][i], lid);

    std::vector<int> off(kLocal), tb(kLocal), cc(kLocal), tt(kLocal), cin(kLocal), tin(kLocal);
    for (int base = 0; base < B; base += 256) {
        for (int lid = 0; lid < kLocal; ++lid) {
            const int e = base + lid;
            cc[lid] = (e < B) ? tot.rd(e, lid) : 0;
            tt[lid] = (cc[lid] + tile_size - 1) / tile_size;
        }
        for (int sg = 0; sg < kSg; ++sg) {  // sub_group_scan_inclusive_add
            int sc = 0, st = 0;
            for (int lane = 0; lane < 16; ++lane) {
                const int lid = sg * 16 + lane;
                sc += cc[lid]; st += tt[lid];
                cin[lid] = sc; tin[lid] = st;
            }
            sg_c.wr(sg, sg * 16 + 15, cin[sg * 16 + 15]);
            sg_t.wr(sg, sg * 16 + 15, tin[sg * 16 + 15]);
        }
        barrier();
        for (int lid = 0; lid < kLocal; ++lid) {
            const int sg = lid >> 4, e = base + lid;
            int c_pre = carry.rd(0, lid), t_pre = carry.rd(1, lid);
            for (int i = 0; i < sg; ++i) { c_pre += sg_c.rd(i, lid); t_pre += sg_t.rd(i, lid); }
            off[lid] = c_pre + cin[lid] - cc[lid];
            tb[lid] = t_pre + tin[lid] - tt[lid];
            if (e < B) {
                tot.wr(e, lid, off[lid] + pre.rd(e, lid));
                if (w == 0) {
                    for (int j = 0; j < tt[lid]; ++j) {
                        const int pos = j * tile_size;
                        tiles[3 * (tb[lid] + j) + 0] = e;
                        tiles[3 * (tb[lid] + j) + 1] = off[lid] + pos;
                        tiles[3 * (tb[lid] + j) + 2] = std::min(tile_size, cc[lid] - pos);
                    }
                }
            }
        }
        barrier();
        carry.wr(0, 255, off[255] + cc[255]);
        carry.wr(1, 255, tb[255] + tt[255]);
        barrier();
    }
    if (w == 0) ntiles = carry.rd(1, 0);

    for (int lid = 0; lid < kLocal; ++lid) {
        for (int b = lid; b < B; b += 256) {
            int run = tot.rd(b, lid);
            for (int s = 0; s < 16; ++s) {
                const int c = sgb.rd((size_t)s * B + b, lid);
                sgb.wr((size_t)s * B + b, lid, run);
                run += c;
            }
        }
    }
    barrier();

    for (int sg = 0; sg < kSg; ++sg) {
        std::vector<std::vector<int>> rk(16, std::vector<int>(g_ppt, 0));
        for (int s = 0; s < g_ppt; ++s)
            for (int j = 0; j < 16; ++j) {
                const int v = bk[sg * 16 + j][s];  // sub_group_broadcast(bk[s], j)
                for (int lane = 0; lane < 16; ++lane)
                    for (int i = s; i < g_ppt; ++i)
                        if (v == bk[sg * 16 + lane][i] && (i > s || j < lane)) rk[lane][i] += 1;
            }
        for (int lane = 0; lane < 16; ++lane) {
            const int lid = sg * 16 + lane;
            for (int i = 0; i < g_ppt; ++i) {
                if (bk[lid][i] >= 0) {
                    const int p = p0_of(lid) + 16 * i;
                    const int dst = sgb.rd((size_t)sg * B + bk[lid][i], lid) + rk[lane][i];
                    perm[dst] = p;
                    if (inv) (*inv)[p] = dst;
                }
            }
        }
    }
    int races = 0;
    for (Slm* s : all) races += s->races;
    return races;
}

std::string slurp(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void run_case(const std::vector<int>& ids, int E, int tile, bool with_inv, const std::string& tag) {
    const int P = (int)ids.size();
    const int B = E + 1;
    const int NB = (P + g_chunk - 1) / g_chunk;
    const int max_tiles = P / tile + B;
    std::vector<int> counts((size_t)NB * B, -7);
    std::vector<int> tiles((size_t)max_tiles * 3, -9), perm(P, -1), inv(P, -1);
    int ntiles = -1, races = 0;
    for (int w = 0; w < NB; ++w) races += emulate_hist(ids, counts, E, P, w);
    // Work-groups of one launch run in any order; run the scatter in reverse to show they are independent.
    for (int w = NB - 1; w >= 0; --w)
        races += emulate_scatter(ids, counts, tiles, ntiles, perm, with_inv ? &inv : nullptr, E, P, tile, w, NB);

    std::vector<int> cnt(B, 0);
    for (int e : ids) cnt[bucket_of(e, E)]++;
    std::vector<int> off(B, 0);
    for (int b = 1; b < B; ++b) off[b] = off[b - 1] + cnt[b - 1];
    std::vector<std::array<int, 3>> ref;
    for (int b = 0; b < B; ++b)
        for (int j = 0; j * tile < cnt[b]; ++j) ref.push_back({b, off[b] + j * tile, std::min(tile, cnt[b] - j * tile)});
    std::vector<int> ref_perm(P), next = off;
    for (int p = 0; p < P; ++p) ref_perm[next[bucket_of(ids[p], E)]++] = p;

    const std::string where = tag + " E=" + std::to_string(E) + " P=" + std::to_string(P) + " tile=" + std::to_string(tile) +
                              (with_inv ? " inv" : "");
    bool tiles_ok = (ntiles == (int)ref.size()) && (int)ref.size() <= max_tiles;
    for (size_t t = 0; tiles_ok && t < ref.size(); ++t)
        tiles_ok = tiles[3 * t] == ref[t][0] && tiles[3 * t + 1] == ref[t][1] && tiles[3 * t + 2] == ref[t][2];
    check(tiles_ok, where + ": Tiles/NTiles");
    check(perm == ref_perm, where + ": Perm is the stable counting sort");
    if (with_inv) {
        bool inv_ok = true;
        for (int p = 0; p < P && inv_ok; ++p) inv_ok = (inv[p] >= 0 && inv[p] < P && perm[inv[p]] == p);
        check(inv_ok, where + ": InvPerm[Perm[i]] == i");
    } else {
        check(std::all_of(inv.begin(), inv.end(), [](int v) { return v == -1; }), where + ": InvPerm untouched when 0");
    }
    check(races == 0, where + ": SLM races = " + std::to_string(races));
}

}  // namespace

int main() {
    const std::string cl = slurp("kernels/qwen4_moe_kernels.cl");
    const std::string hpp = slurp("src/qwen4_model.hpp");
    std::smatch m;
    if (!std::regex_search(cl, m, std::regex(R"(#define\s+Q4_BUCKET_PPT\s+(\d+))"))) {
        std::printf("[FAIL] Q4_BUCKET_PPT not found in kernels/qwen4_moe_kernels.cl (run from the repository root)\n");
        return 1;
    }
    g_ppt = std::stoi(m[1]);
    g_chunk = 256 * g_ppt;
    check(std::regex_search(cl, m, std::regex(R"(#define\s+Q4_BUCKET_CHUNK\s+\(256 \* Q4_BUCKET_PPT\))")),
          "Q4_BUCKET_CHUNK is 256 * Q4_BUCKET_PPT");
    check(std::regex_search(hpp, m, std::regex(R"(kMoeBucketChunk\s*=\s*(\d+))")) && std::stoi(m[1]) == g_chunk,
          "Qwen4Engine::kMoeBucketChunk == Q4_BUCKET_CHUNK (" + std::to_string(g_chunk) + ")");

    std::mt19937 rng(20261208);
    auto gen = [&](int P, int E, int mode) {
        std::vector<int> ids(P);
        for (int p = 0; p < P; ++p) {
            const int r = (int)(rng() % 100);
            switch (mode) {
                case 0: ids[p] = (int)(rng() % E); break;                                        // uniform
                case 1: ids[p] = r < 80 ? (int)(rng() % E) : r < 85 ? -1 : r < 90 ? E : r < 95 ? E - 1 : E + 7; break;
                case 2: ids[p] = 3 % E; break;                                                   // one expert
                case 3: ids[p] = (int)((long)p * E / std::max(1, P)); break;                       // sorted
                case 4: ids[p] = E - 1 - (int)((long)p * E / std::max(1, P)); break;               // reverse sorted
                default: ids[p] = (int)(rng() % 3); break;                                       // few hot experts
            }
        }
        return ids;
    };
    int n_cases = 0;
    for (int E : {256, 512, 1, 7, 255, 384}) {
        for (int P : {1, 15, 16, 17, 255, 256, 257, 2047, 2048, 2049, 4133, 16384}) {
            for (int mode = 0; mode < 6; ++mode) {
                const std::vector<int> ids = gen(P, E, mode);
                for (int tile : {64, 128}) {
                    run_case(ids, E, tile, (n_cases & 1) == 0, "mode" + std::to_string(mode));
                    ++n_cases;
                }
            }
        }
    }
    // Production shapes: M = 8192 and M = 16384 prefill chunks at top_k = 8 (P = 65,536 / 131,072).
    for (int P : {65536, 131072}) {
        for (int mode : {0, 1}) {
            run_case(gen(P, 256, mode), 256, 128, true, "prod-mode" + std::to_string(mode));
            ++n_cases;
        }
    }
    run_case(gen(65536, 512, 0), 512, 128, false, "prod-E512");
    ++n_cases;
    std::printf("%d cases, %d checks passed, %d failed\n", n_cases, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
