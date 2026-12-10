// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU work-group emulator for the S operand path of qwen4_gdn_wy_recur_c64 in kernels/qwen4_ops.cl
// (Grid (4, Hv, 1), Local (128, 1, 1): 8 sub-groups of 16 lanes).
//
// Per chunk, every sub-group packs its exact FP32 state slice (sA0, sA1, sB0, sB1) to BF16 pairs in SLM (step 1), and
// step 2 reads the DPAS B operands of S back with LOAD_BS. The emulator takes the block-write offsets, the packed
// component order, the LOAD_BS address expression and the barrier between them from the kernel source, runs them per
// work-item on an SLM array that tracks accesses per barrier interval, and checks:
//   - every LOAD_BS(kp, 0 / 16), LOAD_BS(kp + 8, 0 / 16), kp = kb2 * 16, kb2 = 0..3, of every lane of every sub-group
//     equals the bf16 DPAS B operand of S: component j, lane n = bf16(S[v][2 (KP + j)]) | bf16(S[v][2 (KP + j) + 1]) << 16,
//     v = VOFF + n (the value the old [64][33] gather layout returned; that layout is emulated too);
//   - all SLM addresses stay inside S_blk;
//   - no SLM race: a word one work-item writes and another reads or writes in the same barrier interval;
//   - chunk_g_end is read once per chunk, so moving the read before step 1 cannot change its value.
// Equal operands give equal DPAS results, so the kernel output is bit-identical to the gather layout.
//
// Build and run from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra tests/test_gdn_wy_recur_slm_cpu.cpp -o /tmp/test_gdn_wy_recur_slm_cpu
//   /tmp/test_gdn_wy_recur_slm_cpu [path/to/qwen4_ops.cl]
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
        if (g_fail <= 20) std::printf("[FAIL] %s\n", what.c_str());
    }
}

constexpr int kSgs = 8;
constexpr int kLanes = 16;

// Same rounding as f32_to_bf16 in kernels/qwen4_ops.cl.
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
uint32_t pack(float lo, float hi) { return (uint32_t)f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16); }

// SLM words with per-interval access tracking (writer / reader: -1 none, -2 several work-items).
struct Slm {
    std::vector<uint32_t> v;
    std::vector<int> writer, reader;
    int races = 0, oob = 0;
    explicit Slm(size_t n) : v(n, 0xDEADBEEFu), writer(n, -1), reader(n, -1) {}
    void barrier() {
        std::fill(writer.begin(), writer.end(), -1);
        std::fill(reader.begin(), reader.end(), -1);
    }
    uint32_t rd(long i, int item) {
        if (i < 0 || i >= (long)v.size()) { ++oob; return 0; }
        if (writer[i] != -1 && writer[i] != item) ++races;
        reader[i] = (reader[i] == -1 || reader[i] == item) ? item : -2;
        return v[i];
    }
    void wr(long i, int item, uint32_t x) {
        if (i < 0 || i >= (long)v.size()) { ++oob; return; }
        if ((writer[i] != -1 && writer[i] != item) || (reader[i] != -1 && reader[i] != item)) ++races;
        writer[i] = item;
        v[i] = x;
    }
};

// What the emulator takes from the kernel source.
struct Layout {
    long slm_words = 0;
    int wr_sg_mul = 0, wr_off[2] = {0, 0}, wr_block = 0;     // block_write8(S_blk + (sg * MUL + OFF) * BLOCK, ...)
    int comp_vec[2][8][2] = {};                              // write w, component j: (vector, element) of lo / hi
    int bs_kp_shift = 0, bs_kp_mul = 0, bs_v_shift = 0, bs_block = 0;  // S_blk + (((KP) >> a) * b + ((VOFF) >> c)) * d
    bool barrier_between = false;
    int g_end_reads = 0;
};

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::printf("[FAIL] cannot open %s (run from repository root)\n", path.c_str());
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string kernel_body(const std::string& src) {
    const size_t a = src.find("kernel void qwen4_gdn_wy_recur_c64(");
    const size_t b = a == std::string::npos ? a : src.find("\nkernel void ", a + 10);
    if (a == std::string::npos) {
        std::printf("[FAIL] qwen4_gdn_wy_recur_c64 not found\n");
        std::exit(1);
    }
    return src.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

bool parse(const std::string& k, Layout& L) {
    std::smatch m;
    if (!std::regex_search(k, m, std::regex(R"(local uint\s+S_blk\[(\d+)\s*\*\s*(\d+)\])"))) return false;
    L.slm_words = std::stol(m[1]) * std::stol(m[2]);

    // The two pack writes and their component lists.
    const std::regex wr_re(R"(intel_sub_group_block_write8\(S_blk \+ \(sg \* (\d+) \+ (\d+)\) \* (\d+), \(uint8\)\(([^;]*)\);)");
    const std::regex comp_re(R"(\(uint\)f32_to_bf16\(s([AB])([01])\.s(\d)\) \| \(\(uint\)f32_to_bf16\(s([AB])([01])\.s(\d)\) << 16\))");
    int w = 0;
    size_t last_write_end = 0;
    for (auto it = std::sregex_iterator(k.begin(), k.end(), wr_re); it != std::sregex_iterator(); ++it, ++w) {
        if (w >= 2) return false;
        const auto& mm = *it;
        L.wr_sg_mul = std::stoi(mm[1]);
        L.wr_off[w] = std::stoi(mm[2]);
        L.wr_block = std::stoi(mm[3]);
        const std::string comps = mm[4];
        int j = 0;
        for (auto ci = std::sregex_iterator(comps.begin(), comps.end(), comp_re); ci != std::sregex_iterator(); ++ci, ++j) {
            if (j >= 8) return false;
            const auto& c = *ci;
            // Flat element id: (sA: 0, sB: 16) + vector (0 / 1) * 8 + component (0..7).
            L.comp_vec[w][j][0] = (c[1] == "A" ? 0 : 16) + std::stoi(c[2]) * 8 + std::stoi(c[3]);
            L.comp_vec[w][j][1] = (c[4] == "A" ? 0 : 16) + std::stoi(c[5]) * 8 + std::stoi(c[6]);
        }
        if (j != 8) return false;
        last_write_end = (size_t)(mm.position(0) + mm.length(0));
    }
    if (w != 2) return false;

    if (!std::regex_search(k, m, std::regex(R"(#define LOAD_BS\(KP, VOFF\) as_int8\(intel_sub_group_block_read8\(S_blk \+ \(\(\(KP\) >> (\d+)\) \* (\d+) \+ \(\(VOFF\) >> (\d+)\)\) \* (\d+)\)\))")))
        return false;
    L.bs_kp_shift = std::stoi(m[1]);
    L.bs_kp_mul = std::stoi(m[2]);
    L.bs_v_shift = std::stoi(m[3]);
    L.bs_block = std::stoi(m[4]);
    const size_t def = (size_t)m.position(0);
    L.barrier_between = def > last_write_end && k.substr(last_write_end, def - last_write_end).find("barrier(CLK_LOCAL_MEM_FENCE);") != std::string::npos;

    // Call sites the emulator replays.
    for (const char* s : {"int kp = kb2 * 16;", "for (int kb2 = 0; kb2 < 4; ++kb2)", "LOAD_BS(kp, 0);", "LOAD_BS(kp, 16);",
                          "LOAD_BS(kp + 8, 0);", "LOAD_BS(kp + 8, 16);"})
        if (k.find(s) == std::string::npos) return false;

    for (size_t p = k.find("chunk_g_end["); p != std::string::npos; p = k.find("chunk_g_end[", p + 1)) ++L.g_end_reads;
    return true;
}

// One work-group, one chunk: fp32 state slice of 32 v rows x 128 k, local to the work-group (v0 = 0).
// sA(sg, lane)[e] = S[lane][sg * 16 + e], sB(sg, lane)[e] = S[16 + lane][sg * 16 + e], e = 0..15.
using State = std::vector<float>;  // [32][128]

int run_case(const Layout& L, const State& S, const std::string& tag, Slm& slm, bool barrier_before_writes) {
    // Step 1: pack writes. A barrier separates them from the previous chunk's reads in the kernel (end of loop).
    if (barrier_before_writes) slm.barrier();
    for (int sg = 0; sg < kSgs; ++sg)
        for (int lane = 0; lane < kLanes; ++lane) {
            const int item = sg * kLanes + lane;
            auto elem = [&](int flat) {  // (A/B) * 16 + vec * 8 + e
                const int v = (flat >= 16 ? 16 : 0) + lane;
                return S[(size_t)v * 128 + sg * 16 + (flat & 15)];
            };
            for (int w = 0; w < 2; ++w) {
                const long base = (long)(sg * L.wr_sg_mul + L.wr_off[w]) * L.wr_block;
                for (int j = 0; j < 8; ++j)
                    slm.wr(base + j * kLanes + lane, item, pack(elem(L.comp_vec[w][j][0]), elem(L.comp_vec[w][j][1])));
            }
        }
    if (L.barrier_between) slm.barrier();

    // Step 2: LOAD_BS reads, compared with the DPAS B operand of S.
    int bad = 0;
    for (int sg = 0; sg < kSgs; ++sg)
        for (int lane = 0; lane < kLanes; ++lane) {
            const int item = sg * kLanes + lane;
            for (int kb2 = 0; kb2 < 4; ++kb2) {
                const int kp = kb2 * 16;
                const int KPs[4] = {kp, kp, kp + 8, kp + 8};
                const int VOFFs[4] = {0, 16, 0, 16};
                for (int q = 0; q < 4; ++q) {
                    const long base = (long)((KPs[q] >> L.bs_kp_shift) * L.bs_kp_mul + (VOFFs[q] >> L.bs_v_shift)) * L.bs_block;
                    bool ok = true;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t got = slm.rd(base + j * kLanes + lane, item);
                        const int v = VOFFs[q] + lane, k0 = 2 * (KPs[q] + j);
                        const uint32_t want = pack(S[(size_t)v * 128 + k0], S[(size_t)v * 128 + k0 + 1]);
                        ok &= got == want;
                    }
                    bad += !ok;
                    check(ok, tag + " sg " + std::to_string(sg) + " lane " + std::to_string(lane) + " kb2 " +
                                  std::to_string(kb2) + " LOAD_BS #" + std::to_string(q));
                }
            }
        }
    return bad;
}

// The pre-change layout: local uint S_bf16_t[64][33], S[kp0 + j][lane] / [16 + lane] = packed (sA / sB) pair j,
// LOAD_BS(KP, VOFF)[j] = S[KP + j][VOFF + lane]. Checks the reference above is the value the old kernel read.
void check_old_layout(const State& S) {
    std::vector<uint32_t> T(64 * 33);
    for (int sg = 0; sg < kSgs; ++sg)
        for (int lane = 0; lane < kLanes; ++lane)
            for (int j = 0; j < 8; ++j) {
                const int k0 = sg * 16 + 2 * j;
                T[(sg * 8 + j) * 33 + lane] = pack(S[(size_t)lane * 128 + k0], S[(size_t)lane * 128 + k0 + 1]);
                T[(sg * 8 + j) * 33 + 16 + lane] = pack(S[(size_t)(16 + lane) * 128 + k0], S[(size_t)(16 + lane) * 128 + k0 + 1]);
            }
    bool ok = true;
    for (int KP = 0; KP < 64; KP += 8)
        for (int VOFF = 0; VOFF < 32; VOFF += 16)
            for (int lane = 0; lane < kLanes; ++lane)
                for (int j = 0; j < 8; ++j) {
                    const int v = VOFF + lane, k0 = 2 * (KP + j);
                    ok &= T[(KP + j) * 33 + VOFF + lane] == pack(S[(size_t)v * 128 + k0], S[(size_t)v * 128 + k0 + 1]);
                }
    check(ok, "old [64][33] gather layout equals the DPAS B operand reference");
}

float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "kernels/qwen4_ops.cl";
    const std::string k = kernel_body(read_file(path));
    Layout L;
    check(parse(k, L), "kernel source has the S_blk declaration, two pack block writes, LOAD_BS and its call sites");
    if (g_fail) return 1;
    check(L.barrier_between, "barrier(CLK_LOCAL_MEM_FENCE) between the pack writes and the LOAD_BS reads");
    check(L.g_end_reads == 1, "chunk_g_end read once per chunk (got " + std::to_string(L.g_end_reads) + ")");

    std::mt19937 rng(20261208);
    int cases = 0;
    for (int c = 0; c < 64; ++c) {
        State S(32 * 128);
        for (auto& x : S) {
            switch (c % 4) {
                case 0: x = std::uniform_real_distribution<float>(-4.0f, 4.0f)(rng); break;
                case 1: x = bits_to_float((uint32_t)rng()); break;  // any bit pattern: NaN, Inf, denormals
                case 2: x = bits_to_float(((uint32_t)rng() & 0xFFFF0000u) | 0x8000u); break;  // rounding ties
                default: x = bits_to_float(((uint32_t)rng() & 0xFFFF0000u) | ((uint32_t)rng() & 0x7FFFu)); break;
            }
        }
        // Distinct value per (v, k) on case 0 so a swapped operand cannot match by accident.
        if (c == 0)
            for (int v = 0; v < 32; ++v)
                for (int kk = 0; kk < 128; ++kk) S[(size_t)v * 128 + kk] = (float)(v * 128 + kk + 1);
        check_old_layout(S);
        // Two chunks back to back on one SLM array, as the kernel's chunk loop does.
        Slm slm((size_t)L.slm_words);
        run_case(L, S, "case " + std::to_string(c) + " chunk 0", slm, true);
        run_case(L, S, "case " + std::to_string(c) + " chunk 1", slm, true);
        check(slm.races == 0, "case " + std::to_string(c) + ": " + std::to_string(slm.races) + " SLM races");
        check(slm.oob == 0, "case " + std::to_string(c) + ": " + std::to_string(slm.oob) + " out-of-bounds SLM accesses");
        ++cases;
    }
    std::printf("%s: %d cases, %d checks passed, %d failed\n", g_fail ? "FAIL" : "PASS", cases, g_pass, g_fail);
    return g_fail ? 1 : 0;
}
