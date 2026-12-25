// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Row invariance of the kernels a NemoChonk EXL3 shared decode step on --tp 2 adds to the non-EXL3 one, run on the
// Intel OpenCL CPU runtime (no GPU is opened).
//
// A shared step cuts its rows into chunks of at most four (src/nemochonk_slot_rows.hpp). With an EXL3 checkpoint the
// routed experts of a chunk run through x3_run_wave: exl3_moe_input_had128_bf16 per pair, then exl3_mul1_moe_dec_b*
// with one work-group per expert holding the 1..4 tokens that chose it (paths n_tok == 1, 2 and 3..4, which use
// FP16 DPAS with 1, 2 or 4 rows). The serial decode of one session runs every expert with one token. The output
// head is the stored EXL3 head (exl3_input_had128_bf16 + exl3_mul1_lmhead_dec_b*, path M == 1 against the 8-row
// 2D block path). On --tp 2 each rank owns the experts e % 2 == rank and nc_tp2_moe_reduce_ar_rmsnorm (P2P) or
// nc_moe_latent_reduce_rmsnorm_bf16 + nc_ep2_latent_sum_rmsnorm_bf16 (no P2P) add the two ranks' partial sums.
// Each check below compares a row computed among several rows with the same row computed alone, byte for byte, and
// for the cross-rank sums also rank 0 against rank 1.
//
// The CPU runtime has no Xe matrix or 2D block instructions, so on the CPU the EXL3 program is built with a small
// emulation of those builtins inserted after its typedefs: DPAS row by row in a fixed order, 2D block loads and
// stores element by element, prefetch as a no-op. That checks everything in the kernels except the hardware DPAS
// itself (pair compaction, the per-row a_sum order, epilogues, row addressing, untouched rows of other waves).
// XE_OCL_TEST_DEVICE=gpu builds the unmodified source with the native builtins: that run checks the hardware DPAS
// (needs an Intel Xe2 GPU).
//
//   g++ -std=c++20 -O2 tests/test_nemochonk_exl3_rowinv_ocl_cpu.cpp -lOpenCL -o test_nemochonk_exl3_rowinv_ocl_cpu
//   ./test_nemochonk_exl3_rowinv_ocl_cpu [kernels_dir]
//
// Prints SKIP and exits 0 without an Intel CPU OpenCL runtime (XE_OCL_TEST_REQUIRE=1 turns that into a failure).

#include "nemochonk_ocl_cpu_harness.hpp"

#include <array>
#include <functional>
#include <memory>

namespace {

using namespace nc_ocl;

// --- Xe builtins emulated for the CPU runtime (inserted only when the test runs on the CPU) -------------------------
const char* kXeEmulation = R"CLC(
// ---- test emulation of Xe builtins (CPU OpenCL runtime only) ----
inline uint emu_ld32(long base, int wb, int h, int pitch, int x, int y) {
    if (x < 0 || y < 0 || (x + 1) * 4 > wb || y >= h) return 0u;
    return ((global const uint*)(base + (long)y * pitch))[x];
}
inline ushort emu_ld16(long base, int wb, int h, int pitch, int x, int y) {
    if (x < 0 || y < 0 || (x + 1) * 2 > wb || y >= h) return (ushort)0;
    return ((global const ushort*)(base + (long)y * pitch))[x];
}
uint8 emu_IB_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 c) {
    const int l = (int)get_sub_group_local_id();
    uint v[8];
    for (int r = 0; r < 8; ++r) v[r] = emu_ld32(base, width_m1 + 1, height_m1 + 1, pitch_m1 + 1, c.x + l, c.y + r);
    return vload8(0, v);
}
uint4 emu_IB_block_read_flat_u32_m4k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 c) {
    const int l = (int)get_sub_group_local_id();
    uint v[4];
    for (int r = 0; r < 4; ++r) v[r] = emu_ld32(base, width_m1 + 1, height_m1 + 1, pitch_m1 + 1, c.x + l, c.y + r);
    return vload4(0, v);
}
// Not exercised by this test (prefill only); compiled so the program builds.
exl3_ushort64 emu_IB_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 c) {
    const int l = (int)get_sub_group_local_id();
    exl3_ushort64 v;
    for (int i = 0; i < 64; ++i) v[i] = emu_ld16(base, width_m1 + 1, height_m1 + 1, pitch_m1 + 1, c.x + (i / 32) * 16 + l, c.y + (i % 32));
    return v;
}
void intel_sub_group_2d_block_prefetch_32b_8r16x1c(global void* p, int w, int h, int pitch, int2 c) {}
void intel_sub_group_2d_block_prefetch_16b_32r16x2c(global void* p, int w, int h, int pitch, int2 c) {}
void intel_sub_group_2d_block_read_16b_8r16x2c(global void* p, int w, int h, int pitch, int2 c, private ushort* d) {
    const int l = (int)get_sub_group_local_id();
    for (int b = 0; b < 2; ++b)
        for (int r = 0; r < 8; ++r) d[b * 8 + r] = emu_ld16((long)p, w, h, pitch, c.x + b * 16 + l, c.y + r);
}
void intel_sub_group_2d_block_write_16b_8r16x1c(global void* p, int w, int h, int pitch, int2 c, private ushort* v) {
    const int l = (int)get_sub_group_local_id();
    for (int r = 0; r < 8; ++r) {
        const int x = c.x + l, y = c.y + r;
        if (x >= 0 && y >= 0 && (x + 1) * 2 <= w && y < h) ((global ushort*)((global uchar*)p + (long)y * pitch))[x] = v[r];
    }
}
// BF16 conversions: the CPU runtime declares cl_intel_bfloat16_conversions itself.
// DPAS k16 of one A row: lane n returns acc + sum_k A[k] * B[k][n], A[k] held by lane k, B[2j + h][n] in half h of
// b[j] on lane n. Same fixed order for every row, whatever the number of rows of the call.
inline float emu_dpas_row(short a, int8 b, float acc, int is_bf16) {
    int bb[8];
    vstore8(b, 0, bb);
    float s = acc;
    for (int k = 0; k < 16; ++k) {
        const ushort ak = as_ushort(intel_sub_group_shuffle(a, (uint)k));
        const uint w = (uint)bb[k >> 1];
        const ushort bk = (k & 1) ? (ushort)(w >> 16) : (ushort)(w & 0xFFFFu);
        const float fa = is_bf16 ? as_float(((uint)ak) << 16) : (float)as_half(ak);
        const float fb = is_bf16 ? as_float(((uint)bk) << 16) : (float)as_half(bk);
        s = fma(fa, fb, s);
    }
    return s;
}
float __attribute__((overloadable)) intel_sub_group_f16_f16_matrix_mad_k16(short a, int8 b, float acc) {
    return emu_dpas_row(a, b, acc, 0);
}
float2 __attribute__((overloadable)) intel_sub_group_f16_f16_matrix_mad_k16(short2 a, int8 b, float2 acc) {
    return (float2)(emu_dpas_row(a.s0, b, acc.s0, 0), emu_dpas_row(a.s1, b, acc.s1, 0));
}
float4 __attribute__((overloadable)) intel_sub_group_f16_f16_matrix_mad_k16(short4 a, int8 b, float4 acc) {
    return (float4)(emu_dpas_row(a.s0, b, acc.s0, 0), emu_dpas_row(a.s1, b, acc.s1, 0),
                    emu_dpas_row(a.s2, b, acc.s2, 0), emu_dpas_row(a.s3, b, acc.s3, 0));
}
float8 __attribute__((overloadable)) intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 acc) {
    return (float8)(emu_dpas_row(a.s0, b, acc.s0, 0), emu_dpas_row(a.s1, b, acc.s1, 0),
                    emu_dpas_row(a.s2, b, acc.s2, 0), emu_dpas_row(a.s3, b, acc.s3, 0),
                    emu_dpas_row(a.s4, b, acc.s4, 0), emu_dpas_row(a.s5, b, acc.s5, 0),
                    emu_dpas_row(a.s6, b, acc.s6, 0), emu_dpas_row(a.s7, b, acc.s7, 0));
}
float8 __attribute__((overloadable)) intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 acc) {
    return (float8)(emu_dpas_row(a.s0, b, acc.s0, 1), emu_dpas_row(a.s1, b, acc.s1, 1),
                    emu_dpas_row(a.s2, b, acc.s2, 1), emu_dpas_row(a.s3, b, acc.s3, 1),
                    emu_dpas_row(a.s4, b, acc.s4, 1), emu_dpas_row(a.s5, b, acc.s5, 1),
                    emu_dpas_row(a.s6, b, acc.s6, 1), emu_dpas_row(a.s7, b, acc.s7, 1));
}
// ---- end of test emulation ----
)CLC";

void replace_all(std::string& s, const std::string& a, const std::string& b) {
    for (size_t at = 0; (at = s.find(a, at)) != std::string::npos; at += b.size()) s.replace(at, a.size(), b);
}

// Kernels this test launches. On the CPU the other macro-generated kernels are dropped: the CPU compiler needs minutes
// per heavily unrolled DPAS kernel once the emulation is inlined.
// The bit rates differ only in how a lane unpacks its weight tile, the same for any number of rows; the CPU run
// keeps two of each kind (both tile decoders of the expert kernels), the GPU run all of them.
const std::vector<int>& moe_bits() {
    static const std::vector<int> cpu = {4, 12}, gpu = {4, 5, 6, 7, 8, 10, 12};
    return ocl_test_on_gpu() ? gpu : cpu;
}
const std::vector<int>& head_bits() {
    static const std::vector<int> cpu = {8, 16}, gpu = {8, 10, 12, 16};
    return ocl_test_on_gpu() ? gpu : cpu;
}
bool exl3_kernel_used(const std::string& name) {
    for (int b : moe_bits()) if (name == "exl3_mul1_moe_dec_b" + std::to_string(b)) return true;
    for (int b : head_bits()) if (name == "exl3_mul1_lmhead_dec_b" + std::to_string(b)) return true;
    return false;
}

// Drops every `EXL3_DEFINE_*(name, ...)` instantiation line whose kernel the test does not launch.
std::string keep_used_macro_kernels(const std::string& src) {
    std::istringstream in(src);
    std::ostringstream out;
    std::string line;
    int dropped = 0;
    while (std::getline(in, line)) {
        if (line.rfind("EXL3_DEFINE_", 0) == 0) {
            const size_t lp = line.find('('), comma = line.find(',');
            if (lp != std::string::npos && comma != std::string::npos && comma > lp) {
                std::string name = line.substr(lp + 1, comma - lp - 1);
                name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
                if (!exl3_kernel_used(name)) {
                    ++dropped;
                    out << "\n";
                    continue;
                }
            }
        }
        out << line << "\n";
    }
    if (dropped == 0) throw std::runtime_error("qwen4_exl3.cl: no macro-generated kernel found to drop");
    return out.str();
}

// Drops every plain `kernel void name(...) { ... }` (with its attribute lines) whose kernel the test does not launch.
std::string keep_used_plain_kernels(const std::string& src) {
    std::string out = src;
    int dropped = 0;
    for (size_t at = 0; (at = out.find("\nkernel void ", at)) != std::string::npos;) {
        const size_t name0 = at + 13, lp = out.find('(', name0);
        const std::string name = out.substr(name0, lp - name0);
        if (name == "KNAME" || name == "exl3_input_had128_bf16" || name == "exl3_moe_input_had128_bf16") {
            at = lp;
            continue;
        }
        size_t begin = at + 1;  // back over the attribute lines right above
        while (true) {
            const size_t prev = out.rfind('\n', begin - 2);
            if (prev == std::string::npos || out.compare(prev + 1, 13, "__attribute__") != 0) break;
            begin = prev + 1;
        }
        size_t i = out.find('{', lp);
        int depth = 0;
        for (; i < out.size(); ++i) {
            if (out.compare(i, 2, "//") == 0) { i = out.find('\n', i); continue; }
            if (out.compare(i, 2, "/*") == 0) { i = out.find("*/", i) + 1; continue; }
            if (out[i] == '{') ++depth;
            if (out[i] == '}' && --depth == 0) break;
        }
        if (i >= out.size()) throw std::runtime_error("qwen4_exl3.cl: unbalanced kernel " + name);
        out.erase(begin, i + 1 - begin);
        at = begin;
        ++dropped;
    }
    if (dropped == 0) throw std::runtime_error("qwen4_exl3.cl: no plain kernel found to drop");
    return out;
}

// qwen4_exl3.cl as the CPU runtime can build it: the IGC block-load prototypes become emulated functions.
std::string exl3_source_for_device(const std::string& src_in) {
    if (ocl_test_on_gpu()) return src_in;
    const std::string src = keep_used_plain_kernels(keep_used_macro_kernels(src_in));
    const std::string anchor = "typedef ushort exl3_ushort64 __attribute__((ext_vector_type(64)));\n";
    const size_t at = src.find(anchor);
    if (at == std::string::npos) throw std::runtime_error("qwen4_exl3.cl: typedef anchor not found");
    std::string out = src;
    for (const char* proto : {
             "exl3_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);\n",
             "uint8         __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);\n",
             "uint4         __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);\n"}) {
        const size_t p = out.find(proto);
        if (p == std::string::npos) throw std::runtime_error(std::string("qwen4_exl3.cl: prototype not found: ") + proto);
        out.erase(p, std::strlen(proto));
    }
    replace_all(out, "__builtin_IB_subgroup_block_read_flat_", "emu_IB_block_read_flat_");
    out.insert(out.find(anchor) + anchor.size(), kXeEmulation);
    return out;
}

// --- FP16 helpers ----------------------------------------------------------------------------------------------------
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {  // subnormal half (inputs here are never below its range by much)
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half_ulp = 1u << (shift - 1);
        if (rem > half_ulp || (rem == half_ulp && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

std::vector<uint16_t> rand_f16(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2h(u(rng));
    return v;
}

std::vector<uint32_t> rand_u32(std::mt19937& rng, size_t n) {
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = (uint32_t)rng();
    return v;
}

// --- routed experts: exl3_mul1_moe_dec_b* -------------------------------------------------------------------------
// x3_run_wave's group table for the pairs whose expert has a slot in this wave: grp[u] = slot, grp[gs + u] = token
// mask, grp[2 gs + u] = 4-bit position of the token's pair inside its top-k, per token.
struct Groups {
    std::vector<int32_t> ids;  // [P] slot of every pair, -1 when not in this wave
    std::vector<int32_t> grp;  // [3 * gs]
    int gs = 0;
};

Groups build_groups(const std::vector<int32_t>& slot_of_pair, const std::vector<uint8_t>& in_wave, int TK) {
    Groups g;
    const int P = (int)slot_of_pair.size();
    g.ids.assign((size_t)P, -1);
    std::vector<int32_t> ge;
    std::vector<uint32_t> gmask, gslot;
    for (int p = 0; p < P; ++p) {
        const int32_t sl = slot_of_pair[(size_t)p];
        if (sl < 0 || !in_wave[(size_t)sl]) continue;
        g.ids[(size_t)p] = sl;
        size_t u = 0;
        while (u < ge.size() && ge[u] != sl) ++u;
        if (u == ge.size()) {
            ge.push_back(sl);
            gmask.push_back(0);
            gslot.push_back(0);
        }
        const int t = p / TK;
        gmask[u] |= 1u << t;
        gslot[u] |= (uint32_t)(p - t * TK) << (4 * t);
    }
    g.gs = (int)ge.size();
    g.grp.resize((size_t)3 * (size_t)std::max(1, g.gs));
    for (int u = 0; u < g.gs; ++u) {
        g.grp[(size_t)u] = ge[(size_t)u];
        g.grp[(size_t)(g.gs + u)] = (int32_t)gmask[(size_t)u];
        g.grp[(size_t)(2 * g.gs + u)] = (int32_t)gslot[(size_t)u];
    }
    return g;
}

constexpr uint16_t kSentinel16 = 0xA5A5;

// One decode-wave launch over `P` pairs (rows of A), writing BF16 rows of Out for the grouped pairs only.
void run_moe_dec(Cl& cl, cl_kernel k, const Mem& A, const Mem& W, const Mem& Svh, const Mem& Out, const Groups& g,
                 int P, int N, int K, int E, int TK) {
    if (g.gs == 0) return;
    Mem d_ids(cl.buf(g.ids.size() * 4, g.ids.data()));
    Mem d_grp(cl.buf(g.grp.size() * 4, g.grp.data()));
    Kern kk(k);
    kk.args(A, W, Svh, Out, A, W, Svh, Out, d_ids, d_grp, P, N, K, E, TK, g.gs, 0, 1);
    kk.k = nullptr;  // borrowed handle
    cl.run3(k, (size_t)(N / 128), 1, (size_t)g.gs, 512);
}

// A chunk of M tokens with top-k TK on one rank of --tp 2: experts e in [0, 2 * E), the rank owns e % 2 == rank in
// slot e / 2. waves = 2 splits the slots in two random sets (VRAM hits, then the experts that arrive from RAM).
void test_moe_dec(Cl& cl, int bits2, int N, int K, int E, int TK, int M, int waves, uint32_t seed) {
    std::mt19937 rng(seed);
    const int rows_per_blk = 2 * bits2;
    const size_t total_rows = (size_t)(K / 128) * (size_t)rows_per_blk;
    const std::string kname = "exl3_mul1_moe_dec_b" + std::to_string(bits2);
    cl_kernel k = cl.kernel(kname.c_str());
    const int P = M * TK;
    const int rank = (int)(rng() & 1u);
    std::vector<int32_t> slot_of_pair((size_t)P, -1);
    for (int t = 0; t < M; ++t) {
        std::vector<int> ex((size_t)(2 * E));
        std::iota(ex.begin(), ex.end(), 0);
        std::shuffle(ex.begin(), ex.end(), rng);
        for (int j = 0; j < TK; ++j) {
            const int e = ex[(size_t)j];
            slot_of_pair[(size_t)(t * TK + j)] = (e % 2 == rank) ? e / 2 : -1;
        }
    }
    std::vector<uint8_t> wave_of((size_t)E, 0);
    if (waves > 1) for (auto& w : wave_of) w = (uint8_t)(rng() & 1u);

    const auto w = rand_u32(rng, (size_t)E * total_rows * (size_t)N);
    const auto svh = rand_f16(rng, (size_t)E * (size_t)N, 0.25f, 1.5f);
    const auto a = rand_f16(rng, (size_t)P * (size_t)K, -2.0f, 2.0f);
    Mem d_w(cl.buf(w.size() * 4, w.data()));
    Mem d_svh(cl.buf(svh.size() * 2, svh.data()));
    Mem d_a(cl.buf(a.size() * 2, a.data()));

    // The chunk: every token of the chunk in the same launches, one per wave.
    std::vector<uint16_t> out_all((size_t)P * (size_t)N, kSentinel16);
    Mem d_out(cl.buf(out_all.size() * 2, out_all.data()));
    int by_tokens[5] = {0, 0, 0, 0, 0};  // groups of the chunk launches by token count
    for (int wv = 0; wv < waves; ++wv) {
        std::vector<uint8_t> in_wave((size_t)E);
        for (int s = 0; s < E; ++s) in_wave[(size_t)s] = (waves == 1) || (wave_of[(size_t)s] == wv);
        const Groups g = build_groups(slot_of_pair, in_wave, TK);
        for (int u = 0; u < g.gs; ++u) ++by_tokens[std::min(4, __builtin_popcount((uint32_t)g.grp[(size_t)(g.gs + u)]))];
        run_moe_dec(cl, k, d_a, d_w, d_svh, d_out, g, P, N, K, E, TK);
    }
    cl.read(d_out.m, out_all.data(), out_all.size() * 2);

    // The serial decode: each token alone (every group holds one token), one wave.
    int n_cmp = 0;
    for (int t = 0; t < M; ++t) {
        std::vector<int32_t> sp(slot_of_pair.begin() + (long)t * TK, slot_of_pair.begin() + (long)(t + 1) * TK);
        std::vector<uint16_t> a1(a.begin() + (long)t * TK * K, a.begin() + (long)(t + 1) * TK * K);
        std::vector<uint16_t> out1((size_t)TK * (size_t)N, kSentinel16);
        Mem d_a1(cl.buf(a1.size() * 2, a1.data()));
        Mem d_o1(cl.buf(out1.size() * 2, out1.data()));
        run_moe_dec(cl, k, d_a1, d_w, d_svh, d_o1, build_groups(sp, std::vector<uint8_t>((size_t)E, 1), TK), TK, N, K, E, TK);
        cl.read(d_o1.m, out1.data(), out1.size() * 2);
        for (int j = 0; j < TK; ++j) {
            const size_t row = (size_t)(t * TK + j);
            expect_same((kname + " pair row").c_str(), out1.data() + (size_t)j * N, out_all.data() + row * N, (size_t)N * 2,
                        (int)row);
            ++n_cmp;
        }
    }
    // Sanity: rows of pairs without a slot stay untouched, and grouped rows were written.
    for (int p = 0; p < P; ++p) {
        const uint16_t* r = out_all.data() + (size_t)p * N;
        const bool untouched = std::all_of(r, r + N, [](uint16_t v) { return v == kSentinel16; });
        if ((slot_of_pair[(size_t)p] < 0) != untouched) {
            if (!g_quiet) std::printf("  [FAIL] %s: pair %d %s\n", kname.c_str(), p, untouched ? "not written" : "written without a slot");
            ++g_fail;
        }
    }
    clReleaseKernel(k);
    if (!g_quiet) {
        std::printf("  %s N=%d K=%d E=%d TK=%d M=%d waves=%d rank=%d (groups of 1/2/3/4 tokens: %d/%d/%d/%d): %d pair rows == alone\n",
                    kname.c_str(), N, K, E, TK, M, waves, rank, by_tokens[1], by_tokens[2], by_tokens[3], by_tokens[4], n_cmp);
    }
}

// --- input rotation of the routed pairs: exl3_moe_input_had128_bf16 ------------------------------------------------
void test_moe_rot(Cl& cl, int K, int E, int TK, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    cl_kernel k = cl.kernel("exl3_moe_input_had128_bf16");
    const int P = M * TK;
    const auto x = rand_vec(rng, (size_t)M * K, 1.0f, false);
    const auto suh = rand_f16(rng, (size_t)E * K, -1.5f, 1.5f);
    std::vector<int32_t> ids((size_t)P);
    for (auto& v : ids) v = (int32_t)(rng() % (uint32_t)(E + 2)) - 1;  // includes -1 (no slot)
    Mem d_x(cl.buf(x.size() * 2, x.data())), d_suh(cl.buf(suh.size() * 2, suh.data())), d_ids(cl.buf(ids.size() * 4, ids.data()));
    auto run = [&](const Mem& X, const Mem& Ids, int p_cnt) {
        std::vector<uint16_t> o((size_t)p_cnt * K, kSentinel16);
        Mem d_o(cl.buf(o.size() * 2, o.data()));
        Kern kk(k);
        kk.args(X, d_suh, Ids, NullArg{}, d_o, p_cnt, K, E, TK);
        kk.k = nullptr;
        cl.run(k, (size_t)(K / 128), (size_t)p_cnt, 16);
        cl.read(d_o.m, o.data(), o.size() * 2);
        return o;
    };
    const auto all = run(d_x, d_ids, P);
    for (int t = 0; t < M; ++t) {
        std::vector<uint16_t> x1(x.begin() + (long)t * K, x.begin() + (long)(t + 1) * K);
        std::vector<int32_t> i1(ids.begin() + (long)t * TK, ids.begin() + (long)(t + 1) * TK);
        Mem d_x1(cl.buf(x1.size() * 2, x1.data())), d_i1(cl.buf(i1.size() * 4, i1.data()));
        const auto one = run(d_x1, d_i1, TK);
        expect_same("exl3_moe_input_had128_bf16", one.data(), all.data() + (size_t)t * TK * K, (size_t)TK * K * 2, t);
    }
    clReleaseKernel(k);
    if (!g_quiet) std::printf("  exl3_moe_input_had128_bf16 K=%d TK=%d M=%d: pair rows == alone\n", K, TK, M);
}

// --- EXL3 output head: exl3_input_had128_bf16 + exl3_mul1_lmhead_dec_b* ---------------------------------------------
void test_head(Cl& cl, int bits2, int N, int K, int Mmax, uint32_t seed) {
    std::mt19937 rng(seed);
    const std::string kname = "exl3_mul1_lmhead_dec_b" + std::to_string(bits2);
    cl_kernel k_rot = cl.kernel("exl3_input_had128_bf16");
    cl_kernel k_dec = cl.kernel(kname.c_str());
    const size_t total_rows = (size_t)(K / 128) * (size_t)(2 * bits2);
    const auto w = rand_u32(rng, total_rows * (size_t)N);
    const auto svh = rand_f16(rng, (size_t)N, 0.25f, 1.5f);
    const auto suh = rand_f16(rng, (size_t)K, -1.5f, 1.5f);
    const auto x = rand_vec(rng, (size_t)Mmax * K, 1.0f, false);
    Mem d_w(cl.buf(w.size() * 4, w.data())), d_svh(cl.buf(svh.size() * 2, svh.data())), d_suh(cl.buf(suh.size() * 2, suh.data()));
    // The engine's path: rotate nr rows into a [16, K] FP16 scratch, then decode nr rows of FP32 logits.
    auto run = [&](const uint16_t* xr, int nr) {
        Mem d_x(cl.buf((size_t)nr * K * 2, xr));
        Mem d_a(cl.buf((size_t)16 * K * 2));
        std::vector<float> o((size_t)nr * N, -7.0f);
        Mem d_o(cl.buf(o.size() * 4, o.data()));
        Kern kr(k_rot);
        kr.args(d_x, d_suh, d_a, nr, K);
        kr.k = nullptr;
        cl.run(k_rot, (size_t)(K / 128), (size_t)nr, 16);
        Kern kd(k_dec);
        kd.args(d_a, d_w, d_svh, d_o, nr, N, K, 1);
        kd.k = nullptr;
        cl.run(k_dec, (size_t)((N + 127) / 128), 1, 512);
        cl.read(d_o.m, o.data(), o.size() * 4);
        return o;
    };
    std::vector<std::vector<float>> alone((size_t)Mmax);
    for (int r = 0; r < Mmax; ++r) alone[(size_t)r] = run(x.data() + (size_t)r * K, 1);
    for (int M = 2; M <= Mmax; ++M) {
        const auto all = run(x.data(), M);
        for (int r = 0; r < M; ++r) {
            expect_same((kname + " row of M=" + std::to_string(M)).c_str(), alone[(size_t)r].data(), all.data() + (size_t)r * N,
                        (size_t)N * 4, r);
        }
    }
    clReleaseKernel(k_rot);
    clReleaseKernel(k_dec);
    if (!g_quiet) std::printf("  exl3_input_had128_bf16 + %s N=%d K=%d: rows of M=2..%d == alone\n", kname.c_str(), N, K, Mmax);
}

// --- cross-rank expert sum on --tp 2 (nemochonk_ops.cl) -------------------------------------------------------------
// y_k rows of pairs the rank does not own hold garbage (the other wave's or stale bytes), as on the GPU.
struct RankInputs {
    std::vector<uint16_t> y;      // [M * TK, L]
    std::vector<float> w;         // [M, TK]
    std::vector<int32_t> ids;     // [M, TK]
};

RankInputs rand_rank_inputs(std::mt19937& rng, int M, int TK, int L, int E) {
    RankInputs in;
    in.y = rand_vec(rng, (size_t)M * TK * L, 1.0f, true);
    in.w.resize((size_t)M * TK);
    std::uniform_real_distribution<float> u(0.01f, 0.5f);
    for (auto& v : in.w) v = u(rng);
    in.ids.resize((size_t)M * TK);
    for (int t = 0; t < M; ++t) {
        std::vector<int> ex((size_t)E);
        std::iota(ex.begin(), ex.end(), 0);
        std::shuffle(ex.begin(), ex.end(), rng);
        for (int j = 0; j < TK; ++j) in.ids[(size_t)(t * TK + j)] = (j == TK - 1 && (rng() % 4) == 0) ? -1 : ex[(size_t)j];
    }
    return in;
}

// nc_tp2_moe_reduce_ar_rmsnorm for both ranks on one device, one after the other: each launch finds the peer's flag
// already raised, rank 1 runs first to deliver its partial sum, rank 0 then reads it, and rank 1 runs again to read
// rank 0's. Returns the two ranks' outputs [M, L].
struct SvmBuf {
    Cl& cl;
    void* p = nullptr;
    size_t bytes = 0;
    SvmBuf(Cl& c, size_t b) : cl(c), bytes(b) {
        p = clSVMAlloc(cl.ctx, CL_MEM_READ_WRITE, b, 0);
        if (!p) throw std::runtime_error("clSVMAlloc failed");
        std::vector<uint8_t> z(b, 0);
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, p, z.data(), b, 0, nullptr, nullptr));
    }
    ~SvmBuf() { clSVMFree(cl.ctx, p); }
    SvmBuf(const SvmBuf&) = delete;
    SvmBuf& operator=(const SvmBuf&) = delete;
    void put(const void* src, size_t n, size_t off = 0) {
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, static_cast<uint8_t*>(p) + off, src, n, 0, nullptr, nullptr));
    }
};

std::array<std::vector<uint16_t>, 2> run_tp2_p2p_reduce(Cl& cl, const RankInputs& in0, const RankInputs& in1,
                                                        const std::vector<uint16_t>& norm, int M, int TK, int L) {
    cl_kernel k = cl.kernel("nc_tp2_moe_reduce_ar_rmsnorm");
    const int slot_stride = 16 * 1536 * 2;  // floats per slot, as tp_slot_bytes / 4 holds many rows
    SvmBuf recv0(cl, (size_t)2 * slot_stride * 4), recv1(cl, (size_t)2 * slot_stride * 4);
    SvmBuf flags0(cl, 64), flags1(cl, 64);
    const uint64_t bufs[2] = {(uint64_t)(uintptr_t)recv0.p, (uint64_t)(uintptr_t)recv1.p};
    const uint64_t flgs[2] = {(uint64_t)(uintptr_t)flags0.p, (uint64_t)(uintptr_t)flags1.p};
    Mem d_bufs(cl.buf(16, bufs)), d_flags(cl.buf(16, flgs));
    Mem d_norm(cl.buf(norm.size() * 2, norm.data()));
    const RankInputs* in[2] = {&in0, &in1};
    std::array<std::vector<uint16_t>, 2> out;
    auto launch = [&](int rank) {
        const RankInputs& r = *in[rank];
        std::vector<uint32_t> sync(32, 0);  // epoch 0: this launch is epoch 1, slot 1
        Mem d_sync(cl.buf(sync.size() * 4, sync.data()));
        Mem d_y(cl.buf(r.y.size() * 2, r.y.data())), d_w(cl.buf(r.w.size() * 4, r.w.data()));
        Mem d_ids(cl.buf(r.ids.size() * 4, r.ids.data()));
        Mem d_out(cl.buf((size_t)M * L * 2));
        const uint32_t up = 1;  // the peer's arrival at epoch 1, already in this rank's flag array
        (rank == 0 ? flags0 : flags1).put(&up, 4, (size_t)(1 - rank) * 4);
        Kern kk(k);
        kk.args(d_y, d_w, d_ids, d_norm, d_out, TabArg{d_bufs.m}, TabArg{d_flags.m}, d_sync, rank, TK, L, slot_stride,
                1e-5f);
        kk.svm_ptrs({recv0.p, recv1.p, flags0.p, flags1.p});
        kk.k = nullptr;
        cl.run(k, (size_t)M, 1, 256);
        out[(size_t)rank].resize((size_t)M * L);
        cl.read(d_out.m, out[(size_t)rank].data(), out[(size_t)rank].size() * 2);
        cl.read(d_sync.m, sync.data(), sync.size() * 4);
        if (sync[16] != 0) throw std::runtime_error("nc_tp2_moe_reduce_ar_rmsnorm: P2P wait bailed out");
    };
    launch(1);
    launch(0);
    launch(1);
    clReleaseKernel(k);
    return out;
}

// Latent output of nc_tp2_ar_mix_moe_wide_read_bf16, the kernel one request decodes with when every expert is resident
// (M <= 4). Same two-rank order as run_tp2_p2p_reduce; the residual-stream half runs on zeros.
std::array<std::vector<uint16_t>, 2> run_tp2_mix_reduce(Cl& cl, const RankInputs& in0, const RankInputs& in1,
                                                        const std::vector<uint16_t>& norm, int M, int TK, int L) {
    cl_kernel k = cl.kernel("nc_tp2_ar_mix_moe_wide_read_bf16");
    const int D = 256, lat_off = (M * D * 2 + 63) & ~63;
    const int slot_bytes = 16 * 1536 * 2 * 4;
    SvmBuf recv0(cl, (size_t)2 * slot_bytes), recv1(cl, (size_t)2 * slot_bytes);
    SvmBuf flags0(cl, 64), flags1(cl, 64);
    const uint64_t bufs[2] = {(uint64_t)(uintptr_t)recv0.p, (uint64_t)(uintptr_t)recv1.p};
    const uint64_t flgs[2] = {(uint64_t)(uintptr_t)flags0.p, (uint64_t)(uintptr_t)flags1.p};
    Mem d_bufs(cl.buf(16, bufs)), d_flags(cl.buf(16, flgs));
    Mem d_norm(cl.buf(norm.size() * 2, norm.data()));
    const std::vector<uint16_t> zeros((size_t)M * D * 8, 0);
    const RankInputs* in[2] = {&in0, &in1};
    std::array<std::vector<uint16_t>, 2> out;
    auto launch = [&](int rank) {
        const RankInputs& r = *in[rank];
        std::vector<uint32_t> sync(32, 0);
        Mem d_sync(cl.buf(sync.size() * 4, sync.data()));
        Mem d_streams(cl.buf(zeros.size() * 2, zeros.data())), d_mix(cl.buf(zeros.size() * 2, zeros.data()));
        Mem d_wl(cl.buf(zeros.size() * 2, zeros.data())), d_rl(cl.buf(zeros.size() * 2, zeros.data()));
        Mem d_fr(cl.buf(zeros.size() * 2, zeros.data())), d_fn(cl.buf(zeros.size() * 2, zeros.data()));
        Mem d_x(cl.buf(zeros.size() * 2, zeros.data()));
        Mem d_y(cl.buf(r.y.size() * 2, r.y.data())), d_w(cl.buf(r.w.size() * 4, r.w.data()));
        Mem d_ids(cl.buf(r.ids.size() * 4, r.ids.data()));
        Mem d_out(cl.buf((size_t)M * L * 2));
        const uint32_t up = 1;
        (rank == 0 ? flags0 : flags1).put(&up, 4, (size_t)(1 - rank) * 4);
        Kern kk(k);
        kk.args(d_streams, d_mix, d_wl, d_rl, d_fr, d_fn, d_x, d_y, d_w, d_ids, d_norm, d_out, TabArg{d_bufs.m},
                TabArg{d_flags.m}, d_sync, rank, M, D, L, TK, slot_bytes, lat_off, 0.5f, 1e-5f);
        kk.svm_ptrs({recv0.p, recv1.p, flags0.p, flags1.p});
        kk.k = nullptr;
        cl.run(k, (size_t)M, 1, 256);
        out[(size_t)rank].resize((size_t)M * L);
        cl.read(d_out.m, out[(size_t)rank].data(), out[(size_t)rank].size() * 2);
        cl.read(d_sync.m, sync.data(), sync.size() * 4);
        if (sync[16] != 0) throw std::runtime_error("nc_tp2_ar_mix_moe_wide_read_bf16: P2P wait bailed out");
    };
    launch(1);
    launch(0);
    launch(1);
    clReleaseKernel(k);
    return out;
}

// No P2P: nc_moe_latent_reduce_rmsnorm_bf16 (partial sum of the rank's experts, FP32) + host relay +
// nc_ep2_latent_sum_rmsnorm_bf16.
std::array<std::vector<uint16_t>, 2> run_tp2_relay_reduce(Cl& cl, const RankInputs& in0, const RankInputs& in1,
                                                          const std::vector<uint16_t>& norm, int M, int TK, int L) {
    cl_kernel k_red = cl.kernel("nc_moe_latent_reduce_rmsnorm_bf16");
    cl_kernel k_sum = cl.kernel("nc_ep2_latent_sum_rmsnorm_bf16");
    Mem d_norm(cl.buf(norm.size() * 2, norm.data()));
    const RankInputs* in[2] = {&in0, &in1};
    std::vector<float> part[2];
    for (int rank = 0; rank < 2; ++rank) {
        const RankInputs& r = *in[rank];
        Mem d_y(cl.buf(r.y.size() * 2, r.y.data())), d_w(cl.buf(r.w.size() * 4, r.w.data()));
        Mem d_ids(cl.buf(r.ids.size() * 4, r.ids.data()));
        Mem d_f(cl.buf((size_t)M * L * 4)), d_b(cl.buf((size_t)M * L * 2));
        Kern kk(k_red);
        kk.args(d_y, d_w, d_ids, d_norm, d_f, d_b, TK, L, 1e-5f, rank, 2, 0);
        kk.k = nullptr;
        cl.run(k_red, (size_t)M, 1, 256);
        part[rank].resize((size_t)M * L);
        cl.read(d_f.m, part[rank].data(), part[rank].size() * 4);
    }
    std::array<std::vector<uint16_t>, 2> out;
    for (int rank = 0; rank < 2; ++rank) {
        Mem d_loc(cl.buf((size_t)M * L * 4, part[rank].data())), d_peer(cl.buf((size_t)M * L * 4, part[1 - rank].data()));
        Mem d_o(cl.buf((size_t)M * L * 2));
        Kern kk(k_sum);
        kk.args(d_loc, d_peer, d_norm, d_o, L, 1e-5f);
        kk.k = nullptr;
        cl.run(k_sum, (size_t)M, 1, 256);
        out[(size_t)rank].resize((size_t)M * L);
        cl.read(d_o.m, out[(size_t)rank].data(), out[(size_t)rank].size() * 2);
    }
    clReleaseKernel(k_red);
    clReleaseKernel(k_sum);
    return out;
}

// Both ranks see the same routing (ids, weights); each holds only its own experts' y rows.
void test_tp2_reduce(Cl& cl, bool p2p, int TK, int L, int E, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    RankInputs in0 = rand_rank_inputs(rng, M, TK, L, E);
    RankInputs in1 = in0;
    in1.y = rand_vec(rng, in0.y.size(), 1.0f, true);
    for (size_t p = 0; p < in0.ids.size(); ++p) {  // garbage in the rows each rank does not own
        const int e = in0.ids[p];
        if (e < 0) continue;
        RankInputs& other = (e % 2 == 0) ? in1 : in0;
        for (int d = 0; d < L; ++d) other.y[p * (size_t)L + (size_t)d] = (uint16_t)(rng() & 0x7F7F);
    }
    const auto norm = rand_vec(rng, (size_t)L, 1.0f, false);
    auto run = p2p ? run_tp2_p2p_reduce : run_tp2_relay_reduce;
    const auto all = run(cl, in0, in1, norm, M, TK, L);
    const char* what = p2p ? "nc_tp2_moe_reduce_ar_rmsnorm" : "latent reduce (ep) + ep2 latent sum";
    expect_same((std::string(what) + " rank 0 == rank 1").c_str(), all[0].data(), all[1].data(), all[0].size() * 2, M);
    for (int t = 0; t < M; ++t) {
        RankInputs a1, b1;
        a1.y.assign(in0.y.begin() + (long)t * TK * L, in0.y.begin() + (long)(t + 1) * TK * L);
        b1.y.assign(in1.y.begin() + (long)t * TK * L, in1.y.begin() + (long)(t + 1) * TK * L);
        a1.w.assign(in0.w.begin() + (long)t * TK, in0.w.begin() + (long)(t + 1) * TK);
        b1.w = a1.w;
        a1.ids.assign(in0.ids.begin() + (long)t * TK, in0.ids.begin() + (long)(t + 1) * TK);
        b1.ids = a1.ids;
        const auto one = run(cl, a1, b1, norm, 1, TK, L);
        expect_same((std::string(what) + " row").c_str(), one[0].data(), all[0].data() + (size_t)t * L, (size_t)L * 2, t);
        expect_same((std::string(what) + " row, rank 1").c_str(), one[1].data(), all[1].data() + (size_t)t * L, (size_t)L * 2, t);
    }
    if (!g_quiet) std::printf("  %s TK=%d L=%d M=%d: rows == alone, rank 0 == rank 1\n", what, TK, L, M);
}

// A request alone on resident experts reduces in the fused kernel, a slot row in nc_tp2_moe_reduce_ar_rmsnorm. A
// different summation order moves the norm of few rows, so this needs many of them.
void test_tp2_same_order(Cl& cl, int TK, int L, int E, int cases, uint32_t seed) {
    const int M = 16;
    for (int c = 0; c < cases; ++c) {
        std::mt19937 rng(seed + (uint32_t)c);
        RankInputs in0 = rand_rank_inputs(rng, M, TK, L, E);
        RankInputs in1 = in0;
        in1.y = rand_vec(rng, in0.y.size(), 1.0f, true);
        const auto norm = rand_vec(rng, (size_t)L, 1.0f, false);
        const auto one = run_tp2_p2p_reduce(cl, in0, in1, norm, M, TK, L);
        const auto fused = run_tp2_mix_reduce(cl, in0, in1, norm, M, TK, L);
        for (size_t r = 0; r < 2; ++r) {
            expect_same("nc_tp2_moe_reduce_ar_rmsnorm == nc_tp2_ar_mix_moe_wide_read_bf16", one[r].data(), fused[r].data(),
                        one[r].size() * 2, c);
        }
    }
    if (!g_quiet) std::printf("  separate and fused P2P expert sums: same bytes in %d rows\n", cases * M);
}

// --- host relay through the fused kernels' two phases == P2P (XE_TP_NO_P2P=1 gives the P2P bits) ------------------
// launch(rank, bufs_tab, flags_tab, sync, rank_mode, svm_ptrs) runs one launch and returns the output bytes the
// comparison covers. Phase 2 runs on the buffers phase 1 of the same rank left behind, as in the engine; every other
// launch starts from fresh inputs (see phase_state).
using FusedLaunch = std::function<std::vector<uint8_t>(int, const Mem&, const Mem&, const Mem&, int, const std::vector<void*>&)>;

// The device buffers of one launch: `make()` builds them, except for phase 2, which keeps those of the rank's phase 1.
template <class State, class Make>
State& phase_state(std::array<std::unique_ptr<State>, 2>& st, int rank, int rank_mode, Make&& make) {
    auto& s = st[(size_t)rank];
    if ((rank_mode >> 8) != 2 || !s) s = make();
    return *s;
}

struct FusedRun {
    std::array<std::vector<uint8_t>, 2> p2p, relay;
};

FusedRun run_fused_both(Cl& cl, size_t slot_bytes, const FusedLaunch& launch) {
    FusedRun res;
    std::vector<uint32_t> zero_sync(32, 0);
    {   // P2P: rank 1 delivers its contribution, rank 0 reads it, rank 1 runs again to read rank 0's
        SvmBuf recv0(cl, 2 * slot_bytes), recv1(cl, 2 * slot_bytes), flags0(cl, 64), flags1(cl, 64);
        const uint64_t bufs[2] = {(uint64_t)(uintptr_t)recv0.p, (uint64_t)(uintptr_t)recv1.p};
        const uint64_t flgs[2] = {(uint64_t)(uintptr_t)flags0.p, (uint64_t)(uintptr_t)flags1.p};
        Mem d_bufs(cl.buf(16, bufs)), d_flags(cl.buf(16, flgs));
        const std::vector<void*> svm = {recv0.p, recv1.p, flags0.p, flags1.p};
        const uint32_t up = 1;
        flags0.put(&up, 4, 4);
        flags1.put(&up, 4, 0);
        for (int rank : {1, 0, 1}) {
            Mem d_sync(cl.buf(zero_sync.size() * 4, zero_sync.data()));
            res.p2p[(size_t)rank] = launch(rank, d_bufs, d_flags, d_sync, rank, svm);
        }
    }
    {   // host relay: phase 1 on both ranks, swap the slot-1 contributions, phase 2 on both ranks. As in the engine
        // (tp2_fused), the outbox is the second half of the rank's own receive slot.
        SvmBuf recv0(cl, 2 * slot_bytes), recv1(cl, 2 * slot_bytes), flags(cl, 64);
        const size_t half = slot_bytes / 2;
        const uint64_t tab0[2] = {(uint64_t)(uintptr_t)recv0.p, (uint64_t)(uintptr_t)recv0.p + half};  // [rank] in, [peer] out
        const uint64_t tab1[2] = {(uint64_t)(uintptr_t)recv1.p + half, (uint64_t)(uintptr_t)recv1.p};
        const uint64_t flgs[2] = {(uint64_t)(uintptr_t)flags.p, (uint64_t)(uintptr_t)flags.p};
        Mem d_tab0(cl.buf(16, tab0)), d_tab1(cl.buf(16, tab1)), d_flags(cl.buf(16, flgs));
        const std::vector<void*> svm = {recv0.p, recv1.p, flags.p};
        for (int rank : {0, 1}) {
            Mem d_sync(cl.buf(zero_sync.size() * 4, zero_sync.data()));
            (void)launch(rank, rank ? d_tab1 : d_tab0, d_flags, d_sync, rank | (1 << 8), svm);
        }
        std::vector<uint8_t> tmp(half);
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, tmp.data(), static_cast<uint8_t*>(recv1.p) + slot_bytes + half, half, 0, nullptr, nullptr));
        recv0.put(tmp.data(), half, slot_bytes);
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, tmp.data(), static_cast<uint8_t*>(recv0.p) + slot_bytes + half, half, 0, nullptr, nullptr));
        recv1.put(tmp.data(), half, slot_bytes);
        for (int rank : {0, 1}) {
            Mem d_sync(cl.buf(zero_sync.size() * 4, zero_sync.data()));
            res.relay[(size_t)rank] = launch(rank, rank ? d_tab1 : d_tab0, d_flags, d_sync, rank | (2 << 8), svm);
        }
    }
    return res;
}

void expect_fused(const char* what, const FusedRun& r, int M) {
    expect_same((std::string(what) + " relay == P2P, rank 0").c_str(), r.p2p[0].data(), r.relay[0].data(), r.p2p[0].size(), M);
    expect_same((std::string(what) + " relay == P2P, rank 1").c_str(), r.p2p[1].data(), r.relay[1].data(), r.p2p[1].size(), M);
    expect_same((std::string(what) + " rank 0 == rank 1").c_str(), r.p2p[0].data(), r.p2p[1].data(), r.p2p[0].size(), M);
}

void test_relay_moe_reduce(Cl& cl, int TK, int L, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    RankInputs in0 = rand_rank_inputs(rng, M, TK, L, 512);
    RankInputs in1 = in0;
    in1.y = rand_vec(rng, in0.y.size(), 1.0f, true);
    const auto norm = rand_vec(rng, (size_t)L, 1.0f, false);
    const int slot_stride = 2 * 32 * 1536;  // floats; a contribution fills at most half a slot
    cl_kernel k = cl.kernel("nc_tp2_moe_reduce_ar_rmsnorm");
    const RankInputs* in[2] = {&in0, &in1};
    struct State { Mem y, w, ids, norm, out; };
    std::array<std::unique_ptr<State>, 2> states;
    auto launch = [&](int rank, const Mem& bufs, const Mem& flags, const Mem& sync, int rank_mode, const std::vector<void*>& svm) {
        const RankInputs& r = *in[rank];
        State& s = phase_state(states, rank, rank_mode, [&] {
            return std::unique_ptr<State>(new State{Mem(cl.buf(r.y.size() * 2, r.y.data())), Mem(cl.buf(r.w.size() * 4, r.w.data())),
                                                    Mem(cl.buf(r.ids.size() * 4, r.ids.data())), Mem(cl.buf(norm.size() * 2, norm.data())),
                                                    Mem(cl.buf((size_t)M * L * 2))});
        });
        Kern kk(k);
        kk.args(s.y, s.w, s.ids, s.norm, s.out, TabArg{bufs.m}, TabArg{flags.m}, sync, rank_mode, TK, L, slot_stride, 1e-5f);
        kk.svm_ptrs(svm);
        kk.k = nullptr;
        cl.run(k, (size_t)M, 1, 256);
        std::vector<uint8_t> o((size_t)M * L * 2);
        cl.read(s.out.m, o.data(), o.size());
        return o;
    };
    expect_fused("nc_tp2_moe_reduce_ar_rmsnorm", run_fused_both(cl, (size_t)slot_stride * 4, launch), M);
    clReleaseKernel(k);
    if (!g_quiet) std::printf("  nc_tp2_moe_reduce_ar_rmsnorm M=%d: host relay (phases 1+2) == P2P, rank 0 == rank 1\n", M);
}

// read2 = 0: nc_tp2_ar_wide_write_read_rmsnorm_bf16, 1: nc_tp2_ar_wide_write_read2_rmsnorm_bf16.
void test_relay_wide(Cl& cl, int read2, int D, int M, int has_extra, uint32_t seed) {
    std::mt19937 rng(seed);
    const auto streams = rand_vec(rng, (size_t)M * 3 * D, 1.0f, false);
    std::vector<uint16_t> upd[2], ext[2];
    for (int r = 0; r < 2; ++r) {
        upd[r] = rand_vec(rng, (size_t)M * D, 0.5f, true);
        ext[r] = rand_vec(rng, (size_t)M * D, 0.5f, true);
    }
    const auto logits3 = rand_vec(rng, 12, 1.0f, false);  // write, ret, read0, read1
    const auto norm0 = rand_vec(rng, (size_t)D, 1.0f, false), norm1 = rand_vec(rng, (size_t)D, 1.0f, false);
    const int slot_stride = 2 * 32 * 3072;  // ushorts; a contribution fills at most half a slot
    struct State { Mem s, u, e, wl, rl, r0, r1, n0, n1, o0, o1; };
    std::array<std::unique_ptr<State>, 2> states;
    const char* name = read2 ? "nc_tp2_ar_wide_write_read2_rmsnorm_bf16" : "nc_tp2_ar_wide_write_read_rmsnorm_bf16";
    cl_kernel k = cl.kernel(name);
    auto launch = [&](int rank, const Mem& bufs, const Mem& flags, const Mem& sync, int rank_mode, const std::vector<void*>& svm) {
        State& st = phase_state(states, rank, rank_mode, [&] {
            return std::unique_ptr<State>(new State{
                Mem(cl.buf(streams.size() * 2, streams.data())), Mem(cl.buf(upd[rank].size() * 2, upd[rank].data())),
                Mem(cl.buf(ext[rank].size() * 2, ext[rank].data())), Mem(cl.buf(6, logits3.data())),
                Mem(cl.buf(6, logits3.data() + 3)), Mem(cl.buf(6, logits3.data() + 6)), Mem(cl.buf(6, logits3.data() + 9)),
                Mem(cl.buf(norm0.size() * 2, norm0.data())), Mem(cl.buf(norm1.size() * 2, norm1.data())),
                Mem(cl.buf((size_t)M * D * 2)), Mem(cl.buf((size_t)M * D * 2))});
        });
        Kern kk(k);
        if (read2) {
            kk.args(st.s, st.u, st.e, st.wl, st.rl, st.r0, st.n0, st.o0, st.r1, st.n1, st.o1, TabArg{bufs.m}, TabArg{flags.m}, sync,
                    rank_mode, D, slot_stride, 0.1f, 1e-5f, has_extra);
        } else {
            kk.args(st.s, st.u, st.e, st.wl, st.rl, st.r0, st.n0, st.o0, TabArg{bufs.m}, TabArg{flags.m}, sync,
                    rank_mode, D, slot_stride, 0.1f, 1e-5f, has_extra);
        }
        kk.svm_ptrs(svm);
        kk.k = nullptr;
        cl.run(k, (size_t)M, 1, 256);
        std::vector<uint8_t> o(((size_t)M * 3 * D + (size_t)M * D * (read2 ? 2 : 1)) * 2);
        cl.read(st.s.m, o.data(), (size_t)M * 3 * D * 2);
        cl.read(st.o0.m, o.data() + (size_t)M * 3 * D * 2, (size_t)M * D * 2);
        if (read2) cl.read(st.o1.m, o.data() + (size_t)M * 4 * D * 2, (size_t)M * D * 2);
        return o;
    };
    expect_fused(name, run_fused_both(cl, (size_t)slot_stride * 2, launch), M);
    clReleaseKernel(k);
    if (!g_quiet) std::printf("  %s M=%d extra=%d: host relay (phases 1+2) == P2P, rank 0 == rank 1\n", name, M, has_extra);
}

// The single-barrier block: mixer output [M, D] and routed latent [M, L] in one exchange.
void test_relay_mix_moe(Cl& cl, int TK, int L, int D, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    RankInputs in0 = rand_rank_inputs(rng, M, TK, L, 512);
    RankInputs in1 = in0;
    in1.y = rand_vec(rng, in0.y.size(), 1.0f, true);
    const RankInputs* in[2] = {&in0, &in1};
    const auto streams = rand_vec(rng, (size_t)M * 3 * D, 1.0f, false);
    const std::vector<uint16_t> mix[2] = {rand_vec(rng, (size_t)M * D, 0.5f, true), rand_vec(rng, (size_t)M * D, 0.5f, true)};
    const auto logits3 = rand_vec(rng, 9, 1.0f, false);  // write, ret, read
    const auto norm = rand_vec(rng, (size_t)D, 1.0f, false), lat_norm = rand_vec(rng, (size_t)L, 1.0f, false);
    const int lat_off = (int)(((size_t)M * D * 2 + 63) & ~(size_t)63);
    const int slot_bytes = 2 * 32 * (3072 * 2 + 1536 * 4);
    cl_kernel k = cl.kernel("nc_tp2_ar_mix_moe_wide_read_bf16");
    struct State { Mem s, mix, wl, rl, rd, n, x, y, w, ids, ln, lat; };
    std::array<std::unique_ptr<State>, 2> states;
    auto launch = [&](int rank, const Mem& bufs, const Mem& flags, const Mem& sync, int rank_mode, const std::vector<void*>& svm) {
        const RankInputs& r = *in[rank];
        State& st = phase_state(states, rank, rank_mode, [&] {
            return std::unique_ptr<State>(new State{
                Mem(cl.buf(streams.size() * 2, streams.data())), Mem(cl.buf(mix[rank].size() * 2, mix[rank].data())),
                Mem(cl.buf(6, logits3.data())), Mem(cl.buf(6, logits3.data() + 3)), Mem(cl.buf(6, logits3.data() + 6)),
                Mem(cl.buf(norm.size() * 2, norm.data())), Mem(cl.buf((size_t)M * D * 2)),
                Mem(cl.buf(r.y.size() * 2, r.y.data())), Mem(cl.buf(r.w.size() * 4, r.w.data())),
                Mem(cl.buf(r.ids.size() * 4, r.ids.data())), Mem(cl.buf(lat_norm.size() * 2, lat_norm.data())),
                Mem(cl.buf((size_t)M * L * 2))});
        });
        Kern kk(k);
        kk.args(st.s, st.mix, st.wl, st.rl, st.rd, st.n, st.x, st.y, st.w, st.ids, st.ln, st.lat, TabArg{bufs.m},
                TabArg{flags.m}, sync, rank_mode, M, D, L, TK, slot_bytes, lat_off, 0.1f, 1e-5f);
        kk.svm_ptrs(svm);
        kk.k = nullptr;
        cl.run(k, (size_t)M, 1, 256);
        const size_t nb_s = (size_t)M * 3 * D * 2, nb_x = (size_t)M * D * 2, nb_l = (size_t)M * L * 2;
        std::vector<uint8_t> o(nb_s + nb_x + nb_l);
        cl.read(st.s.m, o.data(), nb_s);
        cl.read(st.x.m, o.data() + nb_s, nb_x);
        cl.read(st.lat.m, o.data() + nb_s + nb_x, nb_l);
        return o;
    };
    expect_fused("nc_tp2_ar_mix_moe_wide_read_bf16", run_fused_both(cl, (size_t)slot_bytes, launch), M);
    clReleaseKernel(k);
    if (!g_quiet) std::printf("  nc_tp2_ar_mix_moe_wide_read_bf16 M=%d: host relay (phases 1+2) == P2P, rank 0 == rank 1\n", M);
}

std::string kernels_dir(int argc, char** argv) {
    std::string d = (argc > 1) ? argv[1] : "kernels";
    if (!std::filesystem::exists(d + "/qwen4_exl3.cl")) {
        d = (std::filesystem::path(__FILE__).parent_path().parent_path() / "kernels").string();
    }
    return d;
}

// The perturbed source must make some comparison fail.
void negative_control(Cl& cl, const char* name, const std::string& mutated, const std::function<void()>& run) {
    cl.build(mutated);
    const int base = g_fail;
    g_quiet = true;
    run();
    g_quiet = false;
    const int caught = g_fail - base;
    g_fail = base;
    if (caught > 0) std::printf("  negative control '%s': caught (%d mismatching comparisons)\n", name, caught);
    else { std::printf("  [FAIL] negative control '%s' was NOT detected\n", name); ++g_fail; }
}

std::string mutate_once(const std::string& src, const std::string& after, const std::string& a, const std::string& b) {
    const size_t from = src.find(after);
    if (from == std::string::npos) throw std::runtime_error("negative control: anchor not found: " + after);
    const size_t at = src.find(a, from);
    if (at == std::string::npos) throw std::runtime_error("negative control: text not found: " + a);
    return src.substr(0, at) + b + src.substr(at + a.size());
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string kdir = kernels_dir(argc, argv);
    if (!restrict_to_cpu_icd()) return skip_or_fail("no Intel CPU OpenCL runtime (libintelocl) registered");
    try {
        const std::string exl3_src = exl3_source_for_device(read_file(kdir + "/qwen4_exl3.cl"));
        Cl cl;
        cl.opts = "-cl-std=CL3.0 -cl-mad-enable -DEXL3_DECODE128_ONLY -I " + kdir;  // qwen4_exl3_decode128 in kernels/build_all.sh
        if (!cl.init(exl3_src)) return skip_or_fail("no OpenCL CPU device");
        char name[256] = {};
        clGetDeviceInfo(cl.dev, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        std::printf("[nemochonk EXL3 --tp 2 row invariance / OpenCL %s%s] %s\n", ocl_test_on_gpu() ? "GPU" : "CPU",
                    ocl_test_on_gpu() ? ", native Xe builtins" : ", emulated Xe builtins", name);

        // Nano shapes: latent L = 768, expert hidden I = 4096 (smaller I for most seeds), top-k 10, dim 3072.
        const int L = 768, I = 4096, TK = 10;
        for (int bits2 : moe_bits()) {
            for (int M = 1; M <= 4; ++M) {
                test_moe_dec(cl, bits2, 512, L, 16, TK, M, 1, 1000u + (uint32_t)(bits2 * 10 + M));        // w1: N=I, K=L
                test_moe_dec(cl, bits2, L, 512, 16, TK, M, 2, 2000u + (uint32_t)(bits2 * 10 + M));        // w2: N=L, K=I
            }
        }
        test_moe_dec(cl, 4, I, L, 16, TK, 4, 2, 3001u);   // real w1 shape
        test_moe_dec(cl, 4, L, I, 16, TK, 4, 2, 3002u);   // real w2 shape
        // Few slots: the tokens share almost every expert, so most groups hold 3 or 4 tokens.
        for (int bits2 : moe_bits()) {
            for (int M = 2; M <= 4; ++M) {
                test_moe_dec(cl, bits2, 512, L, 6, TK, M, 1, 3100u + (uint32_t)(bits2 * 10 + M));
                test_moe_dec(cl, bits2, L, 512, 6, TK, M, 2, 3200u + (uint32_t)(bits2 * 10 + M));
            }
        }
        test_moe_dec(cl, 12, L, I, 8, TK, 4, 1, 3003u);
        for (int M = 1; M <= 4; ++M) test_moe_rot(cl, L, 16, TK, M, 4000u + (uint32_t)M);
        for (int bits2 : head_bits()) test_head(cl, bits2, 512, 3072, 16, 5000u + (uint32_t)bits2);

        // In-test negative controls: a perturbed multi-row path must be caught.
        negative_control(cl, "MoE decode 3..4-token DPAS accumulator x(1+1e-7)", mutate_once(exl3_src, "#define EXL3_MOE_GRP4_STEP(",
            "acc4 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc4);",
            "acc4 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc4 * 1.0000001f);"),
            [&] { for (uint32_t sd = 0; sd < 4; ++sd) test_moe_dec(cl, 4, 512, L, 8, TK, 4, 1, 6000u + sd); });
        negative_control(cl, "MoE decode multi-token rows stored to a neighbour pair", mutate_once(exl3_src,
            "#define EXL3_DEC_EPI_SLICE_MOE_GRP(",
            "(OUT_BASE)[(long)slm_pairs[(ROW_BASE) + _r] * N + col]",
            "(OUT_BASE)[(long)slm_pairs[(ROW_BASE) + ((_r + 1) % (N_ROWS_SLICE))] * N + col]"),
            [&] { test_moe_dec(cl, 4, 512, L, 8, TK, 2, 1, 6010u); });
        negative_control(cl, "lm_head multi-row DPAS accumulator x(1+1e-7)", mutate_once(exl3_src, "#define EXL3_DEC_MB_PAIR(",
            "acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc0);",
            "acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc0 * 1.0000001f);"),
            [&] { test_head(cl, 8, 512, 3072, 4, 6100u); });
        cl.build(exl3_src);

        // Cross-rank expert sums (nemochonk_ops.cl, nemochonk_ops_decode128 options).
        Cl cl_nc;
        const std::string nc_src = read_file(kdir + "/nemochonk_ops.cl");
        if (!cl_nc.init(nc_src)) return skip_or_fail("no OpenCL CPU device");
        cl_device_svm_capabilities caps = 0;
        CL_OK(clGetDeviceInfo(cl_nc.dev, CL_DEVICE_SVM_CAPABILITIES, sizeof(caps), &caps, nullptr));
        if (!(caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)) throw std::runtime_error("OpenCL device without SVM buffers");
        for (int M : {1, 2, 3, 4, 5, 8, 13, 16}) {
            test_tp2_reduce(cl_nc, true, TK, L, 512, M, 7000u + (uint32_t)M);
            test_tp2_reduce(cl_nc, false, TK, L, 512, M, 7100u + (uint32_t)M);
        }
        test_tp2_same_order(cl_nc, TK, L, 512, 50, 7300u);
        for (int M : {1, 2, 4, 5, 16, 31, 32}) {
            test_relay_moe_reduce(cl_nc, TK, L, M, 7300u + (uint32_t)M);
            test_relay_mix_moe(cl_nc, TK, L, 3072, M, 7700u + (uint32_t)M);
            for (int extra : {0, 1}) {
                test_relay_wide(cl_nc, 0, 3072, M, extra, 7400u + (uint32_t)(M * 2 + extra));
                test_relay_wide(cl_nc, 1, 3072, M, extra, 7500u + (uint32_t)(M * 2 + extra));
            }
        }
        negative_control(cl_nc, "host relay phase 2 reads the peer row of the next row",
            mutate_kernel(nc_src, "nc_tp2_ar_wide_write_read_rmsnorm_bf16",
                          "const ushort8 bv = as_ushort8(recv_v[v]);",
                          "const ushort8 bv = as_ushort8(recv_v[v + ((xmode == 2) ? n_vec : 0)]);"),
            [&] { test_relay_wide(cl_nc, 0, 3072, 4, 1, 7600u); });
        negative_control(cl_nc, "P2P expert sum: local partial x(1+1e-7) when M > 1",
            mutate_kernel(nc_src, "nc_tp2_moe_reduce_ar_rmsnorm", "loc_slm[d] = acc;",
                          "loc_slm[d] = acc * ((get_num_groups(0) > 1) ? 1.0000001f : 1.0f);"),
            [&] { test_tp2_reduce(cl_nc, true, TK, L, 512, 4, 7200u); });
        negative_control(cl_nc, "P2P expert sum: one latent element per work-item, not four",
            mutate_kernel(nc_src, "nc_tp2_moe_reduce_ar_rmsnorm", "if ((L & 3) == 0) {", "if ((L & 3) == 4) {"),
            [&] { test_tp2_same_order(cl_nc, TK, L, 512, 50, 7300u); });
        cl_nc.build(nc_src);
    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("[FAIL] %d mismatching comparisons\n", g_fail);
        return 1;
    }
    std::printf("[PASS] NemoChonk EXL3 --tp 2 shared-step kernels are row-invariant for M = 1..4%s\n",
                ocl_test_on_gpu() ? "" : " (DPAS emulated; XE_OCL_TEST_DEVICE=gpu checks the hardware)");
    return 0;
}
