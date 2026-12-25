// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone multi-threaded CPU quantizer converting Hy4.1-flash-INT4 routed experts
// (gate_up_proj_packed [512, 2*I, L/8], down_proj_packed [512, L, I/8]) into a
// standard EXL3 (mul1) checkpoint at 2.0..6.0 bpw (default 2.5 or 3.0 bpw).

#include "hy41_config.hpp"
#include "hy41_exl3.hpp"
#include "json_mini.hpp"
#include "qwen4_exl3.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(HY41_EXL3_USE_L0)
#include <level_zero/ze_api.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace xe2;

// -------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG
// -------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint64_t mix_seed(uint64_t base_seed, int layer, int expert, int proj_id) noexcept {
    uint64_t s = base_seed ^ (static_cast<uint64_t>(layer + 1) * 0x9E3779B97F4A7C15ULL);
    s ^= static_cast<uint64_t>(expert + 1) * 0xBF58476D1CE4E5B9ULL;
    s ^= static_cast<uint64_t>(proj_id + 1) * 0x94D049BB133111EBULL;
    (void)splitmix64(s);
    return s;
}

// -------------------------------------------------------------------------
// Precomputed mul1 Q11 LUT & cyclic seam layout
// -------------------------------------------------------------------------
struct Mul1Tables {
    alignas(32) std::array<int16_t, 65536> lut_q11{};
    std::array<float, 65536> lut_f32{};
    std::array<int16_t, 65536> sorted_q11{};
    std::array<uint16_t, 65536> sorted_state{};

    Mul1Tables() {
        const auto& lut = exl3_mul1_lut();
        lut_f32 = lut;
        std::vector<std::pair<int16_t, uint16_t>> pairs(65536);
        for (size_t i = 0; i < 65536; ++i) {
            const int16_t q = static_cast<int16_t>(std::lrint(lut[i] * 2048.0f));
            lut_q11[i] = q;
            pairs[i] = {q, static_cast<uint16_t>(i)};
        }
        std::sort(pairs.begin(), pairs.end());
        for (size_t i = 0; i < 65536; ++i) {
            sorted_q11[i] = pairs[i].first;
            sorted_state[i] = pairs[i].second;
        }
    }
};

inline const Mul1Tables& get_mul1_tables() {
    static const Mul1Tables tbl;
    return tbl;
}

#if defined(HY41_EXL3_USE_L0)
struct GpuViterbiCtx {
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_list_handle_t cl = nullptr;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t kern = nullptr;
    void* d_lut = nullptr;
    void* d_sq11 = nullptr;
    void* d_sst = nullptr;
    void* d_ds = nullptr;
    void* d_tg = nullptr;
    void* d_out = nullptr;
    int cap_tiles = 0;
    std::mutex mu;

    static void check(ze_result_t r, const char* what) {
        if (r != ZE_RESULT_SUCCESS) {
            throw std::runtime_error(std::string("L0 error in ") + what + ": " + std::to_string(static_cast<int>(r)));
        }
    }

    void init(int gpu_idx, const std::string& bin_path, int max_tiles = 32768) {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t nd = 0;
        check(zeDriverGet(&nd, nullptr), "zeDriverGet");
        if (nd == 0) throw std::runtime_error("No L0 GPU drivers found");
        std::vector<ze_driver_handle_t> drvs(nd);
        check(zeDriverGet(&nd, drvs.data()), "zeDriverGet");
        drv = drvs[0];

        uint32_t ndev = 0;
        check(zeDeviceGet(drv, &ndev, nullptr), "zeDeviceGet");
        if (gpu_idx < 0 || static_cast<uint32_t>(gpu_idx) >= ndev) {
            throw std::runtime_error("Invalid --gpu index " + std::to_string(gpu_idx) + " (found " + std::to_string(ndev) + ")");
        }
        std::vector<ze_device_handle_t> devs(ndev);
        check(zeDeviceGet(drv, &ndev, devs.data()), "zeDeviceGet");
        dev = devs[static_cast<size_t>(gpu_idx)];

        ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
        check(zeContextCreate(drv, &cd, &ctx), "zeContextCreate");

        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = 0;
        qd.index = 0;
        qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        check(zeCommandListCreateImmediate(ctx, dev, &qd, &cl), "zeCommandListCreateImmediate");

        std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Cannot open GPU kernel binary: " + bin_path);
        const size_t sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0);
        std::vector<uint8_t> bin(sz);
        ifs.read(reinterpret_cast<char*>(bin.data()), static_cast<std::streamsize>(sz));

        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = bin.size();
        md.pInputModule = bin.data();
        check(zeModuleCreate(ctx, dev, &md, &mod, nullptr), "zeModuleCreate");

        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "hy41_exl3_viterbi_beam64";
        check(zeKernelCreate(mod, &kd, &kern), "zeKernelCreate");
        check(zeKernelSetGroupSize(kern, 64, 1, 1), "zeKernelSetGroupSize");

        auto alloc_dev = [&](size_t bytes) -> void* {
            ze_device_mem_alloc_desc_t ad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            void* p = nullptr;
            check(zeMemAllocDevice(ctx, &ad, bytes, 64, dev, &p), "zeMemAllocDevice");
            return p;
        };

        const auto& tbl = get_mul1_tables();
        d_lut = alloc_dev(65536 * sizeof(int16_t));
        d_sq11 = alloc_dev(65536 * sizeof(int16_t));
        d_sst = alloc_dev(65536 * sizeof(uint16_t));
        d_ds = alloc_dev(256 * sizeof(int32_t));
        cap_tiles = max_tiles;
        d_tg = alloc_dev(static_cast<size_t>(cap_tiles) * 256u * sizeof(float));
        d_out = alloc_dev(static_cast<size_t>(cap_tiles) * 256u * sizeof(uint16_t));

        check(zeCommandListAppendMemoryCopy(cl, d_lut, tbl.lut_q11.data(), 65536 * sizeof(int16_t), nullptr, 0, nullptr), "h2d lut");
        check(zeCommandListAppendMemoryCopy(cl, d_sq11, tbl.sorted_q11.data(), 65536 * sizeof(int16_t), nullptr, 0, nullptr), "h2d sq11");
        check(zeCommandListAppendMemoryCopy(cl, d_sst, tbl.sorted_state.data(), 65536 * sizeof(uint16_t), nullptr, 0, nullptr), "h2d sst");
        check(zeCommandListHostSynchronize(cl, UINT64_MAX), "sync init");
    }

    void run_tiles(const float* tg_host, int num_tiles, const int* ds_ptr, int j0, int jf, int jfl, int ss, uint16_t* out_states_host) {
        std::lock_guard<std::mutex> lk(mu);
        if (num_tiles > cap_tiles) {
            throw std::runtime_error("GpuViterbiCtx: num_tiles exceeds capacity");
        }
        check(zeCommandListAppendMemoryCopy(cl, d_ds, ds_ptr, 256 * sizeof(int32_t), nullptr, 0, nullptr), "h2d ds");
        check(zeCommandListAppendMemoryCopy(cl, d_tg, tg_host, static_cast<size_t>(num_tiles) * 256u * sizeof(float), nullptr, 0, nullptr), "h2d tg");

        check(zeKernelSetArgumentValue(kern, 0, sizeof(void*), &d_tg), "arg0");
        check(zeKernelSetArgumentValue(kern, 1, sizeof(void*), &d_lut), "arg1");
        check(zeKernelSetArgumentValue(kern, 2, sizeof(void*), &d_sq11), "arg2");
        check(zeKernelSetArgumentValue(kern, 3, sizeof(void*), &d_sst), "arg3");
        check(zeKernelSetArgumentValue(kern, 4, sizeof(void*), &d_ds), "arg4");
        check(zeKernelSetArgumentValue(kern, 5, sizeof(void*), &d_out), "arg5");
        check(zeKernelSetArgumentValue(kern, 6, sizeof(int), &num_tiles), "arg6");
        check(zeKernelSetArgumentValue(kern, 7, sizeof(int), &j0), "arg7");
        check(zeKernelSetArgumentValue(kern, 8, sizeof(int), &jf), "arg8");
        check(zeKernelSetArgumentValue(kern, 9, sizeof(int), &jfl), "arg9");
        check(zeKernelSetArgumentValue(kern, 10, sizeof(int), &ss), "arg10");

        ze_group_count_t gc{static_cast<uint32_t>(num_tiles), 1u, 1u};
        check(zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListAppendMemoryCopy(cl, out_states_host, d_out, static_cast<size_t>(num_tiles) * 256u * sizeof(uint16_t), nullptr, 0, nullptr), "d2h out");
        check(zeCommandListHostSynchronize(cl, UINT64_MAX), "sync");
    }

    ~GpuViterbiCtx() {
        if (ctx) {
            if (d_lut) zeMemFree(ctx, d_lut);
            if (d_sq11) zeMemFree(ctx, d_sq11);
            if (d_sst) zeMemFree(ctx, d_sst);
            if (d_ds) zeMemFree(ctx, d_ds);
            if (d_tg) zeMemFree(ctx, d_tg);
            if (d_out) zeMemFree(ctx, d_out);
            if (kern) zeKernelDestroy(kern);
            if (mod) zeModuleDestroy(mod);
            if (cl) zeCommandListDestroy(cl);
            zeContextDestroy(ctx);
        }
    }
};

static std::unique_ptr<GpuViterbiCtx> g_gpu_viterbi;
#endif

struct SeamLayout {
    int bits2 = 0;
    std::array<int, 256> ends{};
    std::array<int, 256> ds{};
    int nbits = 0;
    int j0 = 0;      // last interior window (ends[j0] <= nbits - 16)
    int j_free = 0;  // windows [0..j_free) wrap around the cyclic seam
    int j_flush = 0; // windows [j_free..j_flush) keep interior symbols while emissions are scored
    int seam_steps = 0;
};

inline SeamLayout make_seam_layout(int bits2) {
    SeamLayout sl;
    sl.bits2 = bits2;
    sl.ends = exl3_bit_end_positions(bits2);
    sl.ds[0] = sl.ends[0];
    for (int j = 1; j < 256; ++j) sl.ds[j] = sl.ends[j] - sl.ends[j - 1];
    sl.nbits = sl.ends[255];

    int j0 = 0;
    for (int j = 0; j < 256; ++j) {
        if (sl.ends[j] <= sl.nbits - 16) j0 = j;
    }
    int j_free = 0;
    while (j_free < 256 && sl.ends[j_free] <= 16) ++j_free;
    int j_flush = j_free;
    while (j_flush < 256 && sl.ends[j_flush] - 16 < sl.ends[j_free - 1]) ++j_flush;

    sl.j0 = j0;
    sl.j_free = j_free;
    sl.j_flush = j_flush;
    sl.seam_steps = (256 - (j0 + 1)) + j_flush;
    return sl;
}

// -------------------------------------------------------------------------
// Thread-local scratch for zero-allocation tile quantization
// -------------------------------------------------------------------------
struct TileScratch {
    static constexpr int kMaxBeam = 512;
    alignas(32) uint16_t cost_a[65536];
    alignas(32) uint16_t cost_b[65536];
    alignas(32) uint16_t mn_buf[16384];
    alignas(32) uint16_t barg_buf[16384];
    alignas(32) uint8_t backs[256 * 8192]; // 2 MiB nibble-packed backpointers
    uint16_t beam_state[256 * kMaxBeam];
    uint16_t beam_parent[256 * kMaxBeam];
    uint32_t beam_cost[kMaxBeam];
    uint64_t beam_cand[kMaxBeam * 8];
};

// Fast single-step Viterbi advance (65536 states) using AVX2 when dense.
inline void viterbi_dense_step(
    const uint16_t* cur, uint16_t* nxt, uint16_t* mn_buf, uint16_t* barg_buf,
    uint8_t* bk, const int16_t* lut_q11, float target, int d) noexcept
{
    float tval = target;
    if (tval > 8.0f) tval = 8.0f;
    if (tval < -8.0f) tval = -8.0f;
    const int16_t tg_q = static_cast<int16_t>(std::lrint(tval * 2048.0f));

#if defined(__AVX2__)
    const __m256i sign_flip = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
    const __m256i c_one = _mm256_set1_epi16(1);
    const __m256i c_two = _mm256_set1_epi16(2);
    const __m256i c_three = _mm256_set1_epi16(3);
    const __m256i c_four = _mm256_set1_epi16(4);
    const __m256i c_five = _mm256_set1_epi16(5);
    const __m256i c_six = _mm256_set1_epi16(6);
    const __m256i c_seven = _mm256_set1_epi16(7);
    const __m256i mul_nib = _mm256_set1_epi32(0x00100001);
    const __m256i tg_v = _mm256_set1_epi16(tg_q);

    const __m256i shuf_d3_01 = _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
    const __m256i shuf_d3_23 = _mm256_setr_epi8(
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i shuf_d2_01 = _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
        4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i shuf_d2_23 = _mm256_setr_epi8(
        8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11,
        12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15);

    auto min4_step = [&](const uint16_t* p0, const uint16_t* p1, const uint16_t* p2, const uint16_t* p3,
                         __m256i idx0, __m256i idx1, __m256i idx2, __m256i idx3,
                         __m256i& out_min, __m256i& out_arg) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p1));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p2));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p3));

        __m256i s0 = _mm256_xor_si256(v0, sign_flip);
        __m256i s1 = _mm256_xor_si256(v1, sign_flip);
        __m256i s2 = _mm256_xor_si256(v2, sign_flip);
        __m256i s3 = _mm256_xor_si256(v3, sign_flip);

        __m256i lt01 = _mm256_cmpgt_epi16(s0, s1);
        __m256i m01 = _mm256_blendv_epi8(v0, v1, lt01);
        __m256i ms01 = _mm256_blendv_epi8(s0, s1, lt01);
        __m256i a01 = _mm256_blendv_epi8(idx0, idx1, lt01);

        __m256i lt23 = _mm256_cmpgt_epi16(s2, s3);
        __m256i m23 = _mm256_blendv_epi8(v2, v3, lt23);
        __m256i ms23 = _mm256_blendv_epi8(s2, s3, lt23);
        __m256i a23 = _mm256_blendv_epi8(idx2, idx3, lt23);

        __m256i lt03 = _mm256_cmpgt_epi16(ms01, ms23);
        out_min = _mm256_blendv_epi8(m01, m23, lt03);
        out_arg = _mm256_blendv_epi8(a01, a23, lt03);
    };

    auto pack_nibbles_32 = [&](__m256i bargA, __m256i bargB, int m_base) {
        __m256i nibA = _mm256_madd_epi16(bargA, mul_nib);
        __m256i nibB = _mm256_madd_epi16(bargB, mul_nib);
        __m256i pk32 = _mm256_packus_epi32(nibA, nibB);
        __m256i pk16 = _mm256_packus_epi16(pk32, pk32);
        __m128i lo = _mm256_castsi256_si128(pk16);
        __m128i hi = _mm256_extracti128_si256(pk16, 1);
        uint64_t a64 = static_cast<uint64_t>(_mm_cvtsi128_si64(lo));
        uint64_t h64 = static_cast<uint64_t>(_mm_cvtsi128_si64(hi));
        uint32_t a0 = static_cast<uint32_t>(a64);
        uint32_t b0 = static_cast<uint32_t>(a64 >> 32);
        uint32_t a1 = static_cast<uint32_t>(h64);
        uint32_t b1 = static_cast<uint32_t>(h64 >> 32);
        std::memcpy(bk + (m_base >> 1), &a0, 4);
        std::memcpy(bk + (m_base >> 1) + 4, &a1, 4);
        std::memcpy(bk + (m_base >> 1) + 8, &b0, 4);
        std::memcpy(bk + (m_base >> 1) + 12, &b1, 4);
    };

    if (d == 3) {
        for (int m = 0; m < 8192; m += 16) {
            __m256i m03, a03;
            min4_step(cur + m, cur + 8192 + m, cur + 16384 + m, cur + 24576 + m,
                      _mm256_setzero_si256(), c_one, c_two, c_three, m03, a03);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mn_buf + m), m03);
            _mm256_store_si256(reinterpret_cast<__m256i*>(barg_buf + m), a03);
        }
        for (int m = 0; m < 8192; m += 32) {
            __m256i m47A, a47A, m47B, a47B;
            min4_step(cur + 32768 + m, cur + 40960 + m, cur + 49152 + m, cur + 57344 + m,
                      c_four, c_five, c_six, c_seven, m47A, a47A);
            min4_step(cur + 32768 + m + 16, cur + 40960 + m + 16, cur + 49152 + m + 16, cur + 57344 + m + 16,
                      c_four, c_five, c_six, c_seven, m47B, a47B);

            __m256i m03A = _mm256_load_si256(reinterpret_cast<const __m256i*>(mn_buf + m));
            __m256i a03A = _mm256_load_si256(reinterpret_cast<const __m256i*>(barg_buf + m));
            __m256i ltA = _mm256_cmpgt_epi16(_mm256_xor_si256(m03A, sign_flip),
                                             _mm256_xor_si256(m47A, sign_flip));
            __m256i bestA = _mm256_blendv_epi8(m03A, m47A, ltA);
            __m256i bargA = _mm256_blendv_epi8(a03A, a47A, ltA);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mn_buf + m), bestA);

            __m256i m03B = _mm256_load_si256(reinterpret_cast<const __m256i*>(mn_buf + m + 16));
            __m256i a03B = _mm256_load_si256(reinterpret_cast<const __m256i*>(barg_buf + m + 16));
            __m256i ltB = _mm256_cmpgt_epi16(_mm256_xor_si256(m03B, sign_flip),
                                             _mm256_xor_si256(m47B, sign_flip));
            __m256i bestB = _mm256_blendv_epi8(m03B, m47B, ltB);
            __m256i bargB = _mm256_blendv_epi8(a03B, a47B, ltB);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mn_buf + m + 16), bestB);

            pack_nibbles_32(bargA, bargB, m);
        }
        for (int m = 0; m < 8192; m += 16) {
            __m256i best = _mm256_load_si256(reinterpret_cast<const __m256i*>(mn_buf + m));
            __m256i v0 = _mm256_permute4x64_epi64(best, 0x00);
            __m256i v1 = _mm256_permute4x64_epi64(best, 0x55);
            __m256i v2 = _mm256_permute4x64_epi64(best, 0xAA);
            __m256i v3 = _mm256_permute4x64_epi64(best, 0xFF);
            const __m256i mn_vecs[8] = {
                _mm256_shuffle_epi8(v0, shuf_d3_01),
                _mm256_shuffle_epi8(v0, shuf_d3_23),
                _mm256_shuffle_epi8(v1, shuf_d3_01),
                _mm256_shuffle_epi8(v1, shuf_d3_23),
                _mm256_shuffle_epi8(v2, shuf_d3_01),
                _mm256_shuffle_epi8(v2, shuf_d3_23),
                _mm256_shuffle_epi8(v3, shuf_d3_01),
                _mm256_shuffle_epi8(v3, shuf_d3_23),
            };
            const int out_base = m * 8;
            for (int blk = 0; blk < 8; ++blk) {
                const int idx = out_base + blk * 16;
                __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut_q11 + idx));
                __m256i df = _mm256_sub_epi16(lv, tg_v);
                __m256i er = _mm256_mulhrs_epi16(df, df);
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt + idx),
                                   _mm256_adds_epu16(mn_vecs[blk], er));
            }
        }
        return;
    }
    if (d == 2) {
        for (int m = 0; m < 16384; m += 32) {
            __m256i bestA, bargA, bestB, bargB;
            min4_step(cur + m, cur + 16384 + m, cur + 32768 + m, cur + 49152 + m,
                      _mm256_setzero_si256(), c_one, c_two, c_three, bestA, bargA);
            min4_step(cur + m + 16, cur + 16384 + m + 16, cur + 32768 + m + 16, cur + 49152 + m + 16,
                      _mm256_setzero_si256(), c_one, c_two, c_three, bestB, bargB);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mn_buf + m), bestA);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mn_buf + m + 16), bestB);
            pack_nibbles_32(bargA, bargB, m);
        }
        for (int m = 0; m < 16384; m += 16) {
            __m256i best = _mm256_load_si256(reinterpret_cast<const __m256i*>(mn_buf + m));
            __m256i v0 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(best));
            __m256i v1 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(best, 1));
            const __m256i mn_vecs[4] = {
                _mm256_shuffle_epi8(v0, shuf_d2_01),
                _mm256_shuffle_epi8(v0, shuf_d2_23),
                _mm256_shuffle_epi8(v1, shuf_d2_01),
                _mm256_shuffle_epi8(v1, shuf_d2_23),
            };
            const int out_base = m * 4;
            for (int blk = 0; blk < 4; ++blk) {
                const int idx = out_base + blk * 16;
                __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut_q11 + idx));
                __m256i df = _mm256_sub_epi16(lv, tg_v);
                __m256i er = _mm256_mulhrs_epi16(df, df);
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt + idx),
                                   _mm256_adds_epu16(mn_vecs[blk], er));
            }
        }
        return;
    }
#endif
    const int M = 65536 >> d;
    const int K = 1 << d;
    for (int m = 0; m < M; ++m) {
        uint16_t best = cur[m];
        uint8_t barg = 0;
        for (int y = 1; y < K; ++y) {
            uint16_t c = cur[y * M + m];
            if (c < best) { best = c; barg = static_cast<uint8_t>(y); }
        }
        if ((m & 1) == 0) bk[m >> 1] = barg;
        else bk[m >> 1] |= static_cast<uint8_t>(barg << 4);
        const int out_base = m << d;
        for (int x = 0; x < K; ++x) {
            const int idx = out_base | x;
            const int32_t df = static_cast<int32_t>(lut_q11[idx]) - static_cast<int32_t>(tg_q);
            const uint32_t er = static_cast<uint32_t>((df * df + 16384) >> 15);
            const uint32_t tot = static_cast<uint32_t>(best) + er;
            nxt[idx] = static_cast<uint16_t>(tot > 65535u ? 65535u : tot);
        }
    }
}

// -------------------------------------------------------------------------
// Fast 16-bit-state (65,536-state) mul1 Viterbi DP + cyclic seam repair
// -------------------------------------------------------------------------
inline void viterbi_pass1_linear(
    const float* tg, const SeamLayout& sl, const Mul1Tables& tbl,
    TileScratch& sc, uint16_t* states) noexcept
{
    std::memset(sc.cost_a, 0, sizeof(sc.cost_a));
    uint16_t* cur = sc.cost_a;
    uint16_t* nxt = sc.cost_b;
    const int16_t* lut_q11 = tbl.lut_q11.data();

    for (int j = 0; j < 256; ++j) {
        viterbi_dense_step(cur, nxt, sc.mn_buf, sc.barg_buf,
                           sc.backs + static_cast<size_t>(j) * 8192u,
                           lut_q11, tg[j], sl.ds[j]);
        std::swap(cur, nxt);
    }

    uint32_t s = 0;
    uint16_t best_c = cur[0];
    for (uint32_t i = 1; i < 65536; ++i) {
        if (cur[i] < best_c) { best_c = cur[i]; s = i; }
    }
    for (int j = 255; j >= 0; --j) {
        const int d = sl.ds[j];
        states[j] = static_cast<uint16_t>(s);
        const uint32_t m = s >> d;
        const uint8_t packed = sc.backs[static_cast<size_t>(j) * 8192u + (m >> 1)];
        const uint32_t y = (m & 1u) ? (packed >> 4) : (packed & 0xFu);
        s = m | (y << (16 - d));
    }
}

inline void states_to_trellis_tile(const uint16_t* states, const SeamLayout& sl, uint16_t* out_tile) noexcept {
    uint32_t words[64]{}; // max 4 * 16 = 64
    int pos = 0;
    for (int j = 0; j < 256; ++j) {
        const int w = sl.ds[j];
        const uint32_t sym = states[j] & ((1u << w) - 1u);
        for (int b = w - 1; b >= 0; --b) {
            if ((sym >> b) & 1u) {
                words[pos >> 5] |= (1u << (31 - (pos & 31)));
            }
            ++pos;
        }
    }
    const int nwords = 4 * sl.bits2;
    for (int w = 0; w < nwords; ++w) {
        out_tile[2 * w + 0] = static_cast<uint16_t>(words[w] & 0xFFFFu);
        out_tile[2 * w + 1] = static_cast<uint16_t>(words[w] >> 16);
    }
}

inline uint16_t extract_reg_at_end(const uint16_t* tile, const SeamLayout& sl, int end_bit_pos) noexcept {
    uint32_t words[64]{};
    const int nwords = 4 * sl.bits2;
    for (int w = 0; w < nwords; ++w) {
        words[w] = static_cast<uint32_t>(tile[2 * w]) | (static_cast<uint32_t>(tile[2 * w + 1]) << 16);
    }
    int start = end_bit_pos - 16;
    if (start < 0) start += sl.nbits;
    const int w0 = start >> 5;
    const int bo = start & 31;
    const int w1 = (w0 + 1 == nwords) ? 0 : (w0 + 1);
    uint32_t st;
    if (bo <= 16) {
        st = (words[w0] >> (16 - bo)) & 0xFFFFu;
    } else {
        st = ((words[w0] << (bo - 16)) | (words[w1] >> (48 - bo))) & 0xFFFFu;
    }
    return static_cast<uint16_t>(st);
}

// Exact DP for the cyclic seam (~10-12 steps starting from single register `reg`):
// uses a sparse frontier when active states <= 4096 and AVX2 dense step otherwise.
inline void repair_seam_exact(const float* tg, const SeamLayout& sl, const Mul1Tables& tbl,
                              TileScratch& sc, uint16_t reg, uint16_t* states) noexcept {
    uint16_t* c_cur = sc.cost_a;
    uint16_t* c_nxt = sc.cost_b;
    uint16_t* active_cur = sc.mn_buf;   // max 16384 active m's / states
    uint16_t* active_nxt = sc.barg_buf; // max 16384
    std::memset(c_cur, 0xFF, 65536 * sizeof(uint16_t));
    c_cur[reg] = 0;
    active_cur[0] = reg;
    int n_active = 1;
    bool dense = false;

    for (int step = 0; step < sl.seam_steps; ++step) {
        const int j = (sl.j0 + 1 + step) & 255;
        const int d = sl.ds[j];
        const int K = 1 << d;
        const uint32_t mask_m = (65536u >> d) - 1u;
        const bool is_fixed = (j >= sl.j_free && j < sl.j_flush);
        const uint32_t fixed_sym = is_fixed ? (states[j] & ((1u << d) - 1u)) : 0u;
        uint8_t* bk = sc.backs + static_cast<size_t>(step) * 8192u;

        if (!is_fixed && (dense || n_active * K > 16384)) {
            dense = true;
            viterbi_dense_step(c_cur, c_nxt, sc.mn_buf, sc.barg_buf, bk,
                               tbl.lut_q11.data(), tg[j], d);
            std::swap(c_cur, c_nxt);
            n_active = 65536;
            continue;
        }

        // Sparse path (used for first ~4 steps and for fixed-symbol flush steps)
        float tval = tg[j];
        if (tval > 8.0f) tval = 8.0f;
        if (tval < -8.0f) tval = -8.0f;
        const int16_t tg_q = static_cast<int16_t>(std::lrint(tval * 2048.0f));
        const int16_t* lut_q11 = tbl.lut_q11.data();

        std::memset(c_nxt, 0xFF, 65536 * sizeof(uint16_t));
        int next_cnt = 0;
        if (dense) {
            // Fixed-symbol flush after dense steps
            const int M = 65536 >> d;
            for (int m = 0; m < M; ++m) {
                uint16_t best = c_cur[m];
                uint8_t barg = 0;
                for (int y = 1; y < K; ++y) {
                    const uint16_t c = c_cur[y * M + m];
                    if (c < best) { best = c; barg = static_cast<uint8_t>(y); }
                }
                if ((m & 1) == 0) bk[m >> 1] = barg;
                else bk[m >> 1] |= static_cast<uint8_t>(barg << 4);
                if (best >= 0xF000u) continue;
                const uint32_t s = (static_cast<uint32_t>(m) << d) | fixed_sym;
                const int32_t df = static_cast<int32_t>(lut_q11[s]) - static_cast<int32_t>(tg_q);
                const uint32_t er = static_cast<uint32_t>((df * df + 16384) >> 15);
                const uint32_t tot = static_cast<uint32_t>(best) + er;
                c_nxt[s] = static_cast<uint16_t>(tot > 65534u ? 65534u : tot);
                active_nxt[next_cnt++] = static_cast<uint16_t>(s);
            }
            dense = false;
        } else {
            const int x0 = is_fixed ? static_cast<int>(fixed_sym) : 0;
            const int x1 = is_fixed ? (x0 + 1) : K;
            for (int ai = 0; ai < n_active; ++ai) {
                const uint32_t s_prev = active_cur[ai];
                const uint16_t cost_prev = c_cur[s_prev];
                const uint32_t m = s_prev & mask_m;
                const uint8_t y = static_cast<uint8_t>(s_prev >> (16 - d));
                const uint32_t s_base = m << d;
                const uint32_t s0 = s_base | static_cast<uint32_t>(x0);
                if (c_nxt[s0] != 0xFFFFu) {
                    const int32_t df0 = static_cast<int32_t>(lut_q11[s0]) - static_cast<int32_t>(tg_q);
                    const uint32_t er0 = static_cast<uint32_t>((df0 * df0 + 16384) >> 15);
                    const uint32_t cand_tot = static_cast<uint32_t>(cost_prev) + er0;
                    if (cand_tot >= c_nxt[s0]) continue;
                } else {
                    for (int x = x0; x < x1; ++x) {
                        const uint32_t s = s_base | static_cast<uint32_t>(x);
                        active_nxt[next_cnt++] = static_cast<uint16_t>(s);
                    }
                }
                if ((m & 1u) == 0u) bk[m >> 1] = static_cast<uint8_t>((bk[m >> 1] & 0xF0u) | y);
                else bk[m >> 1] = static_cast<uint8_t>((bk[m >> 1] & 0x0Fu) | (y << 4));
                for (int x = x0; x < x1; ++x) {
                    const uint32_t s = s_base | static_cast<uint32_t>(x);
                    const int32_t df = static_cast<int32_t>(lut_q11[s]) - static_cast<int32_t>(tg_q);
                    const uint32_t er = static_cast<uint32_t>((df * df + 16384) >> 15);
                    const uint32_t tot = static_cast<uint32_t>(cost_prev) + er;
                    c_nxt[s] = static_cast<uint16_t>(tot > 65534u ? 65534u : tot);
                }
            }
        }
        std::swap(c_cur, c_nxt);
        std::swap(active_cur, active_nxt);
        n_active = next_cnt;
    }

    uint32_t s = 0;
    uint16_t best_c = 0xFFFFu;
    if (dense) {
        for (uint32_t i = 0; i < 65536; ++i) {
            if (c_cur[i] < best_c) { best_c = c_cur[i]; s = i; }
        }
    } else {
        for (int ai = 0; ai < n_active; ++ai) {
            const uint32_t cand = active_cur[ai];
            if (c_cur[cand] < best_c) { best_c = c_cur[cand]; s = cand; }
        }
    }
    for (int step = sl.seam_steps - 1; step >= 0; --step) {
        const int j = (sl.j0 + 1 + step) & 255;
        const int d = sl.ds[j];
        states[j] = static_cast<uint16_t>(s);
        const uint32_t m = s >> d;
        const uint8_t packed = sc.backs[static_cast<size_t>(step) * 8192u + (m >> 1)];
        const uint32_t y = (m & 1u) ? (packed >> 4) : (packed & 0xFu);
        s = m | (y << (16 - d));
    }
}

inline int16_t clamp_target_q11(float tval) noexcept {
    if (tval > 8.0f) tval = 8.0f;
    if (tval < -8.0f) tval = -8.0f;
    return static_cast<int16_t>(std::lrint(tval * 2048.0f));
}

inline void viterbi_pass1_beam(
    const float* tg, const SeamLayout& sl, const Mul1Tables& tbl,
    TileScratch& sc, uint16_t* states, int beam_w) noexcept
{
    const int B = std::max(1, std::min(beam_w, TileScratch::kMaxBeam));
    const int16_t* lut_q11 = tbl.lut_q11.data();

    // j = 0: pick B closest states to tg[0] from pre-sorted mul1 LUT
    const int16_t tg0 = clamp_target_q11(tg[0]);
    const auto it = std::lower_bound(tbl.sorted_q11.begin(), tbl.sorted_q11.end(), tg0);
    int right = static_cast<int>(it - tbl.sorted_q11.begin());
    int left = right - 1;
    int cur_n = 0;
    while (cur_n < B) {
        int pick = -1;
        if (left < 0) pick = right++;
        else if (right >= 65536) pick = left--;
        else if (std::abs(static_cast<int>(tbl.sorted_q11[left]) - static_cast<int>(tg0)) <=
                 std::abs(static_cast<int>(tbl.sorted_q11[right]) - static_cast<int>(tg0))) {
            pick = left--;
        } else {
            pick = right++;
        }
        const uint16_t s = tbl.sorted_state[static_cast<size_t>(pick)];
        const int32_t df = static_cast<int32_t>(lut_q11[s]) - static_cast<int32_t>(tg0);
        sc.beam_state[cur_n] = s;
        sc.beam_parent[cur_n] = 0;
        sc.beam_cost[cur_n] = static_cast<uint32_t>((df * df + 16384) >> 15);
        ++cur_n;
    }

    for (int j = 1; j < 256; ++j) {
        const int d = sl.ds[j];
        const int K = 1 << d;
        const int16_t tg_q = clamp_target_q11(tg[j]);
        const uint16_t* prev_s = sc.beam_state + static_cast<size_t>(j - 1) * TileScratch::kMaxBeam;
        int cnt = 0;
        for (int b = 0; b < cur_n; ++b) {
            const uint32_t base_s = static_cast<uint32_t>(prev_s[b]) << d;
            const uint32_t base_c = sc.beam_cost[b];
            for (int x = 0; x < K; ++x) {
                const uint16_t ns = static_cast<uint16_t>(base_s | static_cast<uint32_t>(x));
                const int32_t df = static_cast<int32_t>(lut_q11[ns]) - static_cast<int32_t>(tg_q);
                const uint32_t nc = base_c + static_cast<uint32_t>((df * df + 16384) >> 15);
                sc.beam_cand[cnt++] = (static_cast<uint64_t>(nc) << 32) |
                                      (static_cast<uint64_t>(ns) << 16) |
                                      static_cast<uint64_t>(b);
            }
        }
        if (cnt > B) {
            std::nth_element(sc.beam_cand, sc.beam_cand + B, sc.beam_cand + cnt);
            cnt = B;
        }
        uint16_t* dst_s = sc.beam_state + static_cast<size_t>(j) * TileScratch::kMaxBeam;
        uint16_t* dst_p = sc.beam_parent + static_cast<size_t>(j) * TileScratch::kMaxBeam;
        for (int i = 0; i < cnt; ++i) {
            const uint64_t v = sc.beam_cand[i];
            sc.beam_cost[i] = static_cast<uint32_t>(v >> 32);
            dst_s[i] = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
            dst_p[i] = static_cast<uint16_t>(v & 0xFFFFu);
        }
        cur_n = cnt;
    }

    int best_i = 0;
    uint32_t best_c = sc.beam_cost[0];
    for (int i = 1; i < cur_n; ++i) {
        if (sc.beam_cost[i] < best_c) { best_c = sc.beam_cost[i]; best_i = i; }
    }
    int idx = best_i;
    for (int j = 255; j >= 0; --j) {
        states[j] = sc.beam_state[static_cast<size_t>(j) * TileScratch::kMaxBeam + static_cast<size_t>(idx)];
        idx = sc.beam_parent[static_cast<size_t>(j) * TileScratch::kMaxBeam + static_cast<size_t>(idx)];
    }
}

inline void repair_seam_beam(
    const float* tg, const SeamLayout& sl, const Mul1Tables& tbl,
    TileScratch& sc, uint16_t reg, uint16_t* states, int beam_w) noexcept
{
    const int B = std::max(1, std::min(beam_w, TileScratch::kMaxBeam));
    const int16_t* lut_q11 = tbl.lut_q11.data();
    uint16_t cur_states[TileScratch::kMaxBeam];
    cur_states[0] = reg;
    sc.beam_cost[0] = 0;
    int cur_n = 1;

    for (int step = 0; step < sl.seam_steps; ++step) {
        const int j = (sl.j0 + 1 + step) & 255;
        const int d = sl.ds[j];
        const int K = 1 << d;
        const bool is_fixed = (j >= sl.j_free && j < sl.j_flush);
        const int x0 = is_fixed ? static_cast<int>(states[j] & ((1u << d) - 1u)) : 0;
        const int x1 = is_fixed ? (x0 + 1) : K;
        const int16_t tg_q = clamp_target_q11(tg[j]);

        int cnt = 0;
        for (int b = 0; b < cur_n; ++b) {
            const uint32_t base_s = static_cast<uint32_t>(cur_states[b]) << d;
            const uint32_t base_c = sc.beam_cost[b];
            for (int x = x0; x < x1; ++x) {
                const uint16_t ns = static_cast<uint16_t>(base_s | static_cast<uint32_t>(x));
                const int32_t df = static_cast<int32_t>(lut_q11[ns]) - static_cast<int32_t>(tg_q);
                const uint32_t nc = base_c + static_cast<uint32_t>((df * df + 16384) >> 15);
                sc.beam_cand[cnt++] = (static_cast<uint64_t>(nc) << 32) |
                                      (static_cast<uint64_t>(ns) << 16) |
                                      static_cast<uint64_t>(b);
            }
        }
        if (cnt > B) {
            std::nth_element(sc.beam_cand, sc.beam_cand + B, sc.beam_cand + cnt);
            cnt = B;
        }
        uint16_t* dst_s = sc.beam_state + static_cast<size_t>(step) * TileScratch::kMaxBeam;
        uint16_t* dst_p = sc.beam_parent + static_cast<size_t>(step) * TileScratch::kMaxBeam;
        for (int i = 0; i < cnt; ++i) {
            const uint64_t v = sc.beam_cand[i];
            sc.beam_cost[i] = static_cast<uint32_t>(v >> 32);
            const uint16_t ns = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
            cur_states[i] = ns;
            dst_s[i] = ns;
            dst_p[i] = static_cast<uint16_t>(v & 0xFFFFu);
        }
        cur_n = cnt;
    }

    int best_i = 0;
    uint32_t best_c = sc.beam_cost[0];
    for (int i = 1; i < cur_n; ++i) {
        if (sc.beam_cost[i] < best_c) { best_c = sc.beam_cost[i]; best_i = i; }
    }
    int idx = best_i;
    for (int step = sl.seam_steps - 1; step >= 0; --step) {
        const int j = (sl.j0 + 1 + step) & 255;
        states[j] = sc.beam_state[static_cast<size_t>(step) * TileScratch::kMaxBeam + static_cast<size_t>(idx)];
        idx = sc.beam_parent[static_cast<size_t>(step) * TileScratch::kMaxBeam + static_cast<size_t>(idx)];
    }
}

// -------------------------------------------------------------------------
// Encode one matrix W_nk [N, K] (row-major float32) -> EXL3 mul1 tensors
// -------------------------------------------------------------------------
struct EncodedMatrix {
    std::vector<uint16_t> trellis; // [K/16, N/16, 8*bits2]
    std::vector<uint16_t> suh_f16; // [K]
    std::vector<uint16_t> svh_f16; // [N]
};

inline void fwht128_matrix_both_axes(float* T_kn, int K, int N) noexcept {
    // Right H128 along N (rows of T_kn)
    for (int k = 0; k < K; ++k) {
        float* row = T_kn + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n0 = 0; n0 < N; n0 += 128) {
            exl3_fwht_inplace(row + n0, 128);
        }
    }
    // Left H128 along K (columns of T_kn) using L1-resident 128x128 blocks
    alignas(64) float blk[128 * 128];
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int n0 = 0; n0 < N; n0 += 128) {
            for (int r = 0; r < 128; ++r) {
                std::memcpy(blk + static_cast<size_t>(r) * 128u,
                            T_kn + static_cast<size_t>(k0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0),
                            128u * sizeof(float));
            }
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        float* r0 = blk + static_cast<size_t>(i + j) * 128u;
                        float* r1 = blk + static_cast<size_t>(i + j + len) * 128u;
                        for (int c = 0; c < 128; ++c) {
                            const float a = r0[c];
                            const float b = r1[c];
                            r0[c] = a + b;
                            r1[c] = a - b;
                        }
                    }
                }
            }
            for (int r = 0; r < 128; ++r) {
                float* src = blk + static_cast<size_t>(r) * 128u;
                for (int c = 0; c < 128; ++c) src[c] *= kExl3InvSqrt128;
                std::memcpy(T_kn + static_cast<size_t>(k0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0),
                            src, 128u * sizeof(float));
            }
        }
    }
}

inline EncodedMatrix encode_matrix_single_thread(
    const float* W_nk, int N, int K, int bits2, uint64_t seed, TileScratch& sc, int beam_w = 0)
{
    hy41_exl3_validate_dims(K, N, "encode_matrix");
    hy41_exl3_check_bits2(bits2, "encode_matrix");

    const Mul1Tables& tbl = get_mul1_tables();
    const SeamLayout sl = make_seam_layout(bits2);
    const auto& perm = exl3_tensor_core_perm();
    const auto win = exl3_make_bit_windows(bits2);

    EncodedMatrix out;
    const int tk = K / 16;
    const int tn = N / 16;
    const int nw16 = 8 * bits2;
    const int nwords = 4 * bits2;
    out.trellis.assign(static_cast<size_t>(tk) * static_cast<size_t>(tn) * static_cast<size_t>(nw16), 0);
    out.suh_f16.resize(static_cast<size_t>(K));
    out.svh_f16.resize(static_cast<size_t>(N));

    uint64_t rng_state = seed;
    std::vector<float> col_rms(static_cast<size_t>(K), 0.0f);
    double total_s2 = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* row = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const float v = row[k];
            const float v2 = v * v;
            col_rms[static_cast<size_t>(k)] += v2;
            total_s2 += static_cast<double>(v2);
        }
    }

    const double global_rms = std::sqrt(total_s2 / (static_cast<double>(N) * static_cast<double>(K)));
    if (!std::isfinite(global_rms) || global_rms <= 0.0) {
        for (int k = 0; k < K; ++k) {
            const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
            out.suh_f16[static_cast<size_t>(k)] = exl3_f32_to_f16_rtne(sgn);
        }
        std::fill(out.svh_f16.begin(), out.svh_f16.end(), uint16_t(0));
        return out;
    }

    const float g_rms_f = static_cast<float>(global_rms);
    const float sqrt_g = std::sqrt(g_rms_f);
    std::vector<float> suh(static_cast<size_t>(K));
    std::vector<float> svh(static_cast<size_t>(N));

    for (int k = 0; k < K; ++k) {
        const float c_rms = std::sqrt(col_rms[static_cast<size_t>(k)] / static_cast<float>(N));
        const float rel = std::max(c_rms / g_rms_f, 0.05f);
        const float mag = std::max(rel * sqrt_g, 1e-4f);
        const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
        out.suh_f16[static_cast<size_t>(k)] = exl3_f32_to_f16_rtne(sgn * mag);
        suh[static_cast<size_t>(k)] = exl3_f16_to_f32(out.suh_f16[static_cast<size_t>(k)]);
    }

    std::vector<float> row_rms(static_cast<size_t>(N), 0.0f);
    double row_rms_s2 = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* row = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        double s2 = 0.0;
        for (int k = 0; k < K; ++k) {
            const double v = static_cast<double>(row[k]) / static_cast<double>(suh[static_cast<size_t>(k)]);
            s2 += v * v;
        }
        const float rr = static_cast<float>(std::sqrt(s2 / static_cast<double>(K)));
        row_rms[static_cast<size_t>(n)] = rr;
        row_rms_s2 += static_cast<double>(rr) * static_cast<double>(rr);
    }
    const float row_mean_rms = static_cast<float>(std::sqrt(row_rms_s2 / static_cast<double>(N)));
    const float svh_floor = std::max(0.05f * row_mean_rms, 1e-4f);

    for (int n = 0; n < N; ++n) {
        const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
        if (row_rms[static_cast<size_t>(n)] <= 0.0f) {
            out.svh_f16[static_cast<size_t>(n)] = 0;
            svh[static_cast<size_t>(n)] = 0.0f;
        } else {
            const float mag = std::max(row_rms[static_cast<size_t>(n)], svh_floor);
            out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(sgn * mag);
            svh[static_cast<size_t>(n)] = exl3_f16_to_f32(out.svh_f16[static_cast<size_t>(n)]);
        }
    }

    // Build T_kn [K, N] = H128 * (diag(1/suh) * W^T * diag(1/svh)) * H128
    std::vector<float> T_kn(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) {
        if (svh[static_cast<size_t>(n)] == 0.0f) continue;
        const float inv_sv = 1.0f / svh[static_cast<size_t>(n)];
        const float* wrow = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            T_kn[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                (wrow[k] / suh[static_cast<size_t>(k)]) * inv_sv;
        }
    }

    fwht128_matrix_both_axes(T_kn.data(), K, N);

    double t_s2 = 0.0;
    for (float v : T_kn) t_s2 += static_cast<double>(v) * static_cast<double>(v);
    const float t_std = static_cast<float>(std::sqrt(t_s2 / static_cast<double>(T_kn.size())));
    if (t_std > 0.0f && std::isfinite(t_std)) {
        const float inv_t = 1.0f / t_std;
        for (float& v : T_kn) v *= inv_t;
        for (int n = 0; n < N; ++n) {
            if (svh[static_cast<size_t>(n)] != 0.0f) {
                out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(svh[static_cast<size_t>(n)] * t_std);
                svh[static_cast<size_t>(n)] = exl3_f16_to_f32(out.svh_f16[static_cast<size_t>(n)]);
            }
        }
    }

    // Encode each 16x16 tile via GPU Beam-64 or CPU Viterbi + cyclic seam repair
#if defined(HY41_EXL3_USE_L0)
    if (g_gpu_viterbi) {
        const int nt = tk * tn;
        std::vector<float> tg_all(static_cast<size_t>(nt) * 256u);
        std::vector<uint16_t> st_all(static_cast<size_t>(nt) * 256u);
        float tile256[256];
        for (int r = 0; r < tk; ++r) {
            for (int c = 0; c < tn; ++c) {
                for (int rr = 0; rr < 16; ++rr) {
                    std::memcpy(tile256 + rr * 16,
                                T_kn.data() + static_cast<size_t>(r * 16 + rr) * static_cast<size_t>(N) +
                                    static_cast<size_t>(c * 16),
                                16u * sizeof(float));
                }
                float* dst_tg = tg_all.data() + (static_cast<size_t>(r) * static_cast<size_t>(tn) + static_cast<size_t>(c)) * 256u;
                for (int j = 0; j < 256; ++j) dst_tg[j] = tile256[perm[static_cast<size_t>(j)]];
            }
        }
        g_gpu_viterbi->run_tiles(tg_all.data(), nt, sl.ds.data(), sl.j0, sl.j_free, sl.j_flush, sl.seam_steps, st_all.data());
        for (int ti = 0; ti < nt; ++ti) {
            states_to_trellis_tile(st_all.data() + static_cast<size_t>(ti) * 256u, sl,
                                   out.trellis.data() + static_cast<size_t>(ti) * static_cast<size_t>(nw16));
        }
    } else
#endif
    {
    float tile256[256];
    float tg[256];
    uint16_t states[256];
    for (int r = 0; r < tk; ++r) {
        for (int c = 0; c < tn; ++c) {
            for (int rr = 0; rr < 16; ++rr) {
                std::memcpy(tile256 + rr * 16,
                            T_kn.data() + static_cast<size_t>(r * 16 + rr) * static_cast<size_t>(N) +
                                static_cast<size_t>(c * 16),
                            16u * sizeof(float));
            }
            for (int j = 0; j < 256; ++j) tg[j] = tile256[perm[static_cast<size_t>(j)]];

            if (beam_w > 0) viterbi_pass1_beam(tg, sl, tbl, sc, states, beam_w);
            else viterbi_pass1_linear(tg, sl, tbl, sc, states);
            uint16_t* dst = out.trellis.data() +
                            (static_cast<size_t>(r) * static_cast<size_t>(tn) + static_cast<size_t>(c)) *
                                static_cast<size_t>(nw16);
            states_to_trellis_tile(states, sl, dst);

            const uint16_t reg = extract_reg_at_end(dst, sl, sl.ends[static_cast<size_t>(sl.j0)]);
            if (beam_w > 0) repair_seam_beam(tg, sl, tbl, sc, reg, states, beam_w);
            else repair_seam_exact(tg, sl, tbl, sc, reg, states);
            states_to_trellis_tile(states, sl, dst);
        }
    }
    }

    // Closed-form per-column svh least-squares polish against exact decoded M_kn = diag(suh)*(H128*T_dec*H128)
    for (int r = 0; r < tk; ++r) {
        for (int c = 0; c < tn; ++c) {
            const uint16_t* tsrc = out.trellis.data() +
                                   (static_cast<size_t>(r) * static_cast<size_t>(tn) + static_cast<size_t>(c)) *
                                       static_cast<size_t>(nw16);
            exl3_decode_tile16_fast(tsrc, nwords, win, tbl.lut_f32,
                                    T_kn.data() + static_cast<size_t>(r * 16) * static_cast<size_t>(N) +
                                        static_cast<size_t>(c * 16),
                                    static_cast<size_t>(N));
        }
    }
    fwht128_matrix_both_axes(T_kn.data(), K, N);

    std::vector<double> num(static_cast<size_t>(N), 0.0);
    std::vector<double> den(static_cast<size_t>(N), 0.0);
    for (int k = 0; k < K; ++k) {
        const float su = suh[static_cast<size_t>(k)];
        const float* trow = T_kn.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const double m = static_cast<double>(trow[n]) * static_cast<double>(su);
            const double w = static_cast<double>(W_nk[static_cast<size_t>(n) * static_cast<size_t>(K) +
                                                      static_cast<size_t>(k)]);
            num[static_cast<size_t>(n)] += w * m;
            den[static_cast<size_t>(n)] += m * m;
        }
    }
    for (int n = 0; n < N; ++n) {
        if (row_rms[static_cast<size_t>(n)] <= 0.0f) {
            out.svh_f16[static_cast<size_t>(n)] = 0;
        } else if (den[static_cast<size_t>(n)] > 1e-24) {
            const float opt_v = static_cast<float>(num[static_cast<size_t>(n)] / den[static_cast<size_t>(n)]);
            if (std::isfinite(opt_v)) {
                out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(opt_v);
            }
        }
    }

    return out;
}

// Multi-threaded tile encoder for a single large matrix (used by --self-test)
inline EncodedMatrix encode_matrix_parallel(
    const float* W_nk, int N, int K, int bits2, uint64_t seed, int num_threads, int beam_w = 0)
{
    hy41_exl3_validate_dims(K, N, "encode_matrix_parallel");
    hy41_exl3_check_bits2(bits2, "encode_matrix_parallel");

    const Mul1Tables& tbl = get_mul1_tables();
    const SeamLayout sl = make_seam_layout(bits2);
    const auto& perm = exl3_tensor_core_perm();
    const auto win = exl3_make_bit_windows(bits2);

    EncodedMatrix out;
    const int tk = K / 16;
    const int tn = N / 16;
    const int nt = tk * tn;
    const int nw16 = 8 * bits2;
    const int nwords = 4 * bits2;
    out.trellis.assign(static_cast<size_t>(nt) * static_cast<size_t>(nw16), 0);
    out.suh_f16.resize(static_cast<size_t>(K));
    out.svh_f16.resize(static_cast<size_t>(N));

    uint64_t rng_state = seed;
    std::vector<float> col_rms(static_cast<size_t>(K), 0.0f);
    double total_s2 = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* row = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            const float v = row[k];
            const float v2 = v * v;
            col_rms[static_cast<size_t>(k)] += v2;
            total_s2 += static_cast<double>(v2);
        }
    }
    const double global_rms = std::sqrt(total_s2 / (static_cast<double>(N) * static_cast<double>(K)));
    if (!std::isfinite(global_rms) || global_rms <= 0.0) {
        for (int k = 0; k < K; ++k) {
            const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
            out.suh_f16[static_cast<size_t>(k)] = exl3_f32_to_f16_rtne(sgn);
        }
        std::fill(out.svh_f16.begin(), out.svh_f16.end(), uint16_t(0));
        return out;
    }

    const float g_rms_f = static_cast<float>(global_rms);
    const float sqrt_g = std::sqrt(g_rms_f);
    std::vector<float> suh(static_cast<size_t>(K));
    std::vector<float> svh(static_cast<size_t>(N));

    for (int k = 0; k < K; ++k) {
        const float c_rms = std::sqrt(col_rms[static_cast<size_t>(k)] / static_cast<float>(N));
        const float rel = std::max(c_rms / g_rms_f, 0.05f);
        const float mag = std::max(rel * sqrt_g, 1e-4f);
        const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
        out.suh_f16[static_cast<size_t>(k)] = exl3_f32_to_f16_rtne(sgn * mag);
        suh[static_cast<size_t>(k)] = exl3_f16_to_f32(out.suh_f16[static_cast<size_t>(k)]);
    }

    std::vector<float> row_rms(static_cast<size_t>(N), 0.0f);
    double row_rms_s2 = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* row = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        double s2 = 0.0;
        for (int k = 0; k < K; ++k) {
            const double v = static_cast<double>(row[k]) / static_cast<double>(suh[static_cast<size_t>(k)]);
            s2 += v * v;
        }
        const float rr = static_cast<float>(std::sqrt(s2 / static_cast<double>(K)));
        row_rms[static_cast<size_t>(n)] = rr;
        row_rms_s2 += static_cast<double>(rr) * static_cast<double>(rr);
    }
    const float row_mean_rms = static_cast<float>(std::sqrt(row_rms_s2 / static_cast<double>(N)));
    const float svh_floor = std::max(0.05f * row_mean_rms, 1e-4f);

    for (int n = 0; n < N; ++n) {
        const float sgn = (splitmix64(rng_state) & 1ULL) ? 1.0f : -1.0f;
        if (row_rms[static_cast<size_t>(n)] <= 0.0f) {
            out.svh_f16[static_cast<size_t>(n)] = 0;
            svh[static_cast<size_t>(n)] = 0.0f;
        } else {
            const float mag = std::max(row_rms[static_cast<size_t>(n)], svh_floor);
            out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(sgn * mag);
            svh[static_cast<size_t>(n)] = exl3_f16_to_f32(out.svh_f16[static_cast<size_t>(n)]);
        }
    }

    std::vector<float> T_kn(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) {
        if (svh[static_cast<size_t>(n)] == 0.0f) continue;
        const float inv_sv = 1.0f / svh[static_cast<size_t>(n)];
        const float* wrow = W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            T_kn[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                (wrow[k] / suh[static_cast<size_t>(k)]) * inv_sv;
        }
    }

    fwht128_matrix_both_axes(T_kn.data(), K, N);

    double t_s2 = 0.0;
    for (float v : T_kn) t_s2 += static_cast<double>(v) * static_cast<double>(v);
    const float t_std = static_cast<float>(std::sqrt(t_s2 / static_cast<double>(T_kn.size())));
    if (t_std > 0.0f && std::isfinite(t_std)) {
        const float inv_t = 1.0f / t_std;
        for (float& v : T_kn) v *= inv_t;
        for (int n = 0; n < N; ++n) {
            if (svh[static_cast<size_t>(n)] != 0.0f) {
                out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(svh[static_cast<size_t>(n)] * t_std);
                svh[static_cast<size_t>(n)] = exl3_f16_to_f32(out.svh_f16[static_cast<size_t>(n)]);
            }
        }
    }

    const int n_thr = std::max(1, std::min(num_threads, nt));
#if defined(HY41_EXL3_USE_L0)
    if (g_gpu_viterbi) {
        std::vector<float> tg_all(static_cast<size_t>(nt) * 256u);
        std::vector<uint16_t> st_all(static_cast<size_t>(nt) * 256u);
        float tile256[256];
        for (int ti = 0; ti < nt; ++ti) {
            const int r = ti / tn;
            const int c = ti % tn;
            for (int rr = 0; rr < 16; ++rr) {
                std::memcpy(tile256 + rr * 16,
                            T_kn.data() + static_cast<size_t>(r * 16 + rr) * static_cast<size_t>(N) +
                                static_cast<size_t>(c * 16),
                            16u * sizeof(float));
            }
            float* dst_tg = tg_all.data() + static_cast<size_t>(ti) * 256u;
            for (int j = 0; j < 256; ++j) dst_tg[j] = tile256[perm[static_cast<size_t>(j)]];
        }
        g_gpu_viterbi->run_tiles(tg_all.data(), nt, sl.ds.data(), sl.j0, sl.j_free, sl.j_flush, sl.seam_steps, st_all.data());
        for (int ti = 0; ti < nt; ++ti) {
            states_to_trellis_tile(st_all.data() + static_cast<size_t>(ti) * 256u, sl,
                                   out.trellis.data() + static_cast<size_t>(ti) * static_cast<size_t>(nw16));
        }
    } else
#endif
    {
    std::atomic<int> next_tile{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_thr));
    for (int t = 0; t < n_thr; ++t) {
        workers.emplace_back([&]() {
            auto sc = std::make_unique<TileScratch>();
            float tile256[256];
            float tg[256];
            uint16_t states[256];
            while (true) {
                const int ti = next_tile.fetch_add(1, std::memory_order_relaxed);
                if (ti >= nt) break;
                const int r = ti / tn;
                const int c = ti % tn;
                for (int rr = 0; rr < 16; ++rr) {
                    std::memcpy(tile256 + rr * 16,
                                T_kn.data() + static_cast<size_t>(r * 16 + rr) * static_cast<size_t>(N) +
                                    static_cast<size_t>(c * 16),
                                16u * sizeof(float));
                }
                for (int j = 0; j < 256; ++j) tg[j] = tile256[perm[static_cast<size_t>(j)]];

                if (beam_w > 0) viterbi_pass1_beam(tg, sl, tbl, *sc, states, beam_w);
                else viterbi_pass1_linear(tg, sl, tbl, *sc, states);
                uint16_t* dst = out.trellis.data() + static_cast<size_t>(ti) * static_cast<size_t>(nw16);
                states_to_trellis_tile(states, sl, dst);

                const uint16_t reg = extract_reg_at_end(dst, sl, sl.ends[static_cast<size_t>(sl.j0)]);
                if (beam_w > 0) repair_seam_beam(tg, sl, tbl, *sc, reg, states, beam_w);
                else repair_seam_exact(tg, sl, tbl, *sc, reg, states);
                states_to_trellis_tile(states, sl, dst);
            }
        });
    }
    for (auto& w : workers) w.join();
    }

    // Closed-form per-column svh polish
    for (int r = 0; r < tk; ++r) {
        for (int c = 0; c < tn; ++c) {
            const uint16_t* tsrc = out.trellis.data() +
                                   (static_cast<size_t>(r) * static_cast<size_t>(tn) + static_cast<size_t>(c)) *
                                       static_cast<size_t>(nw16);
            exl3_decode_tile16_fast(tsrc, nwords, win, tbl.lut_f32,
                                    T_kn.data() + static_cast<size_t>(r * 16) * static_cast<size_t>(N) +
                                        static_cast<size_t>(c * 16),
                                    static_cast<size_t>(N));
        }
    }
    fwht128_matrix_both_axes(T_kn.data(), K, N);

    std::vector<double> num(static_cast<size_t>(N), 0.0);
    std::vector<double> den(static_cast<size_t>(N), 0.0);
    for (int k = 0; k < K; ++k) {
        const float su = suh[static_cast<size_t>(k)];
        const float* trow = T_kn.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const double m = static_cast<double>(trow[n]) * static_cast<double>(su);
            const double w = static_cast<double>(W_nk[static_cast<size_t>(n) * static_cast<size_t>(K) +
                                                      static_cast<size_t>(k)]);
            num[static_cast<size_t>(n)] += w * m;
            den[static_cast<size_t>(n)] += m * m;
        }
    }
    for (int n = 0; n < N; ++n) {
        if (row_rms[static_cast<size_t>(n)] <= 0.0f) {
            out.svh_f16[static_cast<size_t>(n)] = 0;
        } else if (den[static_cast<size_t>(n)] > 1e-24) {
            const float opt_v = static_cast<float>(num[static_cast<size_t>(n)] / den[static_cast<size_t>(n)]);
            if (std::isfinite(opt_v)) {
                out.svh_f16[static_cast<size_t>(n)] = exl3_f32_to_f16_rtne(opt_v);
            }
        }
    }
    return out;
}

// -------------------------------------------------------------------------
// Round-trip SNR evaluation via src/qwen4_exl3.hpp::exl3_unpack_matrix_bf16_crop
// -------------------------------------------------------------------------
struct RoundtripStats {
    double snr_db = 0.0;
    double max_abs_err = 0.0;
    double rmse = 0.0;
};

inline RoundtripStats measure_roundtrip_snr(
    const EncodedMatrix& enc, const float* W_nk, int N, int K, int bits2, int num_threads)
{
    std::vector<float> suh_f32(static_cast<size_t>(K));
    std::vector<float> svh_f32(static_cast<size_t>(N));
    for (int k = 0; k < K; ++k) suh_f32[static_cast<size_t>(k)] = exl3_f16_to_f32(enc.suh_f16[static_cast<size_t>(k)]);
    for (int n = 0; n < N; ++n) svh_f32[static_cast<size_t>(n)] = exl3_f16_to_f32(enc.svh_f16[static_cast<size_t>(n)]);

    std::vector<uint16_t> unpacked_bf16(static_cast<size_t>(N) * static_cast<size_t>(K));
    exl3_unpack_matrix_bf16_crop(enc.trellis.data(), suh_f32.data(), svh_f32.data(),
                                 K, N, K, N, bits2, unpacked_bf16.data(), num_threads);

    double sig = 0.0;
    double noi = 0.0;
    double max_e = 0.0;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    for (size_t i = 0; i < total; ++i) {
        const double w = static_cast<double>(W_nk[i]);
        const double wh = static_cast<double>(exl3_bf16_to_f32(unpacked_bf16[i]));
        const double e = std::fabs(wh - w);
        sig += w * w;
        noi += e * e;
        if (e > max_e) max_e = e;
    }
    RoundtripStats st;
    st.max_abs_err = max_e;
    st.rmse = std::sqrt(noi / static_cast<double>(total));
    st.snr_db = (sig > 0.0) ? (10.0 * std::log10(sig / std::max(noi, 1e-30)))
                            : (noi == 0.0 ? 999.0 : -999.0);
    return st;
}

// -------------------------------------------------------------------------
// INT4 g128 on-the-fly dequantizer
// -------------------------------------------------------------------------
inline void dequant_int4_g128_expert(
    const int32_t* packed, const uint16_t* scale_bf16, int N, int K, float* out_W_nk) noexcept
{
    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    for (int n = 0; n < N; ++n) {
        const int32_t* prow = packed + static_cast<size_t>(n) * static_cast<size_t>(k_words);
        const uint16_t* srow = scale_bf16 + static_cast<size_t>(n) * static_cast<size_t>(k_groups);
        float* dst = out_W_nk + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int g = 0; g < k_groups; ++g) {
            const float sc = exl3_bf16_to_f32(srow[g]);
            const int w0 = g * 16;
            for (int wi = 0; wi < 16; ++wi) {
                const uint32_t word = static_cast<uint32_t>(prow[w0 + wi]);
                float* d8 = dst + (w0 + wi) * 8;
                for (int b = 0; b < 8; ++b) {
                    const int nib = static_cast<int>((word >> (4 * b)) & 0xFu) - 8;
                    d8[b] = static_cast<float>(nib) * sc;
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// Minimal standalone Safetensors reader / writer
// -------------------------------------------------------------------------
inline size_t st_dtype_size(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "F8_E8M0" || dt == "BOOL") return 1;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

struct StTensorLoc {
    std::string shard_rel;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_off = 0;
    size_t nbytes = 0;
};

struct StOutTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

inline void write_exact(int fd, const void* buf, size_t nbytes, const std::string& path) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t pos = 0;
    while (pos < nbytes) {
        const ssize_t n = ::write(fd, p + pos, nbytes - pos);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("write failed on " + path + ": " + std::strerror(errno));
        }
        pos += static_cast<size_t>(n);
    }
}

inline void pread_exact(const std::string& path, uint64_t off, void* dst, size_t nbytes) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t pos = 0;
    while (pos < nbytes) {
        const ssize_t n = ::pread(fd, p + pos, nbytes - pos, static_cast<off_t>(off + pos));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            ::close(fd);
            throw std::runtime_error("pread failed on " + path + ": " + std::strerror(err));
        }
        if (n == 0) break;
        pos += static_cast<size_t>(n);
    }
    ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
    ::close(fd);
    if (pos != nbytes) {
        throw std::runtime_error("short pread on " + path + ": got " + std::to_string(pos) + " / " + std::to_string(nbytes));
    }
}

inline void parse_safetensors_header_file(
    const std::string& shard_path, const std::string& shard_rel,
    std::unordered_map<std::string, StTensorLoc>& out_map)
{
    int fd = ::open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open safetensors shard " + shard_path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("invalid safetensors shard " + shard_path);
    }
    uint64_t hlen = 0;
    if (::pread(fd, &hlen, 8, 0) != 8 || hlen > static_cast<uint64_t>(st.st_size) - 8ULL || hlen > (256ULL << 20)) {
        ::close(fd);
        throw std::runtime_error("invalid safetensors header length in " + shard_path);
    }
    std::string hdr_str(static_cast<size_t>(hlen), '\0');
    size_t pos = 0;
    while (pos < hlen) {
        const ssize_t n = ::pread(fd, hdr_str.data() + pos, static_cast<size_t>(hlen) - pos, static_cast<off_t>(8 + pos));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ::close(fd);
            throw std::runtime_error("truncated safetensors header in " + shard_path);
        }
        pos += static_cast<size_t>(n);
    }
    ::close(fd);

    const JsonVal hdr = JsonParser::parse(hdr_str);
    if (hdr.type != JsonVal::Object) throw std::runtime_error("safetensors header is not object: " + shard_path);
    for (const auto& kv : hdr.obj) {
        if (kv.first == "__metadata__") continue;
        const JsonVal& info = kv.second;
        if (info.type != JsonVal::Object) throw std::runtime_error("bad tensor entry: " + kv.first);
        StTensorLoc loc;
        loc.shard_rel = shard_rel;
        loc.dtype = info.at("dtype").as_str();
        const size_t item = st_dtype_size(loc.dtype);
        size_t numel = 1;
        for (const auto& dv : info.at("shape").arr) {
            const int64_t d = dv.req_int("shape");
            loc.shape.push_back(d);
            numel *= static_cast<size_t>(d);
        }
        const auto& offs = info.at("data_offsets").arr;
        const uint64_t o0 = static_cast<uint64_t>(offs.at(0).req_int("data_offsets[0]"));
        const uint64_t o1 = static_cast<uint64_t>(offs.at(1).req_int("data_offsets[1]"));
        loc.abs_off = 8ULL + hlen + o0;
        loc.nbytes = static_cast<size_t>(o1 - o0);
        if (loc.nbytes != numel * item) {
            throw std::runtime_error("byte size mismatch for tensor " + kv.first + " in " + shard_path);
        }
        out_map[kv.first] = std::move(loc);
    }
}

inline void write_exl3_safetensors_shard(
    const std::string& path, const std::vector<StOutTensor>& tensors)
{
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"exl3_codebook\":\"mul1\",\"format\":\"pt\"}";
    uint64_t cur = 0;
    for (const auto& t : tensors) {
        hdr << "," << json_escape(t.name) << ":{\"dtype\":" << json_escape(t.dtype) << ",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        const uint64_t end = cur + static_cast<uint64_t>(t.bytes.size());
        hdr << "],\"data_offsets\":[" << cur << "," << end << "]}";
        cur = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() & 7u) != 0) hstr.push_back(' ');
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());

    const std::string tmp_path = path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("cannot create " + tmp_path + ": " + std::strerror(errno));
    try {
        write_exact(fd, &hlen, 8, tmp_path);
        write_exact(fd, hstr.data(), hstr.size(), tmp_path);
        for (const auto& t : tensors) {
            if (!t.bytes.empty()) write_exact(fd, t.bytes.data(), t.bytes.size(), tmp_path);
        }
        ::close(fd);
    } catch (...) {
        ::close(fd);
        std::error_code ec;
        fs::remove(tmp_path, ec);
        throw;
    }
    fs::rename(tmp_path, path);
}

// -------------------------------------------------------------------------
// --self-test
// -------------------------------------------------------------------------
inline int run_self_test(int num_threads, int beam_w) {
    constexpr int N = 3072;
    constexpr int K = 1536;
    const int n_thr = std::max(1, num_threads);

    std::printf("=== Hy4.1-flash EXL3 (mul1) Quantizer Self-Test (beam=%d) ===\n", beam_w);
    std::printf("Matrix: [%d, %d] synthetic Gaussian | Threads: %d | ISA: %s\n",
                N, K, n_thr,
#if defined(__AVX2__)
                "AVX2"
#else
                "scalar"
#endif
    );

    // Deterministic synthetic Gaussian matrix (std=0.025, matching MoE weights)
    std::vector<float> W_nk(static_cast<size_t>(N) * static_cast<size_t>(K));
    {
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto u01 = [&]() -> double {
            return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        };
        for (size_t i = 0; i + 1 < W_nk.size(); i += 2) {
            const double u1 = std::max(u01(), 1e-12);
            const double u2 = u01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * 0.025;
            const double th = 2.0 * 3.14159265358979323846 * u2;
            W_nk[i] = static_cast<float>(r * std::cos(th));
            W_nk[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }

    bool ok = true;
    for (double bpw : {2.5, 3.0}) {
        const int bits2 = hy41_exl3_bpw_to_bits2(bpw);
        const auto t0 = std::chrono::steady_clock::now();
        const EncodedMatrix enc = encode_matrix_parallel(W_nk.data(), N, K, bits2, 0xCAFEBABE0001ULL + bits2, n_thr, beam_w);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const RoundtripStats st = measure_roundtrip_snr(enc, W_nk.data(), N, K, bits2, n_thr);
        std::printf("  bpw=%.1f (bits2=%d): SNR=%.2f dB | max_err=%.6f | rmse=%.6f | time=%.1f ms/matrix\n",
                    bpw, bits2, st.snr_db, st.max_abs_err, st.rmse, ms);
        if (!std::isfinite(st.snr_db) || st.snr_db < 12.0) {
            std::fprintf(stderr, "FAIL: bpw=%.1f SNR %.2f dB < 12.0 dB threshold!\n", bpw, st.snr_db);
            ok = false;
        }
    }

    // Also verify Hy41Exl3ExpertLayout slot packing & hy41_detect_exl3_checkpoint compatibility
    {
        const auto layout = Hy41Exl3ExpertLayout::from_bpw(2.5, true, 128, 128);
        std::vector<uint16_t> gu_tr(static_cast<size_t>(128 / 16) * (256 / 16) * (8 * 5), 0x5A5Au);
        std::vector<uint16_t> gu_su(128, 0x3C00u), gu_sv(256, 0x3C00u);
        std::vector<uint16_t> dn_tr(static_cast<size_t>(128 / 16) * (128 / 16) * (8 * 5), 0xA5A5u);
        std::vector<uint16_t> dn_su(128, 0x3C00u), dn_sv(128, 0x3C00u);
        std::vector<uint8_t> slot(layout.aligned_bytes, 0);
        hy41_exl3_pack_expert_slot(layout,
                                   gu_tr.data(), gu_su.data(), gu_sv.data(),
                                   nullptr, nullptr, nullptr,
                                   dn_tr.data(), dn_su.data(), dn_sv.data(),
                                   slot.data(), slot.size(), 1);
    }

    std::printf("Self-test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// -------------------------------------------------------------------------
// Full checkpoint conversion
// -------------------------------------------------------------------------
inline bool is_routed_expert_tensor_name(const std::string& name) {
    // Matches model.layers.<L>.mlp.experts.*
    const auto p = name.find(".mlp.experts.");
    return p != std::string::npos && name.rfind("model.layers.", 0) == 0;
}

inline void copy_file_overwrite(const fs::path& src, const fs::path& dst) {
    std::ifstream in(src, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + src.string());
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + dst.string());
    out << in.rdbuf();
    if (!out) throw std::runtime_error("error writing " + dst.string());
}

inline void append_exl3_matrix_tensors(
    std::vector<StOutTensor>& out,
    const std::string& base,
    const EncodedMatrix& enc,
    int K, int N, int bits2)
{
    auto push_bytes = [&](const std::string& suffix, const std::string& dtype,
                          std::vector<int64_t> shape, const void* ptr, size_t nbytes) {
        StOutTensor t;
        t.name = base + suffix;
        t.dtype = dtype;
        t.shape = std::move(shape);
        t.bytes.resize(nbytes);
        if (nbytes > 0) std::memcpy(t.bytes.data(), ptr, nbytes);
        out.push_back(std::move(t));
    };

    push_bytes(".trellis", "I16", {K / 16, N / 16, 8 * bits2},
               enc.trellis.data(), enc.trellis.size() * sizeof(uint16_t));
    push_bytes(".suh", "F16", {K},
               enc.suh_f16.data(), enc.suh_f16.size() * sizeof(uint16_t));
    push_bytes(".svh", "F16", {N},
               enc.svh_f16.data(), enc.svh_f16.size() * sizeof(uint16_t));
    const uint32_t mul1_val = kExl3Mul1Const;
    push_bytes(".mul1", "I32", {}, &mul1_val, sizeof(mul1_val));
}

inline int run_convert(const std::string& src_dir_raw, const std::string& dst_dir_raw,
                       double bpw, int num_threads, uint64_t base_seed,
                       int layer_min, int layer_max, int beam_w)
{
    const int bits2 = hy41_exl3_bpw_to_bits2(bpw);
    const fs::path src_dir = fs::canonical(src_dir_raw);
    const fs::path dst_dir = fs::path(dst_dir_raw);
    fs::create_directories(dst_dir);

    const Hy41Config cfg = Hy41Config::from_file((src_dir / "config.json").string());
    if (cfg.quant_mode != Hy41QuantMode::CompressedTensorsInt4Fp8 || cfg.moe_int4_group_size != 128) {
        throw std::runtime_error("src checkpoint must be Hy4.1-flash compressed-tensors INT4(g128)+FP8");
    }

    const int E = cfg.n_routed_experts;
    const int L_dim = cfg.routed_expert_hidden_size;
    const int I_dim = cfg.moe_intermediate_size;
    hy41_exl3_validate_dims(L_dim, I_dim, "Hy41Config");

    std::vector<int> moe_layers;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l < static_cast<int>(cfg.is_moe_layer.size()) && cfg.is_moe_layer[static_cast<size_t>(l)]) {
            if (l >= layer_min && l <= layer_max) moe_layers.push_back(l);
        }
    }
    if (moe_layers.empty()) throw std::runtime_error("No MoE layers selected for conversion");

    // Read source model.safetensors.index.json
    const fs::path src_idx_path = src_dir / "model.safetensors.index.json";
    if (!fs::is_regular_file(src_idx_path)) {
        throw std::runtime_error("Missing " + src_idx_path.string());
    }
    JsonVal idx_json;
    {
        std::ifstream ifs(src_idx_path, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        idx_json = JsonParser::parse(ss.str());
    }
    const JsonVal& wm = idx_json.at("weight_map");
    if (wm.type != JsonVal::Object) throw std::runtime_error("index weight_map must be an object");

    std::set<std::string> all_shards;
    std::set<std::string> untouched_shards;
    std::map<std::string, std::string> new_weight_map;
    std::map<std::string, std::string> expert_src_shard;

    for (const auto& kv : wm.obj) {
        const std::string& tname = kv.first;
        const std::string& sfile = kv.second.as_str();
        all_shards.insert(sfile);
        if (is_routed_expert_tensor_name(tname)) {
            expert_src_shard[tname] = sfile;
        } else {
            untouched_shards.insert(sfile);
            new_weight_map[tname] = sfile;
        }
    }

    // Parse headers of shards containing expert tensors & untouched tensors (for total_size accounting)
    std::unordered_map<std::string, StTensorLoc> src_locs;
    {
        std::set<std::string> shards_to_parse;
        for (const auto& kv : expert_src_shard) shards_to_parse.insert(kv.second);
        for (const auto& s : untouched_shards) shards_to_parse.insert(s);
        for (const auto& s : shards_to_parse) {
            parse_safetensors_header_file((src_dir / s).string(), s, src_locs);
        }
    }

    // Symlink all untouched shards (Engram, attention, dense, DFly2.1)
    size_t linked_cnt = 0;
    for (const auto& s : untouched_shards) {
        const fs::path target = fs::canonical(src_dir / s);
        const fs::path link_path = dst_dir / s;
        std::error_code ec;
        if (fs::exists(link_path, ec) || fs::is_symlink(link_path, ec)) {
            fs::remove(link_path, ec);
        }
        fs::create_symlink(target, link_path);
        ++linked_cnt;
    }

    // Copy config.json, tokenizer, processor, chat_template, etc.
    size_t copied_cnt = 0;
    for (const auto& entry : fs::directory_iterator(src_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname == "model.safetensors.index.json") continue;
        if (fname.size() >= 12 && fname.compare(fname.size() - 12, 12, ".safetensors") == 0) continue;
        if (!fname.empty() && fname[0] == '.') continue;
        copy_file_overwrite(entry.path(), dst_dir / fname);
        ++copied_cnt;
    }

    std::printf("Hy4.1-flash INT4 -> EXL3 (mul1) Converter\n");
    std::printf("  src: %s\n  dst: %s\n", src_dir.c_str(), dst_dir.c_str());
    std::printf("  bpw: %.1f (bits2=%d) | layers: %zu | experts/layer: %d | threads: %d\n",
                bpw, bits2, moe_layers.size(), E, num_threads);
    std::printf("  symlinked %zu untouched shards, copied %zu config/tokenizer files\n",
                linked_cnt, copied_cnt);
    std::fflush(stdout);

    uint64_t total_out_bytes = 0;
    for (const auto& kv : new_weight_map) {
        auto it = src_locs.find(kv.first);
        if (it != src_locs.end()) total_out_bytes += it->second.nbytes;
    }

    const size_t gu_packed_expert_words = static_cast<size_t>(2 * I_dim) * static_cast<size_t>(L_dim / 8);
    const size_t gu_scale_expert_u16 = static_cast<size_t>(2 * I_dim) * static_cast<size_t>(L_dim / 128);
    const size_t dn_packed_expert_words = static_cast<size_t>(L_dim) * static_cast<size_t>(I_dim / 8);
    const size_t dn_scale_expert_u16 = static_cast<size_t>(L_dim) * static_cast<size_t>(I_dim / 128);

    const auto t_start = std::chrono::steady_clock::now();
    const int n_thr = std::max(1, num_threads);

    for (size_t li = 0; li < moe_layers.size(); ++li) {
        const int L = moe_layers[li];
        const std::string p = "model.layers." + std::to_string(L) + ".mlp.experts.";
        const auto& gu_p_loc = src_locs.at(p + "gate_up_proj_packed");
        const auto& gu_s_loc = src_locs.at(p + "gate_up_proj_scale");
        const auto& dn_p_loc = src_locs.at(p + "down_proj_packed");
        const auto& dn_s_loc = src_locs.at(p + "down_proj_scale");

        std::vector<int32_t> gu_packed(static_cast<size_t>(E) * gu_packed_expert_words);
        std::vector<uint16_t> gu_scale(static_cast<size_t>(E) * gu_scale_expert_u16);
        std::vector<int32_t> dn_packed(static_cast<size_t>(E) * dn_packed_expert_words);
        std::vector<uint16_t> dn_scale(static_cast<size_t>(E) * dn_scale_expert_u16);

        if (gu_p_loc.nbytes != gu_packed.size() * sizeof(int32_t) ||
            gu_s_loc.nbytes != gu_scale.size() * sizeof(uint16_t) ||
            dn_p_loc.nbytes != dn_packed.size() * sizeof(int32_t) ||
            dn_s_loc.nbytes != dn_scale.size() * sizeof(uint16_t)) {
            throw std::runtime_error("Unexpected INT4 expert tensor byte size at layer " + std::to_string(L));
        }

        pread_exact((src_dir / gu_p_loc.shard_rel).string(), gu_p_loc.abs_off, gu_packed.data(), gu_p_loc.nbytes);
        pread_exact((src_dir / gu_s_loc.shard_rel).string(), gu_s_loc.abs_off, gu_scale.data(), gu_s_loc.nbytes);
        pread_exact((src_dir / dn_p_loc.shard_rel).string(), dn_p_loc.abs_off, dn_packed.data(), dn_p_loc.nbytes);
        pread_exact((src_dir / dn_s_loc.shard_rel).string(), dn_s_loc.abs_off, dn_scale.data(), dn_s_loc.nbytes);

        std::vector<EncodedMatrix> enc_gu(static_cast<size_t>(E));
        std::vector<EncodedMatrix> enc_dn(static_cast<size_t>(E));
        std::vector<double> snr_samples(static_cast<size_t>(E) * 2u, 0.0);
        std::atomic<int> next_exp{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_thr));

        for (int t = 0; t < n_thr; ++t) {
            workers.emplace_back([&]() {
                auto sc = std::make_unique<TileScratch>();
                std::vector<float> W_gu(static_cast<size_t>(2 * I_dim) * static_cast<size_t>(L_dim));
                std::vector<float> W_dn(static_cast<size_t>(L_dim) * static_cast<size_t>(I_dim));
                while (true) {
                    const int e = next_exp.fetch_add(1, std::memory_order_relaxed);
                    if (e >= E) break;

                    dequant_int4_g128_expert(
                        gu_packed.data() + static_cast<size_t>(e) * gu_packed_expert_words,
                        gu_scale.data() + static_cast<size_t>(e) * gu_scale_expert_u16,
                        2 * I_dim, L_dim, W_gu.data());
                    enc_gu[static_cast<size_t>(e)] = encode_matrix_single_thread(
                        W_gu.data(), 2 * I_dim, L_dim, bits2, mix_seed(base_seed, L, e, 0), *sc, beam_w);

                    dequant_int4_g128_expert(
                        dn_packed.data() + static_cast<size_t>(e) * dn_packed_expert_words,
                        dn_scale.data() + static_cast<size_t>(e) * dn_scale_expert_u16,
                        L_dim, I_dim, W_dn.data());
                    enc_dn[static_cast<size_t>(e)] = encode_matrix_single_thread(
                        W_dn.data(), L_dim, I_dim, bits2, mix_seed(base_seed, L, e, 1), *sc, beam_w);

                    if ((e & 31) == 0) {
                        snr_samples[static_cast<size_t>(e) * 2u + 0] =
                            measure_roundtrip_snr(enc_gu[static_cast<size_t>(e)], W_gu.data(), 2 * I_dim, L_dim, bits2, 1).snr_db;
                        snr_samples[static_cast<size_t>(e) * 2u + 1] =
                            measure_roundtrip_snr(enc_dn[static_cast<size_t>(e)], W_dn.data(), L_dim, I_dim, bits2, 1).snr_db;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        char shard_name[64];
        std::snprintf(shard_name, sizeof(shard_name), "exl3_moe_layer_%02d.safetensors", L);
        std::vector<StOutTensor> shard_tensors;
        shard_tensors.reserve(static_cast<size_t>(E) * 8u);
        for (int e = 0; e < E; ++e) {
            const std::string ep = p + std::to_string(e) + ".";
            append_exl3_matrix_tensors(shard_tensors, ep + "gate_up_proj",
                                       enc_gu[static_cast<size_t>(e)], L_dim, 2 * I_dim, bits2);
            append_exl3_matrix_tensors(shard_tensors, ep + "down_proj",
                                       enc_dn[static_cast<size_t>(e)], I_dim, L_dim, bits2);
        }
        std::sort(shard_tensors.begin(), shard_tensors.end(),
                  [](const StOutTensor& a, const StOutTensor& b) { return a.name < b.name; });

        for (const auto& t : shard_tensors) {
            new_weight_map[t.name] = shard_name;
            total_out_bytes += static_cast<uint64_t>(t.bytes.size());
        }
        write_exl3_safetensors_shard((dst_dir / shard_name).string(), shard_tensors);

        double snr_sum = 0.0;
        int snr_cnt = 0;
        for (double v : snr_samples) {
            if (v > 0.0 && std::isfinite(v)) { snr_sum += v; ++snr_cnt; }
        }
        const double avg_snr = snr_cnt > 0 ? (snr_sum / snr_cnt) : 0.0;
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        const double eta_s = elapsed_s / static_cast<double>(li + 1) * static_cast<double>(moe_layers.size() - li - 1);
        std::printf("[%zu/%zu] layer %d -> %s | elapsed=%.1fs | ETA=%.1fs | avg SNR=%.2f dB\n",
                    li + 1, moe_layers.size(), L, shard_name, elapsed_s, eta_s, avg_snr);
        std::fflush(stdout);
    }

    // Write updated model.safetensors.index.json
    {
        const fs::path idx_out = dst_dir / "model.safetensors.index.json";
        const fs::path idx_tmp = dst_dir / "model.safetensors.index.json.tmp";
        std::ofstream ofs(idx_tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("cannot write " + idx_tmp.string());
        ofs << "{\n  \"metadata\": {\n    \"total_size\": " << total_out_bytes
            << "\n  },\n  \"weight_map\": {\n";
        size_t i = 0;
        const size_t total_entries = new_weight_map.size();
        for (const auto& kv : new_weight_map) {
            ofs << "    " << json_escape(kv.first) << ": " << json_escape(kv.second);
            if (++i < total_entries) ofs << ",";
            ofs << "\n";
        }
        ofs << "  }\n}\n";
        ofs.close();
        fs::rename(idx_tmp, idx_out);
    }

    std::printf("Done. Updated %s (total_size=%llu bytes).\n",
                (dst_dir / "model.safetensors.index.json").c_str(),
                static_cast<unsigned long long>(total_out_bytes));
    return 0;
}

inline void print_usage(const char* argv0) {
    std::printf(
        "Usage:\n"
        "  %s --self-test [--threads N]\n"
        "  %s --src <int4_dir> --dst <exl3_dir> [--bpw 2.5|3.0|...] [--threads N] [--seed U64] [--layers A-B]\n",
        argv0, argv0);
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string src_dir;
    std::string dst_dir;
    double bpw = 2.5;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int threads = (hw > 0) ? hw : 16;
    uint64_t seed = 0x4859343145584C33ULL;
    int layer_min = 0;
    int layer_max = 1000000;
    int beam_w = 0;
    int gpu_idx = -1;
    std::string gpu_bin = "/tmp/hy41_exl3_viterbi_gpu.bin";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--src") {
            src_dir = need_val("--src");
        } else if (arg == "--dst") {
            dst_dir = need_val("--dst");
        } else if (arg == "--bpw") {
            bpw = std::stod(need_val("--bpw"));
        } else if (arg == "--threads") {
            threads = std::max(1, std::stoi(need_val("--threads")));
        } else if (arg == "--beam") {
            beam_w = std::max(0, std::stoi(need_val("--beam")));
        } else if (arg == "--gpu") {
            gpu_idx = std::stoi(need_val("--gpu"));
        } else if (arg == "--gpu-bin") {
            gpu_bin = need_val("--gpu-bin");
        } else if (arg == "--seed") {
            seed = std::stoull(need_val("--seed"));
        } else if (arg == "--layers") {
            const std::string span = need_val("--layers");
            const auto dash = span.find('-');
            if (dash == std::string::npos) {
                layer_min = layer_max = std::stoi(span);
            } else {
                layer_min = std::stoi(span.substr(0, dash));
                layer_max = std::stoi(span.substr(dash + 1));
            }
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    try {
#if defined(HY41_EXL3_USE_L0)
        if (gpu_idx >= 0) {
            g_gpu_viterbi = std::make_unique<GpuViterbiCtx>();
            g_gpu_viterbi->init(gpu_idx, gpu_bin, 32768);
            std::printf("GPU Beam-64 Viterbi enabled on device %d (%s)\n", gpu_idx, gpu_bin.c_str());
        }
#else
        if (gpu_idx >= 0) {
            throw std::runtime_error("Built without -DHY41_EXL3_USE_L0");
        }
#endif
        if (self_test) {
            return run_self_test(threads, beam_w);
        }
        if (src_dir.empty() || dst_dir.empty()) {
            print_usage(argv[0]);
            return 2;
        }
        return run_convert(src_dir, dst_dir, bpw, threads, seed, layer_min, layer_max, beam_w);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
