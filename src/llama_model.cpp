// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "llama_model.hpp"
#include "host_prefix_nvme.hpp"
#include "llama_inkling2_exl3_helpers.hpp"
#include "loader_common.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace xe2 {

namespace {

struct StagingBuf {
    L0Runtime& l0;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& l0_, size_t init_cap) : l0(l0_), cap(init_cap) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(cap, 64));
    }
    void ensure(size_t need) {
        if (need <= cap) return;
        ptr = static_cast<uint8_t*>(l0.alloc_host(need, 64));
        cap = need;
    }
};

void h2d_chunked(L0Runtime& l0, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 32ULL << 20;
    const uint8_t* sp = static_cast<const uint8_t*>(src_host);
    uint8_t* dp = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t len = std::min(kChunk, nbytes - off);
        l0.h2d(dp + off, sp + off, len);
        l0.sync();
        off += len;
    }
}

void* upload_raw(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                 const char* expected_dtype, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (expected_dtype && tv.dtype != expected_dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + expected_dtype + ", got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (tv.nbytes >= (32ULL << 20)) {
        SafetensorsStore::H2DStream stream(l0);
        stream.upload(st, tv, dev);
    } else {
        l0.h2d(dev, tv.data, tv.nbytes);
    }
    return dev;
}

void* upload_bf16_or_f16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                         size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    if (tv.dtype == "BF16") {
        void* dev = l0.alloc_device(tv.nbytes, 64);
        if (tv.nbytes >= (32ULL << 20)) {
            SafetensorsStore::H2DStream stream(l0);
            stream.upload(st, tv, dev);
        } else {
            l0.h2d(dev, tv.data, tv.nbytes);
        }
        return dev;
    }
    if (tv.dtype == "F16") {
        std::vector<uint16_t> bf16(expected_elems);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
        }
        void* dev = l0.alloc_device(expected_elems * sizeof(uint16_t), 64);
        h2d_chunked(l0, dev, bf16.data(), expected_elems * sizeof(uint16_t));
        return dev;
    }
    throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                             ": expected BF16 or F16, got " + tv.dtype);
}

std::vector<uint16_t> exl3_read_f16_vec(const SafetensorsStore& st, const std::string& key,
                                        size_t expected_elems) {
    const auto& tv = st.get(key);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed EXL3 scale element count mismatch for " + key +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    std::vector<uint16_t> out(expected_elems);
    if (tv.dtype == "F16") {
        std::memcpy(out.data(), tv.data, expected_elems * sizeof(uint16_t));
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            out[i] = exl3_f32_to_f16(exl3_bf16_to_f32(src[i]));
        }
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            out[i] = exl3_f32_to_f16(src[i]);
        }
    } else {
        throw std::runtime_error("Fail-closed EXL3 scale unsupported dtype '" + tv.dtype + "' at " + key);
    }
    return out;
}

LlamaPackedLinear load_exl3_linear(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                   const std::vector<std::string>& prefixes,
                                   int expected_K, int expected_N, int num_threads) {
    if ((expected_K & 127) != 0 || (expected_N & 127) != 0) {
        throw std::runtime_error("Fail-closed EXL3 linear requires K and N multiples of 128 (got K=" +
                                 std::to_string(expected_K) + ", N=" + std::to_string(expected_N) + ")");
    }
    std::vector<Exl3HostPart> host_parts;
    host_parts.reserve(prefixes.size());
    int col_off = 0;
    for (const auto& pfx : prefixes) {
        const auto& meta = ecfg.require_exl3_mul1(pfx);
        if (st.has(pfx + ".mul1")) {
            const auto& m1 = st.get(pfx + ".mul1");
            if (m1.dtype != "I32" || m1.nbytes != 4) {
                throw std::runtime_error("Fail-closed EXL3 invalid .mul1 tensor at " + pfx);
            }
            uint32_t mult = 0;
            std::memcpy(&mult, m1.data, 4);
            if (mult != kExl3Mul1Const) {
                throw std::runtime_error("Fail-closed EXL3 unsupported mul1 multiplier at " + pfx);
            }
        }
        const auto& tr = st.get(pfx + ".trellis");
        if (tr.dtype != "I16" || tr.shape.size() != 3) {
            throw std::runtime_error("Fail-closed EXL3 invalid .trellis tensor at " + pfx);
        }
        const int part_K = (int)tr.shape[0] * 16;
        const int part_N = (int)tr.shape[1] * 16;
        const int nw16   = (int)tr.shape[2];
        if (part_K != expected_K || (part_N & 127) != 0 || nw16 != 8 * meta.bits2) {
            throw std::runtime_error("Fail-closed EXL3 .trellis geometry/bitrate mismatch at " + pfx +
                                     " (K=" + std::to_string(part_K) + ", N=" + std::to_string(part_N) +
                                     ", nw16=" + std::to_string(nw16) + ", bits2=" + std::to_string(meta.bits2) + ")");
        }
        Exl3HostPart hp;
        hp.bits2 = meta.bits2;
        hp.K = part_K;
        hp.N = part_N;
        hp.col_offset = col_off;
        hp.suh = exl3_read_f16_vec(st, pfx + ".suh", (size_t)part_K);
        hp.svh = exl3_read_f16_vec(st, pfx + ".svh", (size_t)part_N);
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr.data), part_K, part_N, meta.bits2,
                            hp.w_pack, num_threads);
        col_off += part_N;
        host_parts.push_back(std::move(hp));
    }
    if (col_off != expected_N) {
        throw std::runtime_error("Fail-closed EXL3 total N mismatch in " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) +
                                 ", got " + std::to_string(col_off));
    }

    auto fused = exl3_fuse_host_parts(std::move(host_parts));

    LlamaPackedLinear out;
    out.is_exl3 = true;
    out.K = expected_K;
    out.N = expected_N;
    out.exl3_parts.reserve(fused.size());
    for (const auto& hp : fused) {
        LlamaExl3Part dp;
        dp.base.bits2 = hp.bits2;
        dp.base.K = hp.K;
        dp.base.N = hp.N;
        dp.base.col_offset = hp.col_offset;
        dp.reuse_prev_suh = hp.reuse_prev_suh;
        const size_t w_bytes = hp.w_pack.size() * sizeof(uint32_t);
        const size_t suh_bytes = hp.suh.size() * sizeof(uint16_t);
        const size_t svh_bytes = hp.svh.size() * sizeof(uint16_t);
        dp.base.w_pack = l0.alloc_device(w_bytes, 64);
        dp.base.suh    = l0.alloc_device(suh_bytes, 64);
        dp.base.svh    = l0.alloc_device(svh_bytes, 64);
        h2d_chunked(l0, dp.base.w_pack, hp.w_pack.data(), w_bytes);
        h2d_chunked(l0, dp.base.suh,    hp.suh.data(),    suh_bytes);
        h2d_chunked(l0, dp.base.svh,    hp.svh.data(),    svh_bytes);
        out.exl3_parts.push_back(dp);
    }
    return out;
}

LlamaPackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                                    const std::vector<std::string>& prefixes, int had_block,
                                    int expected_K, int expected_N) {
    int K = 0, N_tot = 0;
    bool any_bc = false;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
        const TensorView* bc;
        int N;
    };
    std::vector<Part> parts;
    for (const auto& pfx : prefixes) {
        const auto& q = st.get(pfx + ".q_pack");
        const auto& u = st.get(pfx + ".u_pack");
        const auto& d = st.get(pfx + ".d_row");
        if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0) {
            throw std::runtime_error("Fail-closed invalid q_pack format for " + pfx);
        }
        int pk = (int)q.shape[0] * 8;
        int pn = (int)q.shape[1];
        if (pk % had_block != 0) {
            throw std::runtime_error("Fail-closed K not divisible by had_block for " + pfx);
        }
        check_tensor(q, pfx + ".q_pack", "I32", {pk / 8, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {pk / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});
        const TensorView* bc = nullptr;
        if (st.has(pfx + ".bias_corr")) {
            bc = &st.get(pfx + ".bias_corr");
            check_tensor(*bc, pfx + ".bias_corr", "F32", {pn});
            any_bc = true;
        }
        if (K == 0) K = pk;
        else if (K != pk) throw std::runtime_error("K mismatch in fused linear " + pfx);
        N_tot += pn;
        parts.push_back({&q, &u, &d, bc, pn});
    }
    if (K != expected_K || N_tot != expected_N) {
        throw std::runtime_error("Fail-closed (K,N) mismatch in " + prefixes[0] +
                                 ": expected (" + std::to_string(expected_K) + "," + std::to_string(expected_N) +
                                 "), got (" + std::to_string(K) + "," + std::to_string(N_tot) + ")");
    }

    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t d_bytes = (size_t)N_tot * sizeof(float);

    LlamaPackedLinear out;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    if (any_bc) out.bias_corr = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1) {
        l0.h2d(out.q_pack, parts[0].q->data, q_bytes);
        l0.h2d(out.u_pack, parts[0].u->data, u_bytes);
        l0.h2d(out.d_row,  parts[0].d->data, d_bytes);
        if (any_bc) l0.h2d(out.bias_corr, parts[0].bc->data, d_bytes);
        return out;
    }

    size_t stage_bytes = q_bytes + u_bytes + d_bytes + (any_bc ? d_bytes : 0);
    stage.ensure(stage_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);
    float*   b_dst = any_bc ? reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes + d_bytes) : nullptr;
    if (any_bc) std::memset(b_dst, 0, d_bytes);

    int col_off = 0;
    for (const auto& pt : parts) {
        const int32_t* qs = reinterpret_cast<const int32_t*>(pt.q->data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_dst + (size_t)r * N_tot + col_off, qs + (size_t)r * pt.N, (size_t)pt.N * sizeof(int32_t));
        }
        const int16_t* us = reinterpret_cast<const int16_t*>(pt.u->data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_dst + (size_t)r * N_tot + col_off, us + (size_t)r * pt.N, (size_t)pt.N * sizeof(int16_t));
        }
        std::memcpy(d_dst + col_off, pt.d->data, (size_t)pt.N * sizeof(float));
        if (any_bc && pt.bc) {
            std::memcpy(b_dst + col_off, pt.bc->data, (size_t)pt.N * sizeof(float));
        }
        col_off += pt.N;
    }

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    if (any_bc) l0.h2d(out.bias_corr, b_dst, d_bytes);
    l0.sync();
    return out;
}

bool llama_is_slm_attn(const L0Runtime& rt, ze_kernel_handle_t k) {
    if (!k) return false;
    auto it = rt.kernel_names_.find(k);
    return it != rt.kernel_names_.end() && it->second.rfind("attn_gqa_slm_", 0) == 0;
}

uint64_t llama_fnv1a64(const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct LlamaXeFitqSlot {
    L0Runtime* l0 = nullptr;
    XeFitqV4Linear w;
    void* d_suh_bf16 = nullptr;
    size_t suh_bf16_bytes = 0;
    uint64_t suh_hash = 0;

    LlamaXeFitqSlot() = default;
    ~LlamaXeFitqSlot() noexcept { release(); }
    LlamaXeFitqSlot(const LlamaXeFitqSlot&) = delete;
    LlamaXeFitqSlot& operator=(const LlamaXeFitqSlot&) = delete;
    LlamaXeFitqSlot(LlamaXeFitqSlot&& o) noexcept
        : l0(o.l0), w(std::move(o.w)), d_suh_bf16(o.d_suh_bf16),
          suh_bf16_bytes(o.suh_bf16_bytes), suh_hash(o.suh_hash) {
        o.l0 = nullptr;
        o.d_suh_bf16 = nullptr;
        o.suh_bf16_bytes = 0;
        o.suh_hash = 0;
    }
    LlamaXeFitqSlot& operator=(LlamaXeFitqSlot&& o) noexcept {
        if (this != &o) {
            release();
            l0 = o.l0; w = std::move(o.w);
            d_suh_bf16 = o.d_suh_bf16; suh_bf16_bytes = o.suh_bf16_bytes; suh_hash = o.suh_hash;
            o.l0 = nullptr; o.d_suh_bf16 = nullptr; o.suh_bf16_bytes = 0; o.suh_hash = 0;
        }
        return *this;
    }

    bool valid() const noexcept { return w.valid(); }
    size_t total_vram_bytes() const noexcept { return w.total_vram_bytes() + suh_bf16_bytes; }

    void release() noexcept {
        if (l0 && d_suh_bf16) {
            try { l0->free_device(d_suh_bf16, suh_bf16_bytes); } catch (...) {}
            d_suh_bf16 = nullptr;
            suh_bf16_bytes = 0;
        }
        l0 = nullptr;
        w.release();
    }

    void load(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
              const std::string& prefix, const XeFitqV4ShardSpec& shard = {},
              XeFitqV4HMode h_in_mode = XeFitqV4HMode::H16) {
        LlamaXeFitqSlot tmp;
        tmp.l0 = &rt;
        tmp.w.load(rt, st, stream, prefix, shard, h_in_mode);

        const std::string hdr_key = XeFitqV4Linear::find_header_key(st, prefix);
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        const uint32_t k_pad = tmp.w.hdr.k_pad;
        std::vector<uint16_t> suh_bf16(k_pad, 0x3F80u);
        if (tmp.w.hdr.used_fp16_sq()) {
            const std::string sk = st.has(stem + ".suh_f16") ? (stem + ".suh_f16") : (stem + ".suh");
            std::vector<uint16_t> full_suh(tmp.w.slice.full_k_pad);
            st.read_tensor(st.get(sk), full_suh.data());
            for (uint32_t i = 0; i < k_pad; ++i) {
                suh_bf16[i] = exl3_f32_to_bf16_rtne(xefitq_v4_fp16_to_f32(full_suh[tmp.w.slice.col_begin + i]));
            }
        } else {
            const std::string sk = st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1") : (stem + ".suh");
            std::vector<uint8_t> full_suh(tmp.w.slice.full_k_pad / 8u);
            st.read_tensor(st.get(sk), full_suh.data());
            for (uint32_t i = 0; i < k_pad; ++i) {
                const uint32_t g = tmp.w.slice.col_begin + i;
                const bool neg = (((full_suh[g >> 3] >> (g & 7u)) & 1u) != 0u);
                suh_bf16[i] = neg ? 0xBF80u : 0x3F80u;
            }
        }
        tmp.suh_hash = llama_fnv1a64(suh_bf16.data(), suh_bf16.size() * sizeof(uint16_t));
        tmp.suh_bf16_bytes = suh_bf16.size() * sizeof(uint16_t);
        try {
            tmp.d_suh_bf16 = rt.alloc_device(tmp.suh_bf16_bytes, 64);
            rt.h2d(tmp.d_suh_bf16, suh_bf16.data(), tmp.suh_bf16_bytes);
            rt.sync();
        } catch (...) {
            tmp.release();
            throw;
        }
        *this = std::move(tmp);
    }
};

struct LlamaXeFitqZipfRuntime {
    L0Runtime* l0 = nullptr;
    XeFitqZipfLmHeadGpu gpu;
    void* d_payload_all = nullptr;
    size_t payload_all_bytes = 0;
    void* d_tier_bpw_n16 = nullptr;
    size_t tier_bpw_bytes = 0;
    void* d_tier_payload_off = nullptr;
    size_t tier_off_bytes = 0;
    uint32_t z_flags = 0;
    bool loaded = false;

    ~LlamaXeFitqZipfRuntime() noexcept { release(); }

    void release() noexcept {
        if (l0) {
            auto free_b = [&](void*& p, size_t& sz) noexcept {
                if (p) { try { l0->free_device(p, sz); } catch (...) {} p = nullptr; sz = 0; }
            };
            free_b(d_payload_all, payload_all_bytes);
            free_b(d_tier_bpw_n16, tier_bpw_bytes);
            free_b(d_tier_payload_off, tier_off_bytes);
        }
        gpu.release();
        l0 = nullptr;
        loaded = false;
    }

    static std::string find_zipf_header(const SafetensorsStore& st, const std::string& prefix) {
        const std::string k = prefix + ".xefitq_v4p1_zipf.header";
        return st.has(k) ? k : std::string{};
    }

    void load(L0Runtime& rt, const SafetensorsStore& st, const std::string& prefix,
              int expect_vocab, int expect_hidden, std::vector<uint16_t>* out_lmhead_bf16,
              bool upload_gpu = true) {
        const std::string hdr_key = find_zipf_header(st, prefix);
        if (hdr_key.empty()) {
            throw std::runtime_error("Llama XEZ4: missing header for '" + prefix + "'");
        }
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        std::array<uint32_t, kXez4HeaderWords> raw_hdr{};
        const TensorView& tv_hdr = st.get(hdr_key);
        if (tv_hdr.nbytes < kXez4HeaderWords * sizeof(uint32_t)) {
            throw std::runtime_error("Llama XEZ4: truncated header '" + hdr_key + "'");
        }
        std::vector<uint32_t> tmp_hdr(tv_hdr.nbytes / sizeof(uint32_t));
        st.read_tensor(tv_hdr, tmp_hdr.data());
        std::copy_n(tmp_hdr.begin(), kXez4HeaderWords, raw_hdr.begin());

        XeFitqZipfHeader zh{};
        std::string err;
        if (!parse_xefitq_zipf_header(raw_hdr, zh, &err)) {
            throw std::runtime_error("Llama XEZ4 invalid header: " + err);
        }
        if ((int)zh.vocab_size != expect_vocab || (int)zh.hidden_size != expect_hidden) {
            throw std::runtime_error("Llama XEZ4 vocab/hidden dimension mismatch");
        }

        auto read_u16 = [&](const std::string& k) {
            const auto& tv = st.get(k);
            std::vector<uint16_t> v(tv.nbytes / sizeof(uint16_t));
            st.read_tensor(tv, v.data());
            return v;
        };
        auto read_u32 = [&](const std::string& k) {
            const auto& tv = st.get(k);
            std::vector<uint32_t> v(tv.nbytes / sizeof(uint32_t));
            st.read_tensor(tv, v.data());
            return v;
        };
        auto read_u8 = [&](const std::string& k) {
            const auto& tv = st.get(k);
            std::vector<uint8_t> v(tv.nbytes);
            st.read_tensor(tv, v.data());
            return v;
        };

        const auto tier_bpw = read_u16(stem + ".tier_bpw_n16");
        const auto tier_off = read_u32(stem + ".tier_offsets");
        const auto row_tier = read_u8(stem + ".row_tier");
        const auto blk_pref = read_u32(stem + ".row_tier_block_prefix");
        const auto row_scale = read_u16(stem + ".row_scale");
        std::vector<uint16_t> row_offset;
        if (zh.has_row_offset() && st.has(stem + ".row_offset")) {
            row_offset = read_u16(stem + ".row_offset");
        }
        std::vector<uint8_t> suh_bit1;
        if (st.has(stem + ".suh_bit1")) {
            suh_bit1 = read_u8(stem + ".suh_bit1");
        }

        XeFitqZipfIndex idx;
        if (!idx.init_from_tables(zh, tier_bpw, tier_off, row_tier, blk_pref, &err)) {
            throw std::runtime_error("Llama XEZ4 table validation failed: " + err);
        }

        std::vector<uint64_t> tier_u16_off(zh.num_tiers, 0);
        std::vector<uint16_t> payload_all;
        if (st.has(stem + ".payload_all")) {
            payload_all = read_u16(stem + ".payload_all");
            uint64_t cur = 0;
            for (uint32_t t = 0; t < zh.num_tiers; ++t) {
                tier_u16_off[t] = cur;
                cur += idx.tier_payload_bytes(t) / sizeof(uint16_t);
            }
            if (payload_all.size() < cur) {
                throw std::runtime_error("Llama XEZ4 payload_all truncated");
            }
        } else {
            uint64_t cur = 0;
            for (uint32_t t = 0; t < zh.num_tiers; ++t) {
                tier_u16_off[t] = cur;
                const std::string tk = stem + ".tier_" + std::to_string(t) + ".payload";
                const auto tp = read_u16(tk);
                if (tp.size() * sizeof(uint16_t) != idx.tier_payload_bytes(t)) {
                    throw std::runtime_error("Llama XEZ4 tier payload size mismatch at " + tk);
                }
                payload_all.insert(payload_all.end(), tp.begin(), tp.end());
                cur += tp.size();
            }
        }

        if (out_lmhead_bf16 != nullptr) {
            out_lmhead_bf16->assign((size_t)zh.vocab_size * zh.hidden_size, 0u);
            std::vector<float> row_f32(zh.k_pad, 0.0f);
            for (uint32_t tok = 0; tok < zh.vocab_size; ++tok) {
                const uint8_t t = idx.get_row_tier(tok);
                const size_t t_words = idx.tier_payload_bytes(t) / sizeof(uint16_t);
                const auto t_span = std::span<const uint16_t>(payload_all.data() + tier_u16_off[t], t_words);
                if (!idx.decode_embed_row_f32(tok, t_span, row_scale, row_offset, suh_bit1, row_f32)) {
                    throw std::runtime_error("Llama XEZ4 decode_embed_row_f32 failed");
                }
                uint16_t* dst = out_lmhead_bf16->data() + (size_t)tok * zh.hidden_size;
                for (uint32_t k = 0; k < zh.hidden_size; ++k) dst[k] = exl3_f32_to_bf16_rtne(row_f32[k]);
            }
        }

        if (!upload_gpu) return;

        release();
        l0 = &rt;
        try {
            gpu.upload_index_tables(rt, std::move(idx), row_scale, row_offset, suh_bit1);
            payload_all_bytes = payload_all.size() * sizeof(uint16_t);
            d_payload_all = rt.alloc_device(payload_all_bytes, 64);
            h2d_chunked(rt, d_payload_all, payload_all.data(), payload_all_bytes);

            tier_bpw_bytes = tier_bpw.size() * sizeof(uint16_t);
            d_tier_bpw_n16 = rt.alloc_device(tier_bpw_bytes, 64);
            rt.h2d(d_tier_bpw_n16, tier_bpw.data(), tier_bpw_bytes);
            rt.sync();

            tier_off_bytes = tier_u16_off.size() * sizeof(uint64_t);
            d_tier_payload_off = rt.alloc_device(tier_off_bytes, 64);
            rt.h2d(d_tier_payload_off, tier_u16_off.data(), tier_off_bytes);
            rt.sync();
        } catch (...) {
            release();
            throw;
        }

        z_flags = (1u << 5); // V4_ZIPF_FLAG_REAL_TRELLIS
        if (zh.nibble_row_tier()) z_flags |= (1u << 2);
        if (zh.has_row_offset())  z_flags |= (1u << 3);
        if (!suh_bit1.empty())    z_flags |= (1u << 4) | (1u << 7);
        if (!zh.use_h128())       z_flags |= (1u << 6);
        loaded = true;
    }
};

struct LlamaXeFitqScratch {
    L0Runtime* l0 = nullptr;
    void* d_a_f16 = nullptr;
    size_t a_f16_bytes = 0;
    void* d_a_i8 = nullptr;
    size_t a_i8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;

    ~LlamaXeFitqScratch() noexcept { release(); }

    void release() noexcept {
        if (!l0) return;
        auto free_b = [&](void*& p, size_t& sz) noexcept {
            if (p) { try { l0->free_device(p, sz); } catch (...) {} p = nullptr; sz = 0; }
        };
        free_b(d_a_f16, a_f16_bytes);
        free_b(d_a_i8, a_i8_bytes);
        free_b(d_sx, sx_bytes);
        free_b(d_strip, strip_bytes);
        l0 = nullptr;
    }

    void alloc(L0Runtime& rt, size_t max_m, size_t max_k) {
        release();
        l0 = &rt;
        try {
            a_f16_bytes = max_m * max_k * sizeof(uint16_t);
            a_i8_bytes  = max_m * max_k;
            sx_bytes    = max_m * sizeof(float);
            strip_bytes = std::max<size_t>(16ULL << 20, 1024ULL * max_k * sizeof(uint16_t));
            d_a_f16 = rt.alloc_device(a_f16_bytes, 64);
            d_a_i8  = rt.alloc_device(a_i8_bytes, 64);
            d_sx    = rt.alloc_device(sx_bytes, 64);
            d_strip = rt.alloc_device(strip_bytes, 64);
        } catch (...) {
            release();
            throw;
        }
    }
};

struct LlamaXeFitqLayer {
    LlamaXeFitqSlot qkv_proj;
    LlamaXeFitqSlot q_proj;
    LlamaXeFitqSlot k_proj;
    LlamaXeFitqSlot v_proj;
    LlamaXeFitqSlot o_proj;
    LlamaXeFitqSlot mlp_gate_up;
    LlamaXeFitqSlot gate_proj;
    LlamaXeFitqSlot up_proj;
    LlamaXeFitqSlot mlp_down;
};

void launch_llama_xefitq_linear(L0Runtime& l0, const XeFitqV4Kernels& kernels, const LlamaXeFitqScratch& sc,
                                const LlamaXeFitqSlot& slot, const void* d_x_bf16, void* d_out_bf16,
                                int M, int ldc, int col_off, Exl3PrefillDtype policy,
                                const XeFitqV4EnvFlags& env) {
    const XeFitqV4Linear& w = slot.w;
    const int k_dim = static_cast<int>(w.hdr.k_pad);
    const int n_dim = static_cast<int>(w.hdr.n_pad);
    const int use_suh = (slot.d_suh_bf16 != nullptr) ? 1 : 0;
    const bool use_h128_in = (w.h_in == XeFitqV4HMode::H128);
    const int h_in_mode = use_h128_in ? 2 : (w.h_in == XeFitqV4HMode::H16 ? 1 : 0);

    if (M == 1 && ldc == n_dim && col_off == 0) {
        l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                  d_x_bf16, slot.d_suh_bf16, sc.d_a_f16, 1, k_dim, use_suh, h_in_mode);
        xefitq_v4_launch_decode_m1(l0, kernels, w, sc.d_a_f16, d_out_bf16);
        return;
    }

    const XeFitqV4Route route = select_xefitq_v4_route(M, w.hdr, policy, /*is_gemma4_12b=*/false, env);
    if (route == XeFitqV4Route::ExactFp16) {
        xefitq_v4_launch_prefill_fp16_exact(l0, kernels, w, d_x_bf16, slot.d_suh_bf16,
                                            sc.d_a_f16, sc.d_strip, sc.strip_bytes,
                                            nullptr, d_out_bf16, M, ldc, col_off, use_suh);
        return;
    }

    xefitq_v4_launch_prefill_actq(l0, kernels, d_x_bf16, slot.d_suh_bf16,
                                  sc.d_a_i8, sc.d_sx, M, k_dim, use_h128_in, use_suh);

    if (route == XeFitqV4Route::VerifyXmxM2_16 && ldc == n_dim && col_off == 0 && !w.hdr.use_h128_out()) {
        xefitq_v4_launch_verify_m2_16(l0, kernels, w, sc.d_a_i8, sc.d_sx, d_out_bf16, M);
        return;
    }

    xefitq_v4_launch_prefill_linear(l0, kernels, w, sc.d_a_i8, sc.d_sx, sc.d_strip, sc.strip_bytes,
                                    nullptr, d_out_bf16, M, ldc, col_off, policy, /*is_gemma4_12b=*/false, env,
                                    [&]() {
                                        xefitq_v4_launch_prefill_fp16_exact(
                                            l0, kernels, w, d_x_bf16, slot.d_suh_bf16,
                                            sc.d_a_f16, sc.d_strip, sc.strip_bytes,
                                            nullptr, d_out_bf16, M, ldc, col_off, use_suh);
                                    });
}

} // namespace

struct LlamaDenseEngine::XeFitqState {
    XeFitqV4Kernels kernels;
    XeFitqV4EnvFlags env;
    Exl3PrefillDtype policy = Exl3PrefillDtype::Auto;
    bool is_v4p1 = false;
    LlamaXeFitqZipfRuntime zipf_embed;
    LlamaXeFitqScratch scratch;
    std::vector<LlamaXeFitqLayer> layers;

    void launch_qkv(L0Runtime& l0, int l, const void* d_x, void* d_qkv, int M, int q_n, int kv_n) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        const int qkv_n = q_n + 2 * kv_n;
        if (xl.qkv_proj.valid()) {
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.qkv_proj, d_x, d_qkv, M, qkv_n, 0, policy, env);
            return;
        }
        if (M == 1 && !env.no_fuse &&
            xl.q_proj.suh_hash == xl.k_proj.suh_hash && xl.q_proj.suh_hash == xl.v_proj.suh_hash &&
            !xl.q_proj.w.hdr.use_h128_out() && !xl.k_proj.w.hdr.use_h128_out() && !xl.v_proj.w.hdr.use_h128_out() &&
            xl.q_proj.w.h_in == xl.k_proj.w.h_in && xl.q_proj.w.h_in == xl.v_proj.w.h_in) {
            const int k_dim = static_cast<int>(xl.q_proj.w.hdr.k_pad);
            const int h_in_mode = (xl.q_proj.w.h_in == XeFitqV4HMode::H128) ? 2
                                : (xl.q_proj.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
            l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                      d_x, xl.q_proj.d_suh_bf16, scratch.d_a_f16, 1, k_dim,
                      xl.q_proj.d_suh_bf16 ? 1 : 0, h_in_mode);
            auto* q_dst = static_cast<uint16_t*>(d_qkv);
            auto* k_dst = q_dst + q_n;
            auto* v_dst = k_dst + kv_n;
            xefitq_v4_launch_triple_qkv(l0, kernels, xl.q_proj.w, xl.k_proj.w, xl.v_proj.w,
                                        scratch.d_a_f16, nullptr, q_dst, k_dst, v_dst,
                                        /*apply_in_h16=*/0, /*apply_out_h16=*/1, env);
            return;
        }
        if (M == 1) {
            auto* q_dst = static_cast<uint16_t*>(d_qkv);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.q_proj, d_x, q_dst, 1, q_n, 0, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.k_proj, d_x, q_dst + q_n, 1, kv_n, 0, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.v_proj, d_x, q_dst + q_n + kv_n, 1, kv_n, 0, policy, env);
        } else {
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.q_proj, d_x, d_qkv, M, qkv_n, 0, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.k_proj, d_x, d_qkv, M, qkv_n, q_n, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.v_proj, d_x, d_qkv, M, qkv_n, q_n + kv_n, policy, env);
        }
    }

    void launch_o(L0Runtime& l0, int l, const void* d_x, void* d_out, int M, int H) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        launch_llama_xefitq_linear(l0, kernels, scratch, xl.o_proj, d_x, d_out, M, H, 0, policy, env);
    }

    // Returns true when fused pair_dec_gateup_silu already wrote activated d_act_out (skip k_silu_mul_).
    bool launch_mlp_gateup_maybe_silu(L0Runtime& l0, int l, const void* d_x,
                                      void* d_gu_out, void* d_act_out, int M, int I) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        if (xl.mlp_gate_up.valid()) {
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.mlp_gate_up, d_x, d_gu_out, M, 2 * I, 0, policy, env);
            return false;
        }
        if (M == 1 && xefitq_v4_can_pair_gateup_silu(xl.gate_proj.w, xl.up_proj.w, /*has_down_lora=*/false, env) &&
            xl.gate_proj.suh_hash == xl.up_proj.suh_hash &&
            !xl.gate_proj.w.hdr.use_h128_out() && !xl.up_proj.w.hdr.use_h128_out() &&
            xl.gate_proj.w.h_in == xl.up_proj.w.h_in) {
            const int k_dim = static_cast<int>(xl.gate_proj.w.hdr.k_pad);
            const int h_in_mode = (xl.gate_proj.w.h_in == XeFitqV4HMode::H128) ? 2
                                : (xl.gate_proj.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
            l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                      d_x, xl.gate_proj.d_suh_bf16, scratch.d_a_f16, 1, k_dim,
                      xl.gate_proj.d_suh_bf16 ? 1 : 0, h_in_mode);
            xefitq_v4_launch_pair_gateup_silu(l0, kernels, xl.gate_proj.w, xl.up_proj.w,
                                              scratch.d_a_f16, nullptr, d_act_out,
                                              /*apply_in_h16=*/0, /*apply_out_h16=*/1);
            return true;
        }
        if (M == 1) {
            auto* gu_dst = static_cast<uint16_t*>(d_gu_out);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.gate_proj, d_x, gu_dst, 1, I, 0, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.up_proj, d_x, gu_dst + I, 1, I, 0, policy, env);
        } else {
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.gate_proj, d_x, d_gu_out, M, 2 * I, 0, policy, env);
            launch_llama_xefitq_linear(l0, kernels, scratch, xl.up_proj, d_x, d_gu_out, M, 2 * I, I, policy, env);
        }
        return false;
    }

    void launch_down(L0Runtime& l0, int l, const void* d_x, void* d_out, int M, int H) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        launch_llama_xefitq_linear(l0, kernels, scratch, xl.mlp_down, d_x, d_out, M, H, 0, policy, env);
    }

    size_t qkv_bytes(int l) const noexcept {
        const auto& xl = layers[static_cast<size_t>(l)];
        return xl.qkv_proj.valid()
            ? xl.qkv_proj.total_vram_bytes()
            : (xl.q_proj.total_vram_bytes() + xl.k_proj.total_vram_bytes() + xl.v_proj.total_vram_bytes());
    }
    size_t o_bytes(int l) const noexcept { return layers[static_cast<size_t>(l)].o_proj.total_vram_bytes(); }
    size_t mlp_gu_bytes(int l) const noexcept {
        const auto& xl = layers[static_cast<size_t>(l)];
        return xl.mlp_gate_up.valid()
            ? xl.mlp_gate_up.total_vram_bytes()
            : (xl.gate_proj.total_vram_bytes() + xl.up_proj.total_vram_bytes());
    }
    size_t mlp_down_bytes(int l) const noexcept { return layers[static_cast<size_t>(l)].mlp_down.total_vram_bytes(); }
};

LlamaDenseEngine::~LlamaDenseEngine() = default;

LlamaDenseEngine::LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                                   const std::string& model_dir, int max_seq,
                                   bool kv_int8, int num_slots)
    : l0_(l0), max_seq_(max_seq), num_slots_(num_slots), kv_int8_(kv_int8) {
    if (num_slots_ < 1 || num_slots_ > 32) {
        throw std::runtime_error("Fail-closed: LlamaDenseEngine num_slots must be in [1..32] (got " +
                                 std::to_string(num_slots_) + ")");
    }
    max_logits_rows_ = std::max(max_decode_batch_, num_slots_);
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir);
    if (kv_int8_ && cfg_.head_dim != 128) {
        throw std::runtime_error("--kv-quant int8 on Llama/Qwen dense currently requires head_dim=128 (fail-closed)");
    }
    alloc_scratch_and_kv();
    record_m1_graphs();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const char* fmt_tag = xefitq_
        ? (xefitq_->is_v4p1 ? "XeFITQ-v4.1" : "XeFITQ-v4.0")
        : (cfg_.is_exl3 ? "EXL3-mul1" : "XeBit4");
    const std::string detail_tag = xefitq_
        ? (std::string(", prefill=") + exl3_prefill_dtype_name(xefitq_->policy) +
           (xefitq_->zipf_embed.loaded ? ", zipf=XEZ4" : ""))
        : (cfg_.is_exl3
            ? (std::string(", prefill=") + exl3_prefill_dtype_name(cfg_.exl3_prefill_dtype) +
               ", l2strip=" + (exl3_dp_enabled_ ? (exl3_dp_int8_ ? "int8" : "fp16") : "off"))
            : std::string());
    std::printf("[llama:%s] Loaded %d layers (%s%s, H=%d, I=%d, Hq=%d, Hkv=%d, D=%d, V=%d, max_seq=%d, slots=%d, kv=%s) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.model_type.c_str(), cfg_.num_layers,
                fmt_tag,
                detail_tag.c_str(),
                cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.vocab_size,
                max_seq_, num_slots_, kv_int8_ ? "int8" : "bf16", ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

void LlamaDenseEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_xe2_, "add_rmsnorm_bf16");
    k_res_add_     = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    if (kv_int8_) k_qkv_rope_i8_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_i8");
    k_attn_s2_     = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_    = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_   = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
}

void LlamaDenseEngine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_exl3_     = l0_.load_module(kernel_dir, "qwen4_exl3",
                                    "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128",
                                    "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &zp), name);
        if (zp.spillMemSize != 0) {
            throw std::runtime_error(std::string("Fail-closed: EXL3 kernel ") + name +
                                     " violated 0-spill gate (spillMemSize=" + std::to_string(zp.spillMemSize) + ")");
        }
        return k;
    };

    k_exl3_in_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_  = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    k_exl3_moe_in_gu_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_bf16"), "exl3_moe_input_had128_gu_bf16");

    k_exl3_dense_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");
    exl3_sk_ = exl3_dec_sk_load(l0_, mod_exl3_128_);   // Split-K narrow-N decode (XE_EXL3_NO_SK=1 disables)

    k_exl3_lmhead_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    // 32-row M-invariant decode kernels live in the 256-GRF module (qwen4_exl3) so C=17..32
    // batched multi-slot decode reads each weight tile once instead of twice.
    for (int i = 0; i < kExl3NumAllBitrates; ++i) {
        const std::string nm = "exl3_mul1_dense_dec32_b" + std::to_string(kExl3AllBits2[(size_t)i]);
        k_exl3_dense_dec32_[(size_t)i] = assert_zero_spill(l0_.get_kernel(mod_exl3_, nm.c_str()), nm.c_str());
    }
    for (int i = 0; i < kExl3NumLmHeadBitrates; ++i) {
        const std::string nm = "exl3_mul1_lmhead_dec32_b" + std::to_string(kExl3LmHeadBits2[(size_t)i]);
        k_exl3_lmhead_dec32_[(size_t)i] = assert_zero_spill(l0_.get_kernel(mod_exl3_, nm.c_str()), nm.c_str());
    }

    k_exl3_moe_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b4"),  "exl3_mul1_moe_dec_b4");
    k_exl3_moe_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b5"),  "exl3_mul1_moe_dec_b5");
    k_exl3_moe_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b6"),  "exl3_mul1_moe_dec_b6");
    k_exl3_moe_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b7"),  "exl3_mul1_moe_dec_b7");
    k_exl3_moe_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b8"),  "exl3_mul1_moe_dec_b8");
    k_exl3_moe_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b10"), "exl3_mul1_moe_dec_b10");
    k_exl3_moe_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b12"), "exl3_mul1_moe_dec_b12");

    k_exl3_dense_pre_i8_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    // L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl): M >= exl3_dp_min_rows(path).
    // XE_EXL3_DENSE_STRIP=0 keeps every prefill projection on the per-tile kernels (same-binary A/B control).
    exl3_dp_enabled_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    exl3_dp_int8_ = (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Int8) ||
                    (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Auto && kLlamaExl3DpAutoInt8);
    if (exl3_dp_enabled_) {
        exl3_dp_ = exl3_dp_load_kernels(l0_, kernel_dir, exl3_dp_int8_, k_exl3_in_f16_, k_exl3_in_i8_);
    }
}

void LlamaDenseEngine::load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "llama";
    cfg_.hidden_size         = (int)root.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)root.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)root.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)root.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = root.has("num_key_value_heads") ? (int)root.at("num_key_value_heads").as_int() : cfg_.num_heads;
    cfg_.head_dim            = root.has("head_dim") ? (int)root.at("head_dim").as_int() : (cfg_.hidden_size / cfg_.num_heads);
    cfg_.vocab_size          = (int)root.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)root.at("rms_norm_eps").as_double(1e-5);
    cfg_.tie_word_embeddings = root.has("tie_word_embeddings") ? root.at("tie_word_embeddings").as_bool() : false;
    if (root.has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_theta").as_double(10000.0);
    } else if (root.has("rope_parameters") && root.at("rope_parameters").type != JsonVal::Null) {
        const auto& rp = root.at("rope_parameters");
        if (rp.type != JsonVal::Object) {
            throw std::runtime_error("Unsupported non-object rope_parameters in LlamaDenseEngine (fail-closed)");
        }
        if (rp.has("rope_theta")) cfg_.rope_theta = rp.at("rope_theta").as_double(10000.0);
    }

    // Fail-closed architecture checks; support Meta Llama 3.1 piecewise RoPE scaling.
    auto check_rope_obj = [&](const JsonVal& rs, const char* field_name) {
        if (rs.type != JsonVal::Object) {
            throw std::runtime_error(std::string("Unsupported non-object ") + field_name + " in LlamaDenseEngine (fail-closed)");
        }
        const bool has_rt = rs.has("rope_type") && rs.at("rope_type").type != JsonVal::Null;
        const bool has_ty = rs.has("type") && rs.at("type").type != JsonVal::Null;
        if (!has_rt && !has_ty && std::string(field_name) == "rope_parameters") return;
        std::string rtype;
        if (has_rt) {
            if (rs.at("rope_type").type != JsonVal::String)
                throw std::runtime_error("Unsupported non-string " + std::string(field_name) + ".rope_type in LlamaDenseEngine (fail-closed)");
            rtype = rs.at("rope_type").as_str();
        } else if (has_ty) {
            if (rs.at("type").type != JsonVal::String)
                throw std::runtime_error("Unsupported non-string " + std::string(field_name) + ".type in LlamaDenseEngine (fail-closed)");
            rtype = rs.at("type").as_str();
        }
        if (rtype == "llama3") {
            cfg_.has_llama3_rope = true;
            cfg_.rope_factor = rs.at("factor").as_double();
            cfg_.rope_low_freq_factor = rs.at("low_freq_factor").as_double();
            cfg_.rope_high_freq_factor = rs.at("high_freq_factor").as_double();
            cfg_.rope_orig_max_pos = (int)rs.at("original_max_position_embeddings").as_int();
        } else if (rtype != "default") {
            throw std::runtime_error("Unsupported " + std::string(field_name) + " type '" + rtype + "' in LlamaDenseEngine (fail-closed)");
        }
    };
    if (root.has("rope_parameters") && root.at("rope_parameters").type != JsonVal::Null) {
        check_rope_obj(root.at("rope_parameters"), "rope_parameters");
    }
    if (root.has("rope_scaling") && root.at("rope_scaling").type != JsonVal::Null) {
        check_rope_obj(root.at("rope_scaling"), "rope_scaling");
    }
    if (root.has("sliding_window") && root.at("sliding_window").type != JsonVal::Null) {
        throw std::runtime_error("Unsupported sliding_window in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("hidden_act") && root.at("hidden_act").as_str() != "silu") {
        throw std::runtime_error("Unsupported hidden_act in LlamaDenseEngine (require silu, got " + root.at("hidden_act").as_str() + ")");
    }
    if (root.has("partial_rotary_factor") && root.at("partial_rotary_factor").type == JsonVal::Number &&
        std::abs(root.at("partial_rotary_factor").as_double(1.0) - 1.0) > 1e-6) {
        throw std::runtime_error("Unsupported partial_rotary_factor != 1.0 in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("attention_bias") && root.at("attention_bias").as_bool(false)) {
        throw std::runtime_error("Unsupported attention_bias=true in LlamaDenseEngine (fail-closed)");
    }
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || (cfg_.num_heads % cfg_.num_kv_heads) != 0 ||
        (cfg_.head_dim != 128 && cfg_.head_dim != 256) || cfg_.vocab_size <= 0) {
        throw std::runtime_error("Unsupported Llama/Qwen dense geometry (require head_dim 128 or 256, Hq % Hkv == 0)");
    }
    int gqa = cfg_.num_heads / cfg_.num_kv_heads;
    if (gqa > 16) {
        throw std::runtime_error("Unsupported GQA group ratio > 16 (" + std::to_string(gqa) + ")");
    }

    // Bind attention kernels for exact head_dim (prefer 128-GRF cooperative SLM Split-KV decode unless XE_NO_SLM_ATTN=1)
    const bool allow_slm_attn = !env_flag_on("XE_NO_SLM_ATTN");
    ze_module_handle_t mod_xe2_128 = mod_xe2_;
    try {
        mod_xe2_128_ = l0_.load_module(kernel_dir, "xe2_ops_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    } catch (...) {
        mod_xe2_128_ = nullptr;
    }
    if (allow_slm_attn && mod_xe2_128_ != nullptr) {
        mod_xe2_128 = mod_xe2_128_;
    }
    auto require_zero_spill = [](ze_kernel_handle_t k, const char* kname) {
        if (!k) return;
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &zp), kname);
        if (zp.spillMemSize != 0) {
            throw std::runtime_error(std::string("Fail-closed: kernel ") + kname +
                                     " violated 0-spill gate (spillMemSize=" + std::to_string(zp.spillMemSize) + ")");
        }
    };
    if (cfg_.head_dim == 128) {
        if (allow_slm_attn) k_attn_dec_ = l0_.try_get_kernel(mod_xe2_128, "attn_gqa_slm_bf16_d128");
        require_zero_spill(k_attn_dec_, "attn_gqa_slm_bf16_d128");
        if (!k_attn_dec_) k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d128");
        k_attn_pre_xmx_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
        k_qkv_rope_slots_bf16_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_slots_bf16");
        if (llama_is_slm_attn(l0_, k_attn_dec_))
            k_attn_dec_slots_bf16_ = l0_.get_kernel(mod_xe2_128, "attn_gqa_slm_bf16_d128_slots");
        else
            k_attn_dec_slots_bf16_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128_slots");
        require_zero_spill(k_attn_dec_slots_bf16_, "attn_gqa_slm_bf16_d128_slots");
        if (kv_int8_) {
            const bool use_slm_i8 = allow_slm_attn && env_flag_on("XE_LLAMA_SLM_I8");
            if (use_slm_i8) k_attn_dec_i8_ = l0_.try_get_kernel(mod_xe2_128, "attn_gqa_slm_i8_d128");
            require_zero_spill(k_attn_dec_i8_, "attn_gqa_slm_i8_d128");
            if (!k_attn_dec_i8_) k_attn_dec_i8_ = l0_.get_kernel(mod_xe2_, "attn_gqa_i8_d128");
            k_attn_pre_i8_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_i8_d128");
            k_qkv_rope_slots_i8_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_slots_i8");
            if (llama_is_slm_attn(l0_, k_attn_dec_i8_))
                k_attn_dec_slots_i8_ = l0_.get_kernel(mod_xe2_128, "attn_gqa_slm_i8_d128_slots");
            else
                k_attn_dec_slots_i8_ = l0_.get_kernel(mod_xe2_, "attn_gqa_i8_d128_slots");
            require_zero_spill(k_attn_dec_slots_i8_, "attn_gqa_slm_i8_d128_slots");
        }
    } else {
        if (allow_slm_attn) k_attn_dec_ = l0_.try_get_kernel(mod_xe2_128, "attn_gqa_slm_bf16_d256");
        require_zero_spill(k_attn_dec_, "attn_gqa_slm_bf16_d256");
        if (!k_attn_dec_) k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d256");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d256");
        k_attn_pre_xmx_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d256");
        k_qkv_rope_slots_bf16_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_slots_bf16");
        if (llama_is_slm_attn(l0_, k_attn_dec_))
            k_attn_dec_slots_d256_ = l0_.get_kernel(mod_xe2_128, "attn_gqa_slm_bf16_d256_slots");
        else
            k_attn_dec_slots_d256_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d256_slots");
        require_zero_spill(k_attn_dec_slots_d256_, "attn_gqa_slm_bf16_d256_slots");
    }

    // Detect EXL3 (mul1) vs XeBit4 (hf_int4_g16)
    const bool config_says_exl3 = root.has("quantization_config") &&
                                  root.at("quantization_config").type == JsonVal::Object &&
                                  root.at("quantization_config").has("quant_method") &&
                                  root.at("quantization_config").at("quant_method").type == JsonVal::String &&
                                  root.at("quantization_config").at("quant_method").as_str() == "exl3";
    cfg_.is_exl3 = Exl3Config::is_exl3_dir(model_dir);
    if (config_says_exl3 && !cfg_.is_exl3) {
        throw std::runtime_error(
            "Fail-closed: EXL3 checkpoint is missing quantization_config.json with 'mul1' tensor_storage "
            "(legacy EXL3 v0.0.0 / non-mul1 codebooks are unsupported; only EXL3 'mul1' 0x83DCD12D is supported)");
    }

    // Precompute FP64 RoPE inv_freq[D/2] (supports standard and Llama-3.1 scaled RoPE)
    {
        LlamaRopeParams rp;
        rp.head_dim = cfg_.head_dim;
        rp.rope_theta = cfg_.rope_theta;
        rp.is_llama3 = cfg_.has_llama3_rope;
        rp.factor = cfg_.rope_factor;
        rp.low_freq_factor = cfg_.rope_low_freq_factor;
        rp.high_freq_factor = cfg_.rope_high_freq_factor;
        rp.original_max_position_embeddings = cfg_.rope_orig_max_pos;
        auto inv_f = llama_compute_inv_freq(rp);
        d_inv_freq_ = l0_.alloc_device(inv_f.size() * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), inv_f.size() * sizeof(float));
        l0_.sync();
    }

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    const int qkv_n = (cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    const int o_k   = cfg_.num_heads * cfg_.head_dim;

    if (!cfg_.is_exl3) {
        SafetensorsStore st_probe;
        st_probe.open_dir(model_dir);
        const auto xefitq_fmt = detect_xefitq_format_or_throw(st_probe);
        if (xefitq_fmt.tag == QuantFormatTag::XeFitqV4 ||
            xefitq_fmt.tag == QuantFormatTag::XeFitqV4p1) {
            auto xs = std::make_unique<XeFitqState>();
            xs->is_v4p1 = (xefitq_fmt.tag == QuantFormatTag::XeFitqV4p1);
            xs->env = read_xefitq_v4_env_flags();
            const char* pre_env = std::getenv("XE_PREFILL_PRECISION");
            if (pre_env != nullptr && pre_env[0] != '\0') {
                xs->policy = prefill_precision_to_exl3_dtype(parse_prefill_precision(pre_env));
            } else {
                xs->policy = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
            }
            if (!xs->kernels.try_load(l0_, kernel_dir)) {
                xs->kernels.require_loaded("LlamaDenseEngine(XeFITQ)");
            }

            if ((cfg_.hidden_size & 15) != 0 || (cfg_.intermediate_size & 15) != 0 ||
                (o_k & 15) != 0 || (qkv_n & 15) != 0) {
                throw std::runtime_error("Fail-closed: XeFITQ LlamaDenseEngine requires H, I, Hq*D, Hkv*D multiples of 16");
            }

            const std::string zipf_emb = LlamaXeFitqZipfRuntime::find_zipf_header(st_probe, "model.embed_tokens");
            std::vector<uint16_t> zipf_lmhead_bf16;
            const bool need_tied_zipf_lmhead = !zipf_emb.empty() && cfg_.tie_word_embeddings &&
                                               !st_probe.has("lm_head.weight") &&
                                               LlamaXeFitqZipfRuntime::find_zipf_header(st_probe, "lm_head").empty();
            if (!zipf_emb.empty()) {
                xs->zipf_embed.load(l0_, st_probe, "model.embed_tokens",
                                    cfg_.vocab_size, cfg_.hidden_size,
                                    need_tied_zipf_lmhead ? &zipf_lmhead_bf16 : nullptr,
                                    /*upload_gpu=*/true);
            } else {
                embed_tokens_ = upload_bf16_or_f16(l0_, st_probe, "model.embed_tokens.weight", V * H);
            }

            const std::string zipf_lm = LlamaXeFitqZipfRuntime::find_zipf_header(st_probe, "lm_head");
            if (!zipf_lm.empty()) {
                std::vector<uint16_t> untied_bf16;
                LlamaXeFitqZipfRuntime tmp_lm;
                tmp_lm.load(l0_, st_probe, "lm_head", cfg_.vocab_size, cfg_.hidden_size,
                            &untied_bf16, /*upload_gpu=*/false);
                lm_head_ = l0_.alloc_device(V * H * sizeof(uint16_t), 64);
                h2d_chunked(l0_, lm_head_, untied_bf16.data(), V * H * sizeof(uint16_t));
            } else if (need_tied_zipf_lmhead) {
                lm_head_ = l0_.alloc_device(V * H * sizeof(uint16_t), 64);
                h2d_chunked(l0_, lm_head_, zipf_lmhead_bf16.data(), V * H * sizeof(uint16_t));
            } else if (cfg_.tie_word_embeddings && embed_tokens_ != nullptr) {
                lm_head_ = embed_tokens_;
            } else {
                lm_head_ = upload_bf16_or_f16(l0_, st_probe, "lm_head.weight", V * H);
            }

            final_norm_ = upload_bf16_or_f16(l0_, st_probe, "model.norm.weight", H);
            cfg_.has_qk_norm = st_probe.has("model.layers.0.self_attn.q_norm.weight") &&
                               st_probe.has("model.layers.0.self_attn.k_norm.weight");

            layers_.resize(cfg_.num_layers);
            xs->layers.resize(static_cast<size_t>(cfg_.num_layers));
            SafetensorsStore::H2DStream h2d_stream(l0_);

            for (int l = 0; l < cfg_.num_layers; ++l) {
                auto& lw = layers_[l];
                auto& xl = xs->layers[static_cast<size_t>(l)];
                const std::string lp = "model.layers." + std::to_string(l);
                for (const char* bname : {
                        ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                        ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
                    if (st_probe.has(lp + bname)) {
                        throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
                    }
                }
                lw.input_layernorm          = upload_bf16_or_f16(l0_, st_probe, lp + ".input_layernorm.weight", H);
                lw.post_attention_layernorm = upload_bf16_or_f16(l0_, st_probe, lp + ".post_attention_layernorm.weight", H);
                if (cfg_.has_qk_norm) {
                    lw.q_norm = upload_bf16_or_f16(l0_, st_probe, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
                    lw.k_norm = upload_bf16_or_f16(l0_, st_probe, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
                }

                if (XeFitqV4Linear::has_layer(st_probe, lp + ".self_attn.qkv_proj")) {
                    xl.qkv_proj.load(l0_, st_probe, &h2d_stream, lp + ".self_attn.qkv_proj");
                } else {
                    xl.q_proj.load(l0_, st_probe, &h2d_stream, lp + ".self_attn.q_proj");
                    xl.k_proj.load(l0_, st_probe, &h2d_stream, lp + ".self_attn.k_proj");
                    xl.v_proj.load(l0_, st_probe, &h2d_stream, lp + ".self_attn.v_proj");
                }
                xl.o_proj.load(l0_, st_probe, &h2d_stream, lp + ".self_attn.o_proj");

                if (XeFitqV4Linear::has_layer(st_probe, lp + ".mlp.gate_up_proj")) {
                    xl.mlp_gate_up.load(l0_, st_probe, &h2d_stream, lp + ".mlp.gate_up_proj");
                } else {
                    xl.gate_proj.load(l0_, st_probe, &h2d_stream, lp + ".mlp.gate_proj");
                    xl.up_proj.load(l0_, st_probe, &h2d_stream, lp + ".mlp.up_proj");
                }
                xl.mlp_down.load(l0_, st_probe, &h2d_stream, lp + ".mlp.down_proj");
            }

            xefitq_ = std::move(xs);
            l0_.sync();
            st_probe.close_all();
            return;
        }
        st_probe.close_all();
    }

    if (cfg_.is_exl3) {
        cfg_.exl3_prefill_dtype = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
        Exl3Config ecfg = Exl3Config::load_dir(model_dir);
        load_exl3_kernels(kernel_dir);

        if ((cfg_.hidden_size & 127) != 0 || (cfg_.intermediate_size & 127) != 0 ||
            (o_k & 127) != 0 || (qkv_n & 127) != 0) {
            throw std::runtime_error("Fail-closed: EXL3 LlamaDenseEngine requires H, I, Hq*D, Hkv*D multiples of 128");
        }

        // Exact pre-upload VRAM budget estimate for EXL3 weights + KV + scratch
        {
            const double bpw_est = (ecfg.bits > 0.0) ? ecfg.bits : 4.0;
            const double hb_est  = (ecfg.head_bits > 0) ? (double)ecfg.head_bits : 16.0;
            size_t layer_params = (size_t)cfg_.hidden_size * (size_t)qkv_n +
                                  (size_t)o_k * (size_t)cfg_.hidden_size +
                                  3ULL * (size_t)cfg_.hidden_size * (size_t)cfg_.intermediate_size;
            size_t est_w = (size_t)((double)cfg_.num_layers * (double)layer_params * bpw_est / 8.0)
                         + V * H * 2ULL
                         + (cfg_.tie_word_embeddings ? 0ULL : (size_t)((double)(V * H) * hb_est / 8.0));
            const size_t est_kv_rows = (size_t)num_slots_ * (size_t)max_seq_ * (size_t)cfg_.num_kv_heads;
            const size_t est_kv_one = est_kv_rows * (size_t)cfg_.head_dim * (kv_int8_ ? 1ULL : 2ULL)
                                    + (kv_int8_ ? est_kv_rows * sizeof(float) : 0ULL);
            size_t est_kv = (size_t)cfg_.num_layers * 2ULL * est_kv_one;
            size_t est_scratch = (512ULL << 20);
            l0_.check_vram_budget(est_w + est_kv + est_scratch, "Llama/Qwen-EXL3 (weights + KV + scratch)");
        }

        SafetensorsStore st;
        st.open_dir(model_dir);

        // embed_tokens: BF16/F16 weight OR EXL3 ring (.trellis + .signs)
        if (st.has("model.embed_tokens.trellis")) {
            const auto& tr = st.get("model.embed_tokens.trellis");
            if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != cfg_.vocab_size) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.trellis shape/dtype mismatch");
            }
            const auto& sg = st.get("model.embed_tokens.signs");
            size_t sg_elems = 1;
            for (int64_t s : sg.shape) sg_elems *= (size_t)s;
            if (sg_elems != H) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs elem count mismatch");
            }
            std::vector<float> signs_f32(H);
            if (sg.dtype == "F16") {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
                for (size_t i = 0; i < H; ++i) signs_f32[i] = exl3_f16_to_f32(sp[i]);
            } else if (sg.dtype == "BF16") {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
                for (size_t i = 0; i < H; ++i) signs_f32[i] = exl3_bf16_to_f32(sp[i]);
            } else if (sg.dtype == "F32") {
                std::memcpy(signs_f32.data(), sg.data, H * sizeof(float));
            } else {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs dtype: " + sg.dtype);
            }
            std::vector<uint16_t> emb_bf16(V * H);
            exl3_unpack_embed_tokens_bf16(reinterpret_cast<const uint16_t*>(tr.data),
                                          cfg_.vocab_size, (int)tr.shape[1],
                                          signs_f32.data(), cfg_.hidden_size,
                                          emb_bf16.data());
            embed_tokens_ = l0_.alloc_device(V * H * sizeof(uint16_t), 64);
            h2d_chunked(l0_, embed_tokens_, emb_bf16.data(), V * H * sizeof(uint16_t));
        } else {
            embed_tokens_ = upload_bf16_or_f16(l0_, st, "model.embed_tokens.weight", V * H);
        }

        // lm_head: EXL3 (.trellis/.suh/.svh), tied embed_tokens, or BF16/F16 weight
        const int hw = (int)std::thread::hardware_concurrency();
        const int exl3_threads = std::max(1, std::min(16, hw > 0 ? hw : 4));
        if (st.has("lm_head.trellis")) {
            const auto& lm_meta = ecfg.require_exl3_mul1("lm_head");
            if (exl3_lmhead_bits2_index(lm_meta.bits2) < 0) {
                throw std::runtime_error("Fail-closed: EXL3 lm_head bits2=" + std::to_string(lm_meta.bits2) +
                                         " unsupported (supported: 8, 10, 12, 16)");
            }
            lm_head_exl3_ = load_exl3_linear(l0_, st, ecfg, {"lm_head"}, cfg_.hidden_size, cfg_.vocab_size, exl3_threads);
        } else if (cfg_.tie_word_embeddings) {
            lm_head_ = embed_tokens_;
        } else {
            lm_head_ = upload_bf16_or_f16(l0_, st, "lm_head.weight", V * H);
        }

        final_norm_ = upload_bf16_or_f16(l0_, st, "model.norm.weight", H);
        cfg_.has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight") &&
                           st.has("model.layers.0.self_attn.k_norm.weight");

        layers_.resize(cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[l];
            std::string lp = "model.layers." + std::to_string(l);
            for (const char* bname : {
                    ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                    ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
                if (st.has(lp + bname)) {
                    throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
                }
            }
            lw.input_layernorm          = upload_bf16_or_f16(l0_, st, lp + ".input_layernorm.weight", H);
            lw.post_attention_layernorm = upload_bf16_or_f16(l0_, st, lp + ".post_attention_layernorm.weight", H);
            if (cfg_.has_qk_norm) {
                lw.q_norm = upload_bf16_or_f16(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
                lw.k_norm = upload_bf16_or_f16(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            }
            lw.qkv_proj = load_exl3_linear(l0_, st, ecfg,
                {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
                cfg_.hidden_size, qkv_n, exl3_threads);
            lw.o_proj = load_exl3_linear(l0_, st, ecfg,
                {lp + ".self_attn.o_proj"}, o_k, cfg_.hidden_size, exl3_threads);
            lw.mlp_gate_up = load_exl3_linear(l0_, st, ecfg,
                {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, cfg_.hidden_size, 2 * cfg_.intermediate_size, exl3_threads);
            lw.mlp_down = load_exl3_linear(l0_, st, ecfg,
                {lp + ".mlp.down_proj"}, cfg_.intermediate_size, cfg_.hidden_size, exl3_threads);
        }
        l0_.sync();
        st.close_all();
        return;
    }

    // XeBit4 (hf_int4_g16) path
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_     = l0_.get_kernel(mod_dec_, "fused_fwht128_actq");
    k_fwht64_actq_      = l0_.get_kernel(mod_dec_, "fused_fwht64_actq");
    k_fwht128_actq16_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk4_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_         = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_        = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");
    k_dpas_m256_        = l0_.try_get_kernel(mod_xmx_, "hf_dpas_m256_n256");
    if (k_dpas_m256_) require_zero_spill(k_dpas_m256_, "hf_dpas_m256_n256");

    if (!root.has("quantization_config") || root.at("quantization_config").type != JsonVal::Object) {
        throw std::runtime_error(
            "Missing quantization_config in config.json (fail-closed). "
            "xe-serve LlamaEngine runs XeBit4 (layout='xe2_dpas_native_v1') and native EXL3 (mul1) checkpoints; "
            "for raw BF16 or GGUF checkpoints, quantize to XeBit first or use vLLM / llama.cpp.");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("quant_method") || qc.at("quant_method").type != JsonVal::String) {
        throw std::runtime_error("Invalid quantization_config: missing string key 'quant_method' (fail-closed)");
    }
    std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed): " + qm);
    }
    if (!qc.has("layout") || qc.at("layout").type != JsonVal::String) {
        throw std::runtime_error(
            "Unsupported quantization_config (quant_method='" + qm +
            "', missing required 'layout' key — fail-closed). "
            "xe-serve LlamaEngine requires an XeBit4 checkpoint with layout='xe2_dpas_native_v1'.");
    }
    if (qc.at("layout").as_str() != "xe2_dpas_native_v1") {
        throw std::runtime_error("Unsupported layout (require xe2_dpas_native_v1): " + qc.at("layout").as_str());
    }
    if (!qc.has("group_size") || qc.at("group_size").type != JsonVal::Number || qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("Unsupported or missing group_size (require 16)");
    }
    if (!qc.has("hadamard_block") || qc.at("hadamard_block").type != JsonVal::Number) {
        throw std::runtime_error("Missing hadamard_block in quantization_config (require 64 or 128)");
    }
    cfg_.default_had_block = (int)qc.at("hadamard_block").as_int();
    if (cfg_.default_had_block != 64 && cfg_.default_had_block != 128) {
        throw std::runtime_error("Unsupported hadamard_block (require 64 or 128)");
    }
    if (!qc.has("rotation") || qc.at("rotation").type != JsonVal::String) {
        throw std::runtime_error("Missing rotation in quantization_config (require Had128NoPerm or Had64NoPerm)");
    }
    std::string rot = qc.at("rotation").as_str();
    if (rot != "Had128NoPerm" && rot != "Had64NoPerm") {
        throw std::runtime_error("Unsupported rotation (fail-closed): " + rot);
    }
    cfg_.had_seed = qc.has("had_seed") ? (uint64_t)qc.at("had_seed").as_int(101) : 101ULL;

    // Pre-upload fail-closed VRAM budget estimate (exact weights + KV + scratch)
    {
        auto lin_bytes = [](size_t K, size_t N) -> size_t {
            return (K / 8) * N * 4 + (K / 64) * N * 2 + N * 4;
        };
        size_t per_layer_w = lin_bytes(cfg_.hidden_size, (size_t)qkv_n)
                           + lin_bytes((size_t)o_k, cfg_.hidden_size)
                           + lin_bytes(cfg_.hidden_size, 2 * (size_t)cfg_.intermediate_size)
                           + lin_bytes(cfg_.intermediate_size, cfg_.hidden_size);
        size_t embed_b = V * H * 2 * (cfg_.tie_word_embeddings ? 1 : 2);
        size_t est_w = (size_t)cfg_.num_layers * per_layer_w + embed_b;
        const size_t est_kv_rows = (size_t)num_slots_ * (size_t)max_seq_ * (size_t)cfg_.num_kv_heads;
        const size_t est_kv_one = est_kv_rows * (size_t)cfg_.head_dim * (kv_int8_ ? 1ULL : 2ULL)
                                + (kv_int8_ ? est_kv_rows * sizeof(float) : 0ULL);
        size_t est_kv = (size_t)cfg_.num_layers * 2ULL * est_kv_one;
        size_t est_scratch = (512ULL << 20);
        l0_.check_vram_budget(est_w + est_kv + est_scratch, "Llama/Qwen-XeBit4 (weights + KV + scratch)");
    }

    upload_hadamard_signs(l0_, qc, cfg_.had_seed, signs_by_k_);

    SafetensorsStore st;
    st.open_dir(model_dir);

    embed_tokens_ = upload_raw(l0_, st, "model.embed_tokens.weight", "BF16", V * H);
    lm_head_ = cfg_.tie_word_embeddings
             ? embed_tokens_
             : upload_raw(l0_, st, "lm_head.weight", "BF16", V * H);
    final_norm_ = upload_raw(l0_, st, "model.norm.weight", "BF16", H);

    cfg_.has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight") &&
                       st.has("model.layers.0.self_attn.k_norm.weight");

    int hb_h  = (cfg_.hidden_size % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_o  = (o_k % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_i  = (cfg_.intermediate_size % 128 == 0) ? cfg_.default_had_block : 64;

    StagingBuf stage(l0_, 128ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        std::string lp = "model.layers." + std::to_string(l);
        for (const char* bname : {
                ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
            if (st.has(lp + bname)) {
                throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
            }
        }
        lw.input_layernorm          = upload_raw(l0_, st, lp + ".input_layernorm.weight", "BF16", H);
        lw.post_attention_layernorm = upload_raw(l0_, st, lp + ".post_attention_layernorm.weight", "BF16", H);
        if (cfg_.has_qk_norm) {
            lw.q_norm = upload_raw(l0_, st, lp + ".self_attn.q_norm.weight", "BF16", (size_t)cfg_.head_dim);
            lw.k_norm = upload_raw(l0_, st, lp + ".self_attn.k_norm.weight", "BF16", (size_t)cfg_.head_dim);
        }
        lw.qkv_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
            hb_h, cfg_.hidden_size, qkv_n);
        lw.o_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.o_proj"}, hb_o, o_k, cfg_.hidden_size);
        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, hb_h, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, hb_i, cfg_.intermediate_size, cfg_.hidden_size);
    }
    l0_.sync();
    st.close_all();
}

void LlamaDenseEngine::alloc_scratch_and_kv() {
    kv_slots_ = LlamaKvSlots::for_config(cfg_, max_seq_, kv_int8_);
    const size_t kv_data_per_layer  = kv_slots_.data_bytes * (size_t)num_slots_;
    const size_t kv_scale_per_layer = kv_slots_.scale_bytes * (size_t)num_slots_;
    const size_t kv_per_layer = kv_data_per_layer + kv_scale_per_layer;
    const size_t total_kv = (size_t)cfg_.num_layers * 2ULL * kv_per_layer;

    const size_t M = (size_t)max_batch_;
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t I = (size_t)cfg_.intermediate_size;
    const size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * (size_t)cfg_.head_dim;
    const size_t q_n   = (size_t)cfg_.num_heads * (size_t)cfg_.head_dim;
    const size_t max_k = std::max({H, I, q_n});
    const size_t max_part_n = std::max({qkv_n, 2 * I, H});

    size_t est_scratch = (size_t)max_logits_rows_ * (size_t)cfg_.vocab_size * sizeof(float) + (256ULL << 20);
    l0_.check_vram_budget(total_kv + est_scratch, "Llama/Qwen (KV + scratch)");

    for (auto& lw : layers_) {
        lw.k_cache = l0_.alloc_device(kv_data_per_layer, 64);
        lw.v_cache = l0_.alloc_device(kv_data_per_layer, 64);
        if (kv_int8_) {
            lw.k_scale = l0_.alloc_device(kv_scale_per_layer, 64);
            lw.v_scale = l0_.alloc_device(kv_scale_per_layer, 64);
        }
    }

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkv_       = l0_.alloc_device(M * qkv_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    // Partial scratch only needs the split count of the deepest bucket reachable up to max_seq (64 -> 16 saves 75%).
    max_splits_ = llama_decode_alloc_splits(max_seq_);
    const int slot_rows = std::max(max_decode_batch_, num_slots_);
    d_mid_o_     = l0_.alloc_device((size_t)slot_rows * cfg_.num_heads * max_splits_ * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)slot_rows * cfg_.num_heads * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);

    num_lm_wg_    = (cfg_.vocab_size + 1023) / 1024;
    d_wg_max_val_ = l0_.alloc_device((size_t)max_logits_rows_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_logits_rows_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device((size_t)max_logits_rows_ * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_          = l0_.alloc_device((size_t)max_logits_rows_ * 2 * sizeof(float), 64);
    d_logits_        = l0_.alloc_device((size_t)max_logits_rows_ * cfg_.vocab_size * sizeof(float), 64);

    d_xi8_        = l0_.alloc_device(M * max_k, 64);
    d_sx_         = l0_.alloc_device(M * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);

    if (cfg_.is_exl3) {
        d_exl3_a_f16_    = l0_.alloc_device(M * max_k * sizeof(uint16_t), 64);
        d_exl3_part_out_ = l0_.alloc_device(M * max_part_n * sizeof(uint16_t), 64);
        d_exl3_sx_       = l0_.alloc_device((max_k / 128) * M * sizeof(float), 64);
        d_exl3_xhat_     = l0_.alloc_device(M * sizeof(float), 64);
        d_exl3_zero_i32_ = l0_.alloc_device(64, 64);
        l0_.memset_zero(d_exl3_zero_i32_, 64);
        l0_.sync();
        if (exl3_dp_enabled_) {
            d_exl3_strip_ = l0_.alloc_device(exl3_dp_scratch_bytes(), 64);
            exl3_dp_scratch_ = Exl3DpScratch{d_exl3_strip_, d_exl3_a_f16_, d_xi8_, d_exl3_sx_, d_exl3_xhat_};
        }
    }
    if (xefitq_) {
        xefitq_->scratch.alloc(l0_, M, max_k);
    }

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)std::max(max_batch_, max_logits_rows_) * sizeof(int), 64));
    d_slot_ids_  = l0_.alloc_device(32 * sizeof(int), 64);
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_slot_ids_  = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 2 * sizeof(float), 64));
}

void LlamaDenseEngine::launch_exl3_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec) {
    const bool use_dec = (M <= 16) || exact_dec;
    const bool multi_part = (lin.exl3_parts.size() > 1);
    const int apply_h128 = 1;
    bool prev_prep_valid = false;
    bool prev_used_i8 = false;

    for (size_t pi = 0; pi < lin.exl3_parts.size(); ++pi) {
        const auto& lpart = lin.exl3_parts[pi];
        const auto& part  = lpart.base;
        const int slot = exl3_bits2_index(part.bits2);
        if (slot < 0) {
            throw std::runtime_error("Fail-closed: launch_exl3_linear invalid bits2=" + std::to_string(part.bits2));
        }

        // L2-strip dequant-once prefill: decode each N-strip once into L2 scratch and write BF16 straight into
        // the fused output row (ldc = lin.N, col_off = part.col_offset), eliminating part d2d_2d staging copies.
        if (!use_dec && exl3_dp_enabled_) {
            const Exl3DpPath dp = exl3_dp_choose(cfg_.exl3_prefill_dtype, kLlamaExl3DpAutoInt8,
                                                 part.bits2, M, part.N, part.K);
            if (dp != Exl3DpPath::Legacy) {
                Exl3DpPart dpp;
                dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = apply_h128;
                exl3_dp_launch_part(l0_, exl3_dp_, exl3_dp_scratch_, dp, dpp);
                prev_prep_valid = false;
                prev_used_i8 = false;
                continue;
            }
        }

        // M=1 dual-part fusion (e.g. k+v and gate+up): reads X ONCE via exl3_moe_input_had128_gu_bf16
        // and runs both projections in ONE gy=2 launch via exl3_mul1_moe_dec_b* (bit-exact 0-ULP).
        if (M == 1 && pi + 1 < lin.exl3_parts.size()) {
            const auto& p2 = lin.exl3_parts[pi + 1].base;
            const int moe_slot = exl3_moe_bits2_index(part.bits2);
            if (moe_slot >= 0 && p2.bits2 == part.bits2 && p2.K == part.K && p2.N == part.N) {
                void* a0 = d_exl3_a_f16_;
                void* a1 = static_cast<uint16_t*>(d_exl3_a_f16_) + (size_t)part.K;
                void* o0 = static_cast<uint16_t*>(out) + part.col_offset;
                void* o1 = static_cast<uint16_t*>(out) + p2.col_offset;
                void* null_ptr = nullptr;
                l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(part.K / 128), 1u, 1u, 16u, 1u, 1u,
                           x, part.suh, p2.suh, d_exl3_zero_i32_, null_ptr, a0, a1,
                           1, part.K, 1, 1);
                l0_.launch(k_exl3_moe_dec_[(size_t)moe_slot], (uint32_t)((part.N + 127) / 128), 2u, 1u, 512u, 1u, 1u,
                           a0, part.w_pack, part.svh, o0,
                           a1, p2.w_pack,   p2.svh,   o1,
                           d_exl3_zero_i32_, null_ptr, 1, part.N, part.K, 1, 1, 0, 0, apply_h128);
                prev_prep_valid = false;
                prev_used_i8 = false;
                ++pi;
                continue;
            }
        }

        // Exact M-invariant 32-row decode for C=17..32: one 256-GRF pass over each weight tile
        // (EXL3_DEC_MB32_PAIR) instead of two 16-row weight passes, keeping ndiff=0 vs C=1.
        if (use_dec && M > 16) {
            if (M > 32) throw std::runtime_error("Fail-closed: Llama EXL3 decode M > 32 (got " + std::to_string(M) + ")");
            const bool can_reuse = prev_prep_valid && (pi > 0) && lpart.reuse_prev_suh && !prev_used_i8;
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            ze_kernel_handle_t k_dec32 = k_exl3_dense_dec32_[(size_t)slot];
            if (!k_dec32) {
                throw std::runtime_error("Fail-closed: EXL3 32-row decode kernel missing for bits2=" +
                                         std::to_string(part.bits2) + " (kernel pack needs qwen4_exl3 dec32 kernels)");
            }
            void* dr = multi_part ? d_exl3_part_out_ : out;
            l0_.launch(k_dec32, (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, dr,
                       M, part.N, part.K, apply_h128);
            prev_prep_valid = true;
            prev_used_i8 = false;
            if (multi_part) {
                l0_.d2d_2d(out, (size_t)lin.N * 2, (size_t)part.col_offset * 2,
                           d_exl3_part_out_, (size_t)part.N * 2, (size_t)part.N * 2, (size_t)M);
            }
            continue;
        }
        void* dst = out;
        bool need_d2d = false;
        if (multi_part) {
            if (M == 1) {
                dst = static_cast<uint16_t*>(out) + part.col_offset;
            } else {
                dst = d_exl3_part_out_;
                need_d2d = true;
            }
        }
        const bool want_i8 = !use_dec && dense_exl3_prefill_uses_int8(cfg_.exl3_prefill_dtype, part.bits2);
        const bool can_reuse = prev_prep_valid && (pi > 0) && lpart.reuse_prev_suh && (want_i8 == prev_used_i8);
        if (use_dec) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot], part.bits2, d_exl3_a_f16_, part.w_pack,
                                  part.svh, dst, M, part.N, part.K, apply_h128);
        } else if (want_i8) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                           x, part.suh, d_xi8_, d_exl3_sx_, d_exl3_xhat_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_i8_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_xi8_, d_exl3_sx_, d_exl3_xhat_, part.w_pack, part.svh, dst,
                       M, part.N, part.K, apply_h128);
        } else {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_f16_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        }
        prev_prep_valid = true;
        prev_used_i8 = want_i8;
        if (need_d2d) {
            l0_.d2d_2d(out, (size_t)lin.N * 2, (size_t)part.col_offset * 2,
                       d_exl3_part_out_, (size_t)part.N * 2, (size_t)part.N * 2, (size_t)M);
        }
    }
}

void LlamaDenseEngine::launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec) {
    if (lin.is_exl3) {
        launch_exl3_linear(lin, x, out, M, exact_dec);
        return;
    }
    void* signs = signs_by_k_.at(lin.K);
    bool dpas_safe = ((int64_t)lin.K * 16384LL <= (int64_t)INT32_MAX);
    if (M == 1 || !dpas_safe) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        for (int off = 0; off < M; off += 8) {
            int mc = std::min(8, M - off);
            ze_kernel_handle_t k = (lin.had_block == 64) ? k_dec64_[mc] : k_dec128_[mc];
            void* x_ptr = (uint8_t*)x + (size_t)off * lin.K * 2;
            void* o_ptr = (uint8_t*)out + (size_t)off * lin.N * 2;
            l0_.launch(k, gx, 1, 1, 128, 1, 1,
                       x_ptr, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, o_ptr, lin.N, lin.K);
        }
        return;
    }
    if (M <= 8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        if (verify_w4a8_) {
            ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
            l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int dump0 = 0;
            l0_.launch(k_dpas_m8_sk4_128_, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
        } else {
            ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
            l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int M2 = 2 * M, dump2 = 2;
            ze_kernel_handle_t k_d = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
            l0_.launch(k_d, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        }
        return;
    }
    ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);

    static const bool disable_m256 = env_flag_on("XE_NO_M256_DPAS");
    if (!disable_m256 && k_dpas_m256_ != nullptr && M > 64 && lin.N >= 256 &&
        (lin.N & 15) == 0 && (lin.K & 63) == 0) {
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
        const uint32_t lx = use_l512 ? 512u : 256u;
        const int m_tile = use_l512 ? 256 : 128;
        const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_dpas_m256_, gx, gy, 1, lx, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, M, lin.N, lin.K);
        return;
    }

    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)            { k_dpas = k_dpas_m16_sk4_;  sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)       { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)       { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
    else                    { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }

    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

void LlamaDenseEngine::launch_lm_head(void* norm_in, void* logits_out, int lm_M) {
    if (lm_head_exl3_.is_exl3) {
        const auto& part = lm_head_exl3_.exl3_parts[0].base;
        const int slot = exl3_bits2_index(part.bits2);
        const int apply_h128 = 1;
        if (lm_M > 16) {
            if (lm_M > 32) throw std::runtime_error("Fail-closed: Llama EXL3 lm_head M > 32 (got " + std::to_string(lm_M) + ")");
            const int lidx = exl3_lmhead_bits2_index(part.bits2);
            ze_kernel_handle_t k_dec32 = (lidx >= 0) ? k_exl3_lmhead_dec32_[(size_t)lidx] : nullptr;
            if (!k_dec32) {
                throw std::runtime_error("Fail-closed: EXL3 32-row lm_head decode kernel missing for bits2=" +
                                         std::to_string(part.bits2) + " (kernel pack needs qwen4_exl3 dec32 kernels)");
            }
            l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)lm_M, 1u, 16u, 1u, 1u,
                       norm_in, part.suh, d_exl3_a_f16_, lm_M, part.K);
            l0_.launch(k_dec32, (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, logits_out, lm_M, part.N, part.K, apply_h128);
            return;
        }
        for (int r0 = 0; r0 < lm_M; r0 += 16) {
            const int rm = std::min(16, lm_M - r0);
            void* xr = static_cast<uint16_t*>(norm_in) + (size_t)r0 * (size_t)part.K;
            void* yr = static_cast<float*>(logits_out) + (size_t)r0 * (size_t)part.N;
            l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)rm, 1u, 16u, 1u, 1u,
                       xr, part.suh, d_exl3_a_f16_, rm, part.K);
            l0_.launch(k_exl3_lmhead_dec_[(size_t)slot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, yr, rm, part.N, part.K, apply_h128);
        }
        return;
    }
    float softcap = 0.0f;
    uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
    uint32_t gy_xmx = (uint32_t)((lm_M + 31) / 32);
    l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
               norm_in, lm_head_, logits_out, lm_M, cfg_.vocab_size, cfg_.hidden_size, softcap);
}

void LlamaDenseEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr, int slot,
                                         int out_mode, float mass_temp) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    if (xefitq_ && xefitq_->zipf_embed.loaded) {
        const auto& zr = xefitq_->zipf_embed;
        xefitq_v4_launch_zipf_embed(
            l0_, xefitq_->kernels, d_tok_ids_, zr.gpu.d_row_tier, zr.gpu.d_block_prefix,
            zr.d_tier_bpw_n16, zr.d_tier_payload_off, zr.d_payload_all,
            zr.gpu.d_row_scale, zr.gpu.d_row_offset, zr.gpu.d_suh_bit1, d_hidden_,
            M, static_cast<int>(zr.gpu.index.hdr.vocab_size),
            static_cast<int>(zr.gpu.index.hdr.hidden_size),
            static_cast<int>(zr.gpu.index.hdr.k_pad),
            static_cast<int>(zr.gpu.index.hdr.num_tiers), zr.z_flags);
    } else {
        l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(M, l, name, [&] { return packed_linear_bytes(weight); }, launch);
        };
        auto [kc, vc, ks, vs] = kv_slots_.at(lw, slot);

        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        if (xefitq_) {
            l0_.ts_project(M, l, "qkv_proj", [&] { return xefitq_->qkv_bytes(l); },
                           [&] { xefitq_->launch_qkv(l0_, l, d_norm_, d_qkv_, M, Hq * D, Hkv * D); });
        } else {
            project("qkv_proj", lw.qkv_proj, [&] { launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M); });
        }

        void* qn = cfg_.has_qk_norm ? lw.q_norm : d_dummy_;
        void* kn = cfg_.has_qk_norm ? lw.k_norm : d_dummy_;
        int has_qkn = cfg_.has_qk_norm ? 1 : 0;
        if (kv_int8_) {
            l0_.launch(k_qkv_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, kc, vc, ks, vs,
                       Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, kc, vc, Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        }

        if (M > max_decode_batch_) {
            if (kv_int8_) {
                l0_.launch(k_attn_pre_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, kc, vc, ks, vs, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            } else if (k_attn_pre_xmx_ != nullptr) {
                if (D == 256) {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 15) / 16), (uint32_t)Hkv, (uint32_t)((gqa + 3) / 4),
                               512, 1, 1, d_q_, kc, vc, d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                } else {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, kc, vc, d_positions_, d_attn_out_,
                               M, Hq, Hkv, attn_scale);
                }
            } else {
                l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                           d_q_, kc, vc, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            }
        } else {
            ze_kernel_handle_t k_dec_active = kv_int8_ ? k_attn_dec_i8_ : k_attn_dec_;
            const bool slm_dec = llama_is_slm_attn(l0_, k_dec_active);
            const uint32_t lx_dec = slm_dec ? (uint32_t)(std::max(8, gqa) * 16) : (uint32_t)(gqa * 16);
            const int ns_dec = (slm_dec && D == 256 && Hkv <= 4 && num_splits > 1)
                                   ? std::min(max_splits_, num_splits * 4)
                                   : num_splits;
            if (kv_int8_) {
                l0_.launch(k_attn_dec_i8_, (uint32_t)ns_dec, (uint32_t)Hkv, (uint32_t)M,
                           lx_dec, 1, 1,
                           d_q_, kc, vc, ks, vs, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, ns_dec, 0, 0, attn_scale);
            } else {
                l0_.launch(k_attn_dec_, (uint32_t)ns_dec, (uint32_t)Hkv, (uint32_t)M,
                           lx_dec, 1, 1,
                           d_q_, kc, vc, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, ns_dec, 0, 0, attn_scale);
            }
            if (ns_dec > 1) {
                uint32_t lx_s2 = (D < 256) ? (uint32_t)D : 256u;
                l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, lx_s2, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns_dec);
            }
        }

        if (xefitq_) {
            l0_.ts_project(M, l, "o_proj", [&] { return xefitq_->o_bytes(l); },
                           [&] { xefitq_->launch_o(l0_, l, d_attn_out_, d_o_out_, M, H); });
        } else {
            project("o_proj", lw.o_proj, [&] { launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M); });
        }

        l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        if (xefitq_) {
            bool fused_silu = false;
            l0_.ts_project(M, l, "mlp_gate_up", [&] { return xefitq_->mlp_gu_bytes(l); }, [&] {
                fused_silu = xefitq_->launch_mlp_gateup_maybe_silu(l0_, l, d_norm_, d_mlp_gu_, d_mlp_act_, M, cfg_.intermediate_size);
            });
            if (!fused_silu) {
                l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                           d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            }
            l0_.ts_project(M, l, "mlp_down", [&] { return xefitq_->mlp_down_bytes(l); },
                           [&] { xefitq_->launch_down(l0_, l, d_mlp_act_, d_mlp_out_, M, H); });
        } else {
            project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M); });
            l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            project("mlp_down", lw.mlp_down, [&] { launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M); });
        }
    }

    if (!compute_lm_head) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_hidden_, d_mlp_out_, H);
        return;
    }

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hid = (M <= max_decode_batch_)
                   ? d_hidden_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    void* lm_mlp = (M <= max_decode_batch_)
                   ? d_mlp_out_
                   : static_cast<void*>(static_cast<uint16_t*>(d_mlp_out_) + (size_t)(M - 1) * H);
    l0_.launch(k_add_rmsnorm_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    void* lm_out = logits_ptr ? logits_ptr : d_logits_;
    l0_.ts_project(M, -1, "lm_head", [&] {
        return lm_head_exl3_.is_exl3 ? exl3_parts_bytes(lm_head_exl3_.exl3_parts) : size_t(cfg_.vocab_size) * H * 2;
    }, [&] { launch_lm_head(d_norm_, lm_out, lm_M); });
    if (out_mode == 1 || out_mode == 2) {
        constexpr int K = GpuTop64Mass::K;
        constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   lm_out, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
        if (out_mode == 2) {
            for (int r = 0; r < lm_M; ++r) {
                void* logits_row = static_cast<float*>(lm_out) + (size_t)r * (size_t)cfg_.vocab_size;
                void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
                void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
                void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
                l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                           logits_row, top_row, mpart_row, cfg_.vocab_size, mass_temp);
                l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                           mpart_row, mass_row, num_wg);
            }
        }
    } else {
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
                   lm_out, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
        l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    }
}

void LlamaDenseEngine::enqueue_slots(int C, int num_splits, int out_mode, float mass_temp) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;
    const int64_t kv_slot_stride = (int64_t)max_seq_ * (int64_t)Hkv * (int64_t)D;
    const int64_t scale_slot_stride = (int64_t)max_seq_ * (int64_t)Hkv;
    ze_kernel_handle_t k_dec_slots_bf16 = (D == 256) ? k_attn_dec_slots_d256_ : k_attn_dec_slots_bf16_;
    if (!k_dec_slots_bf16 || !k_qkv_rope_slots_bf16_ || (kv_int8_ && !k_attn_dec_slots_i8_)) {
        throw std::runtime_error("Fail-closed: Llama multi-slot pointer-table kernels are not loaded");
    }
    const bool slm_dec = llama_is_slm_attn(l0_, kv_int8_ ? k_attn_dec_slots_i8_ : k_dec_slots_bf16);
    const uint32_t lx_dec = slm_dec ? (uint32_t)(std::max(8, gqa) * 16) : (uint32_t)(gqa * 16);
    const int ns_dec = (slm_dec && D == 256 && Hkv <= 4 && num_splits > 1)
                           ? std::min(max_splits_, num_splits * 4)
                           : num_splits;

    if (xefitq_ && xefitq_->zipf_embed.loaded) {
        const auto& zr = xefitq_->zipf_embed;
        xefitq_v4_launch_zipf_embed(
            l0_, xefitq_->kernels, d_tok_ids_, zr.gpu.d_row_tier, zr.gpu.d_block_prefix,
            zr.d_tier_bpw_n16, zr.d_tier_payload_off, zr.d_payload_all,
            zr.gpu.d_row_scale, zr.gpu.d_row_offset, zr.gpu.d_suh_bit1, d_hidden_,
            C, static_cast<int>(zr.gpu.index.hdr.vocab_size),
            static_cast<int>(zr.gpu.index.hdr.hidden_size),
            static_cast<int>(zr.gpu.index.hdr.k_pad),
            static_cast<int>(zr.gpu.index.hdr.num_tiers), zr.z_flags);
    } else {
        l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)C, 1, 256, 1, 1,
                   embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)C, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)C, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        if (xefitq_) {
            xefitq_->launch_qkv(l0_, l, d_norm_, d_qkv_, C, Hq * D, Hkv * D);
        } else {
            launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, C, /*exact_dec=*/true);
        }

        void* qn = cfg_.has_qk_norm ? lw.q_norm : d_dummy_;
        void* kn = cfg_.has_qk_norm ? lw.k_norm : d_dummy_;
        int has_qkn = cfg_.has_qk_norm ? 1 : 0;
        if (kv_int8_) {
            l0_.launch(k_qkv_rope_slots_i8_, (uint32_t)(Hq + Hkv), (uint32_t)C, 1u, (uint32_t)(D / 2), 1u, 1u,
                       d_qkv_, d_positions_, d_slot_ids_, d_inv_freq_, qn, kn,
                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                       Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps,
                       (long)kv_slot_stride, (long)scale_slot_stride);
            l0_.launch(k_attn_dec_slots_i8_, (uint32_t)ns_dec, (uint32_t)Hkv, (uint32_t)C,
                       lx_dec, 1u, 1u,
                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_positions_,
                       d_mid_o_, d_mid_ml_, d_attn_out_,
                       Hq, Hkv, D, ns_dec, 0, 0, attn_scale,
                       d_slot_ids_, (long)kv_slot_stride, (long)scale_slot_stride);
        } else {
            l0_.launch(k_qkv_rope_slots_bf16_, (uint32_t)(Hq + Hkv), (uint32_t)C, 1u, (uint32_t)(D / 2), 1u, 1u,
                       d_qkv_, d_positions_, d_slot_ids_, d_inv_freq_, qn, kn,
                       d_q_, lw.k_cache, lw.v_cache,
                       Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps, (long)kv_slot_stride);
            l0_.launch(k_dec_slots_bf16, (uint32_t)ns_dec, (uint32_t)Hkv, (uint32_t)C,
                       lx_dec, 1u, 1u,
                       d_q_, lw.k_cache, lw.v_cache, d_positions_,
                       d_mid_o_, d_mid_ml_, d_attn_out_,
                       Hq, Hkv, D, ns_dec, 0, 0, attn_scale,
                       d_slot_ids_, (long)kv_slot_stride);
        }
        if (ns_dec > 1) {
            uint32_t lx_s2 = (D < 256) ? (uint32_t)D : 256u;
            l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)C, 1u, lx_s2, 1u, 1u,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns_dec);
        }

        if (xefitq_) {
            xefitq_->launch_o(l0_, l, d_attn_out_, d_o_out_, C, H);
        } else {
            launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, C, /*exact_dec=*/true);
        }

        l0_.launch(k_add_rmsnorm_, (uint32_t)C, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        if (xefitq_) {
            const bool fused_silu = xefitq_->launch_mlp_gateup_maybe_silu(
                l0_, l, d_norm_, d_mlp_gu_, d_mlp_act_, C, cfg_.intermediate_size);
            if (!fused_silu) {
                l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)C, 1, 256, 1, 1,
                           d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            }
            xefitq_->launch_down(l0_, l, d_mlp_act_, d_mlp_out_, C, H);
        } else {
            launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, C, /*exact_dec=*/true);
            l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)C, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, C, /*exact_dec=*/true);
        }
    }

    l0_.launch(k_add_rmsnorm_, (uint32_t)C, 1, 1, 256, 1, 1,
               d_hidden_, d_mlp_out_, final_norm_, d_norm_, H, cfg_.rms_norm_eps);

    launch_lm_head(d_norm_, d_logits_, C);

    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)C, 1, 256, 1, 1,
               d_logits_, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
    l0_.launch(k_argmax_s2_, (uint32_t)C, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);

    if (out_mode == 1 || out_mode == 2) {
        constexpr int K = GpuTop64Mass::K;
        constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)C, 1u, 256u, 1u, 1u,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)C, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
        if (out_mode == 2) {
            for (int r = 0; r < C; ++r) {
                void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * (size_t)cfg_.vocab_size;
                void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
                void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
                void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
                l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                           logits_row, top_row, mpart_row, cfg_.vocab_size, mass_temp);
                l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                           mpart_row, mass_row, num_wg);
            }
        }
    }
}

void LlamaDenseEngine::record_m1_graphs() {
    for (int b = 0; b < 6; ++b) {
        auto cl = l0_.begin_record();
        l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, num_splits_for_bucket(b), true, d_logits_, 0);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_m1_topk_graph(int bucket) {
    if (graph_m1_topk_[bucket] != nullptr) return graph_m1_topk_[bucket];
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, num_splits_for_bucket(bucket), true, d_logits_, 0, /*out_mode=*/1, 0.0f);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.end_record(cl);
    graph_m1_topk_[bucket] = cl;
    return cl;
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_m1_mass_graph(int bucket, float temperature) {
    if (graph_m1_mass_temp_ != temperature) {
        for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
        graph_m1_mass_temp_ = temperature;
    }
    if (graph_m1_mass_[bucket] != nullptr) return graph_m1_mass_[bucket];
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, num_splits_for_bucket(bucket), true, d_logits_, 0, /*out_mode=*/2, temperature);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     2 * sizeof(float));
    l0_.end_record(cl);
    graph_m1_mass_[bucket] = cl;
    return cl;
}

void LlamaDenseEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                     int* out_next_tokens, bool compute_lm_head,
                                     float* dump_last_logits, bool compute_topk) {
    prefill_slot(0, tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, compute_topk);
}

void LlamaDenseEngine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                                    int* out_next_tokens, bool compute_lm_head,
                                    float* dump_last_logits, bool compute_topk) {
    eval_prefill_rows_ = 0;
    decode_rows_ = 0;
    invalidate_m1_sample_cache();
    invalidate_slots_sample_cache();
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::prefill_slot slot out of range");
    }
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("LlamaDenseEngine::prefill_slot M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in forward_batch must be contiguous and increasing");
        }
    }

    if (slot == 0 && use_graph_replay_ && M == 1 && compute_lm_head && !l0_.ts_mbu_decode(M)) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int p = positions[0];
        int b = split_bucket_for_pos(p);
        h_graph_tok_[0] = tok_ids[0];
        h_graph_pos_[0] = p;
        const bool topk_ok = (dump_last_logits == nullptr) && (cfg_.vocab_size <= 128 * 256 * 12);
        int mode = 0;
        if (topk_ok) {
            if (m1_sample_hint_ == 2 && m1_mass_hint_temp_ > 0.0f) mode = 2;
            else if (compute_topk || m1_sample_hint_ == 1) mode = 1;
        }
        if (mode == 2) {
            l0_.execute_recorded(get_or_record_m1_mass_graph(b, m1_mass_hint_temp_));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_mass_ready_ = true;
            m1_mass_ready_temp_ = m1_mass_hint_temp_;
            m1_topk_consumed_ = compute_topk;
            return;
        }
        if (mode == 1) {
            l0_.execute_recorded(get_or_record_m1_topk_graph(b));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_topk_consumed_ = compute_topk;
            return;
        }
        l0_.execute_recorded(graph_m1_[b]);
        if (out_next_tokens) out_next_tokens[0] = h_graph_out_[0];
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }
    if (slot == 0 && use_graph_replay_ && M >= 2 && M <= max_decode_batch_ && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int b = split_bucket_for_pos(positions[M - 1]);
        ze_command_list_handle_t cl = get_or_record_verify_graph(M, b);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits,
                    static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    int max_pos = positions[M - 1];
    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }

    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    int num_splits = num_splits_for_bucket(split_bucket_for_pos(max_pos));
    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;

    imm_dirty_ = true;
    const bool ts_prof = (l0_.ts_enabled_ && M > max_decode_batch_) || l0_.ts_mbu_decode(M);
    auto t_ts0 = std::chrono::steady_clock::now();
    if (ts_prof) l0_.ts_begin();
    enqueue_step_body(M, num_splits, compute_lm_head, logits_ptr, slot);
    if (ts_prof) {
        l0_.sync();
        imm_dirty_ = false;
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "llama M=%d pos0=%d", M, positions[0]);
        l0_.ts_dump(tag, wms);
    }

    if (!compute_lm_head) {
        eval_prefill_rows_ = M;
        return;
    }

    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (dump_last_logits != nullptr) {
        l0_.d2h(dump_last_logits,
                static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

void LlamaDenseEngine::copy_kv_prefix(int src_slot, int dst_slot, int n_tokens) {
    if (src_slot < 0 || src_slot >= num_slots_ || dst_slot < 0 || dst_slot >= num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::copy_kv_prefix slot out of range");
    }
    if (n_tokens < 0 || n_tokens > max_seq_) {
        throw std::runtime_error("LlamaDenseEngine::copy_kv_prefix n_tokens out of range");
    }
    if (n_tokens == 0 || src_slot == dst_slot) return;
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    const size_t rows = (size_t)n_tokens * (size_t)cfg_.num_kv_heads;
    const size_t data_bytes = rows * (size_t)cfg_.head_dim * (kv_int8_ ? sizeof(int8_t) : sizeof(uint16_t));
    const size_t scale_bytes = kv_int8_ ? rows * sizeof(float) : 0;
    for (const auto& lw : layers_) {
        const auto dst = kv_slots_.at(lw, dst_slot), src = kv_slots_.at(lw, src_slot);
        l0_.d2d(dst.k, src.k, data_bytes);
        l0_.d2d(dst.v, src.v, data_bytes);
        if (kv_int8_) {
            l0_.d2d(dst.ks, src.ks, scale_bytes);
            l0_.d2d(dst.vs, src.vs, scale_bytes);
        }
    }
    l0_.sync();
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_slots_graph(int C, int bucket, int out_mode, float mass_temp) {
    auto& graphs = (out_mode == 0) ? graph_slots_ : (out_mode == 1 ? graph_slots_topk_ : graph_slots_mass_);
    if (out_mode == 2 && graph_slots_mass_temp_ != mass_temp) {
        for (auto& [k, cl] : graph_slots_mass_) {
            (void)k;
            if (cl) l0_.destroy_recorded(cl);
        }
        graph_slots_mass_.clear();
        graph_slots_mass_temp_ = mass_temp;
    }
    const int key = (C << 4) | bucket;
    auto it = graphs.find(key);
    if (it != graphs.end()) return it->second;

    const int num_splits = num_splits_for_bucket(bucket);
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_,  (size_t)C * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_,  (size_t)C * sizeof(int));
    l0_.h2d(d_slot_ids_,  h_slot_ids_,   (size_t)C * sizeof(int));
    enqueue_slots(C, num_splits, out_mode, mass_temp);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)C * sizeof(int));
    if (out_mode == 1 || out_mode == 2) {
        constexpr int K = GpuTop64Mass::K;
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)C * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)C * K * sizeof(int));
        if (out_mode == 2) l0_.d2h(h_mass_, d_mass_, (size_t)C * 2 * sizeof(float));
    }
    l0_.end_record(cl);
    graphs.emplace(key, cl);
    return cl;
}

bool LlamaDenseEngine::decode_slots_planned(int num_active, const int* slot_ids, const int* tok_ids,
                                            const int* positions, int* out_next_tokens, int out_mode, float mass_temp) {
    invalidate_m1_sample_cache();
    invalidate_slots_sample_cache();
    if (num_active < 1 || num_active > 32 || num_active > num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::decode_slots_planned num_active out of range");
    }
    if (out_mode < 0 || out_mode > 2) {
        throw std::runtime_error("LlamaDenseEngine::decode_slots_planned invalid out_mode");
    }
    int max_pos = 0;
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots_planned invalid slot_id");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots_planned token ID out of range");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots_planned position out of range");
        }
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    const int bucket = split_bucket_for_pos(max_pos);
    decode_rows_ = num_active;
    if (use_graph_replay_) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        for (int i = 0; i < num_active; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
            h_slot_ids_[i] = slot_ids[i];
        }
        ze_command_list_handle_t cl = get_or_record_slots_graph(num_active, bucket, out_mode, mass_temp);
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
    } else {
        int rslot = (host_ring_idx_++ & 255) * max_batch_;
        if (host_ring_idx_ % 256 == 0) l0_.sync();
        int* ht = h_tok_ids_ + rslot;
        int* hp = h_positions_ + rslot;
        for (int i = 0; i < num_active; ++i) {
            ht[i] = tok_ids[i];
            hp[i] = positions[i];
            h_slot_ids_[i] = slot_ids[i];
        }
        l0_.h2d(d_tok_ids_,   ht, (size_t)num_active * sizeof(int));
        l0_.h2d(d_positions_, hp, (size_t)num_active * sizeof(int));
        l0_.h2d(d_slot_ids_,  h_slot_ids_, (size_t)num_active * sizeof(int));
        enqueue_slots(num_active, num_splits_for_bucket(bucket), out_mode, mass_temp);
        l0_.d2h(h_out_tok_, d_out_tok_, (size_t)num_active * sizeof(int));
        if (out_mode == 1 || out_mode == 2) {
            constexpr int K = GpuTop64Mass::K;
            l0_.d2h(h_topk_val_, d_topk_val_, (size_t)num_active * K * sizeof(float));
            l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)num_active * K * sizeof(int));
            if (out_mode == 2) l0_.d2h(h_mass_, d_mass_, (size_t)num_active * 2 * sizeof(float));
        }
        l0_.sync();
        imm_dirty_ = false;
        if (out_next_tokens) {
            for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_out_tok_[i];
        }
    }
    slots_out_rows_ = num_active;
    slots_topk_ready_ = (out_mode == 1 || out_mode == 2);
    slots_mass_ready_ = (out_mode == 2);
    slots_mass_temp_ = mass_temp;
    return true;
}

void LlamaDenseEngine::decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                                    const int* positions, int* out_next_tokens,
                                    float* dump_all_logits) {
    invalidate_m1_sample_cache();
    invalidate_slots_sample_cache();
    if (num_active < 1 || num_active > 32 || num_active > num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::decode_slots num_active out of range");
    }
    int max_pos = 0;
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots invalid slot_id");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots token ID out of range");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots position out of range");
        }
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    const int bucket = split_bucket_for_pos(max_pos);
    if (use_graph_replay_ && num_active == 1 && slot_ids[0] == 0 &&
        dump_all_logits == nullptr && cfg_.vocab_size <= 128 * 256 * 12) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        h_graph_tok_[0] = tok_ids[0];
        h_graph_pos_[0] = positions[0];
        if (m1_sample_hint_ == 2 && m1_mass_hint_temp_ > 0.0f) {
            l0_.execute_recorded(get_or_record_m1_mass_graph(bucket, m1_mass_hint_temp_));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_mass_ready_ = true;
            m1_mass_ready_temp_ = m1_mass_hint_temp_;
            decode_rows_ = 1;
            return;
        }
        if (m1_sample_hint_ == 1) {
            l0_.execute_recorded(get_or_record_m1_topk_graph(bucket));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            decode_rows_ = 1;
            return;
        }
        l0_.execute_recorded(graph_m1_[bucket]);
        if (out_next_tokens) out_next_tokens[0] = h_graph_out_[0];
        decode_rows_ = 1;
        return;
    }
    decode_slots_planned(num_active, slot_ids, tok_ids, positions, out_next_tokens, 0, 0.0f);
    if (dump_all_logits != nullptr) {
        l0_.d2h(dump_all_logits, d_logits_, (size_t)num_active * (size_t)cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_verify_graph(int M, int bucket) {
    if (graph_verify_[M][bucket] != nullptr) return graph_verify_[M][bucket];
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
    enqueue_step_body(M, num_splits_for_bucket(bucket), true, d_logits_, 0);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
    l0_.end_record(cl);
    graph_verify_[M][bucket] = cl;
    return cl;
}

void LlamaDenseEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_logits_rows_ || K < 1 || K > 64) {
        throw std::runtime_error("Llama read_topk_logits invalid rows/K");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    if (rows == 1 && m1_topk_ready_) {
        m1_topk_consumed_ = true;
        std::memcpy(out_val, h_topk_val_, (size_t)K * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)K * sizeof(int));
        return;
    }
    if (slots_topk_ready_ && rows <= slots_out_rows_) {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out_val + (size_t)r * K, h_topk_val_ + (size_t)r * 64, (size_t)K * sizeof(float));
            std::memcpy(out_idx + (size_t)r * K, h_topk_idx_ + (size_t)r * 64, (size_t)K * sizeof(int));
        }
        return;
    }
    if (rows == 1 && use_graph_replay_) {
        m1_sample_hint_ = 1;
    }
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    int n_cand = num_wg * K;
    l0_.launch(k_topk_s2_, 1, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * K * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * K * sizeof(int));
    l0_.sync();
}

void LlamaDenseEngine::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    if (rows < 1 || rows > max_logits_rows_) {
        throw std::runtime_error("Llama read_top64_and_mass_batch invalid rows");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    if (rows == 1 && m1_mass_ready_ && m1_mass_ready_temp_ == temperature) {
        m1_topk_consumed_ = true;
        std::memcpy(out[0].val, h_topk_val_, K * sizeof(float));
        std::memcpy(out[0].idx, h_topk_idx_, K * sizeof(int));
        out[0].mass        = h_mass_[0];
        out[0].row_has_nan = h_mass_[1] != 0.0f;
        return;
    }
    if (rows == 1 && use_graph_replay_ && temperature > 0.0f) {
        m1_sample_hint_ = 2;
        m1_mass_hint_temp_ = temperature;
    }
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool reuse_topk = (rows == 1 && m1_topk_ready_);
    if (!reuse_topk) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1u, 256u, 1u, 1u,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
    } else {
        m1_topk_consumed_ = true;
    }
    for (int r = 0; r < rows; ++r) {
        void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * (size_t)cfg_.vocab_size;
        void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
        void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
        void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
        l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                   mpart_row, mass_row, num_wg);
    }
    if (!reuse_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * K * sizeof(int));
    }
    l0_.d2h(h_mass_,     d_mass_,     (size_t)rows * 2 * sizeof(float));
    l0_.sync();
    for (int r = 0; r < rows; ++r) {
        std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
        std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
        out[r].mass        = h_mass_[(size_t)r * 2 + 0];
        out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
    }
}

void LlamaDenseEngine::read_top64_and_mass_rows(int n, const float* temperatures, GpuTop64Mass* out) {
    if (n < 1 || n > max_logits_rows_) {
        throw std::runtime_error("Llama read_top64_and_mass_rows invalid rows");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    if (n == 1 && m1_mass_ready_ && m1_mass_ready_temp_ == temperatures[0] && slots_out_rows_ == 0) {
        m1_topk_consumed_ = true;
        std::memcpy(out[0].val, h_topk_val_, K * sizeof(float));
        std::memcpy(out[0].idx, h_topk_idx_, K * sizeof(int));
        out[0].mass        = h_mass_[0];
        out[0].row_has_nan = h_mass_[1] != 0.0f;
        return;
    }
    const bool topk_cached = slots_topk_ready_ && slots_out_rows_ == n;
    bool all_mass_cached = slots_mass_ready_ && slots_out_rows_ == n;
    if (all_mass_cached) {
        for (int r = 0; r < n; ++r) {
            if (temperatures[r] > 0.0f && temperatures[r] != slots_mass_temp_) {
                all_mass_cached = false;
                break;
            }
        }
    }
    if (topk_cached && all_mass_cached) {
        for (int r = 0; r < n; ++r) {
            std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
            std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
            if (temperatures[r] > 0.0f) {
                out[r].mass        = h_mass_[(size_t)r * 2 + 0];
                out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
            } else {
                out[r].mass        = 0.0f;
                out[r].row_has_nan = false;
            }
        }
        return;
    }
    if (!topk_cached) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)n, 1u, 256u, 1u, 1u,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)n, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
    }
    bool any_mass = false;
    for (int r = 0; r < n; ++r) {
        if (!(temperatures[r] > 0.0f)) continue;
        void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * (size_t)cfg_.vocab_size;
        void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
        void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
        void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperatures[r]);
        l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                   mpart_row, mass_row, num_wg);
        any_mass = true;
    }
    if (!topk_cached) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)n * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)n * K * sizeof(int));
    }
    if (any_mass) l0_.d2h(h_mass_, d_mass_, (size_t)n * 2 * sizeof(float));
    if (!topk_cached || any_mass) l0_.sync();
    for (int r = 0; r < n; ++r) {
        std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
        std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
        if (temperatures[r] > 0.0f) {
            out[r].mass        = h_mass_[(size_t)r * 2 + 0];
            out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
        } else {
            out[r].mass        = 0.0f;
            out[r].row_has_nan = false;
        }
    }
}

void LlamaDenseEngine::read_last_logits_row(int row, float* dst) {
    if (row < 0 || row >= decode_rows_) {
        throw std::runtime_error("Fail-closed: decoded logits row outside the latest decode_slots batch");
    }
    l0_.d2h(dst, static_cast<float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size,
            (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
}

void LlamaDenseEngine::read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out) {
    if (row < 0 || row >= max_logits_rows_) {
        throw std::runtime_error("Llama read_top64_and_mass_row invalid row");
    }
    if (row == 0) {
        read_top64_and_mass_batch(1, temperature, &out);
        return;
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    void* logits_row = static_cast<float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               logits_row, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               logits_row, d_topk_val_, d_mass_part_, cfg_.vocab_size, temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_mass_part_, d_mass_, num_wg);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     2 * sizeof(float));
    l0_.sync();
    std::memcpy(out.val, h_topk_val_, K * sizeof(float));
    std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
    out.mass = h_mass_[0];
    out.row_has_nan = h_mass_[1] != 0.0f;
}

void LlamaDenseEngine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    read_top64_and_mass_batch(1, temperature, &out);
}

void LlamaDenseEngine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    invalidate_m1_sample_cache();
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest compute_lm_head=false forward");
    }
    if (rows > max_logits_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    const int H = cfg_.hidden_size;
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)row0 * (size_t)H;
    l0_.launch(k_rmsnorm_, (uint32_t)rows, 1, 1, 256, 1, 1,
               hid, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    launch_lm_head(d_norm_, d_logits_, rows);
    l0_.d2h(dst, d_logits_, (size_t)rows * (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

namespace {
struct LlamaT2KvDev {
    L0Runtime& l0;
    std::vector<LlamaLayerWeights>& layers;
    int Hkv, D, max_seq;
    bool kv_int8;

    uint8_t* plane_base(int layer, int plane) const {
        auto& lw = layers[(size_t)layer];
        switch (plane) {
            case 0: return static_cast<uint8_t*>(lw.k_cache);
            case 1: return static_cast<uint8_t*>(lw.v_cache);
            case 2: return kv_int8 ? static_cast<uint8_t*>(lw.k_scale) : nullptr;
            case 3: return kv_int8 ? static_cast<uint8_t*>(lw.v_scale) : nullptr;
            default: return nullptr;
        }
    }
    void read_rows(int layer, int plane, int slot, int pos0, int rows, uint8_t* dst) {
        uint8_t* base = plane_base(layer, plane);
        if (!base) return;
        const size_t row_bytes = (size_t)Hkv * (size_t)D * (plane < 2 ? (kv_int8 ? 1u : 2u) : 0u);
        size_t bytes;
        size_t off;
        if (plane < 2) {
            const size_t elem = kv_int8 ? 1u : 2u;
            off = ((size_t)slot * (size_t)max_seq + (size_t)pos0) * row_bytes;
            bytes = (size_t)rows * row_bytes;
            (void)elem;
        } else {
            off = ((size_t)slot * (size_t)max_seq + (size_t)pos0) * (size_t)Hkv * sizeof(float);
            bytes = (size_t)rows * (size_t)Hkv * sizeof(float);
        }
        l0.d2h(dst, base + off, bytes);
    }
    void write_rows(int layer, int plane, int slot, int pos0, int rows, const uint8_t* src) {
        uint8_t* base = plane_base(layer, plane);
        if (!base) return;
        if (plane < 2) {
            const size_t row_bytes = (size_t)Hkv * (size_t)D * (kv_int8 ? 1u : 2u);
            const size_t off = ((size_t)slot * (size_t)max_seq + (size_t)pos0) * row_bytes;
            l0.h2d(base + off, src, (size_t)rows * row_bytes);
        } else {
            const size_t off = ((size_t)slot * (size_t)max_seq + (size_t)pos0) * (size_t)Hkv * sizeof(float);
            l0.h2d(base + off, src, (size_t)rows * (size_t)Hkv * sizeof(float));
        }
    }
    void flush() { l0.sync(); }
    void poison() noexcept { l0.dma_fault_poisoned_ = true; }
};
} // namespace

void LlamaDenseEngine::init_t2_prefix_cache(const std::string& model_dir, int64_t budget_mb) {
    if (t2_cache_) return;
    const size_t avail = llama_t2_mem_available_bytes();
    const size_t budget = llama_t2_select_budget_bytes(avail, budget_mb);
    if (budget_mb == 0) return;
    if (budget == 0) {
        std::fprintf(stderr, "[WARNING] [prefix-cache] Llama Tier-2 disabled: MemAvailable %.2f GiB < 8 GiB (budget_mb=%lld)\n",
                     avail / 1073741824.0, (long long)budget_mb);
        return;
    }
    if (budget_mb > 0 && (uint64_t)budget_mb > (budget >> 20)) {
        std::fprintf(stderr,
            "[WARNING] [prefix-cache] --prefix-cache-mb %lld clamped to %zu MiB (25%% of %.2f GiB MemAvailable)\n",
            (long long)budget_mb, budget >> 20, avail / 1073741824.0);
    }
    LlamaT2Identity id;
    id.kv_int8 = kv_int8_ ? 1u : 0u;
    id.num_layers = (uint32_t)cfg_.num_layers;
    id.num_kv_heads = (uint32_t)cfg_.num_kv_heads;
    id.head_dim = (uint32_t)cfg_.head_dim;
    id.max_seq = (uint32_t)max_seq_;
    uint64_t fp = 1469598103934665603ull;
    auto mix = [&fp](uint64_t v) { fp ^= v; fp *= 1099511628211ull; };
    mix((uint64_t)cfg_.hidden_size);
    mix((uint64_t)cfg_.intermediate_size);
    mix((uint64_t)cfg_.num_layers);
    mix((uint64_t)cfg_.num_heads);
    mix((uint64_t)cfg_.num_kv_heads);
    mix((uint64_t)cfg_.head_dim);
    mix((uint64_t)cfg_.vocab_size);
    mix((uint64_t)id.kv_int8);
    for (unsigned char c : model_dir) { fp ^= c; fp *= 1099511628211ull; }
    id.model_fingerprint = fp;
    t2_cache_ = std::make_unique<LlamaPrefixCache>(id, budget, kLlamaT2BlockTokens);
}

LlamaT2Hit LlamaDenseEngine::restore_t2_prefix(const std::vector<int>& prompt, int min_len, int slot) {
    if (!t2_cache_) return {};
    if (slot < 0 || slot >= num_slots_) throw std::runtime_error("Llama restore_t2_prefix slot out of range");
    auto [entry, common] = t2_cache_->find_best(prompt);
    if ((!entry || common < min_len) && t2_nvme_) {
        llama_promote_from_nvme(*t2_cache_, *t2_nvme_, prompt);
        auto again = t2_cache_->find_best(prompt);
        entry = again.first;
        common = again.second;
    }
    if (!entry || common < min_len) return {};
    LlamaT2KvDev dev{l0_, layers_, cfg_.num_kv_heads, cfg_.head_dim, max_seq_, kv_int8_};
    std::string why;
    LlamaT2Hit hit = t2_cache_->restore(dev, *entry, common, slot, why);
    if (hit.len == 0) {
        std::fprintf(stderr, "[prefix-cache] Tier-2 restore refused (%s); prefilling prefix\n", why.c_str());
    }
    return hit;
}

bool LlamaDenseEngine::capture_t2_prefix(const std::vector<int>& tokens, int slot) {
    if (!t2_cache_) return false;
    if (slot < 0 || slot >= num_slots_) throw std::runtime_error("Llama capture_t2_prefix slot out of range");
    LlamaT2KvDev dev{l0_, layers_, cfg_.num_kv_heads, cfg_.head_dim, max_seq_, kv_int8_};
    try {
        return t2_cache_->capture(dev, tokens, slot);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

} // namespace xe2
