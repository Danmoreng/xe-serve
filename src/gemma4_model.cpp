// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "gemma4_model.hpp"
#include "host_prefix_nvme.hpp"
#include "host_util.hpp"
#include "loader_common.hpp"
#include "gemma4_xmx_policy.hpp"
#include "vram_reserve.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "qwen4_prefix_cache.hpp" // Q4PrefixCache::select_budget_bytes: one host-RAM budget rule for both Tier-2 caches
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace xe2 {

namespace {
inline float round_f32_to_bf16_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

// Concatenate a list of PackedLinear projections along N (output cols) into pinned host buffer, then H2D.
struct StagingBuf {
    L0Runtime& l0;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& r, size_t bytes) : l0(r), cap(bytes) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(bytes, 64));
    }
    void ensure(size_t bytes) {
        if (bytes > cap) {
            cap = bytes;
            ptr = static_cast<uint8_t*>(l0.alloc_host(bytes, 64));
        }
    }
};


PackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                               const std::vector<std::string>& prefixes, int had_block,
                               int expected_K = 0, int expected_N = 0) {
    int K = 0, N_tot = 0;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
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
        if (pk % 64 != 0) {
            throw std::runtime_error("Fail-closed K not divisible by 64 for " + pfx);
        }
        check_tensor(q, pfx + ".q_pack", "I32", {pk / 8, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {pk / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});
        if (K == 0) K = pk;
        else if (K != pk) throw std::runtime_error("K mismatch in fused linear " + pfx);
        N_tot += pn;
        parts.push_back({&q, &u, &d, pn});
    }

    if (expected_K > 0 && K != expected_K) {
        throw std::runtime_error("Fail-closed K mismatch in fused linear " + prefixes[0] +
                                 ": expected " + std::to_string(expected_K) + ", got " + std::to_string(K));
    }
    if (expected_N > 0 && N_tot != expected_N) {
        throw std::runtime_error("Fail-closed N mismatch in fused linear " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) + ", got " + std::to_string(N_tot));
    }
    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t d_bytes = (size_t)N_tot * sizeof(float);

    PackedLinear out;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1) {
        l0.h2d(out.q_pack, parts[0].q->data, q_bytes);
        l0.h2d(out.u_pack, parts[0].u->data, u_bytes);
        l0.h2d(out.d_row,  parts[0].d->data, d_bytes);
        return out;
    }

    // Interleave along N into staging buffer
    stage.ensure(q_bytes + u_bytes + d_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);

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
        col_off += pt.N;
    }

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    l0.sync(); // Must sync before reusing stage buffer!
    return out;
}


// Pack one checkpoint expert into the contiguous expert-major q/u/d layout shared by the stock
// monolithic upload and the pinned MoE-cache mirror. gate_up fuses gate|up along N.
void pack_gemma4_moe_expert(const SafetensorsStore& st, const std::string& layer_pfx, int e,
                            int K, int N_single, bool fuse_gate_up,
                            int32_t* qd, int16_t* ud, float* dd) {
    const int N_tot = fuse_gate_up ? (2 * N_single) : N_single;
    const int q_rows = K / 8;
    const int u_rows = K / 64;
    const size_t per_e_q = (size_t)q_rows * N_tot * sizeof(int32_t);
    const size_t per_e_u = (size_t)u_rows * N_tot * sizeof(int16_t);
    const size_t per_e_d = (size_t)N_tot * sizeof(float);
    const std::string ep = layer_pfx + ".experts." + std::to_string(e);
    if (fuse_gate_up) {
        const auto& gq = st.get(ep + ".gate_proj.qweight");
        const auto& gu = st.get(ep + ".gate_proj.scales");
        const auto& gd = st.get(ep + ".gate_proj.scale_super");
        const auto& uq = st.get(ep + ".up_proj.qweight");
        const auto& uu = st.get(ep + ".up_proj.scales");
        const auto& ud_t = st.get(ep + ".up_proj.scale_super");
        check_tensor(gq, ep + ".gate_proj.qweight",     "I32", {q_rows, N_single});
        check_tensor(gu, ep + ".gate_proj.scales",      "I16", {u_rows, N_single});
        check_tensor(gd, ep + ".gate_proj.scale_super", "F32", {N_single});
        check_tensor(uq, ep + ".up_proj.qweight",       "I32", {q_rows, N_single});
        check_tensor(uu, ep + ".up_proj.scales",        "I16", {u_rows, N_single});
        check_tensor(ud_t, ep + ".up_proj.scale_super", "F32", {N_single});
        const int32_t* gqs = reinterpret_cast<const int32_t*>(gq.data);
        const int32_t* uqs = reinterpret_cast<const int32_t*>(uq.data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(qd + (size_t)r * N_tot,            gqs + (size_t)r * N_single, (size_t)N_single * sizeof(int32_t));
            std::memcpy(qd + (size_t)r * N_tot + N_single, uqs + (size_t)r * N_single, (size_t)N_single * sizeof(int32_t));
        }
        const int16_t* gus = reinterpret_cast<const int16_t*>(gu.data);
        const int16_t* uus = reinterpret_cast<const int16_t*>(uu.data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(ud + (size_t)r * N_tot,            gus + (size_t)r * N_single, (size_t)N_single * sizeof(int16_t));
            std::memcpy(ud + (size_t)r * N_tot + N_single, uus + (size_t)r * N_single, (size_t)N_single * sizeof(int16_t));
        }
        std::memcpy(dd,            gd.data,   (size_t)N_single * sizeof(float));
        std::memcpy(dd + N_single, ud_t.data, (size_t)N_single * sizeof(float));
    } else {
        const auto& dq = st.get(ep + ".down_proj.qweight");
        const auto& du = st.get(ep + ".down_proj.scales");
        const auto& dd_t = st.get(ep + ".down_proj.scale_super");
        check_tensor(dq, ep + ".down_proj.qweight",       "I32", {q_rows, N_single});
        check_tensor(du, ep + ".down_proj.scales",        "I16", {u_rows, N_single});
        check_tensor(dd_t, ep + ".down_proj.scale_super", "F32", {N_single});
        std::memcpy(qd, dq.data, per_e_q);
        std::memcpy(ud, du.data, per_e_u);
        std::memcpy(dd, dd_t.data, per_e_d);
    }
}

PackedMoE load_moe_experts(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                           const std::string& layer_pfx, int E, int K, int N_single,
                           bool fuse_gate_up, int had_block) {
    int N_tot = fuse_gate_up ? (2 * N_single) : N_single;
    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t per_e_q = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t per_e_u = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t per_e_d = (size_t)N_tot * sizeof(float);

    size_t q_bytes = (size_t)E * per_e_q;
    size_t u_bytes = (size_t)E * per_e_u;
    size_t d_bytes = (size_t)E * per_e_d;

    PackedMoE out;
    out.E = E;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);

    // Stage in chunks of 32 experts packed in parallel across CPU workers to hide unpack latency.
    const int CHUNK = 32;
    stage.ensure((size_t)CHUNK * (per_e_q + per_e_u + per_e_d));
    const unsigned hw = std::thread::hardware_concurrency();
    const int max_workers = std::max(1, std::min(16, hw ? (int)hw : 4));

    for (int e0 = 0; e0 < E; e0 += CHUNK) {
        int ec = std::min(CHUNK, E - e0);
        uint8_t* sq_base = stage.ptr;
        uint8_t* su_base = sq_base + (size_t)ec * per_e_q;
        uint8_t* sd_base = su_base + (size_t)ec * per_e_u;

        const int nt = std::min(max_workers, ec);
        if (nt <= 1) {
            for (int j = 0; j < ec; ++j) {
                int e = e0 + j;
                int32_t* qd = reinterpret_cast<int32_t*>(sq_base + (size_t)j * per_e_q);
                int16_t* ud = reinterpret_cast<int16_t*>(su_base + (size_t)j * per_e_u);
                float*   dd = reinterpret_cast<float*>(sd_base + (size_t)j * per_e_d);
                pack_gemma4_moe_expert(st, layer_pfx, e, K, N_single, fuse_gate_up, qd, ud, dd);
            }
        } else {
            std::atomic<int> next_j{0};
            std::mutex err_mu;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            workers.reserve((size_t)nt);
            for (int t = 0; t < nt; ++t) {
                workers.emplace_back([&]() {
                    try {
                        for (;;) {
                            int j = next_j.fetch_add(1, std::memory_order_relaxed);
                            if (j >= ec) break;
                            int e = e0 + j;
                            int32_t* qd = reinterpret_cast<int32_t*>(sq_base + (size_t)j * per_e_q);
                            int16_t* ud = reinterpret_cast<int16_t*>(su_base + (size_t)j * per_e_u);
                            float*   dd = reinterpret_cast<float*>(sd_base + (size_t)j * per_e_d);
                            pack_gemma4_moe_expert(st, layer_pfx, e, K, N_single, fuse_gate_up, qd, ud, dd);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!first_err) first_err = std::current_exception();
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (first_err) std::rethrow_exception(first_err);
        }
        l0.h2d(static_cast<uint8_t*>(out.q_pack) + (size_t)e0 * per_e_q, sq_base, (size_t)ec * per_e_q);
        l0.h2d(static_cast<uint8_t*>(out.u_pack) + (size_t)e0 * per_e_u, su_base, (size_t)ec * per_e_u);
        l0.h2d(static_cast<uint8_t*>(out.d_row)  + (size_t)e0 * per_e_d, sd_base, (size_t)ec * per_e_d);
        l0.sync();
    }
    return out;
}

void* upload_raw(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                 const char* expected_dtype = "BF16", size_t expected_elems = 0) {
    const auto& tv = st.get(name);
    if (expected_dtype && tv.dtype != expected_dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + expected_dtype + ", got " + tv.dtype);
    }
    if (expected_elems > 0) {
        size_t elems = 1;
        for (int64_t s : tv.shape) elems *= (size_t)s;
        if (elems != expected_elems) {
            throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                     ": expected " + std::to_string(expected_elems) +
                                     ", got " + std::to_string(elems));
        }
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

std::vector<uint16_t> read_bf16_vec_flex(const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (expected_elems > 0 && elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    std::vector<uint16_t> out(elems);
    if (tv.dtype == "BF16") {
        std::memcpy(out.data(), tv.data, elems * sizeof(uint16_t));
    } else if (tv.dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < elems; ++i) out[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < elems; ++i) out[i] = exl3_f32_to_bf16_rtne(src[i]);
    } else {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16/F16/F32, got " + tv.dtype);
    }
    return out;
}

void* upload_raw_bf16_flex(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (tv.dtype == "BF16") {
        return upload_raw(l0, st, name, "BF16", expected_elems);
    }
    std::vector<uint16_t> buf = read_bf16_vec_flex(st, name, expected_elems);
    void* dev = l0.alloc_device(buf.size() * sizeof(uint16_t), 64);
    l0.h2d(dev, buf.data(), buf.size() * sizeof(uint16_t));
    l0.sync(); // Sync before host conversion buffer is destroyed.
    return dev;
}

std::vector<uint16_t> exl3_read_f16_vec_g4(const SafetensorsStore& st, const std::string& key,
                                           size_t expected_elems, size_t logical_elems) {
    const auto& tv = st.get(key);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed EXL3 scale shape mismatch for " + key +
                                 ": expected " + std::to_string(expected_elems) + ", got " + std::to_string(elems));
    }
    std::vector<uint16_t> out(expected_elems);
    if (tv.dtype == "F16") {
        std::memcpy(out.data(), tv.data, expected_elems * sizeof(uint16_t));
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) out[i] = exl3_f32_to_f16(exl3_bf16_to_f32(src[i]));
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) out[i] = exl3_f32_to_f16(src[i]);
    } else {
        throw std::runtime_error("Fail-closed EXL3 scale dtype for " + key + ": " + tv.dtype);
    }
    // Zero any padded lanes beyond the logical Gemma-4 dimension so padded channels contribute exact 0.
    for (size_t i = logical_elems; i < expected_elems; ++i) out[i] = 0u;
    return out;
}

PackedLinear load_exl3_linear_g4(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                 const std::vector<std::string>& prefixes,
                                 int logical_K, const std::vector<int>& logical_Ns) {
    if (prefixes.empty() || prefixes.size() != logical_Ns.size()) {
        throw std::runtime_error("Fail-closed: load_exl3_linear_g4 prefix/N count mismatch");
    }
    struct HostPart {
        int bits2 = 0;
        int K = 0;
        int N = 0;
        std::vector<uint16_t> suh;
        std::vector<uint16_t> svh;
        std::vector<uint32_t> w_pack;
    };
    std::vector<HostPart> hparts;
    hparts.reserve(prefixes.size());

    int padded_K = 0;
    int total_N = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const std::string& p = prefixes[i];
        const auto& meta = ecfg.require_exl3_mul1(p);
        const auto& tv_tr = st.get(p + ".trellis");
        if (tv_tr.dtype != "I16" || tv_tr.shape.size() != 3) {
            throw std::runtime_error("Fail-closed EXL3 trellis shape/dtype for " + p);
        }
        const int full_K = (int)tv_tr.shape[0] * 16;
        const int full_N = (int)tv_tr.shape[1] * 16;
        const int words_per_tile = (int)tv_tr.shape[2];
        gemma4_exl3_check_dims(p, full_K, full_N, logical_K, logical_Ns[i]);
        if (words_per_tile != 8 * meta.bits2) {
            throw std::runtime_error("Fail-closed EXL3 trellis width mismatch for " + p +
                                     ": got " + std::to_string(words_per_tile) + ", expected " + std::to_string(8 * meta.bits2));
        }
        if (padded_K == 0) padded_K = full_K;
        else if (padded_K != full_K) throw std::runtime_error("Fail-closed EXL3 K mismatch across fused parts at " + p);

        HostPart hp;
        hp.bits2 = meta.bits2;
        hp.K = full_K;
        hp.N = full_N;
        hp.suh = exl3_read_f16_vec_g4(st, p + ".suh", (size_t)full_K, (size_t)logical_K);
        hp.svh = exl3_read_f16_vec_g4(st, p + ".svh", (size_t)full_N, (size_t)logical_Ns[i]);
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tv_tr.data), full_K, full_N, meta.bits2, hp.w_pack);
        total_N += full_N;
        hparts.push_back(std::move(hp));
    }

    // Opportunistic lossless fusion: when consecutive parts share identical bits2 and bitwise-identical suh,
    // concatenate w_pack and svh along N into one single-launch Q4Exl3Part (zero d2d_2d, single H128 pass).
    std::vector<HostPart> merged;
    merged.reserve(hparts.size());
    for (auto& hp : hparts) {
        if (!merged.empty() && merged.back().bits2 == hp.bits2 && merged.back().suh == hp.suh) {
            auto& dst = merged.back();
            const int rows = (dst.K / 128) * exl3_rows_per_blk(dst.bits2);
            const int n0 = dst.N;
            const int n1 = hp.N;
            const int n_new = n0 + n1;
            std::vector<uint32_t> cat((size_t)rows * (size_t)n_new);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(cat.data() + (size_t)r * n_new,      dst.w_pack.data() + (size_t)r * n0, (size_t)n0 * sizeof(uint32_t));
                std::memcpy(cat.data() + (size_t)r * n_new + n0, hp.w_pack.data()  + (size_t)r * n1, (size_t)n1 * sizeof(uint32_t));
            }
            dst.w_pack = std::move(cat);
            dst.svh.insert(dst.svh.end(), hp.svh.begin(), hp.svh.end());
            dst.N = n_new;
        } else {
            merged.push_back(std::move(hp));
        }
    }

    PackedLinear lin;
    lin.is_exl3 = true;
    lin.K = padded_K;
    lin.N = total_N;
    lin.had_block = 128;
    lin.exl3_parts.reserve(merged.size());
    int col_off = 0;
    for (const auto& mp : merged) {
        Q4Exl3Part part;
        part.bits2 = mp.bits2;
        part.K = mp.K;
        part.N = mp.N;
        part.col_offset = col_off;
        part.suh = l0.alloc_device(mp.suh.size() * sizeof(uint16_t), 64);
        part.svh = l0.alloc_device(mp.svh.size() * sizeof(uint16_t), 64);
        part.w_pack = l0.alloc_device(mp.w_pack.size() * sizeof(uint32_t), 64);
        l0.h2d(part.suh, mp.suh.data(), mp.suh.size() * sizeof(uint16_t));
        l0.h2d(part.svh, mp.svh.data(), mp.svh.size() * sizeof(uint16_t));
        l0.h2d(part.w_pack, mp.w_pack.data(), mp.w_pack.size() * sizeof(uint32_t));
        l0.sync(); // Sync before host vectors are destroyed.
        col_off += part.N;
        lin.exl3_parts.push_back(part);
    }
    return lin;
}

PackedMoE load_exl3_moe_proj_g4(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                StagingBuf& stage, const std::string& layer_pfx,
                                const std::string& proj_name, int E,
                                int logical_K, int logical_N) {
    const int bits2 = gemma4_exl3_validate_uniform_moe_layer(ecfg, layer_pfx, proj_name, E);
    const int K = gemma4_exl3_pad128(logical_K);
    const int N = gemma4_exl3_pad128(logical_N);
    const size_t w_words = exl3_supertile_words(K, N, bits2);
    const size_t per_e_w = w_words * sizeof(uint32_t);
    const size_t per_e_su = (size_t)K * sizeof(uint16_t);
    const size_t per_e_sv = (size_t)N * sizeof(uint16_t);

    PackedMoE out;
    out.is_exl3 = true;
    out.exl3_bits2 = bits2;
    out.E = E;
    out.K = K;
    out.N = N;
    out.had_block = 128;
    out.q_pack = l0.alloc_device((size_t)E * per_e_w, 64);
    out.suh    = l0.alloc_device((size_t)E * per_e_su, 64);
    out.svh    = l0.alloc_device((size_t)E * per_e_sv, 64);

    const int CHUNK = 32;
    stage.ensure((size_t)CHUNK * (per_e_w + per_e_su + per_e_sv));
    const unsigned hw = std::thread::hardware_concurrency();
    const int max_workers = std::max(1, std::min(16, hw ? (int)hw : 4));
    for (int e0 = 0; e0 < E; e0 += CHUNK) {
        const int ec = std::min(CHUNK, E - e0);
        uint8_t* sw_base = stage.ptr;
        uint8_t* su_base = sw_base + (size_t)ec * per_e_w;
        uint8_t* sv_base = su_base + (size_t)ec * per_e_su;
        auto pack_one = [&](int j) {
            const int e = e0 + j;
            const std::string ep = layer_pfx + ".experts." + std::to_string(e) + "." + proj_name;
            const auto& tv_tr = st.get(ep + ".trellis");
            if (tv_tr.dtype != "I16" || tv_tr.shape.size() != 3 ||
                (int)tv_tr.shape[0] * 16 != K || (int)tv_tr.shape[1] * 16 != N ||
                (int)tv_tr.shape[2] != 8 * bits2) {
                throw std::runtime_error("Fail-closed EXL3 MoE trellis mismatch at " + ep);
            }
            exl3_pack_supertile_into(reinterpret_cast<const uint16_t*>(tv_tr.data), K, N, bits2,
                                     reinterpret_cast<uint32_t*>(sw_base + (size_t)j * per_e_w), 1);
            auto su = exl3_read_f16_vec_g4(st, ep + ".suh", (size_t)K, (size_t)logical_K);
            auto sv = exl3_read_f16_vec_g4(st, ep + ".svh", (size_t)N, (size_t)logical_N);
            std::memcpy(su_base + (size_t)j * per_e_su, su.data(), per_e_su);
            std::memcpy(sv_base + (size_t)j * per_e_sv, sv.data(), per_e_sv);
        };
        const int nt = std::min(max_workers, ec);
        if (nt <= 1) {
            for (int j = 0; j < ec; ++j) pack_one(j);
        } else {
            std::atomic<int> next_j{0};
            std::mutex err_mu;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            workers.reserve((size_t)nt);
            for (int t = 0; t < nt; ++t) {
                workers.emplace_back([&]() {
                    try {
                        for (;;) {
                            int j = next_j.fetch_add(1, std::memory_order_relaxed);
                            if (j >= ec) break;
                            pack_one(j);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!first_err) first_err = std::current_exception();
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (first_err) std::rethrow_exception(first_err);
        }
        l0.h2d(static_cast<uint8_t*>(out.q_pack) + (size_t)e0 * per_e_w,  sw_base, (size_t)ec * per_e_w);
        l0.h2d(static_cast<uint8_t*>(out.suh)    + (size_t)e0 * per_e_su, su_base, (size_t)ec * per_e_su);
        l0.h2d(static_cast<uint8_t*>(out.svh)    + (size_t)e0 * per_e_sv, sv_base, (size_t)ec * per_e_sv);
        l0.sync();
    }
    return out;
}

bool g4_is_slm_attn(const L0Runtime& rt, ze_kernel_handle_t k) {
    if (!k) return false;
    auto it = rt.kernel_names_.find(k);
    return it != rt.kernel_names_.end() && it->second.rfind("attn_gqa_slm_", 0) == 0;
}

uint64_t g4_fnv1a64(const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct Gemma4XeFitqSlot {
    L0Runtime* l0 = nullptr;
    XeFitqV4Linear w;
    void* d_suh_bf16 = nullptr;
    size_t suh_bf16_bytes = 0;
    uint64_t suh_hash = 0;
    int col_off = 0;
    int logical_n = 0;

    Gemma4XeFitqSlot() = default;
    ~Gemma4XeFitqSlot() noexcept { release(); }
    Gemma4XeFitqSlot(const Gemma4XeFitqSlot&) = delete;
    Gemma4XeFitqSlot& operator=(const Gemma4XeFitqSlot&) = delete;
    Gemma4XeFitqSlot(Gemma4XeFitqSlot&& o) noexcept
        : l0(o.l0), w(std::move(o.w)), d_suh_bf16(o.d_suh_bf16),
          suh_bf16_bytes(o.suh_bf16_bytes), suh_hash(o.suh_hash),
          col_off(o.col_off), logical_n(o.logical_n) {
        o.l0 = nullptr;
        o.d_suh_bf16 = nullptr;
        o.suh_bf16_bytes = 0;
        o.suh_hash = 0;
        o.col_off = 0;
        o.logical_n = 0;
    }
    Gemma4XeFitqSlot& operator=(Gemma4XeFitqSlot&& o) noexcept {
        if (this != &o) {
            release();
            l0 = o.l0; w = std::move(o.w);
            d_suh_bf16 = o.d_suh_bf16; suh_bf16_bytes = o.suh_bf16_bytes; suh_hash = o.suh_hash;
            col_off = o.col_off; logical_n = o.logical_n;
            o.l0 = nullptr; o.d_suh_bf16 = nullptr; o.suh_bf16_bytes = 0; o.suh_hash = 0;
            o.col_off = 0; o.logical_n = 0;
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
              const std::string& prefix, int col_offset, int expect_n,
              const XeFitqV4ShardSpec& shard = {}, XeFitqV4HMode h_in_mode = XeFitqV4HMode::H16) {
        Gemma4XeFitqSlot tmp;
        tmp.l0 = &rt;
        tmp.col_off = col_offset;
        tmp.logical_n = expect_n;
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
        tmp.suh_hash = g4_fnv1a64(suh_bf16.data(), suh_bf16.size() * sizeof(uint16_t));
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

std::vector<uint16_t> decode_gemma4_zipf_bf16(const SafetensorsStore& st, const std::string& prefix,
                                              int expect_vocab, int expect_hidden) {
    const std::string hdr_key = find_kroq_zipf_header_key(st, prefix);
    if (hdr_key.empty()) {
        throw std::runtime_error("Gemma-4 KroQ Zipf: missing header for '" + prefix + "'");
    }
    const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
    const TensorView& tv_hdr = st.get(hdr_key);
    if (tv_hdr.nbytes < kXez4HeaderWords * sizeof(uint32_t) || (tv_hdr.nbytes % sizeof(uint32_t)) != 0u) {
        throw std::runtime_error("Gemma-4 KroQ Zipf: truncated header '" + hdr_key + "'");
    }
    std::vector<uint32_t> tmp_hdr(tv_hdr.nbytes / sizeof(uint32_t));
    st.read_tensor(tv_hdr, tmp_hdr.data());

    XeFitqZipfHeader zh{};
    std::string err;
    if (!parse_xefitq_zipf_header(tmp_hdr.data(), tmp_hdr.size(), zh, &err)) {
        throw std::runtime_error("Gemma-4 KroQ Zipf invalid header: " + err);
    }
    if ((int)zh.vocab_size != expect_vocab || (int)zh.hidden_size != expect_hidden) {
        throw std::runtime_error("Gemma-4 KroQ Zipf vocab/hidden dimension mismatch");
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
        throw std::runtime_error("Gemma-4 XEZ4 table validation failed: " + err);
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
            throw std::runtime_error("Gemma-4 XEZ4 payload_all truncated");
        }
    } else {
        uint64_t cur = 0;
        for (uint32_t t = 0; t < zh.num_tiers; ++t) {
            tier_u16_off[t] = cur;
            const std::string tk = stem + ".tier_" + std::to_string(t) + ".payload";
            const auto tp = read_u16(tk);
            if (tp.size() * sizeof(uint16_t) != idx.tier_payload_bytes(t)) {
                throw std::runtime_error("Gemma-4 XEZ4 tier payload size mismatch at " + tk);
            }
            payload_all.insert(payload_all.end(), tp.begin(), tp.end());
            cur += tp.size();
        }
    }

    std::vector<uint16_t> out_bf16((size_t)zh.vocab_size * zh.hidden_size, 0u);
    std::vector<float> row_f32(zh.k_pad, 0.0f);
    for (uint32_t tok = 0; tok < zh.vocab_size; ++tok) {
        const uint8_t t = idx.get_row_tier(tok);
        const size_t t_words = idx.tier_payload_bytes(t) / sizeof(uint16_t);
        const auto t_span = std::span<const uint16_t>(payload_all.data() + tier_u16_off[t], t_words);
        if (!idx.decode_embed_row_f32(tok, t_span, row_scale, row_offset, suh_bit1, row_f32)) {
            throw std::runtime_error("Gemma-4 XEZ4 decode_embed_row_f32 failed");
        }
        uint16_t* dst = out_bf16.data() + (size_t)tok * zh.hidden_size;
        for (uint32_t k = 0; k < zh.hidden_size; ++k) dst[k] = exl3_f32_to_bf16_rtne(row_f32[k]);
    }
    return out_bf16;
}

struct Gemma4XeFitqScratch {
    L0Runtime* l0 = nullptr;
    void* d_a_f16 = nullptr;
    size_t a_f16_bytes = 0;
    void* d_a_i8 = nullptr;
    size_t a_i8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;

    ~Gemma4XeFitqScratch() noexcept { release(); }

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

struct Gemma4XeFitqLayer {
    std::vector<Gemma4XeFitqSlot> qkv_parts; // 1 (shared-KV Q), 2 (full k_eq_v Q+K), or 3 (Q+K+V)
    int qkv_total_n = 0;
    Gemma4XeFitqSlot o_proj;
    Gemma4XeFitqSlot mlp_gate_up;
    Gemma4XeFitqSlot gate_proj;
    Gemma4XeFitqSlot up_proj;
    Gemma4XeFitqSlot mlp_down;
};

void launch_gemma4_xefitq_linear(L0Runtime& l0, const XeFitqV4Kernels& kernels, const Gemma4XeFitqScratch& sc,
                                 const Gemma4XeFitqSlot& slot, const void* d_x_bf16, void* d_out_bf16,
                                 int M, int ldc, int col_off, Exl3PrefillDtype policy,
                                 bool is_gemma4_12b, const XeFitqV4EnvFlags& env) {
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

    // Gemma-4 12B under auto enforces ExactFp16 via xefitq_prefill_uses_int8(policy, is_gemma4_12b).
    const XeFitqV4Route route = select_xefitq_v4_route(M, w.hdr, policy, is_gemma4_12b, env);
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
                                    nullptr, d_out_bf16, M, ldc, col_off, policy, is_gemma4_12b, env,
                                    [&]() {
                                        xefitq_v4_launch_prefill_fp16_exact(
                                            l0, kernels, w, d_x_bf16, slot.d_suh_bf16,
                                            sc.d_a_f16, sc.d_strip, sc.strip_bytes,
                                            nullptr, d_out_bf16, M, ldc, col_off, use_suh);
                                    });
}

} // namespace

struct Gemma4Engine::XeFitqState {
    XeFitqV4Kernels kernels;
    XeFitqV4EnvFlags env;
    Exl3PrefillDtype policy = Exl3PrefillDtype::Auto;
    bool is_v4p1 = false;
    bool is_gemma4_12b = false;
    bool zipf_embed_loaded = false;
    Gemma4XeFitqScratch scratch;
    std::vector<Gemma4XeFitqLayer> layers;

    void launch_qkv(L0Runtime& l0, int l, const void* d_x, void* d_qkv, int M) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        if (M == 1 && xl.qkv_parts.size() == 3 && !env.no_fuse &&
            xl.qkv_parts[0].suh_hash == xl.qkv_parts[1].suh_hash &&
            xl.qkv_parts[0].suh_hash == xl.qkv_parts[2].suh_hash &&
            !xl.qkv_parts[0].w.hdr.use_h128_out() &&
            !xl.qkv_parts[1].w.hdr.use_h128_out() &&
            !xl.qkv_parts[2].w.hdr.use_h128_out() &&
            xl.qkv_parts[0].w.h_in == xl.qkv_parts[1].w.h_in &&
            xl.qkv_parts[0].w.h_in == xl.qkv_parts[2].w.h_in) {
            const auto& pq = xl.qkv_parts[0];
            const auto& pk = xl.qkv_parts[1];
            const auto& pv = xl.qkv_parts[2];
            const int k_dim = static_cast<int>(pq.w.hdr.k_pad);
            const int h_in_mode = (pq.w.h_in == XeFitqV4HMode::H128) ? 2
                                : (pq.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
            l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                      d_x, pq.d_suh_bf16, scratch.d_a_f16, 1, k_dim,
                      pq.d_suh_bf16 ? 1 : 0, h_in_mode);
            auto* dst = static_cast<uint16_t*>(d_qkv);
            xefitq_v4_launch_triple_qkv(l0, kernels, pq.w, pk.w, pv.w,
                                        scratch.d_a_f16, nullptr,
                                        dst + pq.col_off, dst + pk.col_off, dst + pv.col_off,
                                        /*apply_in_h16=*/0, /*apply_out_h16=*/1, env);
            return;
        }
        for (const auto& p : xl.qkv_parts) {
            if (M == 1) {
                auto* dst = static_cast<uint16_t*>(d_qkv) + p.col_off;
                launch_gemma4_xefitq_linear(l0, kernels, scratch, p, d_x, dst,
                                            1, static_cast<int>(p.w.hdr.n_pad), 0, policy, is_gemma4_12b, env);
            } else {
                launch_gemma4_xefitq_linear(l0, kernels, scratch, p, d_x, d_qkv,
                                            M, xl.qkv_total_n, p.col_off, policy, is_gemma4_12b, env);
            }
        }
    }

    void launch_o(L0Runtime& l0, int l, const void* d_x, void* d_out, int M, int H) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.o_proj, d_x, d_out,
                                    M, H, 0, policy, is_gemma4_12b, env);
    }

    // Gemma-4 uses GeGLU (k_gelu_mul_), never SiLU; write [gate, up] into d_mlp_gu_ cleanly.
    void launch_mlp_gate_up(L0Runtime& l0, int l, const void* d_x, void* d_gu_out, int M, int inter_stride) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        if (xl.mlp_gate_up.valid()) {
            launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.mlp_gate_up, d_x, d_gu_out,
                                        M, 2 * inter_stride, 0, policy, is_gemma4_12b, env);
            return;
        }
        if (M == 1) {
            auto* dst = static_cast<uint16_t*>(d_gu_out);
            launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.gate_proj, d_x, dst,
                                        1, static_cast<int>(xl.gate_proj.w.hdr.n_pad), 0, policy, is_gemma4_12b, env);
            launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.up_proj, d_x, dst + inter_stride,
                                        1, static_cast<int>(xl.up_proj.w.hdr.n_pad), 0, policy, is_gemma4_12b, env);
        } else {
            launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.gate_proj, d_x, d_gu_out,
                                        M, 2 * inter_stride, 0, policy, is_gemma4_12b, env);
            launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.up_proj, d_x, d_gu_out,
                                        M, 2 * inter_stride, inter_stride, policy, is_gemma4_12b, env);
        }
    }

    void launch_down(L0Runtime& l0, int l, const void* d_x, void* d_out, int M, int H) const {
        const auto& xl = layers[static_cast<size_t>(l)];
        launch_gemma4_xefitq_linear(l0, kernels, scratch, xl.mlp_down, d_x, d_out,
                                    M, H, 0, policy, is_gemma4_12b, env);
    }

    size_t qkv_bytes(int l) const noexcept {
        size_t tot = 0;
        for (const auto& p : layers[static_cast<size_t>(l)].qkv_parts) tot += p.total_vram_bytes();
        return tot;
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

Gemma4Engine::Gemma4Engine(L0Runtime& l0, const std::string& kernel_dir,
                           const std::string& model_dir, int max_seq, KvDtype kv_dtype,
                           const MoeCacheOptions& moe_cache, int prefill_chunk,
                           bool allow_t2_default, bool has_drafter, int num_slots)
    : l0_(l0), max_seq_(max_seq), kv_dtype_(kv_dtype),
      num_slots_(num_slots), kernel_dir_(kernel_dir),
      has_drafter_(has_drafter), moe_opt_(moe_cache) {
    if (num_slots_ < 1 || num_slots_ > max_decode_slots_) {
        throw std::runtime_error("Fail-closed: Gemma-4 --max-concurrent must be in [1, " +
                                 std::to_string(max_decode_slots_) + "] (got " + std::to_string(num_slots_) + ")");
    }
    if (num_slots_ > 1 && has_drafter_) {
        throw std::runtime_error("Fail-closed: Gemma-4 --max-concurrent > 1 cannot combine with --dflash or --mtp-k");
    }
    decode_rows_ = std::max(max_decode_batch_, num_slots_);
    requested_prefill_chunk_ = prefill_chunk;
    ple_dtype_ = parse_gemma4_ple_dtype(std::getenv("XE_G4_PLE_DTYPE"));
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir);
    if (gemma4_use_e4b_stage2(cfg_, attn_dec_xmx_)) k_attn_s2_ = k_attn_s2_e4b_;   // E4B: latency-hidden stage 2 (same results)
    alloc_scratch_and_kv();
    init_moe_cache();
    if (num_slots_ == 1) init_t2_cache(model_dir, allow_t2_default, has_drafter);
    if (use_graph_replay_) record_m1_graphs();
    l0_.sync();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const char* quant_tag = xefitq_
        ? (xefitq_->is_v4p1 ? " [KroQ]" : " [KroQ v4.0]")
        : (is_exl3_ ? " [EXL3 mul1]" : "");
    std::printf("[xe2-serve] %s%s loaded in %.2f s | VRAM allocated: %.2f GiB / %.2f GiB (max_seq=%d, slots=%d, chunk=%d)\n",
                gemma4_model_label(cfg_).c_str(), quant_tag, ms / 1000.0,
                l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0),
                l0_.total_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                max_seq_, num_slots_, max_batch_);
}

Gemma4Engine::~Gemma4Engine() {
    for (auto& [k, cl] : slot_graphs_) {
        if (cl) { l0_.destroy_recorded(cl); cl = nullptr; }
    }
    slot_graphs_.clear();
    if (moe_slots_ > 0 && (moe_stats_.hits + moe_stats_.misses + moe_stats_.pre_hits + moe_stats_.pre_misses) > 0) {
        std::fprintf(stderr, "%s\n", moe_cache_summary().c_str());
    }
}

namespace {
// Gemma4PrefixCache device seam over the engine's KV planes. Copies go on the in-order compute list, after
// every forward that wrote the rows; flush() is the sync that ends the host buffers' DMA lifetime.
struct Gemma4T2L0Device {
    L0Runtime& l0;
    const std::vector<Gemma4T2OwnerLayout>& owners;
    const std::vector<std::array<void*, kGemma4T2Planes>>& planes;

    uint8_t* at(size_t o, int p, int slot0) const {
        return static_cast<uint8_t*>(planes[o][(size_t)p]) + (size_t)slot0 * owners[o].row_bytes[(size_t)p];
    }
    void read_rows(size_t o, int p, int slot0, int rows, uint8_t* dst) {
        l0.d2h(dst, at(o, p, slot0), (size_t)rows * owners[o].row_bytes[(size_t)p]);
    }
    void write_rows(size_t o, int p, int slot0, int rows, const uint8_t* src) {
        l0.h2d(at(o, p, slot0), src, (size_t)rows * owners[o].row_bytes[(size_t)p]);
    }
    void flush() { l0.sync(); }
    void poison() noexcept { l0.dma_fault_poisoned_ = true; }
};
} // namespace

void Gemma4Engine::init_t2_cache(const std::string& model_dir, bool allow_t2_default, bool has_drafter) {
    t2_enabled_ = false;
    t2_model_dir_ = model_dir;
    if (!gemma4_t2_should_enable(std::getenv("XE_GEMMA4_PREFIX_CACHE"), has_drafter, allow_t2_default)) return;
    int64_t budget_mb = -1;
    if (const char* s = std::getenv("XE_GEMMA4_PREFIX_CACHE_MB"); s && *s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (*end || v < 0) throw std::runtime_error("Fail-closed: XE_GEMMA4_PREFIX_CACHE_MB must be a non-negative integer");
        budget_mb = v;
    }
    const size_t budget = budget_mb == 0 ? 0 : Q4PrefixCache::select_budget_bytes(Q4PrefixCache::mem_available_bytes(), budget_mb);
    if (budget == 0) {
        std::fprintf(stderr, "[gemma4-t2] prefix cache disabled: host budget is 0 (needs >= 8 GiB MemAvailable)\n");
        return;
    }
    t2_budget_bytes_ = budget;
    const std::string fp = read_file_str(model_dir + "/config.json") + read_file_str(model_dir + "/quantization_config.json");
    t2_model_fp_ = gemma4_t2_checksum(reinterpret_cast<const uint8_t*>(fp.data()), fp.size());
    t2_enabled_ = true;

    std::vector<Gemma4T2LayerGeom> geom;
    for (const auto& lw : layers_)
        geom.push_back({lw.is_sliding, lw.k_eq_v, (uint32_t)lw.num_kv_heads, (uint32_t)lw.head_dim});
    Gemma4T2Identity id;
    id.kv_dtype = (uint32_t)kv_dtype_;
    id.max_batch = (uint32_t)max_batch_;
    id.model_fingerprint = t2_model_fp_;
    id.drafter_fingerprint = 0;
    id.owners = gemma4_t2_owner_layouts(cfg_.kv_source, geom, id.kv_dtype,
                                        (uint32_t)gemma4_sliding_ring_cap(cfg_.sliding_window, max_batch_),
                                        (uint32_t)cfg_.sliding_window, (uint32_t)max_seq_);
    // The snapshot layout must describe exactly the live allocation (alloc_scratch_and_kv).
    t2_planes_.clear();
    for (const auto& o : id.owners) {
        const auto& lw = layers_[o.layer];
        const bool ok = lw.k_cache && (uint32_t)lw.kv_cap == o.cap && (uint32_t)lw.ring_cap == o.ring_cap &&
                        (lw.v_cache != nullptr) == (o.row_bytes[1] != 0) && (lw.u_scales != nullptr) == (o.row_bytes[2] != 0);
        if (!ok) throw std::runtime_error("Fail-closed: gemma4_t2 layout disagrees with the KV allocation of layer " +
                                          std::to_string(o.layer));
        t2_planes_.push_back({lw.k_cache, lw.v_cache, lw.u_scales, nullptr});
    }
    t2_cache_ = std::make_unique<Gemma4PrefixCache>(std::move(id), budget);
    std::printf("[gemma4-t2] prefix cache on: budget %zu MiB, %zu KV owners, %zu host bytes/position\n",
                budget >> 20, t2_cache_->identity().owners.size(), t2_cache_->bytes_per_position());
}

void Gemma4Engine::attach_t2_drafter_owners(const std::vector<Gemma4T2OwnerLayout>& d_owners,
                                            const std::vector<std::array<void*, kGemma4T2Planes>>& d_planes,
                                            uint64_t drafter_fp) {
    if (!t2_enabled_ || t2_budget_bytes_ == 0 || d_owners.empty()) return;
    if (drafter_fp == 0) {
        throw std::runtime_error("Fail-closed: gemma4_t2 drafter attachment requires a nonzero fingerprint");
    }
    if (d_owners.size() != d_planes.size()) {
        throw std::runtime_error("Fail-closed: gemma4_t2 drafter owner/plane count mismatch");
    }
    if (num_slots_ != 1) {
        throw std::runtime_error("Fail-closed: gemma4_t2 drafter attachment requires single-slot mode");
    }
    std::vector<Gemma4T2LayerGeom> geom;
    for (const auto& lw : layers_)
        geom.push_back({lw.is_sliding, lw.k_eq_v, (uint32_t)lw.num_kv_heads, (uint32_t)lw.head_dim});
    Gemma4T2Identity id;
    id.kv_dtype = (uint32_t)kv_dtype_;
    id.max_batch = (uint32_t)max_batch_;
    id.model_fingerprint = t2_model_fp_;
    id.drafter_fingerprint = drafter_fp;
    id.owners = gemma4_t2_owner_layouts(cfg_.kv_source, geom, id.kv_dtype,
                                        (uint32_t)gemma4_sliding_ring_cap(cfg_.sliding_window, max_batch_),
                                        (uint32_t)cfg_.sliding_window, (uint32_t)max_seq_);
    t2_planes_.clear();
    for (const auto& o : id.owners) {
        const auto& lw = layers_[o.layer];
        t2_planes_.push_back({lw.k_cache, lw.v_cache, lw.u_scales, nullptr});
    }
    for (size_t i = 0; i < d_owners.size(); ++i) {
        id.owners.push_back(d_owners[i]);
        t2_planes_.push_back(d_planes[i]);
    }
    t2_cache_ = std::make_unique<Gemma4PrefixCache>(std::move(id), t2_budget_bytes_);
    std::printf("[gemma4-t2] prefix cache attached %zu drafter KV owners: total %zu owners, %zu host bytes/position\n",
                d_owners.size(), t2_cache_->identity().owners.size(), t2_cache_->bytes_per_position());
}

Gemma4T2Hit Gemma4Engine::t2_restore(const std::vector<int>& prompt, int min_len) {
    if (!t2_cache_) return {};
    auto [entry, len] = t2_cache_->find_best(prompt);
    if ((!entry || len <= min_len) && t2_nvme_) {
        gemma4_promote_from_nvme(*t2_cache_, *t2_nvme_, prompt);
        auto again = t2_cache_->find_best(prompt);
        entry = again.first;
        len = again.second;
    }
    if (!entry || len <= min_len) return {};
    Gemma4T2L0Device dev{l0_, t2_cache_->identity().owners, t2_planes_};
    std::string why;
    const Gemma4T2Hit hit = t2_cache_->restore(dev, *entry, len, why);
    if (!why.empty()) std::fprintf(stderr, "[gemma4-t2] restore refused (%s): entry dropped, prefilling cold\n", why.c_str());
    return hit;
}

void Gemma4Engine::t2_capture(const std::vector<int>& tokens, bool dflash_ready) {
    if (!t2_cache_) return;
    Gemma4T2L0Device dev{l0_, t2_cache_->identity().owners, t2_planes_};
    t2_cache_->capture(dev, tokens, dflash_ready);
}

std::string Gemma4Engine::moe_cache_summary() const {
    const auto& st = moe_stats_;
    char buf[768];
    const double dec_total = (double)(st.hits + st.misses);
    const double pre_total = (double)(st.pre_hits + st.pre_misses);
    std::snprintf(buf, sizeof(buf),
        "[moe-cache] slots=%d/%d VRAM=%.2f GiB pinned-host=%.2f GiB | decode: hit %.1f%% (%llu/%llu) %.2f misses/token "
        "(all layers) over %llu tokens | prefill: %llu chunks %llu waves hit %.1f%% (%llu/%llu) | H2D %.2f GiB | stage %.1f ms route %.1f ms",
        moe_slots_, cfg_.num_experts, moe_slot_vram_bytes_ / 1073741824.0, moe_pinned_bytes_ / 1073741824.0,
        dec_total > 0 ? 100.0 * (double)st.hits / dec_total : 0.0, (unsigned long long)st.hits, (unsigned long long)dec_total,
        st.dec_tokens > 0 ? (double)st.misses / (double)st.dec_tokens : 0.0,
        (unsigned long long)st.dec_tokens, (unsigned long long)st.pre_chunks, (unsigned long long)st.pre_waves,
        pre_total > 0 ? 100.0 * (double)st.pre_hits / pre_total : 0.0, (unsigned long long)st.pre_hits, (unsigned long long)pre_total,
        st.bytes_h2d / 1073741824.0, st.stage_ms, st.route_ms);
    return buf;
}

void Gemma4Engine::load_kernels(const std::string& kdir) {
    mod_ops_  = l0_.load_module(kdir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    const bool allow_slm_attn = !gemma4_env_switch("XE_NO_SLM_ATTN", false);
    ze_module_handle_t mod_ops_128 = mod_ops_;
    try {
        mod_ops_128_ = l0_.load_module(kdir, "xe2_ops_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    } catch (...) {
        mod_ops_128_ = nullptr;
    }
    if (allow_slm_attn && mod_ops_128_ != nullptr) {
        mod_ops_128 = mod_ops_128_;
    }
    mod_dec_  = l0_.load_module(kdir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_dpas_ = l0_.load_module(kdir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_ops_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_ops_, "rmsnorm_bf16");
    k_rmsnorm_add_ = l0_.get_kernel(mod_ops_, "rmsnorm_add_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_bf16");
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
    const char* pf_env = std::getenv("XE_ATTN_PF");
    const bool use_attn_pf = !(pf_env != nullptr && std::string(pf_env) == "0");
    if (allow_slm_attn) k_attn_d256_ = l0_.try_get_kernel(mod_ops_128, "attn_gqa_slm_bf16_d256");
    require_zero_spill(k_attn_d256_, "attn_gqa_slm_bf16_d256");
    if (!k_attn_d256_) k_attn_d256_ = l0_.get_kernel(mod_ops_, use_attn_pf ? "attn_gqa_bf16_d256_pf" : "attn_gqa_bf16_d256");
    if (allow_slm_attn) k_attn_d512_ = l0_.try_get_kernel(mod_ops_128, "attn_gqa_slm_bf16_d512");
    require_zero_spill(k_attn_d512_, "attn_gqa_slm_bf16_d512");
    if (!k_attn_d512_) k_attn_d512_ = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d512");
    k_attn_pre_d256_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d256");
    k_attn_pre_d512_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d512");
    k_attn_pre_xmx_d512_ = l0_.get_kernel(mod_ops_, "gemma4_attn_prefill_xmx_d512");
    k_attn_dec_xmx_d512_ = l0_.get_kernel(mod_ops_, "gemma4_attn_decode_xmx_d512");
    k_rmsnorm_actq16_ = l0_.get_kernel(mod_ops_, "gemma4_rmsnorm_actq16");
    k_add_rmsnorm_actq16_ = l0_.get_kernel(mod_ops_, "gemma4_add_rmsnorm_actq16");
    dec_fuse_ = gemma4_env_switch("XE_G4_DEC_FUSE", true);
    attn_dec_xmx_ = !gemma4_env_switch("XE_G4_DECODE_SIMT", false);
    if (const char* e = std::getenv("XE_G4_DEC_W4A8")) {
        dec_w4a8_ = gemma4_parse_bool_switch("XE_G4_DEC_W4A8", e, false);
        dec_w4a8_forced_ = true;
    }
    use_sk8_wgn1_ = !gemma4_env_switch("XE_NO_SK8_WGN1", false);
    ts_decode_ = gemma4_env_switch("XE_G4_TS_DECODE", false) || l0_.ts_mbu_decode(1);
    k_attn_pre_swa_xmx_d256_ = l0_.get_kernel(mod_ops_, "gemma4_attn_prefill_swa_xmx_d256");
    attn_pre_xmx_ = !gemma4_env_switch("XE_G4_PREFILL_SIMT", false);
    k_attn_s2_     = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_stage2");
    k_attn_s2_e4b_ = l0_.get_kernel(mod_ops_, "gemma4_attn_stage2");
    k_qkv_rope_su_bf16_ = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_shared_u_bf16");
    k_qkv_rope_su_int8_ = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_shared_u_int8");
    if (allow_slm_attn) k_attn_su_bf16_ = l0_.try_get_kernel(mod_ops_128, "attn_gqa_slm_bf16_shared_u_d512");
    require_zero_spill(k_attn_su_bf16_, "attn_gqa_slm_bf16_shared_u_d512");
    if (!k_attn_su_bf16_) k_attn_su_bf16_ = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_shared_u_d512");
    if (allow_slm_attn) k_attn_su_int8_ = l0_.try_get_kernel(mod_ops_128, "attn_gqa_slm_int8_shared_u_d512");
    require_zero_spill(k_attn_su_int8_, "attn_gqa_slm_int8_shared_u_d512");
    if (!k_attn_su_int8_) k_attn_su_int8_ = l0_.get_kernel(mod_ops_, "attn_gqa_int8_shared_u_d512");
    k_attn_pre_su_bf16_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_shared_u_d512");
    k_attn_pre_su_int8_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_int8_shared_u_d512");
    k_attn_pre_xmx_su_bf16_ = l0_.get_kernel(mod_ops_, "gemma4_attn_prefill_xmx_su_bf16_d512");
    k_attn_pre_xmx_su_int8_ = l0_.get_kernel(mod_ops_, "gemma4_attn_prefill_xmx_su_int8_d512");
    k_gelu_mul_       = l0_.get_kernel(mod_ops_, "gelu_tanh_mul_bf16");
    k_gelu_mul_split_ = l0_.try_get_kernel(mod_ops_, "gelu_tanh_mul_split_bf16");
    k_pre_ffn_triple_ = l0_.get_kernel(mod_ops_, "gemma4_pre_ffn_triple_norm_bf16");
    k_router_gemv_    = l0_.get_kernel(mod_ops_, "gemma4_router_gemv_bf16");
    k_router_topk_    = l0_.get_kernel(mod_ops_, "gemma4_router_topk_only");
    k_moe_reduce_  = l0_.get_kernel(mod_ops_, "moe_weighted_reduce_bf16");
    k_post_ffn_       = l0_.get_kernel(mod_ops_, "gemma4_post_ffn_combine_bf16");
    k_dense_post_ffn_ = l0_.get_kernel(mod_ops_, "gemma4_dense_post_ffn_bf16");
    k_lm_head_     = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_lm_head_xmx_ = l0_.get_kernel(mod_ops_, "lm_head_bf16_xmx_f32");
    k_topk_s1_     = l0_.get_kernel(mod_ops_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_ops_, "topk_f32_stage2");
    k_mass_s1_     = l0_.get_kernel(mod_ops_, "logit_mass_f32_stage1");
    k_mass_s2_     = l0_.get_kernel(mod_ops_, "logit_mass_f32_stage2");
    k_argmax_s1_   = l0_.get_kernel(mod_ops_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_ops_, "argmax_reduce_stage2");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m8_sk8_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk8_wgn1");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk8_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk8_wgn1");
    k_fwht128_actq16_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_moe128_ = l0_.get_kernel(mod_dec_, "hf_moe_pair_had128_bf16");
    k_moe64_  = l0_.get_kernel(mod_dec_, "hf_moe_pair_had64_bf16");

    k_fwht128_actq_   = l0_.get_kernel(mod_dpas_, "fused_fwht128_actq");
    k_fwht64_actq_    = l0_.get_kernel(mod_dpas_, "fused_fwht64_actq");
    k_dpas_m16_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m32_sk4");
    k_dpas_m64_       = l0_.get_kernel(mod_dpas_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_  = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_      = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16");

    k_moe_bzero_          = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_zero");
    k_moe_bcount_         = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_count");
    k_moe_bscan_          = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scan");
    k_moe_bscatter_       = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scatter");
    k_moe_i8_scatter_     = l0_.get_kernel(mod_dpas_, "hf_moe_i8_scatter");
    k_moe_actq16_had64_   = l0_.get_kernel(mod_dpas_, "hf_moe_actq16_scatter_had64");
    k_moe_dpas_bf16_      = l0_.get_kernel(mod_dpas_, "hf_moe_dpas_tile_bf16");
}

void Gemma4Engine::load_exl3_kernels() {
    if (exl3_loaded_) return;
    mod_exl3_     = l0_.load_module(kernel_dir_, "qwen4_exl3",
                                    "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = l0_.load_module(kernel_dir_, "qwen4_exl3_decode128",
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

    // Input Hadamard prep kernels (128-GRF)
    k_exl3_in_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_  = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");

    // 9 dense decode kernels (128-GRF, exact FP16 DPAS, M=1..16 strictly M-invariant)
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

    // 4 lm_head FP32 decode kernels (128-GRF, exact FP16 DPAS, M=1..16 strictly M-invariant)
    k_exl3_lmhead_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    // 6 dense Zero-Bias W8 x g128 A8 prefill kernels (256-GRF, 367 TOPS XMX)
    k_exl3_dense_pre_i8_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    // 9 dense exact FP16 prefill kernels (256-GRF)
    k_exl3_dense_pre_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    // Load 2D-prefetched dual-projection decode kernels (128-GRF, 0 B spill) for both dense (E=1) and MoE.
    k_exl3_moe_in_gu_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_bf16"), "exl3_moe_input_had128_gu_bf16");
    k_exl3_moe_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b4"),  "exl3_mul1_moe_dec_b4");
    k_exl3_moe_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b5"),  "exl3_mul1_moe_dec_b5");
    k_exl3_moe_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b6"),  "exl3_mul1_moe_dec_b6");
    k_exl3_moe_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b7"),  "exl3_mul1_moe_dec_b7");
    k_exl3_moe_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b8"),  "exl3_mul1_moe_dec_b8");
    k_exl3_moe_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b10"), "exl3_mul1_moe_dec_b10");
    k_exl3_moe_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b12"), "exl3_mul1_moe_dec_b12");

    if (cfg_.enable_moe) {
        k_exl3_moe_in_f16_    = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_bf16"), "exl3_moe_input_had128_bf16");
        k_exl3_moe_in_i8_     = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_actq_g128"), "exl3_moe_input_had128_actq_g128");

        k_exl3_moe_pre_i8_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b4"),  "exl3_mul1_moe_pre_i8_b4");
        k_exl3_moe_pre_i8_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b5"),  "exl3_mul1_moe_pre_i8_b5");
        k_exl3_moe_pre_i8_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b6"),  "exl3_mul1_moe_pre_i8_b6");
        k_exl3_moe_pre_i8_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b7"),  "exl3_mul1_moe_pre_i8_b7");
        k_exl3_moe_pre_i8_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b8"),  "exl3_mul1_moe_pre_i8_b8");
        k_exl3_moe_pre_i8_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_i8_b10"), "exl3_mul1_moe_pre_i8_b10");

        k_exl3_moe_pre_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b4"),  "exl3_mul1_moe_pre_f16_b4");
        k_exl3_moe_pre_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b5"),  "exl3_mul1_moe_pre_f16_b5");
        k_exl3_moe_pre_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b6"),  "exl3_mul1_moe_pre_f16_b6");
        k_exl3_moe_pre_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b7"),  "exl3_mul1_moe_pre_f16_b7");
        k_exl3_moe_pre_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b8"),  "exl3_mul1_moe_pre_f16_b8");
        k_exl3_moe_pre_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b10"), "exl3_mul1_moe_pre_f16_b10");
        k_exl3_moe_pre_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_moe_pre_f16_b12"), "exl3_mul1_moe_pre_f16_b12");

        k_exl3_moe_pre32_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b4"),  "exl3_mul1_moe_pre32_f16_b4");
        k_exl3_moe_pre32_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b5"),  "exl3_mul1_moe_pre32_f16_b5");
        k_exl3_moe_pre32_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b6"),  "exl3_mul1_moe_pre32_f16_b6");
        k_exl3_moe_pre32_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b7"),  "exl3_mul1_moe_pre32_f16_b7");
        k_exl3_moe_pre32_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b8"),  "exl3_mul1_moe_pre32_f16_b8");
        k_exl3_moe_pre32_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b10"), "exl3_mul1_moe_pre32_f16_b10");
        k_exl3_moe_pre32_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b12"), "exl3_mul1_moe_pre32_f16_b12");

        // Grouped MoE verify table builder (qwen4_moe_group_m8): deduplicates expert weight reads for M=2..8.
        mod_q4m128_ = l0_.load_module(kernel_dir_, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        k_moe_group_m8_ = assert_zero_spill(l0_.get_kernel(mod_q4m128_, "qwen4_moe_group_m8"), "qwen4_moe_group_m8");
    }

    // L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl): M >= exl3_dp_min_rows(path).
    // XE_EXL3_DENSE_STRIP=0 keeps every prefill projection on the per-tile kernels (same-binary A/B control).
    exl3_dp_enabled_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    exl3_dp_int8_ = (exl3_prefill_dtype_ == Exl3PrefillDtype::Int8) ||
                    (exl3_prefill_dtype_ == Exl3PrefillDtype::Auto && kGemma4Exl3DpAutoInt8);
    if (exl3_dp_enabled_) {
        exl3_dp_ = exl3_dp_load_kernels(l0_, kernel_dir_, exl3_dp_int8_, k_exl3_in_f16_, k_exl3_in_i8_);
    }

    exl3_loaded_ = true;
}

// The per-layer token table ([vocab, layers * P] BF16 on the host) as two token halves, in ple_dtype_. BF16 goes up
// in 64 MiB pieces straight from the checkpoint; INT8 first quantizes 32 MiB blocks on the CPU workers. Every staged
// buffer outlives the sync of its own upload.
void Gemma4Engine::upload_ple_table(const uint16_t* table_host) {
    const int width = cfg_.num_layers * cfg_.per_layer_input;
    const size_t half_elems = (size_t)(cfg_.vocab_size / 2) * (size_t)width;
    const size_t half_bytes = half_elems * sizeof(uint16_t);
    const unsigned hw = std::thread::hardware_concurrency();
    const int max_workers = std::max(1, std::min(16, hw ? (int)hw : 4));
    for (int part = 0; part < 2; ++part) {
        const uint16_t* source = table_host + (size_t)part * half_elems;
        if (ple_dtype_ == Gemma4PleDtype::Bf16) {
            ple_embeddings_[part] = l0_.alloc_device(half_bytes, 64);
            const auto* bytes = reinterpret_cast<const uint8_t*>(source);
            const size_t chunk_size = 64ULL << 20;
            for (size_t offset = 0; offset < half_bytes; offset += chunk_size) {
                l0_.h2d(static_cast<uint8_t*>(ple_embeddings_[part]) + offset, bytes + offset,
                        std::min(chunk_size, half_bytes - offset));
                l0_.sync();
            }
            continue;
        }
        ple_embeddings_[part] = l0_.alloc_device(half_elems, 64);
        ple_scales_[part] = l0_.alloc_device((half_elems / kGemma4PleGroup) * sizeof(float), 64);
        const size_t block_elems = 32ULL << 20;
        std::vector<int8_t> q(block_elems);
        std::vector<float> scales(block_elems / kGemma4PleGroup);
        for (size_t offset = 0; offset < half_elems; offset += block_elems) {
            const size_t n = std::min(block_elems, half_elems - offset);
            gemma4_ple_quantize_i8(source + offset, n, q.data(), scales.data(), max_workers);
            l0_.h2d(static_cast<uint8_t*>(ple_embeddings_[part]) + offset, q.data(), n);
            l0_.h2d(static_cast<float*>(ple_scales_[part]) + offset / kGemma4PleGroup, scales.data(),
                    (n / kGemma4PleGroup) * sizeof(float));
            l0_.sync();
        }
    }
}

void Gemma4Engine::load_config_and_weights(const std::string& model_dir) {
    JsonVal root_cfg = JsonParser::parse(read_file_str(model_dir + "/config.json"));
    const JsonVal& tc = root_cfg.has("text_config") ? root_cfg.at("text_config") : root_cfg;
    cfg_ = parse_gemma4_text_config(tc);
    is_exl3_ = Exl3Config::is_exl3_dir(model_dir);

    bool is_xefitq_ckpt = false;
    bool is_xefitq_v4p1 = false;
    if (!is_exl3_) {
        SafetensorsStore st_probe;
        st_probe.open_dir(model_dir);
        const auto det = detect_xefitq_format_or_throw(st_probe);
        is_xefitq_ckpt = (det.tag == QuantFormatTag::XeFitqV4 || det.tag == QuantFormatTag::XeFitqV4p1);
        is_xefitq_v4p1 = (det.tag == QuantFormatTag::XeFitqV4p1);
        st_probe.close_all();
    }

    if (is_exl3_ && !cfg_.enable_moe && !cfg_.per_layer_input) {
        constexpr int kExl3DenseDefaultChunk = 1536; // >= kExl3DpMinRowsFp16 so FP16 L2-Strip prefill fires by default
        if (requested_prefill_chunk_ == 0) {
            max_batch_ = kExl3DenseDefaultChunk;
        } else if (requested_prefill_chunk_ >= 1 && requested_prefill_chunk_ <= 2048) {
            max_batch_ = std::max(128, requested_prefill_chunk_);
        } else {
            throw std::runtime_error("Fail-closed: Gemma-4 EXL3 --prefill-chunk must be in [1, 2048]");
        }
    } else {
        max_batch_ = gemma4_prefill_max_batch(cfg_, requested_prefill_chunk_, max_batch_);
        if (requested_prefill_chunk_ == 0 && !cfg_.enable_moe) {
            // VRAM headroom guard: estimate weights + full-attention KV + base scratch and clamp default chunk
            // down along 1024 -> 512 -> 256 -> 128 on tight 10-16 GB cards so dense 12B/31B never OOMs.
            const uint64_t est_w = (uint64_t)ple_residency_adjust((size_t)gemma4_dense_weight_bytes(cfg_));
            uint64_t est_full_kv = 0;
            for (int l = 0; l < cfg_.num_layers; ++l) {
                if (cfg_.kv_source[l] != l || cfg_.is_sliding[l]) continue;
                if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                    est_full_kv += (uint64_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
                } else if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                    est_full_kv += (uint64_t)max_seq_ * cfg_.num_kv_heads_full * (cfg_.head_dim_full + 4ULL);
                } else {
                    est_full_kv += 2ULL * (uint64_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
                }
            }
            est_full_kv *= (uint64_t)num_slots_;
            const uint64_t fixed = est_w + est_full_kv + (uint64_t)decode_rows_ * (uint64_t)cfg_.vocab_size * 4ULL + (384ULL << 20);
            const uint64_t avail = l0_.total_vram_bytes_ > fixed ? (l0_.total_vram_bytes_ - fixed) : 0ULL;
            const int clamped = gemma4_clamp_prefill_chunk_for_vram(cfg_, max_batch_, avail, is_exl3_, 128);
            if (clamped < max_batch_) {
                std::fprintf(stderr, "[gemma4] clamping default prefill chunk %d -> %d for VRAM headroom (%.2f GiB est free)\n",
                             max_batch_, clamped, avail / 1073741824.0);
                max_batch_ = clamped;
            }
        }
    }
    mlp_inter_stride_ = is_exl3_ ? gemma4_exl3_pad128(cfg_.intermediate_size) : cfg_.intermediate_size;
    moe_inter_stride_ = is_exl3_ ? gemma4_exl3_pad128(cfg_.moe_intermediate_size) : cfg_.moe_intermediate_size;

    if (is_exl3_ || is_xefitq_ckpt) {
        exl3_prefill_dtype_ = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
        if (moe_opt_.enabled) {
            throw std::runtime_error("Fail-closed: --moe-cache-slots is not supported on Gemma-4 EXL3/XeFITQ checkpoints");
        }
        // EXL3 and XeFITQ use native 128-GRF decode kernels instead of XeBit4 W4A16 digit-split fusions.
        dec_w4a8_ = false;
        dec_fuse_ = false;
    } else {
        if (dec_w4a8_ && cfg_.enable_moe) {
            throw std::runtime_error("XE_G4_DEC_W4A8=1 requires dense Gemma-4 (fail-closed)");
        }
        if (!dec_w4a8_forced_ && gemma4_default_decode_w4a16_dpas(cfg_, attn_dec_xmx_)) {
            dec_w4a8_ = true;
        }
    }
    if (cfg_.per_layer_input) {
        if (kv_dtype_ != KvDtype::BF16) {
            throw std::runtime_error("Gemma-4 E4B needs --kv-dtype bf16");
        }
        k_ple_project_ = l0_.get_kernel(mod_ops_, "gemma4_ple_project_bf16");
        k_ple_inputs_ = l0_.get_kernel(mod_ops_, "gemma4_ple_inputs_bf16");
        if (ple_dtype_ == Gemma4PleDtype::Int8) {
            // Its own kernel name: a pack that predates it has no gemma4_ple_inputs_int8, so refuse instead of
            // silently running the BF16 gather over INT8 bytes.
            k_ple_inputs_i8_ = l0_.try_get_kernel(mod_ops_, "gemma4_ple_inputs_int8");
            if (!k_ple_inputs_i8_) {
                throw std::runtime_error("Fail-closed: XE_G4_PLE_DTYPE=int8 needs kernel gemma4_ple_inputs_int8; "
                                         "update the kernel pack or unset XE_G4_PLE_DTYPE");
            }
            std::printf("[gemma4-ple] token table residency int8: %.2f GiB instead of %.2f GiB\n",
                        gemma4_ple_table_bytes(Gemma4PleDtype::Int8, cfg_.vocab_size, cfg_.num_layers,
                                               cfg_.per_layer_input) / 1073741824.0,
                        gemma4_ple_table_bytes(Gemma4PleDtype::Bf16, cfg_.vocab_size, cfg_.num_layers,
                                               cfg_.per_layer_input) / 1073741824.0);
        }
        k_ple_gate_ = l0_.get_kernel(mod_ops_, "gemma4_ple_gate_bf16");
        k_ple_project_xmx_ = l0_.get_kernel(mod_ops_, "gemma4_ple_project_xmx_bf16");
    } else if (cfg_.enable_moe) {
        // 26B-A4B Assistant MTP drafter & prefill fast paths (optional try_get_kernel with scalar fallback).
        k_ple_project_xmx_ = l0_.try_get_kernel(mod_ops_, "gemma4_ple_project_xmx_bf16");
        k_router_rows8_ = l0_.try_get_kernel(mod_ops_, "gemma4_router_rows8_bf16");
        k_qkv_rope_tab_ = l0_.try_get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_tab_bf16");
    }
    if (moe_opt_.enabled && !cfg_.enable_moe) {
        throw std::runtime_error("Fail-closed: --moe-cache-slots / --moe-host-gb need Gemma-4 MoE; " +
                                 gemma4_model_label(cfg_) + " has no routed experts");
    }

    auto estimate_kv_bytes = [&]() -> size_t {
        int sliding_ring = gemma4_sliding_ring_cap(cfg_.sliding_window, max_batch_);
        size_t est_kv = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (cfg_.kv_source[l] != l) continue;
            if (cfg_.is_sliding[l]) {
                est_kv += 2ULL * (size_t)sliding_ring * cfg_.num_kv_heads_sliding * cfg_.head_dim_sliding * 2ULL;
            } else if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                est_kv += (size_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
            } else if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                est_kv += (size_t)max_seq_ * cfg_.num_kv_heads_full * (cfg_.head_dim_full + 4ULL);
            } else {
                est_kv += 2ULL * (size_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
            }
        }
        return est_kv * (size_t)num_slots_;
    };

    if (is_xefitq_ckpt) {
        if (cfg_.enable_moe) {
            throw std::runtime_error(
                "Fail-closed: Gemma-4 XeFITQ v4.1 dense engine supports dense Gemma-4 (12B / 31B / E4B); "
                "Gemma-4 routed MoE XeFITQ is not supported here");
        }
        auto xs = std::make_unique<XeFitqState>();
        xs->is_v4p1 = is_xefitq_v4p1;
        xs->is_gemma4_12b = gemma4_is_12b_sensitive_prefill(cfg_);
        xs->env = read_xefitq_v4_env_flags();
        const char* pre_env = std::getenv("XE_PREFILL_PRECISION");
        if (pre_env != nullptr && pre_env[0] != '\0') {
            xs->policy = prefill_precision_to_exl3_dtype(parse_prefill_precision(pre_env));
        } else {
            xs->policy = exl3_prefill_dtype_;
        }
        if (!xs->kernels.try_load(l0_, kernel_dir_)) {
            xs->kernels.require_loaded("Gemma4Engine(XeFITQ)");
        }

        SafetensorsStore st;
        st.open_dir(model_dir);

        const std::string pfx = (st.has("model.language_model.embed_tokens.weight") ||
                                 !find_kroq_zipf_header_key(st, "model.language_model.embed_tokens").empty())
                                    ? "model.language_model"
                                    : "model";
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size;
        if (!find_kroq_zipf_header_key(st, pfx + ".embed_tokens").empty()) {
            const auto emb_bf16 = decode_gemma4_zipf_bf16(st, pfx + ".embed_tokens",
                                                          cfg_.vocab_size, cfg_.hidden_size);
            embed_tokens_ = l0_.alloc_device(emb_elems * sizeof(uint16_t), 64);
            l0_.h2d(embed_tokens_, emb_bf16.data(), emb_elems * sizeof(uint16_t));
            l0_.sync();
            xs->zipf_embed_loaded = true;
        } else {
            embed_tokens_ = upload_raw_bf16_flex(l0_, st, pfx + ".embed_tokens.weight", emb_elems);
        }

        final_norm_ = upload_raw_bf16_flex(l0_, st, pfx + ".norm.weight", (size_t)cfg_.hidden_size);
        const size_t P = (size_t)cfg_.per_layer_input;
        if (P) {
            const int width = cfg_.num_layers * cfg_.per_layer_input;
            const auto table_bf16 = read_bf16_vec_flex(st, pfx + ".embed_tokens_per_layer.weight",
                                                       (size_t)cfg_.vocab_size * (size_t)width);
            upload_ple_table(table_bf16.data());
            ple_model_projection_ = upload_raw_bf16_flex(l0_, st, pfx + ".per_layer_model_projection.weight",
                                                         (size_t)width * (size_t)cfg_.hidden_size);
            ple_projection_norm_ = upload_raw_bf16_flex(l0_, st, pfx + ".per_layer_projection_norm.weight", P);
        }

        layers_.resize(cfg_.num_layers);
        xs->layers.resize(static_cast<size_t>(cfg_.num_layers));
        SafetensorsStore::H2DStream h2d_stream(l0_);

        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[l];
            auto& xl = xs->layers[static_cast<size_t>(l)];
            lw.is_sliding   = cfg_.is_sliding[l];
            lw.head_dim     = lw.is_sliding ? cfg_.head_dim_sliding : cfg_.head_dim_full;
            lw.num_kv_heads = lw.is_sliding ? cfg_.num_kv_heads_sliding : cfg_.num_kv_heads_full;
            lw.rope_angles  = lw.is_sliding ? (lw.head_dim / 2) : (int)(lw.head_dim * 0.25 / 2);
            lw.rope_theta   = lw.is_sliding ? 10000.0f : 1000000.0f;
            lw.k_eq_v       = (!lw.is_sliding) && cfg_.attention_k_eq_v;

            const std::string lp = pfx + ".layers." + std::to_string(l);
            const size_t H = (size_t)cfg_.hidden_size;
            lw.input_layernorm          = upload_raw_bf16_flex(l0_, st, lp + ".input_layernorm.weight", H);
            lw.post_attention_layernorm = upload_raw_bf16_flex(l0_, st, lp + ".post_attention_layernorm.weight", H);
            lw.pre_ffn_norm             = upload_raw_bf16_flex(l0_, st, lp + ".pre_feedforward_layernorm.weight", H);
            lw.post_ffn_norm            = upload_raw_bf16_flex(l0_, st, lp + ".post_feedforward_layernorm.weight", H);
            lw.layer_scalar             = upload_raw_bf16_flex(l0_, st, lp + ".layer_scalar", 1);
            lw.q_norm                   = upload_raw_bf16_flex(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)lw.head_dim);

            const int q_n = cfg_.num_heads * lw.head_dim;
            const int kv_n = lw.num_kv_heads * lw.head_dim;
            int col_off = 0;
            xl.qkv_parts.clear();
            {
                Gemma4XeFitqSlot s;
                s.load(l0_, st, &h2d_stream, lp + ".self_attn.q_proj", col_off, q_n);
                col_off += q_n;
                xl.qkv_parts.push_back(std::move(s));
            }
            if (cfg_.kv_source[l] == l) {
                lw.k_norm = upload_raw_bf16_flex(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)lw.head_dim);
                {
                    Gemma4XeFitqSlot s;
                    s.load(l0_, st, &h2d_stream, lp + ".self_attn.k_proj", col_off, kv_n);
                    col_off += kv_n;
                    xl.qkv_parts.push_back(std::move(s));
                }
                if (!lw.k_eq_v) {
                    Gemma4XeFitqSlot s;
                    s.load(l0_, st, &h2d_stream, lp + ".self_attn.v_proj", col_off, kv_n);
                    col_off += kv_n;
                    xl.qkv_parts.push_back(std::move(s));
                }
            }
            xl.qkv_total_n = col_off;
            xl.o_proj.load(l0_, st, &h2d_stream, lp + ".self_attn.o_proj", 0, cfg_.hidden_size);

            if (XeFitqV4Linear::has_layer(st, lp + ".mlp.gate_up_proj")) {
                xl.mlp_gate_up.load(l0_, st, &h2d_stream, lp + ".mlp.gate_up_proj", 0, 2 * mlp_inter_stride_);
            } else {
                xl.gate_proj.load(l0_, st, &h2d_stream, lp + ".mlp.gate_proj", 0, mlp_inter_stride_);
                xl.up_proj.load(l0_, st, &h2d_stream, lp + ".mlp.up_proj", mlp_inter_stride_, mlp_inter_stride_);
            }
            xl.mlp_down.load(l0_, st, &h2d_stream, lp + ".mlp.down_proj", 0, cfg_.hidden_size);

            if (P) {
                lw.ple_gate = upload_raw_bf16_flex(l0_, st, lp + ".per_layer_input_gate.weight", P * H);
                lw.ple_projection = upload_raw_bf16_flex(l0_, st, lp + ".per_layer_projection.weight", H * P);
                lw.ple_norm = upload_raw_bf16_flex(l0_, st, lp + ".post_per_layer_input_norm.weight", H);
            }
        }

        const bool eff_i8 = !xs->env.prefill_fp16 && gemma4_xefitq_prefill_uses_int8(xs->policy, cfg_);
        std::printf("[xefitq-gemma4] %s | prefill=%s (effective=%s%s) | embed=%s | weights=%.2f GiB\n",
                    xs->is_v4p1 ? "v4.1" : "v4.0",
                    exl3_prefill_dtype_name(xs->policy),
                    eff_i8 ? "int8" : "fp16-exact",
                    xs->is_gemma4_12b ? ", gemma4-12b-guard" : "",
                    xs->zipf_embed_loaded ? "xez4->gpu-bf16" : "gpu-bf16",
                    l0_.alloc_device_bytes_ / 1073741824.0);
        xefitq_ = std::move(xs);
        l0_.sync();
        st.close_all();
        return;
    }

    if (is_exl3_) {
        Exl3Config exl3_cfg = Exl3Config::load_dir(model_dir);
        load_exl3_kernels();

        SafetensorsStore st;
        st.open_dir(model_dir);

        const std::string pfx = (st.has("model.language_model.embed_tokens.weight") ||
                                 st.has("model.language_model.embed_tokens.trellis"))
                                    ? "model.language_model"
                                    : "model";
        {
            const size_t est_weights = ple_residency_adjust(
                (size_t)gemma4_exl3_weight_bytes(cfg_, exl3_cfg, pfx, has_drafter_));
            const size_t extra_chunk_scratch = (max_batch_ > 512) ? (size_t)(max_batch_ - 512) * 262144ULL : 0ULL;
            const std::string what = gemma4_model_label(cfg_) + " EXL3 (weights + KV + scratch)";
            l0_.check_vram_budget(est_weights + estimate_kv_bytes() + (384ULL << 20) + extra_chunk_scratch, what.c_str());
        }

        // Load embed_tokens: supports BOTH BF16/F16/F32 .weight AND EXL3 ring (.trellis + .signs).
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size;
        if (st.has(pfx + ".embed_tokens.trellis")) {
            const auto& tr = st.get(pfx + ".embed_tokens.trellis");
            if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != cfg_.vocab_size) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.trellis shape/dtype mismatch");
            }
            const auto& sg = st.get(pfx + ".embed_tokens.signs");
            size_t sg_elems = 1;
            for (int64_t s : sg.shape) sg_elems *= (size_t)s;
            if (sg_elems != (size_t)cfg_.hidden_size) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs element count mismatch");
            }
            std::vector<float> signs_f32((size_t)cfg_.hidden_size);
            if (sg.dtype == "F16") {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(sg.data);
                for (int i = 0; i < cfg_.hidden_size; ++i) signs_f32[(size_t)i] = exl3_f16_to_f32(src[i]);
            } else if (sg.dtype == "BF16") {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(sg.data);
                for (int i = 0; i < cfg_.hidden_size; ++i) signs_f32[(size_t)i] = exl3_bf16_to_f32(src[i]);
            } else if (sg.dtype == "F32") {
                std::memcpy(signs_f32.data(), sg.data, signs_f32.size() * sizeof(float));
            } else {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs dtype: " + sg.dtype);
            }
            h_embed_tokens_.resize(emb_elems);
            exl3_unpack_embed_tokens_bf16(reinterpret_cast<const uint16_t*>(tr.data),
                                          cfg_.vocab_size, (int)tr.shape[1],
                                          signs_f32.data(), cfg_.hidden_size,
                                          h_embed_tokens_.data());
        } else {
            h_embed_tokens_ = read_bf16_vec_flex(st, pfx + ".embed_tokens.weight", emb_elems);
        }

        // Load native EXL3 lm_head when present (2.67x less decode bandwidth than BF16 tied head);
        // keep embed_tokens on host RAM when no drafter needs GPU embed_tokens_ (saves ~1.88 GiB VRAM on 12B).
        const std::string lm_key = gemma4_exl3_resolve_lm_head_key(exl3_cfg, pfx);
        int lm_bits2 = 0;
        if (!lm_key.empty()) {
            const auto& lm_meta = exl3_cfg.require_exl3_mul1(lm_key);
            if (exl3_lmhead_bits2_index(lm_meta.bits2) < 0) {
                throw std::runtime_error("Fail-closed: Gemma-4 EXL3 lm_head bits2=" + std::to_string(lm_meta.bits2) +
                                         " has no native FP32 lm_head kernel (supported: b8, b10, b12, b16)");
            }
            lm_head_exl3_ = load_exl3_linear_g4(l0_, st, exl3_cfg, {lm_key}, cfg_.hidden_size, {cfg_.vocab_size});
            lm_bits2 = lm_meta.bits2;
        }
        if (lm_key.empty() || has_drafter_) {
            const size_t emb_bytes = h_embed_tokens_.size() * sizeof(uint16_t);
            embed_tokens_ = l0_.alloc_device(emb_bytes, 64);
            l0_.h2d(embed_tokens_, h_embed_tokens_.data(), emb_bytes);
            l0_.sync();
            h_embed_tokens_.clear();
            h_embed_tokens_.shrink_to_fit();
        } else {
            embed_tokens_ = nullptr;
        }

        final_norm_ = upload_raw_bf16_flex(l0_, st, pfx + ".norm.weight", (size_t)cfg_.hidden_size);
        const size_t P = (size_t)cfg_.per_layer_input;
        if (P) {
            const int width = cfg_.num_layers * cfg_.per_layer_input;
            const auto table_bf16 = read_bf16_vec_flex(st, pfx + ".embed_tokens_per_layer.weight",
                                                       (size_t)cfg_.vocab_size * (size_t)width);
            upload_ple_table(table_bf16.data());
            ple_model_projection_ = upload_raw_bf16_flex(l0_, st, pfx + ".per_layer_model_projection.weight",
                                                         (size_t)width * (size_t)cfg_.hidden_size);
            ple_projection_norm_ = upload_raw_bf16_flex(l0_, st, pfx + ".per_layer_projection_norm.weight", P);
        }

        StagingBuf stage(l0_, 48ULL * 1024 * 1024);
        layers_.resize(cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[l];
            lw.is_sliding   = cfg_.is_sliding[l];
            lw.head_dim     = lw.is_sliding ? cfg_.head_dim_sliding : cfg_.head_dim_full;
            lw.num_kv_heads = lw.is_sliding ? cfg_.num_kv_heads_sliding : cfg_.num_kv_heads_full;
            lw.rope_angles  = lw.is_sliding ? (lw.head_dim / 2) : (int)(lw.head_dim * 0.25 / 2);
            lw.rope_theta   = lw.is_sliding ? 10000.0f : 1000000.0f;
            lw.k_eq_v       = (!lw.is_sliding) && cfg_.attention_k_eq_v;

            const std::string lp = pfx + ".layers." + std::to_string(l);
            const size_t H = (size_t)cfg_.hidden_size;
            const size_t E = (size_t)cfg_.num_experts;
            lw.input_layernorm          = upload_raw_bf16_flex(l0_, st, lp + ".input_layernorm.weight", H);
            lw.post_attention_layernorm = upload_raw_bf16_flex(l0_, st, lp + ".post_attention_layernorm.weight", H);
            lw.pre_ffn_norm             = upload_raw_bf16_flex(l0_, st, lp + ".pre_feedforward_layernorm.weight", H);
            lw.post_ffn_norm            = upload_raw_bf16_flex(l0_, st, lp + ".post_feedforward_layernorm.weight", H);
            lw.layer_scalar             = upload_raw_bf16_flex(l0_, st, lp + ".layer_scalar", 1);
            lw.q_norm                   = upload_raw_bf16_flex(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)lw.head_dim);

            std::vector<std::string> qkv_names = {lp + ".self_attn.q_proj"};
            std::vector<int> qkv_ns = {cfg_.num_heads * lw.head_dim};
            if (cfg_.kv_source[l] == l) {
                lw.k_norm = upload_raw_bf16_flex(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)lw.head_dim);
                qkv_names.push_back(lp + ".self_attn.k_proj");
                qkv_ns.push_back(lw.num_kv_heads * lw.head_dim);
                if (!lw.k_eq_v) {
                    qkv_names.push_back(lp + ".self_attn.v_proj");
                    qkv_ns.push_back(lw.num_kv_heads * lw.head_dim);
                }
            }
            const int exp_o_k = cfg_.num_heads * lw.head_dim;
            lw.qkv_proj = load_exl3_linear_g4(l0_, st, exl3_cfg, qkv_names, cfg_.hidden_size, qkv_ns);
            lw.o_proj   = load_exl3_linear_g4(l0_, st, exl3_cfg, {lp + ".self_attn.o_proj"}, exp_o_k, {cfg_.hidden_size});

            lw.mlp_gate_up = load_exl3_linear_g4(l0_, st, exl3_cfg,
                                                 {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"},
                                                 cfg_.hidden_size, {cfg_.intermediate_size, cfg_.intermediate_size});
            lw.mlp_down    = load_exl3_linear_g4(l0_, st, exl3_cfg,
                                                 {lp + ".mlp.down_proj"},
                                                 cfg_.intermediate_size, {cfg_.hidden_size});
            if (P) {
                lw.ple_gate = upload_raw_bf16_flex(l0_, st, lp + ".per_layer_input_gate.weight", P * H);
                lw.ple_projection = upload_raw_bf16_flex(l0_, st, lp + ".per_layer_projection.weight", H * P);
                lw.ple_norm = upload_raw_bf16_flex(l0_, st, lp + ".post_per_layer_input_norm.weight", H);
            }
            if (!cfg_.enable_moe) continue;

            lw.post_ffn_norm_1          = upload_raw_bf16_flex(l0_, st, lp + ".post_feedforward_layernorm_1.weight", H);
            lw.pre_ffn_norm_2           = upload_raw_bf16_flex(l0_, st, lp + ".pre_feedforward_layernorm_2.weight", H);
            lw.post_ffn_norm_2          = upload_raw_bf16_flex(l0_, st, lp + ".post_feedforward_layernorm_2.weight", H);
            lw.router_scale             = upload_raw_bf16_flex(l0_, st, lp + ".router.scale", H);
            lw.router_proj              = upload_raw_bf16_flex(l0_, st, lp + ".router.proj.weight", E * H);
            lw.router_per_expert_scale  = upload_raw_bf16_flex(l0_, st, lp + ".router.per_expert_scale", E);

            lw.exp_gate_up = load_exl3_moe_proj_g4(l0_, st, exl3_cfg, stage, lp, "gate_proj",
                                                   cfg_.num_experts, cfg_.hidden_size, cfg_.moe_intermediate_size);
            lw.exp_exl3_up = load_exl3_moe_proj_g4(l0_, st, exl3_cfg, stage, lp, "up_proj",
                                                   cfg_.num_experts, cfg_.hidden_size, cfg_.moe_intermediate_size);
            lw.exp_down    = load_exl3_moe_proj_g4(l0_, st, exl3_cfg, stage, lp, "down_proj",
                                                   cfg_.num_experts, cfg_.moe_intermediate_size, cfg_.hidden_size);
        }
        l0_.sync();
        st.close_all();
        std::printf("[exl3-gemma4] native mul1 %.2f bpw | lm_head=%s | embed=%s | prefill=%s | l2strip=%s | weights=%.2f GiB\n",
                    exl3_cfg.bits,
                    lm_head_exl3_.is_exl3 ? ("exl3-b" + std::to_string(lm_bits2)).c_str() : "tied-bf16",
                    embed_tokens_ ? "gpu-bf16" : "host-bf16",
                    exl3_prefill_dtype_name(exl3_prefill_dtype_),
                    exl3_dp_enabled_ ? (exl3_dp_int8_ ? "int8" : "fp16") : "off",
                    l0_.alloc_device_bytes_ / 1073741824.0);
        return;
    }

    // Read quantization_config.json and fail-closed verify Hadamard sign SHA-256!
    JsonVal qc = JsonParser::parse(read_file_str(model_dir + "/quantization_config.json"));
    const std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed)");
    }
    gemma4_validate_quant_manifest(qc);
    cfg_.had_seed = (uint64_t)qc.at("had_seed").as_int(101);
    // Dense checkpoints rotate every projection with one block size, stated in quantization_config.json; the MoE
    // checkpoint layout fixes Had-64 for the K=2112 dense down and the K=704 expert down projections.
    int dense_down_had = 64;
    if (!cfg_.enable_moe) {
        if (!qc.has("had_block") || qc.at("had_block").type != JsonVal::Number || qc.at("had_block").as_int() != 128) {
            throw std::runtime_error("Fail-closed: dense Gemma-4 needs quantization_config.json had_block = 128");
        }
        if (cfg_.intermediate_size % 128 != 0) {
            throw std::runtime_error("Fail-closed: dense Gemma-4 with had_block 128 needs intermediate_size % 128 == 0");
        }
        dense_down_had = 128;
    }
    // Pre-upload fail-closed VRAM budget check (protects 16GB B50 / 24GB B60 / B65 / B70 before weight upload)
    {
        size_t est_weights = ple_residency_adjust(
            !cfg_.enable_moe ? (size_t)gemma4_dense_weight_bytes(cfg_)
                             : moe_opt_.enabled ? (size_t)(2.5 * 1073741824.0) : (size_t)(14.2 * 1073741824.0));
        const std::string what = gemma4_model_label(cfg_) + " (weights + KV + scratch)";
        l0_.check_vram_budget(est_weights + estimate_kv_bytes() + (384ULL << 20), what.c_str());
    }
    upload_hadamard_signs(l0_, qc, cfg_.had_seed, signs_by_k_);

    SafetensorsStore local_st;
    SafetensorsStore* stp = &local_st;
    if (moe_opt_.enabled) {
        moe_owned_store_ = std::make_unique<SafetensorsStore>();
        moe_owned_store_->open_dir(model_dir);
        stp = moe_owned_store_.get();
    } else {
        local_st.open_dir(model_dir);
    }
    SafetensorsStore& st = *stp;

    std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    if (moe_opt_.enabled) moe_pfx_ = pfx;
    embed_tokens_ = upload_raw(l0_, st, pfx + ".embed_tokens.weight", "BF16", (size_t)cfg_.vocab_size * cfg_.hidden_size);
    final_norm_   = upload_raw(l0_, st, pfx + ".norm.weight", "BF16", (size_t)cfg_.hidden_size);
    const size_t P = (size_t)cfg_.per_layer_input;
    if (P) {
        const int width = cfg_.num_layers * cfg_.per_layer_input;
        const auto& table = st.get(pfx + ".embed_tokens_per_layer.weight");
        if (table.dtype != "BF16" || table.shape != std::vector<int64_t>{cfg_.vocab_size, width} ||
            table.nbytes != 2 * (size_t)(cfg_.vocab_size / 2) * width * sizeof(uint16_t)) {
            throw std::runtime_error("Gemma-4 E4B per-layer token table shape or dtype mismatch");
        }
        // Split by token ID so no allocation exceeds the device's single-buffer limit.
        upload_ple_table(reinterpret_cast<const uint16_t*>(table.data));
        ple_model_projection_ = upload_raw(l0_, st, pfx + ".per_layer_model_projection.weight", "BF16",
                                           (size_t)width * cfg_.hidden_size);
        ple_projection_norm_ = upload_raw(l0_, st, pfx + ".per_layer_projection_norm.weight", "BF16", P);
    }

    StagingBuf stage(l0_, 48ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_sliding   = cfg_.is_sliding[l];
        lw.head_dim     = lw.is_sliding ? cfg_.head_dim_sliding : cfg_.head_dim_full;
        lw.num_kv_heads = lw.is_sliding ? cfg_.num_kv_heads_sliding : cfg_.num_kv_heads_full;
        lw.rope_angles  = lw.is_sliding ? (lw.head_dim / 2) : (int)(lw.head_dim * 0.25 / 2); // 128 or 64
        lw.rope_theta   = lw.is_sliding ? 10000.0f : 1000000.0f;
        lw.k_eq_v       = (!lw.is_sliding) && cfg_.attention_k_eq_v;

        std::string lp = pfx + ".layers." + std::to_string(l);
        const size_t H = (size_t)cfg_.hidden_size;
        const size_t E = (size_t)cfg_.num_experts;
        lw.input_layernorm          = upload_raw(l0_, st, lp + ".input_layernorm.weight", "BF16", H);
        lw.post_attention_layernorm = upload_raw(l0_, st, lp + ".post_attention_layernorm.weight", "BF16", H);
        lw.pre_ffn_norm             = upload_raw(l0_, st, lp + ".pre_feedforward_layernorm.weight", "BF16", H);
        lw.post_ffn_norm            = upload_raw(l0_, st, lp + ".post_feedforward_layernorm.weight", "BF16", H);
        lw.layer_scalar             = upload_raw(l0_, st, lp + ".layer_scalar", "BF16", 1);
        lw.q_norm                   = upload_raw(l0_, st, lp + ".self_attn.q_norm.weight", "BF16", (size_t)lw.head_dim);
        std::vector<std::string> qkv_names = {lp + ".self_attn.q_proj"};
        int projected_kv_heads = 0;
        if (cfg_.kv_source[l] == l) {
            lw.k_norm = upload_raw(l0_, st, lp + ".self_attn.k_norm.weight", "BF16", (size_t)lw.head_dim);
            qkv_names.push_back(lp + ".self_attn.k_proj");
            if (!lw.k_eq_v) qkv_names.push_back(lp + ".self_attn.v_proj");
            projected_kv_heads = lw.num_kv_heads;
        }
        int exp_qkv_n = (cfg_.num_heads + (lw.k_eq_v ? 1 : 2) * projected_kv_heads) * lw.head_dim;
        int exp_o_k   = cfg_.num_heads * lw.head_dim;
        lw.qkv_proj = load_fused_linear(l0_, st, stage, qkv_names, 128, cfg_.hidden_size, exp_qkv_n);
        lw.o_proj   = load_fused_linear(l0_, st, stage, {lp + ".self_attn.o_proj"}, 128, exp_o_k, cfg_.hidden_size);

        lw.mlp_gate_up = load_fused_linear(l0_, st, stage, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, 128, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down    = load_fused_linear(l0_, st, stage, {lp + ".mlp.down_proj"}, dense_down_had, cfg_.intermediate_size, cfg_.hidden_size);
        if (P) {
            lw.ple_gate = upload_raw(l0_, st, lp + ".per_layer_input_gate.weight", "BF16", P * H);
            lw.ple_projection = upload_raw(l0_, st, lp + ".per_layer_projection.weight", "BF16", H * P);
            lw.ple_norm = upload_raw(l0_, st, lp + ".post_per_layer_input_norm.weight", "BF16", H);
        }
        if (!cfg_.enable_moe) continue;

        lw.post_ffn_norm_1          = upload_raw(l0_, st, lp + ".post_feedforward_layernorm_1.weight", "BF16", H);
        lw.pre_ffn_norm_2           = upload_raw(l0_, st, lp + ".pre_feedforward_layernorm_2.weight", "BF16", H);
        lw.post_ffn_norm_2          = upload_raw(l0_, st, lp + ".post_feedforward_layernorm_2.weight", "BF16", H);
        lw.router_scale             = upload_raw(l0_, st, lp + ".router.scale", "BF16", H);
        lw.router_proj              = upload_raw(l0_, st, lp + ".router.proj.weight", "BF16", E * H);
        lw.router_per_expert_scale  = upload_raw(l0_, st, lp + ".router.per_expert_scale", "BF16", E);
        if (moe_opt_.enabled) {
            // Routed experts are sized after alloc_scratch_and_kv() so the cache can use the true free VRAM.
            lw.exp_gate_up = {};
            lw.exp_gate_up.E = cfg_.num_experts; lw.exp_gate_up.K = cfg_.hidden_size;
            lw.exp_gate_up.N = 2 * cfg_.moe_intermediate_size; lw.exp_gate_up.had_block = 128;
            lw.exp_down = {};
            lw.exp_down.E = cfg_.num_experts; lw.exp_down.K = cfg_.moe_intermediate_size;
            lw.exp_down.N = cfg_.hidden_size; lw.exp_down.had_block = 64;
        } else {
            lw.exp_gate_up = load_moe_experts(l0_, st, stage, lp, cfg_.num_experts,
                                              cfg_.hidden_size, cfg_.moe_intermediate_size, true, 128);
            lw.exp_down    = load_moe_experts(l0_, st, stage, lp, cfg_.num_experts,
                                              cfg_.moe_intermediate_size, cfg_.hidden_size, false, 64); // K=704 -> Had64!
        }
    }
    l0_.sync();
    if (!moe_opt_.enabled) st.close_all(); // Release mmap pages immediately when no pinned-mirror census follows.
}

void Gemma4Engine::alloc_scratch_and_kv() {
    // 1. KV cache per layer:
    //    - 25 sliding layers: ALWAYS lossless BF16 circular ring (ring_cap >= window + max_batch_ + 64)
    //    - 5 full k_eq_v layers: BF16 (20 KiB/tok), BF16_SHARED (10 KiB/tok), or INT8_SHARED (5.02 KiB/tok)
    int sliding_ring = gemma4_sliding_ring_cap(cfg_.sliding_window, max_batch_);
    if (sliding_ring < cfg_.sliding_window + max_batch_) {
        throw std::runtime_error("Sliding ring capacity invariant violated");
    }
    // Fail-closed VRAM precheck before allocating KV + scratch (protects B50 16GB / B60 24GB / B65 / B70)
    {
        size_t est_kv = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (cfg_.kv_source[l] != l) continue;
            const auto& lw = layers_[l];
            if (lw.is_sliding) {
                est_kv += 2ULL * sliding_ring * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                est_kv += (size_t)max_seq_ * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                est_kv += (size_t)max_seq_ * lw.num_kv_heads * (lw.head_dim * sizeof(int8_t) + sizeof(float));
            } else {
                est_kv += 2ULL * max_seq_ * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            }
        }
        size_t est_scratch = (size_t)decode_rows_ * cfg_.vocab_size * sizeof(float) + (384ULL << 20)
                           + ((max_batch_ > 512) ? (size_t)(max_batch_ - 512) * 262144ULL : 0ULL);
        est_kv *= (size_t)num_slots_;
        const std::string what = gemma4_model_label(cfg_) + " (KV + scratch)";
        l0_.check_vram_budget(est_kv + est_scratch, what.c_str());
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        if (cfg_.kv_source[l] != l) {
            const auto& owner = layers_[cfg_.kv_source[l]];
            lw.k_cache = owner.k_cache;
            lw.v_cache = owner.v_cache;
            lw.u_scales = owner.u_scales;
            lw.slot_k = owner.slot_k;
            lw.slot_v = owner.slot_v;
            lw.slot_u_scales = owner.slot_u_scales;
            lw.kv_cap = owner.kv_cap;
            lw.ring_cap = owner.ring_cap;
            continue;
        }
        lw.slot_k.assign((size_t)num_slots_, nullptr);
        lw.slot_v.assign((size_t)num_slots_, nullptr);
        lw.slot_u_scales.assign((size_t)num_slots_, nullptr);
        if (lw.is_sliding) {
            lw.kv_cap = sliding_ring;
            lw.ring_cap = sliding_ring;
            size_t kv_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            uint8_t* k_base = static_cast<uint8_t*>(l0_.alloc_device(kv_bytes * (size_t)num_slots_, 64));
            uint8_t* v_base = static_cast<uint8_t*>(l0_.alloc_device(kv_bytes * (size_t)num_slots_, 64));
            for (int s = 0; s < num_slots_; ++s) {
                lw.slot_k[(size_t)s] = k_base + (size_t)s * kv_bytes;
                lw.slot_v[(size_t)s] = v_base + (size_t)s * kv_bytes;
            }
            lw.k_cache = lw.slot_k[0];
            lw.v_cache = lw.slot_v[0];
        } else {
            lw.kv_cap = max_seq_;
            lw.ring_cap = 0;
            if (lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                size_t u_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
                uint8_t* k_base = static_cast<uint8_t*>(l0_.alloc_device(u_bytes * (size_t)num_slots_, 64));
                for (int s = 0; s < num_slots_; ++s) lw.slot_k[(size_t)s] = k_base + (size_t)s * u_bytes;
                lw.k_cache = lw.slot_k[0];
                lw.v_cache = nullptr;
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                size_t u_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(int8_t);
                size_t s_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * sizeof(float);
                uint8_t* k_base = static_cast<uint8_t*>(l0_.alloc_device(u_bytes * (size_t)num_slots_, 64));
                uint8_t* sc_base = static_cast<uint8_t*>(l0_.alloc_device(s_bytes * (size_t)num_slots_, 64));
                for (int s = 0; s < num_slots_; ++s) {
                    lw.slot_k[(size_t)s] = k_base + (size_t)s * u_bytes;
                    lw.slot_u_scales[(size_t)s] = sc_base + (size_t)s * s_bytes;
                }
                lw.k_cache = lw.slot_k[0];
                lw.u_scales = lw.slot_u_scales[0];
                lw.v_cache = nullptr;
            } else {
                size_t kv_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
                uint8_t* k_base = static_cast<uint8_t*>(l0_.alloc_device(kv_bytes * (size_t)num_slots_, 64));
                uint8_t* v_base = static_cast<uint8_t*>(l0_.alloc_device(kv_bytes * (size_t)num_slots_, 64));
                for (int s = 0; s < num_slots_; ++s) {
                    lw.slot_k[(size_t)s] = k_base + (size_t)s * kv_bytes;
                    lw.slot_v[(size_t)s] = v_base + (size_t)s * kv_bytes;
                }
                lw.k_cache = lw.slot_k[0];
                lw.v_cache = lw.slot_v[0];
            }
        }
    }
    // Precompute double-precision proportional RoPE inv_freq[64] for full layers (D=512, theta=1e6)
    {
        std::vector<float> inv_f(64);
        for (int i = 0; i < 64; ++i) {
            inv_f[i] = (float)std::pow(1000000.0, -(double)(2 * i) / 512.0);
        }
        d_full_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
        l0_.h2d(d_full_inv_freq_, inv_f.data(), 64 * sizeof(float));
        l0_.sync();
    }
    // 26B-A4B prefill RoPE tables (BF16 KV path only): filled on the GPU with the M = 1 kernel's expressions.
    if (k_qkv_rope_tab_ && kv_dtype_ == KvDtype::BF16) {
        ze_kernel_handle_t k_tab = l0_.try_get_kernel(mod_ops_, "gemma4_rope_table_f32");
        if (!k_tab) {
            k_qkv_rope_tab_ = nullptr;
        } else {
            for (int type = 0; type < 2; ++type) {
                const Gemma4LayerWeights* ref = nullptr;
                for (const auto& lw : layers_) {
                    if (lw.is_sliding == (type == 0)) { ref = &lw; break; }
                }
                if (!ref || ref->rope_angles <= 0) continue;
                for (const auto& lw : layers_) {
                    if (lw.is_sliding == ref->is_sliding &&
                        (lw.rope_angles != ref->rope_angles || lw.rope_theta != ref->rope_theta || lw.head_dim != ref->head_dim)) {
                        throw std::runtime_error("Gemma-4 26B-A4B: RoPE differs between layers of one type");
                    }
                }
                d_rope_tab_[type] = l0_.alloc_device((size_t)max_seq_ * ref->rope_angles * 2 * sizeof(float), 64);
                l0_.launch(k_tab, (uint32_t)((ref->rope_angles + 63) / 64), (uint32_t)max_seq_, 1, 64, 1, 1,
                           d_rope_tab_[type], ref->rope_angles, ref->rope_theta, ref->head_dim);
            }
            l0_.sync();
        }
    }

    // 2. Reusable activation scratch for M <= max_batch_ (8)
    int M = max_batch_;
    int H = cfg_.hidden_size;
    d_tok_ids_   = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device((size_t)M * H * 2, 64);
    d_norm_      = l0_.alloc_device((size_t)M * H * 2, 64);
    const int qkv_sliding_cols = (cfg_.num_heads + 2 * cfg_.num_kv_heads_sliding) * cfg_.head_dim_sliding;
    const int qkv_full_cols = (cfg_.num_heads + (cfg_.attention_k_eq_v ? 1 : 2) * cfg_.num_kv_heads_full) * cfg_.head_dim_full;
    const int max_qkv_cols = std::max(qkv_sliding_cols, qkv_full_cols);
    const int max_head_dim = std::max(cfg_.head_dim_sliding, cfg_.head_dim_full);
    d_qkv_       = l0_.alloc_device((size_t)M * (size_t)max_qkv_cols * 2, 64);
    d_q_         = l0_.alloc_device((size_t)M * cfg_.num_heads * max_head_dim * 2, 64);
    d_attn_out_  = l0_.alloc_device((size_t)M * cfg_.num_heads * max_head_dim * 2, 64);
    // Split-K partials only need the splits of the deepest bucket reachable up to max_seq (sliding <= 16);
    // scaling with the real budget shrinks the decode scratch by ~25 MiB at 32K on 10-16 GB cards.
    const int base_splits = gemma4_decode_alloc_splits(max_seq_);
    dec_split_len_ = std::max(512, ((max_seq_ + base_splits - 1) / base_splits + 15) / 16 * 16);
    const bool boost_full_splits = (cfg_.num_kv_heads_full == 1 && base_splits > 1 &&
                                    !gemma4_env_switch("XE_G4_SLM_EXACT_SPLITS", false) &&
                                    (g4_is_slm_attn(l0_, k_attn_d512_) ||
                                     g4_is_slm_attn(l0_, k_attn_su_bf16_) ||
                                     g4_is_slm_attn(l0_, k_attn_su_int8_)));
    max_splits_ = boost_full_splits ? std::min(128, base_splits * 4) : base_splits;
    d_mid_o_     = l0_.alloc_device((size_t)decode_rows_ * cfg_.num_heads * max_splits_ * max_head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)decode_rows_ * cfg_.num_heads * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device((size_t)M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device((size_t)M * 2 * mlp_inter_stride_ * 2, 64);
    d_mlp_act_   = l0_.alloc_device((size_t)M * mlp_inter_stride_ * 2, 64);
    d_mlp_out_   = l0_.alloc_device((size_t)M * H * 2, 64);
    if (cfg_.per_layer_input) {
        const size_t row = (size_t)M * cfg_.per_layer_input * sizeof(uint16_t);
        d_ple_projected_ = l0_.alloc_device(row * cfg_.num_layers, 64);
        d_ple_inputs_ = l0_.alloc_device(row * cfg_.num_layers, 64);
        d_ple_gate_ = l0_.alloc_device(row, 64);
    }
    if (cfg_.enable_moe) {
        d_moe_in_    = l0_.alloc_device((size_t)M * H * 2, 64);
        d_router_in_ = l0_.alloc_device((size_t)M * H * 2, 64);
        d_router_logits_ = l0_.alloc_device((size_t)M * cfg_.num_experts * sizeof(float), 64);
        d_topk_ids_  = l0_.alloc_device((size_t)M * cfg_.top_k * sizeof(int), 64);
        d_topk_w_    = l0_.alloc_device((size_t)M * cfg_.top_k * sizeof(float), 64);
        d_exp_gu_    = l0_.alloc_device((size_t)M * cfg_.top_k * 2 * moe_inter_stride_ * 2, 64);
        d_exp_act_   = l0_.alloc_device((size_t)M * cfg_.top_k * moe_inter_stride_ * 2, 64);
        d_exp_down_  = l0_.alloc_device((size_t)M * cfg_.top_k * H * 2, 64);
        d_moe_out_   = l0_.alloc_device((size_t)M * H * 2, 64);
    }

    num_lm_wg_     = (cfg_.vocab_size + 7) / 8;
    num_lm_wg_xmx_ = (cfg_.vocab_size + 1023) / 1024;
    d_wg_max_val_ = l0_.alloc_device((size_t)decode_rows_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)decode_rows_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)decode_rows_ * sizeof(int), 64);
    d_logits_     = l0_.alloc_device((size_t)decode_rows_ * cfg_.vocab_size * sizeof(float), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)decode_rows_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)decode_rows_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)decode_rows_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)decode_rows_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device((size_t)decode_rows_ * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_          = l0_.alloc_device((size_t)decode_rows_ * 2 * sizeof(float), 64);

    // XMX prefill (W4A8 dense + bucketed W4A16 Digit-DPAS MoE) static scratch arena
    // Activation INT8 rows: prefill writes [M, K] and the M <= 8 digit split writes [2M, K], for every K a
    // dense projection reads (H, I, and Hq * head_dim_full = 8192 for the full-attention o_proj).
    const size_t max_k_act = (size_t)std::max({8192, H, mlp_inter_stride_});
    d_xi8_        = l0_.alloc_device((size_t)M * max_k_act, 64);
    d_sx_         = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);
    if (cfg_.enable_moe) {
        int P_max = M * cfg_.top_k;
        int B_moe = cfg_.num_experts + 1;
        int max_tiles = P_max / 16 + B_moe;
        d_moe_counts_ = l0_.alloc_device((size_t)B_moe * sizeof(int), 64);
        d_moe_perm_   = l0_.alloc_device((size_t)P_max * sizeof(int), 64);
        d_moe_tiles_  = l0_.alloc_device((size_t)max_tiles * 3 * sizeof(int), 64);
        d_moe_ntiles_ = l0_.alloc_device(64 * sizeof(int), 64);
        d_moe_xi8_in_ = l0_.alloc_device((size_t)2 * M * H, 64);
        d_moe_sx_in_  = l0_.alloc_device((size_t)M * sizeof(float), 64);
        d_moe_xi8_    = l0_.alloc_device((size_t)2 * P_max * std::max(H, moe_inter_stride_), 64);
        d_moe_sx_     = l0_.alloc_device((size_t)P_max * sizeof(float), 64);
        l0_.memset_zero(d_exp_gu_, (size_t)M * cfg_.top_k * 2 * moe_inter_stride_ * 2);
    }
    if (is_exl3_) {
        const size_t max_part_n = (size_t)std::max({8192, mlp_inter_stride_, H});
        const size_t rows_a = std::max((size_t)M, (size_t)32u);
        d_exl3_a_f16_     = l0_.alloc_device(rows_a * max_k_act * sizeof(uint16_t), 64);
        d_exl3_sx_        = l0_.alloc_device((max_k_act / 128u) * (size_t)M * sizeof(float), 64);
        d_exl3_xhat_      = l0_.alloc_device((size_t)M * sizeof(float), 64);
        d_exl3_part_out_  = l0_.alloc_device(rows_a * max_part_n * sizeof(uint16_t), 64);
        if (exl3_dp_enabled_) {
            d_exl3_strip_ = l0_.alloc_device(exl3_dp_scratch_bytes(), 64);
            exl3_dp_scratch_ = Exl3DpScratch{d_exl3_strip_, d_exl3_a_f16_, d_xi8_, d_exl3_sx_, d_exl3_xhat_};
        }
        d_exl3_zero_id_   = l0_.alloc_device(16u * sizeof(int), 64);
        d_exl3_grp_table_ = l0_.alloc_device(17u * 4u * sizeof(int), 64);
        l0_.memset_zero(d_exl3_zero_id_, 16u * sizeof(int));
        std::vector<int> h_grp(17u * 4u, 0);
        for (int m = 1; m <= 16; ++m) {
            const uint32_t mask = (m == 16) ? 0xFFFFu : ((1u << m) - 1u);
            h_grp[(size_t)m * 4u + 0u] = 0;                 // expert e = 0
            h_grp[(size_t)m * 4u + 1u] = (int)mask;         // token mask for rows 0..m-1
            h_grp[(size_t)m * 4u + 2u] = 0;                 // slot_lo = 0 -> pv = t
            h_grp[(size_t)m * 4u + 3u] = 0;                 // slot_hi = 0 -> pv = t
        }
        l0_.h2d(d_exl3_grp_table_, h_grp.data(), h_grp.size() * sizeof(int));
        l0_.sync();
        if (cfg_.enable_moe) {
            const size_t P_max = (size_t)M * (size_t)cfg_.top_k;
            const size_t max_k_moe = (size_t)std::max(H, moe_inter_stride_);
            d_exl3_moe_a_f16_ = l0_.alloc_device(2u * P_max * max_k_moe * sizeof(uint16_t), 64);
            d_exl3_moe_sx_    = l0_.alloc_device((max_k_moe / 128u) * P_max * sizeof(float), 64);
            d_exl3_moe_xhat_  = l0_.alloc_device(P_max * sizeof(float), 64);
            d_exl3_moe_g_     = l0_.alloc_device(P_max * (size_t)moe_inter_stride_ * sizeof(uint16_t), 64);
            d_exl3_moe_u_     = l0_.alloc_device(P_max * (size_t)moe_inter_stride_ * sizeof(uint16_t), 64);
            exl3_moe_grp_stride_ = (max_decode_batch_ * cfg_.top_k <= 64) ? 64 : 128;
            d_exl3_moe_grp_   = l0_.alloc_device(3u * (size_t)exl3_moe_grp_stride_ * sizeof(int), 64);
        }
        if (embed_tokens_ == nullptr) {
            h_graph_embed_   = static_cast<uint16_t*>(l0_.alloc_host((size_t)decode_rows_ * H * sizeof(uint16_t), 64));
            h_prefill_embed_ = static_cast<uint16_t*>(l0_.alloc_host(8u * (size_t)M * H * sizeof(uint16_t), 64));
        }
    }
    if (xefitq_) {
        xefitq_->scratch.alloc(l0_, (size_t)M, max_k_act);
    }

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host((size_t)M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host((size_t)M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)M * sizeof(int), 64));
    const size_t graph_io_bytes = std::max<size_t>(64, (size_t)decode_rows_ * sizeof(int));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(graph_io_bytes, 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(graph_io_bytes, 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(graph_io_bytes, 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)decode_rows_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)decode_rows_ * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host((size_t)decode_rows_ * 2 * sizeof(float), 64));
}

void Gemma4Engine::launch_full_attn_decode(const Gemma4LayerWeights& lw, void* q, void* positions, void* out,
                                           int M, int Hq, int ns_full) {
    ze_kernel_handle_t ka = (lw.head_dim == 512) ? k_attn_d512_ : k_attn_d256_;
    const bool slm_ka = g4_is_slm_attn(l0_, ka);
    const bool prefer_slm_d512 = (lw.head_dim == 512 && lw.num_kv_heads == 1 && slm_ka &&
                                  !gemma4_env_switch("XE_G4_FORCE_XMX_DEC", false));
    const bool use_xmx_full_dec = !prefer_slm_d512 && (
        gemma4_use_xmx_decode_full(cfg_, attn_dec_xmx_, M, max_decode_batch_, lw.head_dim, lw.is_sliding,
                                   lw.ring_cap, lw.k_eq_v, lw.v_cache != nullptr) ||
        ((is_exl3_ || xefitq_ != nullptr) && attn_dec_xmx_ && !cfg_.enable_moe && M >= 1 && M <= max_decode_batch_ &&
         lw.head_dim == 512 && !lw.is_sliding && lw.ring_cap == 0 && lw.v_cache != nullptr));
    if (use_xmx_full_dec) {
        // One grid per position bucket (graph replay): enough blocks for the bucket's last position; blocks past
        // a row's position leave an empty partial that stage 2 skips.
        const int bucket_last = ns_full <= 1 ? 127 : ns_full <= 8 ? 2047 : ns_full <= 16 ? 8191 :
                                ns_full <= 32 ? 32767 : ns_full <= 64 ? 65535 : max_seq_ - 1;
        const int splits = std::min(bucket_last, max_seq_ - 1) / dec_split_len_ + 1;
        const int gqa = Hq / lw.num_kv_heads;
        l0_.launch(k_attn_dec_xmx_d512_, (uint32_t)splits, (uint32_t)lw.num_kv_heads, (uint32_t)((gqa + 3) / 4),
                   256, 1, 1, q, lw.k_cache, lw.v_cache, positions, d_mid_o_, d_mid_ml_,
                   M, Hq, lw.num_kv_heads, splits, dec_split_len_, 1.0f);
        l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                   d_mid_o_, d_mid_ml_, out, Hq, lw.head_dim, splits);
        return;
    }
    const int gqa = Hq / lw.num_kv_heads;
    const uint32_t attn_lx = slm_ka ? (uint32_t)(std::max(8, gqa) * 16) : (uint32_t)(gqa * 16);
    const int ns_eff = (slm_ka && lw.num_kv_heads == 1 && ns_full > 1 &&
                        !gemma4_env_switch("XE_G4_SLM_EXACT_SPLITS", false))
                           ? std::min(max_splits_, ns_full * 4)
                           : ns_full;
    l0_.launch(ka, (uint32_t)ns_eff, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
               q, lw.k_cache, lw.v_cache, positions, d_mid_o_, d_mid_ml_, out,
               Hq, lw.num_kv_heads, lw.head_dim, ns_eff, 0, lw.ring_cap, 1.0f);
    if (ns_eff > 1) {
        l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                   d_mid_o_, d_mid_ml_, out, Hq, lw.head_dim, ns_eff);
    }
}

void Gemma4Engine::launch_ple_project(void* in, void* w, void* out, int M, int K, int N, float scale) {
    // XMX for prefill, and for E4B decode / verify too (rows are independent, so M = 1 and verify rows match).
    if (gemma4_use_xmx_ple(cfg_, attn_pre_xmx_, attn_dec_xmx_, M, max_decode_batch_, K, N)) {
        l0_.launch(k_ple_project_xmx_, (uint32_t)((N + 127) / 128), (uint32_t)((M + 15) / 16), 1, 64, 1, 1,
                   in, w, out, M, N, K, scale);
        return;
    }
    l0_.launch(k_ple_project_, (uint32_t)((N + 7) / 8), (uint32_t)M, 1, 128, 1, 1, in, w, out, K, N, scale);
}

void Gemma4Engine::launch_dpas_preq(const PackedLinear& lin, void* out, int M) {
    const int M2 = 2 * M, dump2 = 2;
    if (M2 > 16) {
        // M = 9..16 (M2 = 18..32): single-pass 256-GRF M32 digit-split kernel (exact int32 accum, dump_i32=2).
        const uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(k_dpas_m32_sk4_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        return;
    }
    const bool sk8 = use_sk8_wgn1_ && gemma4_use_sk8_wgn1(lin.N, lin.K);
    const bool m8 = (M2 <= 8);
    ze_kernel_handle_t k = sk8 ? (m8 ? k_dpas_m8_sk8_128_ : k_dpas_m16_sk8_128_)
                               : (m8 ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_);
    const uint32_t gx = sk8 ? (uint32_t)((lin.N + 15) / 16) : (uint32_t)((lin.N + 31) / 32);
    l0_.launch(k, gx, 1, 1, 128, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
}

void Gemma4Engine::fill_host_embed_rows(const int* tok_ids, int M, uint16_t* dst_bf16) const {
    const int H = cfg_.hidden_size;
    const float emb_scale = round_f32_to_bf16_f32(std::sqrt((float)H));
    for (int m = 0; m < M; ++m) {
        const uint16_t* src = h_embed_tokens_.data() + (size_t)tok_ids[m] * (size_t)H;
        uint16_t* dst = dst_bf16 + (size_t)m * (size_t)H;
        for (int h = 0; h < H; ++h) {
            dst[h] = exl3_f32_to_bf16_rtne(exl3_bf16_to_f32(src[h]) * emb_scale);
        }
    }
}

void Gemma4Engine::launch_exl3_linear(const PackedLinear& lin, void* x, void* out, int M, bool m_inv) {
    if (!exl3_loaded_ || !lin.is_exl3 || lin.exl3_parts.empty()) {
        throw std::runtime_error("Fail-closed: launch_exl3_linear called without loaded EXL3 kernels/weights");
    }
    const bool use_dec = (M <= 16 || m_inv);
    if (use_dec && M > 16) {
        for (int r0 = 0; r0 < M; r0 += 16) {
            const int rm = std::min(16, M - r0);
            launch_exl3_linear(lin,
                               static_cast<uint16_t*>(x) + (size_t)r0 * (size_t)lin.K,
                               static_cast<uint16_t*>(out) + (size_t)r0 * (size_t)lin.N,
                               rm, true);
        }
        return;
    }
    const bool multi_part = (lin.exl3_parts.size() > 1);
    const int apply_h128 = 1;

    if (use_dec) {
        void* null_perm = nullptr;
        void* grp_ptr = (M == 1) ? nullptr : static_cast<void*>(static_cast<int*>(d_exl3_grp_table_) + M * 4);
        const int E_one = 1;
        const int topk_one = 1;
        const int gs_val = (M == 1) ? 0 : 1;
        const int is_m16 = (M > 8) ? 1 : 0;

        for (size_t pi = 0; pi < lin.exl3_parts.size(); ) {
            const auto& p0 = lin.exl3_parts[pi];
            const int slot0 = exl3_bits2_index(p0.bits2);
            if (slot0 < 0) {
                throw std::runtime_error("Fail-closed: launch_exl3_linear invalid bits2=" + std::to_string(p0.bits2));
            }
            const int moe_slot0 = exl3_moe_bits2_index(p0.bits2);

            // Fuse two equal-shape consecutive parts (e.g. gate+up, sliding k+v) into 1 dual input H128 +
            // 1 dual 2D-prefetched gy=2 decode launch (bit-exact M-invariant, zero extra VRAM).
            if (moe_slot0 >= 0 && pi + 1 < lin.exl3_parts.size()) {
                const auto& p1 = lin.exl3_parts[pi + 1];
                if (p1.bits2 == p0.bits2 && p1.K == p0.K && p1.N == p0.N) {
                    void* a0 = d_exl3_a_f16_;
                    void* a1 = static_cast<uint16_t*>(d_exl3_a_f16_) + (size_t)M * (size_t)p0.K;
                    l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(p0.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                               x, p0.suh, p1.suh, d_exl3_zero_id_, null_perm, a0, a1, M, p0.K, E_one, topk_one);
                    void* dst0 = (M == 1)
                                     ? static_cast<void*>(static_cast<uint16_t*>(out) + p0.col_offset)
                                     : d_exl3_part_out_;
                    void* dst1 = (M == 1)
                                     ? static_cast<void*>(static_cast<uint16_t*>(out) + p1.col_offset)
                                     : static_cast<void*>(static_cast<uint16_t*>(d_exl3_part_out_) + (size_t)M * (size_t)p0.N);
                    l0_.launch(k_exl3_moe_dec_[(size_t)moe_slot0],
                               (uint32_t)((p0.N + 127) / 128), 2u, 1u, 512u, 1u, 1u,
                               a0, p0.w_pack, p0.svh, dst0,
                               a1, p1.w_pack, p1.svh, dst1,
                               d_exl3_zero_id_, grp_ptr, M, p0.N, p0.K, E_one, topk_one, gs_val, is_m16, apply_h128);
                    if (M > 1) {
                        l0_.d2d_2d(out, (size_t)lin.N * 2u, (size_t)p0.col_offset * 2u,
                                   dst0, (size_t)p0.N * 2u, (size_t)p0.N * 2u, (size_t)M);
                        l0_.d2d_2d(out, (size_t)lin.N * 2u, (size_t)p1.col_offset * 2u,
                                   dst1, (size_t)p1.N * 2u, (size_t)p1.N * 2u, (size_t)M);
                    }
                    pi += 2;
                    continue;
                }
            }

            void* dst = out;
            bool need_d2d = false;
            if (multi_part) {
                if (M == 1) {
                    dst = static_cast<uint16_t*>(out) + p0.col_offset;
                } else {
                    dst = d_exl3_part_out_;
                    need_d2d = true;
                }
            }
            l0_.launch(k_exl3_in_f16_, (uint32_t)(p0.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                       x, p0.suh, d_exl3_a_f16_, M, p0.K);
            // A narrow part takes the Split-K decode (more work-groups than the one-per-128-columns kernels below).
            const bool sk_split = exl3_sk_.enabled && exl3_dec_sk_split(p0.N, p0.K, exl3_sk_.target_wgs) > 1;
            if (moe_slot0 >= 0 && !sk_split) {
                // Single-projection 2D-prefetched decode path (E=1) for b4..b12.
                l0_.launch(k_exl3_moe_dec_[(size_t)moe_slot0],
                           (uint32_t)((p0.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                           d_exl3_a_f16_, p0.w_pack, p0.svh, dst,
                           d_exl3_a_f16_, p0.w_pack, p0.svh, dst,
                           d_exl3_zero_id_, grp_ptr, M, p0.N, p0.K, E_one, topk_one, gs_val, is_m16, apply_h128);
            } else {
                exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot0], p0.bits2, d_exl3_a_f16_, p0.w_pack,
                                      p0.svh, dst, M, p0.N, p0.K, apply_h128);
            }
            if (need_d2d) {
                l0_.d2d_2d(out, (size_t)lin.N * 2u, (size_t)p0.col_offset * 2u,
                           d_exl3_part_out_, (size_t)p0.N * 2u, (size_t)p0.N * 2u, (size_t)M);
            }
            pi += 1;
        }
        return;
    }

    for (const auto& part : lin.exl3_parts) {
        const int slot = exl3_bits2_index(part.bits2);
        if (slot < 0) {
            throw std::runtime_error("Fail-closed: launch_exl3_linear invalid bits2=" + std::to_string(part.bits2));
        }
        // L2-strip dequant-once prefill: decode each N-strip once into L2 scratch and write BF16 straight into
        // the fused output row (ldc = lin.N, col_off = part.col_offset), eliminating part d2d_2d staging copies.
        if (exl3_dp_enabled_) {
            const Exl3DpPath dp = exl3_dp_choose(exl3_prefill_dtype_, kGemma4Exl3DpAutoInt8,
                                                 part.bits2, M, part.N, part.K);
            if (dp != Exl3DpPath::Legacy) {
                Exl3DpPart dpp;
                dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = apply_h128;
                exl3_dp_launch_part(l0_, exl3_dp_, exl3_dp_scratch_, dp, dpp);
                continue;
            }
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
        if (gemma4_exl3_dense_prefill_uses_int8(exl3_prefill_dtype_, part.bits2)) {
            l0_.launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                       x, part.suh, d_xi8_, d_exl3_sx_, d_exl3_xhat_, M, part.K);
            l0_.launch(k_exl3_dense_pre_i8_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_xi8_, d_exl3_sx_, d_exl3_xhat_, part.w_pack, part.svh, dst,
                       M, part.N, part.K, apply_h128);
        } else {
            l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                       x, part.suh, d_exl3_a_f16_, M, part.K);
            l0_.launch(k_exl3_dense_pre_f16_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        }
        if (need_d2d) {
            l0_.d2d_2d(out, (size_t)lin.N * 2u, (size_t)part.col_offset * 2u,
                       d_exl3_part_out_, (size_t)part.N * 2u, (size_t)part.N * 2u, (size_t)M);
        }
    }
}

void Gemma4Engine::launch_exl3_lm_head(void* h_norm, void* logits_out, int M) {
    if (!exl3_loaded_ || !lm_head_exl3_.is_exl3 || lm_head_exl3_.exl3_parts.size() != 1) {
        throw std::runtime_error("Fail-closed: launch_exl3_lm_head without loaded EXL3 lm_head");
    }
    const Q4Exl3Part& part = lm_head_exl3_.exl3_parts[0];
    const int slot = exl3_bits2_index(part.bits2);
    if (slot < 0 || k_exl3_lmhead_dec_[(size_t)slot] == nullptr) {
        throw std::runtime_error("Fail-closed: EXL3 lm_head bits2=" + std::to_string(part.bits2) + " has no FP32 kernel");
    }
    const int apply_h128 = 1;
    for (int r0 = 0; r0 < M; r0 += 16) {
        const int rm = std::min(16, M - r0);
        void* xr = static_cast<uint16_t*>(h_norm) + (size_t)r0 * (size_t)part.K;
        void* yr = static_cast<float*>(logits_out) + (size_t)r0 * (size_t)part.N;
        l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)rm, 1u, 16u, 1u, 1u,
                   xr, part.suh, d_exl3_a_f16_, rm, part.K);
        l0_.launch(k_exl3_lmhead_dec_[(size_t)slot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                   d_exl3_a_f16_, part.w_pack, part.svh, yr, rm, part.N, part.K, apply_h128);
    }
}

void Gemma4Engine::launch_exl3_moe(const Gemma4LayerWeights& lw, int M, bool force_prefill) {
    const auto& eg = lw.exp_gate_up;
    const auto& eu = lw.exp_exl3_up;
    const auto& ed = lw.exp_down;
    const int E = eg.E;
    const int I = moe_inter_stride_;
    const int P = M * cfg_.top_k;
    const int sg_slot = exl3_moe_bits2_index(eg.exl3_bits2);
    const int su_slot = exl3_moe_bits2_index(eu.exl3_bits2);
    const int sd_slot = exl3_moe_bits2_index(ed.exl3_bits2);
    if (sg_slot < 0 || su_slot < 0 || sd_slot < 0) {
        throw std::runtime_error("Fail-closed: launch_exl3_moe unsupported bits2");
    }
    const int apply_h128 = 1;
    void* null_perm = nullptr;
    void* null_grp  = nullptr;

    if (M <= max_decode_batch_ && !force_prefill) {
        // Grouped verify (M >= 2): compact P routed pairs into unique experts with qwen4_moe_group_m8 so
        // each work-group reads its expert's EXL3 weights once for all verify rows hitting it (bit-exact M-invariant).
        void* grp = null_grp;
        int gs = 0;
        uint32_t gz = (uint32_t)P;
        if (M >= 2 && k_moe_group_m8_ && d_exl3_moe_grp_ && P <= exl3_moe_grp_stride_ &&
            E <= 512 && cfg_.top_k <= 16) {
            gs = exl3_moe_grp_stride_;
            l0_.launch(k_moe_group_m8_, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u,
                       d_topk_ids_, d_exl3_moe_grp_, P, E, cfg_.top_k);
            grp = d_exl3_moe_grp_;
            gz = (uint32_t)std::min(P, gs);
        }
        void* a_gate = d_exl3_moe_a_f16_;
        void* a_up   = static_cast<uint16_t*>(d_exl3_moe_a_f16_) + (size_t)P * (size_t)eg.K;
        if (sg_slot == su_slot && eg.K == eu.K && eg.N == eu.N) {
            l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(eg.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       d_moe_in_, eg.suh, eu.suh, d_topk_ids_, null_perm, a_gate, a_up, P, eg.K, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_dec_[(size_t)sg_slot], (uint32_t)((eg.N + 127) / 128), 2u, gz, 512u, 1u, 1u,
                       a_gate, eg.q_pack, eg.svh, d_exl3_moe_g_,
                       a_up,   eu.q_pack, eu.svh, d_exl3_moe_u_,
                       d_topk_ids_, grp, P, eg.N, eg.K, E, cfg_.top_k, gs, 0, apply_h128);
        } else {
            l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(eg.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       d_moe_in_, eg.suh, d_topk_ids_, null_perm, a_gate, P, eg.K, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_dec_[(size_t)sg_slot], (uint32_t)((eg.N + 127) / 128), 1u, gz, 512u, 1u, 1u,
                       a_gate, eg.q_pack, eg.svh, d_exl3_moe_g_,
                       a_gate, eg.q_pack, eg.svh, d_exl3_moe_g_,
                       d_topk_ids_, grp, P, eg.N, eg.K, E, cfg_.top_k, gs, 0, apply_h128);
            l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(eu.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       d_moe_in_, eu.suh, d_topk_ids_, null_perm, a_up, P, eu.K, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_dec_[(size_t)su_slot], (uint32_t)((eu.N + 127) / 128), 1u, gz, 512u, 1u, 1u,
                       a_up, eu.q_pack, eu.svh, d_exl3_moe_u_,
                       a_up, eu.q_pack, eu.svh, d_exl3_moe_u_,
                       d_topk_ids_, grp, P, eu.N, eu.K, E, cfg_.top_k, gs, 0, apply_h128);
        }
        if (k_gelu_mul_split_) {
            const int gx_gelu = (I & 7) == 0 ? ((I >> 3) + 255) / 256 : (I + 255) / 256;
            l0_.launch(k_gelu_mul_split_, (uint32_t)gx_gelu, (uint32_t)P, 1u, 256u, 1u, 1u,
                       d_exl3_moe_g_, d_exl3_moe_u_, d_exp_act_, I);
        } else {
            l0_.d2d_2d(d_exp_gu_, (size_t)2 * (size_t)I * 2u, 0u,
                       d_exl3_moe_g_, (size_t)I * 2u, (size_t)I * 2u, (size_t)P);
            l0_.d2d_2d(d_exp_gu_, (size_t)2 * (size_t)I * 2u, (size_t)I * 2u,
                       d_exl3_moe_u_, (size_t)I * 2u, (size_t)I * 2u, (size_t)P);
            l0_.launch(k_gelu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u,
                       d_exp_gu_, d_exp_act_, I);
        }
        const int in_div_1 = 1;
        l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   d_exp_act_, ed.suh, d_topk_ids_, null_perm, a_gate, P, ed.K, E, in_div_1);
        // Grouped down_proj uses cfg_.top_k to index pv = t * top_k + sl into both a_gate and d_exp_down_.
        const int dec_div = (grp != nullptr) ? cfg_.top_k : in_div_1;
        l0_.launch(k_exl3_moe_dec_[(size_t)sd_slot], (uint32_t)((ed.N + 127) / 128), 1u, gz, 512u, 1u, 1u,
                   a_gate, ed.q_pack, ed.svh, d_exp_down_,
                   a_gate, ed.q_pack, ed.svh, d_exp_down_,
                   d_topk_ids_, grp, P, ed.N, ed.K, E, dec_div, gs, 0, apply_h128);
        return;
    }

    // Grouped MoE prefill (M > max_decode_batch_ || force_prefill)
    const bool g_i8 = exl3_prefill_uses_int8(exl3_prefill_dtype_, eg.exl3_bits2, /*is_routed_moe=*/true, false);
    const bool u_i8 = exl3_prefill_uses_int8(exl3_prefill_dtype_, eu.exl3_bits2, /*is_routed_moe=*/true, false);
    const bool d_i8 = exl3_prefill_uses_int8(exl3_prefill_dtype_, ed.exl3_bits2, /*is_routed_moe=*/true, false);
    const bool use_t32 = (!g_i8 && !u_i8 && !d_i8 && P <= 8 * E);
    const int tile_sz = use_t32 ? 32 : 128;
    const int B = E + 1;
    const int max_tiles = std::min(P, P / tile_sz + std::min(B, P));
    l0_.launch(k_moe_bzero_, (uint32_t)((B + 15) / 16), 1u, 1u, 16u, 1u, 1u, d_moe_counts_, B);
    l0_.launch(k_moe_bcount_, (uint32_t)((P + 15) / 16), 1u, 1u, 16u, 1u, 1u, d_topk_ids_, d_moe_counts_, E, P);
    l0_.launch(k_moe_bscan_, 1u, 1u, 1u, 256u, 1u, 1u, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, B, tile_sz);
    l0_.launch(k_moe_bscatter_, (uint32_t)((P + 15) / 16), 1u, 1u, 16u, 1u, 1u,
               d_topk_ids_, d_moe_counts_, d_moe_perm_, E, P);

    auto& pre_f16_tbl = use_t32 ? k_exl3_moe_pre32_f16_ : k_exl3_moe_pre_f16_;
    void* a_gate = d_exl3_moe_a_f16_;
    void* a_up   = static_cast<uint16_t*>(d_exl3_moe_a_f16_) + (size_t)P * (size_t)eg.K;
    if (!g_i8 && !u_i8 && eg.K == eu.K) {
        l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(eg.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   d_moe_in_, eg.suh, eu.suh, d_topk_ids_, d_moe_perm_, a_gate, a_up, P, eg.K, E, cfg_.top_k);
        l0_.launch(pre_f16_tbl[(size_t)sg_slot], (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   a_gate, eg.q_pack, eg.svh, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_,
                   d_exl3_moe_g_, P, eg.N, eg.K, E, apply_h128);
        l0_.launch(pre_f16_tbl[(size_t)su_slot], (uint32_t)(max_tiles * ((eu.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   a_up, eu.q_pack, eu.svh, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_,
                   d_exl3_moe_u_, P, eu.N, eu.K, E, apply_h128);
    } else {
        if (g_i8) {
            l0_.launch(k_exl3_moe_in_i8_, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                       d_moe_in_, eg.suh, d_topk_ids_, d_moe_perm_, d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_,
                       P, eg.K, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_pre_i8_[(size_t)sg_slot], (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                       d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_, eg.q_pack, eg.svh, d_moe_perm_,
                       d_moe_tiles_, d_moe_ntiles_, d_exl3_moe_g_, P, eg.N, eg.K, E, apply_h128);
        } else {
            l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(eg.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       d_moe_in_, eg.suh, d_topk_ids_, d_moe_perm_, a_gate, P, eg.K, E, cfg_.top_k);
            l0_.launch(pre_f16_tbl[(size_t)sg_slot], (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                       a_gate, eg.q_pack, eg.svh, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_,
                       d_exl3_moe_g_, P, eg.N, eg.K, E, apply_h128);
        }
        if (u_i8) {
            l0_.launch(k_exl3_moe_in_i8_, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                       d_moe_in_, eu.suh, d_topk_ids_, d_moe_perm_, d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_,
                       P, eu.K, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_pre_i8_[(size_t)su_slot], (uint32_t)(max_tiles * ((eu.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                       d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_, eu.q_pack, eu.svh, d_moe_perm_,
                       d_moe_tiles_, d_moe_ntiles_, d_exl3_moe_u_, P, eu.N, eu.K, E, apply_h128);
        } else {
            l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(eu.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       d_moe_in_, eu.suh, d_topk_ids_, d_moe_perm_, a_up, P, eu.K, E, cfg_.top_k);
            l0_.launch(pre_f16_tbl[(size_t)su_slot], (uint32_t)(max_tiles * ((eu.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                       a_up, eu.q_pack, eu.svh, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_,
                       d_exl3_moe_u_, P, eu.N, eu.K, E, apply_h128);
        }
    }
    if (k_gelu_mul_split_) {
        const int gx_gelu = (I & 7) == 0 ? ((I >> 3) + 255) / 256 : (I + 255) / 256;
        l0_.launch(k_gelu_mul_split_, (uint32_t)gx_gelu, (uint32_t)P, 1u, 256u, 1u, 1u,
                   d_exl3_moe_g_, d_exl3_moe_u_, d_exp_act_, I);
    } else {
        l0_.d2d_2d(d_exp_gu_, (size_t)2 * (size_t)I * 2u, 0u,
                   d_exl3_moe_g_, (size_t)I * 2u, (size_t)I * 2u, (size_t)P);
        l0_.d2d_2d(d_exp_gu_, (size_t)2 * (size_t)I * 2u, (size_t)I * 2u,
                   d_exl3_moe_u_, (size_t)I * 2u, (size_t)I * 2u, (size_t)P);
        l0_.launch(k_gelu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u,
                   d_exp_gu_, d_exp_act_, I);
    }

    const int in_div_1 = 1;
    if (d_i8) {
        l0_.launch(k_exl3_moe_in_i8_, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                   d_exp_act_, ed.suh, d_topk_ids_, d_moe_perm_, d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_,
                   P, ed.K, E, in_div_1);
        l0_.launch(k_exl3_moe_pre_i8_[(size_t)sd_slot], (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   d_moe_xi8_, d_exl3_moe_sx_, d_exl3_moe_xhat_, ed.q_pack, ed.svh, d_moe_perm_,
                   d_moe_tiles_, d_moe_ntiles_, d_exp_down_, P, ed.N, ed.K, E, apply_h128);
    } else {
        l0_.launch(k_exl3_moe_in_f16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   d_exp_act_, ed.suh, d_topk_ids_, d_moe_perm_, a_gate, P, ed.K, E, in_div_1);
        l0_.launch(pre_f16_tbl[(size_t)sd_slot], (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   a_gate, ed.q_pack, ed.svh, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_,
                   d_exp_down_, P, ed.N, ed.K, E, apply_h128);
    }
}

void Gemma4Engine::launch_dense_linear(const PackedLinear& lin, void* x, void* out, int M, bool force_w4a8, bool m_inv) {
    if (lin.is_exl3) {
        launch_exl3_linear(lin, x, out, M, m_inv);
        return;
    }
    void* signs = signs_by_k_.at(lin.K);
    if (!cfg_.enable_moe && dec_w4a8_ && M <= max_decode_slots_ && !force_w4a8) {
        // Dense Gemma-4 decode / verify / multi-slot (12B, 31B & E4B): 16-bit balanced digit activations +
        // W4A16 DPAS for every M <= 16 (M<=8: 128-GRF M8/M16; M=9..16: 256-GRF M32 exact int32 accum).
        ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
        l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        launch_dpas_preq(lin, out, M);
        return;
    }
    if ((M == 1 || (m_inv && M <= max_decode_batch_)) && !force_w4a8) {
        // hf_decode_fused_m<M>: every row runs the M=1 FMA chain and reduction (bit-identical per row).
        ze_kernel_handle_t k = (lin.had_block == 64) ? k_dec64_[M] : k_dec128_[M];
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(k, gx, 1, 1, 128, 1, 1,
                   x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        return;
    }
    if (M <= 8 && !force_w4a8) {
        ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
        l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        launch_dpas_preq(lin, out, M);
        return;
    }
    // W4A8 XMX DPAS prefill path (DNR-052: 1.6x-1.7x faster than Digit-DPAS on dense!)
    ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);

    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)       { k_dpas = k_dpas_m16_sk4_;  sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)  { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)  { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8; }
    else               { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }

    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

// =========================================================================
// GPU LRU routed-expert cache (--moe-cache-slots)
// =========================================================================
void Gemma4Engine::init_moe_cache() {
    if (!moe_opt_.enabled) return;
    constexpr uint64_t GiB = 1ULL << 30;
    const int E = cfg_.num_experts;
    const int H = cfg_.hidden_size;
    const int I = cfg_.moe_intermediate_size;
    const int L = cfg_.num_layers;
    if (!moe_owned_store_) throw std::runtime_error("Fail-closed: Gemma-4 MoE cache lost its checkpoint store");
    const SafetensorsStore& st = *moe_owned_store_;

    const uint64_t eg_q = (uint64_t)(H / 8) * (2 * I) * 4;
    const uint64_t eg_u = (uint64_t)(H / 64) * (2 * I) * 2;
    const uint64_t eg_d = (uint64_t)(2 * I) * 4;
    const uint64_t ed_q = (uint64_t)(I / 8) * H * 4;
    const uint64_t ed_u = (uint64_t)(I / 64) * H * 2;
    const uint64_t ed_d = (uint64_t)H * 4;
    const uint64_t bytes_per_expert_all_layers = (uint64_t)L * ((eg_q + eg_u + eg_d) + (ed_q + ed_u + ed_d));
    const uint64_t pinned_store_bytes = bytes_per_expert_all_layers * (uint64_t)E;

    const uint64_t total = l0_.total_vram_bytes_;
    const uint64_t used = l0_.alloc_device_bytes_;
    const uint64_t margin = vram_reserve_bytes() + moe_opt_.reserve_bytes + (64ULL << 20);
    const uint64_t free_bytes = (total > used + margin) ? (total - used - margin) : 0;
    const bool full_fits = free_bytes >= pinned_store_bytes;
    const int K = gemma4_moe_cache_slots(moe_opt_.slots, E, num_slots_, free_bytes, bytes_per_expert_all_layers);

    if (K >= E) {
        if (!full_fits) {
            throw std::runtime_error("Fail-closed: --moe-cache-slots " + std::to_string(K) + " keeps all " + std::to_string(E) +
                                     " experts resident but they need " + std::to_string(pinned_store_bytes / (double)GiB).substr(0, 5) +
                                     " GiB and only " + std::to_string(free_bytes / (double)GiB).substr(0, 5) + " GiB is free");
        }
        StagingBuf stage(l0_, 48ULL * 1024 * 1024);
        for (int l = 0; l < L; ++l) {
            if (l > 0) st.drop_pages();
            const std::string lp = moe_pfx_ + ".layers." + std::to_string(l);
            layers_[l].exp_gate_up = load_moe_experts(l0_, st, stage, lp, E, H, I, true, 128);
            layers_[l].exp_down    = load_moe_experts(l0_, st, stage, lp, E, I, H, false, 64);
        }
        l0_.sync();
        moe_owned_store_.reset();
        moe_slots_ = 0;
        use_graph_replay_ = true;
        std::fprintf(stderr, "[moe-cache] all %d experts fit (%.2f GiB of %.2f GiB free): stock resident path, graph replay on\n",
                     E, pinned_store_bytes / (double)GiB, free_bytes / (double)GiB);
        return;
    }

    if (K < 16) {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "Fail-closed: --moe-cache-slots %s gives K=%d slots per layer; Gemma-4 needs K >= 16 so decode can micro-batch "
            "at least one token per wave. Free VRAM after weights, KV and arena is %.2f GiB; one slot across %d layers costs %.1f MiB. "
            "Free more VRAM: a smaller --max-seq, --kv-dtype int8-shared, or a larger --vram-cap/device.",
            moe_opt_.slots == 0 ? "auto" : std::to_string(moe_opt_.slots).c_str(), K, free_bytes / (double)GiB, L,
            bytes_per_expert_all_layers / 1048576.0);
        throw std::runtime_error(buf);
    }
    const uint64_t mem_avail = mem_available_bytes();
    if (mem_avail < pinned_store_bytes + 4 * GiB) {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
            "Fail-closed: --moe-cache-slots needs the routed experts mirrored in pinned host RAM (%.2f GiB) plus 4 GiB headroom, "
            "but MemAvailable is %.2f GiB. Free host RAM or use a card with more VRAM.",
            pinned_store_bytes / (double)GiB, mem_avail / (double)GiB);
        throw std::runtime_error(buf);
    }

    moe_caches_.resize(L);
    for (int l = 0; l < L; ++l) {
        auto& lc = moe_caches_[l];
        auto& lw = layers_[l];
        lw.moe_cache_idx = l;
        lc.slot_of.assign(E, -1);
        lc.expert_of.assign(K, -1);
        lc.stamp.assign(K, 0);
        lc.mark.assign(E, 0);
        lc.freq.assign(E, 0);
        lc.freq_ops = 0;
        lc.tensors.resize(6);
        const std::string lp = moe_pfx_ + ".layers." + std::to_string(l);
        const uint64_t per_e[6] = {eg_q, eg_u, eg_d, ed_q, ed_u, ed_d};
        void** devslots[6] = {&lw.exp_gate_up.q_pack, &lw.exp_gate_up.u_pack, &lw.exp_gate_up.d_row,
                              &lw.exp_down.q_pack,    &lw.exp_down.u_pack,    &lw.exp_down.d_row};
        for (int t = 0; t < 6; ++t) {
            lc.tensors[t].per_expert = per_e[t];
            lc.tensors[t].host = static_cast<uint8_t*>(l0_.alloc_host((size_t)per_e[t] * E, 4096));
            lc.tensors[t].dev = l0_.alloc_device((size_t)per_e[t] * K, 64);
            *devslots[t] = lc.tensors[t].dev;
            moe_pinned_bytes_ += (uint64_t)per_e[t] * E;
            moe_slot_vram_bytes_ += (uint64_t)per_e[t] * K;
        }
        for (int e = 0; e < E; ++e) {
            pack_gemma4_moe_expert(st, lp, e, H, I, true,
                reinterpret_cast<int32_t*>(lc.tensors[0].host + (size_t)e * eg_q),
                reinterpret_cast<int16_t*>(lc.tensors[1].host + (size_t)e * eg_u),
                reinterpret_cast<float*>(lc.tensors[2].host + (size_t)e * eg_d));
            pack_gemma4_moe_expert(st, lp, e, I, H, false,
                reinterpret_cast<int32_t*>(lc.tensors[3].host + (size_t)e * ed_q),
                reinterpret_cast<int16_t*>(lc.tensors[4].host + (size_t)e * ed_u),
                reinterpret_cast<float*>(lc.tensors[5].host + (size_t)e * ed_d));
        }
        st.drop_pages();
        lw.exp_gate_up.E = K;
        lw.exp_down.E = K;
    }

    moe_slots_ = K;
    use_graph_replay_ = false;
    if (!l0_.init_copy_engine(1)) {
        std::fprintf(stderr, "[moe-cache] no copy-only engine on this device: expert uploads run on the compute list (no overlap)\n");
    }

    const int P_max = max_batch_ * cfg_.top_k;
    const int B_moe = E + 1;
    const int max_tiles = P_max / 16 + B_moe;
    d_slot_ids_  = l0_.alloc_device(64 * sizeof(int), 64);
    h_topk_ids_  = static_cast<int*>(l0_.alloc_host((size_t)P_max * sizeof(int), 64));
    h_slot_ids_  = static_cast<int*>(l0_.alloc_host(64 * sizeof(int), 64));
    h_moe_perm_  = static_cast<int*>(l0_.alloc_host((size_t)P_max * sizeof(int), 64));
    h_moe_tiles_ = static_cast<int*>(l0_.alloc_host((size_t)max_tiles * 3 * sizeof(int), 64));
    h_moe_nt_    = static_cast<int*>(l0_.alloc_host(64 * sizeof(int), 64));

    moe_owned_store_.reset();
    moe_route_seen_.assign(E, 0);
    moe_route_uniq_.reserve((size_t)E);
    moe_route_loads_.reserve((size_t)K);
    std::fprintf(stderr,
        "[moe-cache] Gemma-4 K=%d of %d slots/layer x %d layers: VRAM %.2f GiB (free before %.2f GiB), pinned host %.2f GiB, %s copy engine; device total %.2f GiB of %.2f GiB\n",
        K, E, L, moe_slot_vram_bytes_ / (double)GiB, free_bytes / (double)GiB, moe_pinned_bytes_ / (double)GiB,
        l0_.has_copy_engine() ? "BCS" : "no", l0_.alloc_device_bytes_ / (double)GiB, total / (double)GiB);
}

int Gemma4Engine::moe_cache_victim(MoeLayerCache& lc) const {
    // LFU with decay, ties by oldest stamp; slots touched at/after moe_tick_ belong to this step.
    return gemma4_moe_lfu_victim(lc.stamp, lc.expert_of, lc.freq, moe_slots_, moe_tick_);
}

void Gemma4Engine::moe_cache_issue_loads(MoeLayerCache& lc, const std::vector<std::pair<int,int>>& loads, bool via_bcs) {
    if (loads.empty()) return;
    const size_t n_copies = loads.size() * lc.tensors.size();
    size_t done = 0;
    for (const auto& [e, slot] : loads) {
        for (const auto& t : lc.tensors) {
            // The host mirror already holds every expert of this layer (built once at load): loads are strictly
            // H2D from that copy and an eviction only drops the slot mapping. Never queue a D2H overwrite here.
            if (t.host == nullptr || t.per_expert == 0) {
                throw std::runtime_error("Fail-closed: Gemma-4 MoE cache host mirror is missing (streaming needs the pinned copy)");
            }
            void* dst = static_cast<uint8_t*>(t.dev) + (size_t)slot * t.per_expert;
            const void* src = t.host + (size_t)e * t.per_expert;
            ++done;
            if (via_bcs) l0_.h2d_bcs(dst, src, t.per_expert, done == n_copies ? l0_.copy_event(0) : nullptr);
            else l0_.h2d(dst, src, t.per_expert);
            moe_stats_.bytes_h2d += t.per_expert;
        }
    }
}

void Gemma4Engine::moe_cache_wait_loads() {
    if (!moe_loads_pending_) return;
    l0_.ccs_wait(l0_.copy_event(0));
    moe_loads_pending_ = false;
}

bool Gemma4Engine::moe_cache_route_range(const Gemma4LayerWeights& lw, int pair0, int pairs, bool count_stats, bool via_bcs) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const int E = cfg_.num_experts;
    auto& lc = moe_caches_[lw.moe_cache_idx];
    const void* d_ids = static_cast<const int*>(d_topk_ids_) + pair0;
    l0_.d2h(h_topk_ids_, d_ids, (size_t)pairs * sizeof(int));
    l0_.sync();
    const auto t1 = clk::now();

    auto& seen = moe_route_seen_;
    seen.assign((size_t)E, 0);
    auto& uniq = moe_route_uniq_;
    uniq.clear();
    for (int p = 0; p < pairs; ++p) {
        const int e = h_topk_ids_[p];
        if (e < 0 || e >= E) throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) + " outside [0, " + std::to_string(E) + ")");
        if (!seen[(size_t)e]) { seen[(size_t)e] = 1; uniq.push_back(e); }
    }
    const int n_uniq = (int)uniq.size();
    if (count_stats && lw.moe_cache_idx == 0) {
        ++moe_stats_.dec_steps;
        moe_stats_.dec_tokens += (uint64_t)(pairs / cfg_.top_k);
    }
    if (n_uniq > moe_slots_) {
        moe_stats_.route_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return false;
    }

    const uint64_t tick = ++moe_tick_;
    for (int e : uniq) {
        lc.mark[(size_t)e] = tick;
        // Every routed use feeds the decayed LFU table (resident or not), so a returning hot expert earns a slot.
        gemma4_moe_lfu_add(lc.freq, lc.freq_ops, e);
        const int sl = lc.slot_of[e];
        if (sl >= 0) { lc.stamp[sl] = tick; ++moe_stats_.hits; }
    }
    auto& loads = moe_route_loads_;
    loads.clear();
    for (int e : uniq) {
        if (lc.slot_of[e] >= 0) continue;
        const int sl = moe_cache_victim(lc);
        if (sl < 0) throw std::runtime_error("Fail-closed: Gemma-4 MoE cache has no free slot for a decode chunk (K=" + std::to_string(moe_slots_) + ")");
        if (lc.expert_of[sl] >= 0) lc.slot_of[lc.expert_of[sl]] = -1;
        lc.expert_of[sl] = e;
        lc.slot_of[e] = sl;
        lc.stamp[sl] = tick;
        loads.emplace_back(e, sl);
        ++moe_stats_.misses;
    }
    for (int p = 0; p < pairs; ++p) h_slot_ids_[p] = lc.slot_of[h_topk_ids_[p]];
    if (!loads.empty()) {
        const bool use_bcs = via_bcs && l0_.has_copy_engine();
        if (use_bcs) l0_.event_host_reset(l0_.copy_event(0));
        moe_cache_issue_loads(lc, loads, use_bcs);
        moe_loads_pending_ = use_bcs;
    }
    l0_.h2d(d_slot_ids_, h_slot_ids_, (size_t)pairs * sizeof(int));
    const auto t2 = clk::now();
    moe_stats_.route_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    moe_stats_.stage_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    return n_uniq <= moe_slots_;
}

bool Gemma4Engine::moe_cache_route(const Gemma4LayerWeights& lw, int M) {
    return moe_cache_route_range(lw, 0, M * cfg_.top_k, true, true);
}

void Gemma4Engine::moe_cache_decode_microbatched(const Gemma4LayerWeights& lw, int M) {
    const int H = cfg_.hidden_size;
    const int I = cfg_.moe_intermediate_size;
    const int m_sub = std::max(1, moe_slots_ / cfg_.top_k);
    const auto& eg = lw.exp_gate_up;
    const auto& ed = lw.exp_down;
    for (int t0 = 0; t0 < M; t0 += m_sub) {
        const int mc = std::min(m_sub, M - t0);
        const int pairs = mc * cfg_.top_k;
        const int pair0 = t0 * cfg_.top_k;
        moe_cache_route_range(lw, pair0, pairs, false, false); // CCS copies are in-order before these kernels
        uint16_t* x = static_cast<uint16_t*>(d_moe_in_) + (size_t)t0 * H;
        uint16_t* gu = static_cast<uint16_t*>(d_exp_gu_) + (size_t)pair0 * 2 * I;
        uint16_t* act = static_cast<uint16_t*>(d_exp_act_) + (size_t)pair0 * I;
        uint16_t* dn = static_cast<uint16_t*>(d_exp_down_) + (size_t)pair0 * H;
        uint32_t gx = (uint32_t)((eg.N + 31) / 32);
        l0_.launch(k_moe128_, gx, (uint32_t)pairs, 1, 128, 1, 1,
                   x, signs_by_k_.at(eg.K), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_slot_ids_, gu, eg.N, eg.K, eg.E, cfg_.top_k);
        l0_.launch(k_gelu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)pairs, 1, 256, 1, 1,
                   gu, act, I);
        uint32_t gx2 = (uint32_t)((ed.N + 31) / 32);
        int in_div_1 = 1;
        l0_.launch(k_moe64_, gx2, (uint32_t)pairs, 1, 128, 1, 1,
                   act, signs_by_k_.at(ed.K), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_slot_ids_, dn, ed.N, ed.K, ed.E, in_div_1);
    }
}

void Gemma4Engine::moe_cache_prefill(const Gemma4LayerWeights& lw, int M) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const int E = cfg_.num_experts;
    const int top_k = cfg_.top_k;
    const int P = M * top_k;
    const int K = moe_slots_;
    const int I = cfg_.moe_intermediate_size;
    const auto& eg = lw.exp_gate_up;
    const auto& ed = lw.exp_down;
    auto& lc = moe_caches_[lw.moe_cache_idx];
    constexpr int tile_sz = 16;

    l0_.d2h(h_topk_ids_, d_topk_ids_, (size_t)P * sizeof(int));
    l0_.sync();
    const auto t1 = clk::now();

    std::vector<int> cnt(E, 0), last_tok(E, -1);
    for (int p = 0; p < P; ++p) {
        const int e = h_topk_ids_[p];
        if (e < 0 || e >= E) throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) + " outside [0, " + std::to_string(E) + ")");
        ++cnt[e];
        last_tok[e] = p / top_k;
    }
    const uint64_t base = moe_tick_ + 1;
    std::vector<int> hits, miss, hit_slots;
    for (int e = 0; e < E; ++e) {
        if (cnt[e] == 0) continue;
        gemma4_moe_lfu_add(lc.freq, lc.freq_ops, e);
        if (lc.slot_of[e] >= 0) {
            hits.push_back(e);
            hit_slots.push_back(lc.slot_of[e]);
            lc.stamp[lc.slot_of[e]] = base;
        } else {
            miss.push_back(e);
        }
    }
    std::sort(miss.begin(), miss.end(), [&](int a, int b) {
        return last_tok[a] != last_tok[b] ? last_tok[a] < last_tok[b] : a < b;
    });
    moe_tick_ += (uint64_t)M + 1;
    moe_stats_.pre_hits += hits.size();
    moe_stats_.pre_misses += miss.size();
    ++moe_stats_.pre_chunks;

    struct Plan { std::vector<int> experts, slots; std::vector<std::pair<int,int>> loads; };
    std::vector<Plan> plans;
    const auto lru_order = [&](const std::vector<uint8_t>* exclude) {
        std::vector<int> order;
        for (int sl = 0; sl < K; ++sl) if (!exclude || !(*exclude)[sl]) order.push_back(sl);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return gemma4_moe_lfu_colder(a, b, lc.stamp, lc.expert_of, lc.freq);
        });
        return order;
    };
    const auto assign = [&](Plan& pl, const std::vector<int>& block, const std::vector<int>& order) {
        for (size_t i = 0; i < block.size(); ++i) {
            const int e = block[i], sl = order[i];
            if (lc.expert_of[sl] >= 0) lc.slot_of[lc.expert_of[sl]] = -1;
            lc.expert_of[sl] = e;
            lc.slot_of[e] = sl;
            lc.stamp[sl] = base;
            pl.loads.emplace_back(e, sl);
            pl.experts.push_back(e);
            pl.slots.push_back(sl);
        }
    };
    if ((int)(hits.size() + miss.size()) <= K) {
        Plan pl;
        pl.experts = hits;
        pl.slots = hit_slots;
        std::vector<uint8_t> keep(K, 0);
        for (int sl : hit_slots) keep[sl] = 1;
        assign(pl, miss, lru_order(&keep));
        plans.push_back(std::move(pl));
    } else {
        if (!hits.empty()) { Plan pl; pl.experts = hits; pl.slots = hit_slots; plans.push_back(std::move(pl)); }
        // Zero-Belady prefill streaming: populate genuinely empty VRAM slots first, then stream any
        // remaining misses through only the coldest streaming bank (<= 25% of K, widened only if needed
        // to stay within the 64-wave cap) instead of wiping all K hot decode residents every wave.
        size_t mi = 0;
        std::vector<int> empty_slots;
        for (int sl = 0; sl < K; ++sl) if (lc.expert_of[sl] < 0) empty_slots.push_back(sl);
        if (!empty_slots.empty() && mi < miss.size()) {
            const size_t n_fill = std::min(empty_slots.size(), miss.size() - mi);
            const std::vector<int> block(miss.begin() + (ptrdiff_t)mi, miss.begin() + (ptrdiff_t)(mi + n_fill));
            Plan pl;
            assign(pl, block, empty_slots);
            plans.push_back(std::move(pl));
            mi += n_fill;
        }
        if (mi < miss.size()) {
            const size_t rem = miss.size() - mi;
            const int max_miss_waves = std::max(1, 64 - (int)plans.size());
            const int min_bank = (int)((rem + (size_t)max_miss_waves - 1u) / (size_t)max_miss_waves);
            const int stream_k = std::min(K, std::max(std::min(16, std::max(1, K / 4)), min_bank));
            std::vector<int> stream_slots = lru_order(nullptr);
            stream_slots.resize((size_t)stream_k);
            for (; mi < miss.size(); mi += (size_t)stream_k) {
                const size_t nb = std::min((size_t)stream_k, miss.size() - mi);
                const std::vector<int> block(miss.begin() + (ptrdiff_t)mi, miss.begin() + (ptrdiff_t)(mi + nb));
                Plan pl;
                assign(pl, block, stream_slots);
                plans.push_back(std::move(pl));
            }
        }
    }
    if (plans.size() > 64) throw std::runtime_error("Fail-closed: Gemma-4 MoE cache prefill needs more than 64 waves");

    std::vector<int> row_of(E, -1), fill(E, 0);
    moe_waves_.assign(plans.size(), MoeWave{});
    int row = 0, ntiles = 0;
    for (size_t w = 0; w < plans.size(); ++w) {
        auto& wv = moe_waves_[w];
        wv.rows0 = row; wv.tiles0 = ntiles; wv.loads = plans[w].loads;
        for (size_t i = 0; i < plans[w].experts.size(); ++i) {
            const int e = plans[w].experts[i];
            row_of[e] = row;
            for (int j = 0; j < cnt[e]; j += tile_sz) {
                h_moe_tiles_[3 * ntiles + 0] = plans[w].slots[i];
                h_moe_tiles_[3 * ntiles + 1] = row + j;
                h_moe_tiles_[3 * ntiles + 2] = std::min(tile_sz, cnt[e] - j);
                ++ntiles;
            }
            row += cnt[e];
        }
        wv.rows1 = row; wv.tiles1 = ntiles;
        h_moe_nt_[w] = wv.tiles1 - wv.tiles0;
    }
    for (int p = 0; p < P; ++p) {
        const int e = h_topk_ids_[p];
        h_moe_perm_[row_of[e] + fill[e]++] = p;
    }
    l0_.h2d(d_moe_perm_, h_moe_perm_, (size_t)P * sizeof(int));
    l0_.h2d(d_moe_tiles_, h_moe_tiles_, (size_t)ntiles * 3 * sizeof(int));
    l0_.h2d(d_moe_ntiles_, h_moe_nt_, plans.size() * sizeof(int));

    l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_moe_in_, signs_by_k_.at(eg.K), d_moe_xi8_in_, d_moe_sx_in_, eg.K);
    char* const xi8 = static_cast<char*>(d_moe_xi8_);
    char* const sx8 = static_cast<char*>(d_moe_sx_);
    for (size_t w = 0; w < moe_waves_.size(); ++w) {
        const auto& wv = moe_waves_[w];
        ++moe_stats_.pre_waves;
        moe_cache_issue_loads(lc, wv.loads, false);
        const int rows = wv.rows1 - wv.rows0;
        const int nt = wv.tiles1 - wv.tiles0;
        if (rows == 0 || nt == 0) continue;
        void* tiles_w = static_cast<char*>(d_moe_tiles_) + (size_t)wv.tiles0 * 3 * sizeof(int);
        void* nt_w = static_cast<char*>(d_moe_ntiles_) + w * sizeof(int);
        void* perm_w = static_cast<char*>(d_moe_perm_) + (size_t)wv.rows0 * sizeof(int);
        l0_.launch(k_moe_i8_scatter_, (uint32_t)rows, 1, 1, 128, 1, 1,
                   d_moe_xi8_in_, d_moe_sx_in_, perm_w,
                   xi8 + (size_t)2 * wv.rows0 * eg.K, sx8 + (size_t)wv.rows0 * sizeof(float), eg.K, top_k);
        l0_.launch(k_moe_dpas_bf16_, (uint32_t)nt, (uint32_t)((eg.N + 127) / 128), 1, 128, 1, 1,
                   d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_moe_perm_, tiles_w, nt_w, d_exp_gu_, P, eg.N, eg.K, eg.E);
        l0_.launch(k_gelu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                   d_exp_gu_, d_exp_act_, I);
        int in_div_1 = 1;
        l0_.launch(k_moe_actq16_had64_, (uint32_t)rows, 1, 1, 256, 1, 1,
                   d_exp_act_, signs_by_k_.at(ed.K), perm_w,
                   xi8 + (size_t)2 * wv.rows0 * ed.K, sx8 + (size_t)wv.rows0 * sizeof(float), ed.K, in_div_1);
        l0_.launch(k_moe_dpas_bf16_, (uint32_t)nt, (uint32_t)((ed.N + 127) / 128), 1, 128, 1, 1,
                   d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_moe_perm_, tiles_w, nt_w, d_exp_down_, P, ed.N, ed.K, ed.E);
    }

    for (int e = 0; e < E; ++e) {
        if (cnt[e] == 0) continue;
        const int sl = lc.slot_of[e];
        if (sl >= 0) lc.stamp[sl] = base + (uint64_t)last_tok[e];
    }
    const auto t3 = clk::now();
    moe_stats_.route_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    moe_stats_.stage_ms += std::chrono::duration<double, std::milli>(t3 - t1).count();
}

void Gemma4Engine::launch_layer_attn(const Gemma4LayerWeights& lw, int l, void* qkv_p, void* q_p, void* pos_p,
                                     void* out_p, void* k_c, void* v_c, void* u_sc, int M,
                                     int ns_sliding, int ns_full, bool /*m_inv*/) {
    float attn_scale = 1.0f;
    if (!lw.is_sliding && lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
        l0_.launch(k_qkv_rope_su_bf16_, (uint32_t)(cfg_.num_heads + lw.num_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                   qkv_p, lw.q_norm, pos_p, q_p, k_c,
                   cfg_.num_heads, lw.num_kv_heads, lw.head_dim, lw.rope_angles, d_full_inv_freq_, cfg_.rms_norm_eps);
        if (M > max_decode_batch_) {
            if (attn_pre_xmx_ && lw.head_dim == 512 && k_attn_pre_xmx_su_bf16_) {
                const int gqa = cfg_.num_heads / lw.num_kv_heads;
                l0_.launch(k_attn_pre_xmx_su_bf16_, (uint32_t)((M + 15) / 16), (uint32_t)lw.num_kv_heads,
                           (uint32_t)((gqa + 3) / 4), 512, 1, 1,
                           q_p, k_c, lw.k_norm, d_full_inv_freq_, pos_p, out_p,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            } else {
                uint32_t gx = (uint32_t)((M + 7) / 8);
                l0_.launch(k_attn_pre_su_bf16_, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                           q_p, k_c, lw.k_norm, d_full_inv_freq_, pos_p, out_p,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            }
        } else {
            const int gqa = cfg_.num_heads / lw.num_kv_heads;
            const bool slm_su = g4_is_slm_attn(l0_, k_attn_su_bf16_);
            const uint32_t attn_lx = slm_su ? (uint32_t)(std::max(8, gqa) * 16) : (uint32_t)(gqa * 16);
            const int ns_eff = (slm_su && lw.num_kv_heads == 1 && ns_full > 1 &&
                                !gemma4_env_switch("XE_G4_SLM_EXACT_SPLITS", false))
                                   ? std::min(max_splits_, ns_full * 4)
                                   : ns_full;
            l0_.launch(k_attn_su_bf16_, (uint32_t)ns_eff, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                       q_p, k_c, lw.k_norm, d_full_inv_freq_, pos_p, d_mid_o_, d_mid_ml_, out_p,
                       cfg_.num_heads, lw.num_kv_heads, ns_eff, attn_scale);
            if (ns_eff > 1) {
                l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, out_p, cfg_.num_heads, lw.head_dim, ns_eff);
            }
        }
    } else if (!lw.is_sliding && lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
        l0_.launch(k_qkv_rope_su_int8_, (uint32_t)(cfg_.num_heads + lw.num_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                   qkv_p, lw.q_norm, pos_p, q_p, k_c, u_sc,
                   cfg_.num_heads, lw.num_kv_heads, lw.head_dim, lw.rope_angles, d_full_inv_freq_, cfg_.rms_norm_eps);
        if (M > max_decode_batch_) {
            if (attn_pre_xmx_ && lw.head_dim == 512 && k_attn_pre_xmx_su_int8_) {
                const int gqa = cfg_.num_heads / lw.num_kv_heads;
                l0_.launch(k_attn_pre_xmx_su_int8_, (uint32_t)((M + 15) / 16), (uint32_t)lw.num_kv_heads,
                           (uint32_t)((gqa + 3) / 4), 512, 1, 1,
                           q_p, k_c, u_sc, lw.k_norm, d_full_inv_freq_, pos_p, out_p,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            } else {
                uint32_t gx = (uint32_t)((M + 7) / 8);
                l0_.launch(k_attn_pre_su_int8_, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                           q_p, k_c, u_sc, lw.k_norm, d_full_inv_freq_, pos_p, out_p,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            }
        } else {
            const int gqa = cfg_.num_heads / lw.num_kv_heads;
            const bool slm_su = g4_is_slm_attn(l0_, k_attn_su_int8_);
            const uint32_t attn_lx = slm_su ? (uint32_t)(std::max(8, gqa) * 16) : (uint32_t)(gqa * 16);
            const int ns_eff = (slm_su && lw.num_kv_heads == 1 && ns_full > 1 &&
                                !gemma4_env_switch("XE_G4_SLM_EXACT_SPLITS", false))
                                   ? std::min(max_splits_, ns_full * 4)
                                   : ns_full;
            l0_.launch(k_attn_su_int8_, (uint32_t)ns_eff, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                       q_p, k_c, u_sc, lw.k_norm, d_full_inv_freq_, pos_p,
                       d_mid_o_, d_mid_ml_, out_p, cfg_.num_heads, lw.num_kv_heads, ns_eff, attn_scale);
            if (ns_eff > 1) {
                l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, out_p, cfg_.num_heads, lw.head_dim, ns_eff);
            }
        }
    } else {
        int k_eq_v_i = lw.k_eq_v ? 1 : 0;
        // KV-sharing layers project and rotate only Q; attention reads the owner's cache.
        const int projected_kv_heads = cfg_.kv_source[l] == l ? lw.num_kv_heads : 0;
        void* rope_tab = (M > max_decode_batch_ && k_qkv_rope_tab_) ? d_rope_tab_[lw.is_sliding ? 0 : 1] : nullptr;
        if (rope_tab) {
            l0_.launch(k_qkv_rope_tab_, (uint32_t)(cfg_.num_heads + projected_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                       qkv_p, lw.q_norm, projected_kv_heads ? lw.k_norm : lw.q_norm, pos_p, q_p, k_c, v_c,
                       cfg_.num_heads, projected_kv_heads, lw.head_dim, k_eq_v_i,
                       lw.rope_angles, lw.rope_theta, cfg_.rms_norm_eps, lw.ring_cap, rope_tab);
        } else {
            l0_.launch(k_qkv_rope_, (uint32_t)(cfg_.num_heads + projected_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                       qkv_p, lw.q_norm, projected_kv_heads ? lw.k_norm : lw.q_norm, pos_p, q_p, k_c, v_c,
                       cfg_.num_heads, projected_kv_heads, lw.head_dim, k_eq_v_i,
                       lw.rope_angles, lw.rope_theta, cfg_.rms_norm_eps, lw.ring_cap);
        }
        int sw = lw.is_sliding ? cfg_.sliding_window : 0;
        const bool use_xmx_pre_full =
            gemma4_use_xmx_prefill_full(cfg_, attn_pre_xmx_, M, max_decode_batch_, lw.head_dim, lw.is_sliding,
                                        lw.ring_cap, lw.k_eq_v, v_c != nullptr) ||
            (is_exl3_ && attn_pre_xmx_ && !cfg_.enable_moe && M > max_decode_batch_ &&
             lw.head_dim == 512 && !lw.is_sliding && lw.ring_cap == 0 && v_c != nullptr);
        const bool use_xmx_pre_swa =
            gemma4_use_xmx_prefill_swa(cfg_, attn_pre_xmx_, M, max_decode_batch_, lw.head_dim, lw.is_sliding,
                                       lw.ring_cap, lw.k_eq_v, v_c != nullptr) ||
            (is_exl3_ && attn_pre_xmx_ && !cfg_.enable_moe && M > max_decode_batch_ &&
             lw.head_dim == 256 && lw.is_sliding && lw.ring_cap > 0 && !lw.k_eq_v && v_c != nullptr);
        if (use_xmx_pre_full) {
            const int gqa = cfg_.num_heads / lw.num_kv_heads;
            l0_.launch(k_attn_pre_xmx_d512_, (uint32_t)((M + 15) / 16), (uint32_t)lw.num_kv_heads, (uint32_t)((gqa + 3) / 4),
                       512, 1, 1, q_p, k_c, v_c, pos_p, out_p,
                       M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
        } else if (use_xmx_pre_swa) {
            const int gqa = cfg_.num_heads / lw.num_kv_heads;
            l0_.launch(k_attn_pre_swa_xmx_d256_, (uint32_t)((M + 15) / 16), (uint32_t)lw.num_kv_heads, (uint32_t)((gqa + 3) / 4),
                       512, 1, 1, q_p, k_c, v_c, pos_p, out_p,
                       M, cfg_.num_heads, lw.num_kv_heads, sw, lw.ring_cap, attn_scale);
        } else if (M > max_decode_batch_) {
            ze_kernel_handle_t k_pre = (lw.head_dim == 512) ? k_attn_pre_d512_ : k_attn_pre_d256_;
            uint32_t gx = (uint32_t)((M + 7) / 8);
            l0_.launch(k_pre, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                       q_p, k_c, v_c, pos_p, out_p,
                       M, cfg_.num_heads, lw.num_kv_heads, lw.head_dim, sw, lw.ring_cap, attn_scale);
        } else if (!lw.is_sliding) {
            Gemma4LayerWeights lw_slot = lw;
            lw_slot.k_cache = k_c;
            lw_slot.v_cache = v_c;
            lw_slot.u_scales = u_sc;
            launch_full_attn_decode(lw_slot, q_p, pos_p, out_p, M, cfg_.num_heads, ns_full);
        } else {
            const int num_splits = lw.is_sliding ? ns_sliding : ns_full;
            const int gqa = cfg_.num_heads / lw.num_kv_heads;
            ze_kernel_handle_t ka = (lw.head_dim == 512) ? k_attn_d512_ : k_attn_d256_;
            const uint32_t attn_lx = g4_is_slm_attn(l0_, ka)
                                         ? (uint32_t)(std::max(8, gqa) * 16)
                                         : (uint32_t)(gqa * 16);
            l0_.launch(ka, (uint32_t)num_splits, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                       q_p, k_c, v_c, pos_p, d_mid_o_, d_mid_ml_, out_p,
                       cfg_.num_heads, lw.num_kv_heads, lw.head_dim, num_splits, sw, lw.ring_cap, attn_scale);
            if (num_splits > 1) {
                l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, out_p, cfg_.num_heads, lw.head_dim, num_splits);
            }
        }
    }
}

void Gemma4Engine::enqueue_step_body(int M, int ns_sliding, int ns_full,
                                     bool compute_lm_head, void* logits_ptr, bool force_w4a8, bool m_inv,
                                     int out_mode, float mass_temp, int slot) {
    m_inv = m_inv && M <= max_decode_batch_ && !force_w4a8;
    int H = cfg_.hidden_size;
    if (embed_tokens_ != nullptr) {
        float emb_scale = round_f32_to_bf16_f32(std::sqrt((float)H)); // P1-1: BF16 53.0 matching HF/vLLM!
        l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);
    }
    const int P = cfg_.per_layer_input;
    if (P) gemma4_prepare_ple(*this, M);

    auto tap = [&](int l) {
        if (n_taps_ > 0 && tap_slot_[l] >= 0) {
            l0_.d2d(static_cast<uint16_t*>(d_tap_buf_) + (size_t)tap_slot_[l] * max_batch_ * H, d_hidden_, (size_t)M * H * 2);
        }
    };
    // Prefill pruning (llama.cpp #31356): KV-shared layers write no cache, and a prefill chunk (M > decode batch)
    // only needs the last row's logits. From the first KV-shared layer on, run only that row, or nothing at all
    // when the chunk computes no logits. Taps need every row, so they disable it.
    const int first_shared = cfg_.num_layers - cfg_.num_kv_shared_layers;
    const bool prune_shared = gemma4_prune_shared_prefill(cfg_, attn_pre_xmx_, M, max_decode_batch_, n_taps_, m_inv);
    // E4B decode / verify on the W4A8 path: RMSNorm, residual and GELU steps fused into the activation
    // quantization of the next linear (same rounding as the separate kernels).
    const bool fuse_dec = gemma4_use_decode_fusions(cfg_, dec_fuse_, dec_w4a8_, M, max_decode_batch_, force_w4a8);
    auto fusable = [&](const Gemma4LayerWeights& w) {
        return !is_exl3_ && !xefitq_ && fuse_dec && w.qkv_proj.had_block == 128 && w.mlp_gate_up.had_block == 128 &&
               w.mlp_down.had_block == 128 && w.qkv_proj.K == H && w.mlp_gate_up.K == H &&
               w.mlp_down.K == cfg_.intermediate_size;
    };
    bool qkv_ready = false;   // d_xi8_ / d_sx_ already hold this layer's QKV input
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (prune_shared && l == first_shared) {
            if (!compute_lm_head) return;
            l0_.d2d(d_hidden_, static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H, (size_t)H * 2);
            l0_.d2d(d_positions_, static_cast<int*>(d_positions_) + (M - 1), sizeof(int));
            if (P) {
                const size_t row = (size_t)cfg_.num_layers * P;
                l0_.d2d(d_ple_inputs_, static_cast<uint16_t*>(d_ple_inputs_) + (size_t)(M - 1) * row, row * 2);
            }
            M = 1;
        }
        const auto& lw = layers_[l];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(M, l, name, [&] { return packed_linear_bytes(weight); }, launch);
        };
        const bool fuse_l = fusable(lw);
        if (fuse_l) {
            if (!qkv_ready) {
                l0_.launch(k_rmsnorm_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_hidden_, lw.input_layernorm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            }
            project("qkv_proj", lw.qkv_proj, [&] { launch_dpas_preq(lw.qkv_proj, d_qkv_, M); });
        } else {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
            if (xefitq_) {
                l0_.ts_project(M, l, "qkv_proj", [&] { return xefitq_->qkv_bytes(l); },
                               [&] { xefitq_->launch_qkv(l0_, l, d_norm_, d_qkv_, M); });
            } else {
                project("qkv_proj", lw.qkv_proj, [&] { launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M, force_w4a8, m_inv); });
            }
        }
        qkv_ready = false;

        launch_layer_attn(lw, l, d_qkv_, d_q_, d_positions_, d_attn_out_,
                          lw.slot_k[(size_t)slot], lw.slot_v[(size_t)slot], lw.slot_u_scales[(size_t)slot],
                          M, ns_sliding, ns_full, m_inv);

        if (xefitq_) {
            l0_.ts_project(M, l, "o_proj", [&] { return xefitq_->o_bytes(l); },
                           [&] { xefitq_->launch_o(l0_, l, d_attn_out_, d_o_out_, M, H); });
        } else {
            project("o_proj", lw.o_proj, [&] { launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M, force_w4a8, m_inv); });
        }

        if (fuse_l) {
            l0_.launch(k_add_rmsnorm_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_o_out_, lw.post_attention_layernorm, d_hidden_, lw.post_attention_layernorm, 0,
                       lw.pre_ffn_norm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dpas_preq(lw.mlp_gate_up, d_mlp_gu_, M); });
            const uint32_t gelu_gx = ((cfg_.intermediate_size & 7) == 0)
                ? (uint32_t)(((cfg_.intermediate_size >> 3) + 255) / 256)
                : (uint32_t)((cfg_.intermediate_size + 255) / 256);
            l0_.launch(k_gelu_mul_, gelu_gx, (uint32_t)M, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            project("mlp_down", lw.mlp_down, [&] { launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, force_w4a8, m_inv); });
        } else {
            l0_.launch(k_rmsnorm_add_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_o_out_, lw.post_attention_layernorm, d_hidden_, d_hidden_, H, cfg_.rms_norm_eps);
        }

        if (!cfg_.enable_moe) {
            if (!fuse_l) {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.pre_ffn_norm, d_norm_, H, cfg_.rms_norm_eps);
            if (xefitq_) {
                l0_.ts_project(M, l, "mlp_gate_up", [&] { return xefitq_->mlp_gu_bytes(l); },
                               [&] { xefitq_->launch_mlp_gate_up(l0_, l, d_norm_, d_mlp_gu_, M, mlp_inter_stride_); });
            } else {
                project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M, force_w4a8, m_inv); });
            }
            const uint32_t gelu_gx = ((mlp_inter_stride_ & 7) == 0)
                ? (uint32_t)(((mlp_inter_stride_ >> 3) + 255) / 256)
                : (uint32_t)((mlp_inter_stride_ + 255) / 256);
            l0_.launch(k_gelu_mul_, gelu_gx, (uint32_t)M, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, mlp_inter_stride_);
            if (xefitq_) {
                l0_.ts_project(M, l, "mlp_down", [&] { return xefitq_->mlp_down_bytes(l); },
                               [&] { xefitq_->launch_down(l0_, l, d_mlp_act_, d_mlp_out_, M, H); });
            } else {
                project("mlp_down", lw.mlp_down, [&] { launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, force_w4a8, m_inv); });
            }
            }
            void* norm = lw.post_ffn_norm;
            if (P) {
                l0_.launch(k_rmsnorm_add_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_mlp_out_, lw.post_ffn_norm, d_hidden_, d_hidden_, H, cfg_.rms_norm_eps);
                launch_ple_project(d_hidden_, lw.ple_gate, d_ple_gate_, M, H, P, 1.0f);
                l0_.launch(k_ple_gate_, 1, (uint32_t)M, 1, 256, 1, 1, d_ple_gate_, d_ple_inputs_, l, cfg_.num_layers);
                launch_ple_project(d_ple_gate_, lw.ple_projection, d_mlp_out_, M, P, H, 1.0f);
                norm = lw.ple_norm;
            }
            if (fuse_l && l + 1 < cfg_.num_layers && fusable(layers_[l + 1]) &&
                !(prune_shared && l + 1 == first_shared)) {
                // Post-FFN residual + layer scalar, then the next layer's input RMSNorm and QKV quantization.
                l0_.launch(k_add_rmsnorm_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_mlp_out_, norm, d_hidden_, lw.layer_scalar, 1,
                           layers_[l + 1].input_layernorm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
                qkv_ready = true;
            } else {
                l0_.launch(k_dense_post_ffn_, (uint32_t)M, 1, 1, 256, 1, 1,
                            d_mlp_out_, norm, d_hidden_, lw.layer_scalar, d_hidden_, H, cfg_.rms_norm_eps);
            }
            tap(l);
            continue;
        }

        l0_.launch(k_pre_ffn_triple_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, lw.pre_ffn_norm, lw.pre_ffn_norm_2, lw.router_scale,
                   d_norm_, d_moe_in_, d_router_in_, H, cfg_.rms_norm_eps);

        const bool mc = lw.moe_cache_idx >= 0;
        if (mc && l0_.active_cl_ != l0_.cmdlist_) {
            throw std::runtime_error("Fail-closed: Gemma-4 --moe-cache-slots cannot run inside a recorded graph");
        }
        const bool cache_decode = mc && M <= max_decode_batch_ && !force_w4a8;
        const bool cache_prefill = mc && (M > max_decode_batch_ || force_w4a8);
        bool single_pass = false;

        if (cache_decode) {
            // The router depends only on d_router_in_; issue it before the dense MLP so the host-side
            // cache plan and BCS expert copies overlap the dense gate/up -> activation -> down chain.
            l0_.launch(k_router_gemv_, (uint32_t)((cfg_.num_experts + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       d_router_in_, lw.router_proj, d_router_logits_, H, cfg_.num_experts);
            l0_.ts_last_bf16(M, l, "router.bf16", cfg_.num_experts, H);
            l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_logits_, lw.router_per_expert_scale, d_topk_ids_, d_topk_w_, cfg_.num_experts, cfg_.top_k);
            single_pass = moe_cache_route(lw, M);
        }

        project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M, force_w4a8, m_inv); });
        l0_.launch(k_gelu_mul_, (uint32_t)((mlp_inter_stride_ + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, mlp_inter_stride_);
        project("mlp_down", lw.mlp_down, [&] { launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, force_w4a8, m_inv); });

        if (!cache_decode && M > max_decode_batch_ && k_router_rows8_) {
            l0_.launch(k_router_rows8_, (uint32_t)((cfg_.num_experts + 7) / 8), (uint32_t)((M + 7) / 8), 1, 128, 1, 1,
                       d_router_in_, lw.router_proj, d_router_logits_, H, cfg_.num_experts, M);
            l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_logits_, lw.router_per_expert_scale, d_topk_ids_, d_topk_w_, cfg_.num_experts, cfg_.top_k);
        } else if (!cache_decode) {
            l0_.launch(k_router_gemv_, (uint32_t)((cfg_.num_experts + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       d_router_in_, lw.router_proj, d_router_logits_, H, cfg_.num_experts);
            l0_.ts_last_bf16(M, l, "router.bf16", cfg_.num_experts, H);
            l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_logits_, lw.router_per_expert_scale, d_topk_ids_, d_topk_w_, cfg_.num_experts, cfg_.top_k);
        }

        int P = M * cfg_.top_k;
        if (lw.exp_gate_up.is_exl3) {
            l0_.ts_project(M, l, "routed.exl3", [&] {
                auto bytes = [](const PackedMoE& e) { return exl3_weight_bytes(e.K, e.N, e.exl3_bits2); };
                return P * (bytes(lw.exp_gate_up) + bytes(lw.exp_exl3_up) + bytes(lw.exp_down));
            }, [&] { launch_exl3_moe(lw, M, force_w4a8); });
        } else if (cache_decode) {
            if (single_pass) {
                moe_cache_wait_loads();
                const auto& eg = lw.exp_gate_up;
                uint32_t gx = (uint32_t)((eg.N + 31) / 32);
                l0_.launch(k_moe128_, gx, (uint32_t)P, 1, 128, 1, 1,
                           d_moe_in_, signs_by_k_.at(eg.K), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                           d_slot_ids_, d_exp_gu_, eg.N, eg.K, eg.E, cfg_.top_k);
                l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                           d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);
                const auto& ed = lw.exp_down;
                uint32_t gx2 = (uint32_t)((ed.N + 31) / 32);
                int in_div_1 = 1;
                l0_.launch(k_moe64_, gx2, (uint32_t)P, 1, 128, 1, 1,
                           d_exp_act_, signs_by_k_.at(ed.K), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                           d_slot_ids_, d_exp_down_, ed.N, ed.K, ed.E, in_div_1);
            } else {
                moe_cache_decode_microbatched(lw, M);
            }
        } else if (cache_prefill) {
            moe_cache_prefill(lw, M);
        } else if (M <= max_decode_batch_ && !force_w4a8) {
            const auto& eg = lw.exp_gate_up;
            uint32_t gx = (uint32_t)((eg.N + 31) / 32);
            l0_.launch(k_moe128_, gx, (uint32_t)P, 1, 128, 1, 1,
                       d_moe_in_, signs_by_k_.at(eg.K), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_topk_ids_, d_exp_gu_, eg.N, eg.K, eg.E, cfg_.top_k);
            l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                       d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);
            const auto& ed = lw.exp_down;
            uint32_t gx2 = (uint32_t)((ed.N + 31) / 32);
            int in_div_1 = 1;
            l0_.launch(k_moe64_, gx2, (uint32_t)P, 1, 128, 1, 1,
                       d_exp_act_, signs_by_k_.at(ed.K), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_topk_ids_, d_exp_down_, ed.N, ed.K, ed.E, in_div_1);
        } else {
            // Grouped-by-expert W4A16 Digit-DPAS MoE (deduplicates expert reads for M=4..128!)
            int E = cfg_.num_experts;
            int B = E + 1;
            int rows32 = 16;
            int max_tiles = std::min(P, P / 16 + std::min(B, P));
            l0_.launch(k_moe_bzero_, (uint32_t)((B + 15) / 16), 1, 1, 16, 1, 1, d_moe_counts_, B);
            l0_.launch(k_moe_bcount_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, E, P);
            l0_.launch(k_moe_bscan_, 1, 1, 1, 256, 1, 1, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, B, rows32);
            l0_.launch(k_moe_bscatter_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1,
                       d_topk_ids_, d_moe_counts_, d_moe_perm_, E, P);

            const auto& eg = lw.exp_gate_up;
            l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_moe_in_, signs_by_k_.at(eg.K), d_moe_xi8_in_, d_moe_sx_in_, eg.K);
            l0_.launch(k_moe_i8_scatter_, (uint32_t)P, 1, 1, 128, 1, 1,
                       d_moe_xi8_in_, d_moe_sx_in_, d_moe_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
            l0_.launch(k_moe_dpas_bf16_, (uint32_t)max_tiles, (uint32_t)((eg.N + 127) / 128), 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, P, eg.N, eg.K, eg.E);

            l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                       d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);

            const auto& ed = lw.exp_down;
            int in_div_1 = 1;
            l0_.launch(k_moe_actq16_had64_, (uint32_t)P, 1, 1, 256, 1, 1,
                       d_exp_act_, signs_by_k_.at(ed.K), d_moe_perm_, d_moe_xi8_, d_moe_sx_, ed.K, in_div_1);
            l0_.launch(k_moe_dpas_bf16_, (uint32_t)max_tiles, (uint32_t)((ed.N + 127) / 128), 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_down_, P, ed.N, ed.K, ed.E);
        }
        l0_.launch(k_moe_reduce_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_exp_down_, d_topk_w_, d_moe_out_, H, cfg_.top_k);

        l0_.launch(k_post_ffn_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_mlp_out_, d_moe_out_, d_hidden_,
                   lw.post_ffn_norm_1, lw.post_ffn_norm_2, lw.post_ffn_norm, lw.layer_scalar,
                   d_hidden_, H, cfg_.rms_norm_eps);
        tap(l);
    }

    if (!compute_lm_head) return;

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hidden = (M <= max_decode_batch_)
                      ? d_hidden_
                      : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    l0_.launch(k_rmsnorm_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hidden, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    // E4B decode / verify: the XMX LM head for every M (rows are independent, so M = 1 and verify rows match).
    const bool lm_xmx_small = gemma4_use_xmx_lm_head(cfg_, attn_dec_xmx_, logits_ptr == nullptr || logits_ptr == d_logits_);
    const bool want_topk = (out_mode == 1 || out_mode == 2);
    void* lp_final = logits_ptr ? logits_ptr : d_logits_;
    if (lm_head_exl3_.is_exl3) {
        l0_.ts_project(M, -1, "lm_head.exl3", [&] { return exl3_parts_bytes(lm_head_exl3_.exl3_parts); },
                       [&] { launch_exl3_lm_head(d_norm_, lp_final, lm_M); });
        if (!want_topk) {
            l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_xmx_, (uint32_t)lm_M, 1, 256, 1, 1,
                       lp_final, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_xmx_);
            l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                       d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_xmx_);
        }
    } else if ((lm_M == 1 || m_inv) && !lm_xmx_small) {
        l0_.launch(k_lm_head_, (uint32_t)num_lm_wg_, 1, 1, 128, 1, 1,
                   d_norm_, embed_tokens_, lp_final, d_wg_max_val_, d_wg_max_idx_,
                   lm_M, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
        l0_.ts_last_bf16(M, -1, "lm_head.bf16", cfg_.vocab_size, H);
        if (!want_topk) {
            l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                       d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
        }
    } else {
        lp_final = d_logits_;
        uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
        uint32_t gy_xmx = (uint32_t)((lm_M + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
                   d_norm_, embed_tokens_, d_logits_, lm_M, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
        l0_.ts_last_bf16(M, -1, "lm_head.bf16", cfg_.vocab_size, H);
        if (!want_topk) {
            l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_xmx_, (uint32_t)lm_M, 1, 256, 1, 1,
                       d_logits_, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_xmx_);
            l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                       d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_xmx_);
        }
    }
    if (want_topk) {
        constexpr int K = GpuTop64Mass::K;
        constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   lp_final, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
        if (out_mode == 2 && !exl3_deferred_softcap()) {
            for (int r = 0; r < lm_M; ++r) {
                void* logits_row = static_cast<float*>(lp_final) + (size_t)r * (size_t)cfg_.vocab_size;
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

void Gemma4Engine::enqueue_slots_body(int n, const int* slot_ids, int ns_sliding, int ns_full, bool /*full_logits*/) {
    const int H = cfg_.hidden_size;
    if (embed_tokens_ != nullptr) {
        const float emb_scale = round_f32_to_bf16_f32(std::sqrt((float)H));
        l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)n, 1, 256, 1, 1,
                   embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);
    }
    const int P = cfg_.per_layer_input;
    if (P) gemma4_prepare_ple(*this, n);
    const bool fuse_dec = gemma4_use_decode_fusions(cfg_, dec_fuse_, dec_w4a8_, n, max_decode_slots_, false);
    auto fusable = [&](const Gemma4LayerWeights& w) {
        return !is_exl3_ && !xefitq_ && fuse_dec && w.qkv_proj.had_block == 128 && w.mlp_gate_up.had_block == 128 &&
               w.mlp_down.had_block == 128 && w.qkv_proj.K == H && w.mlp_gate_up.K == H &&
               w.mlp_down.K == cfg_.intermediate_size;
    };
    bool qkv_ready = false;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        const bool fuse_l = fusable(lw);
        if (fuse_l) {
            if (!qkv_ready) {
                l0_.launch(k_rmsnorm_actq16_, (uint32_t)n, 1, 1, 256, 1, 1,
                           d_hidden_, lw.input_layernorm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            }
            launch_dpas_preq(lw.qkv_proj, d_qkv_, n);
        } else {
            l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
            if (xefitq_) {
                xefitq_->launch_qkv(l0_, l, d_norm_, d_qkv_, n);
            } else {
                launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, n, false, false);
            }
        }
        qkv_ready = false;

        // Per-slot attention (M=1 per slot against slot's own KV cache; all heavy linears above/below are batched M=n).
        const int projected_kv_heads = (cfg_.kv_source[l] == l) ? lw.num_kv_heads : 0;
        const size_t q_dim = (size_t)cfg_.num_heads * (size_t)lw.head_dim;
        const size_t kv_dim = (size_t)projected_kv_heads * (size_t)lw.head_dim;
        const size_t row_stride_qkv = q_dim + (lw.k_eq_v ? kv_dim : (2u * kv_dim));
        for (int r = 0; r < n; ++r) {
            const int s = slot_ids[r];
            void* qkv_r = static_cast<uint16_t*>(d_qkv_) + (size_t)r * row_stride_qkv;
            void* q_r   = static_cast<uint16_t*>(d_q_) + (size_t)r * q_dim;
            void* out_r = static_cast<uint16_t*>(d_attn_out_) + (size_t)r * q_dim;
            void* pos_r = static_cast<int*>(d_positions_) + r;
            launch_layer_attn(lw, l, qkv_r, q_r, pos_r, out_r,
                              lw.slot_k[(size_t)s], lw.slot_v[(size_t)s], lw.slot_u_scales[(size_t)s],
                              1, ns_sliding, ns_full, false);
        }

        if (xefitq_) {
            xefitq_->launch_o(l0_, l, d_attn_out_, d_o_out_, n, H);
        } else {
            launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, n, false, false);
        }

        if (fuse_l) {
            l0_.launch(k_add_rmsnorm_actq16_, (uint32_t)n, 1, 1, 256, 1, 1,
                       d_o_out_, lw.post_attention_layernorm, d_hidden_, lw.post_attention_layernorm, 0,
                       lw.pre_ffn_norm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            launch_dpas_preq(lw.mlp_gate_up, d_mlp_gu_, n);
            const uint32_t gelu_gx = ((cfg_.intermediate_size & 7) == 0)
                ? (uint32_t)(((cfg_.intermediate_size >> 3) + 255) / 256)
                : (uint32_t)((cfg_.intermediate_size + 255) / 256);
            l0_.launch(k_gelu_mul_, gelu_gx, (uint32_t)n, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
            launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, n, false, false);
        } else {
            l0_.launch(k_rmsnorm_add_, (uint32_t)n, 1, 1, 256, 1, 1,
                       d_o_out_, lw.post_attention_layernorm, d_hidden_, d_hidden_, H, cfg_.rms_norm_eps);
        }

        if (!cfg_.enable_moe) {
            if (!fuse_l) {
                l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
                           d_hidden_, lw.pre_ffn_norm, d_norm_, H, cfg_.rms_norm_eps);
                if (xefitq_) {
                    xefitq_->launch_mlp_gate_up(l0_, l, d_norm_, d_mlp_gu_, n, mlp_inter_stride_);
                } else {
                    launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, n, false, false);
                }
                const uint32_t gelu_gx = ((mlp_inter_stride_ & 7) == 0)
                    ? (uint32_t)(((mlp_inter_stride_ >> 3) + 255) / 256)
                    : (uint32_t)((mlp_inter_stride_ + 255) / 256);
                l0_.launch(k_gelu_mul_, gelu_gx, (uint32_t)n, 1, 256, 1, 1,
                           d_mlp_gu_, d_mlp_act_, mlp_inter_stride_);
                if (xefitq_) {
                    xefitq_->launch_down(l0_, l, d_mlp_act_, d_mlp_out_, n, H);
                } else {
                    launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, n, false, false);
                }
            }
            void* norm = lw.post_ffn_norm;
            if (P) {
                l0_.launch(k_rmsnorm_add_, (uint32_t)n, 1, 1, 256, 1, 1,
                           d_mlp_out_, lw.post_ffn_norm, d_hidden_, d_hidden_, H, cfg_.rms_norm_eps);
                launch_ple_project(d_hidden_, lw.ple_gate, d_ple_gate_, n, H, P, 1.0f);
                l0_.launch(k_ple_gate_, 1, (uint32_t)n, 1, 256, 1, 1, d_ple_gate_, d_ple_inputs_, l, cfg_.num_layers);
                launch_ple_project(d_ple_gate_, lw.ple_projection, d_mlp_out_, n, P, H, 1.0f);
                norm = lw.ple_norm;
            }
            if (fuse_l && l + 1 < cfg_.num_layers && fusable(layers_[l + 1])) {
                l0_.launch(k_add_rmsnorm_actq16_, (uint32_t)n, 1, 1, 256, 1, 1,
                           d_mlp_out_, norm, d_hidden_, lw.layer_scalar, 1,
                           layers_[l + 1].input_layernorm, signs_by_k_.at(H), d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
                qkv_ready = true;
            } else {
                l0_.launch(k_dense_post_ffn_, (uint32_t)n, 1, 1, 256, 1, 1,
                           d_mlp_out_, norm, d_hidden_, lw.layer_scalar, d_hidden_, H, cfg_.rms_norm_eps);
            }
            continue;
        }

        // MoE multi-slot path (resident experts; cache mode rejected for num_slots_ > 1).
        l0_.launch(k_pre_ffn_triple_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_hidden_, lw.pre_ffn_norm, lw.pre_ffn_norm_2, lw.router_scale,
                   d_norm_, d_moe_in_, d_router_in_, H, cfg_.rms_norm_eps);
        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, n, false, false);
        const uint32_t gelu_gx_m = ((mlp_inter_stride_ & 7) == 0)
            ? (uint32_t)(((mlp_inter_stride_ >> 3) + 255) / 256)
            : (uint32_t)((mlp_inter_stride_ + 255) / 256);
        l0_.launch(k_gelu_mul_, gelu_gx_m, (uint32_t)n, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, mlp_inter_stride_);
        launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, n, false, false);
        l0_.launch(k_router_gemv_, (uint32_t)((cfg_.num_experts + 7) / 8), (uint32_t)n, 1, 128, 1, 1,
                   d_router_in_, lw.router_proj, d_router_logits_, H, cfg_.num_experts);
        l0_.launch(k_router_topk_, (uint32_t)n, 1, 1, 128, 1, 1,
                   d_router_logits_, lw.router_per_expert_scale, d_topk_ids_, d_topk_w_, cfg_.num_experts, cfg_.top_k);
        const int P_moe = n * cfg_.top_k;
        if (lw.exp_gate_up.is_exl3) {
            launch_exl3_moe(lw, n, n > max_decode_batch_);
        } else {
            const auto& eg = lw.exp_gate_up;
            l0_.launch(k_moe128_, (uint32_t)((eg.N + 31) / 32), (uint32_t)P_moe, 1, 128, 1, 1,
                       d_moe_in_, signs_by_k_.at(eg.K), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_topk_ids_, d_exp_gu_, eg.N, eg.K, eg.E, cfg_.top_k);
            l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P_moe, 1, 256, 1, 1,
                       d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);
            const auto& ed = lw.exp_down;
            int in_div_1 = 1;
            l0_.launch(k_moe64_, (uint32_t)((ed.N + 31) / 32), (uint32_t)P_moe, 1, 128, 1, 1,
                       d_exp_act_, signs_by_k_.at(ed.K), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_topk_ids_, d_exp_down_, ed.N, ed.K, ed.E, in_div_1);
        }
        l0_.launch(k_moe_reduce_, (uint32_t)((H + 255) / 256), (uint32_t)n, 1, 256, 1, 1,
                   d_exp_down_, d_topk_w_, d_moe_out_, H, cfg_.top_k);
        l0_.launch(k_post_ffn_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_mlp_out_, d_moe_out_, d_hidden_,
                   lw.post_ffn_norm_1, lw.post_ffn_norm_2, lw.post_ffn_norm, lw.layer_scalar,
                   d_hidden_, H, cfg_.rms_norm_eps);
    }

    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_hidden_, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    if (lm_head_exl3_.is_exl3) {
        launch_exl3_lm_head(d_norm_, d_logits_, n);
    } else {
        const uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
        const uint32_t gy_xmx = (uint32_t)((n + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
                   d_norm_, embed_tokens_, d_logits_, n, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
    }
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_xmx_, (uint32_t)n, 1, 256, 1, 1,
               d_logits_, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_xmx_);
    l0_.launch(k_argmax_s2_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_xmx_);
}

ze_command_list_handle_t Gemma4Engine::get_or_record_slots_graph(int n, const int* slot_ids, int bucket) {
    std::vector<int> key;
    key.reserve((size_t)n + 2);
    key.push_back(bucket);
    key.push_back(n);
    for (int i = 0; i < n; ++i) key.push_back(slot_ids[i]);
    auto it = slot_graphs_.find(key);
    if (it != slot_graphs_.end()) return it->second;
    // Bound the recorded-list cache on long-lived servers with shifting active slot sets.
    if (slot_graphs_.size() >= 256) {
        for (auto& [k, cl] : slot_graphs_) if (cl) l0_.destroy_recorded(cl);
        slot_graphs_.clear();
    }
    const auto shape = gemma4_decode_split_shape_for_bucket(bucket);
    auto cl = l0_.begin_record();
    try {
        if (embed_tokens_ == nullptr) {
            l0_.h2d(d_hidden_, h_graph_embed_, (size_t)n * (size_t)cfg_.hidden_size * sizeof(uint16_t));
            if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)n * sizeof(int));
        } else {
            l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)n * sizeof(int));
        }
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)n * sizeof(int));
        enqueue_slots_body(n, slot_ids, shape.ns_sliding, shape.ns_full, false);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)n * sizeof(int));
        l0_.end_record(cl);
    } catch (...) {
        l0_.abort_record();
        try { l0_.destroy_recorded(cl); } catch (...) {}
        throw;
    }
    slot_graphs_.emplace(std::move(key), cl);
    return cl;
}

void Gemma4Engine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                                int* out_next_tokens, bool compute_lm_head,
                                float* dump_last_logits) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Fail-closed: Gemma4Engine::prefill_slot slot out of range");
    }
    if (slot == 0) {
        forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, false, false, false);
        return;
    }
    eval_prefill_rows_ = 0;
    invalidate_m1_sample_cache();
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("prefill_slot M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) throw std::runtime_error("Token ID out of range");
        if (positions[i] < 0 || positions[i] >= max_seq_) throw std::runtime_error("Position out of range");
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in prefill_slot must be contiguous and increasing");
        }
    }
    const int max_pos = positions[M - 1];
    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }
    if (embed_tokens_ == nullptr) {
        const int eslot = embed_ring_idx_++ & 7;
        if (embed_ring_idx_ % 8 == 0) l0_.sync();
        uint16_t* he = h_prefill_embed_ + (size_t)eslot * (size_t)max_batch_ * (size_t)cfg_.hidden_size;
        fill_host_embed_rows(tok_ids, M, he);
        l0_.h2d(d_hidden_, he, (size_t)M * (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    }
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));
    const auto split_shape = gemma4_decode_split_shape(max_pos);
    const int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;
    imm_dirty_ = true;
    enqueue_step_body(M, split_shape.ns_sliding, split_shape.ns_full, compute_lm_head, logits_ptr,
                      false, false, 0, 0.0f, slot);
    if (!compute_lm_head) return;
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (dump_last_logits != nullptr) {
        l0_.d2h(dump_last_logits,
                static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (dump_last_logits != nullptr && lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
        gemma4_apply_logit_softcap(dump_last_logits, (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
    }
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

void Gemma4Engine::decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                                const int* positions, int* out_next_tokens,
                                float* dump_all_logits) {
    invalidate_m1_sample_cache();
    if (num_active < 1 || num_active > num_slots_ || num_active > max_decode_slots_) {
        throw std::runtime_error("Fail-closed: Gemma4Engine::decode_slots num_active out of range");
    }
    int max_pos = 0;
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) throw std::runtime_error("decode_slots invalid slot_id");
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) throw std::runtime_error("decode_slots token ID out of range");
        if (positions[i] < 0 || positions[i] >= max_seq_) throw std::runtime_error("decode_slots position out of range");
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    const int bucket = decode_bucket(max_pos);
    if (use_graph_replay_ && dump_all_logits == nullptr) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t cl = (num_active == 1 && slot_ids[0] == 0)
                                          ? graph_m1_[bucket]
                                          : get_or_record_slots_graph(num_active, slot_ids, bucket);
        for (int i = 0; i < num_active; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        if (embed_tokens_ == nullptr) fill_host_embed_rows(tok_ids, num_active, h_graph_embed_);
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        return;
    }
    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < num_active; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }
    if (embed_tokens_ == nullptr) {
        const int eslot = embed_ring_idx_++ & 7;
        if (embed_ring_idx_ % 8 == 0) l0_.sync();
        uint16_t* he = h_prefill_embed_ + (size_t)eslot * (size_t)max_batch_ * (size_t)cfg_.hidden_size;
        fill_host_embed_rows(tok_ids, num_active, he);
        l0_.h2d(d_hidden_, he, (size_t)num_active * (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, ht, (size_t)num_active * sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, ht, (size_t)num_active * sizeof(int));
    }
    l0_.h2d(d_positions_, hp, (size_t)num_active * sizeof(int));
    const auto shape = gemma4_decode_split_shape_for_bucket(bucket);
    imm_dirty_ = true;
    enqueue_slots_body(num_active, slot_ids, shape.ns_sliding, shape.ns_full, dump_all_logits != nullptr);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)num_active * sizeof(int));
    if (dump_all_logits != nullptr) {
        l0_.d2h(dump_all_logits, d_logits_, (size_t)num_active * (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (dump_all_logits != nullptr && lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
        gemma4_apply_logit_softcap(dump_all_logits, (size_t)num_active * (size_t)cfg_.vocab_size,
                                   cfg_.final_logit_softcapping);
    }
    if (out_next_tokens) {
        for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Gemma4Engine::enable_dflash_taps(const std::vector<int>& layer_ids) {
    if (n_taps_ > 0) throw std::runtime_error("Gemma4 enable_dflash_taps called twice");
    if (moe_slots_ > 0) throw std::runtime_error("Fail-closed: DFlash taps cannot run with the Gemma-4 MoE expert cache");
    if (layer_ids.empty()) throw std::runtime_error("Gemma4 enable_dflash_taps needs at least one layer");
    if (embed_tokens_ == nullptr && !h_embed_tokens_.empty()) {
        // Upload host-resident embed_tokens on demand so DFlash can read target_.embed_tokens_.
        const size_t emb_bytes = h_embed_tokens_.size() * sizeof(uint16_t);
        l0_.check_vram_budget(emb_bytes, "Gemma4 EXL3 GPU embed_tokens for DFlash");
        embed_tokens_ = l0_.alloc_device(emb_bytes, 64);
        l0_.h2d(embed_tokens_, h_embed_tokens_.data(), emb_bytes);
        l0_.sync();
        h_embed_tokens_.clear();
        h_embed_tokens_.shrink_to_fit();
    }
    tap_slot_.assign(cfg_.num_layers, -1);
    for (size_t i = 0; i < layer_ids.size(); ++i) {
        const int L = layer_ids[i];
        if (L < 0 || L >= cfg_.num_layers) throw std::runtime_error("Gemma4 DFlash tap layer " + std::to_string(L) + " out of range");
        if (tap_slot_[L] >= 0) throw std::runtime_error("Gemma4 DFlash tap layer " + std::to_string(L) + " listed twice");
        tap_slot_[L] = (int)i;
    }
    const size_t bytes = layer_ids.size() * (size_t)max_batch_ * cfg_.hidden_size * 2;
    l0_.check_vram_budget(bytes, "Gemma4 DFlash tap buffer");
    d_tap_buf_ = l0_.alloc_device(bytes, 64);
    l0_.memset_zero(d_tap_buf_, bytes);
    l0_.sync();
    n_taps_ = (int)layer_ids.size();
    // The step graphs were recorded without the tap copies: record them again (verify graphs record lazily).
    invalidate_m1_sample_cache();
    for (auto& cl : graph_m1_) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& cl : graph_m1_topk_) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
    graph_m1_mass_temp_ = 0.0f;
    for (auto& row : graph_verify_) for (auto& cl : row) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& row : graph_verify_inv_) for (auto& cl : row) { l0_.destroy_recorded(cl); cl = nullptr; }
    if (use_graph_replay_) record_m1_graphs();
    l0_.sync();
    imm_dirty_ = false;
}

void Gemma4Engine::record_m1_graphs() {
    for (int b = 0; b < 6; ++b) {
        const auto shape = gemma4_decode_split_shape_for_bucket(b);
        auto cl = l0_.begin_record();
        if (embed_tokens_ == nullptr) {
            l0_.h2d(d_hidden_, h_graph_embed_, (size_t)cfg_.hidden_size * sizeof(uint16_t));
            if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
        } else {
            l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
        }
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, shape.ns_sliding, shape.ns_full, true, d_logits_, false);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

ze_command_list_handle_t Gemma4Engine::get_or_record_m1_topk_graph(int bucket) {
    if (graph_m1_topk_[bucket] != nullptr) return graph_m1_topk_[bucket];
    const auto shape = gemma4_decode_split_shape_for_bucket(bucket);
    auto cl = l0_.begin_record();
    if (embed_tokens_ == nullptr) {
        l0_.h2d(d_hidden_, h_graph_embed_, (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
    }
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, shape.ns_sliding, shape.ns_full, true, d_logits_, false, false, /*out_mode=*/1, 0.0f);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.end_record(cl);
    graph_m1_topk_[bucket] = cl;
    return cl;
}

ze_command_list_handle_t Gemma4Engine::get_or_record_m1_mass_graph(int bucket, float temperature) {
    if (graph_m1_mass_temp_ != temperature) {
        for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
        graph_m1_mass_temp_ = temperature;
    }
    if (graph_m1_mass_[bucket] != nullptr) return graph_m1_mass_[bucket];
    const auto shape = gemma4_decode_split_shape_for_bucket(bucket);
    auto cl = l0_.begin_record();
    if (embed_tokens_ == nullptr) {
        l0_.h2d(d_hidden_, h_graph_embed_, (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, h_graph_tok_, sizeof(int));
    }
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, shape.ns_sliding, shape.ns_full, true, d_logits_, false, false, /*out_mode=*/2, temperature);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     2 * sizeof(float));
    l0_.end_record(cl);
    graph_m1_mass_[bucket] = cl;
    return cl;
}

void Gemma4Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                 int* out_next_tokens, bool compute_lm_head,
                                 float* dump_last_logits, bool force_prefill_w4a8, bool m_invariant,
                                 bool compute_topk) {
    eval_prefill_rows_ = 0;
    invalidate_m1_sample_cache();
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("forward_batch M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    // P0-1: strict fail-closed bounds validation on every token ID and KV position!
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in linear forward_batch must be contiguous and increasing");
        }
    }

    // ULTRA-FAST PATH: M=1 decode via pre-recorded Level-Zero Graph Replay (ZERO CPU kernel dispatch!)
    const bool bypass_graph_for_ts = (l0_.ts_enabled_ && ts_decode_);
    if (use_graph_replay_ && !bypass_graph_for_ts && M == 1 && compute_lm_head && !force_prefill_w4a8) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int p = positions[0];
        int b = decode_bucket(p);
        h_graph_tok_[0] = tok_ids[0];
        h_graph_pos_[0] = p;
        if (embed_tokens_ == nullptr) fill_host_embed_rows(tok_ids, 1, h_graph_embed_);
        const bool topk_ok = (dump_last_logits == nullptr) && (cfg_.vocab_size <= 128 * 256 * 12);
        int mode = 0;
        if (topk_ok) {
            if (m1_sample_hint_ == 2 && m1_mass_hint_temp_ > 0.0f && !exl3_deferred_softcap()) mode = 2;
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
            if (lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
                gemma4_apply_logit_softcap(dump_last_logits, (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
            }
        }
        return;
    }
    if (use_graph_replay_ && !bypass_graph_for_ts && M >= 2 && M <= max_decode_batch_ && compute_lm_head && !force_prefill_w4a8) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int pmax = positions[M - 1];
        int b = decode_bucket(pmax);
        ze_command_list_handle_t cl = get_or_record_verify_graph(M, b, m_invariant);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        if (embed_tokens_ == nullptr) fill_host_embed_rows(tok_ids, M, h_graph_embed_);
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits,
                    static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
            if (lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
                gemma4_apply_logit_softcap(dump_last_logits, (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
            }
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

    if (embed_tokens_ == nullptr) {
        const int eslot = embed_ring_idx_++ & 7;
        if (embed_ring_idx_ % 8 == 0) l0_.sync();
        uint16_t* he = h_prefill_embed_ + (size_t)eslot * (size_t)max_batch_ * (size_t)cfg_.hidden_size;
        fill_host_embed_rows(tok_ids, M, he);
        l0_.h2d(d_hidden_, he, (size_t)M * (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    }
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    const auto split_shape = gemma4_decode_split_shape(max_pos);
    const int ns_sl = split_shape.ns_sliding;
    const int ns_fl = split_shape.ns_full;

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;

    imm_dirty_ = true;
    // XE_SERVE_TS_PROFILE=1: per-kernel GPU time of each prefill chunk (as in the Qwen4 engine).
    const bool ts_prof = l0_.ts_enabled_ && (M > max_decode_batch_ || ts_decode_);
    auto t_ts0 = std::chrono::steady_clock::now();
    if (ts_prof) l0_.ts_begin();
    enqueue_step_body(M, ns_sl, ns_fl, compute_lm_head, logits_ptr, force_prefill_w4a8, m_invariant);
    if (ts_prof) {
        l0_.sync();
        imm_dirty_ = false;
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "gemma4 M=%d pos0=%d", M, positions[0]);
        l0_.ts_dump(tag, wms);
    }

    if (!compute_lm_head) {
        if (!m_invariant) eval_prefill_rows_ = M;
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
    if (dump_last_logits != nullptr && lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
        gemma4_apply_logit_softcap(dump_last_logits, (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
    }
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

void Gemma4Engine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    invalidate_m1_sample_cache();
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest compute_lm_head=false forward");
    }
    if (rows > max_decode_batch_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    const int H = cfg_.hidden_size;
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)row0 * H;
    l0_.launch(k_rmsnorm_, (uint32_t)rows, 1, 1, 256, 1, 1,
               hid, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    if (lm_head_exl3_.is_exl3) {
        launch_exl3_lm_head(d_norm_, d_logits_, rows);
    } else if (rows == 1 && !gemma4_use_xmx_lm_head(cfg_, attn_dec_xmx_, true)) {
        l0_.launch(k_lm_head_, (uint32_t)num_lm_wg_, 1, 1, 128, 1, 1,
                   d_norm_, embed_tokens_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                   rows, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
    } else {
        uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
        uint32_t gy_xmx = (uint32_t)((rows + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
                   d_norm_, embed_tokens_, d_logits_, rows, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
    }
    l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
    if (lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
        gemma4_apply_logit_softcap(dst, (size_t)rows * (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
    }
}

ze_command_list_handle_t Gemma4Engine::get_or_record_verify_graph(int M, int bucket, bool m_inv) {
    ze_command_list_handle_t& slot = m_inv ? graph_verify_inv_[M][bucket] : graph_verify_[M][bucket];
    if (slot != nullptr) return slot;
    const auto shape = gemma4_decode_split_shape_for_bucket(bucket);
    auto cl = l0_.begin_record();
    if (embed_tokens_ == nullptr) {
        l0_.h2d(d_hidden_, h_graph_embed_, (size_t)M * (size_t)cfg_.hidden_size * sizeof(uint16_t));
        if (cfg_.per_layer_input) l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
    } else {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
    }
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
    enqueue_step_body(M, shape.ns_sliding, shape.ns_full, true, d_logits_, false, m_inv);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
    l0_.end_record(cl);
    slot = cl;
    return cl;
}

void Gemma4Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > decode_rows_ || K < 1 || K > 64) {
        throw std::runtime_error("Gemma4 read_topk_logits invalid rows/K");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    if (rows == 1 && m1_topk_ready_) {
        m1_topk_consumed_ = true;
        std::memcpy(out_val, h_topk_val_, (size_t)K * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)K * sizeof(int));
        if (exl3_deferred_softcap()) {
            gemma4_apply_logit_softcap(out_val, (size_t)K, cfg_.final_logit_softcapping);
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
    if (exl3_deferred_softcap()) {
        gemma4_apply_logit_softcap(out_val, (size_t)rows * (size_t)K, cfg_.final_logit_softcapping);
    }
}

void Gemma4Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    if (exl3_deferred_softcap()) {
        throw std::runtime_error("Fail-closed: Gemma4 GPU logit mass requires in-kernel softcap");
    }
    constexpr int K = GpuTop64Mass::K;
    if (m1_mass_ready_ && m1_mass_ready_temp_ == temperature) {
        m1_topk_consumed_ = true;
        std::memcpy(out.val, h_topk_val_, K * sizeof(float));
        std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
        out.mass        = h_mass_[0];
        out.row_has_nan = h_mass_[1] != 0.0f;
        return;
    }
    if (use_graph_replay_ && temperature > 0.0f) {
        m1_sample_hint_ = 2;
        m1_mass_hint_temp_ = temperature;
    }
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool reuse_topk = m1_topk_ready_;
    if (!reuse_topk) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
    } else {
        m1_topk_consumed_ = true;
    }
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               d_logits_, d_topk_val_, d_mass_part_, cfg_.vocab_size, temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_mass_part_, d_mass_, num_wg);
    if (!reuse_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
    }
    l0_.d2h(h_mass_, d_mass_, 2 * sizeof(float));
    l0_.sync();
    std::memcpy(out.val, h_topk_val_, K * sizeof(float));
    std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
    out.mass        = h_mass_[0];
    out.row_has_nan = h_mass_[1] != 0.0f;
}

} // namespace xe2
