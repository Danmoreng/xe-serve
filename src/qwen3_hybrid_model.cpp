// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen3_hybrid_model.hpp"
#include "host_util.hpp"
#include "loader_common.hpp"
#include "vram_reserve.hpp"
#include "qwen3_exl3.hpp"
#include "int8_vnni_upload.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "qwen4_i8_tiers.hpp"
#include "qwen4_topk_merge.hpp"
#include "sampler.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace xe2 {

namespace {

uint16_t* row_ptr(void* base, int row, int width) {
    return static_cast<uint16_t*>(base) + (size_t)row * width;
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct StagingBuf {
    L0Runtime& l0;
    SafetensorsStore::H2DStream& stream;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& l0_, size_t init_cap, SafetensorsStore::H2DStream& stream_) : l0(l0_), stream(stream_), cap(init_cap) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(cap, 64));
    }
    void ensure(size_t need) {
        if (need <= cap) return;
        ptr = static_cast<uint8_t*>(l0.alloc_host(need, 64));
        cap = need;
    }
};

void* upload_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems,
                  SafetensorsStore::H2DStream* stream = nullptr) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 2) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (stream) stream->upload(st, tv, dev);
    else st.h2d_from_tensor(l0, tv, dev);
    return dev;
}

// BF16 device buffer from a BF16 or F32 tensor. Qwen3.5-0.8B/2B/4B/9B store the GDN output norm weight
// (linear_attn.norm.weight) in F32 (mamba_ssm_dtype=float32), Qwen3.8-27B in BF16; the kernels read BF16.
// F32 is rounded to nearest even, the same value a BF16 export of the checkpoint would hold.
void* upload_as_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (tv.dtype == "BF16") return upload_bf16(l0, st, name, expected_elems);
    if (tv.dtype != "F32") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16 or F32, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 4) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    std::vector<uint16_t> tmp(expected_elems);
    for (size_t i = 0; i < expected_elems; ++i) {
        float f;
        std::memcpy(&f, tv.data + i * 4, 4);
        if (!std::isfinite(f)) throw std::runtime_error("Fail-closed non-finite value in " + name);
        tmp[i] = f32_to_bf16_rn(f);
    }
    void* dev = l0.alloc_device(expected_elems * 2, 64);
    l0.h2d(dev, tmp.data(), expected_elems * 2);
    l0.sync();
    return dev;
}

// Uploads the given row ranges of a row-major [total_rows, row_elems] BF16 tensor, concatenated in order.
void* upload_bf16_rows(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                       size_t total_rows, size_t row_elems, const std::vector<Q3Range>& rows) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16" || tv.nbytes != total_rows * row_elems * 2) {
        throw std::runtime_error("Fail-closed dtype/size mismatch for " + name + " (expected BF16)");
    }
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
    std::vector<uint16_t> buf;
    for (const auto& r : rows) {
        buf.insert(buf.end(), src + (size_t)r.begin * row_elems, src + (size_t)(r.begin + r.count) * row_elems);
    }
    void* dev = l0.alloc_device(buf.size() * 2, 64);
    l0.h2d(dev, buf.data(), buf.size() * 2);
    l0.sync();
    return dev;
}

// FP32 device copy of elements `part` of a [total] FP32/BF16 vector.
void* upload_f32_range(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                       size_t total, const Q3Range& part) {
    const auto& tv = st.get(name);
    std::vector<float> tmp((size_t)part.count);
    if (tv.dtype == "F32" && tv.nbytes == total * 4) {
        std::memcpy(tmp.data(), tv.data + (size_t)part.begin * 4, tmp.size() * 4);
    } else if (tv.dtype == "BF16" && tv.nbytes == total * 2) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32_host(src[(size_t)part.begin + i]);
    } else {
        throw std::runtime_error("Fail-closed dtype/size mismatch for " + name);
    }
    void* dev = l0.alloc_device(tmp.size() * sizeof(float), 64);
    l0.h2d(dev, tmp.data(), tmp.size() * sizeof(float));
    l0.sync();
    return dev;
}

struct Q3ModMeta {
    int N = 0;
    int K = 0;
    int had_block = 128;
    int bits = 4;
    int group_size = 16;
    bool has_bias_corr = false;
};

static std::string strip_model_prefix(const std::string& pfx) {
    if (pfx.rfind("model.language_model.", 0) == 0) return pfx.substr(21);
    if (pfx.rfind("model.", 0) == 0) return pfx.substr(6);
    return pfx;
}

// Loads the side-by-side concatenation of `prefixes` ([K inputs] x [expected_N outputs]). A TP rank keeps only the
// output columns `cols` (empty = all) or the input slice `k_slice` (count 0 = all); only the rank that owns input 0
// keeps bias_corr, so the all-reduce adds it once.
Q3PackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                                 const std::vector<std::string>& prefixes, int default_had_block,
                                 int expected_K, int expected_N, int default_bits,
                                 const std::unordered_map<std::string, Q3ModMeta>& manifest,
                                 std::vector<Q3Range> cols = {}, Q3Range k_slice = {},
                                 const std::vector<int>& part_n = {}) {
    // part_n: the global output width of each prefix from the model config. A fused projection only checks its total
    // otherwise, so two parts with shifted widths but the right sum would load with misplaced head boundaries.
    if (!part_n.empty()) {
        int sum = 0;
        for (int n : part_n) sum += n;
        if (part_n.size() != prefixes.size() || sum != expected_N) {
            throw std::runtime_error("Internal error: per-part widths do not add up for " + prefixes[0]);
        }
    }
    size_t part_i = 0;
    auto check_part_n = [&](const std::string& pfx, size_t i, int pn) {
        if (!part_n.empty() && pn != part_n[i]) {
            throw std::runtime_error("Fail-closed " + pfx + " has N=" + std::to_string(pn) + ", the model config needs " +
                                     std::to_string(part_n[i]));
        }
    };
    int K = expected_K;
    int N_tot = 0;
    int bits = -1;
    int had_block = -1;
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
        const size_t pi = part_i++;
        std::string mkey = strip_model_prefix(pfx);
        int part_bits = default_bits;
        int part_hb = default_had_block;
        const Q3ModMeta* meta = nullptr;
        auto it = manifest.find(mkey);
        if (it != manifest.end()) {
            meta = &it->second;
            part_bits = meta->bits;
            part_hb = meta->had_block;
            if (meta->K != expected_K) {
                throw std::runtime_error("Fail-closed manifest K mismatch for " + pfx);
            }
        } else if (default_bits == 0) {
            throw std::runtime_error("Fail-closed xebit_mixed/1 missing quantized_modules entry for " + mkey);
        }
        if (part_bits != 3 && part_bits != 4 && part_bits != 8) {
            throw std::runtime_error("Fail-closed unsupported bits=" + std::to_string(part_bits) + " for " + pfx);
        }
        if (bits < 0) bits = part_bits;
        else if (bits != part_bits) {
            throw std::runtime_error("Fail-closed mixed bit-width inside fused projection group at " + pfx);
        }
        if (had_block < 0) had_block = part_hb;
        else if (had_block != part_hb) {
            throw std::runtime_error("Fail-closed mismatched had_block inside fused projection group at " + pfx);
        }
        if (K % had_block != 0 || K % 64 != 0) {
            throw std::runtime_error("Fail-closed K not divisible by had_block/64 for " + pfx);
        }

        if (part_bits == 8) {
            if (meta == nullptr || meta->N <= 0) {
                throw std::runtime_error("Fail-closed int8_had128 requires a quantized_modules entry with shape for " + pfx);
            }
            if (part_hb != 128 || meta->group_size != 0) {
                throw std::runtime_error("Fail-closed Qwen3 INT8 linear requires int8_had128 (group_size=0, had_block=128) for " + pfx);
            }
            if (K % 128 != 0) {
                throw std::runtime_error("Fail-closed Qwen3 int8_had128 requires K % 128 == 0 for " + pfx);
            }
            for (const char* bad : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) {
                if (st.has(pfx + bad)) {
                    throw std::runtime_error("Fail-closed conflicting tensor " + pfx + bad + " alongside int8_had128 storage");
                }
            }
            if (meta->has_bias_corr) {
                throw std::runtime_error("Fail-closed int8_had128 forbids bias_corr on " + pfx);
            }
            const auto& w = st.get(pfx + ".i8_weight");
            const auto& s = st.get(pfx + ".i8_scale");
            if (w.shape.size() != 2 || w.shape[0] <= 0) {
                throw std::runtime_error("Fail-closed invalid i8_weight shape for " + pfx);
            }
            int pn = (int)w.shape[0];
            if (meta->N != pn) {
                throw std::runtime_error("Fail-closed manifest N mismatch for " + pfx);
            }
            check_part_n(pfx, pi, pn);
            if (pn < 16 || (pn % 16 != 0)) {
                throw std::runtime_error("Fail-closed N must be >= 16 and divisible by 16 for " + pfx);
            }
            const std::string verr = i8tiers::i8_validate_module(
                i8tiers::Meta{0, 128},
                i8tiers::TensorInfo{w.dtype, w.shape, w.nbytes},
                i8tiers::TensorInfo{s.dtype, s.shape, s.nbytes},
                false, 0, K, pn);
            if (!verr.empty()) {
                throw std::runtime_error("Fail-closed " + pfx + ": " + verr);
            }
            const float* sp = reinterpret_cast<const float*>(s.data);
            for (int r = 0; r < pn; ++r) {
                if (!std::isfinite(sp[r]) || sp[r] < 0.0f) {
                    throw std::runtime_error("Fail-closed non-finite or negative i8_scale in " + pfx);
                }
            }
            N_tot += pn;
            parts.push_back({&w, nullptr, &s, nullptr, pn});
            continue;
        }

        if (st.has(pfx + ".i8_weight") || st.has(pfx + ".i8_scale")) {
            throw std::runtime_error("Fail-closed conflicting .i8_weight/.i8_scale on 3/4-bit module " + pfx);
        }
        const auto& q = st.get(pfx + ".q_pack");
        const auto& u = st.get(pfx + ".u_pack");
        const auto& d = st.get(pfx + ".d_row");
        if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0) {
            throw std::runtime_error("Fail-closed invalid q_pack format for " + pfx);
        }
        int pn = (int)q.shape[1];
        if (meta && meta->N != pn) {
            throw std::runtime_error("Fail-closed manifest N mismatch for " + pfx);
        }
        check_part_n(pfx, pi, pn);
        if (pn < 16 || (pn % 16 != 0)) {
            throw std::runtime_error("Fail-closed N must be >= 16 and divisible by 16 for " + pfx);
        }
        int q_rows_exp = (bits == 3) ? (3 * (K / 32)) : (K / 8);
        check_tensor(q, pfx + ".q_pack", "I32", {q_rows_exp, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {K / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});

        bool has_bc = st.has(pfx + ".bias_corr");
        if (meta && meta->has_bias_corr != has_bc) {
            throw std::runtime_error("Fail-closed manifest bias_corr mismatch for " + pfx);
        }
        const TensorView* bc = nullptr;
        if (has_bc) {
            bc = &st.get(pfx + ".bias_corr");
            check_tensor(*bc, pfx + ".bias_corr", "F32", {pn});
            any_bc = true;
        }
        N_tot += pn;
        parts.push_back({&q, &u, &d, bc, pn});
    }
    if (N_tot != expected_N) {
        throw std::runtime_error("Fail-closed N mismatch in " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) +
                                 ", got " + std::to_string(N_tot));
    }

    if (k_slice.count == 0) k_slice = {0, K};
    if (cols.empty()) cols = {{0, N_tot}};
    // Block Hadamard rotation: a K slice is only self-contained when it is aligned to the block.
    if (k_slice.count != K && (k_slice.begin % 128 != 0 || k_slice.count % 128 != 0)) {
        throw std::runtime_error("Fail-closed K slice is not 128-aligned for " + prefixes[0]);
    }
    const int n_out = q3_range_total(cols);
    if (n_out % 16 != 0) throw std::runtime_error("Fail-closed sliced N is not divisible by 16 for " + prefixes[0]);
    const bool whole = (k_slice.begin == 0 && k_slice.count == K && cols.size() == 1 && n_out == N_tot);
    const bool keep_bc = any_bc && k_slice.begin == 0;

    if (bits == 8) {
        if (k_slice.begin % 128 != 0 || k_slice.count % 128 != 0) {
            throw std::runtime_error("Fail-closed int8_had128 K slice is not 128-aligned for " + prefixes[0]);
        }
        std::vector<int8_t> w_rm((size_t)n_out * (size_t)k_slice.count);
        std::vector<float> s_rm((size_t)n_out);
        int out_col = 0;
        for (const auto& c : cols) {
            int base = 0;
            for (const auto& pt : parts) {
                const int lo = std::max(c.begin, base), hi = std::min(c.begin + c.count, base + pt.N);
                if (hi > lo) {
                    const int dst_row0 = out_col + (lo - c.begin);
                    const int src_row0 = lo - base;
                    const int nrows = hi - lo;
                    const int8_t* ws = reinterpret_cast<const int8_t*>(pt.q->data);
                    const float* ss = reinterpret_cast<const float*>(pt.d->data);
                    for (int r = 0; r < nrows; ++r) {
                        std::memcpy(w_rm.data() + (size_t)(dst_row0 + r) * (size_t)k_slice.count,
                                    ws + (size_t)(src_row0 + r) * (size_t)K + (size_t)k_slice.begin,
                                    (size_t)k_slice.count);
                    }
                    std::memcpy(s_rm.data() + dst_row0, ss + src_row0, (size_t)nrows * sizeof(float));
                }
                base += pt.N;
            }
            out_col += c.count;
        }
        std::vector<uint32_t> vnni = i8tiers::i8_pack_vnni(w_rm.data(), n_out, k_slice.count);
        const size_t q_bytes_i8 = vnni.size() * sizeof(uint32_t);
        const size_t d_bytes_i8 = s_rm.size() * sizeof(float);
        stage.ensure(q_bytes_i8 + d_bytes_i8);
        std::memcpy(stage.ptr, vnni.data(), q_bytes_i8);
        std::memcpy(stage.ptr + q_bytes_i8, s_rm.data(), d_bytes_i8);

        Q3PackedLinear out_i8;
        out_i8.K = k_slice.count;
        out_i8.N = n_out;
        out_i8.had_block = 128;
        out_i8.bits = 8;
        out_i8.q_pack = l0.alloc_device(q_bytes_i8, 64);
        out_i8.d_row  = l0.alloc_device(d_bytes_i8, 64);
        l0.h2d(out_i8.q_pack, stage.ptr, q_bytes_i8);
        l0.h2d(out_i8.d_row,  stage.ptr + q_bytes_i8, d_bytes_i8);
        l0.sync();
        return out_i8;
    }

    const int q_row0 = (bits == 3) ? (3 * (k_slice.begin / 32)) : (k_slice.begin / 8);
    const int q_rows = (bits == 3) ? (3 * (k_slice.count / 32)) : (k_slice.count / 8);
    const int u_row0 = k_slice.begin / 64;
    const int u_rows = k_slice.count / 64;
    size_t q_bytes = (size_t)q_rows * n_out * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * n_out * sizeof(int16_t);
    size_t d_bytes = (size_t)n_out * sizeof(float);

    Q3PackedLinear out;
    out.K = k_slice.count;
    out.N = n_out;
    out.had_block = had_block;
    out.bits = bits;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    if (keep_bc) out.bias_corr = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1 && whole) {
        stage.stream.upload(st, *parts[0].q, out.q_pack);
        stage.stream.upload(st, *parts[0].u, out.u_pack);
        stage.stream.upload(st, *parts[0].d, out.d_row);
        if (keep_bc) stage.stream.upload(st, *parts[0].bc, out.bias_corr);
        return out;
    }

    size_t stage_bytes = q_bytes + u_bytes + d_bytes + (keep_bc ? d_bytes : 0);
    stage.ensure(stage_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);
    float*   b_dst = keep_bc ? reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes + d_bytes) : nullptr;
    if (keep_bc) std::memset(b_dst, 0, d_bytes);

    // Copies rows [row0, row0 + rows) of the selected columns out of the concatenated parts.
    auto copy = [&](auto* dst, int row0, int rows, auto tensor_of) {
        using T = std::remove_reference_t<decltype(*dst)>;
        for (int r = 0; r < rows; ++r) {
            int out_col = 0;
            for (const auto& c : cols) {
                int base = 0;
                for (const auto& pt : parts) {
                    const int lo = std::max(c.begin, base), hi = std::min(c.begin + c.count, base + pt.N);
                    const TensorView* tv = tensor_of(pt);
                    if (hi > lo && tv != nullptr) {
                        std::memcpy(dst + (size_t)r * n_out + out_col + (lo - c.begin),
                                    reinterpret_cast<const T*>(tv->data) + (size_t)(row0 + r) * pt.N + (lo - base),
                                    (size_t)(hi - lo) * sizeof(T));
                    }
                    base += pt.N;
                }
                out_col += c.count;
            }
        }
    };
    copy(q_dst, q_row0, q_rows, [](const Part& pt) { return pt.q; });
    copy(u_dst, u_row0, u_rows, [](const Part& pt) { return pt.u; });
    copy(d_dst, 0, 1, [](const Part& pt) { return pt.d; });
    if (keep_bc) copy(b_dst, 0, 1, [](const Part& pt) { return pt.bc; });

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    if (keep_bc) l0.h2d(out.bias_corr, b_dst, d_bytes);
    l0.sync();
    return out;
}

inline uint16_t f16_to_bf16_host(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t frac = (uint32_t)h & 0x03FFu;
    uint32_t f32_bits;
    if (exp == 0) {
        if (frac == 0) f32_bits = sign;
        else {
            float v = std::ldexp((float)frac, -24);
            std::memcpy(&f32_bits, &v, 4);
            f32_bits |= sign;
        }
    } else if (exp == 31) {
        f32_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &f32_bits, 4);
    return f32_to_bf16_rn(f);
}

std::vector<uint16_t> read_tv_bf16_2d(const SafetensorsStore& st, const std::string& name,
                                      int64_t exp_r, int64_t exp_c) {
    const auto& tv = st.get(name);
    if (tv.shape.size() != 2 || tv.shape[0] != exp_r || tv.shape[1] != exp_c) {
        throw std::runtime_error("Fail-closed MTP shape mismatch for " + name + " (expected [" +
                                 std::to_string(exp_r) + ", " + std::to_string(exp_c) + "])");
    }
    size_t n = (size_t)exp_r * (size_t)exp_c;
    std::vector<uint16_t> out(n);
    if (tv.dtype == "BF16") {
        if (tv.nbytes != n * 2) throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
        std::memcpy(out.data(), tv.data, n * 2);
    } else if (tv.dtype == "F16") {
        if (tv.nbytes != n * 2) throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_bf16_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed dtype mismatch for MTP weight " + name +
                                 ": expected BF16 or F16, got " + tv.dtype);
    }
    return out;
}

// FP16 vector of `n` elements from an F16 / BF16 / F32 tensor (EXL3 stores suh/svh as FP16).
std::vector<uint16_t> read_exl3_f16(const SafetensorsStore& st, const std::string& key, size_t n) {
    const auto& tv = st.get(key);
    size_t elems = 1;
    for (int64_t d : tv.shape) elems *= (size_t)d;
    if (elems != n) throw std::runtime_error("Fail-closed EXL3 scale shape mismatch for " + key);
    std::vector<uint16_t> out(n);
    if (tv.dtype == "F16") {
        std::memcpy(out.data(), tv.data, n * 2);
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = exl3_f32_to_f16(bf16_to_f32_host(src[i]));
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = exl3_f32_to_f16(src[i]);
    } else {
        throw std::runtime_error("Fail-closed EXL3 scale dtype for " + key + ": " + tv.dtype);
    }
    return out;
}

// Uploads one packed part. The host vectors outlive the copies: l0.sync() runs before they go out of scope.
Q4Exl3Part upload_q3_exl3_part(L0Runtime& l0, const Q3Exl3HostPart& hp) {
    Q4Exl3Part part;
    part.bits2 = hp.bits2;
    part.K = hp.K;
    part.N = hp.N;
    part.col_offset = hp.col_offset;
    part.suh = l0.alloc_device(hp.suh.size() * sizeof(uint16_t), 64);
    part.svh = l0.alloc_device(hp.svh.size() * sizeof(uint16_t), 64);
    part.w_pack = l0.alloc_device(hp.w_pack.size() * sizeof(uint32_t), 64);
    l0.h2d(part.suh, hp.suh.data(), hp.suh.size() * sizeof(uint16_t));
    l0.h2d(part.svh, hp.svh.data(), hp.svh.size() * sizeof(uint16_t));
    l0.h2d(part.w_pack, hp.w_pack.data(), hp.w_pack.size() * sizeof(uint32_t));
    l0.sync();
    return part;
}

// Packs and uploads every part of a fused EXL3 projection; each part owns its column range of the fused output.
Q3PackedLinear load_q3_exl3_linear(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                   const Q3Exl3LinearPlan& plan, int num_threads) {
    Q3PackedLinear lin;
    lin.K = plan.K;
    lin.N = plan.N;
    lin.had_block = 0; // no XeBit Hadamard pre-rotation: the EXL3 input kernel applies suh and the H128 itself
    lin.bits = 0;
    const std::vector<int> offs = q3_exl3_col_offsets(plan);
    for (size_t i = 0; i < plan.parts.size(); ++i) {
        const Q3Exl3PartSpec& sp = plan.parts[i];
        const auto& tv = st.get(sp.base + ".trellis");
        Q3Exl3TrellisView tr;
        tr.data = reinterpret_cast<const uint16_t*>(tv.data);
        tr.shape = tv.shape;
        tr.dtype_i16 = (tv.dtype == "I16");
        Q3Exl3HostPart hp = q3_exl3_pack_part(ecfg, sp, tr,
                                              read_exl3_f16(st, sp.base + ".suh", (size_t)sp.effective_full_K()),
                                              read_exl3_f16(st, sp.base + ".svh", (size_t)sp.effective_full_N()),
                                              offs[i], num_threads);
        lin.exl3_parts.push_back(upload_q3_exl3_part(l0, hp));
    }
    return lin;
}

// FP32 partial RoPE inv_freq[rotary_dim / 2], matching vLLM rotary_embedding/base.py.
void* upload_rope_inv_freq(L0Runtime& l0, int rotary_dim, double rope_theta) {
    const int half_rot = rotary_dim / 2;
    std::vector<float> inv_f(half_rot);
    for (int i = 0; i < half_rot; ++i) {
        inv_f[i] = 1.0f / std::pow((float)rope_theta, (float)(2 * i) / (float)rotary_dim);
    }
    void* dev = l0.alloc_device((size_t)half_rot * sizeof(float), 64);
    l0.h2d(dev, inv_f.data(), (size_t)half_rot * sizeof(float));
    l0.sync();
    return dev;
}

std::mutex g_q3_gdn_m1_mu;
std::unordered_map<const Qwen3HybridEngine*, ze_kernel_handle_t> g_q3_gdn_m1;

bool q3_is_slm_attn(const L0Runtime& rt, ze_kernel_handle_t k) {
    if (!k) return false;
    auto it = rt.kernel_names_.find(k);
    return it != rt.kernel_names_.end() && it->second.rfind("attn_gqa_slm_", 0) == 0;
}

uint64_t q3_fnv1a64(const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

Exl3PrefillDtype resolve_q3_xefitq_policy() {
    if (const char* env = std::getenv("XE_PREFILL_PRECISION"); env && env[0] != '\0') {
        return prefill_precision_to_exl3_dtype(parse_prefill_precision(env));
    }
    return parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
}

struct Q3XeFitqSlot {
    L0Runtime* l0 = nullptr;
    XeFitqV4Linear w;
    void* d_suh_bf16 = nullptr;
    size_t suh_bf16_bytes = 0;
    uint64_t suh_hash = 0;
    int col_off = 0;
    int logical_n = 0;

    Q3XeFitqSlot() = default;
    ~Q3XeFitqSlot() noexcept { release(); }
    Q3XeFitqSlot(const Q3XeFitqSlot&) = delete;
    Q3XeFitqSlot& operator=(const Q3XeFitqSlot&) = delete;
    Q3XeFitqSlot(Q3XeFitqSlot&& o) noexcept
        : l0(o.l0), w(std::move(o.w)), d_suh_bf16(o.d_suh_bf16),
          suh_bf16_bytes(o.suh_bf16_bytes), suh_hash(o.suh_hash),
          col_off(o.col_off), logical_n(o.logical_n) {
        o.l0 = nullptr; o.d_suh_bf16 = nullptr; o.suh_bf16_bytes = 0;
        o.suh_hash = 0; o.col_off = 0; o.logical_n = 0;
    }
    Q3XeFitqSlot& operator=(Q3XeFitqSlot&& o) noexcept {
        if (this != &o) {
            release();
            l0 = o.l0; w = std::move(o.w);
            d_suh_bf16 = o.d_suh_bf16; suh_bf16_bytes = o.suh_bf16_bytes;
            suh_hash = o.suh_hash; col_off = o.col_off; logical_n = o.logical_n;
            o.l0 = nullptr; o.d_suh_bf16 = nullptr; o.suh_bf16_bytes = 0;
            o.suh_hash = 0; o.col_off = 0; o.logical_n = 0;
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

    void upload_suh_bf16_slice(L0Runtime& rt, const SafetensorsStore& st, const std::string& stem,
                               const XeFitqV4Header& full_hdr, uint32_t col_begin, uint32_t col_count) {
        const std::string suh_key = full_hdr.used_fp16_sq()
            ? (st.has(stem + ".suh_f16") ? (stem + ".suh_f16") : (stem + ".suh"))
            : (st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1") : (stem + ".suh"));
        std::vector<uint16_t> suh_bf16(col_count, exl3_f32_to_bf16_rtne(1.0f));
        if (full_hdr.used_fp16_sq()) {
            std::vector<uint16_t> full_f16(full_hdr.k_pad);
            st.read_tensor(st.get(suh_key), full_f16.data());
            for (uint32_t i = 0; i < col_count; ++i) {
                suh_bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(full_f16[col_begin + i]));
            }
        } else {
            std::vector<uint8_t> full_b1(full_hdr.k_pad / 8u);
            st.read_tensor(st.get(suh_key), full_b1.data());
            const uint16_t pos1 = exl3_f32_to_bf16_rtne(1.0f);
            const uint16_t neg1 = exl3_f32_to_bf16_rtne(-1.0f);
            for (uint32_t i = 0; i < col_count; ++i) {
                const uint32_t gk = col_begin + i;
                suh_bf16[i] = ((full_b1[gk >> 3] >> (gk & 7u)) & 1u) ? neg1 : pos1;
            }
        }
        suh_hash = q3_fnv1a64(suh_bf16.data(), suh_bf16.size() * sizeof(uint16_t));
        suh_bf16_bytes = suh_bf16.size() * sizeof(uint16_t);
        d_suh_bf16 = rt.alloc_device(suh_bf16_bytes, 64);
        rt.h2d(d_suh_bf16, suh_bf16.data(), suh_bf16_bytes);
        rt.sync();
    }

    void load_shard(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
                    const std::string& prefix, int col_offset, int expect_n,
                    const XeFitqV4ShardSpec& shard, XeFitqV4HMode h_in_mode = XeFitqV4HMode::H16) {
        Q3XeFitqSlot tmp;
        tmp.l0 = &rt;
        tmp.col_off = col_offset;
        tmp.logical_n = expect_n;
        tmp.w.load(rt, st, stream, prefix, shard, h_in_mode);

        const std::string hdr_key = XeFitqV4Linear::find_header_key(st, prefix);
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        st.read_tensor(st.get(hdr_key), raw_hdr.data());
        XeFitqV4Header full_hdr{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, full_hdr, &err)) {
            throw std::runtime_error("Q3XeFitqSlot::load_shard invalid header: " + err);
        }
        try {
            tmp.upload_suh_bf16_slice(rt, st, stem, full_hdr, tmp.w.slice.col_begin, tmp.w.slice.col_count);
        } catch (...) {
            tmp.release();
            throw;
        }
        *this = std::move(tmp);
    }

    // Load an arbitrary aligned [row_begin, row_begin + row_count) output-row slice (e.g., GDN in_proj_qkv under --tp 2).
    void load_row_slice(L0Runtime& rt, const SafetensorsStore& st, SafetensorsStore::H2DStream* stream,
                        const std::string& prefix, uint32_t row_begin, uint32_t row_count,
                        int col_offset, XeFitqV4HMode h_in_mode = XeFitqV4HMode::H16) {
        const std::string hdr_key = XeFitqV4Linear::find_header_key(st, prefix);
        if (hdr_key.empty()) {
            throw std::runtime_error("Q3XeFitqSlot::load_row_slice missing header for '" + prefix + "'");
        }
        const std::string stem = hdr_key.substr(0, hdr_key.size() - std::strlen(".header"));
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        st.read_tensor(st.get(hdr_key), raw_hdr.data());
        XeFitqV4Header parsed{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, parsed, &err)) {
            throw std::runtime_error("Q3XeFitqSlot::load_row_slice invalid header '" + hdr_key + "': " + err);
        }
        if (row_begin == 0u && row_count == parsed.n_pad) {
            load_shard(rt, st, stream, prefix, col_offset, static_cast<int>(row_count), {}, h_in_mode);
            return;
        }
        const uint32_t align = parsed.use_h128_out() ? 128u : 16u;
        if ((row_begin % align) != 0u || (row_count % align) != 0u || row_begin + row_count > parsed.n_pad) {
            throw std::runtime_error("Fail-closed: Q3XeFitqSlot::load_row_slice unaligned or OOB slice [" +
                                     std::to_string(row_begin) + ", +" + std::to_string(row_count) + ") on '" +
                                     prefix + "' (n_pad=" + std::to_string(parsed.n_pad) + ", align=" +
                                     std::to_string(align) + ")");
        }

        XeFitqV4SlicePlan plan{};
        plan.full_n_pad = parsed.n_pad;
        plan.full_k_pad = parsed.k_pad;
        plan.row_begin = row_begin;
        plan.row_count = row_count;
        plan.col_begin = 0u;
        plan.col_count = parsed.k_pad;
        plan.full_k_tiles = parsed.k_pad / static_cast<uint32_t>(kXeFitqV4TileLen);
        plan.local_k_tiles = plan.full_k_tiles;
        plan.words_per_tile = parsed.words_per_tile;
        plan.local_payload_bytes = static_cast<size_t>(row_count) * plan.local_k_tiles * plan.words_per_tile * 2u;
        plan.sharded = true;

        const std::string payload_key = st.has(stem + ".payload") ? (stem + ".payload") : (stem + ".trellis");
        const std::string svh_key = stem + ".svh";
        const std::string suh_key = parsed.used_fp16_sq()
            ? (st.has(stem + ".suh_f16") ? (stem + ".suh_f16") : (stem + ".suh"))
            : (st.has(stem + ".suh_bit1") ? (stem + ".suh_bit1") : (stem + ".suh"));
        if (!st.has(payload_key) || !st.has(svh_key) || !st.has(suh_key)) {
            throw std::runtime_error("Q3XeFitqSlot::load_row_slice missing payload/svh/suh for '" + prefix + "'");
        }

        Q3XeFitqSlot tmp;
        tmp.l0 = &rt;
        tmp.col_off = col_offset;
        tmp.logical_n = static_cast<int>(row_count);
        tmp.w.l0 = &rt;
        tmp.w.hdr = parsed;
        tmp.w.hdr.n_pad = row_count;
        tmp.w.hdr.n_out = row_count;
        tmp.w.hdr.n_tiles = static_cast<uint32_t>((static_cast<uint64_t>(row_count) * parsed.k_pad) / kXeFitqV4TileLen);
        tmp.w.slice = plan;
        tmp.w.h_in = h_in_mode;
        tmp.w.h_out = parsed.use_h128_out() ? XeFitqV4HMode::H128 : XeFitqV4HMode::H16;

        try {
            const TensorView& tv_payload = st.get(payload_key);
            if (tv_payload.nbytes != parsed.payload_bytes()) {
                throw std::runtime_error("Q3XeFitqSlot::load_row_slice payload size mismatch on '" + payload_key + "'");
            }
            std::vector<uint16_t> full_w(tv_payload.nbytes / 2u);
            st.read_tensor(tv_payload, full_w.data());
            std::vector<uint16_t> local_w(plan.local_payload_bytes / 2u);
            if (!slice_xefitq_v4_payload_host(full_w, plan, local_w)) {
                throw std::runtime_error("Q3XeFitqSlot::load_row_slice payload slice failed on '" + prefix + "'");
            }
            tmp.w.payload_bytes = plan.local_payload_bytes;
            tmp.w.d_payload = rt.alloc_device(tmp.w.payload_bytes, 64);
            rt.h2d(tmp.w.d_payload, local_w.data(), tmp.w.payload_bytes);
            rt.sync();

            std::vector<uint16_t> full_svh(parsed.n_pad);
            st.read_tensor(st.get(svh_key), full_svh.data());
            std::vector<uint16_t> local_svh(full_svh.begin() + row_begin, full_svh.begin() + row_begin + row_count);
            tmp.w.svh_f16_bytes = local_svh.size() * sizeof(uint16_t);
            tmp.w.d_svh_f16 = rt.alloc_device(tmp.w.svh_f16_bytes, 64);
            rt.h2d(tmp.w.d_svh_f16, local_svh.data(), tmp.w.svh_f16_bytes);
            rt.sync();

            if (parsed.used_fp16_sq()) {
                std::vector<uint16_t> full_suh(parsed.k_pad);
                st.read_tensor(st.get(suh_key), full_suh.data());
                tmp.w.suh_f16_bytes = full_suh.size() * sizeof(uint16_t);
                tmp.w.d_suh_f16 = rt.alloc_device(tmp.w.suh_f16_bytes, 64);
                rt.h2d(tmp.w.d_suh_f16, full_suh.data(), tmp.w.suh_f16_bytes);
                rt.sync();
            } else {
                std::vector<uint8_t> full_suh(parsed.k_pad / 8u);
                st.read_tensor(st.get(suh_key), full_suh.data());
                tmp.w.suh_bit1_bytes = full_suh.size();
                tmp.w.d_suh_bit1 = rt.alloc_device(tmp.w.suh_bit1_bytes, 64);
                rt.h2d(tmp.w.d_suh_bit1, full_suh.data(), tmp.w.suh_bit1_bytes);
                rt.sync();
            }

            if (parsed.has_s_row()) {
                const std::string sr_key = stem + ".s_row";
                std::vector<float> full_sr(parsed.n_out);
                st.read_tensor(st.get(sr_key), full_sr.data());
                std::vector<float> local_sr(row_count, 1.0f);
                for (uint32_t r = 0; r < row_count; ++r) {
                    if (row_begin + r < parsed.n_out) local_sr[r] = full_sr[row_begin + r];
                }
                tmp.w.s_row_bytes = local_sr.size() * sizeof(float);
                tmp.w.d_s_row = rt.alloc_device(tmp.w.s_row_bytes, 64);
                rt.h2d(tmp.w.d_s_row, local_sr.data(), tmp.w.s_row_bytes);
                rt.sync();
            }
            if (st.has(stem + ".g_scale")) {
                float gs = 1.0f;
                st.read_tensor(st.get(stem + ".g_scale"), &gs);
                tmp.w.g_scale = gs;
            }
            if (!parsed.zeroslm_3600() && st.has(stem + ".warped_lut_s8")) {
                const TensorView& tv_lut = st.get(stem + ".warped_lut_s8");
                tmp.w.warped_lut_bytes = tv_lut.nbytes;
                tmp.w.d_warped_lut_s8 = rt.alloc_device(tmp.w.warped_lut_bytes, 64);
                st.h2d_from_tensor(rt, tv_lut, tmp.w.d_warped_lut_s8);
                rt.sync();
            }
            tmp.upload_suh_bf16_slice(rt, st, stem, parsed, 0u, parsed.k_pad);
        } catch (...) {
            tmp.release();
            throw;
        }
        *this = std::move(tmp);
    }
};

std::vector<uint16_t> decode_q3_zipf_bf16(const SafetensorsStore& st, const std::string& base,
                                          int expect_vocab, int expect_h) {
    const std::string hdr_key = base + ".xez4.header";
    const TensorView& tv_hdr = st.get(hdr_key);
    if (tv_hdr.nbytes != kXez4HeaderWords * sizeof(uint32_t)) {
        throw std::runtime_error("Qwen3Hybrid XEZ4 bad header size for '" + hdr_key + "'");
    }
    std::array<uint32_t, kXez4HeaderWords> raw_hdr{};
    st.read_tensor(tv_hdr, raw_hdr.data());
    XeFitqZipfHeader zh{};
    std::string err;
    if (!parse_xefitq_zipf_header(raw_hdr, zh, &err)) {
        throw std::runtime_error("Qwen3Hybrid XEZ4 invalid header '" + hdr_key + "': " + err);
    }
    if (static_cast<int>(zh.vocab_size) != expect_vocab || static_cast<int>(zh.hidden_size) != expect_h) {
        throw std::runtime_error("Qwen3Hybrid XEZ4 shape mismatch on '" + base + "'");
    }
    const std::string stem = base + ".xez4";
    std::vector<uint16_t> bpw_n16(zh.num_tiers);
    std::vector<uint32_t> offsets(zh.num_tiers + 1u);
    std::vector<uint8_t> row_tier(zh.row_tier_bytes());
    std::vector<uint32_t> blk_prefix(static_cast<size_t>(zh.num_blocks()) * zh.num_tiers);
    st.read_tensor(st.get(stem + ".tier_bpw_n16"), bpw_n16.data());
    st.read_tensor(st.get(stem + ".tier_offsets"), offsets.data());
    st.read_tensor(st.get(stem + ".row_tier"), row_tier.data());
    st.read_tensor(st.get(stem + ".row_tier_block_prefix"), blk_prefix.data());
    XeFitqZipfIndex idx;
    if (!idx.init_from_tables(zh, bpw_n16, offsets, row_tier, blk_prefix, &err)) {
        throw std::runtime_error("Qwen3Hybrid XEZ4 index check failed: " + err);
    }
    auto read_f16_vec = [&](const std::string& key, size_t n) -> std::vector<uint16_t> {
        const TensorView& tv = st.get(key);
        std::vector<uint16_t> out(n, 0u);
        if (tv.dtype == "F16" && tv.nbytes == n * 2u) {
            st.read_tensor(tv, out.data());
        } else if (tv.dtype == "F32" && tv.nbytes == n * 4u) {
            std::vector<float> tmp(n, 0.0f);
            st.read_tensor(tv, tmp.data());
            for (size_t i = 0; i < n; ++i) out[i] = xefitq_v4_f32_to_fp16_rne(tmp[i]);
        } else {
            throw std::runtime_error("Qwen3Hybrid XEZ4 unexpected dtype/size for '" + key + "'");
        }
        return out;
    };
    std::vector<uint16_t> row_scale = read_f16_vec(stem + ".row_scale", zh.vocab_size);
    std::vector<uint16_t> row_offset;
    if (zh.has_row_offset() && st.has(stem + ".row_offset")) {
        row_offset = read_f16_vec(stem + ".row_offset", zh.vocab_size);
    }
    std::vector<uint8_t> suh_bit1;
    if (st.has(stem + ".suh_bit1")) {
        suh_bit1.resize(zh.k_pad / 8u, 0u);
        st.read_tensor(st.get(stem + ".suh_bit1"), suh_bit1.data());
    }
    std::vector<uint64_t> tier_u16_off(zh.num_tiers, 0u);
    std::vector<uint16_t> payload_all;
    if (st.has(stem + ".payload")) {
        const TensorView& tv_p = st.get(stem + ".payload");
        payload_all.resize(tv_p.nbytes / 2u);
        st.read_tensor(tv_p, payload_all.data());
        uint64_t cur = 0;
        for (uint32_t t = 0; t < zh.num_tiers; ++t) {
            tier_u16_off[t] = cur;
            cur += idx.tier_payload_bytes(t) / sizeof(uint16_t);
        }
    } else {
        uint64_t tot_u16 = 0;
        for (uint32_t t = 0; t < zh.num_tiers; ++t) tot_u16 += idx.tier_payload_bytes(t) / sizeof(uint16_t);
        payload_all.resize(tot_u16, 0u);
        uint64_t cur = 0;
        for (uint32_t t = 0; t < zh.num_tiers; ++t) {
            tier_u16_off[t] = cur;
            const TensorView& tv_t = st.get(stem + ".tier_" + std::to_string(t) + ".payload");
            std::vector<uint16_t> tp(tv_t.nbytes / 2u);
            st.read_tensor(tv_t, tp.data());
            std::copy(tp.begin(), tp.end(), payload_all.begin() + static_cast<ptrdiff_t>(cur));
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
            throw std::runtime_error("Qwen3Hybrid XEZ4 decode_embed_row_f32 failed");
        }
        uint16_t* dst = out_bf16.data() + (size_t)tok * zh.hidden_size;
        for (uint32_t k = 0; k < zh.hidden_size; ++k) dst[k] = exl3_f32_to_bf16_rtne(row_f32[k]);
    }
    return out_bf16;
}

struct Q3XeFitqScratch {
    L0Runtime* l0 = nullptr;
    void* d_a_f16 = nullptr;
    size_t a_f16_bytes = 0;
    void* d_a_i8 = nullptr;
    size_t a_i8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;

    ~Q3XeFitqScratch() noexcept { release(); }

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

struct Q3XeFitqLinearEntry {
    std::vector<Q3XeFitqSlot> parts;
    int total_n = 0;
    int k_dim = 0;
    bool is_qkv_triple = false;   // [q, k, v] candidate for triple_dec_qkv at M == 1
    bool is_gate_up_pair = false; // [gate, up] candidate for pair_dec_gateup_silu at M == 1

    size_t total_vram_bytes() const noexcept {
        size_t tot = 0;
        for (const auto& p : parts) tot += p.total_vram_bytes();
        return tot;
    }
};

void launch_q3_xefitq_slot(L0Runtime& l0, const XeFitqV4Kernels& kernels, const Q3XeFitqScratch& sc,
                           const Q3XeFitqSlot& slot, const void* d_x_bf16, void* d_out_bf16,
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

struct Qwen3HybridEngine::XeFitqState {
    XeFitqV4Kernels kernels;
    XeFitqV4EnvFlags env;
    Exl3PrefillDtype policy = Exl3PrefillDtype::Auto;
    bool is_v4p1 = false;
    bool zipf_embed_loaded = false;
    Q3XeFitqScratch scratch;
    std::vector<Q3XeFitqLinearEntry> linears;

    int add_entry(Q3XeFitqLinearEntry&& e) {
        const int id = static_cast<int>(linears.size());
        linears.push_back(std::move(e));
        return id;
    }

    size_t linear_bytes(int id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= linears.size()) return 0u;
        return linears[static_cast<size_t>(id)].total_vram_bytes();
    }

    bool can_pair_gateup_silu(int id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= linears.size()) return false;
        const auto& e = linears[static_cast<size_t>(id)];
        if (!e.is_gate_up_pair || e.parts.size() != 2 || env.no_fuse) return false;
        const auto& g = e.parts[0];
        const auto& u = e.parts[1];
        return g.suh_hash == u.suh_hash && g.w.h_in == u.w.h_in &&
               !g.w.hdr.use_h128_out() && !u.w.hdr.use_h128_out() &&
               xefitq_v4_can_pair_gateup_silu(g.w, u.w, /*has_down_lora=*/false, env);
    }

    void launch_pair_gateup_silu(L0Runtime& l0, int id, const void* d_x, void* d_act_out) const {
        const auto& e = linears[static_cast<size_t>(id)];
        const auto& g = e.parts[0];
        const auto& u = e.parts[1];
        const int k_dim = static_cast<int>(g.w.hdr.k_pad);
        const int h_in_mode = (g.w.h_in == XeFitqV4HMode::H128) ? 2 : (g.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                  d_x, g.d_suh_bf16, scratch.d_a_f16, 1, k_dim, g.d_suh_bf16 ? 1 : 0, h_in_mode);
        xefitq_v4_launch_pair_gateup_silu(l0, kernels, g.w, u.w,
                                          scratch.d_a_f16, nullptr, d_act_out,
                                          /*apply_in_h16=*/0, /*apply_out_h16=*/1);
    }

    void launch_entry(L0Runtime& l0, int id, const void* d_x, void* d_out, int M) const {
        const auto& e = linears[static_cast<size_t>(id)];
        if (M == 1 && e.is_qkv_triple && e.parts.size() == 3 && !env.no_fuse &&
            e.parts[0].suh_hash == e.parts[1].suh_hash &&
            e.parts[0].suh_hash == e.parts[2].suh_hash &&
            !e.parts[0].w.hdr.use_h128_out() && !e.parts[1].w.hdr.use_h128_out() && !e.parts[2].w.hdr.use_h128_out() &&
            e.parts[0].w.h_in == e.parts[1].w.h_in && e.parts[0].w.h_in == e.parts[2].w.h_in) {
            const auto& pq = e.parts[0];
            const auto& pk = e.parts[1];
            const auto& pv = e.parts[2];
            const int k_dim = static_cast<int>(pq.w.hdr.k_pad);
            const int h_in_mode = (pq.w.h_in == XeFitqV4HMode::H128) ? 2 : (pq.w.h_in == XeFitqV4HMode::H16 ? 1 : 0);
            l0.launch(kernels.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                      d_x, pq.d_suh_bf16, scratch.d_a_f16, 1, k_dim, pq.d_suh_bf16 ? 1 : 0, h_in_mode);
            auto* dst = static_cast<uint16_t*>(d_out);
            xefitq_v4_launch_triple_qkv(l0, kernels, pq.w, pk.w, pv.w,
                                        scratch.d_a_f16, nullptr,
                                        dst + pq.col_off, dst + pk.col_off, dst + pv.col_off,
                                        /*apply_in_h16=*/0, /*apply_out_h16=*/1, env);
            return;
        }
        for (const auto& p : e.parts) {
            if (M == 1) {
                auto* dst = static_cast<uint16_t*>(d_out) + p.col_off;
                launch_q3_xefitq_slot(l0, kernels, scratch, p, d_x, dst,
                                      1, static_cast<int>(p.w.hdr.n_pad), 0, policy, env);
            } else {
                launch_q3_xefitq_slot(l0, kernels, scratch, p, d_x, d_out,
                                      M, e.total_n, p.col_off, policy, env);
            }
        }
    }
};

Q3PackedLinear upload_q3_i8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K) {
    core::XeLinear lin4 = upload_bf16_rows_as_int8_vnni(l0, rows, N, K);
    Q3PackedLinear out;
    out.q_pack = lin4.q_pack;
    out.d_row = lin4.d_row;
    out.K = lin4.K;
    out.N = lin4.N;
    out.had_block = 0;
    out.bits = 8;
    return out;
}

Qwen3HybridEngine::Qwen3HybridEngine(L0Runtime& l0, const std::string& kernel_dir,
                                     const std::string& model_dir, int max_seq, int prefill_chunk,
                                     Q3KvQuant kv_quant, Q3Shard shard, uint64_t auto_vram_bytes,
                                     const std::string& mtp_weights_path, int num_slots)
    : l0_(l0), max_seq_(max_seq), num_slots_(num_slots), kv_quant_(kv_quant), shard_(shard),
      model_dir_(model_dir), mtp_weights_path_(mtp_weights_path) {
    if (num_slots < 1 || num_slots > 32) {
        throw std::runtime_error("Fail-closed: Qwen3HybridEngine num_slots must be in 1..32 (got " +
                                 std::to_string(num_slots) + ")");
    }
    if (num_slots > 1 && shard_.size != 1) {
        throw std::runtime_error("Fail-closed: Qwen3HybridEngine multi-slot batching is single-GPU only");
    }
    auto t0 = std::chrono::steady_clock::now();
    // Strict parse (throws on anything but unset / "fp32" / "bf16"); load_kernels picks the S_state kernels from it.
    gdn_state_dtype_ = parse_gdn_sstate_dtype(std::getenv("XE_GDN_SSTATE"));
    if (gdn_state_dtype_ == GdnStateDtype::BF16 && shard_.rank == 0) {
        std::printf("[qwen3_hybrid] XE_GDN_SSTATE=bf16 active (BF16 S_state storage / FP32 recurrence: half the GDN "
                    "state bytes and per-step state traffic; opt-in, the state is rounded to BF16 at every store)\n");
    }
    {
        SafetensorsStore st_det;
        st_det.open_dir(model_dir);
        const XeFitqDetectResult det = detect_xefitq_format_or_throw(st_det);
        if (det.tag == QuantFormatTag::XeFitqV4 || det.tag == QuantFormatTag::XeFitqV4p1) {
            xefitq_ = std::make_unique<XeFitqState>();
            xefitq_->is_v4p1 = (det.tag == QuantFormatTag::XeFitqV4p1);
            xefitq_->env = read_xefitq_v4_env_flags();
            xefitq_->policy = resolve_q3_xefitq_policy();
            is_exl3_ = false;
        } else {
            is_exl3_ = Exl3Config::is_exl3_dir(model_dir);
        }
    }
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir);
    alloc_scratch_and_kv(prefill_chunk, auto_vram_bytes);
    reset_state();
    if (cfg_.has_mtp && shard_.rank == 0) ensure_lm_head_i8();
    if (shard_.size == 1)
        for (int b = 0; b < 6; ++b) get_or_record_step(1, b, false);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int n_gdn = 0, n_full = 0;
    for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
    std::printf("[qwen3_hybrid] Loaded [%s] %d layers (%d GDN + %d FullAttn, H=%d, I=%d, V=%d [%d..%d %s], max_seq=%d, "
                "kv=%s, prefill_chunk=%d, verify<=%d, slots=%d, gdn_sub=%d, mtp=%d, rank %d/%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                xebit_tier_.c_str(),
                cfg_.num_layers, n_gdn, n_full, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.vocab_size, vocab_.begin, vocab_.begin + vocab_.count,
                lm_head_exl3_.is_exl3() ? "EXL3" : ((lm_scales_ != nullptr) ? "INT8-W8A16" : "BF16"),
                max_seq_, kv_quant_ == Q3KvQuant::Int8 ? "int8" : "bf16",
                max_batch_, max_decode_batch_, num_slots_, wy_sub_, cfg_.has_mtp ? 1 : 0, shard_.rank, shard_.size, ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

Qwen3HybridEngine::~Qwen3HybridEngine() {
    if (!l0_.dma_fault_poisoned_ && commit_seq_ != 0) {
        l0_.wait_submission(commit_seq_);
        commit_seq_ = 0;
    }
    std::lock_guard<std::mutex> lk(g_q3_gdn_m1_mu);
    g_q3_gdn_m1.erase(this);
}

void Qwen3HybridEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    ze_module_handle_t mod_xe2_128 = mod_xe2_;
    const bool allow_slm_attn = !env_flag_on("XE_NO_SLM_ATTN");
    const bool allow_gdn_m1   = !env_flag_on("XE_NO_GDN_FUSED_M1");
    try {
        mod_xe2_128_ = l0_.load_module(kernel_dir, "xe2_ops_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    } catch (...) {
        mod_xe2_128_ = nullptr;
    }
    if ((allow_slm_attn || allow_gdn_m1) && mod_xe2_128_ != nullptr) {
        mod_xe2_128 = mod_xe2_128_;
    }
    mod_gdn_ = l0_.load_module(kernel_dir, "qwen3_gdn", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_           = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_res_add_         = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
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
    if (allow_slm_attn) k_attn_dec_ = l0_.try_get_kernel(mod_xe2_128, "attn_gqa_slm_bf16_d256");
    require_zero_spill(k_attn_dec_, "attn_gqa_slm_bf16_d256");
    if (!k_attn_dec_) {
        k_attn_dec_ = l0_.get_kernel(mod_xe2_, use_attn_pf ? "attn_gqa_bf16_d256_pf" : "attn_gqa_bf16_d256");
    }
    // The fused M = 1 core must match the S_state dtype: with XE_GDN_SSTATE=bf16 only the bf16s twin may touch the
    // state. A pack without it simply leaves the fused core off (the conv + step + norm-gate chain is bit-exact).
    ze_kernel_handle_t k_gdn_core_m1 = nullptr;
    if (allow_gdn_m1) {
        k_gdn_core_m1 = l0_.try_get_kernel(mod_xe2_128,
                                           gdn_state_dtype_ == GdnStateDtype::BF16 ? "qwen3_gdn_decode_core_m1_bf16s"
                                                                                    : "qwen3_gdn_decode_core_m1");
    }
    require_zero_spill(k_gdn_core_m1, "qwen3_gdn_decode_core_m1");
    if (k_gdn_core_m1) {
        std::lock_guard<std::mutex> lk(g_q3_gdn_m1_mu);
        g_q3_gdn_m1[this] = k_gdn_core_m1;
    }
    k_attn_s2_         = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_        = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_     = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    const char* i8_head = std::getenv("XE_Q3_INT8_HEAD");
    const char* i8_lmh  = std::getenv("XE_INT8_LMH");
    const char* bf16_lmh = std::getenv("XE_BF16_LMH");
    const bool want_i8_head =
        ((i8_head && std::string(i8_head) == "1") || (i8_lmh && i8_lmh[0] != '\0' && std::strcmp(i8_lmh, "0") != 0)) &&
        !(bf16_lmh && bf16_lmh[0] != '\0' && std::strcmp(bf16_lmh, "0") != 0);
    if (want_i8_head && !is_exl3_ && !xefitq_) {
        auto mod = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128",
                                   "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_lm_head_i8_ = l0_.get_kernel(mod, "qwen4_i8_lm_head_row_w8a16");
    }
    k_argmax_s1_       = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_       = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_         = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_         = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_         = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_         = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");

    mod_q4_     = l0_.load_module(kernel_dir, "qwen4_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_128_ = l0_.load_module(kernel_dir, "qwen4_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    // XMX prefill attention and the chunked (WY) GDN recurrence; the Qwen3 and Qwen4 GDN math is the same.
    k_attn_pre_        = l0_.get_kernel(mod_q4_, "qwen4_qsa_xmx_prefill_v2");
    k_gdn_wy_prep_     = l0_.get_kernel(mod_q4_, "qwen4_gdn_wy_prep_c64");
    const bool allow_wy_recur_v2 = !env_flag_on("XE_NO_GDN_WY_RECUR_V2");
    k_gdn_wy_recur_    = allow_wy_recur_v2 ? l0_.try_get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64_v2") : nullptr;
    if (!k_gdn_wy_recur_) k_gdn_wy_recur_ = l0_.get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64");
    k_gdn_conv_pre_    = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_prefill_bf16");
    k_gdn_conv_ring_   = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_commit_ring_bf16");
    k_gdn_prep_qkab_   = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_prep_qkab_f32");
    k_gdn_step_m8_     = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_f32");
    if (kv_quant_ == Q3KvQuant::Int8) {
        k_qkv_gate_rope_i8_ = l0_.get_kernel(mod_q4_128_, "qwen4_qkv_gate_norm_rope_store_i8");
        if (allow_slm_attn) k_attn_dec_i8_ = l0_.try_get_kernel(mod_xe2_128, "attn_gqa_slm_i8_d256");
        require_zero_spill(k_attn_dec_i8_, "attn_gqa_slm_i8_d256");
        if (!k_attn_dec_i8_) k_attn_dec_i8_ = l0_.get_kernel(mod_q4_128_, "qwen4_attn_gqa_i8_d256");
        k_attn_pre_i8_      = l0_.get_kernel(mod_q4_, "qwen4_qsa_xmx_prefill_v2_i8");
    }
    if (shard_.size > 1) {
        k_top64_s1_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1");
        k_top64_s2_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2");
        k_tp_ar_rows_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_ar_small_rows_bf16");
        k_rs_scatter_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_scatter_rows_bf16");
        k_rs_reduce_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_reduce_rows_bf16");
        k_rs_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_host_pipe_bf16");
        k_ag_rows_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_rows_bf16");
        k_ag_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_host_pipe_bf16");
        k_barrier_host_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_host");
        k_tp_ar_small_      = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_small_bf16");
        k_tp_ar_scatter_    = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_scatter_bf16");
        k_tp_barrier_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_peer");
        k_tp_ar_reduce_     = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_reduce_bf16");
        k_tp_ar_host_small_ = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_small_bf16");
        k_tp_ar_host_pipe_  = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_host_reduce_bf16");
        k_tp_quant_slice_i8_     = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_quant_slice_i8_blk128");
        k_tp_rs_dequant_sum2_i8_ = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_rs_dequant_sum2_i8_bf16");
        k_tp_ag_dequant_i8_      = l0_.try_get_kernel(mod_q4_128_, "qwen4_tp_ag_dequant_i8_bf16");
        k_tp_rs_i8_add_rmsnorm_q8_ = l0_.try_get_kernel(mod_gdn_, "qwen3_tp_rs_i8_add_rmsnorm_quant_i8");
    }

    k_attn_pre_i8_m64_g2_   = l0_.try_get_kernel(mod_gdn_, "qwen3_attn_prefill_xmx_d256_i8_m64_g2");
    k_attn_pre_bf16_m64_g2_ = l0_.try_get_kernel(mod_gdn_, "qwen3_attn_prefill_xmx_d256_bf16_m64_g2");
    k_rmsnorm_1pw_          = l0_.get_kernel(mod_gdn_, "qwen3_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_      = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_tap_  = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_tap_bf16");
    k_rmsnorm_1pw_fwht_     = l0_.get_kernel(mod_gdn_, "qwen3_rmsnorm_1pw_fwht128_actq");
    k_add_rmsnorm_1pw_fwht_ = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_fwht128_actq");
    k_gdn_conv_             = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_bf16");
    k_gdn_conv_verify_      = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_verify_bf16");
    k_gdn_step_             = l0_.get_kernel(mod_gdn_, "qwen3_gdn_step_f32");
    k_gdn_norm_gate_        = l0_.get_kernel(mod_gdn_, "qwen3_gdn_norm_gate_bf16");
    k_gdn_norm_gate_fwht_   = l0_.get_kernel(mod_gdn_, "qwen3_gdn_norm_gate_fwht128_actq");
    k_qkv_gate_rope_        = l0_.get_kernel(mod_gdn_, "qwen3_qkv_gate_norm_rope_store_bf16");
    k_attn_gate_mul_        = l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_bf16");
    k_attn_gate_mul_fwht_   = l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_fwht128_actq");
    k_silu_mul_fwht_        = l0_.get_kernel(mod_gdn_, "qwen3_silu_mul_fwht128_actq");

    // XE_GDN_SSTATE=bf16: every kernel that reads or writes S_state switches to its BF16-stored twin (same argument
    // lists, FP32 recurrence, state rounded to BF16 at the store). A pack without one of them fails closed: the FP32
    // kernel would read BF16 rows as FP32 garbage.
    if (gdn_state_dtype_ == GdnStateDtype::BF16) {
        k_gdn_wy_recur_ = allow_wy_recur_v2 ? l0_.try_get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64_bf16s_v2") : nullptr;
        if (!k_gdn_wy_recur_) k_gdn_wy_recur_ = l0_.try_get_kernel(mod_q4_, "qwen4_gdn_wy_recur_c64_bf16s");
        k_gdn_step_m8_  = l0_.try_get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_bf16s");
        k_gdn_step_     = l0_.try_get_kernel(mod_gdn_,    "qwen3_gdn_step_bf16s");
        std::vector<std::string> missing_bf16s;
        if (k_gdn_wy_recur_ == nullptr) missing_bf16s.push_back("qwen4_gdn_wy_recur_c64_bf16s");
        if (k_gdn_step_m8_  == nullptr) missing_bf16s.push_back("qwen4_gdn_step_m8_bf16s");
        if (k_gdn_step_     == nullptr) missing_bf16s.push_back("qwen3_gdn_step_bf16s");
        if (!missing_bf16s.empty()) {
            std::string msg = "Fail-closed: XE_GDN_SSTATE=bf16 needs BF16 S_state kernel(s) missing from the loaded kernel pack:";
            for (const auto& k : missing_bf16s) msg += " " + k;
            msg += ". Rebuild the pack with ./kernels/build_all.sh or unset XE_GDN_SSTATE.";
            throw std::runtime_error(msg);
        }
    }

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq");
    k_fwht64_actq_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq");
    k_fwht128_actq16_ = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_  = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m8_sk8_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk8_wgn1");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk8_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk8_wgn1");
    k_dpas_m32_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m32_sk4");
    k_dpas_m32_sk8_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m32_sk8_wgn1");
    k_dpas_m32_sk4_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");
    k_dpas_m256_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m256_n256");
    mod_x3_dec_ = l0_.load_module(kernel_dir, "xebit3_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_x3_xmx_ = l0_.load_module(kernel_dir, "xebit3_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    k_x3_dec128_m1_    = l0_.get_kernel(mod_x3_dec_, "xebit3_decode_fused_m1");
    k_x3_dec64_m1_     = l0_.get_kernel(mod_x3_dec_, "xebit3_decode_fused_had64_m1");
    k_x3_dpas_m8_128_      = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m8_sk4");
    k_x3_dpas_m8_sk8_128_  = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m8_sk8_wgn1");
    k_x3_dpas_m16_128_     = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m16_sk4");
    k_x3_dpas_m16_sk8_128_ = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m16_sk8_wgn1");
    k_x3_dpas_m32_128_     = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m32_sk8_128_ = l0_.get_kernel(mod_x3_dec_, "xebit3_dpas_m32_sk8_wgn1");
    use_sk8_wgn1_ = !env_flag_on("XE_NO_SK8_WGN1");
    k_x3_dpas_m32_     = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m64_     = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m64_n16_wg16");
    k_x3_dpas_m128_wg8_= l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m128_n16_wg8");
    k_x3_dpas_m128_    = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m128_n16");
    k_x3_dpas_m256_    = l0_.get_kernel(mod_x3_xmx_, "xebit3_dpas_m256_n256");

    k_actq8_rows_ = l0_.get_kernel(mod_q4_128_, "qwen4_actq8_rows");
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128",
                                    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_i8_tiers_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
                                    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");
    k_df_i8_m8_nosplit_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_df_i8_m8_ks8_     = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_df_i8_m8_ks16_    = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    k_i8_prefill_       = l0_.get_kernel(mod_i8_tiers_, "qwen4_i8_row_w8a8_prefill");
    if (shard_.rank == 0) {
        k_lm_head_i8_vnni_ = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
        mod_q4df_          = l0_.load_module(kernel_dir, "qwen4_dflash2",
                                             "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        k_df_taps_gather_  = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    }
    if (is_exl3_) load_exl3_kernels(kernel_dir);
    if (xefitq_) {
        if (!xefitq_->kernels.try_load(l0_, kernel_dir)) {
            xefitq_->kernels.require_loaded("Qwen3HybridEngine::load_kernels");
        }
    }
    if (num_slots_ > 1) {
        // Batched multi-slot pointer-table kernels (shared with Qwen4). One launch per layer for every active slot.
        mod_ms_ = l0_.load_module(kernel_dir, "qwen4_multislot",
                                  "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_ms_build_        = l0_.try_get_kernel(mod_ms_, "qwen4_ms_build_tables");
        k_ms_gdn_core_     = l0_.try_get_kernel(mod_ms_, gdn_state_dtype_ == GdnStateDtype::BF16
                                                             ? "qwen4_ms_gdn_decode_core_m1_bf16s"
                                                             : "qwen4_ms_gdn_decode_core_m1");
        k_ms_attn_s1_      = l0_.try_get_kernel(mod_ms_, "qwen4_ms_attn_gqa_bf16_d256_s1");
        k_ms_attn_s1_i8_   = l0_.try_get_kernel(mod_ms_, "qwen4_ms_attn_gqa_i8_d256_s1");
        k_ms_attn_s2_      = l0_.try_get_kernel(mod_ms_, "qwen4_ms_attn_stage2");
        k_ms_qkv_rope_     = l0_.try_get_kernel(mod_ms_, "qwen4_ms_qkv_gate_rope_store_bf16");
        k_ms_qkv_rope_i8_  = l0_.try_get_kernel(mod_ms_, "qwen4_ms_qkv_gate_rope_store_i8");
        const bool kv_i8 = (kv_quant_ == Q3KvQuant::Int8);
        std::vector<const char*> missing;
        if (!k_ms_build_) missing.push_back("qwen4_ms_build_tables");
        if (!k_ms_gdn_core_) missing.push_back(gdn_state_dtype_ == GdnStateDtype::BF16
                                                   ? "qwen4_ms_gdn_decode_core_m1_bf16s"
                                                   : "qwen4_ms_gdn_decode_core_m1");
        if (!k_ms_attn_s2_) missing.push_back("qwen4_ms_attn_stage2");
        if (kv_i8) {
            if (!k_ms_qkv_rope_i8_) missing.push_back("qwen4_ms_qkv_gate_rope_store_i8");
            if (!k_ms_attn_s1_i8_) missing.push_back("qwen4_ms_attn_gqa_i8_d256_s1");
        } else {
            if (!k_ms_qkv_rope_) missing.push_back("qwen4_ms_qkv_gate_rope_store_bf16");
            if (!k_ms_attn_s1_) missing.push_back("qwen4_ms_attn_gqa_bf16_d256_s1");
        }
        if (!missing.empty()) {
            std::string msg = "Fail-closed: --max-concurrent > 1 on qwen3_5 needs the qwen4_multislot kernel module with:";
            for (const char* m : missing) msg += std::string(" ") + m;
            msg += ". Rebuild the kernel pack with ./kernels/build_all.sh or run with --max-concurrent 1.";
            throw std::runtime_error(msg);
        }
        for (ze_kernel_handle_t k : {k_ms_build_, k_ms_gdn_core_, k_ms_attn_s1_, k_ms_attn_s1_i8_, k_ms_attn_s2_,
                                     k_ms_qkv_rope_, k_ms_qkv_rope_i8_}) {
            if (k == nullptr) continue;
            require_zero_spill(k, "qwen4_multislot");
        }
        for (ze_kernel_handle_t k : {k_ms_gdn_core_, k_ms_attn_s1_, k_ms_attn_s1_i8_, k_ms_attn_s2_,
                                     k_ms_qkv_rope_, k_ms_qkv_rope_i8_}) {
            if (k == nullptr) continue;
            ze_check(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                     "zeKernelSetIndirectAccess(qwen3 ms)");
        }
    }
}

// The dense EXL3 kernels are the Qwen4 ones (kernels/qwen4_exl3.cl): no Qwen3-specific kernel module exists. Every kernel
// is checked for zero register spill on top of the L0Runtime creation-time gate, so a JIT spill on an unseen SKU fails closed.
void Qwen3HybridEngine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_exl3_     = l0_.load_module(kernel_dir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    auto zero_spill = [](ze_kernel_handle_t k, const std::string& name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &zp), name.c_str());
        if (zp.spillMemSize != 0) {
            throw std::runtime_error("Fail-closed: EXL3 kernel " + name + " violated the 0-spill gate (spillMemSize=" +
                                     std::to_string(zp.spillMemSize) + ")");
        }
        return k;
    };
    k_exl3_in_f16_ = zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    static constexpr const char* kBitNames[9] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12", "b14", "b16"};
    for (size_t i = 0; i < 9; ++i) {
        const std::string dec = std::string("exl3_mul1_dense_dec_") + kBitNames[i];
        const std::string pre = std::string("exl3_mul1_dense_pre_f16_") + kBitNames[i];
        k_exl3_dense_dec_[i]     = zero_spill(l0_.get_kernel(mod_exl3_128_, dec), dec);
        k_exl3_dense_pre_f16_[i] = zero_spill(l0_.get_kernel(mod_exl3_, pre), pre);
    }
    exl3_sk_ = exl3_dec_sk_load(l0_, mod_exl3_128_);   // Split-K narrow-N decode (XE_EXL3_NO_SK=1 disables)
    for (int bits2 : kExl3LmHeadBits2) {
        const size_t i = (size_t)exl3_bits2_index(bits2);
        const std::string nm = std::string("exl3_mul1_lmhead_dec_") + kBitNames[i];
        k_exl3_lmhead_dec_[i] = zero_spill(l0_.get_kernel(mod_exl3_128_, nm), nm);
    }
    // INT8 prefill kernels: only looked up when the policy can reach them (an explicit int8 policy, or auto when the
    // quality gate made INT8 the auto choice for <= 5 bpw projections).
    const Exl3PrefillDtype policy = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
    const bool explicit_i8 = (policy == Exl3PrefillDtype::Int8);
    exl3_dp_enabled_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    exl3_dp_int8_ = explicit_i8 || (policy == Exl3PrefillDtype::Auto && kExl3DpAutoInt8);
    if (explicit_i8 || (exl3_dp_enabled_ && exl3_dp_int8_)) {
        k_exl3_in_i8_ = zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    }
    if (explicit_i8) {
        for (size_t i = 0; i < (size_t)kExl3NumI8Bitrates; ++i) {
            const std::string nm = std::string("exl3_mul1_dense_pre_i8_") + kBitNames[i];
            k_exl3_dense_pre_i8_[i] = zero_spill(l0_.get_kernel(mod_exl3_, nm), nm);
        }
    }
    // L2-strip dequant-once engine (kernels/exl3_dense_prefill_l2.cl): prefill chunks of >= exl3_dp_min_rows(path) rows.
    if (exl3_dp_enabled_) {
        exl3_dp_ = exl3_dp_load_kernels(l0_, kernel_dir, exl3_dp_int8_, k_exl3_in_f16_, k_exl3_in_i8_);
        exl3_dp_attach_decode128_prep(l0_, exl3_dp_, mod_exl3_128_);
    }
}

void Qwen3HybridEngine::load_i8_tier_kernels(const std::string& kernel_dir) {
    if (mod_i8_tiers128_ != nullptr) return;
    if (mod_i8_tiers_ == nullptr) {
        mod_i8_tiers_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
                                        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");
    }
    mod_i8_tiers128_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_q4m128_      = l0_.load_module(kernel_dir, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    if (k_i8_prefill_ == nullptr) {
        k_i8_prefill_ = l0_.get_kernel(mod_i8_tiers_, "qwen4_i8_row_w8a8_prefill");
    }
    k_i8_row_pre_         = l0_.get_kernel(mod_i8_tiers_, "qwen4_i8_row_prefill");
    k_i8_row_dec_         = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode");
    k_i8_row_dec_nosplit_ = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode_nosplit");
    k_i8_row_dec_pf_      = l0_.try_get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode_pf");
    k_fwht128_bf16_       = l0_.get_kernel(mod_q4m128_, "qwen4_fwht128_bf16");
    int ks_env = 0;
    if (const char* ks = std::getenv("XE_I8_DEC_KS")) {
        const std::string v(ks);
        if (v != "2" && v != "4" && v != "8") {
            throw std::runtime_error("Fail-closed: XE_I8_DEC_KS must be 2, 4 or 8 (got '" + v + "')");
        }
        ks_env = v[0] - '0';
    }
    if (k_i8_row_dec_pf_ == nullptr || env_flag_on("XE_NO_I8_DEC_PF")) {
        i8_dec_ks_ = 0;
    } else if (ks_env > 0) {
        i8_dec_ks_ = ks_env;
    }
    if (const char* pfd = std::getenv("XE_I8_DEC_PFD")) {
        const std::string v(pfd);
        int n = -1;
        const auto r = std::from_chars(v.data(), v.data() + v.size(), n);
        if (v.empty() || r.ec != std::errc() || r.ptr != v.data() + v.size() || n < 0 || n > 16) {
            throw std::runtime_error("Fail-closed: XE_I8_DEC_PFD must be an integer in 0..16 (got '" + v + "')");
        }
        i8_dec_pfd_ = n;
    }
}

void Qwen3HybridEngine::load_config_and_weights(const std::string& model_dir,
                                               const std::string& kernel_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "qwen3_5";
    cfg_.hidden_size         = (int)tc.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)tc.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)tc.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim            = (int)tc.at("head_dim").as_int();
    cfg_.vocab_size          = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)tc.at("rms_norm_eps").as_double(1e-6);
    cfg_.tie_word_embeddings = tc.has("tie_word_embeddings") ? tc.at("tie_word_embeddings").as_bool() : false;
    cfg_.attn_output_gate    = tc.has("attn_output_gate") ? tc.at("attn_output_gate").as_bool() : true;

    double prf = tc.has("partial_rotary_factor") ? tc.at("partial_rotary_factor").as_double(0.25) : 0.25;
    if (tc.has("rope_parameters")) {
        const auto& rp = tc.at("rope_parameters");
        if (rp.has("rope_theta")) cfg_.rope_theta = rp.at("rope_theta").as_double(10000000.0);
        if (rp.has("partial_rotary_factor")) prf = rp.at("partial_rotary_factor").as_double(prf);
    } else if (tc.has("rope_theta")) {
        cfg_.rope_theta = tc.at("rope_theta").as_double(10000000.0);
    }
    cfg_.rotary_dim = (int)std::llround(cfg_.head_dim * prf);

    cfg_.gdn_num_k_heads = (int)tc.at("linear_num_key_heads").as_int();
    cfg_.gdn_k_head_dim  = (int)tc.at("linear_key_head_dim").as_int();
    cfg_.gdn_num_v_heads = (int)tc.at("linear_num_value_heads").as_int();
    cfg_.gdn_v_head_dim  = (int)tc.at("linear_value_head_dim").as_int();
    cfg_.gdn_conv_kernel = (int)tc.at("linear_conv_kernel_dim").as_int(4);
    cfg_.mtp_num_hidden_layers = tc.has("mtp_num_hidden_layers")
                                 ? (int)tc.at("mtp_num_hidden_layers").as_int(0)
                                 : (root.has("mtp_num_hidden_layers") ? (int)root.at("mtp_num_hidden_layers").as_int(0) : 0);
    cfg_.mtp_pos_shift = tc.has("mtp_pos_shift")
                         ? (int)tc.at("mtp_pos_shift").as_int(0)
                         : (root.has("mtp_pos_shift") ? (int)root.at("mtp_pos_shift").as_int(0) : 0);

    cfg_.is_linear.clear();
    for (const auto& lt : tc.at("layer_types").arr) {
        std::string s = lt.as_str();
        if (s == "linear_attention") cfg_.is_linear.push_back(true);
        else if (s == "full_attention") cfg_.is_linear.push_back(false);
        else throw std::runtime_error("Fail-closed unknown layer_type: " + s);
    }
    if ((int)cfg_.is_linear.size() != cfg_.num_layers) {
        throw std::runtime_error("layer_types length mismatch with num_hidden_layers");
    }

    // Fail-closed compiled-kernel geometry invariants (ADR-006)
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.head_dim != 256 || cfg_.rotary_dim != 64 || !cfg_.attn_output_gate ||
        cfg_.gdn_k_head_dim != 128 || cfg_.gdn_v_head_dim != 128 || cfg_.gdn_conv_kernel != 4 ||
        (cfg_.gdn_num_v_heads % cfg_.gdn_num_k_heads) != 0 ||
        (cfg_.num_heads % cfg_.num_kv_heads) != 0 || (cfg_.num_heads / cfg_.num_kv_heads) > 16) {
        throw std::runtime_error("Unsupported Qwen3Hybrid geometry for compiled kernels (ADR-006)");
    }

    if (const char* shared = std::getenv("XE_Q3_VERIFY_SHARED_KV");
        shared != nullptr && shared[0] == '1' && shared[1] == '\0') {
        if (kv_quant_ != Q3KvQuant::Bf16 || shard_.size != 1) {
            throw std::runtime_error("XE_Q3_VERIFY_SHARED_KV=1 requires BF16 KV on one GPU");
        }
        if (cfg_.num_heads != 24 || cfg_.num_kv_heads != 4 || cfg_.head_dim != 256) {
            throw std::runtime_error("XE_Q3_VERIFY_SHARED_KV=1 requires Q=24, KV=4, head_dim=256");
        }
        try {
            auto module = l0_.load_module(kernel_dir, "qwen3_verify_shared_kv",
                                          "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
            k_attn_verify_shared_kv_ = l0_.get_kernel(module, "q3_attn_verify_shared_kv");
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(
                std::string("XE_Q3_VERIFY_SHARED_KV=1: ") + e.what() +
                "\nBuild the module with ONLY_STEMS=qwen3_verify_shared_kv bash kernels/build_all.sh.");
        }
        std::printf("[qwen3_hybrid] Shared-KV Verify enabled (XE_Q3_VERIFY_SHARED_KV=1)\n");
    }

    global_.H   = cfg_.hidden_size;
    global_.I   = cfg_.intermediate_size;
    global_.Hq  = cfg_.num_heads;
    global_.Hkv = cfg_.num_kv_heads;
    global_.D   = cfg_.head_dim;
    global_.Hk  = cfg_.gdn_num_k_heads;
    global_.Hv  = cfg_.gdn_num_v_heads;
    local_ = q3_local_dims(global_, shard_);
    vocab_ = q3_vocab_rows(cfg_.vocab_size, shard_);
    if (k_lm_head_i8_ && vocab_.count % 16)
        throw std::runtime_error("Qwen3 INT8 head requires vocab_size divisible by 16");
    if (shard_.size > 1 && vocab_.count > 128 * 2048)
        throw std::runtime_error("Qwen3 TP: local vocab exceeds the top-64 scratch capacity");
    c_qkv_ = local_.c_qkv();

    if (xefitq_) {
        load_xefitq_weights(model_dir);
        return;
    }
    if (is_exl3_) {
        load_exl3_weights(model_dir);
        return;
    }

    // Fail-closed quantization_config validation (DNR-014 + ADR-006 + ADR-007 XeBit3/XeBit3.6m)
    const Q3QuantHeader qh = q3_validate_quant_config(root);
    const auto& qc = root.at("quantization_config");
    const int default_bits = qh.default_bits;
    const int default_hb = qh.default_had_block;
    const bool require_sign_sha = qh.require_sign_sha;
    xebit_tier_ = qh.xebit_tier;
    cfg_.had_seed = qh.had_seed;
    if (default_bits == 8) has_i8_tiers_ = true;

    std::unordered_map<std::string, Q3ModMeta> manifest;
    if (qc.has("quantized_modules") && qc.at("quantized_modules").type == JsonVal::Object) {
        for (const auto& kv : qc.at("quantized_modules").obj) {
            const auto& mv = kv.second;
            Q3ModMeta mm;
            if (mv.has("shape") && mv.at("shape").arr.size() == 2) {
                const auto& sh = mv.at("shape").arr;
                if (!sh[0].is_integral_number() || !sh[1].is_integral_number() || sh[0].i64 <= 0 || sh[1].i64 <= 0 ||
                    sh[0].i64 > INT_MAX || sh[1].i64 > INT_MAX) {
                    throw std::runtime_error("Fail-closed: shape of " + kv.first + " must be two positive integers");
                }
                mm.N = (int)sh[0].i64;
                mm.K = (int)sh[1].i64;
            }
            mm.had_block = mv.has("had_block") ? (int)mv.at("had_block").as_int()
                         : (mv.has("hadamard_block") ? (int)mv.at("hadamard_block").as_int() : default_hb);
            if (mm.had_block != 128 && mm.had_block != 64) {
                throw std::runtime_error("Fail-closed: unsupported per-module had_block=" +
                                         std::to_string(mm.had_block) + " for " + kv.first +
                                         " (require 128 or 64)");
            }
            if (mv.has("bits") && !mv.at("bits").is_integral_number()) {
                throw std::runtime_error("Fail-closed: bits of " + kv.first + " must be an integer");
            }
            mm.bits = mv.has("bits") ? (int)mv.at("bits").i64 : default_bits;
            if (mm.bits != 3 && mm.bits != 4 && mm.bits != 8) {
                throw std::runtime_error("Fail-closed: unsupported per-module bits=" +
                                         std::to_string(mm.bits) + " for " + kv.first +
                                         " (require 3, 4, or 8)");
            }
            mm.group_size = mv.has("group_size") ? (int)mv.at("group_size").as_int() : (mm.bits == 8 ? 0 : 16);
            mm.has_bias_corr = mv.has("bias_corr") ? mv.at("bias_corr").as_bool() : false;
            if (default_bits == 8 && mm.bits != 8) {
                throw std::runtime_error("Fail-closed: int8_had128_v1 requires bits=8 for every module (" + kv.first + ")");
            }
            if (mm.bits == 8) {
                // The 8-bit fields are read strictly: a missing, fractional or mistyped value must not default to
                // the accepted one.
                if (!mv.has("group_size") || !mv.at("group_size").is_integral_number() ||
                    !mv.has("had_block") || !mv.at("had_block").is_integral_number() ||
                    (mv.has("bias_corr") && mv.at("bias_corr").type != JsonVal::Bool)) {
                    throw std::runtime_error("Fail-closed: bits=8 module " + kv.first +
                                             " needs integer group_size and had_block (and a boolean bias_corr)");
                }
                if (default_bits != 8 && default_bits != 0) {
                    throw std::runtime_error("Fail-closed: bits=8 module " + kv.first +
                                             " is only valid in int8_had128_v1 or xebit_mixed_v1 checkpoints");
                }
                if (mm.had_block != 128 || mm.group_size != 0 || mm.has_bias_corr) {
                    throw std::runtime_error("Fail-closed: bits=8 requires int8_had128 (group_size=0, had_block=128, bias_corr=false) for " + kv.first);
                }
                has_i8_tiers_ = true;
            }
            manifest[strip_model_prefix(kv.first)] = mm;
        }
    }

    if (has_i8_tiers_) {
        load_i8_tier_kernels(kernel_dir);
    }

    // Pre-upload fail-closed VRAM budget check (tier-accurate: XeBit3 ~9.23 GiB, XeBit3.6m ~10.19 GiB, XeBit4 ~12.06 GiB;
    // checkpoints with 8-bit modules, XeBit5.8 and XeBit8.6, are counted per module)
    {
        int n_gdn = 0, n_full = 0;
        for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
        auto mod_bytes = [&](const std::string& mkey, size_t local_K, size_t local_N) -> size_t {
            int b = default_bits;
            auto it = manifest.find(mkey);
            if (it != manifest.end()) b = it->second.bits;
            if (b == 8) return local_K * local_N + local_N * sizeof(float);
            if (b == 3) return (3 * (local_K / 32)) * local_N * 4 + (local_K / 64) * local_N * 2 + local_N * 8;
            return (local_K / 8) * local_N * 4 + (local_K / 64) * local_N * 2 + local_N * 8;
        };
        size_t H = (size_t)local_.H, I = (size_t)local_.I;
        size_t hv_d = (size_t)local_.hv_d();
        size_t est_w = 0;
        if (!has_i8_tiers_) {  // the estimate of the 3/4-bit tiers is unchanged
            double bpw_scale = (default_bits == 3) ? (3.255 / 4.255) : ((default_bits == 0) ? (3.65 / 4.255) : 1.0);
            auto lin_b = [bpw_scale](size_t K, size_t N) -> size_t {
                return (size_t)(((K / 8) * N * 4 + (K / 64) * N * 2 + N * 8) * bpw_scale);
            };
            size_t gdn_l = lin_b(H, (size_t)local_.c_qkv() + hv_d) + lin_b(H, (size_t)2 * local_.Hv)
                         + lin_b(hv_d, H) + lin_b(H, 2 * I) + lin_b(I, H);
            size_t full_l = lin_b(H, (size_t)local_.qkv_gate_n()) + lin_b((size_t)local_.q_n(), H)
                          + lin_b(H, 2 * I) + lin_b(I, H);
            est_w = (size_t)n_gdn * gdn_l + (size_t)n_full * full_l;
        }
        for (int l = 0; has_i8_tiers_ && l < cfg_.num_layers; ++l) {
            const std::string lp = "layers." + std::to_string(l);
            if (cfg_.is_linear[l]) {
                est_w += mod_bytes(lp + ".linear_attn.in_proj_qkv", H, (size_t)local_.c_qkv())
                       + mod_bytes(lp + ".linear_attn.in_proj_z",   H, hv_d)
                       + mod_bytes(lp + ".linear_attn.in_proj_a",   H, (size_t)local_.Hv)
                       + mod_bytes(lp + ".linear_attn.in_proj_b",   H, (size_t)local_.Hv)
                       + mod_bytes(lp + ".linear_attn.out_proj",    hv_d, H);
            } else {
                est_w += mod_bytes(lp + ".self_attn.q_proj", H, (size_t)local_.Hq * 2 * local_.D)
                       + mod_bytes(lp + ".self_attn.k_proj", H, (size_t)local_.Hkv * local_.D)
                       + mod_bytes(lp + ".self_attn.v_proj", H, (size_t)local_.Hkv * local_.D)
                       + mod_bytes(lp + ".self_attn.o_proj", (size_t)local_.q_n(), H);
            }
            est_w += mod_bytes(lp + ".mlp.gate_proj", H, I)
                   + mod_bytes(lp + ".mlp.up_proj",   H, I)
                   + mod_bytes(lp + ".mlp.down_proj", I, H);
        }
        size_t emb_b = (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size * 2;
        if (k_lm_head_i8_) emb_b += (size_t)vocab_.count * ((size_t)cfg_.hidden_size + sizeof(float));
        else if (!cfg_.tie_word_embeddings) emb_b += (size_t)vocab_.count * (size_t)cfg_.hidden_size * 2;
        est_w += emb_b;
        size_t est_gdn = (size_t)n_gdn * ((size_t)local_.Hv * 128 * 128 * gdn_sstate_elem_bytes(gdn_state_dtype_) + 16ULL * c_qkv_ * 2);
        size_t est_kv = (size_t)n_full * q3_kv_layer_bytes(kv_quant_, local_, max_seq_);
        l0_.check_vram_budget(est_w + est_gdn + est_kv + (384ULL << 20), "Qwen3Hybrid (weights + GDN + KV + scratch)");
    }

    // Generate & upload Hadamard sign vectors (verify SHA-256 when sign_sha256_by_k is present)
    std::set<int> needed_k = {
        cfg_.hidden_size,
        cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim,
        cfg_.num_heads * cfg_.head_dim,
        cfg_.intermediate_size,
    };
    if (qc.has("sign_sha256_by_k")) {
        for (const auto& kv : qc.at("sign_sha256_by_k").obj) {
            size_t parsed = 0;
            int K = std::stoi(kv.first, &parsed);
            if (parsed != kv.first.size() || K <= 0 || K % 64 != 0) {
                throw std::runtime_error("Invalid sign_sha256_by_k key: " + kv.first);
            }
            auto signs = make_hadamard_signs(K, cfg_.had_seed, kv.second.as_str(), true);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            signs_by_k_[K] = d_s;
        }
    }
    for (int K : needed_k) {
        if (signs_by_k_.count(K)) continue;
        if (require_sign_sha) {
            throw std::runtime_error("Fail-closed DNR-014: required sign_sha256_by_k is missing entry for K=" + std::to_string(K));
        }
        if (K % 64 != 0) throw std::runtime_error("K not divisible by 64: " + std::to_string(K));
        auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
        void* d_s = l0_.alloc_device(signs.size(), 64);
        l0_.h2d(d_s, signs.data(), signs.size());
        l0_.sync();
        signs_by_k_[K] = d_s;
    }

    SafetensorsStore st;
    st.open_dir(model_dir);

    std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    SafetensorsStore::H2DStream weight_stream(l0_);
    const std::string emb_key = pfx + ".embed_tokens.weight";
    check_tensor(st.get(emb_key), emb_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
    embed_tokens_ = upload_bf16(l0_, st, emb_key, V * H, &weight_stream);
    const auto head_key = cfg_.tie_word_embeddings ? emb_key : "lm_head.weight";
    const auto& head = st.get(head_key);
    check_tensor(head, head_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
    if (k_lm_head_i8_) {
        const auto* rows = reinterpret_cast<const uint16_t*>(head.data) + (size_t)vocab_.begin * H;
        auto packed = upload_bf16_rows_as_int8_vnni(l0_, rows, vocab_.count, cfg_.hidden_size);
        lm_head_ = packed.q_pack;
        lm_scales_ = packed.d_row;
    } else if (cfg_.tie_word_embeddings) {
        lm_head_ = row_ptr(embed_tokens_, vocab_.begin, cfg_.hidden_size);
    } else if (vocab_.begin == 0 && vocab_.count == cfg_.vocab_size) {
        lm_head_ = upload_bf16(l0_, st, head_key, V * H, &weight_stream);
    } else {
        const auto* rows = reinterpret_cast<const uint16_t*>(head.data) + (size_t)vocab_.begin * H;
        const size_t bytes = (size_t)vocab_.count * H * 2;
        lm_head_ = l0_.alloc_device(bytes, 64);
        l0_.h2d(lm_head_, rows, bytes);
        l0_.sync();
    }
    final_norm_ = upload_bf16(l0_, st, pfx + ".norm.weight", H);

    d_inv_freq_ = upload_rope_inv_freq(l0_, cfg_.rotary_dim, cfg_.rope_theta);

    const int hv_d = global_.hv_d();
    const int qkv_gate_n = global_.qkv_gate_n();
    const int o_k = global_.q_n();
    const int g_c_qkv = global_.c_qkv();
    // What this rank loads (without --tp these are the whole tensors).
    const auto in_cols = q3_gdn_in_proj_cols(global_, local_, shard_); // q, k, v, z, a, b
    const std::vector<Q3Range> qkvz_cols(in_cols.begin(), in_cols.begin() + 4);
    const std::vector<Q3Range> ab_cols = {{in_cols[4].begin - g_c_qkv - hv_d, in_cols[4].count},
                                          {in_cols[5].begin - g_c_qkv - hv_d, in_cols[5].count}};
    const std::vector<Q3Range> conv_rows(in_cols.begin(), in_cols.begin() + 3);
    const Q3Range gdn_heads{shard_.rank * local_.Hv, local_.Hv};
    const auto qkv_cols = q3_qkv_gate_cols(global_, local_, shard_);
    const auto gu_cols = q3_gate_up_cols(global_, local_, shard_);
    const Q3Range out_k{shard_.rank * local_.hv_d(), local_.hv_d()};
    const Q3Range o_proj_k{shard_.rank * local_.q_n(), local_.q_n()};
    const Q3Range down_k{shard_.rank * local_.I, local_.I};
    auto signs_at = [&](int full_K, int k0) {
        return static_cast<void*>(static_cast<int8_t*>(signs_by_k_.at(full_K)) + k0);
    };

    StagingBuf stage(l0_, 128ULL * 1024 * 1024, weight_stream);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_linear = cfg_.is_linear[l];
        std::string lp = pfx + ".layers." + std::to_string(l);
        lw.input_layernorm          = upload_bf16(l0_, st, lp + ".input_layernorm.weight", H);
        lw.post_attention_layernorm = upload_bf16(l0_, st, lp + ".post_attention_layernorm.weight", H);

        if (lw.is_linear) {
            {
                auto storage_tag = [&](const std::string& p) -> int64_t {
                    if (st.has(p + ".i8_weight")) return -8;
                    const auto& q = st.get(p + ".q_pack");
                    return q.shape.empty() ? -1 : q.shape[0];  // -1: not fused; load_fused_linear rejects the shape
                };
                int64_t r_qkv = storage_tag(lp + ".linear_attn.in_proj_qkv");
                int64_t r_z   = storage_tag(lp + ".linear_attn.in_proj_z");
                int64_t r_a   = storage_tag(lp + ".linear_attn.in_proj_a");
                int64_t r_b   = storage_tag(lp + ".linear_attn.in_proj_b");
                const int fused_local_n = c_qkv_ + local_.hv_d() + 2 * local_.Hv;
                const bool pitch_ok = (r_qkv != -8) || ((fused_local_n % 32) == 0);
                if (r_qkv == r_z && r_qkv == r_a && r_qkv == r_b && pitch_ok) {
                    lw.in_proj_qkvz = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z",
                         lp + ".linear_attn.in_proj_a",   lp + ".linear_attn.in_proj_b"},
                        default_hb, cfg_.hidden_size, global_.in_proj_n(), default_bits, manifest, in_cols, {},
                        q3_gdn_in_proj_parts(global_));
                    lw.ab_fused = true;
                } else {
                    lw.in_proj_qkvz = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z"},
                        default_hb, cfg_.hidden_size, g_c_qkv + hv_d, default_bits, manifest, qkvz_cols, {},
                        q3_gdn_qkvz_parts(global_));
                    lw.in_proj_ab = load_fused_linear(l0_, st, stage,
                        {lp + ".linear_attn.in_proj_a", lp + ".linear_attn.in_proj_b"},
                        default_hb, cfg_.hidden_size, 2 * cfg_.gdn_num_v_heads, default_bits, manifest, ab_cols, {},
                        q3_gdn_ab_parts(global_));
                    lw.ab_fused = false;
                }
            }
            lw.gdn_out_proj = load_fused_linear(l0_, st, stage,
                {lp + ".linear_attn.out_proj"}, default_hb, hv_d, cfg_.hidden_size, default_bits, manifest, {}, out_k);
            lw.gdn_out_proj.signs = signs_at(hv_d, out_k.begin);
            {
                const auto& tc = st.get(lp + ".linear_attn.conv1d.weight");
                if (tc.shape.size() != 3 || tc.shape[0] != g_c_qkv || tc.shape[1] != 1 || tc.shape[2] != 4)
                    throw std::runtime_error("Unexpected conv1d.weight shape on " + lp);
                const auto& ta = st.get(lp + ".linear_attn.A_log");
                if (ta.shape.size() != 1 || ta.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected A_log shape on " + lp);
                const auto& td = st.get(lp + ".linear_attn.dt_bias");
                if (td.shape.size() != 1 || td.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected dt_bias shape on " + lp);
                const auto& tn = st.get(lp + ".linear_attn.norm.weight");
                if (tn.shape.size() != 1 || tn.shape[0] != cfg_.gdn_v_head_dim)
                    throw std::runtime_error("Unexpected linear_attn.norm.weight shape on " + lp);
            }
            lw.conv1d_w   = upload_bf16_rows(l0_, st, lp + ".linear_attn.conv1d.weight", (size_t)g_c_qkv, 4, conv_rows);
            lw.A_log      = upload_f32_range(l0_, st, lp + ".linear_attn.A_log", (size_t)cfg_.gdn_num_v_heads, gdn_heads);
            lw.dt_bias    = upload_f32_range(l0_, st, lp + ".linear_attn.dt_bias", (size_t)cfg_.gdn_num_v_heads, gdn_heads);
            lw.gdn_norm_w = upload_as_bf16(l0_, st, lp + ".linear_attn.norm.weight", (size_t)cfg_.gdn_v_head_dim);
        } else {
            lw.q_norm = upload_bf16(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
            lw.k_norm = upload_bf16(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            lw.qkv_gate_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
                default_hb, cfg_.hidden_size, qkv_gate_n, default_bits, manifest, qkv_cols, {}, q3_qkv_gate_parts(global_));
            lw.attn_o_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.o_proj"}, default_hb, o_k, cfg_.hidden_size, default_bits, manifest, {}, o_proj_k);
            lw.attn_o_proj.signs = signs_at(o_k, o_proj_k.begin);
        }

        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, default_hb, cfg_.hidden_size, 2 * cfg_.intermediate_size, default_bits, manifest, gu_cols,
            {}, q3_gate_up_parts(global_));
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, default_hb, cfg_.intermediate_size, cfg_.hidden_size, default_bits, manifest, {}, down_k);
        lw.mlp_down.signs = signs_at(cfg_.intermediate_size, down_k.begin);
        for (Q3PackedLinear* lin : {&lw.in_proj_qkvz, &lw.in_proj_ab, &lw.qkv_gate_proj, &lw.mlp_gate_up}) {
            if (lin->q_pack != nullptr) lin->signs = signs_at(cfg_.hidden_size, 0);
        }
    }
    l0_.sync();

    const char* nm_env = std::getenv("XE_NO_MTP");
    const bool no_mtp = (nm_env != nullptr && nm_env[0] != '\0' && std::strcmp(nm_env, "0") != 0) || num_slots_ > 1;
    const bool has_embedded_mtp = st.has("mtp.pre_fc_norm_embedding.weight") ||
                                  st.has("model.mtp.pre_fc_norm_embedding.weight");
    checkpoint_mtp_ = !no_mtp && (has_embedded_mtp || !mtp_weights_path_.empty());
    if (shard_.rank == 0 && !no_mtp && (!mtp_weights_path_.empty() || has_embedded_mtp)) {
        SafetensorsStore mtp_st_owned;
        if (!mtp_weights_path_.empty()) {
            std::filesystem::path mp(mtp_weights_path_);
            if (!std::filesystem::exists(mp)) {
                throw std::runtime_error("Fail-closed: --mtp-weights path does not exist: " + mtp_weights_path_);
            }
            if (std::filesystem::is_directory(mp)) {
                std::string cfg_path = (mp / "config.json").string();
                std::ifstream mifs(cfg_path);
                if (mifs) {
                    std::string mtxt((std::istreambuf_iterator<char>(mifs)), std::istreambuf_iterator<char>());
                    JsonVal mroot = JsonParser::parse(mtxt);
                    const JsonVal& mtc = mroot.has("text_config") ? mroot.at("text_config") : mroot;
                    int mh  = mtc.has("hidden_size") ? (int)mtc.at("hidden_size").as_int() : global_.H;
                    int mi  = mtc.has("intermediate_size") ? (int)mtc.at("intermediate_size").as_int() : global_.I;
                    int mhq = mtc.has("num_attention_heads") ? (int)mtc.at("num_attention_heads").as_int() : global_.Hq;
                    int mhkv = mtc.has("num_key_value_heads") ? (int)mtc.at("num_key_value_heads").as_int() : global_.Hkv;
                    int md  = mtc.has("head_dim") ? (int)mtc.at("head_dim").as_int() : global_.D;
                    int ml  = mtc.has("mtp_num_hidden_layers") ? (int)mtc.at("mtp_num_hidden_layers").as_int(1) : 1;
                    if (!q3_validate_mtp_geometry(global_, mh, mi, mhq, mhkv, md, ml)) {
                        throw std::runtime_error("Fail-closed: MTP checkpoint geometry mismatch in " + mtp_weights_path_);
                    }
                    if (mtc.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mtc.at("mtp_pos_shift").as_int(0);
                    else if (mroot.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mroot.at("mtp_pos_shift").as_int(0);
                }
                mtp_st_owned.open_dir(mtp_weights_path_);
            } else {
                mtp_st_owned.open_file(mtp_weights_path_);
            }
        }
        const SafetensorsStore& mst = mtp_weights_path_.empty() ? st : mtp_st_owned;
        std::string mpfx = mst.has("mtp.pre_fc_norm_embedding.weight") ? "mtp"
                         : (mst.has("model.mtp.pre_fc_norm_embedding.weight") ? "model.mtp" : "");
        if (mpfx.empty()) {
            throw std::runtime_error("Fail-closed: no mtp.pre_fc_norm_embedding.weight found in " +
                                     (mtp_weights_path_.empty() ? model_dir_ : mtp_weights_path_));
        }

        const int g_H = global_.H, g_I = global_.I, g_Hq = global_.Hq, g_Hkv = global_.Hkv, g_D = global_.D;
        const int g_qkv_n = global_.qkv_gate_n();
        const int g_o_k = global_.q_n();
        if ((g_H % 128) != 0 || ((2 * g_H) % 128) != 0 || (g_o_k % 128) != 0 ||
            (g_I % 128) != 0 || (g_qkv_n % 16) != 0) {
            throw std::runtime_error("Fail-closed: Qwen3 MTP dims must align to 128 (K) and 16 (N)");
        }

        d_mtp_pre_fc_norm_emb_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_embedding.weight", (size_t)g_H);
        d_mtp_pre_fc_norm_hid_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_hidden.weight", (size_t)g_H);
        d_mtp_norm_w_          = upload_as_bf16(l0_, mst, mpfx + ".norm.weight", (size_t)g_H);

        const std::string mlp0 = mpfx + ".layers.0";
        mtp_layer_.is_linear = false;
        mtp_layer_.input_layernorm          = upload_as_bf16(l0_, mst, mlp0 + ".input_layernorm.weight", (size_t)g_H);
        mtp_layer_.post_attention_layernorm = upload_as_bf16(l0_, mst, mlp0 + ".post_attention_layernorm.weight", (size_t)g_H);
        mtp_layer_.q_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.q_norm.weight", (size_t)g_D);
        mtp_layer_.k_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.k_norm.weight", (size_t)g_D);

        auto get_or_make_signs = [&](int K) -> void* {
            auto it = signs_by_k_.find(K);
            if (it != signs_by_k_.end()) return it->second;
            auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            signs_by_k_[K] = d_s;
            return d_s;
        };

        const bool fc_xebit = mst.has(mpfx + ".fc.q_pack");
        if (fc_xebit) {
            mtp_fc_w_ = load_fused_linear(l0_, mst, stage, {mpfx + ".fc"}, default_hb, 2 * g_H, g_H,
                                          default_bits, manifest);
            mtp_fc_w_.signs = get_or_make_signs(2 * g_H);
        } else {
            auto fc_rows = read_tv_bf16_2d(mst, mpfx + ".fc.weight", g_H, 2 * g_H);
            mtp_fc_w_ = upload_q3_i8_vnni(l0_, fc_rows.data(), g_H, 2 * g_H);
        }

        const bool layer_xebit = mst.has(mlp0 + ".self_attn.q_proj.q_pack");
        if (layer_xebit) {
            mtp_layer_.qkv_gate_proj = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".self_attn.q_proj", mlp0 + ".self_attn.k_proj", mlp0 + ".self_attn.v_proj"},
                default_hb, g_H, g_qkv_n, default_bits, manifest, {}, {}, q3_qkv_gate_parts(global_));
            mtp_layer_.qkv_gate_proj.signs = get_or_make_signs(g_H);
            mtp_layer_.attn_o_proj = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".self_attn.o_proj"}, default_hb, g_o_k, g_H, default_bits, manifest);
            mtp_layer_.attn_o_proj.signs = get_or_make_signs(g_o_k);
            mtp_layer_.mlp_gate_up = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".mlp.gate_proj", mlp0 + ".mlp.up_proj"}, default_hb, g_H, 2 * g_I, default_bits, manifest, {}, {}, q3_gate_up_parts(global_));
            mtp_layer_.mlp_gate_up.signs = get_or_make_signs(g_H);
            mtp_layer_.mlp_down = load_fused_linear(l0_, mst, stage,
                {mlp0 + ".mlp.down_proj"}, default_hb, g_I, g_H, default_bits, manifest);
            mtp_layer_.mlp_down.signs = get_or_make_signs(g_I);
        } else {
            auto qw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.q_proj.weight", (int64_t)g_Hq * 2 * g_D, g_H);
            auto kw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.k_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            auto vw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.v_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            std::vector<uint16_t> qkv_w;
            qkv_w.reserve(qw.size() + kw.size() + vw.size());
            qkv_w.insert(qkv_w.end(), qw.begin(), qw.end());
            qkv_w.insert(qkv_w.end(), kw.begin(), kw.end());
            qkv_w.insert(qkv_w.end(), vw.begin(), vw.end());
            mtp_layer_.qkv_gate_proj = upload_q3_i8_vnni(l0_, qkv_w.data(), g_qkv_n, g_H);

            auto ow = read_tv_bf16_2d(mst, mlp0 + ".self_attn.o_proj.weight", g_H, g_o_k);
            mtp_layer_.attn_o_proj = upload_q3_i8_vnni(l0_, ow.data(), g_H, g_o_k);

            auto gw = read_tv_bf16_2d(mst, mlp0 + ".mlp.gate_proj.weight", g_I, g_H);
            auto uw = read_tv_bf16_2d(mst, mlp0 + ".mlp.up_proj.weight", g_I, g_H);
            std::vector<uint16_t> gu_w;
            gu_w.reserve(gw.size() + uw.size());
            gu_w.insert(gu_w.end(), gw.begin(), gw.end());
            gu_w.insert(gu_w.end(), uw.begin(), uw.end());
            mtp_layer_.mlp_gate_up = upload_q3_i8_vnni(l0_, gu_w.data(), 2 * g_I, g_H);

            auto dw = read_tv_bf16_2d(mst, mlp0 + ".mlp.down_proj.weight", g_H, g_I);
            mtp_layer_.mlp_down = upload_q3_i8_vnni(l0_, dw.data(), g_H, g_I);
        }
        cfg_.has_mtp = true;
        cfg_.mtp_num_hidden_layers = std::max(1, cfg_.mtp_num_hidden_layers);
        if (!mtp_weights_path_.empty()) mtp_st_owned.close_all();
        std::printf("[qwen3_mtp] Loaded native MTP layer (fc=%s, layer=%s, pos_shift=%d, src=%s)\n",
                    fc_xebit ? "XeBit" : "INT8_VNNI", layer_xebit ? "XeBit" : "INT8_VNNI",
                    cfg_.mtp_pos_shift, mtp_weights_path_.empty() ? "model" : mtp_weights_path_.c_str());
    }
    st.close_all();
}

void Qwen3HybridEngine::load_xefitq_weights(const std::string& model_dir) {
    if (!xefitq_) throw std::runtime_error("Fail-closed: load_xefitq_weights without XeFitqState");
    xebit_tier_ = xefitq_->is_v4p1 ? "KroQ" : "KroQ (v4.0)";

    SafetensorsStore st;
    st.open_dir(model_dir);
    const std::string pfx = (st.has("model.language_model.embed_tokens.weight") ||
                             !find_kroq_zipf_header_key(st, "model.language_model.embed_tokens").empty())
                            ? "model.language_model"
                            : "model";
    const int H = cfg_.hidden_size;
    const int D = cfg_.head_dim;
    const size_t V = static_cast<size_t>(cfg_.vocab_size);

    SafetensorsStore::H2DStream weight_stream(l0_);
    const std::string emb_base = pfx + ".embed_tokens";
    if (st.has(emb_base + ".xez4.header")) {
        std::vector<uint16_t> emb_bf16 = decode_q3_zipf_bf16(st, emb_base, cfg_.vocab_size, H);
        const size_t emb_bytes = emb_bf16.size() * sizeof(uint16_t);
        embed_tokens_ = l0_.alloc_device(emb_bytes, 64);
        l0_.h2d(embed_tokens_, emb_bf16.data(), emb_bytes);
        l0_.sync();
        xefitq_->zipf_embed_loaded = true;
    } else {
        const std::string emb_key = emb_base + ".weight";
        check_tensor(st.get(emb_key), emb_key, "BF16", {cfg_.vocab_size, H});
        embed_tokens_ = upload_bf16(l0_, st, emb_key, V * static_cast<size_t>(H), &weight_stream);
    }

    if (cfg_.tie_word_embeddings) {
        lm_head_ = static_cast<uint16_t*>(embed_tokens_) + static_cast<size_t>(vocab_.begin) * static_cast<size_t>(H);
    } else if (st.has("lm_head.xez4.header")) {
        std::vector<uint16_t> head_bf16 = decode_q3_zipf_bf16(st, "lm_head", cfg_.vocab_size, H);
        const size_t off = static_cast<size_t>(vocab_.begin) * static_cast<size_t>(H);
        const size_t cnt = static_cast<size_t>(vocab_.count) * static_cast<size_t>(H);
        const size_t bytes = cnt * sizeof(uint16_t);
        lm_head_ = l0_.alloc_device(bytes, 64);
        l0_.h2d(lm_head_, head_bf16.data() + off, bytes);
        l0_.sync();
    } else {
        const std::string head_key = "lm_head.weight";
        check_tensor(st.get(head_key), head_key, "BF16", {cfg_.vocab_size, H});
        lm_head_ = upload_bf16_rows(l0_, st, head_key, V, static_cast<size_t>(H), {{vocab_.begin, vocab_.count}});
    }

    final_norm_ = upload_bf16(l0_, st, pfx + ".norm.weight", static_cast<size_t>(H));
    d_inv_freq_ = upload_rope_inv_freq(l0_, cfg_.rotary_dim, cfg_.rope_theta);

    const XeFitqV4ShardSpec row_shard{
        shard_.size > 1 ? XeFitqV4ShardAxis::RowN : XeFitqV4ShardAxis::None, shard_.rank, shard_.size};
    const XeFitqV4ShardSpec col_shard{
        shard_.size > 1 ? XeFitqV4ShardAxis::ColK : XeFitqV4ShardAxis::None, shard_.rank, shard_.size};

    const int g_c_qkv = global_.c_qkv();
    constexpr int Dg = Q3Dims::kGdnDim;
    const int hk0 = shard_.rank * local_.Hk;
    const int hv0 = shard_.rank * local_.Hv;
    const std::vector<Q3Range> conv_rows = (shard_.size == 1)
        ? std::vector<Q3Range>{{0, g_c_qkv}}
        : std::vector<Q3Range>{{hk0 * Dg, local_.Hk * Dg},
                               {global_.Hk * Dg + hk0 * Dg, local_.Hk * Dg},
                               {2 * global_.Hk * Dg + hv0 * Dg, local_.hv_d()}};
    const Q3Range hv_heads{hv0, local_.Hv};

    auto make_packed = [&](Q3XeFitqLinearEntry&& e, int k_dim, int n_dim) -> Q3PackedLinear {
        e.k_dim = k_dim;
        e.total_n = n_dim;
        Q3PackedLinear out;
        out.K = k_dim;
        out.N = n_dim;
        out.had_block = 0;
        out.bits = 0;
        out.xefitq_id = xefitq_->add_entry(std::move(e));
        return out;
    };

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string lpfx = pfx + ".layers." + std::to_string(l);
        lw.is_linear = cfg_.is_linear[l];
        lw.input_layernorm          = upload_bf16(l0_, st, lpfx + ".input_layernorm.weight", static_cast<size_t>(H));
        lw.post_attention_layernorm = upload_bf16(l0_, st, lpfx + ".post_attention_layernorm.weight", static_cast<size_t>(H));

        if (lw.is_linear) {
            Q3XeFitqLinearEntry qkvz_e;
            const std::string qkv_key  = lpfx + ".linear_attn.in_proj_qkv";
            const std::string z_key    = lpfx + ".linear_attn.in_proj_z";
            const std::string qkvz_key = lpfx + ".linear_attn.in_proj_qkvz";
            if (XeFitqV4Linear::has_layer(st, qkv_key) && XeFitqV4Linear::has_layer(st, z_key)) {
                if (shard_.size == 1) {
                    qkvz_e.parts.resize(2);
                    qkvz_e.parts[0].load_shard(l0_, st, &weight_stream, qkv_key, 0, c_qkv_, {});
                    qkvz_e.parts[1].load_shard(l0_, st, &weight_stream, z_key, c_qkv_, local_.hv_d(), {});
                } else {
                    qkvz_e.parts.resize(4);
                    qkvz_e.parts[0].load_row_slice(l0_, st, &weight_stream, qkv_key,
                                                   static_cast<uint32_t>(hk0 * Dg),
                                                   static_cast<uint32_t>(local_.Hk * Dg), 0);
                    qkvz_e.parts[1].load_row_slice(l0_, st, &weight_stream, qkv_key,
                                                   static_cast<uint32_t>((global_.Hk + hk0) * Dg),
                                                   static_cast<uint32_t>(local_.Hk * Dg), local_.Hk * Dg);
                    qkvz_e.parts[2].load_row_slice(l0_, st, &weight_stream, qkv_key,
                                                   static_cast<uint32_t>((2 * global_.Hk + hv0) * Dg),
                                                   static_cast<uint32_t>(local_.hv_d()), 2 * local_.Hk * Dg);
                    qkvz_e.parts[3].load_shard(l0_, st, &weight_stream, z_key, c_qkv_, local_.hv_d(), row_shard);
                }
            } else if (XeFitqV4Linear::has_layer(st, qkvz_key)) {
                if (shard_.size == 1) {
                    qkvz_e.parts.resize(1);
                    qkvz_e.parts[0].load_shard(l0_, st, &weight_stream, qkvz_key, 0, c_qkv_ + local_.hv_d(), {});
                } else {
                    qkvz_e.parts.resize(4);
                    qkvz_e.parts[0].load_row_slice(l0_, st, &weight_stream, qkvz_key,
                                                   static_cast<uint32_t>(hk0 * Dg),
                                                   static_cast<uint32_t>(local_.Hk * Dg), 0);
                    qkvz_e.parts[1].load_row_slice(l0_, st, &weight_stream, qkvz_key,
                                                   static_cast<uint32_t>((global_.Hk + hk0) * Dg),
                                                   static_cast<uint32_t>(local_.Hk * Dg), local_.Hk * Dg);
                    qkvz_e.parts[2].load_row_slice(l0_, st, &weight_stream, qkvz_key,
                                                   static_cast<uint32_t>((2 * global_.Hk + hv0) * Dg),
                                                   static_cast<uint32_t>(local_.hv_d()), 2 * local_.Hk * Dg);
                    qkvz_e.parts[3].load_row_slice(l0_, st, &weight_stream, qkvz_key,
                                                   static_cast<uint32_t>(g_c_qkv + hv0 * Dg),
                                                   static_cast<uint32_t>(local_.hv_d()), c_qkv_);
                }
            } else {
                throw std::runtime_error("Fail-closed: missing XeFITQ GDN in_proj_qkv/z on " + lpfx);
            }
            lw.in_proj_qkvz = make_packed(std::move(qkvz_e), H, c_qkv_ + local_.hv_d());
            lw.ab_fused = false;

            const std::string a_key = lpfx + ".linear_attn.in_proj_a";
            const std::string b_key = lpfx + ".linear_attn.in_proj_b";
            if (XeFitqV4Linear::has_layer(st, a_key) && XeFitqV4Linear::has_layer(st, b_key)) {
                Q3XeFitqLinearEntry ab_e;
                ab_e.parts.resize(2);
                ab_e.parts[0].load_shard(l0_, st, &weight_stream, a_key, 0, local_.Hv, row_shard);
                ab_e.parts[1].load_shard(l0_, st, &weight_stream, b_key, local_.Hv, local_.Hv, row_shard);
                lw.in_proj_ab = make_packed(std::move(ab_e), H, 2 * local_.Hv);
            } else {
                auto a_all = read_tv_bf16_2d(st, a_key + ".weight", cfg_.gdn_num_v_heads, H);
                auto b_all = read_tv_bf16_2d(st, b_key + ".weight", cfg_.gdn_num_v_heads, H);
                std::vector<uint16_t> ab_rows;
                ab_rows.reserve(2u * static_cast<size_t>(local_.Hv) * static_cast<size_t>(H));
                ab_rows.insert(ab_rows.end(), a_all.begin() + static_cast<size_t>(hv0) * H,
                               a_all.begin() + static_cast<size_t>(hv0 + local_.Hv) * H);
                ab_rows.insert(ab_rows.end(), b_all.begin() + static_cast<size_t>(hv0) * H,
                               b_all.begin() + static_cast<size_t>(hv0 + local_.Hv) * H);
                lw.in_proj_ab = upload_q3_i8_vnni(l0_, ab_rows.data(), 2 * local_.Hv, H);
            }

            {
                Q3XeFitqLinearEntry out_e;
                out_e.parts.resize(1);
                out_e.parts[0].load_shard(l0_, st, &weight_stream, lpfx + ".linear_attn.out_proj", 0, H, col_shard);
                lw.gdn_out_proj = make_packed(std::move(out_e), local_.hv_d(), H);
            }

            const auto& tc = st.get(lpfx + ".linear_attn.conv1d.weight");
            if (tc.shape.size() != 3 || tc.shape[0] != g_c_qkv || tc.shape[1] != 1 || tc.shape[2] != 4)
                throw std::runtime_error("Unexpected conv1d.weight shape on " + lpfx);
            lw.conv1d_w   = upload_bf16_rows(l0_, st, lpfx + ".linear_attn.conv1d.weight", static_cast<size_t>(g_c_qkv), 4, conv_rows);
            lw.A_log      = upload_f32_range(l0_, st, lpfx + ".linear_attn.A_log", static_cast<size_t>(cfg_.gdn_num_v_heads), hv_heads);
            lw.dt_bias    = upload_f32_range(l0_, st, lpfx + ".linear_attn.dt_bias", static_cast<size_t>(cfg_.gdn_num_v_heads), hv_heads);
            lw.gdn_norm_w = upload_as_bf16(l0_, st, lpfx + ".linear_attn.norm.weight", static_cast<size_t>(cfg_.gdn_v_head_dim));
        } else {
            lw.q_norm = upload_bf16(l0_, st, lpfx + ".self_attn.q_norm.weight", static_cast<size_t>(D));
            lw.k_norm = upload_bf16(l0_, st, lpfx + ".self_attn.k_norm.weight", static_cast<size_t>(D));

            Q3XeFitqLinearEntry qkv_e;
            const std::string q_key = lpfx + ".self_attn.q_proj";
            const std::string k_key = lpfx + ".self_attn.k_proj";
            const std::string v_key = lpfx + ".self_attn.v_proj";
            const int q_n = local_.Hq * 2 * D;
            const int kv_n = local_.Hkv * D;
            if (XeFitqV4Linear::has_layer(st, q_key) && XeFitqV4Linear::has_layer(st, k_key) &&
                XeFitqV4Linear::has_layer(st, v_key)) {
                qkv_e.parts.resize(3);
                qkv_e.parts[0].load_shard(l0_, st, &weight_stream, q_key, 0, q_n, row_shard);
                qkv_e.parts[1].load_shard(l0_, st, &weight_stream, k_key, q_n, kv_n, row_shard);
                qkv_e.parts[2].load_shard(l0_, st, &weight_stream, v_key, q_n + kv_n, kv_n, row_shard);
                qkv_e.is_qkv_triple = true;
            } else {
                const std::string qkv_key = lpfx + ".self_attn.qkv_proj";
                if (shard_.size == 1) {
                    qkv_e.parts.resize(1);
                    qkv_e.parts[0].load_shard(l0_, st, &weight_stream, qkv_key, 0, local_.qkv_gate_n(), {});
                } else {
                    const auto cols = q3_qkv_gate_cols(global_, local_, shard_);
                    qkv_e.parts.resize(cols.size());
                    int off = 0;
                    for (size_t ci = 0; ci < cols.size(); ++ci) {
                        qkv_e.parts[ci].load_row_slice(l0_, st, &weight_stream, qkv_key,
                                                       static_cast<uint32_t>(cols[ci].begin),
                                                       static_cast<uint32_t>(cols[ci].count), off);
                        off += cols[ci].count;
                    }
                }
            }
            lw.qkv_gate_proj = make_packed(std::move(qkv_e), H, local_.qkv_gate_n());

            Q3XeFitqLinearEntry o_e;
            o_e.parts.resize(1);
            o_e.parts[0].load_shard(l0_, st, &weight_stream, lpfx + ".self_attn.o_proj", 0, H, col_shard);
            lw.attn_o_proj = make_packed(std::move(o_e), local_.q_n(), H);
        }

        {
            Q3XeFitqLinearEntry gu_e;
            const std::string g_key  = lpfx + ".mlp.gate_proj";
            const std::string u_key  = lpfx + ".mlp.up_proj";
            const std::string gu_key = lpfx + ".mlp.gate_up_proj";
            if (XeFitqV4Linear::has_layer(st, g_key) && XeFitqV4Linear::has_layer(st, u_key)) {
                gu_e.parts.resize(2);
                gu_e.parts[0].load_shard(l0_, st, &weight_stream, g_key, 0, local_.I, row_shard);
                gu_e.parts[1].load_shard(l0_, st, &weight_stream, u_key, local_.I, local_.I, row_shard);
                gu_e.is_gate_up_pair = true;
            } else if (XeFitqV4Linear::has_layer(st, gu_key)) {
                if (shard_.size == 1) {
                    gu_e.parts.resize(1);
                    gu_e.parts[0].load_shard(l0_, st, &weight_stream, gu_key, 0, 2 * local_.I, {});
                } else {
                    const auto cols = q3_gate_up_cols(global_, local_, shard_);
                    gu_e.parts.resize(2);
                    gu_e.parts[0].load_row_slice(l0_, st, &weight_stream, gu_key,
                                                 static_cast<uint32_t>(cols[0].begin),
                                                 static_cast<uint32_t>(cols[0].count), 0);
                    gu_e.parts[1].load_row_slice(l0_, st, &weight_stream, gu_key,
                                                 static_cast<uint32_t>(cols[1].begin),
                                                 static_cast<uint32_t>(cols[1].count), local_.I);
                    gu_e.is_gate_up_pair = true;
                }
            } else {
                throw std::runtime_error("Fail-closed: missing XeFITQ MLP gate/up on " + lpfx);
            }
            lw.mlp_gate_up = make_packed(std::move(gu_e), H, 2 * local_.I);

            Q3XeFitqLinearEntry dn_e;
            dn_e.parts.resize(1);
            dn_e.parts[0].load_shard(l0_, st, &weight_stream, lpfx + ".mlp.down_proj", 0, H, col_shard);
            lw.mlp_down = make_packed(std::move(dn_e), local_.I, H);
        }
    }
    l0_.sync();
    st.close_all();
}

// Native EXL3 (mul1) checkpoint: every quantized HF linear becomes one packed part of its fused projection (see
// qwen3_exl3.hpp). The embedding, norms, GDN conv/A_log/dt_bias and the tiny in_proj_a/in_proj_b stay plain.
void Qwen3HybridEngine::load_exl3_weights(const std::string& model_dir) {
    const Exl3Config ecfg = Exl3Config::load_dir(model_dir);
    exl3_prefill_dtype_ = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
    (void)exl3_parse_dense_i8_env(std::getenv("XE_EXL3_DENSE_I8")); // validated; the spine stays native EXL3 here
    std::ostringstream tier;
    tier << "EXL3-" << std::fixed << std::setprecision(2) << ecfg.bits << "bpw";
    xebit_tier_ = tier.str();

    SafetensorsStore st;
    st.open_dir(model_dir);
    const std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    const int H = cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;

    // Presence + geometry gate over the whole checkpoint before any upload.
    std::vector<Q3Exl3LayerPlan> plans;
    plans.reserve(cfg_.num_layers);
    size_t est_w = V * (size_t)H * 2;
    std::array<int, 17> bits_hist{};
    auto account = [&](const Q3Exl3LinearPlan& p) {
        for (const auto& part : p.parts) {
            const Exl3TensorMeta& m = ecfg.require_exl3_mul1(part.base);
            q3_exl3_check_part_geometry(part, m.bits2);
            if (!st.has(part.base + ".trellis") || !st.has(part.base + ".suh") || !st.has(part.base + ".svh")) {
                throw std::runtime_error("Fail-closed: EXL3 tensors missing for " + part.base);
            }
            est_w += q3_exl3_part_device_bytes(part.K, part.N, m.bits2);
            ++bits_hist[(size_t)m.bits2];
        }
    };
    for (int l = 0; l < cfg_.num_layers; ++l) {
        plans.push_back(q3_exl3_layer_plan_tp(pfx + ".layers." + std::to_string(l), cfg_.is_linear[l], global_, local_, shard_));
        const Q3Exl3LayerPlan& lp = plans.back();
        for (const Q3Exl3LinearPlan* p : {&lp.in_proj_qkvz, &lp.out_proj, &lp.qkv_gate, &lp.o_proj, &lp.gate_up, &lp.down}) {
            account(*p);
        }
    }
    const bool head_exl3 = ecfg.find_matrix("lm_head") != nullptr;
    Q3Exl3LinearPlan head_plan;
    if (head_exl3) {
        if ((vocab_.begin & 127) != 0 || (vocab_.count & 127) != 0) {
            throw std::runtime_error("Fail-closed: native EXL3 lm_head TP shard needs 128-aligned vocab slice (begin=" +
                                     std::to_string(vocab_.begin) + ", count=" + std::to_string(vocab_.count) + ")");
        }
        head_plan = q3_exl3_make_plan({{"lm_head", H, vocab_.count, H, cfg_.vocab_size, 0,
                                        {{vocab_.begin, vocab_.count}}}});
        account(head_plan);
    }
    l0_.check_vram_budget(est_w + (384ULL << 20), "Qwen3Hybrid-EXL3 (weights)");

    const int threads = [] {
        const char* e = std::getenv("XE_EXL3_THREADS");
        return (e && e[0] != '\0') ? std::max(1, std::atoi(e)) : 0;
    }();
    SafetensorsStore::H2DStream weight_stream(l0_);
    const std::string emb_key = pfx + ".embed_tokens.weight";
    check_tensor(st.get(emb_key), emb_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
    embed_tokens_ = upload_bf16(l0_, st, emb_key, V * (size_t)H, &weight_stream);
    if (head_exl3) {
        lm_head_exl3_ = load_q3_exl3_linear(l0_, st, ecfg, head_plan, threads);
        if (k_exl3_lmhead_dec_[(size_t)exl3_bits2_index(lm_head_exl3_.exl3_parts[0].bits2)] == nullptr) {
            throw std::runtime_error("Fail-closed: EXL3 lm_head bits2=" + std::to_string(lm_head_exl3_.exl3_parts[0].bits2) +
                                     " has no native FP32 lm_head kernel (supported: 4.0, 5.0, 6.0, 8.0 bpw)");
        }
    } else if (cfg_.tie_word_embeddings) {
        lm_head_ = static_cast<uint16_t*>(embed_tokens_) + (size_t)vocab_.begin * (size_t)H;
    } else {
        const std::string head_key = "lm_head.weight";
        check_tensor(st.get(head_key), head_key, "BF16", {cfg_.vocab_size, cfg_.hidden_size});
        lm_head_ = upload_bf16_rows(l0_, st, head_key, V, (size_t)H, {{vocab_.begin, vocab_.count}});
    }
    final_norm_ = upload_bf16(l0_, st, pfx + ".norm.weight", (size_t)H);
    d_inv_freq_ = upload_rope_inv_freq(l0_, cfg_.rotary_dim, cfg_.rope_theta);

    const int g_c_qkv = global_.c_qkv();
    constexpr int Dg = Q3Dims::kGdnDim;
    const int hk0 = shard_.rank * local_.Hk;
    const int hv0 = shard_.rank * local_.Hv;
    const std::vector<Q3Range> conv_rows = (shard_.size == 1)
        ? std::vector<Q3Range>{{0, g_c_qkv}}
        : std::vector<Q3Range>{{hk0 * Dg, local_.Hk * Dg},
                               {global_.Hk * Dg + hk0 * Dg, local_.Hk * Dg},
                               {2 * global_.Hk * Dg + hv0 * Dg, local_.hv_d()}};
    const Q3Range hv_heads{hv0, local_.Hv};
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const Q3Exl3LayerPlan& lp = plans[(size_t)l];
        const std::string lpfx = pfx + ".layers." + std::to_string(l);
        lw.is_linear = cfg_.is_linear[l];
        lw.input_layernorm          = upload_bf16(l0_, st, lpfx + ".input_layernorm.weight", (size_t)H);
        lw.post_attention_layernorm = upload_bf16(l0_, st, lpfx + ".post_attention_layernorm.weight", (size_t)H);
        if (lw.is_linear) {
            lw.in_proj_qkvz = load_q3_exl3_linear(l0_, st, ecfg, lp.in_proj_qkvz, threads);
            lw.gdn_out_proj = load_q3_exl3_linear(l0_, st, ecfg, lp.out_proj, threads);
            {
                // a | b gates: FP16 [Hv, H] each, sliced to this rank's Hv heads and packed as one INT8 VNNI linear.
                auto a_all = read_tv_bf16_2d(st, lp.in_proj_a + ".weight", cfg_.gdn_num_v_heads, H);
                auto b_all = read_tv_bf16_2d(st, lp.in_proj_b + ".weight", cfg_.gdn_num_v_heads, H);
                std::vector<uint16_t> ab_rows;
                ab_rows.reserve((size_t)2 * (size_t)local_.Hv * (size_t)H);
                ab_rows.insert(ab_rows.end(), a_all.begin() + (size_t)hv0 * H, a_all.begin() + (size_t)(hv0 + local_.Hv) * H);
                ab_rows.insert(ab_rows.end(), b_all.begin() + (size_t)hv0 * H, b_all.begin() + (size_t)(hv0 + local_.Hv) * H);
                lw.in_proj_ab = upload_q3_i8_vnni(l0_, ab_rows.data(), 2 * local_.Hv, H);
                lw.ab_fused = false;
            }
            const auto& tc = st.get(lpfx + ".linear_attn.conv1d.weight");
            if (tc.shape.size() != 3 || tc.shape[0] != g_c_qkv || tc.shape[1] != 1 || tc.shape[2] != 4)
                throw std::runtime_error("Unexpected conv1d.weight shape on " + lpfx);
            const auto& ta = st.get(lpfx + ".linear_attn.A_log");
            const auto& td = st.get(lpfx + ".linear_attn.dt_bias");
            if (ta.shape.size() != 1 || ta.shape[0] != cfg_.gdn_num_v_heads || td.shape.size() != 1 ||
                td.shape[0] != cfg_.gdn_num_v_heads)
                throw std::runtime_error("Unexpected A_log / dt_bias shape on " + lpfx);
            lw.conv1d_w   = upload_bf16_rows(l0_, st, lpfx + ".linear_attn.conv1d.weight", (size_t)g_c_qkv, 4, conv_rows);
            lw.A_log      = upload_f32_range(l0_, st, lpfx + ".linear_attn.A_log", (size_t)cfg_.gdn_num_v_heads, hv_heads);
            lw.dt_bias    = upload_f32_range(l0_, st, lpfx + ".linear_attn.dt_bias", (size_t)cfg_.gdn_num_v_heads, hv_heads);
            lw.gdn_norm_w = upload_as_bf16(l0_, st, lpfx + ".linear_attn.norm.weight", (size_t)cfg_.gdn_v_head_dim);
        } else {
            lw.q_norm = upload_bf16(l0_, st, lpfx + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
            lw.k_norm = upload_bf16(l0_, st, lpfx + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            lw.qkv_gate_proj = load_q3_exl3_linear(l0_, st, ecfg, lp.qkv_gate, threads);
            lw.attn_o_proj   = load_q3_exl3_linear(l0_, st, ecfg, lp.o_proj, threads);
        }
        lw.mlp_gate_up = load_q3_exl3_linear(l0_, st, ecfg, lp.gate_up, threads);
        lw.mlp_down    = load_q3_exl3_linear(l0_, st, ecfg, lp.down, threads);
    }
    l0_.sync();

    const bool has_embedded_mtp = st.has("mtp.pre_fc_norm_embedding.weight") || st.has("model.mtp.pre_fc_norm_embedding.weight");
    const char* nm_env = std::getenv("XE_NO_MTP");
    const bool no_mtp = (nm_env != nullptr && nm_env[0] != '\0' && std::strcmp(nm_env, "0") != 0) || num_slots_ > 1;
    checkpoint_mtp_ = !no_mtp && (has_embedded_mtp || !mtp_weights_path_.empty());
    if (shard_.rank == 0 && !no_mtp && (has_embedded_mtp || !mtp_weights_path_.empty())) {
        SafetensorsStore mtp_st_owned;
        if (!mtp_weights_path_.empty()) {
            std::filesystem::path mp(mtp_weights_path_);
            if (!std::filesystem::exists(mp)) {
                throw std::runtime_error("Fail-closed: --mtp-weights path does not exist: " + mtp_weights_path_);
            }
            if (std::filesystem::is_directory(mp)) {
                std::string cfg_path = (mp / "config.json").string();
                std::ifstream mifs(cfg_path);
                if (mifs) {
                    std::string mtxt((std::istreambuf_iterator<char>(mifs)), std::istreambuf_iterator<char>());
                    JsonVal mroot = JsonParser::parse(mtxt);
                    const JsonVal& mtc = mroot.has("text_config") ? mroot.at("text_config") : mroot;
                    int mh  = mtc.has("hidden_size") ? (int)mtc.at("hidden_size").as_int() : global_.H;
                    int mi  = mtc.has("intermediate_size") ? (int)mtc.at("intermediate_size").as_int() : global_.I;
                    int mhq = mtc.has("num_attention_heads") ? (int)mtc.at("num_attention_heads").as_int() : global_.Hq;
                    int mhkv = mtc.has("num_key_value_heads") ? (int)mtc.at("num_key_value_heads").as_int() : global_.Hkv;
                    int md  = mtc.has("head_dim") ? (int)mtc.at("head_dim").as_int() : global_.D;
                    int ml  = mtc.has("mtp_num_hidden_layers") ? (int)mtc.at("mtp_num_hidden_layers").as_int(1) : 1;
                    if (!q3_validate_mtp_geometry(global_, mh, mi, mhq, mhkv, md, ml)) {
                        throw std::runtime_error("Fail-closed: EXL3 MTP checkpoint geometry mismatch in " + mtp_weights_path_);
                    }
                    if (mtc.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mtc.at("mtp_pos_shift").as_int(0);
                    else if (mroot.has("mtp_pos_shift")) cfg_.mtp_pos_shift = (int)mroot.at("mtp_pos_shift").as_int(0);
                }
                mtp_st_owned.open_dir(mtp_weights_path_);
            } else {
                mtp_st_owned.open_file(mtp_weights_path_);
            }
        }
        const SafetensorsStore& mst = mtp_weights_path_.empty() ? st : mtp_st_owned;
        std::string mpfx = mst.has("mtp.pre_fc_norm_embedding.weight") ? "mtp"
                         : (mst.has("model.mtp.pre_fc_norm_embedding.weight") ? "model.mtp" : "");
        if (mpfx.empty()) {
            throw std::runtime_error("Fail-closed: no mtp.pre_fc_norm_embedding.weight found in " +
                                     (mtp_weights_path_.empty() ? model_dir_ : mtp_weights_path_));
        }
        if (cfg_.mtp_num_hidden_layers > 1) {
            throw std::runtime_error("Fail-closed: Qwen3 EXL3 MTP supports at most mtp_num_hidden_layers=1 (got " +
                                     std::to_string(cfg_.mtp_num_hidden_layers) + ")");
        }
        const int g_H = global_.H, g_I = global_.I, g_Hq = global_.Hq, g_Hkv = global_.Hkv, g_D = global_.D;
        const int g_qkv_n = global_.qkv_gate_n();
        const int g_o_k = global_.q_n();
        if ((g_H % 128) != 0 || ((2 * g_H) % 128) != 0 || (g_o_k % 128) != 0 ||
            (g_I % 128) != 0 || (g_qkv_n % 128) != 0) {
            throw std::runtime_error("Fail-closed: Qwen3 EXL3 MTP dims must align to 128");
        }
        d_mtp_pre_fc_norm_emb_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_embedding.weight", (size_t)g_H);
        d_mtp_pre_fc_norm_hid_ = upload_as_bf16(l0_, mst, mpfx + ".pre_fc_norm_hidden.weight", (size_t)g_H);
        d_mtp_norm_w_          = upload_as_bf16(l0_, mst, mpfx + ".norm.weight", (size_t)g_H);
        const std::string mlp0 = mpfx + ".layers.0";
        mtp_layer_.is_linear = false;
        mtp_layer_.input_layernorm          = upload_as_bf16(l0_, mst, mlp0 + ".input_layernorm.weight", (size_t)g_H);
        mtp_layer_.post_attention_layernorm = upload_as_bf16(l0_, mst, mlp0 + ".post_attention_layernorm.weight", (size_t)g_H);
        mtp_layer_.q_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.q_norm.weight", (size_t)g_D);
        mtp_layer_.k_norm                   = upload_as_bf16(l0_, mst, mlp0 + ".self_attn.k_norm.weight", (size_t)g_D);
        const Q3Exl3MtpPlan mplan = q3_exl3_mtp_plan(mpfx, global_);
        const bool fc_exl3 = mst.has(mpfx + ".fc.trellis");
        if (fc_exl3) {
            mtp_fc_w_ = load_q3_exl3_linear(l0_, mst, ecfg, mplan.fc, threads);
        } else {
            auto fc_rows = read_tv_bf16_2d(mst, mpfx + ".fc.weight", g_H, 2 * g_H);
            mtp_fc_w_ = upload_q3_i8_vnni(l0_, fc_rows.data(), g_H, 2 * g_H);
        }
        const bool layer_exl3 = mst.has(mlp0 + ".self_attn.q_proj.trellis");
        if (layer_exl3) {
            if (!mst.has(mlp0 + ".self_attn.k_proj.trellis") || !mst.has(mlp0 + ".self_attn.v_proj.trellis") ||
                !mst.has(mlp0 + ".self_attn.o_proj.trellis") || !mst.has(mlp0 + ".mlp.gate_proj.trellis") ||
                !mst.has(mlp0 + ".mlp.up_proj.trellis") || !mst.has(mlp0 + ".mlp.down_proj.trellis")) {
                throw std::runtime_error("Fail-closed: EXL3 MTP layer is partially quantized under " + mpfx +
                                         " (q_proj.trellis present but a sibling projection lacks trellis)");
            }
            mtp_layer_.qkv_gate_proj = load_q3_exl3_linear(l0_, mst, ecfg, mplan.qkv_gate, threads);
            mtp_layer_.attn_o_proj   = load_q3_exl3_linear(l0_, mst, ecfg, mplan.o_proj, threads);
            mtp_layer_.mlp_gate_up   = load_q3_exl3_linear(l0_, mst, ecfg, mplan.gate_up, threads);
            mtp_layer_.mlp_down      = load_q3_exl3_linear(l0_, mst, ecfg, mplan.down, threads);
        } else {
            auto qw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.q_proj.weight", (int64_t)g_Hq * 2 * g_D, g_H);
            auto kw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.k_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            auto vw = read_tv_bf16_2d(mst, mlp0 + ".self_attn.v_proj.weight", (int64_t)g_Hkv * g_D, g_H);
            std::vector<uint16_t> qkv_w;
            qkv_w.reserve(qw.size() + kw.size() + vw.size());
            qkv_w.insert(qkv_w.end(), qw.begin(), qw.end());
            qkv_w.insert(qkv_w.end(), kw.begin(), kw.end());
            qkv_w.insert(qkv_w.end(), vw.begin(), vw.end());
            mtp_layer_.qkv_gate_proj = upload_q3_i8_vnni(l0_, qkv_w.data(), g_qkv_n, g_H);
            auto ow = read_tv_bf16_2d(mst, mlp0 + ".self_attn.o_proj.weight", g_H, g_o_k);
            mtp_layer_.attn_o_proj = upload_q3_i8_vnni(l0_, ow.data(), g_H, g_o_k);
            auto gw = read_tv_bf16_2d(mst, mlp0 + ".mlp.gate_proj.weight", g_I, g_H);
            auto uw = read_tv_bf16_2d(mst, mlp0 + ".mlp.up_proj.weight", g_I, g_H);
            std::vector<uint16_t> gu_w;
            gu_w.reserve(gw.size() + uw.size());
            gu_w.insert(gu_w.end(), gw.begin(), gw.end());
            gu_w.insert(gu_w.end(), uw.begin(), uw.end());
            mtp_layer_.mlp_gate_up = upload_q3_i8_vnni(l0_, gu_w.data(), 2 * g_I, g_H);
            auto dw = read_tv_bf16_2d(mst, mlp0 + ".mlp.down_proj.weight", g_H, g_I);
            mtp_layer_.mlp_down = upload_q3_i8_vnni(l0_, dw.data(), g_H, g_I);
        }
        cfg_.has_mtp = true;
        cfg_.mtp_num_hidden_layers = std::max(1, cfg_.mtp_num_hidden_layers);
        if (!mtp_weights_path_.empty()) mtp_st_owned.close_all();
        std::printf("[qwen3_mtp] Loaded native MTP layer (fc=%s, layer=%s, pos_shift=%d, src=%s)\n",
                    fc_exl3 ? "EXL3" : "INT8_VNNI", layer_exl3 ? "EXL3" : "INT8_VNNI",
                    cfg_.mtp_pos_shift, mtp_weights_path_.empty() ? "model" : mtp_weights_path_.c_str());
    }
    std::string hist;
    for (int b2 : kExl3AllBits2) {
        if (bits_hist[(size_t)b2] != 0) hist += (hist.empty() ? "" : ", ") + std::string("b") + std::to_string(b2 / 2) +
                                                (b2 % 2 ? ".5" : "") + "x" + std::to_string(bits_hist[(size_t)b2]);
    }
    std::printf("[qwen3_exl3] native EXL3 mul1 (%s, codebook=%s): %zu projections [%s], lm_head=%s, est weights %.2f GiB\n",
                xebit_tier_.c_str(), ecfg.codebook.empty() ? "mul1" : ecfg.codebook.c_str(),
                (size_t)std::accumulate(bits_hist.begin(), bits_hist.end(), 0), hist.c_str(),
                head_exl3 ? "EXL3" : "BF16", est_w / 1073741824.0);
    st.close_all();
}

void Qwen3HybridEngine::alloc_scratch_and_kv(int prefill_chunk, uint64_t auto_vram_bytes) {
    const Q3Dims& d = local_;
    const bool rank0_mtp = (cfg_.has_mtp && shard_.rank == 0);
    const Q3Dims& sd = rank0_mtp ? global_ : local_;
    const Q3KvRowBytes kv_row = q3_kv_row_bytes(kv_quant_, d.D);
    const size_t kv_data = q3_kv_rows(max_seq_) * d.Hkv * kv_row.data;
    const size_t kv_scale = q3_kv_rows(max_seq_) * d.Hkv * kv_row.scale;
    const size_t kv_per_mtp = q3_kv_rows(max_seq_) * global_.Hkv * global_.D * sizeof(uint16_t);
    size_t s_per_gdn   = gdn_sstate_layer_bytes();
    size_t ring_per_gdn = 16ULL * c_qkv_ * sizeof(uint16_t);
    size_t save_per_gdn = (size_t)kQ3MaxVerifyRows * (c_qkv_ + 2 * d.Hv) * sizeof(uint16_t);

    const size_t slots = (size_t)num_slots_;
    size_t state_bytes = 0;
    for (const auto& lw : layers_) {
        if (lw.is_linear) state_bytes += (s_per_gdn + ring_per_gdn) * slots + save_per_gdn;
        else state_bytes += q3_kv_layer_bytes(kv_quant_, d, max_seq_) * slots;
    }
    if (rank0_mtp) state_bytes += 2ULL * kv_per_mtp;
    // Logits, chunked-GDN sub-range buffers and small fixed scratch.
    const size_t rows_cap_est = (size_t)std::max(kQ3MaxVerifyRows, num_slots_);
    const size_t mid_rows = std::max(local_.Hq, global_.Hq);
    size_t fixed_bytes = rows_cap_est * vocab_.count * sizeof(float) +
                         rows_cap_est * mid_rows * (size_t)max_splits_ * (size_t)local_.D * sizeof(float) +
                         (256ULL << 20);

    const Q3ScratchPerRow per_local = q3_scratch_per_row(d);
    const Q3ScratchPerRow per_sd    = q3_scratch_per_row(sd);
    Q3ScratchPerRow per = per_local;
    if (rank0_mtp) {
        per.proj     = std::max(per_local.proj,     per_sd.proj);
        per.q        = std::max(per_local.q,        per_sd.q);
        per.gate     = std::max(per_local.gate,     per_sd.gate);
        per.attn_out = std::max(per_local.attn_out, per_sd.attn_out);
        per.o_out    = std::max(per_local.o_out,    per_sd.o_out);
        per.mlp_act  = std::max(per_local.mlp_act,  per_sd.mlp_act);
        per.mlp_out  = std::max(per_local.mlp_out,  per_sd.mlp_out);
        per.xi8      = std::max({per_local.xi8, per_sd.xi8, (size_t)2 * global_.H});
    }
    size_t mtp_per_row = rank0_mtp ? ((size_t)global_.H * 2 * 6) : 0; // d_mtp_in_h_ + d_mtp_norm_pair_(2) + d_mtp_concat_(2) + d_mtp_embed_tmp_
    // EXL3: rotated FP16 activations [M, max K] and the BF16 staging of multi-part projections [M, max part N].
    Q3Exl3ScratchDims exl3_dims = is_exl3_ ? q3_exl3_scratch_dims(sd) : Q3Exl3ScratchDims{};
    if (is_exl3_ && rank0_mtp) exl3_dims.max_k = std::max(exl3_dims.max_k, 2 * global_.H);
    mtp_per_row += (size_t)(exl3_dims.max_k + exl3_dims.max_part_n) * 2;
    // int8_had128: BF16 Hadamard-rotated activations [M, max K] for the W8A16 decoder projections.
    size_t i8_rot_per_row = has_i8_tiers_ ? (per.xi8 * sizeof(uint16_t)) : 0;
    size_t xefitq_per_row = xefitq_ ? (per.xi8 * (sizeof(uint16_t) + 1u) + sizeof(float)) : 0;
    uint64_t vram = l0_.total_vram_bytes_;
    if (auto_vram_bytes != 0 && vram != 0) vram = std::min(vram, auto_vram_bytes);
    uint64_t free_bytes = 0;
    if (vram != 0) {
        // Configurable driver reserve (as in check_vram_budget) plus 1.5 GiB for a drafter loaded after the target.
        const uint64_t used = l0_.alloc_device_bytes_ + state_bytes + fixed_bytes + vram_reserve_bytes() + (1536ULL << 20);
        free_bytes = vram > used ? vram - used : 1;
    }
    const size_t total_per_row = per.total() + mtp_per_row + i8_rot_per_row + xefitq_per_row;
    int req_chunk = prefill_chunk;
    if (req_chunk == 0 && shard_.size == 2 && max_seq_ >= kQ3MaxChunk && free_bytes != 0 &&
        free_bytes >= (uint64_t)total_per_row * (uint64_t)kQ3MaxChunk + (2ULL << 30)) {
        req_chunk = kQ3MaxChunk;
    }
    max_batch_ = q3_pick_prefill_chunk(req_chunk, total_per_row, free_bytes);
    max_decode_batch_ = std::min(kQ3MaxVerifyRows, max_batch_);
    max_logits_rows_ = std::max(max_decode_batch_, num_slots_);
    const size_t rows_cap = (size_t)max_logits_rows_;
    const char* sub_env = std::getenv("XE_WY_SUB");
    wy_sub_ = env_flag_on("XE_NO_WY_GDN") ? 0 : q3_wy_sub_rows(max_batch_, sub_env ? std::atoi(sub_env) : 0);

    l0_.check_vram_budget(state_bytes + fixed_bytes + total_per_row * (size_t)std::max(max_batch_, num_slots_),
                          "Qwen3Hybrid (GDN + KV + scratch)");

    for (auto& lw : layers_) {
        if (lw.is_linear) {
            lw.slot_S_state.resize(slots, nullptr);
            lw.slot_conv_ring.resize(slots, nullptr);
            void* s_blk = l0_.alloc_device(s_per_gdn * slots, 64);
            void* r_blk = l0_.alloc_device(ring_per_gdn * slots, 64);
            for (size_t s = 0; s < slots; ++s) {
                lw.slot_S_state[s] = static_cast<uint8_t*>(s_blk) + s * s_per_gdn;
                lw.slot_conv_ring[s] = static_cast<uint8_t*>(r_blk) + s * ring_per_gdn;
            }
            lw.S_state      = lw.slot_S_state[0];
            lw.conv_ring    = lw.slot_conv_ring[0];
            lw.raw_qkv_save = l0_.alloc_device((size_t)max_decode_batch_ * c_qkv_ * 2, 64);
            lw.ab_save      = l0_.alloc_device((size_t)max_decode_batch_ * 2 * d.Hv * 2, 64);
        } else {
            lw.slot_k_cache.resize(slots, nullptr);
            lw.slot_v_cache.resize(slots, nullptr);
            lw.slot_k_scale.assign(slots, nullptr);
            lw.slot_v_scale.assign(slots, nullptr);
            void* k_blk = l0_.alloc_device(kv_data * slots, 64);
            void* v_blk = l0_.alloc_device(kv_data * slots, 64);
            for (size_t s = 0; s < slots; ++s) {
                lw.slot_k_cache[s] = static_cast<uint8_t*>(k_blk) + s * kv_data;
                lw.slot_v_cache[s] = static_cast<uint8_t*>(v_blk) + s * kv_data;
            }
            lw.k_cache = lw.slot_k_cache[0];
            lw.v_cache = lw.slot_v_cache[0];
            if (kv_scale != 0) {
                void* ks_blk = l0_.alloc_device(kv_scale * slots, 64);
                void* vs_blk = l0_.alloc_device(kv_scale * slots, 64);
                for (size_t s = 0; s < slots; ++s) {
                    lw.slot_k_scale[s] = static_cast<uint8_t*>(ks_blk) + s * kv_scale;
                    lw.slot_v_scale[s] = static_cast<uint8_t*>(vs_blk) + s * kv_scale;
                }
                lw.k_scale = lw.slot_k_scale[0];
                lw.v_scale = lw.slot_v_scale[0];
            }
        }
    }
    if (rank0_mtp) {
        mtp_layer_.k_cache = l0_.alloc_device(kv_per_mtp, 64);
        mtp_layer_.v_cache = l0_.alloc_device(kv_per_mtp, 64);
    }
    if (num_slots_ > 1) {
        const int L = cfg_.num_layers;
        const size_t S = slots;
        std::vector<uint64_t> reg((size_t)10 * L * S, 0);
        auto put = [&](int col, int lay, size_t sid, void* p) {
            reg[((size_t)col * L + lay) * S + sid] = p ? (uint64_t)(uintptr_t)p : 0ULL;
        };
        for (int lay = 0; lay < L; ++lay) {
            Q3LayerWeights& lw = layers_[(size_t)lay];
            for (size_t sid = 0; sid < S; ++sid) {
                if (lw.is_linear) {
                    put(6, lay, sid, lw.slot_conv_ring[sid]);
                    put(7, lay, sid, lw.slot_S_state[sid]);
                } else {
                    put(0, lay, sid, lw.slot_k_cache[sid]);
                    put(1, lay, sid, lw.slot_v_cache[sid]);
                    if (kv_scale != 0) {
                        put(2, lay, sid, lw.slot_k_scale[sid]);
                        put(3, lay, sid, lw.slot_v_scale[sid]);
                    }
                }
            }
        }
        d_ms_reg_ = l0_.alloc_device(reg.size() * sizeof(uint64_t), 64);
        l0_.h2d(d_ms_reg_, reg.data(), reg.size() * sizeof(uint64_t));
        l0_.sync();
        d_ms_tbl_ = l0_.alloc_device((size_t)10 * L * 32 * sizeof(uint64_t), 64);
    }

    const size_t M = std::max<size_t>((size_t)max_batch_, slots);
    const size_t gdn_rows = std::max<size_t>((size_t)(wy_sub_ > 0 ? wy_sub_ : max_batch_), slots);
    const size_t xi8_rows = std::max<size_t>(M, 2 * (size_t)max_decode_batch_); // the digit split quantizes 2*M rows

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = shard_.size > 1 ? l0_.alloc_device_peer(M * per.hidden, 64) : l0_.alloc_device(M * per.hidden, 64);
    d_norm_      = shard_.size > 1 ? l0_.alloc_device_peer(M * per.norm, 64) : l0_.alloc_device(M * per.norm, 64);
    d_qkvz_      = l0_.alloc_device(M * per.proj, 64);
    d_qkv_gate_  = d_qkvz_;
    d_mlp_gu_    = d_qkvz_;
    d_ab_        = l0_.alloc_device(M * per.ab, 64);
    d_qkv_conv_  = l0_.alloc_device(gdn_rows * c_qkv_ * 2, 64);
    d_gdn_o_     = l0_.alloc_device(gdn_rows * d.hv_d() * 2, 64);
    d_q_         = l0_.alloc_device(M * per.q, 64);
    d_gate_      = l0_.alloc_device(M * per.gate, 64);
    d_attn_out_  = l0_.alloc_device(M * per.attn_out, 64);
    d_gdn_y_     = d_attn_out_;
    d_mid_o_     = l0_.alloc_device(rows_cap * std::max(d.Hq, sd.Hq) * max_splits_ * d.D * 4, 64);
    d_mid_ml_    = l0_.alloc_device(rows_cap * std::max(d.Hq, sd.Hq) * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * per.o_out, 64);
    d_mlp_act_   = l0_.alloc_device(M * per.mlp_act, 64);
    d_mlp_out_   = l0_.alloc_device(M * per.mlp_out, 64);
    if (is_exl3_) {
        // Shrink the prefill-only EXL3 activation / staging buffers when every loaded part is handled by the INT8 strip
        // prefill path (bits2 <= 10 under the Auto/Int8 policy with strips enabled): chunks >= 256 rows never use
        // these buffers, legacy prefill only runs below 256 rows, and decode/verify + the lm_head need at most
        // max(kQ3MaxVerifyRows, max_decode_batch_) rows. The saved VRAM goes to the KV cache / drafter headroom.
        size_t exl3_rows = M;
        if (exl3_dp_enabled_ && exl3_dp_int8_ && exl3_prefill_dtype_ != Exl3PrefillDtype::Fp16) {
            bool all_i8_strip = true;
            const auto note_part = [&](const Q3PackedLinear& lin) {
                for (const auto& part : lin.exl3_parts) {
                    if (!exl3_valid_bits2(part.bits2) || part.bits2 > 10 || !exl3_dp_shape_ok(part.N, part.K)) all_i8_strip = false;
                }
            };
            const auto note_layer = [&](const Q3LayerWeights& lw) {
                note_part(lw.in_proj_qkvz); note_part(lw.in_proj_ab); note_part(lw.gdn_out_proj);
                note_part(lw.qkv_gate_proj); note_part(lw.attn_o_proj);
                note_part(lw.mlp_gate_up); note_part(lw.mlp_down);
            };
            for (const auto& lw : layers_) note_layer(lw);
            note_part(mtp_fc_w_);
            note_layer(mtp_layer_);
            if (all_i8_strip) exl3_rows = std::max<size_t>({256u, (size_t)kQ3MaxVerifyRows, rows_cap});
        }
        exl3_rows = std::max<size_t>(exl3_rows, (size_t)kQ3MaxVerifyRows);
        d_exl3_a_f16_ = l0_.alloc_device(exl3_rows * exl3_dims.max_k * 2, 64);
        d_exl3_part_out_ = l0_.alloc_device(exl3_rows * (size_t)exl3_dims.max_part_n * 2, 64);
        exl3_part_out_rows_ = exl3_rows;
        if (exl3_prefill_dtype_ == Exl3PrefillDtype::Int8 ||
            (exl3_dp_enabled_ && exl3_dp_int8_)) {
            d_exl3_sx_ = l0_.alloc_device(M * (size_t)(exl3_dims.max_k / 128) * sizeof(float), 64);
            d_exl3_xhat_ = l0_.alloc_device(M * sizeof(float), 64);
        }
        if (exl3_dp_enabled_) d_exl3_strip_ = l0_.alloc_device(exl3_dp_scratch_bytes(), 64);
    }
    if (xefitq_) {
        xefitq_->scratch.alloc(l0_, M, per.xi8);
    }

    if (rank0_mtp) {
        d_mtp_in_h_      = l0_.alloc_device(M * global_.H * 2, 64);
        d_mtp_norm_pair_ = l0_.alloc_device(2 * M * global_.H * 2, 64);
        d_mtp_concat_    = l0_.alloc_device(M * 2 * global_.H * 2, 64);
        d_mtp_embed_tmp_ = l0_.alloc_device(M * global_.H * 2, 64);
        h_mtp_tok_       = static_cast<int*>(l0_.alloc_host(64, 64));
        h_mtp_pos_       = static_cast<int*>(l0_.alloc_host(64, 64));
        h_mtp_out_       = static_cast<int*>(l0_.alloc_host(64, 64));
    }

    if (wy_sub_ > 0) {
        const size_t sub = (size_t)wy_sub_, n_chunks = (sub + 63) / 64;
        const size_t chunk_mat = (size_t)d.Hv * n_chunks * 64 * 128 * 2;
        d_wy_qn_   = l0_.alloc_device(sub * d.Hk * 128 * sizeof(float), 64);
        d_wy_kn_   = l0_.alloc_device(sub * d.Hk * 128 * sizeof(float), 64);
        d_wy_dec_  = l0_.alloc_device(sub * d.Hv * sizeof(float), 64);
        d_wy_bet_  = l0_.alloc_device(sub * d.Hv * sizeof(float), 64);
        d_wy_w_    = l0_.alloc_device(chunk_mat, 64);
        d_wy_u_    = l0_.alloc_device(chunk_mat, 64);
        d_wy_kd_   = l0_.alloc_device(chunk_mat, 64);
        d_wy_qd_   = l0_.alloc_device(chunk_mat, 64);
        d_wy_qk_   = l0_.alloc_device((size_t)d.Hv * n_chunks * 64 * 64 * 2, 64);
        d_wy_gend_ = l0_.alloc_device((size_t)d.Hv * n_chunks * sizeof(float), 64);
    }

    int lm_tile = k_lm_head_i8_ ? 128 : 1024;
    num_lm_wg_      = (vocab_.count + lm_tile - 1) / lm_tile;
    const int wg_cap = std::max(num_lm_wg_, (shard_.rank == 0) ? ((cfg_.vocab_size + 127) / 128) : num_lm_wg_);
    d_wg_max_val_   = l0_.alloc_device(rows_cap * wg_cap * sizeof(float), 64);
    d_wg_max_idx_   = l0_.alloc_device(rows_cap * wg_cap * sizeof(int), 64);
    d_out_tok_      = l0_.alloc_device(rows_cap * sizeof(int), 64);
    const size_t logits_floats = std::max<size_t>(rows_cap * vocab_.count,
                                                  (shard_.rank == 0) ? (size_t)cfg_.vocab_size : 0ULL);
    d_logits_       = l0_.alloc_device(logits_floats * sizeof(float), 64);
    d_topk_part_val_= l0_.alloc_device(rows_cap * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_= l0_.alloc_device(rows_cap * 128 * 64 * sizeof(int), 64);
    d_topk_val_     = l0_.alloc_device(rows_cap * 64 * sizeof(float), 64);
    d_topk_idx_     = l0_.alloc_device(rows_cap * 64 * sizeof(int), 64);
    d_mass_part_    = l0_.alloc_device(rows_cap * (size_t)(2 * GpuTop64Mass::kMassWorkGroups) * sizeof(float), 64);
    d_mass_         = l0_.alloc_device(rows_cap * 2 * sizeof(float), 64);

    d_xi8_        = l0_.alloc_device(xi8_rows * per.xi8, 64);
    if (is_exl3_ && exl3_dp_enabled_) {
        exl3_dp_scratch_ = Exl3DpScratch{d_exl3_strip_, d_exl3_a_f16_, d_xi8_, d_exl3_sx_, d_exl3_xhat_};
    }
    d_sx_         = l0_.alloc_device(xi8_rows * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);
    if (has_i8_tiers_) {
        d_i8_x_rot_ = l0_.alloc_device(M * per.xi8 * sizeof(uint16_t), 64);
    }

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host((size_t)max_batch_ * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host((size_t)max_batch_ * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host(rows_cap * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(rows_cap * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(rows_cap * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(rows_cap * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host(rows_cap * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host(rows_cap * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host(rows_cap * 2 * sizeof(float), 64));

    if (shard_.size > 1) {
        h_top64_val_ = static_cast<float*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(float), 64));
        h_top64_idx_ = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(int), 64));
        tp_.slot_stride = max_batch_ * d.H;
        tp_.d_recv       = l0_.alloc_device_peer((size_t)2 * shard_.size * tp_.slot_stride * 2, 64);
        tp_.d_i8_send    = l0_.alloc_device((size_t)tp_.slot_stride + ((size_t)tp_.slot_stride / 128u + 1u) * sizeof(float) + 64u, 64);
        tp_.d_flags      = l0_.alloc_device_peer((size_t)shard_.size * sizeof(uint32_t), 64);
        tp_.d_epoch      = l0_.alloc_device(65 * 64, 64);
        tp_.d_peer_bufs  = l0_.alloc_device((size_t)shard_.size * sizeof(uint64_t), 64);
        tp_.d_peer_flags = l0_.alloc_device((size_t)shard_.size * sizeof(uint64_t), 64);
        tp_.h_err        = static_cast<int*>(l0_.alloc_host(64, 64));
        tp_.h_err[0] = 0;
        l0_.memset_zero(tp_.d_flags, (size_t)shard_.size * sizeof(uint32_t));
        l0_.memset_zero(tp_.d_epoch, 65 * 64);
        l0_.sync();
    }
}

void Qwen3HybridEngine::reset_state() {
    if (commit_seq_ != 0) {
        l0_.wait_submission(commit_seq_);
        commit_seq_ = 0;
    }
    size_t s_bytes = gdn_sstate_layer_bytes();   // BF16 zero is 0x0000: the same memset covers both dtypes
    size_t r_bytes = 16ULL * c_qkv_ * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (!lw.is_linear) continue;
        const size_t n = lw.slot_S_state.empty() ? 1 : lw.slot_S_state.size();
        for (size_t s = 0; s < n; ++s) {
            void* st = lw.slot_S_state.empty() ? lw.S_state : lw.slot_S_state[s];
            void* rg = lw.slot_conv_ring.empty() ? lw.conv_ring : lw.slot_conv_ring[s];
            l0_.memset_zero(st, s_bytes);
            l0_.memset_zero(rg, r_bytes);
        }
    }
    if (cfg_.has_mtp && shard_.rank == 0) {
        l0_.memset_zero(d_mtp_in_h_, (size_t)max_batch_ * global_.H * 2);
        if (mtp_layer_.k_cache) {
            const size_t kv_rows = ((size_t)max_seq_ + 63) & ~(size_t)63;
            const size_t kv_b = kv_rows * global_.Hkv * global_.D * sizeof(uint16_t);
            l0_.memset_zero(mtp_layer_.k_cache, kv_b);
            l0_.memset_zero(mtp_layer_.v_cache, kv_b);
        }
    }
    l0_.sync();
    imm_dirty_ = false;
    mtp_full_logits_ready_ = false;
    invalidate_m1_sample_cache();
    last_slots_rows_ = 0;
    slots_topk_ready_ = false;
    for (Qwen3HybridEngine* peer : peers_) peer->reset_state();
}

void Qwen3HybridEngine::reset_slot(int slot) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Qwen3HybridEngine::reset_slot slot out of range");
    }
    if (num_slots_ == 1 && slot == 0) {
        reset_state();
        return;
    }
    if (commit_seq_ != 0) {
        l0_.wait_submission(commit_seq_);
        commit_seq_ = 0;
    }
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    const size_t s_bytes = gdn_sstate_layer_bytes();
    const size_t r_bytes = 16ULL * c_qkv_ * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (!lw.is_linear) continue;
        void* st = lw.slot_S_state.empty() ? lw.S_state : lw.slot_S_state[(size_t)slot];
        void* rg = lw.slot_conv_ring.empty() ? lw.conv_ring : lw.slot_conv_ring[(size_t)slot];
        l0_.memset_zero(st, s_bytes);
        l0_.memset_zero(rg, r_bytes);
    }
    l0_.sync();
    imm_dirty_ = false;
    m1_topk_ready_ = false;
    m1_mass_ready_ = false;
    last_slots_rows_ = 0;
    slots_topk_ready_ = false;
}

size_t Qwen3HybridEngine::prefix_snapshot_bytes() const {
    int n_linear = 0;
    for (bool lin : cfg_.is_linear) if (lin) ++n_linear;
    return (size_t)(1 + peers_.size()) *
           q3_gdn_snapshot_rank_bytes(n_linear, c_qkv_, local_.Hv, gdn_state_dtype_);
}

Qwen3GdnSnapshot Qwen3HybridEngine::capture_prefix_snapshot() {
    drain_deferred();
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    Qwen3GdnSnapshot snap;
    snap.state_dtype = (int)gdn_state_dtype_;
    snap.linear_layers = 0;
    for (bool lin : cfg_.is_linear) if (lin) ++snap.linear_layers;
    snap.c_qkv = c_qkv_;
    snap.n_v_heads = local_.Hv;
    if (snap.linear_layers <= 0) throw std::logic_error("Qwen3 hybrid checkpoint has no GDN layer");
    const size_t s_bytes = gdn_sstate_layer_bytes();
    const size_t r_bytes = 16ULL * (size_t)c_qkv_ * sizeof(uint16_t);
    const size_t rank_bytes = q3_gdn_snapshot_rank_bytes(snap.linear_layers, c_qkv_, local_.Hv, gdn_state_dtype_);
    snap.rank_state.reserve(ranks.size());
    for (Qwen3HybridEngine* e : ranks) {
        if (e->local_.Hv != local_.Hv || e->c_qkv_ != c_qkv_)
            throw std::logic_error("Qwen3 hybrid prefix snapshot: TP ranks disagree on GDN geometry");
        e->drain_deferred();
        e->l0_.sync();
        e->imm_dirty_ = false;
        std::vector<uint8_t> blob(rank_bytes);
        L0Runtime::DmaUnwindGuard guard(e->l0_);
        size_t off = 0;
        for (const auto& lw : e->layers_) {
            if (!lw.is_linear) continue;
            void* st = lw.slot_S_state.empty() ? lw.S_state : lw.slot_S_state[0];
            void* rg = lw.slot_conv_ring.empty() ? lw.conv_ring : lw.slot_conv_ring[0];
            e->l0_.d2h(blob.data() + off, st, s_bytes);
            off += s_bytes;
            e->l0_.d2h(blob.data() + off, rg, r_bytes);
            off += r_bytes;
        }
        e->l0_.sync();
        if (off != rank_bytes) throw std::logic_error("Qwen3 hybrid prefix snapshot size mismatch");
        snap.rank_state.push_back(std::move(blob));
    }
    if (!q3_gdn_snapshot_valid(snap, (int)ranks.size(), snap.linear_layers, c_qkv_, local_.Hv, gdn_state_dtype_))
        throw std::logic_error("Qwen3 hybrid prefix snapshot validation failed");
    return snap;
}

void Qwen3HybridEngine::restore_prefix_snapshot(const Qwen3GdnSnapshot& snap) {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    int n_linear = 0;
    for (bool lin : cfg_.is_linear) if (lin) ++n_linear;
    if (!q3_gdn_snapshot_valid(snap, (int)ranks.size(), n_linear, c_qkv_, local_.Hv, gdn_state_dtype_)) {
        throw std::invalid_argument("Fail-closed: Qwen3 hybrid prefix snapshot geometry/dtype/rank mismatch");
    }
    const size_t s_bytes = gdn_sstate_layer_bytes();
    const size_t r_bytes = 16ULL * (size_t)c_qkv_ * sizeof(uint16_t);
    for (size_t r = 0; r < ranks.size(); ++r) {
        Qwen3HybridEngine* e = ranks[r];
        e->drain_deferred();
        e->l0_.sync();
        e->imm_dirty_ = false;
        L0Runtime::DmaUnwindGuard guard(e->l0_);
        size_t off = 0;
        const auto& blob = snap.rank_state[r];
        for (const auto& lw : e->layers_) {
            if (!lw.is_linear) continue;
            void* st = lw.slot_S_state.empty() ? lw.S_state : lw.slot_S_state[0];
            void* rg = lw.slot_conv_ring.empty() ? lw.conv_ring : lw.slot_conv_ring[0];
            e->l0_.h2d(st, blob.data() + off, s_bytes); // h2d-batch-synced
            off += s_bytes;
            e->l0_.h2d(rg, blob.data() + off, r_bytes); // h2d-batch-synced
            off += r_bytes;
        }
        e->l0_.sync();
        if (off != blob.size()) throw std::logic_error("Qwen3 hybrid prefix snapshot restore size mismatch");
        e->mtp_full_logits_ready_ = false;
        e->eval_prefill_rows_ = 0;
    }
    invalidate_m1_sample_cache();
    last_slots_rows_ = 0;
    last_slots_serial_ = false;
    slots_topk_ready_ = false;
}

void Qwen3HybridEngine::launch_dense_linear_prequant(const Q3PackedLinear& lin, void* out, int M, int row_off) {
    if (lin.is_exl3() || lin.is_xefitq()) {
        throw std::runtime_error("Fail-closed: EXL3/XeFITQ projections have no pre-quantized INT8 activation path");
    }
    static const bool disable_m256 = env_flag_on("XE_NO_M256_DPAS");
    void* xi8_ptr = static_cast<uint8_t*>(d_xi8_) + (size_t)row_off * (size_t)lin.K;
    void* sx_ptr  = static_cast<float*>(d_sx_) + (size_t)row_off;
    if (lin.bits == 8) {
        static const bool force_l256 = env_flag_on("XE_W8A8_L256");
        const uint32_t lsz = (!force_l256 && M >= 256) ? 512u : 256u;
        const int m_tile = (int)(lsz >> 1);
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256), gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_i8_prefill_, gx, gy, 1, lsz, 1, 1,
                   xi8_ptr, sx_ptr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    if (lin.bits == 3) {
        if (!disable_m256 && M > 64 && lin.N >= 256) {
            const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
            const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
            const uint32_t lx = use_l512 ? 512u : 256u;
            const int m_tile = use_l512 ? 256 : 128;
            const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
            l0_.launch(k_x3_dpas_m256_, gx, gy, 1, lx, 1, 1,
                       xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                       out, M, lin.N, lin.K);
            return;
        }
        ze_kernel_handle_t k_dpas;
        int sg_m, wg_n;
        bool small_sk4 = (M <= 32);
        if (M <= 16)            { k_dpas = k_x3_dpas_m16_128_;  sg_m = 16;  wg_n = 2;  }
        else if (M <= 32)       { k_dpas = k_x3_dpas_m32_;      sg_m = 32;  wg_n = 2;  }
        else if (M <= 64)       { k_dpas = k_x3_dpas_m64_;      sg_m = 64;  wg_n = 16; }
        else if (lin.N <= 5120) { k_dpas = k_x3_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
        else                    { k_dpas = k_x3_dpas_m128_;     sg_m = 128; wg_n = 16; }
        uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
        uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
        uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
        int dump = 0;
        l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
                   xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                   out, d_ci32_dummy_, M, lin.N, lin.K, dump);
        return;
    }
    if (!disable_m256 && M > 64 && lin.N >= 256) {
        const uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        const bool use_l512 = (M >= 256) && (gx * (uint32_t)((M + 255) / 256) >= 32u);
        const uint32_t lx = use_l512 ? 512u : 256u;
        const int m_tile = use_l512 ? 256 : 128;
        const uint32_t gy = (uint32_t)((M + m_tile - 1) / m_tile);
        l0_.launch(k_dpas_m256_, gx, gy, 1, lx, 1, 1,
                   xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
                   out, M, lin.N, lin.K);
        return;
    }
    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)            { k_dpas = k_dpas_m16_sk4_128_; sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)       { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)       { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
    else                    { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }
    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               xi8_ptr, lin.q_pack, lin.u_pack, sx_ptr, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

void Qwen3HybridEngine::launch_xefitq_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    if (!xefitq_ || !lin.is_xefitq() || M < 1 || M > max_batch_) {
        throw std::runtime_error("Fail-closed: launch_xefitq_linear without loaded XeFITQ state/weights or M=" +
                                 std::to_string(M));
    }
    xefitq_->launch_entry(l0_, lin.xefitq_id, x, out, M);
}

// One projection. q3_plan_linear picks the path; a verify batch of any M up to 16 is one activation-quantize launch
// plus one XMX launch that reads the weights once.
void Qwen3HybridEngine::launch_dense_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    if (lin.is_xefitq()) {
        launch_xefitq_linear(lin, x, out, M);
        return;
    }
    if (lin.is_exl3()) {
        launch_exl3_linear(lin, x, out, M);
        return;
    }
    const Q3I8Kind i8_kind = q3_i8_kind(lin.bits, lin.had_block);
    if (i8_kind == Q3I8Kind::Vnni) { // unrotated INT8 VNNI (EXL3 in_proj_a/in_proj_b): activations quantized per row
        if (M <= max_decode_batch_) {
            // 8-row slices keep every row on the one decode kernel, so a verify batch equals serial decode.
            for (int off = 0; off < M; off += 8) {
                launch_mtp_linear(lin, row_ptr(x, off, lin.K), row_ptr(out, off, lin.N), std::min(8, M - off));
            }
        } else {
            launch_mtp_linear(lin, x, out, M);
        }
        return;
    }
    void* signs = lin.signs;
    if (i8_kind == Q3I8Kind::Had128) {
        static const bool force_bf16_pre = env_flag_on("XE_I8_PREFILL_BF16");
        static const bool no_i8_fast_dec = env_flag_on("XE_NO_I8_FAST_DEC");
        const bool pitch64 = ((lin.N % 32) == 0);
        if (M > max_decode_batch_ && !force_bf16_pre && pitch64 && k_i8_prefill_ != nullptr) {
            l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            launch_dense_linear_prequant(lin, out, M);
            return;
        }
        l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                   x, signs, d_i8_x_rot_, lin.K);
        if (M <= max_decode_batch_ || !pitch64) {
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            if (k_i8_row_dec_pf_ != nullptr && i8_dec_ks_ > 0) {
                const int ks = i8tiers::i8_dec_pf_ks(lin.N, lin.K, i8_dec_ks_, !no_i8_fast_dec);
                const int cols = 16 * (8 / ks);
                const uint32_t gx = (uint32_t)((lin.N + cols - 1) / cols);
                l0_.launch(k_i8_row_dec_pf_, gx, gy, 1, 128, 1, 1,
                           d_i8_x_rot_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K, ks, i8_dec_pfd_);
            } else if (!no_i8_fast_dec && lin.N >= i8tiers::kDecWideN && k_i8_row_dec_nosplit_ != nullptr) {
                const uint32_t gx = (uint32_t)((lin.N + 127) / 128);
                l0_.launch(k_i8_row_dec_nosplit_, gx, gy, 1, 128, 1, 1,
                           d_i8_x_rot_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
            } else {
                const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
                l0_.launch(k_i8_row_dec_, gx, gy, 1, 128, 1, 1,
                           d_i8_x_rot_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
            }
            return;
        }
        const uint32_t gx = (uint32_t)((lin.N + 127) / 128), gy = (uint32_t)((M + 63) / 64);
        l0_.launch(k_i8_row_pre_, gx, gy, 1, 128, 1, 1,
                   d_i8_x_rot_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    const bool b3 = lin.bits == 3;
    const bool had64 = lin.had_block == 64;
    const Q3LinearPlan plan = q3_plan_linear(M, lin.bits, lin.K, max_decode_batch_, verify_w4a8_, use_dpas_m1_);

    if (plan.kind == Q3Gemm::SimtPerRow) {
        const uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        const int step = b3 ? 1 : 8; // the XeBit3 SIMT kernels take one row, the XeBit4 ones up to eight
        for (int off = 0; off < M; off += step) {
            const int mc = std::min(step, M - off);
            ze_kernel_handle_t k = b3 ? (had64 ? k_x3_dec64_m1_ : k_x3_dec128_m1_)
                                      : (had64 ? k_dec64_[mc] : k_dec128_[mc]);
            void* x_ptr = (uint8_t*)x + (size_t)off * lin.K * 2;
            void* o_ptr = (uint8_t*)out + (size_t)off * lin.N * 2;
            l0_.launch(k, gx, 1, 1, 128, 1, 1,
                       x_ptr, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, o_ptr, lin.N, lin.K);
        }
        return;
    }

    const bool a16 = plan.kind == Q3Gemm::DpasA16;
    ze_kernel_handle_t k_act = a16 ? (had64 ? k_fwht64_actq16_ : k_fwht128_actq16_)
                                   : (had64 ? k_fwht64_actq_ : k_fwht128_actq_);
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
    if (!a16 && M > max_decode_batch_) {
        launch_dense_linear_prequant(lin, out, M);
        return;
    }
    // Decode and verify run the 128-GRF split-K kernels, prefill the 256-GRF ones.
    ze_kernel_handle_t k_dpas;
    int wg_n = 2; // 16-column sub-tiles of N per work-group
    if (M <= max_decode_batch_) {
        const bool sk8 = use_sk8_wgn1_ && q3_use_sk8_wgn1(lin.N, lin.K, lin.bits);
        wg_n = sk8 ? 1 : 2;
        if (plan.tile_rows == 8) {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m8_sk8_128_ : k_dpas_m8_sk8_128_)
                         : (b3 ? k_x3_dpas_m8_128_     : k_dpas_m8_sk4_128_);
        } else if (plan.tile_rows == 16) {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m16_sk8_128_ : k_dpas_m16_sk8_128_)
                         : (b3 ? k_x3_dpas_m16_128_     : k_dpas_m16_sk4_128_);
        } else {
            k_dpas = sk8 ? (b3 ? k_x3_dpas_m32_sk8_128_ : k_dpas_m32_sk8_128_)
                         : (b3 ? k_x3_dpas_m32_128_     : k_dpas_m32_sk4_128_);
        }
    } else if (plan.tile_rows == 32) {
        k_dpas = b3 ? k_x3_dpas_m32_ : k_dpas_m32_sk4_;
    } else if (plan.tile_rows == 64) {
        k_dpas = b3 ? k_x3_dpas_m64_ : k_dpas_m64_;
        wg_n = 16;
    } else if (lin.N <= 5120) {
        k_dpas = b3 ? k_x3_dpas_m128_wg8_ : k_dpas_m128_wg8_;
        wg_n = 8;
    } else {
        k_dpas = b3 ? k_x3_dpas_m128_ : k_dpas_m128_;
        wg_n = 16;
    }
    const uint32_t lx = (wg_n <= 2) ? 128u : (uint32_t)(wg_n * 16); // split-K tiles: 4x2 or 8x1 = 8 subgroups = 128 threads
    const uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    const uint32_t gy = (uint32_t)((plan.rows + plan.tile_rows - 1) / plan.tile_rows);
    const int dump = a16 ? 2 : 0; // 2: the kernel recombines the two digit rows of each token
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, plan.rows, lin.N, lin.K, dump);
}

// Native EXL3 projection. A part reads the normalized BF16 activations, rotates them (suh, H128) into FP16 and runs the
// exact FP16 DPAS decode kernel (M <= max_decode_batch_, every row independent of M, so a verify batch equals serial
// decode) or the 256-GRF prefill kernel. Parts of a fused projection write their own column range: straight into the
// output at M == 1, through the staging buffer and a 2D copy otherwise (the kernels write a dense [M, part N] block).
void Qwen3HybridEngine::launch_exl3_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    if (!is_exl3_ || !lin.is_exl3() || M < 1 || M > max_batch_) {
        throw std::runtime_error("Fail-closed: launch_exl3_linear without loaded EXL3 kernels/weights or M=" +
                                 std::to_string(M) + " out of range");
    }
    const bool use_dec = M <= max_decode_batch_;
    const bool multi_part = lin.exl3_parts.size() > 1;
    const int apply_h128 = 1;
    if (M == 1 && lin.exl3_parts.size() == 2 &&
        exl3_dec_pair_m1(l0_, exl3_sk_, lin.exl3_parts[0], lin.exl3_parts[1], x, out, lin.N)) return;
    for (const Q4Exl3Part& part : lin.exl3_parts) {
        const int slot = exl3_bits2_index(part.bits2);
        if (slot < 0) throw std::runtime_error("Fail-closed: launch_exl3_linear invalid bits2=" + std::to_string(part.bits2));
        // Prefill chunks: decode the part once per N-strip into an L2-resident scratch and run one XMX GEMM per strip.
        // The fused epilogue writes straight into the output row (ldc = lin.N, col_off = part.col_offset): no staging copy.
        if (!use_dec && exl3_dp_enabled_) {
            const Exl3DpPath dp = exl3_dp_choose(exl3_prefill_dtype_, kExl3DpAutoInt8,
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
        const bool staged = multi_part && M > 1;
        if (multi_part) dst = staged ? d_exl3_part_out_ : static_cast<uint16_t*>(out) + part.col_offset;
        const bool i8_prefill = !use_dec && exl3_prefill_uses_int8(exl3_prefill_dtype_, part.bits2, /*is_routed_moe=*/false);
        if (!i8_prefill) {
            l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u, x, part.suh, d_exl3_a_f16_, M, part.K);
        }
        if (use_dec) {
            exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot], part.bits2, d_exl3_a_f16_, part.w_pack,
                                  part.svh, dst, M, part.N, part.K, apply_h128);
        } else if (i8_prefill) {
            l0_.launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u, x, part.suh, d_xi8_, d_exl3_sx_, d_exl3_xhat_, M, part.K);
            l0_.launch(k_exl3_dense_pre_i8_[(size_t)slot], (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                       128u, 1u, 1u, d_xi8_, d_exl3_sx_, d_exl3_xhat_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        } else {
            l0_.launch(k_exl3_dense_pre_f16_[(size_t)slot], (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                       128u, 1u, 1u, d_exl3_a_f16_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        }
        if (staged) {
            l0_.d2d_2d(out, (size_t)lin.N * 2, (size_t)part.col_offset * 2, d_exl3_part_out_, (size_t)part.N * 2,
                       (size_t)part.N * 2, (size_t)M);
        }
    }
}

// FP32 logits [rows, vocab] from the EXL3 lm_head, 16 rows per launch.
void Qwen3HybridEngine::launch_exl3_lm_head_logits(void* hidden, void* logits, int rows) {
    if (!lm_head_exl3_.is_exl3() || lm_head_exl3_.exl3_parts.size() != 1) {
        throw std::runtime_error("Fail-closed: launch_exl3_lm_head_logits without an EXL3 lm_head");
    }
    const Q4Exl3Part& part = lm_head_exl3_.exl3_parts[0];
    const int slot = exl3_bits2_index(part.bits2);
    const int apply_h128 = 1;
    for (int r0 = 0; r0 < rows; r0 += kQ3MaxVerifyRows) {
        const int rm = std::min(kQ3MaxVerifyRows, rows - r0);
        void* xr = static_cast<uint16_t*>(hidden) + (size_t)r0 * (size_t)part.K;
        void* yr = static_cast<float*>(logits) + (size_t)r0 * (size_t)part.N;
        l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)rm, 1u, 16u, 1u, 1u, xr, part.suh, d_exl3_a_f16_, rm, part.K);
        l0_.launch(k_exl3_lmhead_dec_[(size_t)slot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                   d_exl3_a_f16_, part.w_pack, part.svh, yr, rm, part.N, part.K, apply_h128);
    }
}

// Chunked (WY) GDN prefill: conv -> q/k norm + gates -> 64-token WY chunks -> output norm and gate, one sub-range of
// wy_sub_ rows at a time so the intermediates stay in cache. Replaces the serial per-token recurrence.
void Qwen3HybridEngine::enqueue_gdn_chunked(const Q3LayerWeights& lw, int M, void* ab_ptr, int ab_stride,
                                            int qkvz_stride, bool fuse_out_actq) {
    const int Hk = local_.Hk, Hv = local_.Hv, hv_d = local_.hv_d();
    const int commit_state = 1, write_out = 1;
    for (int t0 = 0; t0 < M; t0 += wy_sub_) {
        const int ms = std::min(wy_sub_, M - t0);
        const int n_chunks = (ms + 63) / 64;
        l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv_ + 2047) / 2048), (uint32_t)((ms + 15) / 16), 1, 256, 1, 1,
                   d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_positions_, ms, c_qkv_, qkvz_stride, t0);
        l0_.launch(k_gdn_prep_qkab_, (uint32_t)((ms + 3) / 4), (uint32_t)Hk, 1, 64, 1, 1,
                   d_qkv_conv_, static_cast<uint16_t*>(ab_ptr) + (size_t)t0 * ab_stride, lw.A_log, lw.dt_bias,
                   d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_, ms, Hk, Hv, ab_stride);
        l0_.launch(k_gdn_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                   d_qkv_conv_, d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_, ms, Hk, Hv, n_chunks);
        l0_.launch(k_gdn_wy_recur_, 4u, (uint32_t)Hv, 1, 128, 1, 1,
                   d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                   lw.S_state, d_gdn_o_, ms, Hv, n_chunks, commit_state, write_out);
        if (fuse_out_actq) {
            l0_.launch(k_gdn_norm_gate_fwht_, (uint32_t)ms, 1, 1, 256, 1, 1,
                       d_gdn_o_, static_cast<uint16_t*>(d_qkvz_) + (size_t)t0 * qkvz_stride, lw.gdn_norm_w,
                       lw.gdn_out_proj.signs, static_cast<int8_t*>(d_xi8_) + (size_t)t0 * hv_d,
                       static_cast<float*>(d_sx_) + t0, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)ms, 1, 16, 1, 1,
                       d_gdn_o_, static_cast<uint16_t*>(d_qkvz_) + (size_t)t0 * qkvz_stride, lw.gdn_norm_w,
                       static_cast<uint16_t*>(d_gdn_y_) + (size_t)t0 * hv_d, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
        }
    }
    l0_.launch(k_gdn_conv_ring_, (uint32_t)((c_qkv_ + 255) / 256), 3u, 1, 256, 1, 1,
               d_qkvz_, lw.conv_ring, d_positions_, M, c_qkv_, qkvz_stride);
}

// Sums the BF16 [M, H] partial outputs of all ranks in place.
void Qwen3HybridEngine::enqueue_allreduce(void* buf, int M) {
    if (shard_.size <= 1) return;
    const int H = cfg_.hidden_size;
    const int rank = shard_.rank, size = shard_.size;
    const int n_elems = M * H;
    const int stripes = M <= max_decode_batch_ ? q3_ar_stripes(H, M) : 1;
    if (!tp_.p2p) {
        if (M <= max_decode_batch_) {
            l0_.launch(k_tp_ar_host_small_, (uint32_t)(M * stripes), 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.h_recv, tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, size, H / stripes, tp_.slot_stride);
        } else {
            tp_.large_slot ^= 1;
            const int slot = tp_.large_slot;
            const size_t dst_off_bytes = ((size_t)(slot * size + rank)) * (size_t)tp_.slot_stride * 2u;
            const size_t copy_bytes = (size_t)n_elems * 2u;
            void* pdst = static_cast<uint8_t*>(tp_.h_recv) + dst_off_bytes;
            l0_.d2h(pdst, buf, copy_bytes);
            l0_.launch(k_barrier_host_, 1u, 1u, 1u, 1u, 1u, 1u,
                       tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, size);
            const uint32_t n_vec = (uint32_t)(n_elems >> 3);
            const uint32_t gx = (n_vec + 255u) / 256u;
            l0_.launch(k_tp_ar_host_pipe_, gx, 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.h_recv, tp_.d_epoch, slot, rank, size, n_elems, tp_.slot_stride);
        }
        return;
    }
    if (M <= max_decode_batch_) {
        if (k_tp_ar_rows_) {
            l0_.launch(k_tp_ar_rows_, (uint32_t)(M * stripes), 1u, 1u, 256u, 1u, 1u,
                       buf, tp_.d_peer_bufs, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err,
                       rank, size, H / stripes, tp_.slot_stride, 1);
            return;
        }
        l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                   buf, tp_.d_peer_bufs, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size, n_elems, tp_.slot_stride);
        return;
    }
    tp_.large_slot ^= 1;
    const int slot = tp_.large_slot;
    static const bool force_d2d = env_flag_on("XE_TP_D2D");
    static const bool force_sc = env_flag_on("XE_TP_SCATTER");
    const bool use_sc = force_sc || (!force_d2d && M <= 1024);
    const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
    if (use_sc) {
        l0_.launch(k_tp_ar_scatter_, gx, 1u, 1u, 256u, 1u, 1u,
                   buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, n_elems, tp_.slot_stride);
    } else {
        const size_t dst_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2;
        for (int dst = 0; dst < size; ++dst) {
            if (dst != rank) l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[dst]) + dst_off, buf, (size_t)n_elems * 2);
        }
    }
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
    const int slot_arg = use_sc ? -1 : slot;
    l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, tp_.d_peer_bufs, tp_.d_epoch, slot_arg, rank, size, n_elems, tp_.slot_stride);
}

void Qwen3HybridEngine::enqueue_reduce_scatter(void* buf, int M) {
    const int H = local_.H, rank = shard_.rank, size = shard_.size;
    if (!tp_.p2p) {
        l0_.launch(k_rs_host_, 16, 1, 1, 256, 1, 1, buf, tp_.h_recv, tp_.h_flags,
                   tp_.d_epoch, tp_.h_err, rank, size, M, H, tp_.slot_stride);
        return;
    }
    const bool use_i8 = tp_.prefill_int8 && size == 2 && M > 32 && (H % 128 == 0) &&
                        k_tp_quant_slice_i8_ && k_tp_rs_dequant_sum2_i8_ && tp_.d_i8_send;
    if (use_i8) {
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
        const int n_other = other.count * H;
        const uint32_t gx_q = (uint32_t)(((size_t)(n_other / 128) * 16u + 255u) / 256u);
        l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(buf, other.begin, H), tp_.d_i8_send, tp_.d_epoch, tp_.h_err, n_other, 0, 0);
        const size_t peer_slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
        const size_t wire_bytes = (size_t)n_other + ((size_t)n_other / 128u) * sizeof(float);
        l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + peer_slot_off, tp_.d_i8_send, wire_bytes);
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const int n_own = own.count * H;
        const uint32_t gx = (uint32_t)(((size_t)(n_own >> 3) + 255u) / 256u);
        const size_t own_slot_off = ((size_t)slot * size + (1 - rank)) * (size_t)tp_.slot_stride * 2u;
        const void* peer_src = static_cast<const uint8_t*>(tp_.d_recv) + own_slot_off;
        l0_.launch(k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(buf, own.begin, H), peer_src, tp_.d_epoch, tp_.h_err, rank, n_own, 0);
        return;
    }
    static const bool force_sc = [] {
        const char* e = std::getenv("XE_Q3_RS_SCATTER");
        return e && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    if (!force_sc && M >= 256) {
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        for (int dst = 0; dst < size; ++dst) {
            if (dst == rank) continue;
            const auto peer_rows = q3_rows(M, {dst, size});
            const size_t slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
            l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[dst]) + slot_off,
                    row_ptr(buf, peer_rows.begin, H),
                    (size_t)peer_rows.count * (size_t)H * 2u);
        }
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const auto own = q3_rows(M, shard_);
        const int n_elems = own.count * H;
        const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(buf, own.begin, H), tp_.d_peer_bufs, tp_.d_epoch,
                   slot, rank, size, n_elems, tp_.slot_stride);
        return;
    }
    const uint32_t gx = (((M + size - 1) / size) * H + 2047) / 2048;
    l0_.launch(k_rs_scatter_, gx, 1, 1, 256, 1, 1, buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, M, H, tp_.slot_stride);
    l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
    l0_.launch(k_rs_reduce_, gx, 1, 1, 256, 1, 1, buf, tp_.d_peer_bufs, tp_.d_epoch, rank, size, M, H, tp_.slot_stride);
}

// Row-parallel projection + TP communication. Under sequence-parallel P2P with
// BCS overlap, compute peer-owned rows first and transfer them on BCS while CCS
// projects our own rows, hiding PCIe reduce-scatter traffic behind XMX compute.
void Qwen3HybridEngine::launch_row_proj_and_comm(const Q3PackedLinear& lin, void* x, void* out, int M,
                                                 bool prequant, bool sp, const void** deferred_rs_peer_src) {
    if (deferred_rs_peer_src) *deferred_rs_peer_src = nullptr;
    static const bool allow_rs_overlap = [] {
        const char* e = std::getenv("XE_Q3_RS_OVERLAP");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    const bool exl3_fp16_half_too_small =
        lin.is_exl3() && exl3_dp_enabled_ && exl3_prefill_dtype_ == Exl3PrefillDtype::Fp16 &&
        M >= kExl3DpMinRowsFp16 && (M / 2) < kExl3DpMinRowsFp16;
    if (allow_rs_overlap && !exl3_fp16_half_too_small && sp && tp_.overlap && tp_.p2p && shard_.size == 2 && M % 256 == 0) {
        const int rank = shard_.rank, size = shard_.size, H = local_.H;
        const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
        const bool use_i8 = tp_.prefill_int8 && (H % 128 == 0) &&
                            k_tp_quant_slice_i8_ && k_tp_rs_dequant_sum2_i8_ && tp_.d_i8_send;
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        const size_t slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
        void* peer_dst = static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + slot_off;
        const uint32_t ev = (uint32_t)tp_.copies.size() * 2u;
        auto enqueue_send_other = [&](int m0, int cnt) {
            if (use_i8) {
                const int n_other = cnt * H;
                const uint32_t gx_q = (uint32_t)(((size_t)(n_other / 128) * 16u + 255u) / 256u);
                l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                           row_ptr(out, m0, H), tp_.d_i8_send, tp_.d_epoch, tp_.h_err, n_other, 0, 0);
                const size_t wire_bytes = (size_t)n_other + ((size_t)n_other / 128u) * sizeof(float);
                tp_.copies.push_back({peer_dst, tp_.d_i8_send, wire_bytes});
            } else {
                tp_.copies.push_back({peer_dst, row_ptr(out, m0, H), (size_t)cnt * (size_t)H * 2u});
            }
            l0_.ccs_barrier_signal(l0_.copy_event(ev));
        };
        bool did_exl3_sliced = false;
        if (!prequant && lin.is_exl3() && lin.exl3_parts.size() == 1 && exl3_dp_enabled_ && M > max_decode_batch_) {
            const Q4Exl3Part& part = lin.exl3_parts[0];
            const Exl3DpPath dp = exl3_dp_choose(exl3_prefill_dtype_, kExl3DpAutoInt8,
                                                 part.bits2, M, part.N, part.K);
            if (dp != Exl3DpPath::Legacy) {
                Exl3DpPart dpp;
                dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                const std::vector<Exl3DpRowSlice> slices = {{other.begin, other.count}, {own.begin, own.count}};
                exl3_dp_launch_part_sliced(
                    l0_, exl3_dp_, exl3_dp_scratch_, dp, dpp, slices,
                    [](int, int) { return false; },
                    [&](size_t si, int m0, int cnt) {
                        if (si == 0) enqueue_send_other(m0, cnt);
                    });
                did_exl3_sliced = true;
            }
        }
        if (!did_exl3_sliced) {
            if (prequant) launch_dense_linear_prequant(lin, row_ptr(out, other.begin, H), other.count, other.begin);
            else          launch_dense_linear(lin, row_ptr(x, other.begin, lin.K), row_ptr(out, other.begin, H), other.count);

            enqueue_send_other(other.begin, other.count);

            if (prequant) launch_dense_linear_prequant(lin, row_ptr(out, own.begin, H), own.count, own.begin);
            else          launch_dense_linear(lin, row_ptr(x, own.begin, lin.K), row_ptr(out, own.begin, H), own.count);
        }

        l0_.ccs_wait(l0_.copy_event(ev + 1u));
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const int n_elems = own.count * H;
        const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
        if (use_i8) {
            const size_t own_slot_off = ((size_t)slot * size + (1 - rank)) * (size_t)tp_.slot_stride * 2u;
            const void* peer_src = static_cast<const uint8_t*>(tp_.d_recv) + own_slot_off;
            if (deferred_rs_peer_src != nullptr) {
                *deferred_rs_peer_src = peer_src;
            } else {
                l0_.launch(k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                           row_ptr(out, own.begin, H), peer_src, tp_.d_epoch, tp_.h_err, rank, n_elems, 0);
            }
        } else {
            l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                       row_ptr(out, own.begin, H), tp_.d_peer_bufs, tp_.d_epoch,
                       slot, rank, size, n_elems, tp_.slot_stride);
        }
        return;
    }
    if (prequant) launch_dense_linear_prequant(lin, out, M);
    else          launch_dense_linear(lin, x, out, M);
    if (sp) enqueue_reduce_scatter(out, M);
    else    enqueue_allreduce(out, M);
}

void Qwen3HybridEngine::enqueue_gather(int M) {
    const int H = local_.H, rank = shard_.rank, size = shard_.size;
    if (!tp_.p2p) {
        l0_.launch(k_ag_host_, 16, 1, 1, 256, 1, 1, d_norm_, tp_.h_ag, tp_.h_flags,
                   tp_.d_epoch, tp_.h_err, rank, size, M, H, tp_.slot_stride);
        return;
    }
    const bool use_i8 = tp_.prefill_int8 && size == 2 && M > 32 && (H % 128 == 0) &&
                        k_tp_quant_slice_i8_ && k_tp_ag_dequant_i8_ && tp_.d_i8_send;
    if (use_i8) {
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
        const int n_own = own.count * H;
        const uint32_t gx_q = (uint32_t)(((size_t)(n_own / 128) * 16u + 255u) / 256u);
        l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(d_norm_, own.begin, H), tp_.d_i8_send, tp_.d_epoch, tp_.h_err, n_own, 0, 1);
        const size_t peer_slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
        const size_t wire_bytes = (size_t)n_own + ((size_t)n_own / 128u) * sizeof(float);
        l0_.d2d(static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + peer_slot_off, tp_.d_i8_send, wire_bytes);
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const int n_other = other.count * H;
        const uint32_t gx_d = (uint32_t)(((size_t)(n_other >> 3) + 255u) / 256u);
        const size_t own_slot_off = ((size_t)slot * size + (1 - rank)) * (size_t)tp_.slot_stride * 2u;
        const void* peer_src = static_cast<const uint8_t*>(tp_.d_recv) + own_slot_off;
        l0_.launch(k_tp_ag_dequant_i8_, gx_d, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(d_norm_, other.begin, H), peer_src, tp_.d_epoch, n_other, 0);
        return;
    }
    const uint32_t gx = (((M + size - 1) / size) * H + 2047) / 2048;
    l0_.launch(k_ag_rows_, gx, 1, 1, 256, 1, 1, d_norm_, tp_.d_peer_norms, rank, size, M, H);
    l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
}

// Both ranks need all normalized rows for their column-parallel projection. The
// copy engine sends owned rows while CCS projects those very rows (read/read).
void Qwen3HybridEngine::launch_from_norm(const Q3PackedLinear& lin, void* out, int M, bool gather, bool ag_prequant) {
    const bool exl3_fp16_half_too_small =
        lin.is_exl3() && exl3_dp_enabled_ && exl3_prefill_dtype_ == Exl3PrefillDtype::Fp16 &&
        M >= kExl3DpMinRowsFp16 && (M / 2) < kExl3DpMinRowsFp16;
    if (!gather || !tp_.overlap || M % 256 != 0 || exl3_fp16_half_too_small) {
        if (gather) enqueue_gather(M);
        launch_dense_linear(lin, d_norm_, out, M);
        return;
    }
    const int rank = shard_.rank, size = shard_.size, H = local_.H;
    const auto own = q3_rows(M, shard_), other = q3_rows(M, {1 - rank, 2});
    auto* src = row_ptr(d_norm_, own.begin, H);
    const bool use_i8 = tp_.p2p && tp_.prefill_int8 && size == 2 && (H % 128 == 0) &&
                        k_tp_quant_slice_i8_ && k_tp_ag_dequant_i8_ && tp_.d_i8_send;
    if (use_i8) {
        tp_.large_slot ^= 1;
        const int slot = tp_.large_slot;
        const int n_own = own.count * H;
        if (!ag_prequant) {
            const uint32_t gx_q = (uint32_t)(((size_t)(n_own / 128) * 16u + 255u) / 256u);
            l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                       src, tp_.d_i8_send, tp_.d_epoch, tp_.h_err, n_own, 0, 1);
        }
        const size_t peer_slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
        void* peer_dst = static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + peer_slot_off;
        const size_t wire_bytes = (size_t)n_own + ((size_t)n_own / 128u) * sizeof(float);
        const uint32_t ev = (uint32_t)tp_.copies.size() * 2u;
        tp_.copies.push_back({peer_dst, tp_.d_i8_send, wire_bytes});
        l0_.ccs_barrier_signal(l0_.copy_event(ev));
        launch_dense_linear(lin, src, row_ptr(out, own.begin, lin.N), own.count);
        l0_.ccs_wait(l0_.copy_event(ev + 1u));
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
        const int n_other = other.count * H;
        const uint32_t gx_d = (uint32_t)(((size_t)(n_other >> 3) + 255u) / 256u);
        const size_t own_slot_off = ((size_t)slot * size + (1 - rank)) * (size_t)tp_.slot_stride * 2u;
        const void* peer_src = static_cast<const uint8_t*>(tp_.d_recv) + own_slot_off;
        l0_.launch(k_tp_ag_dequant_i8_, gx_d, 1u, 1u, 256u, 1u, 1u,
                   row_ptr(d_norm_, other.begin, H), peer_src, tp_.d_epoch, n_other, 0);
        launch_dense_linear(lin, row_ptr(d_norm_, other.begin, H), row_ptr(out, other.begin, lin.N), other.count);
        return;
    }
    auto* dst = row_ptr(tp_.p2p ? tp_.peer_norm : tp_.h_ag, own.begin, H);
    const uint32_t ev = (uint32_t)tp_.copies.size() * 2;
    tp_.copies.push_back({dst, src, (size_t)own.count * H * 2});
    l0_.ccs_barrier_signal(l0_.copy_event(ev));
    launch_dense_linear(lin, src, row_ptr(out, own.begin, lin.N), own.count);
    l0_.ccs_wait(l0_.copy_event(ev + 1));
    if (tp_.p2p) {
        l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
    } else {
        l0_.launch(k_barrier_host_, 1, 1, 1, 1, 1, 1, tp_.h_flags, tp_.d_epoch, tp_.h_err, rank, size);
        l0_.h2d(row_ptr(d_norm_, other.begin, H), row_ptr(tp_.h_ag, other.begin, H), (size_t)other.count * H * 2);
    }
    launch_dense_linear(lin, row_ptr(d_norm_, other.begin, H), row_ptr(out, other.begin, lin.N), other.count);
}

// The GDN recurrence over M tokens. For 2 <= M <= 16 q, k and the gates are staged once per work-group and each
// sub-group updates four state rows; the arithmetic and its order match the one-row kernel that M == 1 and unchunked
// prefill use, so a verify batch, its commit and serial decode agree bit for bit.
void Qwen3HybridEngine::enqueue_gdn_step(const Q3LayerWeights& lw, void* ab_ptr, int ab_stride, int M,
                                         int commit_state, int write_out) {
    const int Hk = local_.Hk, Hv = local_.Hv;
    if (M >= 2 && M <= max_decode_batch_) {
        l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                   d_qkv_conv_, ab_ptr, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                   M, Hk, Hv, ab_stride, commit_state, write_out);
    } else {
        l0_.launch(k_gdn_step_, (uint32_t)Hv, (uint32_t)(cfg_.gdn_v_head_dim / 8), 1, 128, 1, 1,
                   d_qkv_conv_, ab_ptr, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                   M, Hk, Hv, ab_stride, commit_state, write_out);
    }
}

void Qwen3HybridEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head, bool is_verify,
                                          int out_mode, float mass_temp) {
    const int H = cfg_.hidden_size;
    const int Hq = local_.Hq;
    const int Hkv = local_.Hkv;
    const int D = local_.D;
    const int I = local_.I;
    const int gqa = Hq / Hkv;
    const int Hv = local_.Hv;
    const int hv_d = local_.hv_d();
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    int commit_flag = is_verify ? 0 : 1;
    const bool chunked_gdn = !is_verify && wy_sub_ > 0 && M >= 64;
    const bool sp = tp_.active_sp;
    const Q3Range own = sp ? q3_rows(M, shard_) : Q3Range{0, M};
    auto* own_hidden = row_ptr(d_hidden_, own.begin, H);
    auto* own_norm = row_ptr(d_norm_, own.begin, H);
    static const bool disable_fused_actq = (std::getenv("XE_NO_FUSED_ACTQ") != nullptr &&
                                            std::atoi(std::getenv("XE_NO_FUSED_ACTQ")) != 0);
    const bool can_fuse_pre = !disable_fused_actq && (M > max_decode_batch_);
    static const bool force_i8_bf16_pre = env_flag_on("XE_I8_PREFILL_BF16");
    auto dpas_safe_lin = [](const Q3PackedLinear& lin) {
        if (lin.bits == 8 && (force_i8_bf16_pre || (lin.N % 32) != 0)) return false;
        const int64_t bound = (lin.bits == 3) ? 8192LL : 16384LL;
        return (int64_t)lin.K * bound <= (int64_t)INT32_MAX;
    };

    ze_kernel_handle_t k_gdn_core_m1 = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_q3_gdn_m1_mu);
        auto it = g_q3_gdn_m1.find(this);
        if (it != g_q3_gdn_m1.end()) k_gdn_core_m1 = it->second;
    }

    static const bool no_fused_tp_norm = env_flag_on("XE_NO_Q3_FUSED_TP_NORM");
    const bool can_fuse_tp_norm = !no_fused_tp_norm && sp && tp_.overlap && tp_.p2p && tp_.prefill_int8 &&
                                  shard_.size == 2 && (M % 256 == 0) && (H % 128 == 0) &&
                                  k_tp_rs_i8_add_rmsnorm_q8_ != nullptr && tp_.d_i8_send != nullptr;
    const void* prev_mlp_rs_peer = nullptr;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(M, l, name, [&] {
                if (xefitq_ && weight.is_xefitq()) return xefitq_->linear_bytes(weight.xefitq_id);
                return packed_linear_bytes(weight);
            }, launch);
        };
        int tap_idx = -1;
        if (l > 0 && d_aux_taps_ != nullptr) {
            for (int ti = 0; ti < (int)aux_tap_layers_.size(); ++ti) {
                if (aux_tap_layers_[ti] == l - 1) { tap_idx = ti; break; }
            }
        }
        const Q3PackedLinear& first_lin = lw.is_linear ? lw.in_proj_qkvz : lw.qkv_gate_proj;
        const bool first_single = !lw.is_linear || lw.ab_fused;
        const bool fuse_in = can_fuse_pre && (!sp || l == 0) && first_single && tap_idx < 0 &&
                             first_lin.had_block == 128 && (H % 128 == 0) && dpas_safe_lin(first_lin);

        bool in_ag_prequant = false;
        if (prev_mlp_rs_peer != nullptr) {
            l0_.launch(k_tp_rs_i8_add_rmsnorm_q8_, (uint32_t)own.count, 1u, 1u, 256u, 1u, 1u,
                       own_hidden, row_ptr(d_mlp_out_, own.begin, H), prev_mlp_rs_peer,
                       lw.input_layernorm, own_norm, tp_.d_i8_send, tp_.h_err,
                       shard_.rank, own.count, H, cfg_.rms_norm_eps);
            prev_mlp_rs_peer = nullptr;
            in_ag_prequant = true;
        } else if (fuse_in) {
            if (l == 0) {
                l0_.launch(k_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_hidden_, lw.input_layernorm, first_lin.signs, d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_hidden_, d_mlp_out_, lw.input_layernorm, first_lin.signs, d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            }
        } else if (l == 0) {
            l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else if (tap_idx >= 0) {
            int num_taps = (int)aux_tap_layers_.size();
            l0_.launch(k_add_rmsnorm_1pw_tap_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_,
                       d_aux_taps_, H, tap_idx, num_taps, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)own.count, 1, 1, 256, 1, 1,
                       own_hidden, row_ptr(d_mlp_out_, own.begin, H), lw.input_layernorm, own_norm, H, cfg_.rms_norm_eps);
        }

        const void* o_rs_peer = nullptr;
        const void** o_rs_out = can_fuse_tp_norm ? &o_rs_peer : nullptr;

        if (lw.is_linear) {
            const int Hk = local_.Hk;
            const bool fuse_gdn = can_fuse_pre && lw.gdn_out_proj.had_block == 128 && dpas_safe_lin(lw.gdn_out_proj);
            const bool can_fuse_gdn_m1 = (k_gdn_core_m1 != nullptr) && (M == 1) && !is_verify && !chunked_gdn && !fuse_gdn &&
                                         (cfg_.gdn_k_head_dim == 128) && (cfg_.gdn_v_head_dim == 128) &&
                                         (Hk > 0) && (Hv > 0) && ((Hv % Hk) == 0);
            const bool fuse_vnni_ab = can_fuse_gdn_m1 && !lw.ab_fused && !lw.in_proj_ab.is_exl3() && !lw.in_proj_ab.is_xefitq() &&
                                      (q3_i8_kind(lw.in_proj_ab.bits, lw.in_proj_ab.had_block) == Q3I8Kind::Vnni) &&
                                      (lw.in_proj_ab.K == H) && (lw.in_proj_ab.N == 2 * Hv) &&
                                      (H <= 8192) && ((H % 128) == 0) && (((2 * Hv) % 16) == 0);

            int qkvz_stride = c_qkv_ + hv_d;
            void* ab_ptr = nullptr;
            int ab_stride = 2 * Hv;
            int conv_ab_off = 0, conv_ab_dim = 0;
            if (lw.ab_fused) {
                qkvz_stride = c_qkv_ + hv_d + 2 * Hv;
                if (fuse_in) project("in_proj_qkvz", lw.in_proj_qkvz, [&] { launch_dense_linear_prequant(lw.in_proj_qkvz, d_qkvz_, M); });
                else         project("in_proj_qkvz", lw.in_proj_qkvz, [&] { launch_from_norm(lw.in_proj_qkvz, d_qkvz_, M, sp && l > 0, in_ag_prequant); });
                ab_ptr = static_cast<uint16_t*>(d_qkvz_) + (c_qkv_ + hv_d);
                ab_stride = qkvz_stride;
                conv_ab_off = c_qkv_ + hv_d;
                conv_ab_dim = 2 * Hv;
            } else {
                project("in_proj_qkvz", lw.in_proj_qkvz, [&] { launch_from_norm(lw.in_proj_qkvz, d_qkvz_, M, sp && l > 0, in_ag_prequant); });
                ab_ptr = is_verify ? lw.ab_save : d_ab_;
                if (!fuse_vnni_ab) {
                    project("in_proj_ab", lw.in_proj_ab, [&] { launch_dense_linear(lw.in_proj_ab, d_norm_, ab_ptr, M); });
                }
            }

            if (can_fuse_gdn_m1) {
                const int use_vnni_ab = fuse_vnni_ab ? 1 : 0;
                void* w_ab_q  = fuse_vnni_ab ? lw.in_proj_ab.q_pack : d_dummy_;
                void* w_ab_sc = fuse_vnni_ab ? lw.in_proj_ab.d_row  : d_dummy_;
                void* ab_in   = fuse_vnni_ab ? d_dummy_             : ab_ptr;
                l0_.launch(k_gdn_core_m1, (uint32_t)Hv, 1u, 1u, 512u, 1u, 1u,
                           d_norm_, w_ab_q, w_ab_sc, ab_in, d_qkvz_,
                           lw.conv1d_w, lw.conv_ring, lw.A_log, lw.dt_bias, lw.S_state,
                           lw.gdn_norm_w, d_gdn_y_, d_positions_,
                           H, Hk, Hv, use_vnni_ab, commit_flag, cfg_.rms_norm_eps);
                project("gdn_out_proj", lw.gdn_out_proj, [&] { launch_row_proj_and_comm(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M, false, sp, o_rs_out); });
            } else if (chunked_gdn) {
                enqueue_gdn_chunked(lw, M, ab_ptr, ab_stride, qkvz_stride, fuse_gdn);
                project("gdn_out_proj", lw.gdn_out_proj, [&] { launch_row_proj_and_comm(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M, fuse_gdn, sp, o_rs_out); });
            } else {
                if (is_verify) {
                    l0_.launch(k_gdn_conv_verify_, (uint32_t)((c_qkv_ + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, lw.raw_qkv_save, lw.ab_save,
                               d_positions_, c_qkv_, qkvz_stride, conv_ab_off, conv_ab_dim);
                } else {
                    const int commit_ring = 1, save_raw = 0;
                    l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                               d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                               d_positions_, M, c_qkv_, qkvz_stride, conv_ab_off, conv_ab_dim,
                               commit_ring, save_raw);
                }

                const int write_out = 1;
                enqueue_gdn_step(lw, ab_ptr, ab_stride, M, commit_flag, write_out);

                if (fuse_gdn) {
                    l0_.launch(k_gdn_norm_gate_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                               d_gdn_o_, d_qkvz_, lw.gdn_norm_w, lw.gdn_out_proj.signs,
                               d_xi8_, d_sx_, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
                } else {
                    l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)M, 1, 16, 1, 1,
                               d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, c_qkv_, qkvz_stride, Hv, cfg_.rms_norm_eps);
                }
                project("gdn_out_proj", lw.gdn_out_proj, [&] { launch_row_proj_and_comm(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M, fuse_gdn, sp, o_rs_out); });
            }
        } else {
            if (fuse_in) project("qkv_gate_proj", lw.qkv_gate_proj, [&] { launch_dense_linear_prequant(lw.qkv_gate_proj, d_qkv_gate_, M); });
            else         project("qkv_gate_proj", lw.qkv_gate_proj, [&] { launch_from_norm(lw.qkv_gate_proj, d_qkv_gate_, M, sp && l > 0, in_ag_prequant); });

            const bool kv_int8 = kv_quant_ == Q3KvQuant::Int8;
            if (kv_int8) {
                l0_.launch(k_qkv_gate_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           d_q_, d_gate_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                           Hq, Hkv, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_qkv_gate_rope_, (uint32_t)(M >= 16 ? (Hq + Hkv + 7) / 8 : Hq + Hkv), (uint32_t)M, 1, M >= 16 ? 128 : 16, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
            }

            if (M > max_decode_batch_) {
                // Dense (causal, every key) mode of the XMX prefill; it never reads the sparse-union buffers.
                static const bool no_fa_m64 = env_flag_on("XE_NO_Q3_FA_M64");
                const bool use_fa_m64 = !no_fa_m64 && (D == 256) && (M >= 128) &&
                                        (kv_int8 ? (k_attn_pre_i8_m64_g2_ != nullptr)
                                                 : (k_attn_pre_bf16_m64_g2_ != nullptr));
                if (use_fa_m64) {
                    const uint32_t gx_fa = (uint32_t)((M + 63) / 64);
                    const uint32_t gz_fa = (uint32_t)((gqa + 1) / 2);
                    if (kv_int8) {
                        l0_.launch(k_attn_pre_i8_m64_g2_, gx_fa, (uint32_t)Hkv, gz_fa, 256, 1, 1,
                                   d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                                   d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                    } else {
                        l0_.launch(k_attn_pre_bf16_m64_g2_, gx_fa, (uint32_t)Hkv, gz_fa, 256, 1, 1,
                                   d_q_, lw.k_cache, lw.v_cache,
                                   d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                    }
                } else {
                    const int dense = 0;
                    for (int head_base = 0; head_base < gqa; head_base += 8) {
                        if (kv_int8) {
                            l0_.launch(k_attn_pre_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_dummy_, d_dummy_, d_dummy_,
                                       d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
                        } else {
                            l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                                       d_q_, lw.k_cache, lw.v_cache, d_dummy_, d_dummy_, d_dummy_,
                                       d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
                        }
                    }
                }
            } else {
                // One launch for all M causal query rows; each row splits its own history the way serial decode does.
                const int sliding_window = 0, ring_cap = 0;
                int ns_eff = num_splits;
                if (kv_int8) {
                    const bool slm_i8 = q3_is_slm_attn(l0_, k_attn_dec_i8_);
                    if (slm_i8 && Hkv <= 4 && num_splits > 1) {
                        ns_eff = std::min(max_splits_, num_splits * 4);
                    }
                    const uint32_t lx_i8 = slm_i8
                                               ? (uint32_t)(std::max(8, gqa) * 16)
                                               : (uint32_t)(gqa * 16);
                    l0_.launch(k_attn_dec_i8_, (uint32_t)ns_eff, (uint32_t)Hkv, (uint32_t)M,
                               lx_i8, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_,
                               Hq, Hkv, D, ns_eff, sliding_window, ring_cap, attn_scale);
                } else if (is_verify && M >= 2 && M <= 8 && k_attn_verify_shared_kv_ != nullptr) {
                    l0_.launch(k_attn_verify_shared_kv_, (uint32_t)ns_eff, (uint32_t)Hkv,
                               (uint32_t)((M + 1) / 2), 96, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_, M, ns_eff, attn_scale);
                } else {
                    const bool slm_bf = q3_is_slm_attn(l0_, k_attn_dec_);
                    if (slm_bf && k_attn_verify_shared_kv_ == nullptr && Hkv <= 4 && num_splits > 1) {
                        ns_eff = std::min(max_splits_, num_splits * 4);
                    }
                    const uint32_t lx_bf = slm_bf
                                               ? (uint32_t)(std::max(8, gqa) * 16)
                                               : (uint32_t)(gqa * 16);
                    l0_.launch(k_attn_dec_, (uint32_t)ns_eff, (uint32_t)Hkv, (uint32_t)M,
                               lx_bf, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_,
                               d_mid_o_, d_mid_ml_, d_attn_out_,
                               Hq, Hkv, D, ns_eff, sliding_window, ring_cap, attn_scale);
                }
                if (ns_eff > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns_eff);
                }
            }

            const bool fuse_attn = can_fuse_pre && lw.attn_o_proj.had_block == 128 &&
                                   ((Hq * D) % 128 == 0) && dpas_safe_lin(lw.attn_o_proj);
            if (fuse_attn) {
                l0_.launch(k_attn_gate_mul_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                           d_attn_out_, d_gate_, lw.attn_o_proj.signs, d_xi8_, d_sx_, Hq * D);
            } else {
                l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                           d_attn_out_, d_gate_, Hq * D);
            }
            project("attn_o_proj", lw.attn_o_proj, [&] { launch_row_proj_and_comm(lw.attn_o_proj, d_attn_out_, d_o_out_, M, fuse_attn, sp, o_rs_out); });
        }

        const bool fuse_mlp_in = can_fuse_pre && !sp && lw.mlp_gate_up.had_block == 128 &&
                                 (H % 128 == 0) && dpas_safe_lin(lw.mlp_gate_up);
        bool xefitq_silu_done = false;
        if (fuse_mlp_in) {
            l0_.launch(k_add_rmsnorm_1pw_fwht_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_o_out_, lw.post_attention_layernorm, lw.mlp_gate_up.signs,
                       d_xi8_, d_sx_, H, cfg_.rms_norm_eps);
            project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dense_linear_prequant(lw.mlp_gate_up, d_mlp_gu_, M); });
        } else if (o_rs_peer != nullptr) {
            l0_.launch(k_tp_rs_i8_add_rmsnorm_q8_, (uint32_t)own.count, 1u, 1u, 256u, 1u, 1u,
                       own_hidden, row_ptr(d_o_out_, own.begin, H), o_rs_peer,
                       lw.post_attention_layernorm, own_norm, tp_.d_i8_send, tp_.h_err,
                       shard_.rank, own.count, H, cfg_.rms_norm_eps);
            project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_from_norm(lw.mlp_gate_up, d_mlp_gu_, M, sp, true); });
        } else {
            l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)own.count, 1, 1, 256, 1, 1,
                       own_hidden, row_ptr(d_o_out_, own.begin, H), lw.post_attention_layernorm, own_norm, H, cfg_.rms_norm_eps);
            if (M == 1 && !sp && xefitq_ && lw.mlp_gate_up.is_xefitq() &&
                xefitq_->can_pair_gateup_silu(lw.mlp_gate_up.xefitq_id)) {
                project("mlp_gate_up", lw.mlp_gate_up, [&] {
                    xefitq_->launch_pair_gateup_silu(l0_, lw.mlp_gate_up.xefitq_id, d_norm_, d_mlp_act_);
                });
                xefitq_silu_done = true;
            } else {
                project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_from_norm(lw.mlp_gate_up, d_mlp_gu_, M, sp); });
            }
        }

        bool can_defer_mlp_rs = can_fuse_tp_norm && (l + 1 < cfg_.num_layers);
        if (can_defer_mlp_rs && d_aux_taps_ != nullptr) {
            for (int ti = 0; ti < (int)aux_tap_layers_.size(); ++ti) {
                if (aux_tap_layers_[ti] == l) { can_defer_mlp_rs = false; break; }
            }
        }

        const bool fuse_mlp_act = can_fuse_pre && lw.mlp_down.had_block == 128 &&
                                  (I % 128 == 0) && dpas_safe_lin(lw.mlp_down);
        static const bool allow_rs_overlap_mlp = [] {
            const char* e = std::getenv("XE_Q3_RS_OVERLAP");
            return !env_flag_on("XE_Q3_RS_OVERLAP_OFF") && !(e && std::strcmp(e, "0") == 0);
        }();
        bool fused_exl3_down = false;
        Exl3DpPath fused_exl3_down_path = Exl3DpPath::Legacy;
        ze_kernel_handle_t k_fused_down = nullptr;
        uint32_t fused_down_lws = 256u;
        if (lw.mlp_down.is_exl3() && M > max_decode_batch_ && exl3_dp_enabled_ &&
            !env_flag_on("XE_NO_EXL3_FUSED_GU") && lw.mlp_down.exl3_parts.size() == 1) {
            const Q4Exl3Part& part = lw.mlp_down.exl3_parts[0];
            if (part.K == I) {
                const Exl3DpPath dp = exl3_dp_choose(exl3_prefill_dtype_, kExl3DpAutoInt8,
                                                     part.bits2, M, part.N, part.K);
                if (dp == Exl3DpPath::StripInt8 && part.K == I && part.K <= 18432 &&
                    exl3_dp_.row_i8_enabled && exl3_dp_.prep_silu_gu_i8_row != nullptr) {
                    fused_exl3_down = true;
                    fused_exl3_down_path = Exl3DpPath::StripInt8;
                    k_fused_down = exl3_dp_.prep_silu_gu_i8_row;
                    fused_down_lws = 256u;
                }
            }
        }
        if (fused_exl3_down) {
            project("mlp_down", lw.mlp_down, [&] {
                const Q4Exl3Part& part = lw.mlp_down.exl3_parts[0];
                auto run_fused_prep = [&](int m0, int cnt) -> bool {
                    void* gu_s = row_ptr(d_mlp_gu_, m0, 2 * part.K);
                    l0_.launch(k_fused_down, (uint32_t)cnt, 1u, 1u, fused_down_lws, 1u, 1u,
                               gu_s, part.suh, exl3_dp_scratch_.a_i8,
                               exl3_dp_scratch_.sx, exl3_dp_scratch_.xhat, cnt, part.K);
                    return true;
                };
                Exl3DpPart dpp;
                dpp.x = nullptr; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = d_mlp_out_;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = lw.mlp_down.N; dpp.col_off = part.col_offset; dpp.apply_h128 = 1;
                if (allow_rs_overlap_mlp && sp && tp_.overlap && tp_.p2p && shard_.size == 2 && M % 256 == 0) {
                    const int rank = shard_.rank, size = shard_.size;
                    const auto other = q3_rows(M, {1 - rank, 2});
                    const bool use_i8 = tp_.prefill_int8 && (H % 128 == 0) &&
                                        k_tp_quant_slice_i8_ && k_tp_rs_dequant_sum2_i8_ && tp_.d_i8_send;
                    tp_.large_slot ^= 1;
                    const int slot = tp_.large_slot;
                    const size_t slot_off = ((size_t)slot * size + rank) * (size_t)tp_.slot_stride * 2u;
                    void* peer_dst = static_cast<uint8_t*>(tp_.peer_recv[1 - rank]) + slot_off;
                    const uint32_t ev = (uint32_t)tp_.copies.size() * 2u;
                    const std::vector<Exl3DpRowSlice> slices = {{other.begin, other.count}, {own.begin, own.count}};
                    exl3_dp_launch_part_sliced(
                        l0_, exl3_dp_, exl3_dp_scratch_, fused_exl3_down_path, dpp, slices, run_fused_prep,
                        [&](size_t si, int m0, int cnt) {
                            if (si == 0) {
                                if (use_i8) {
                                    const int n_other = cnt * H;
                                    const uint32_t gx_q = (uint32_t)(((size_t)(n_other / 128) * 16u + 255u) / 256u);
                                    l0_.launch(k_tp_quant_slice_i8_, gx_q, 1u, 1u, 256u, 1u, 1u,
                                               row_ptr(d_mlp_out_, m0, H), tp_.d_i8_send, tp_.d_epoch, tp_.h_err, n_other, 0, 0);
                                    const size_t wire_bytes = (size_t)n_other + ((size_t)n_other / 128u) * sizeof(float);
                                    tp_.copies.push_back({peer_dst, tp_.d_i8_send, wire_bytes});
                                } else {
                                    tp_.copies.push_back({peer_dst, row_ptr(d_mlp_out_, m0, H), (size_t)cnt * (size_t)H * 2u});
                                }
                                l0_.ccs_barrier_signal(l0_.copy_event(ev));
                            }
                        });
                    l0_.ccs_wait(l0_.copy_event(ev + 1u));
                    l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, rank, size);
                    const int n_elems = own.count * H;
                    const uint32_t gx = (uint32_t)(((n_elems >> 3) + 255) / 256);
                    if (use_i8) {
                        const size_t own_slot_off = ((size_t)slot * size + (1 - rank)) * (size_t)tp_.slot_stride * 2u;
                        const void* peer_src = static_cast<const uint8_t*>(tp_.d_recv) + own_slot_off;
                        if (can_defer_mlp_rs) {
                            prev_mlp_rs_peer = peer_src;
                        } else {
                            l0_.launch(k_tp_rs_dequant_sum2_i8_, gx, 1u, 1u, 256u, 1u, 1u,
                                       row_ptr(d_mlp_out_, own.begin, H), peer_src, tp_.d_epoch, tp_.h_err, rank, n_elems, 0);
                        }
                    } else {
                        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                                   row_ptr(d_mlp_out_, own.begin, H), tp_.d_peer_bufs, tp_.d_epoch,
                                   slot, rank, size, n_elems, tp_.slot_stride);
                    }
                } else {
                    run_fused_prep(0, M);
                    dpp.prep_done = true;
                    dpp.row_prep_done = true;
                    exl3_dp_launch_part(l0_, exl3_dp_, exl3_dp_scratch_, fused_exl3_down_path, dpp);
                    if (sp) enqueue_reduce_scatter(d_mlp_out_, M);
                    else    enqueue_allreduce(d_mlp_out_, M);
                }
            });
        } else {
            if (!xefitq_silu_done) {
                if (fuse_mlp_act) {
                    l0_.launch(k_silu_mul_fwht_, (uint32_t)M, 1, 1, 512, 1, 1,
                               d_mlp_gu_, lw.mlp_down.signs, d_xi8_, d_sx_, I);
                } else {
                    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                               d_mlp_gu_, d_mlp_act_, I);
                }
            }
            project("mlp_down", lw.mlp_down, [&] {
                launch_row_proj_and_comm(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, fuse_mlp_act, sp,
                                         can_defer_mlp_rs ? &prev_mlp_rs_peer : nullptr);
            });
        }
    }

    auto gather_hidden_to_rank0_for_mtp = [&]() {
        if (!sp || !tp_.gather_hidden_for_mtp || shard_.size != 2) return;
        const auto r1 = q3_rows(M, {1, 2});
        const size_t bytes = (size_t)r1.count * (size_t)H * 2u;
        if (bytes == 0) return;
        if (tp_.p2p) {
            if (shard_.rank == 1) {
                l0_.d2d(row_ptr(tp_.peer_hidden, r1.begin, H), row_ptr(d_hidden_, r1.begin, H), bytes);
            }
            l0_.launch(k_tp_barrier_, 1, 1, 1, 1, 1, 1, tp_.d_peer_flags, tp_.d_epoch, tp_.h_err, shard_.rank, shard_.size);
        } else {
            if (shard_.rank == 1) {
                l0_.d2h(row_ptr(tp_.h_ag, r1.begin, H), row_ptr(d_hidden_, r1.begin, H), bytes);
            }
            l0_.launch(k_barrier_host_, 1, 1, 1, 1, 1, 1, tp_.h_flags, tp_.d_epoch, tp_.h_err, shard_.rank, shard_.size);
            if (shard_.rank == 0) {
                l0_.h2d(row_ptr(d_hidden_, r1.begin, H), row_ptr(tp_.h_ag, r1.begin, H), bytes);
            }
        }
    };

    if (!compute_lm_head) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)own.count, 1, 256, 1, 1,
                   own_hidden, row_ptr(d_mlp_out_, own.begin, H), H);
        gather_hidden_to_rank0_for_mtp();
        return;
    }

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hid = (M <= max_decode_batch_)
                   ? d_hidden_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    void* lm_mlp = (M <= max_decode_batch_)
                   ? d_mlp_out_
                   : static_cast<void*>(static_cast<uint16_t*>(d_mlp_out_) + (size_t)(M - 1) * H);
    if (!sp || own.begin + own.count == M)
        l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    if (M > max_decode_batch_ && (cfg_.has_mtp || tp_.gather_hidden_for_mtp) && M > 1) {
        if (!sp) {
            l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)(M - 1), 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, H);
        } else {
            // Rank 1 already updated row M-1 in place inside k_add_rmsnorm_1pw_; add remaining own rows on both ranks.
            const int rem = (own.begin + own.count == M) ? (own.count - 1) : own.count;
            if (rem > 0) {
                l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)rem, 1, 256, 1, 1,
                           own_hidden, row_ptr(d_mlp_out_, own.begin, H), H);
            }
        }
    }
    if (sp) enqueue_gather(1); // floor partition: last rank owns the single final row.
    gather_hidden_to_rank0_for_mtp();
    l0_.ts_project(M, -1, "lm_head", [&] {
        if (lm_head_exl3_.is_exl3()) return exl3_parts_bytes(lm_head_exl3_.exl3_parts);
        return size_t(vocab_.count) * (lm_scales_ ? H + 4 : H * 2);
    }, [&] { project_head(d_norm_, d_logits_, lm_M); });
    if (shard_.size > 1) {
        enqueue_top64(d_logits_, lm_M);
    } else {
        if (!lm_scales_)
            l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
                       d_logits_, d_wg_max_val_, d_wg_max_idx_, vocab_.count, num_lm_wg_);
        l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
        if (out_mode > 0) {
            if (lm_M != 1) throw std::logic_error("Qwen3 fused top-k/mass graph requires lm_M == 1");
            constexpr int num_wg = 128;
            constexpr int K = GpuTop64Mass::K;
            l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
            l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                       num_wg * K, K, cfg_.vocab_size);
            if (out_mode >= 2) {
                l0_.launch(k_mass_s1_, (uint32_t)GpuTop64Mass::kMassWorkGroups, 1, 1, 256, 1, 1,
                           d_logits_, d_topk_val_, d_mass_part_, cfg_.vocab_size, mass_temp);
                l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1,
                           d_mass_part_, d_mass_, GpuTop64Mass::kMassWorkGroups);
            }
        }
    }
}

void Qwen3HybridEngine::project_head(void* hidden, void* logits, int rows) {
    if (lm_head_exl3_.is_exl3()) {
        launch_exl3_lm_head_logits(hidden, logits, rows);
        return;
    }
    const uint32_t gx = (vocab_.count + 127) / 128;
    if (lm_scales_) {
        // qwen4_i8_lm_head_row_w8a16 holds up to 8 rows in float8 accumulators; slice M > 8 cleanly.
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int mr = std::min(8, rows - r0);
            void* h_ptr  = static_cast<uint16_t*>(hidden) + (size_t)r0 * local_.H;
            void* l_ptr  = static_cast<float*>(logits) + (size_t)r0 * vocab_.count;
            void* mv_ptr = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * gx;
            void* mi_ptr = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * gx;
            l0_.launch(k_lm_head_i8_, gx, 1, 1, 128, 1, 1, h_ptr, lm_head_, lm_scales_, l_ptr,
                       mv_ptr, mi_ptr, mr, vocab_.count, local_.H);
        }
    } else {
        const uint32_t gy = (uint32_t)((rows + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx, gy, 1, 64, 1, 1, hidden, lm_head_, logits, rows, vocab_.count, local_.H, 0.0f);
    }
}

void Qwen3HybridEngine::enqueue_top64(void* logits, int rows) {
    const int chunks = (vocab_.count + 2047) / 2048;
    l0_.launch(k_top64_s1_, (chunks + 3) / 4, rows, 1, 64, 1, 1,
               logits, d_topk_part_val_, d_topk_part_idx_, vocab_.count, chunks);
    l0_.launch(k_top64_s2_, 1, rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, chunks, 64);
    l0_.d2h(h_top64_val_, d_topk_val_, (size_t)rows * 64 * sizeof(float));
    l0_.d2h(h_top64_idx_, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
}

// Records upload -> forward -> next-token readback. Single GPU writes up to max_decode_batch_ tokens in h_graph_out_;
// TP ranks write rank-local top-64 into h_top64_val_ / h_top64_idx_.
ze_command_list_handle_t Qwen3HybridEngine::record_step(int M, int bucket, bool compute_lm_head, bool is_verify,
                                                        const int* h_tok, const int* h_pos) {
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_tok, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_pos, (size_t)M * sizeof(int));
    // Split-attention work grows with the position: one recorded graph per bucket.
    enqueue_step_body(M, q3_bucket_splits(kv_quant_, bucket), compute_lm_head, is_verify);
    if (compute_lm_head && shard_.size == 1) {
        const int lm_M = (M <= max_decode_batch_) ? M : 1;
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)lm_M * sizeof(int));
    }
    l0_.end_record(cl);
    return cl;
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_step(int M, int bucket, bool is_verify) {
    invalidate_step_graphs();
    auto& cl = graph_step_[is_verify][M][bucket];
    if (!cl) cl = record_step(M, bucket, true, is_verify, h_graph_tok_, h_graph_pos_);
    return cl;
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_m1_topk_graph(int bucket) {
    invalidate_step_graphs();
    auto& cl = graph_m1_topk_[bucket];
    if (cl != nullptr) return cl;
    auto list = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, q3_bucket_splits(kv_quant_, bucket), true, false, /*out_mode=*/1, 0.0f);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.end_record(list);
    cl = list;
    return cl;
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_m1_mass_graph(int bucket, float temperature) {
    invalidate_step_graphs();
    if (m1_mass_graph_temp_ != temperature) {
        for (auto& c : graph_m1_mass_) { l0_.destroy_recorded(c); c = nullptr; }
        m1_mass_graph_temp_ = temperature;
    }
    auto& cl = graph_m1_mass_[bucket];
    if (cl != nullptr) return cl;
    auto list = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
    enqueue_step_body(1, q3_bucket_splits(kv_quant_, bucket), true, false, /*out_mode=*/2, temperature);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.d2h(h_mass_, d_mass_, 2 * sizeof(float));
    l0_.end_record(list);
    cl = list;
    return cl;
}

void Qwen3HybridEngine::invalidate_m1_sample_cache() {
    if (m1_topk_ready_ && !m1_topk_consumed_) m1_sample_hint_ = 0;
    m1_topk_ready_ = false;
    m1_mass_ready_ = false;
    m1_topk_consumed_ = false;
}

void Qwen3HybridEngine::destroy_m1_sample_graphs() {
    if (!l0_.dma_fault_poisoned_) l0_.sync();
    for (auto& cl : graph_m1_topk_) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
    m1_mass_graph_temp_ = 0.0f;
}

void Qwen3HybridEngine::invalidate_step_graphs() {
    const int mode = int(use_dpas_m1_) + 2 * int(verify_w4a8_);
    if (mode == graph_mode_) return;
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    for (auto& verify : graph_step_)
        for (auto& row : verify)
            for (auto& cl : row) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& cl : graph_slot_ms_) { l0_.destroy_recorded(cl.second); cl.second = nullptr; }
    graph_slot_ms_.clear();
    for (auto& cl : graph_m1_topk_) { l0_.destroy_recorded(cl); cl = nullptr; }
    for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
    m1_mass_graph_temp_ = 0.0f;
    graph_mode_ = mode;
}

void Qwen3HybridEngine::set_gemm_numerics(bool verify_w4a8, bool dpas_m1) {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    for (Qwen3HybridEngine* e : ranks) {
        e->verify_w4a8_ = verify_w4a8;
        e->use_dpas_m1_ = dpas_m1;
        e->invalidate_step_graphs();
    }
}

std::string Qwen3HybridEngine::ts_tag(const std::string& step) const {
    if (shard_.size == 1) return step;
    return "TP" + std::to_string(shard_.size) + " r" + std::to_string(shard_.rank) + " " + step;
}

// Replays the accepted tokens' GDN state update from the verify step's saved projections.
void Qwen3HybridEngine::enqueue_commit(int n_commit) {
    const int Hv = local_.Hv;
    int commit_ring = 1, save_raw = 0, commit_state = 1, write_out = 0;
    int ab_stride_save = 2 * Hv;
    int z0 = 0;
    for (const auto& lw : layers_) {
        if (!lw.is_linear) continue;
        // The serial conv kernel owns the ring update: it is safe for any number of accepted tokens.
        l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                   lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                   d_positions_, n_commit, c_qkv_, c_qkv_, z0, z0, commit_ring, save_raw);
        enqueue_gdn_step(lw, lw.ab_save, ab_stride_save, n_commit, commit_state, write_out);
    }
}

void Qwen3HybridEngine::drain_deferred() {
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    for (Qwen3HybridEngine* e : ranks) {
        if (e->commit_seq_ != 0) {
            e->l0_.wait_submission(e->commit_seq_);
            e->commit_seq_ = 0;
        }
    }
}

void Qwen3HybridEngine::commit_gdn_state(int pos0, int n_commit, bool defer) {
    if (n_commit <= 0 || n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_gdn_state n_commit out of range");
    }
    drain_deferred();
    // The GDN state is per rank (no all-reduce), so every rank commits its own heads, all at once.
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());
    if (use_graph_replay_ && !l0_.ts_enabled_) {
        for (Qwen3HybridEngine* e : ranks) {
            if (e->imm_dirty_) { e->l0_.sync(); e->imm_dirty_ = false; }
            if (e->graph_commit_[n_commit] == nullptr) {
                auto cl = e->l0_.begin_record();
                e->l0_.h2d(e->d_positions_, e->h_graph_pos_, sizeof(int));
                e->enqueue_commit(n_commit);
                e->l0_.end_record(cl);
                e->graph_commit_[n_commit] = cl;
            }
            e->h_graph_pos_[0] = pos0;
            e->l0_.submit_recorded(e->graph_commit_[n_commit]);
            if (defer) e->commit_seq_ = e->l0_.defer_last_submission();
        }
        if (!defer) {
            for (Qwen3HybridEngine* e : ranks) e->l0_.sync_queue();
        }
        return;
    }
    for (Qwen3HybridEngine* e : ranks) {
        int rslot = (e->host_ring_idx_++ & 255) * e->max_batch_;
        if (e->host_ring_idx_ % 256 == 0) e->l0_.sync();
        int* hp = e->h_positions_ + rslot;
        hp[0] = pos0;
        if (e->l0_.ts_enabled_) { e->l0_.sync(); e->l0_.ts_begin(); }
        const auto t0 = std::chrono::steady_clock::now();
        e->l0_.h2d(e->d_positions_, hp, sizeof(int));
        e->enqueue_commit(n_commit);
        e->l0_.sync();
        e->imm_dirty_ = false;
        if (e->l0_.ts_enabled_) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            e->l0_.ts_dump(e->ts_tag("commit n=" + std::to_string(n_commit)).c_str(), wall_ms);
        }
    }
}

void Qwen3HybridEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                      int* out_next_tokens, bool compute_lm_head,
                                      float* dump_last_logits, bool is_verify) {
    drain_deferred();
    eval_prefill_rows_ = 0;
    mtp_full_logits_ready_ = false;
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("Qwen3HybridEngine::forward_batch M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    if (is_verify && M > max_decode_batch_) {
        throw std::runtime_error("Qwen3HybridEngine verify requires M <= " + std::to_string(max_decode_batch_));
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
    if (!peers_.empty()) {
        forward_batch_tp(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, is_verify);
        return;
    }

    invalidate_m1_sample_cache();
    last_slots_rows_ = 0;
    last_slots_serial_ = false;
    slots_topk_ready_ = false;
    const int bucket = q3_split_bucket(positions[M - 1]);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_ &&
                        active_slot_ == 0 && !slot_prefill_call_;
    const bool replay_m1 = replay && M == 1 && !is_verify;
    const bool replay_verify = replay && is_verify && M <= max_decode_batch_;
    if (replay_m1 && dump_last_logits == nullptr && shard_.size == 1 && peers_.empty() &&
        cfg_.vocab_size <= 128 * 256 * 12) {
        int mode = 0;
        if (m1_sample_hint_ == 2 && m1_mass_hint_temp_ > 0.0f) mode = 2;
        else if (m1_sample_hint_ == 1) mode = 1;
        if (mode == 2) {
            h_graph_tok_[0] = tok_ids[0];
            h_graph_pos_[0] = positions[0];
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_m1_mass_graph(bucket, m1_mass_hint_temp_));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_mass_ready_ = true;
            m1_mass_ready_temp_ = m1_mass_hint_temp_;
            m1_topk_consumed_ = false;
            return;
        }
        if (mode == 1) {
            h_graph_tok_[0] = tok_ids[0];
            h_graph_pos_[0] = positions[0];
            if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
            l0_.execute_recorded(get_or_record_m1_topk_graph(bucket));
            if (out_next_tokens) out_next_tokens[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_topk_consumed_ = false;
            return;
        }
    }
    if (replay_m1 || replay_verify) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t cl = get_or_record_step(M, bucket, is_verify);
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

    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }

    // XE_SERVE_TS_PROFILE=1: per-kernel device timestamps for this step (graph replay is off).
    if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }
    const auto t_step0 = std::chrono::steady_clock::now();
    auto ts_report = [&]() {
        if (!l0_.ts_enabled_) return;
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, (int)is_verify);
        l0_.ts_dump(tag, wall_ms);
    };

    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    int lm_M = (M <= max_decode_batch_) ? M : 1;

    imm_dirty_ = true;
    enqueue_step_body(M, q3_bucket_splits(kv_quant_, bucket), compute_lm_head, is_verify);

    if (!compute_lm_head) {
        if (!is_verify) eval_prefill_rows_ = M;
        if (l0_.ts_enabled_) { l0_.sync(); imm_dirty_ = false; ts_report(); }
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
    ts_report();
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

void Qwen3HybridEngine::launch_slot_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    if (M <= max_decode_batch_) {
        launch_dense_linear(lin, x, out, M);
        return;
    }
    const int step = std::max(1, max_decode_batch_);
    for (int off = 0; off < M; off += step) {
        const int cnt = std::min(step, M - off);
        launch_dense_linear(lin, row_ptr(x, off, lin.K), row_ptr(out, off, lin.N), cnt);
    }
}

void Qwen3HybridEngine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                                     int* out_next_tokens, bool compute_lm_head, float* dump_last_logits) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Qwen3HybridEngine::prefill_slot slot out of range");
    }
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("Qwen3HybridEngine::prefill_slot M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Qwen3HybridEngine::prefill_slot token ID out of range");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Qwen3HybridEngine::prefill_slot position out of range");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Qwen3HybridEngine::prefill_slot positions must be contiguous and increasing");
        }
    }
    if (peers_.size() != 0 || shard_.size != 1) {
        throw std::runtime_error("Fail-closed: Qwen3HybridEngine::prefill_slot requires a single-GPU engine");
    }

    struct Saved {
        void *S_state, *conv_ring, *k_cache, *v_cache, *k_scale, *v_scale;
    };
    std::vector<Saved> saved;
    if (slot != 0) {
        saved.reserve(layers_.size());
        for (auto& lw : layers_) {
            saved.push_back({lw.S_state, lw.conv_ring, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale});
            if (lw.is_linear) {
                if (!lw.slot_S_state.empty()) lw.S_state = lw.slot_S_state[(size_t)slot];
                if (!lw.slot_conv_ring.empty()) lw.conv_ring = lw.slot_conv_ring[(size_t)slot];
            } else {
                if (!lw.slot_k_cache.empty()) lw.k_cache = lw.slot_k_cache[(size_t)slot];
                if (!lw.slot_v_cache.empty()) lw.v_cache = lw.slot_v_cache[(size_t)slot];
                if (!lw.slot_k_scale.empty()) lw.k_scale = lw.slot_k_scale[(size_t)slot];
                if (!lw.slot_v_scale.empty()) lw.v_scale = lw.slot_v_scale[(size_t)slot];
            }
        }
    }
    auto restore = [&]() {
        if (slot == 0) return;
        for (size_t l = 0; l < layers_.size(); ++l) {
            layers_[l].S_state = saved[l].S_state;
            layers_[l].conv_ring = saved[l].conv_ring;
            layers_[l].k_cache = saved[l].k_cache;
            layers_[l].v_cache = saved[l].v_cache;
            layers_[l].k_scale = saved[l].k_scale;
            layers_[l].v_scale = saved[l].v_scale;
        }
    };

    const bool want_head = compute_lm_head || out_next_tokens != nullptr || dump_last_logits != nullptr;
    std::vector<int> tmp_out;
    if (want_head) tmp_out.resize((size_t)M);
    active_slot_ = slot;
    slot_prefill_call_ = true;
    try {
        forward_batch(tok_ids, positions, M, want_head ? tmp_out.data() : nullptr, want_head,
                      dump_last_logits, false);
    } catch (...) {
        restore();
        active_slot_ = 0;
        slot_prefill_call_ = false;
        throw;
    }
    restore();
    active_slot_ = 0;
    slot_prefill_call_ = false;
    if (out_next_tokens && want_head) out_next_tokens[0] = tmp_out[(size_t)M - 1];
}

void Qwen3HybridEngine::enqueue_slots_body(int M, const int* slot_ids, int bucket) {
    const int H = local_.H, Hq = local_.Hq, Hkv = local_.Hkv, D = local_.D, I = local_.I;
    const int Hk = local_.Hk, Hv = local_.Hv, hv_d = local_.hv_d();
    const int gqa = Hq / Hkv;
    const int L = cfg_.num_layers;
    const int S = num_slots_;
    const float eps = cfg_.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const bool kv_int8 = (kv_quant_ == Q3KvQuant::Int8);
    const int num_splits = q3_bucket_splits(kv_quant_, bucket);

    uint64_t sid[4] = {0u, 0u, 0u, 0u};
    for (int m = 0; m < M; ++m) sid[m >> 3] |= (uint64_t)(slot_ids[m] & 0xFF) << ((m & 7) * 8);
    l0_.launch(k_ms_build_, (uint32_t)((10 * L * 32 + 255) / 256), 1u, 1u, 256, 1, 1,
               d_ms_reg_, d_ms_tbl_, M, L, S, sid[0], sid[1], sid[2], sid[3]);
    auto col = [&](int c, int lay) -> void* {
        return static_cast<uint8_t*>(d_ms_tbl_) + ((size_t)c * (size_t)L + (size_t)lay) * 32ULL * sizeof(uint64_t);
    };

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, 1.0f);

    for (int l = 0; l < L; ++l) {
        Q3LayerWeights& lw = layers_[(size_t)l];
        q3_slot_input_norm(*this, l, M, H, lw.input_layernorm, eps);

        if (lw.is_linear) {
            int qkvz_stride = c_qkv_ + hv_d;
            void* ab_ptr = nullptr;
            int ab_stride = 2 * Hv;
            if (lw.ab_fused) {
                qkvz_stride = c_qkv_ + hv_d + 2 * Hv;
                launch_slot_linear(lw.in_proj_qkvz, d_norm_, d_qkvz_, M);
                ab_ptr = static_cast<uint16_t*>(d_qkvz_) + c_qkv_ + hv_d;
                ab_stride = qkvz_stride;
            } else {
                launch_slot_linear(lw.in_proj_qkvz, d_norm_, d_qkvz_, M);
                launch_slot_linear(lw.in_proj_ab, d_norm_, d_ab_, M);
                ab_ptr = d_ab_;
            }
            l0_.launch(k_ms_gdn_core_, (uint32_t)Hv, 1u, (uint32_t)M, 512, 1, 1,
                       d_qkvz_, ab_ptr, lw.A_log, lw.dt_bias, lw.conv1d_w,
                       col(6, l), col(7, l), d_positions_, d_gdn_o_,
                       Hk, Hv, qkvz_stride, ab_stride, 1);
            l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)M, 1, 16, 1, 1,
                       d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, c_qkv_, qkvz_stride, Hv, eps);
            launch_slot_linear(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M);
        } else {
            launch_slot_linear(lw.qkv_gate_proj, d_norm_, d_qkv_gate_, M);
            if (kv_int8) {
                l0_.launch(k_ms_qkv_rope_i8_, (uint32_t)(Hq + Hkv), 1u, (uint32_t)M, 128, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           col(0, l), col(1, l), col(2, l), col(3, l), d_q_, d_gate_, Hq, Hkv, eps);
                l0_.launch(k_ms_attn_s1_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, col(0, l), col(1, l), col(2, l), col(3, l), d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, Hkv, D, num_splits, attn_scale);
            } else {
                l0_.launch(k_ms_qkv_rope_, (uint32_t)(Hq + Hkv), 1u, (uint32_t)M, 16, 1, 1,
                           d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                           col(0, l), col(1, l), d_q_, d_gate_, Hq, Hkv, eps);
                l0_.launch(k_ms_attn_s1_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, col(0, l), col(1, l), d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, Hkv, D, num_splits, attn_scale);
            }
            if (num_splits > 1) {
                l0_.launch(k_ms_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
            }
            l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                       d_attn_out_, d_gate_, Hq * D);
            launch_slot_linear(lw.attn_o_proj, d_attn_out_, d_o_out_, M);
        }

        l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, eps);
        launch_slot_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M);
        l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, I);
        launch_slot_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M);
    }

    l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_hidden_, d_mlp_out_, final_norm_, d_norm_, H, eps);
    project_head(d_norm_, d_logits_, M);
    if (!lm_scales_) {
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)M, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, vocab_.count, num_lm_wg_);
    }
    l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    constexpr int topk_wg = 128;
    constexpr int topk_k = GpuTop64Mass::K;
    l0_.launch(k_topk_s1_, (uint32_t)topk_wg, (uint32_t)M, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, topk_k, topk_wg);
    l0_.launch(k_topk_s2_, 1, (uint32_t)M, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               topk_wg * topk_k, topk_k, cfg_.vocab_size);
}

void Qwen3HybridEngine::decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                                     const int* positions, int* out_next_tokens, float* dump_out_logits) {
    if (peers_.size() != 0 || shard_.size != 1) {
        throw std::runtime_error("Fail-closed: Qwen3HybridEngine::decode_slots requires a single-GPU engine");
    }
    if (num_active < 1 || num_active > num_slots_ || num_active > 32) {
        throw std::runtime_error("Qwen3HybridEngine::decode_slots num_active out of range");
    }
    int max_pos = 0;
    uint32_t seen = 0;
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) {
            throw std::runtime_error("Qwen3HybridEngine::decode_slots invalid slot_id");
        }
        if (seen & (1u << slot_ids[i])) {
            throw std::runtime_error("Qwen3HybridEngine::decode_slots duplicate slot_id");
        }
        seen |= 1u << slot_ids[i];
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Qwen3HybridEngine::decode_slots token ID out of range");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Qwen3HybridEngine::decode_slots position out of range");
        }
        if (positions[i] > max_pos) max_pos = positions[i];
    }

    if (num_active == 1 && slot_ids[0] == 0) {
        // Exact serial single-slot path (also keeps the M = 1 sampler graph hints and fused top-k/mass active).
        int tok = 0;
        forward_batch(tok_ids, positions, 1, &tok, true, dump_out_logits, false);
        last_slots_rows_ = 1;
        last_slots_serial_ = true;
        slots_topk_ready_ = false;
        if (out_next_tokens) out_next_tokens[0] = tok;
        return;
    }

    invalidate_m1_sample_cache();
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    for (int i = 0; i < num_active; ++i) {
        h_graph_tok_[i] = tok_ids[i];
        h_graph_pos_[i] = positions[i];
    }
    const int bucket = q3_split_bucket(max_pos);
    std::string key;
    key.reserve((size_t)num_active + 2);
    key.push_back((char)(unsigned char)num_active);
    key.push_back((char)(unsigned char)bucket);
    for (int i = 0; i < num_active; ++i) key.push_back((char)(unsigned char)slot_ids[i]);

    ze_command_list_handle_t cl = nullptr;
    if (use_graph_replay_ && !l0_.ts_enabled_) {
        auto it = graph_slot_ms_.find(key);
        if (it != graph_slot_ms_.end()) {
            cl = it->second;
        } else if (graph_slot_ms_.size() < 256) {
            auto list = l0_.begin_record();
            l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)num_active * sizeof(int));
            l0_.h2d(d_positions_, h_graph_pos_, (size_t)num_active * sizeof(int));
            enqueue_slots_body(num_active, slot_ids, bucket);
            l0_.d2h(h_graph_out_, d_out_tok_, (size_t)num_active * sizeof(int));
            l0_.d2h(h_topk_val_, d_topk_val_, (size_t)num_active * 64u * sizeof(float));
            l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)num_active * 64u * sizeof(int));
            l0_.end_record(list);
            graph_slot_ms_.emplace(key, list);
            cl = list;
        }
    }
    if (cl != nullptr) {
        l0_.execute_recorded(cl);
    } else {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)num_active * sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)num_active * sizeof(int));
        enqueue_slots_body(num_active, slot_ids, bucket);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)num_active * sizeof(int));
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)num_active * 64u * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)num_active * 64u * sizeof(int));
        l0_.sync();
        imm_dirty_ = false;
    }
    last_slots_rows_ = num_active;
    last_slots_serial_ = false;
    slots_topk_ready_ = true;
    if (out_next_tokens) {
        for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_graph_out_[i];
    }
    if (dump_out_logits != nullptr) {
        l0_.d2h(dump_out_logits, d_logits_, (size_t)num_active * (size_t)cfg_.vocab_size * sizeof(float));
        l0_.sync();
        imm_dirty_ = false;
    }
}

// Every rank's command list is recorded before any is submitted: the all-reduce kernels spin on their peers, so no
// rank may start while the host is still building another rank's work.
void Qwen3HybridEngine::forward_batch_tp(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                         bool compute_lm_head, float* dump_last_logits, bool is_verify) {
    mtp_full_logits_ready_ = false;
    std::vector<Qwen3HybridEngine*> ranks{this};
    ranks.insert(ranks.end(), peers_.begin(), peers_.end());

    const int bucket = q3_split_bucket(positions[M - 1]);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_;
    const bool replay_m1 = replay && M == 1 && !is_verify;
    const bool replay_verify = replay && is_verify && M <= max_decode_batch_;
    const bool one_shot = !(replay_m1 || replay_verify);

    std::vector<ze_command_list_handle_t> lists(ranks.size(), nullptr);
    const auto t_step0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < ranks.size(); ++r) {
        Qwen3HybridEngine& e = *ranks[r];
        if (e.l0_.dma_fault_poisoned_) throw std::runtime_error("Qwen3 TP device submission failed; restart the server");
        // Sequence-parallel prefill leaves each rank with its own rows; MTP prefill receives rank 1's rows via
        // gather_hidden_to_rank0_for_mtp() at layer end so target-model prefill stays identical with or without MTP.
        // DFlash taps read intermediate layers on every row, so keep all-reduce when aux_tap_layers_ is non-empty.
        e.tp_.active_sp = tp_.sp && M > max_decode_batch_ && aux_tap_layers_.empty();
        e.tp_.copies.clear();
        e.verify_w4a8_ = verify_w4a8_;
        e.use_dpas_m1_ = use_dpas_m1_;
        if (e.imm_dirty_) { e.l0_.sync(); e.imm_dirty_ = false; }
        int* ht = e.h_graph_tok_;
        int* hp = e.h_graph_pos_;
        if (one_shot) {
            const int rslot = (e.host_ring_idx_++ & 255) * e.max_batch_;
            ht = e.h_tok_ids_ + rslot;
            hp = e.h_positions_ + rslot;
        }
        for (int i = 0; i < M; ++i) {
            ht[i] = tok_ids[i];
            hp[i] = positions[i];
        }
        if (one_shot) {
            e.l0_.ts_begin(); // every rank has its own event pool; no-op without XE_SERVE_TS_PROFILE=1
            lists[r] = e.record_step(M, bucket, compute_lm_head, is_verify, ht, hp);
        } else {
            lists[r] = e.get_or_record_step(M, bucket, is_verify);
        }
    }
    const size_t copies = tp_.copies.size();
    for (auto* e : ranks) {
        if (e->tp_.copies.size() != copies) throw std::logic_error("Qwen3 TP gather schedule mismatch");
        for (size_t i = 0; i < 2 * copies; ++i) e->l0_.event_host_reset(e->l0_.copy_event(i));
    }
    try {
        for (size_t r = 0; r < ranks.size(); ++r) ranks[r]->l0_.submit_recorded(lists[r]);
        // Interleave the two BCS streams, so queue backpressure on one GPU
        // cannot prevent its peer from receiving the matching copy command.
        for (size_t i = 0; i < copies; ++i) {
            for (auto* e : ranks) {
                auto& rt = e->l0_;
                const auto& c = e->tp_.copies[i];
                auto ready = rt.copy_event(2 * i);
                ze_check(zeCommandListAppendMemoryCopy(rt.copy_cl_, c.dst, c.src, c.bytes,
                                                       rt.copy_event(2 * i + 1), 1, &ready),
                         "Qwen3 BCS all-gather");
            }
        }
        for (auto* e : ranks) e->l0_.sync_queue();
    } catch (...) {
        // A CCS list may wait on a BCS command that failed to submit. Never
        // drain such a list indefinitely or free memory still visible to DMA.
        for (auto* e : ranks) e->l0_.dma_fault_poisoned_ = true;
        throw;
    }
    if (one_shot) {
        if (l0_.ts_enabled_) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, (int)is_verify);
            // All ranks ran at once: a rank's all-reduce time includes waiting for the slower one.
            for (Qwen3HybridEngine* e : ranks) e->l0_.ts_dump(e->ts_tag(tag).c_str(), wall_ms);
        }
        for (size_t r = 0; r < ranks.size(); ++r) ranks[r]->l0_.destroy_recorded(lists[r]);
    }
    // Sticky: once a rank gave up on its peer the collectives are out of step for good.
    for (Qwen3HybridEngine* e : ranks) {
        if (e->tp_.h_err[0] != 0) {
            if (e->tp_.h_err[0] == 2) {
                throw std::runtime_error("Fail-closed: Qwen3 TP INT8 collective observed non-finite input");
            }
            throw std::runtime_error("Qwen3 TP all-reduce timed out waiting for a peer GPU; restart the server");
        }
    }

    if (!compute_lm_head) return;
    const int rows = M <= max_decode_batch_ ? M : 1;
    merge_candidates(rows, merged_val_, merged_idx_, out_next_tokens ? out_next_tokens + M - rows : nullptr);
    if (dump_last_logits) read_logits_rows(dump_last_logits, rows - 1, 1);
}

bool Qwen3HybridEngine::ensure_lm_head_i8() {
    if (lm_head_i8_w_ != nullptr) return true;
    if (shard_.rank != 0 || lm_head_ == nullptr || is_exl3_ || xefitq_) return false;
    if (const char* env = std::getenv("XE_BF16_LMH")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) return false;
    }
    const int H = cfg_.hidden_size;
    if ((H % 128) != 0) return false;
    const size_t v_pad = ((size_t)cfg_.vocab_size + 15u) & ~size_t(15);
    const size_t need_bytes = v_pad * (size_t)H + v_pad * sizeof(float);
    if (l0_.total_vram_bytes_ != 0 &&
        l0_.alloc_device_bytes_ + need_bytes + (256ULL << 20) > l0_.total_vram_bytes_) {
        std::fprintf(stderr, "[qwen3_hybrid] Skipping INT8 lm_head cache (tight VRAM: %.2f GiB / %.2f GiB)\n",
                     l0_.alloc_device_bytes_ / 1073741824.0, l0_.total_vram_bytes_ / 1073741824.0);
        return false;
    }
    drain_deferred();
    const uint16_t* src_rows = nullptr;
    std::vector<uint16_t> tmp;
    if (cfg_.tie_word_embeddings && !h_embed_tokens_.empty() && v_pad == (size_t)cfg_.vocab_size) {
        src_rows = h_embed_tokens_.data();
    } else if (vocab_.count < cfg_.vocab_size || lm_scales_ != nullptr) {
        // Vocab-sharded TP or W8A16 target head: read full BF16 rows from checkpoint safely.
        SafetensorsStore st;
        st.open_dir(model_dir_);
        const std::string hname = cfg_.tie_word_embeddings
            ? (st.has("model.language_model.embed_tokens.weight") ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight")
            : (st.has("lm_head.weight") ? "lm_head.weight" : "model.language_model.lm_head.weight");
        tmp = read_tv_bf16_2d(st, hname, cfg_.vocab_size, H);
        if (v_pad > (size_t)cfg_.vocab_size) tmp.resize(v_pad * (size_t)H, 0);
        st.close_all();
        src_rows = tmp.data();
    } else {
        tmp.assign(v_pad * (size_t)H, 0);
        l0_.d2h(tmp.data(), lm_head_, (size_t)cfg_.vocab_size * (size_t)H * sizeof(uint16_t));
        l0_.sync();
        src_rows = tmp.data();
    }
    Q3PackedLinear lin = upload_q3_i8_vnni(l0_, src_rows, (int)v_pad, H);
    lm_head_i8_w_ = lin.q_pack;
    lm_head_i8_sc_ = lin.d_row;
    return true;
}

void Qwen3HybridEngine::launch_mtp_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    // Only unrotated VNNI runs here; int8_had128 weights (an XeBit-quantized MTP layer) need the rotated path.
    if (q3_i8_kind(lin.bits, lin.had_block) != Q3I8Kind::Vnni) {
        launch_dense_linear(lin, x, out, M);
        return;
    }
    if ((lin.K % 128) != 0 || (lin.N % 16) != 0) {
        throw std::runtime_error("launch_mtp_linear INT8 requires K%128==0 and N%16==0");
    }
    l0_.launch(k_actq8_rows_, (uint32_t)M, 1, 1, 256, 1, 1, x, d_xi8_, d_sx_, lin.K);
    if (M <= 8) {
        if (lin.N >= 4096) {
            l0_.launch(k_df_i8_m8_nosplit_, (uint32_t)((lin.N + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        } else if (lin.N >= 1024) {
            l0_.launch(k_df_i8_m8_ks8_, (uint32_t)((lin.N + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        } else {
            l0_.launch(k_df_i8_m8_ks16_, (uint32_t)(lin.N / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        }
    } else {
        uint32_t lsz = (M >= 256) ? 512u : 256u;
        int m_tile = (int)(lsz >> 1);
        l0_.launch(k_i8_prefill_, (uint32_t)((lin.N + 255) / 256), (uint32_t)((M + m_tile - 1) / m_tile), 1,
                   lsz, 1, 1,
                   d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
    }
}

void Qwen3HybridEngine::enqueue_mtp_body(int M, int num_splits, bool from_target_h,
                                         bool compute_lm_head, bool /*compute_topk*/) {
    const int H = global_.H, Hq = global_.Hq, Hkv = global_.Hkv, D = global_.D, I = global_.I;
    const int gqa = Hq / Hkv;
    const float emb_scale = 1.0f;
    const float attn_scale = 1.0f / std::sqrt((float)D);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_mtp_embed_tmp_, H, emb_scale);

    void* h_src = from_target_h ? d_hidden_ : d_mtp_in_h_;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_embed_tmp_, d_mtp_pre_fc_norm_emb_, d_mtp_norm_pair_, H, cfg_.rms_norm_eps);
    void* norm_hid_slot = static_cast<uint16_t*>(d_mtp_norm_pair_) + (size_t)max_batch_ * H;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               h_src, d_mtp_pre_fc_norm_hid_, norm_hid_slot, H, cfg_.rms_norm_eps);
    const int n_taps = 2, r0 = 0, tap_rows = max_batch_;
    const uint32_t gx_cat = (uint32_t)(((2 * H / 8) + 63) / 64);
    l0_.launch(k_df_taps_gather_, gx_cat, (uint32_t)M, 1, 64, 1, 1,
               d_mtp_norm_pair_, d_mtp_concat_, H, n_taps, tap_rows, r0);
    launch_mtp_linear(mtp_fc_w_, d_mtp_concat_, d_mtp_in_h_, M);

    l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_in_h_, mtp_layer_.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
    launch_mtp_linear(mtp_layer_.qkv_gate_proj, d_norm_, d_qkv_gate_, M);
    l0_.launch(k_qkv_gate_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 16, 1, 1,
               d_qkv_gate_, d_positions_, d_inv_freq_, mtp_layer_.q_norm, mtp_layer_.k_norm,
               d_q_, d_gate_, mtp_layer_.k_cache, mtp_layer_.v_cache, Hq, Hkv, cfg_.rms_norm_eps);

    if (M > max_decode_batch_) {
        const int dense = 0;
        for (int head_base = 0; head_base < gqa; head_base += 8) {
            l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                       d_q_, mtp_layer_.k_cache, mtp_layer_.v_cache, d_dummy_, d_dummy_, d_dummy_,
                       d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale, dense, head_base);
        }
    } else {
        const bool slm_mtp = q3_is_slm_attn(l0_, k_attn_dec_);
        const int ns_mtp = (slm_mtp && Hkv <= 4 && num_splits > 1)
                               ? std::min(max_splits_, num_splits * 4)
                               : num_splits;
        const uint32_t lx_mtp = slm_mtp
                                    ? (uint32_t)(std::max(8, gqa) * 16)
                                    : (uint32_t)(gqa * 16);
        l0_.launch(k_attn_dec_, (uint32_t)ns_mtp, (uint32_t)Hkv, (uint32_t)M,
                   lx_mtp, 1, 1,
                   d_q_, mtp_layer_.k_cache, mtp_layer_.v_cache, d_positions_,
                   d_mid_o_, d_mid_ml_, d_attn_out_,
                   Hq, Hkv, D, ns_mtp, 0, 0, attn_scale);
        if (ns_mtp > 1) {
            l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns_mtp);
        }
    }
    l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_attn_out_, d_gate_, Hq * D);
    launch_mtp_linear(mtp_layer_.attn_o_proj, d_attn_out_, d_o_out_, M);

    l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_mtp_in_h_, d_o_out_, mtp_layer_.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);
    launch_mtp_linear(mtp_layer_.mlp_gate_up, d_norm_, d_mlp_gu_, M);
    l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
               d_mlp_gu_, d_mlp_act_, I);
    launch_mtp_linear(mtp_layer_.mlp_down, d_mlp_act_, d_mlp_out_, M);
    l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_mtp_in_h_, d_mlp_out_, H);
    if (M > 1) {
        void* last_h = static_cast<uint16_t*>(d_mtp_in_h_) + (size_t)(M - 1) * H;
        l0_.d2d(d_mtp_in_h_, last_h, (size_t)H * sizeof(uint16_t));
    }

    if (!compute_lm_head) return;

    l0_.launch(k_rmsnorm_1pw_, 1, 1, 1, 256, 1, 1,
               d_mtp_in_h_, d_mtp_norm_w_, d_norm_, H, cfg_.rms_norm_eps);
    if (lm_head_i8_w_ != nullptr && k_lm_head_i8_vnni_ != nullptr) {
        l0_.launch(k_actq8_rows_, 1, 1, 1, 256, 1, 1, d_norm_, d_xi8_, d_sx_, H);
        const int nwg_i8 = (cfg_.vocab_size + 127) / 128;
        l0_.launch(k_lm_head_i8_vnni_, (uint32_t)nwg_i8, 1, 1, 128, 1, 1,
                   d_xi8_, d_sx_, lm_head_i8_w_, lm_head_i8_sc_, d_logits_,
                   d_wg_max_val_, d_wg_max_idx_, 1, cfg_.vocab_size, H);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, nwg_i8);
    } else {
        project_head(d_norm_, d_logits_, 1);
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, vocab_.count, num_lm_wg_);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    }
}

ze_command_list_handle_t Qwen3HybridEngine::get_or_record_mtp_graph(int M, int bucket, bool from_target_h) {
    ze_command_list_handle_t& slot = from_target_h ? graph_mtp0_[M][bucket] : graph_mtp1_[bucket];
    if (slot != nullptr) return slot;
    ensure_lm_head_i8();
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_mtp_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_mtp_pos_, (size_t)M * sizeof(int));
    enqueue_mtp_body(M, q3_bucket_splits(Q3KvQuant::Bf16, bucket), from_target_h, /*compute_lm_head=*/true, /*compute_topk=*/false);
    l0_.d2h(h_mtp_out_, d_out_tok_, sizeof(int));
    l0_.end_record(cl);
    slot = cl;
    return slot;
}

void Qwen3HybridEngine::sync_mtp_sharded_head(int* out_next_token) {
    const size_t bytes = (size_t)local_.H * sizeof(uint16_t);
    if (!h_draft_input_)
        h_draft_input_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)max_decode_batch_ * local_.H * 2));
    l0_.d2h(h_draft_input_, d_norm_, bytes);
    l0_.sync();
    enqueue_top64(d_logits_, 1);
    for (auto* e : peers_) {
        if (!e->d_draft_input_) {
            e->d_draft_input_ = e->l0_.alloc_device((size_t)max_decode_batch_ * local_.H * 2);
        }
        e->l0_.h2d(e->d_draft_input_, h_draft_input_, bytes);
        e->project_head(e->d_draft_input_, e->d_logits_, 1);
        e->enqueue_top64(e->d_logits_, 1);
    }
    l0_.sync();
    for (auto* e : peers_) e->l0_.sync();
    imm_dirty_ = false;
    for (auto* e : peers_) e->imm_dirty_ = false;
    merge_candidates(1, merged_val_, merged_idx_, out_next_token);
}

void Qwen3HybridEngine::mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                                    int* out_next_token, bool compute_lm_head, bool compute_topk) {
    mtp_full_logits_ready_ = false;
    if (shard_.rank != 0 || !cfg_.has_mtp) {
        throw std::runtime_error("mtp_forward requires rank 0 with loaded MTP weights");
    }
    if (M < 1 || M > max_batch_ || (!from_target_h && M != 1)) {
        throw std::runtime_error("mtp_forward invalid M / from_target_h");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("mtp_forward token ID out of range");
        }
        int mp = positions[i] + cfg_.mtp_pos_shift;
        if (mp < 0 || mp >= max_seq_) {
            throw std::runtime_error("mtp_forward position out of range");
        }
    }

    const int bucket = q3_split_bucket(positions[M - 1] + cfg_.mtp_pos_shift);
    const bool replay = use_graph_replay_ && compute_lm_head && !l0_.ts_enabled_ && M <= max_decode_batch_;
    if (replay) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        if (commit_seq_ != 0 && commit_seq_ > l0_.synced_seq_) {
            // Drain only rank 0's commit before touching rank 0 graph state? Wait: h_mtp_tok_/h_mtp_pos_ are
            // separate from h_graph_pos_, and rank 0's in-order queue serializes commit_gdn_state before cl!
        }
        ze_command_list_handle_t cl = get_or_record_mtp_graph(M, bucket, from_target_h);
        for (int i = 0; i < M; ++i) {
            h_mtp_tok_[i] = tok_ids[i];
            h_mtp_pos_[i] = positions[i] + cfg_.mtp_pos_shift;
        }
        l0_.execute_recorded(cl);
        commit_seq_ = 0; // execute_recorded synced rank 0 queue past any rank-0 deferred commit
        if (lm_head_i8_w_ != nullptr && k_lm_head_i8_vnni_ != nullptr) {
            mtp_full_logits_ready_ = true;
            if (out_next_token) *out_next_token = h_mtp_out_[0];
        } else if (!peers_.empty()) {
            sync_mtp_sharded_head(out_next_token);
        } else if (out_next_token) {
            *out_next_token = h_mtp_out_[0];
        }
        return;
    }

    drain_deferred();
    if (compute_lm_head) ensure_lm_head_i8();
    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i] + cfg_.mtp_pos_shift;
    }
    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));
    imm_dirty_ = true;
    enqueue_mtp_body(M, q3_bucket_splits(Q3KvQuant::Bf16, bucket), from_target_h, compute_lm_head, compute_topk);
    if (!compute_lm_head) {
        if (l0_.ts_enabled_) { l0_.sync(); imm_dirty_ = false; }
        return;
    }
    l0_.d2h(h_out_tok_, d_out_tok_, sizeof(int));
    l0_.sync();
    imm_dirty_ = false;
    if (lm_head_i8_w_ != nullptr && k_lm_head_i8_vnni_ != nullptr) {
        mtp_full_logits_ready_ = true;
        if (out_next_token) *out_next_token = h_out_tok_[0];
    } else if (!peers_.empty()) {
        sync_mtp_sharded_head(out_next_token);
    } else if (out_next_token) {
        *out_next_token = h_out_tok_[0];
    }
}

void Qwen3HybridEngine::enable_aux_taps(const std::vector<int>& layer_ids) {
    if (shard_.rank != 0) {
        throw std::runtime_error("enable_aux_taps may only be called on rank 0");
    }
    for (int id : layer_ids) {
        if (id < 0 || id >= cfg_.num_layers - 1) {
            throw std::runtime_error("Aux tap layer_id out of supported range [0 .. num_layers-2]: " + std::to_string(id));
        }
    }
    if (aux_tap_layers_ == layer_ids) return;
    graph_mode_ = -1;
    invalidate_step_graphs();
    if (layer_ids.size() != aux_tap_layers_.size()) {
        void* replacement = layer_ids.empty() ? nullptr
            : l0_.alloc_device((size_t)max_batch_ * layer_ids.size() * local_.H * 2);
        l0_.free_device(d_aux_taps_, (size_t)max_batch_ * aux_tap_layers_.size() * local_.H * 2);
        d_aux_taps_ = replacement;
    }
    aux_tap_layers_ = layer_ids;
    graph_mode_ = -1;
    invalidate_step_graphs();
}

void Qwen3HybridEngine::merge_candidates(int rows, float* vals, int* ids, int* next) {
    std::vector<Topk64Shard> shards{{h_top64_val_, h_top64_idx_, vocab_.begin}};
    for (auto* e : peers_) shards.push_back({e->h_top64_val_, e->h_top64_idx_, e->vocab_.begin});
    merge_topk64(shards, rows, vals, ids, next);
}

void Qwen3HybridEngine::read_logits_rows(float* dst, int start, int rows) {
    auto start_copy = [&](Qwen3HybridEngine& e) {
        const size_t n = (size_t)rows * e.vocab_.count;
        if (!e.h_logits_stage_)
            e.h_logits_stage_ = static_cast<float*>(e.l0_.alloc_host_cached((size_t)e.max_decode_batch_ * e.vocab_.count * sizeof(float)));
        e.l0_.d2h(e.h_logits_stage_, static_cast<float*>(e.d_logits_) + (size_t)start * e.vocab_.count,
                  n * sizeof(float));
    };
    auto finish_copy = [&](Qwen3HybridEngine& e) {
        e.l0_.sync();
        for (int m = 0; m < rows; ++m)
            std::copy_n(e.h_logits_stage_ + (size_t)m * e.vocab_.count, e.vocab_.count,
                        dst + (size_t)m * cfg_.vocab_size + e.vocab_.begin);
    };
    start_copy(*this);
    for (auto* e : peers_) start_copy(*e);
    finish_copy(*this);
    for (auto* e : peers_) finish_copy(*e);
}

void Qwen3HybridEngine::read_all_logits(float* dst, int rows) {
    if (rows < 1 || rows > max_logits_rows_) throw std::runtime_error("Qwen3: invalid logits row count");
    if (mtp_full_logits_ready_) {
        if (rows != 1) throw std::runtime_error("Qwen3: MTP full-vocab logits buffer holds 1 row");
        l0_.d2h(dst, d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
        l0_.sync();
        imm_dirty_ = false;
        return;
    }
    if (peers_.empty()) {
        l0_.d2h(dst, d_logits_, (size_t)rows * vocab_.count * sizeof(float));
        l0_.sync();
        return;
    }
    read_logits_rows(dst, 0, rows);
}

void Qwen3HybridEngine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    if (shard_.size != 1 || !peers_.empty()) {
        throw std::runtime_error("Fail-closed: prefill all-row logits require a single Qwen3Hybrid engine");
    }
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest compute_lm_head=false forward");
    }
    if (rows > max_decode_batch_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)row0 * local_.H;
    l0_.launch(k_rmsnorm_1pw_, (uint32_t)rows, 1, 1, 256, 1, 1,
               hid, final_norm_, d_norm_, local_.H, cfg_.rms_norm_eps);
    project_head(d_norm_, d_logits_, rows);
    l0_.d2h(dst, d_logits_, (size_t)rows * vocab_.count * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen3HybridEngine::draft_candidates(void* hidden, void* local_logits, int rows, int k, void* vals, void* ids) {
    const size_t bytes = (size_t)rows * local_.H * 2;
    if (!h_draft_input_)
        h_draft_input_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)max_decode_batch_ * local_.H * 2));
    l0_.d2h(h_draft_input_, hidden, bytes);
    l0_.sync();
    project_head(hidden, local_logits, rows);
    enqueue_top64(local_logits, rows);
    for (auto* e : peers_) {
        if (!e->d_draft_input_) {
            e->d_draft_input_ = e->l0_.alloc_device((size_t)max_decode_batch_ * local_.H * 2);
            e->d_draft_logits_ = e->l0_.alloc_device((size_t)max_decode_batch_ * e->vocab_.count * sizeof(float));
        }
        e->l0_.h2d(e->d_draft_input_, h_draft_input_, bytes);
        e->project_head(e->d_draft_input_, e->d_draft_logits_, rows);
        e->enqueue_top64(e->d_draft_logits_, rows);
    }
    l0_.sync();
    for (auto* e : peers_) e->l0_.sync();
    float v[kQ3MaxVerifyRows * 64]; int i[kQ3MaxVerifyRows * 64];
    merge_candidates(rows, v, i, nullptr);
    for (int m = 0; m < rows; ++m) {
        std::copy_n(v + m * 64, k, h_top64_val_ + m * k);
        std::copy_n(i + m * 64, k, h_top64_idx_ + m * k);
    }
    l0_.h2d(vals, h_top64_val_, (size_t)rows * k * sizeof(float));
    l0_.h2d(ids, h_top64_idx_, (size_t)rows * k * sizeof(int));
}

void Qwen3HybridEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_logits_rows_ || K < 1 || K > 64) {
        throw std::runtime_error("read_topk_logits invalid rows/K");
    }
    if (!peers_.empty() && !mtp_full_logits_ready_) {
        for (int m = 0; m < rows; ++m) {
            std::copy_n(merged_val_ + m * 64, K, out_val + m * K);
            std::copy_n(merged_idx_ + m * 64, K, out_idx + m * K);
        }
        return;
    }
    if (mtp_full_logits_ready_ && rows != 1) {
        throw std::runtime_error("Qwen3: MTP full-vocab top-K holds 1 row");
    }
    if (rows == 1 && m1_topk_ready_) {
        m1_topk_consumed_ = true;
        std::memcpy(out_val, h_topk_val_, (size_t)K * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)K * sizeof(int));
        return;
    }
    // Multi-slot decode fused top-k (K = 64 per row stride) into h_topk_val_/h_topk_idx_.
    if (slots_topk_ready_ && last_slots_rows_ == rows) {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out_val + (size_t)r * K, h_topk_val_ + (size_t)r * 64, (size_t)K * sizeof(float));
            std::memcpy(out_idx + (size_t)r * K, h_topk_idx_ + (size_t)r * 64, (size_t)K * sizeof(int));
        }
        return;
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    if (rows == 1 && use_graph_replay_ && shard_.size == 1 && peers_.empty() && !mtp_full_logits_ready_) {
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
    imm_dirty_ = false;
}

void Qwen3HybridEngine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    if (shard_.size != 1 || !peers_.empty()) {
        throw std::runtime_error("Fail-closed: read_top64_and_mass requires a single-GPU Qwen3HybridEngine");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    if (temperature > 0.0f && m1_mass_ready_ && m1_mass_ready_temp_ == temperature) {
        m1_topk_consumed_ = true;
        std::memcpy(out.val, h_topk_val_, (size_t)K * sizeof(float));
        std::memcpy(out.idx, h_topk_idx_, (size_t)K * sizeof(int));
        out.mass = h_mass_[0];
        out.row_has_nan = h_mass_[1] != 0.0f;
        return;
    }
    if (temperature <= 0.0f) {
        if (m1_topk_ready_) {
            m1_topk_consumed_ = true;
            std::memcpy(out.val, h_topk_val_, (size_t)K * sizeof(float));
            std::memcpy(out.idx, h_topk_idx_, (size_t)K * sizeof(int));
        } else {
            l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
            l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                       num_wg * K, K, cfg_.vocab_size);
            l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
            l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
            l0_.sync();
            imm_dirty_ = false;
            std::memcpy(out.val, h_topk_val_, (size_t)K * sizeof(float));
            std::memcpy(out.idx, h_topk_idx_, (size_t)K * sizeof(int));
        }
        out.mass = 0.0f;
        out.row_has_nan = false;
        return;
    }
    if (use_graph_replay_ && !l0_.ts_enabled_) {
        m1_sample_hint_ = 2;
        m1_mass_hint_temp_ = temperature;
    }
    const bool reuse_topk = m1_topk_ready_;
    if (!reuse_topk) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, cfg_.vocab_size);
    } else {
        m1_topk_consumed_ = true;
    }
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
               d_logits_, d_topk_val_, d_mass_part_, cfg_.vocab_size, temperature);
    l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1,
               d_mass_part_, d_mass_, num_wg);
    if (!reuse_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
    }
    l0_.d2h(h_mass_, d_mass_, 2 * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
    std::memcpy(out.val, h_topk_val_, (size_t)K * sizeof(float));
    std::memcpy(out.idx, h_topk_idx_, (size_t)K * sizeof(int));
    out.mass = h_mass_[0];
    out.row_has_nan = h_mass_[1] != 0.0f;
}

void Qwen3HybridEngine::read_top64_and_mass_rows(int n, const float* temperatures, GpuTop64Mass* out) {
    if (shard_.size != 1 || !peers_.empty()) {
        throw std::runtime_error("Fail-closed: read_top64_and_mass_rows requires a single-GPU Qwen3HybridEngine");
    }
    if (n < 1 || n > max_logits_rows_) {
        throw std::runtime_error("read_top64_and_mass_rows invalid row count");
    }
    if (last_slots_rows_ != 0 && last_slots_rows_ != n) {
        throw std::runtime_error("read_top64_and_mass_rows needs n to match the last decode_slots call");
    }
    if (n == 1 && last_slots_serial_) {
        read_top64_and_mass(temperatures[0], out[0]);
        return;
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool have_topk = slots_topk_ready_ && last_slots_rows_ == n;
    if (!have_topk) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)n, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
        l0_.launch(k_topk_s2_, 1, (uint32_t)n, 1, 256, 1, 1,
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
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperatures[r]);
        l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1, mpart_row, mass_row, num_wg);
        any_mass = true;
    }
    if (!have_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)n * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)n * K * sizeof(int));
    }
    if (any_mass) l0_.d2h(h_mass_, d_mass_, (size_t)n * 2 * sizeof(float));
    if (!have_topk || any_mass) {
        l0_.sync();
        imm_dirty_ = false;
    }
    for (int r = 0; r < n; ++r) {
        std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, (size_t)K * sizeof(float));
        std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, (size_t)K * sizeof(int));
        if (temperatures[r] > 0.0f) {
            out[r].mass = h_mass_[(size_t)r * 2 + 0];
            out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
        } else {
            out[r].mass = 0.0f;
            out[r].row_has_nan = false;
        }
    }
}

void Qwen3HybridEngine::read_last_logits_row(int row, float* dst) {
    if (shard_.size != 1 || !peers_.empty()) {
        throw std::runtime_error("Fail-closed: read_last_logits_row requires a single-GPU Qwen3HybridEngine");
    }
    if (row < 0 || row >= max_logits_rows_) {
        throw std::runtime_error("read_last_logits_row invalid row");
    }
    if (last_slots_rows_ != 0 && row >= last_slots_rows_) {
        throw std::runtime_error("read_last_logits_row row is beyond the last decode_slots call");
    }
    const float* src = static_cast<const float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size;
    l0_.d2h(dst, src, (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

Qwen3HybridTPGroup::Qwen3HybridTPGroup(const std::vector<int>& device_indices, bool force_spirv,
                                       const std::string& kernel_dir, const std::string& model_dir,
                                       int max_seq, int prefill_chunk, Q3KvQuant kv_quant,
                                       const std::string& mtp_weights_path,
                                       bool tp_prefill_int8) {
    const int size = (int)device_indices.size();
    if (size < 2) throw std::runtime_error("Qwen3HybridTPGroup needs at least 2 devices");
    for (int r = 0; r < size; ++r) {
        ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s_[0]->context_;
        l0s_.push_back(std::make_unique<L0Runtime>(device_indices[r], shared_ctx));
        if (force_spirv) l0s_[r]->force_spirv_ = true;
    }
    void* h_tp_host_recv = nullptr;
    void* h_tp_host_flags = nullptr;
    try {
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            if (i != j && !L0Runtime::can_access_peer(*l0s_[i], *l0s_[j])) peer_p2p_ = false;
        }
    }
    if (const char* np = std::getenv("XE_TP_NO_P2P")) {
        if (np[0] != '\0' && std::strcmp(np, "0") != 0) peer_p2p_ = false;
    }
    std::fprintf(stderr, "[Qwen3-TP%d] Shared L0 context initialized across %d GPUs (path=%s)\n", size, size,
                 peer_p2p_ ? "direct P2P VRAM" : "GPU-direct Host USM WC (zero CPU sync, non-P2P)");

    // Keep the collective shapes identical even on cards with different VRAM.
    uint64_t min_vram = 0;
    for (const auto& rt : l0s_) {
        if (rt->total_vram_bytes_ != 0) min_vram = min_vram ? std::min(min_vram, rt->total_vram_bytes_) : rt->total_vram_bytes_;
    }
    for (int r = 0; r < size; ++r) {
        const int chunk = (r == 0) ? prefill_chunk : ranks_[0]->max_batch_;
        ranks_.push_back(std::make_unique<Qwen3HybridEngine>(*l0s_[r], kernel_dir, model_dir, max_seq, chunk,
                                                             kv_quant, Q3Shard{r, size}, min_vram,
                                                             (r == 0) ? mtp_weights_path : ""));
    }

    const ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    const size_t slot_stride = (size_t)ranks_[0]->tp_.slot_stride;
    const size_t recv_bytes = (size_t)2 * size * slot_stride * 2;
    // Enabled by default on 2-GPU TP (opt-out XE_Q3_TP_SP=0). MTP-capable checkpoints also use SP + BCS overlap
    // and gather rank 1's final hidden rows to rank 0 at layer end, preserving identical target prefill parity
    // with or without --mtp-k.
    const char* sp_env = std::getenv("XE_Q3_TP_SP");
    const bool sp = size == 2 && !(sp_env && std::strcmp(sp_env, "0") == 0);
    const char* bcs_env = std::getenv("XE_Q3_TP_BCS");
    bool overlap = sp && size == 2 && !(bcs_env && std::string(bcs_env) == "0");
    if (overlap) {
        for (auto& e : ranks_)
            if (!e->l0_.init_copy_engine(8u * e->cfg_.num_layers)) overlap = false;
    }
    if (tp_prefill_int8) {
        if (size != 2) {
            throw std::runtime_error("Fail-closed: --tp-collective-dtype int8 requires --tp 2");
        }
        if ((ranks_[0]->cfg_.hidden_size % 128) != 0) {
            throw std::runtime_error("Fail-closed: --tp-collective-dtype int8 requires hidden_size % 128 == 0");
        }
        for (const auto& e : ranks_) {
            if (!e->k_tp_quant_slice_i8_ || !e->k_tp_rs_dequant_sum2_i8_ || !e->k_tp_ag_dequant_i8_) {
                throw std::runtime_error("Fail-closed: --tp-collective-dtype int8 requires qwen4_tp_*_i8_* kernels in qwen4_ops_decode128");
            }
        }
    }
    const bool gather_mtp = ranks_[0]->cfg_.has_mtp;
    for (auto& e : ranks_) {
        e->tp_.sp = sp;
        e->tp_.overlap = overlap;
        e->tp_.gather_hidden_for_mtp = gather_mtp;
        e->tp_.prefill_int8 = tp_prefill_int8;
    }
    // Report the schedule forward_batch_tp runs.
    const char* head_tag = ranks_[0]->lm_head_exl3_.is_exl3() ? "EXL3"
                         : ranks_[0]->lm_scales_ ? "W8A16" : "BF16";
    std::fprintf(stderr, "[Qwen3-TP%d] head=%s vocab rows/rank=%d..%d; prefill=%s%s%s (chunk=%d)\n", size,
                 head_tag, ranks_[0]->vocab_.count, ranks_.back()->vocab_.count,
                 !sp ? "all-reduce"
                 : overlap ? "RS/AG + aligned BCS AG/RS overlap" : "RS/AG",
                 (sp && gather_mtp) ? " + MTP hidden gather" : "",
                 tp_prefill_int8 ? " + INT8 collectives" : "",
                 ranks_[0]->max_batch_);
    if (peer_p2p_) {
        std::vector<uint64_t> recv_ptrs, flag_ptrs, norms;
        std::vector<void*> recv;
        for (const auto& e : ranks_) {
            recv.push_back(e->tp_.d_recv);
            recv_ptrs.push_back(reinterpret_cast<uint64_t>(e->tp_.d_recv));
            flag_ptrs.push_back(reinterpret_cast<uint64_t>(e->tp_.d_flags));
            norms.push_back(reinterpret_cast<uint64_t>(e->d_norm_));
        }
        for (const auto& e : ranks_) {
            e->tp_.p2p = true;
            e->tp_.peer_recv = recv;
            for (ze_kernel_handle_t k : {e->k_tp_ar_small_, e->k_tp_ar_rows_, e->k_tp_ar_scatter_, e->k_tp_barrier_,
                                         e->k_tp_ar_reduce_, e->k_rs_scatter_, e->k_rs_reduce_, e->k_ag_rows_,
                                         e->k_tp_quant_slice_i8_, e->k_tp_rs_dequant_sum2_i8_, e->k_tp_ag_dequant_i8_}) {
                if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(q3 tp)");
            }
            L0Runtime& rt = e->l0_;
            for (const auto& peer : ranks_) {
                if (sp) {
                    ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->d_norm_, slot_stride * 2),
                             "zeContextMakeMemoryResident(q3 peer_norm)");
                    if (gather_mtp) {
                        ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->d_hidden_, slot_stride * 2),
                                 "zeContextMakeMemoryResident(q3 peer_hidden)");
                    }
                }
                ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->tp_.d_recv, recv_bytes),
                         "zeContextMakeMemoryResident(q3 peer_recv)");
                ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, peer->tp_.d_flags, (size_t)size * sizeof(uint32_t)),
                         "zeContextMakeMemoryResident(q3 peer_flags)");
            }
            if (sp) {
                e->tp_.d_peer_norms = rt.alloc_device((size_t)size * sizeof(uint64_t));
                if (size == 2) {
                    e->tp_.peer_norm = ranks_[1 - e->shard_.rank]->d_norm_;
                    if (gather_mtp) e->tp_.peer_hidden = ranks_[1 - e->shard_.rank]->d_hidden_;
                }
                rt.h2d(e->tp_.d_peer_norms, norms.data(), (size_t)size * sizeof(uint64_t));
                rt.sync();
            }
            rt.h2d(e->tp_.d_peer_bufs, recv_ptrs.data(), (size_t)size * sizeof(uint64_t));
            rt.h2d(e->tp_.d_peer_flags, flag_ptrs.data(), (size_t)size * sizeof(uint64_t));
            rt.sync();
        }
    } else {
        const size_t flag_bytes = (size_t)size * 64 * 32 * sizeof(uint32_t);
        h_tp_host_recv = l0s_[0]->alloc_host_wc(recv_bytes, 64);
        h_tp_host_flags = l0s_[0]->alloc_host_wc(flag_bytes, 64);
        void* h_ag = sp ? l0s_[0]->alloc_host_wc(2 * slot_stride * 2, 64) : nullptr;
        std::memset(h_tp_host_flags, 0, flag_bytes);
        for (const auto& e : ranks_) {
            e->tp_.h_recv = h_tp_host_recv;
            e->tp_.h_flags = h_tp_host_flags;
            e->tp_.h_ag = h_ag;
            for (ze_kernel_handle_t k : {e->k_tp_ar_host_small_, e->k_tp_ar_host_pipe_, e->k_rs_host_,
                                         e->k_ag_host_, e->k_barrier_host_}) {
                if (k) ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(q3 tp_host)");
            }
        }
    }
    for (int r = 1; r < size; ++r) ranks_[0]->peers_.push_back(ranks_[r].get());
    } catch (...) {
        ranks_.clear();
        if (l0s_[0]) {
            auto free_host_usm = [&](void*& p) {
                if (!p) return;
                try {
                    l0s_[0]->free_host(p);
                } catch (...) {
                }
                p = nullptr;
            };
            free_host_usm(h_tp_host_recv);
            free_host_usm(h_tp_host_flags);
        }
        for (int r = (int)l0s_.size() - 1; r >= 0; --r) l0s_[(size_t)r].reset();
        throw;
    }
}

Qwen3HybridTPGroup::~Qwen3HybridTPGroup() {
    // Confirm every rank drained before destroying any peer-visible allocation or the shared context.
    bool all_drained = true;
    for (auto& rt : l0s_) {
        if (rt && !rt->try_drain_for_teardown()) all_drained = false;
    }
    if (!all_drained) {
        for (auto& rt : l0s_) {
            if (rt) rt->dma_fault_poisoned_ = true;
        }
    }
    ranks_.clear();
    for (int r = (int)l0s_.size() - 1; r >= 0; --r) l0s_[(size_t)r].reset();
    l0s_.clear();
}

uint64_t Qwen3HybridTPGroup::alloc_device_bytes() const {
    uint64_t total = 0;
    for (const auto& rt : l0s_) total += rt->alloc_device_bytes_;
    return total;
}

} // namespace xe2
