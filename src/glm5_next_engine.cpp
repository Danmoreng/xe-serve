// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "glm5_next_engine.hpp"

#include "glm5_cold_read_pool.hpp"
#include "glm5_host_tier.hpp"
#include "dsv41_engram_coalesce.hpp"
#include "dsv41_moe_prefill.hpp"
#include "dsv41_repack.hpp"
#include "exl3_cpu_cold_moe.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_moe_hot_profile.hpp"
#include "safetensors.hpp"
#include "vram_reserve.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_moe_slab.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <unistd.h>

namespace xe2 {
namespace {

constexpr int kHc = 4;
constexpr uint64_t GiB = 1ULL << 30;

inline void need(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("Fail-closed glm5_next: " + msg);
}

// XE_PP_NO_P2P=1 keeps the stage hand-off on pinned host memory even when the cards can reach each other.
inline bool glm5_link_env_ok() {
    const char* e = std::getenv("XE_PP_NO_P2P");
    return !(e && *e && std::string(e) != "0");
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_to_f32(uint16_t h) { return exl3_f16_to_f32(h); }

std::vector<uint16_t> tensor_as_bf16(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    std::vector<uint16_t> out((size_t)n);
    if (tv.dtype == "BF16") {
        need(tv.nbytes == out.size() * 2, "BF16 tensor byte mismatch");
        std::memcpy(out.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "F16") {
        need(tv.nbytes == out.size() * 2, "F16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(f16_to_f32(p[i]));
    } else if (tv.dtype == "F32") {
        need(tv.nbytes == out.size() * 4, "F32 tensor byte mismatch");
        const auto* p = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(p[i]);
    } else {
        throw std::runtime_error("Fail-closed glm5_next: cannot convert dtype " + tv.dtype + " to BF16");
    }
    return out;
}

std::vector<float> tensor_as_f32(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    std::vector<float> out((size_t)n);
    if (tv.dtype == "F32") {
        need(tv.nbytes == out.size() * 4, "F32 tensor byte mismatch");
        std::memcpy(out.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        need(tv.nbytes == out.size() * 2, "BF16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t u = (uint32_t)p[i] << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (tv.dtype == "F16") {
        need(tv.nbytes == out.size() * 2, "F16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(p[i]);
    } else {
        throw std::runtime_error("Fail-closed glm5_next: cannot convert dtype " + tv.dtype + " to F32");
    }
    return out;
}

struct G5Linear {
    enum class Kind { None, BF16, FP8, EXL3, XeFitqV4 } kind = Kind::None;
    int N = 0, K = 0;
    int bits2 = 0;
    void* w = nullptr;       // BF16 words or FP8 codes
    void* scales = nullptr;  // FP8 scale_inv F32
    void* pack = nullptr;    // EXL3 super-tile words
    void* suh = nullptr;
    void* svh = nullptr;
    uint64_t bytes = 0;
    std::shared_ptr<XeFitqV4Linear> xf;

    bool valid() const { return kind != Kind::None; }
};

[[maybe_unused]] void free_linear(L0Runtime& rt, G5Linear& l) {
    auto df = [&](void*& p, uint64_t bytes) {
        if (p) rt.free_device(p, (size_t)bytes);
        p = nullptr;
    };
    if (l.kind == G5Linear::Kind::BF16) {
        df(l.w, (uint64_t)l.N * l.K * 2);
    } else if (l.kind == G5Linear::Kind::FP8) {
        const uint64_t nb = (uint64_t)((l.N + 127) / 128) * (uint64_t)((l.K + 127) / 128) * 4;
        df(l.w, (uint64_t)l.N * l.K);
        df(l.scales, nb);
    } else if (l.kind == G5Linear::Kind::EXL3) {
        df(l.pack, exl3_supertile_words(l.K, l.N, l.bits2) * 4);
        df(l.suh, (uint64_t)l.K * 2);
        df(l.svh, (uint64_t)l.N * 2);
    } else if (l.kind == G5Linear::Kind::XeFitqV4) {
        if (l.xf) l.xf->release();
        l.xf.reset();
    }
    l = G5Linear{};
}

struct Exl3Kernels {
    ze_module_handle_t mod = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_module_handle_t dp_mod = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dec{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pre_f16{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pre_i8{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> lmhead_dec{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> moe_dec_slab{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> moe_pre_i8{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> dp_strip{};
    ze_kernel_handle_t input_had128 = nullptr;
    ze_kernel_handle_t in_i8 = nullptr;
    ze_kernel_handle_t moe_rot_slab = nullptr;
    ze_kernel_handle_t moe_actq = nullptr;
    ze_kernel_handle_t moe_dec_b3 = nullptr;
    ze_kernel_handle_t dp_gemm_grp = nullptr;
    bool dp_strip_ok = false;
    Exl3DpKernels dp_dense{};
    bool dp_dense_ok = false;
    Exl3DecSk sk;

    void load(L0Runtime& rt, const std::string& kernel_dir) {
        mod = rt.load_module(kernel_dir, "qwen4_exl3",
                             "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        mod128 = rt.load_module(kernel_dir, "qwen4_exl3_decode128",
                                "-cl-std=CL3.0 -cl-mad-enable");
        for (size_t i = 0; i < dec.size(); ++i) {
            const std::string suf = std::to_string(kExl3AllBits2[i]);
            dec[i] = rt.try_get_kernel(mod128, "exl3_mul1_dense_dec_b" + suf);
            if (!dec[i]) dec[i] = rt.get_kernel(mod, "exl3_mul1_dense_dec_b" + suf);
            pre_f16[i] = rt.try_get_kernel(mod, "exl3_mul1_dense_pre_f16_b" + suf);
            pre_i8[i] = rt.try_get_kernel(mod, "exl3_mul1_dense_pre_i8_b" + suf);
            lmhead_dec[i] = rt.try_get_kernel(mod128, "exl3_mul1_lmhead_dec_b" + suf);
            if (!lmhead_dec[i]) lmhead_dec[i] = rt.try_get_kernel(mod, "exl3_mul1_lmhead_dec_b" + suf);
            moe_dec_slab[i] = rt.try_get_kernel(mod128, "exl3_mul1_moe_dec_slab_b" + suf);
        }
        input_had128 = rt.get_kernel(mod128, "exl3_input_had128_bf16");
        in_i8 = rt.try_get_kernel(mod128, "exl3_input_had128_actq_g128");
        moe_rot_slab = rt.try_get_kernel(mod128, "exl3_moe_input_had128_slab_bf16");
        moe_actq = rt.try_get_kernel(mod128, "exl3_moe_input_had128_actq_slab_g128");
        moe_dec_b3 = rt.try_get_kernel(mod128, "exl3_mul1_moe_dec_slab_b3");
        static constexpr const char* kI8Bits[kExl3NumI8Bitrates] = {"b4", "b5", "b6", "b7", "b8", "b10"};
        for (size_t i = 0; i < kExl3NumI8Bitrates; ++i) {
            const std::string nm = std::string("exl3_mul1_moe_pre_i8_slab_") + kI8Bits[i];
            moe_pre_i8[i] = rt.try_get_kernel(mod, nm);
        }
        const bool has_dp = std::filesystem::exists(kernel_dir + "/exl3_dense_prefill_l2.spv") ||
                            (!rt.arch_tag_.empty() &&
                             std::filesystem::exists(kernel_dir + "/exl3_dense_prefill_l2_" + rt.arch_tag_ + ".bin"));
        if (has_dp) {
            try {
                dp_mod = rt.load_module(kernel_dir, "exl3_dense_prefill_l2",
                                        "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
                dp_strip_ok = true;
                for (size_t i = 0; i < kExl3NumI8Bitrates; ++i) {
                    const std::string nm = std::string("exl3_dp_strip_i8_slab_") + kI8Bits[i];
                    dp_strip[i] = rt.try_get_kernel(dp_mod, nm);
                    if (!dp_strip[i]) dp_strip_ok = false;
                }
                dp_gemm_grp = rt.try_get_kernel(dp_mod, "exl3_dp_gemm_i8_grp");
                if (!dp_gemm_grp) dp_strip_ok = false;
                dp_dense.module = dp_mod;
                dp_dense.prep_f16 = input_had128;
                dp_dense.prep_i8 = in_i8;
                {
                    ze_device_properties_t props{};
                    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    if (zeDeviceGetProperties(rt.device_, &props) == ZE_RESULT_SUCCESS && props.numSlices > 0 &&
                        props.numSubslicesPerSlice > 0) {
                        dp_dense.cores = static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
                    }
                }
                static constexpr const char* kAllBits[kExl3NumAllBitrates] = {"b4", "b5", "b6", "b7", "b8",
                                                                              "b10", "b12", "b14", "b16"};
                for (size_t i = 0; i < dp_dense.strip_f16.size(); ++i) {
                    dp_dense.strip_f16[i] =
                        rt.try_get_kernel(dp_mod, std::string("exl3_dp_strip_f16_") + kAllBits[i]);
                }
                dp_dense.gemm_f16 = rt.try_get_kernel(dp_mod, "exl3_dp_gemm_f16");
                for (size_t i = 0; i < dp_dense.strip_i8.size(); ++i) {
                    dp_dense.strip_i8[i] =
                        rt.try_get_kernel(dp_mod, std::string("exl3_dp_strip_i8_") + kI8Bits[i]);
                }
                dp_dense.gemm_i8 = rt.try_get_kernel(dp_mod, "exl3_dp_gemm_i8");
                dp_dense_ok = dp_dense.ready() && dp_dense.gemm_i8 != nullptr && dp_dense.prep_f16 != nullptr &&
                              dp_dense.prep_i8 != nullptr;
                if (dp_dense_ok) {
                    for (auto k : dp_dense.strip_f16) if (!k) dp_dense_ok = false;
                    for (auto k : dp_dense.strip_i8) if (!k) dp_dense_ok = false;
                }
            } catch (const std::exception&) {
                dp_strip_ok = false;
                dp_mod = nullptr;
                dp_dense = Exl3DpKernels{};
                dp_dense_ok = false;
            }
        }
        sk = exl3_dec_sk_load(rt, mod128);
    }
};

int64_t numel(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    return n;
}

G5Linear load_bf16_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                          int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tv = st.get(base + ".weight");
    need(tv.shape.size() == 2 && tv.shape[0] == N && tv.shape[1] == K, "bad shape for " + base);
    need(numel(tv) == (int64_t)N * K, "element-count mismatch for " + base);
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = N;
    l.K = K;
    l.bytes = (uint64_t)N * K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    if (tv.dtype == "BF16") {
        if (stream) stream->upload(st, tv, l.w);
        else rt.h2d(l.w, tv.data, (size_t)l.bytes);
    } else {
        auto host = tensor_as_bf16(tv);
        rt.h2d(l.w, host.data(), (size_t)l.bytes);
        rt.sync();
    }
    rt.sync();
    return l;
}

G5Linear load_fp8_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                         int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tw = st.get(base + ".weight");
    const TensorView& ts = st.get(base + ".weight_scale_inv");
    need(tw.dtype == "F8_E4M3" && tw.shape.size() == 2 && tw.shape[0] == N && tw.shape[1] == K,
         "bad FP8 weight for " + base);
    need(ts.dtype == "F32" && ts.shape.size() == 2 && ts.shape[0] == (N + 127) / 128 && ts.shape[1] == (K + 127) / 128,
         "bad FP8 scale_inv for " + base);
    G5Linear l;
    l.kind = G5Linear::Kind::FP8;
    l.N = N;
    l.K = K;
    const uint64_t wb = (uint64_t)N * K;
    const uint64_t sb = (uint64_t)((N + 127) / 128) * (uint64_t)((K + 127) / 128) * 4;
    l.bytes = wb + sb;
    l.w = rt.alloc_device((size_t)wb, 64);
    l.scales = rt.alloc_device((size_t)sb, 64);
    if (stream) stream->upload(st, tw, l.w);
    else rt.h2d(l.w, tw.data, (size_t)wb);
    rt.h2d(l.scales, ts.data, (size_t)sb);
    rt.sync();
    return l;
}

G5Linear load_exl3_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                          int N, int K, int num_threads = 1) {
    need(!st.has(base + ".mcg") && !st.has(base + ".3inst"),
         "Fail-closed glm5_next: unsupported EXL3 codebook at " + base + " (only mul1 is supported)");
    need(st.has(base + ".mul1"), "Fail-closed glm5_next: EXL3 tensor " + base + " is missing the .mul1 codebook marker");
    const TensorView& tt = st.get(base + ".trellis");
    const TensorView& tu = st.get(base + ".suh");
    const TensorView& tv = st.get(base + ".svh");
    need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
         "bad EXL3 trellis for " + base);
    need((tt.shape[2] % 8) == 0, "bad EXL3 trellis words for " + base);
    const int bits2 = (int)tt.shape[2] / 8;
    need(exl3_valid_bits2(bits2), "unsupported EXL3 bits2=" + std::to_string(bits2) + " at " + base);
    need(tu.dtype == "F16" && numel(tu) == K, "bad EXL3 suh at " + base);
    need(tv.dtype == "F16" && numel(tv) == N, "bad EXL3 svh at " + base);
    std::vector<uint32_t> pack;
    exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tt.data), K, N, bits2, pack, std::max(1, num_threads));
    G5Linear l;
    l.kind = G5Linear::Kind::EXL3;
    l.N = N;
    l.K = K;
    l.bits2 = bits2;
    l.bytes = (uint64_t)pack.size() * 4 + (uint64_t)(K + N) * 2;
    l.pack = rt.alloc_device((uint64_t)pack.size() * 4, 64);
    l.suh = rt.alloc_device((uint64_t)K * 2, 64);
    l.svh = rt.alloc_device((uint64_t)N * 2, 64);
    rt.h2d(l.pack, pack.data(), (uint64_t)pack.size() * 4);
    rt.h2d(l.suh, tu.data, (uint64_t)K * 2);
    rt.h2d(l.svh, tv.data, (uint64_t)N * 2);
    rt.sync();
    return l;
}

G5Linear load_xefitq_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                            int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    auto xfl = std::make_shared<XeFitqV4Linear>();
    xfl->load(rt, st, stream, base);
    need(static_cast<int>(xfl->hdr.n_out) == N && static_cast<int>(xfl->hdr.k_in) == K,
         "XeFITQ v4.1 shape mismatch at " + base);
    G5Linear l;
    l.kind = G5Linear::Kind::XeFitqV4;
    l.N = N;
    l.K = K;
    l.bytes = static_cast<uint64_t>(xfl->total_vram_bytes());
    l.xf = std::move(xfl);
    return l;
}

G5Linear load_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                     int N, int K, bool exl3, SafetensorsStore::H2DStream* stream = nullptr,
                     int num_threads = 1) {
    if (exl3) return load_exl3_linear(rt, st, base, N, K, num_threads);
    if (XeFitqV4Linear::has_layer(st, base)) return load_xefitq_linear(rt, st, base, N, K, stream);
    const TensorView& tw = st.get(base + ".weight");
    if (tw.dtype == "F8_E4M3") return load_fp8_linear(rt, st, base, N, K, stream);
    return load_bf16_linear(rt, st, base, N, K, stream);
}

// The indexer APE-compression gate is one of the rare GLM tensors stored without a ".weight" suffix in
// both the official FP8 checkpoint and the EXL3 export (verified against the live indexes).
G5Linear load_bf16_linear_bare(L0Runtime& rt, const SafetensorsStore& st, const std::string& name,
                               int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tv = st.get(name);
    need(tv.shape.size() == 2 && tv.shape[0] == N && tv.shape[1] == K, "bad shape for " + name);
    need(numel(tv) == (int64_t)N * K, "element-count mismatch for " + name);
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = N;
    l.K = K;
    l.bytes = (uint64_t)N * K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    if (tv.dtype == "BF16") {
        if (stream) stream->upload(st, tv, l.w);
        else rt.h2d(l.w, tv.data, (size_t)l.bytes);
    } else {
        auto host = tensor_as_bf16(tv);
        rt.h2d(l.w, host.data(), (size_t)l.bytes);
        rt.sync();
    }
    rt.sync();
    return l;
}

// The FP8 reference checkpoint splits KDA q/k/v and their depthwise convs. The recurrent kernel consumes
// one q|k|v stream, so these matrices are concatenated once at load time (rows remain in exactly that order).
G5Linear load_split_kda_qkv(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                            int qkv, int H, SafetensorsStore::H2DStream& stream) {
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = 3 * qkv;
    l.K = H;
    l.bytes = (uint64_t)l.N * l.K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    // Concatenation is row-contiguous; stream the three large matrices into adjacent device row ranges.
    for (int i = 0; i < 3; ++i) {
        const char* names[3] = {"q_proj", "k_proj", "v_proj"};
        const TensorView& tv = st.get(base + "." + names[i] + ".weight");
        need(tv.dtype == "BF16" && tv.shape.size() == 2 && tv.shape[0] == qkv && tv.shape[1] == H,
             "bad split KDA projection " + base + "." + names[i]);
        stream.upload(st, tv, (uint8_t*)l.w + (size_t)i * qkv * H * 2);
    }
    rt.sync();
    return l;
}

void* upload_bf16_tensor(L0Runtime& rt, const TensorView& tv, uint64_t* bytes_out = nullptr) {
    auto h = tensor_as_bf16(tv);
    const uint64_t bytes = (uint64_t)h.size() * 2;
    void* p = rt.alloc_device((size_t)bytes, 64);
    rt.h2d(p, h.data(), (size_t)bytes);
    rt.sync();
    if (bytes_out) *bytes_out = bytes;
    return p;
}

void* upload_f32_tensor(L0Runtime& rt, const TensorView& tv, uint64_t* bytes_out = nullptr) {
    auto h = tensor_as_f32(tv);
    const uint64_t bytes = (uint64_t)h.size() * 4;
    void* p = rt.alloc_device((size_t)bytes, 64);
    rt.h2d(p, h.data(), (size_t)bytes);
    rt.sync();
    if (bytes_out) *bytes_out = bytes;
    return p;
}

} // namespace

struct Glm5NextModel::Impl {
    L0Runtime& rt;
    const Glm5NextConfig& cfg;
    const Glm5NextOptions& opt;
    int lb = 0, le = 0;
    bool exl3 = false;
    bool xefitq = false;
    std::unique_ptr<XeFitqV4EngineState> xefitq_state_;
    XeFitqV4Kernels xefitq_kernels_;
    Exl3PrefillDtype xefitq_prefill_policy_ = Exl3PrefillDtype::Auto;
    void* xf_h16_ = nullptr;
    size_t xf_h16_bytes_ = 0;
    void* xf_a8_ = nullptr;
    size_t xf_a8_bytes_ = 0;
    void* xf_sx_ = nullptr;
    size_t xf_sx_bytes_ = 0;
    void* xf_strip_ = nullptr;
    size_t xf_strip_bytes_ = 0;
    std::vector<XeFitqMoeMetaArena> xf_moe_meta_;
    std::vector<XeFitqMoeSlabLayout> xf_moe_slab_layout_;
    Glm5DirectSlabReader xf_direct_reader_;
    // Pure Expert Parallelism (--ep 2): one model per rank, full layer stack on both, routed experts split e % 2.
    int ep_size_ = 1, ep_rank_ = 0;
    Dsv41EpPeer* ep_peer_ = nullptr;
    void* d_ep_recv_ = nullptr;
    void* d_ep_flags_ = nullptr;
    void* d_ep_sync_ = nullptr;
    void* d_ep_peer_bufs_ = nullptr;
    void* d_ep_peer_flags_ = nullptr;
    void* ep_peer_recv_ = nullptr;
    uint8_t* h_ep_host_ = nullptr;
    size_t ep_slot_elems_ = 0;
    size_t ep_recv_bytes_ = 0;
    size_t ep_host_bytes_ = 0;
    uint32_t ep_epoch_ = 0;
    bool ep_layer() const { return ep_size_ > 1; }
    SafetensorsStore st;
    ze_module_handle_t mod_glm = nullptr;
    ze_module_handle_t mod_glm128 = nullptr;
    ze_module_handle_t mod_ds = nullptr;
    ze_module_handle_t mod_ds128 = nullptr;
    Exl3Kernels exk;

    struct HcW {
        void* fn = nullptr;
        void* base = nullptr;
        void* scale = nullptr;
    };
    struct KdaW {
        G5Linear qkv, f_a, f_b, g_a, g_b, b, o;
        void* conv = nullptr;
        void* dt_bias = nullptr;
        void* a_log = nullptr;
        void* o_norm = nullptr;
    };
    struct SparseW {
        G5Linear q_a, q_b, kv_a, o;
        void* q_norm = nullptr;
        void* kv_norm = nullptr;
        void* kv_b = nullptr;
        bool kv_b_vnni = false;
        G5Linear ix_wq, ix_wk, ix_weights, ix_gate;
        void* ix_knorm_w = nullptr;
        void* ix_knorm_b = nullptr;
        void* ix_ape = nullptr;
        void* sink = nullptr;
    };
    struct MlpW {
        G5Linear gate, up, down;
        G5Linear shared_gate, shared_up, shared_down;
        void* router_w = nullptr;
        void* router_bias = nullptr;
    };
    struct LayerW {
        void* input_norm = nullptr;
        void* post_norm = nullptr;
        HcW attn_hc, ffn_hc;
        KdaW kda;
        SparseW sparse;
        MlpW mlp;
    };
    std::vector<LayerW> layers;

    // Persistent sequence state (batch 1).
    struct KdaState {
        void* state = nullptr;      // [heads,128,128] F32
        void* conv_ring = nullptr;  // [16,3*qkv] BF16
        void* state_bak = nullptr;  // verify rollback snapshot of state
        void* conv_bak = nullptr;   // verify rollback snapshot of conv_ring
        void* raw_bak = nullptr;    // verify raw qkv rows for conv_ring reconstruction
        void* qkv_conv_bak = nullptr; // verify convolved qkv rows for state replay
        void* a_in_bak = nullptr;   // verify forget-projection rows for state replay
        void* b_in_bak = nullptr;   // verify b-projection rows for state replay
    };
    struct SparseState {
        void* kv = nullptr;          // [max_seq,512] BF16 latent rows
        void* ix_keys = nullptr;     // [max_seq/4,128] BF16 compressed rows
        int compressed_rows = 0;
        // Device-resident compression pipeline: rows 0..tail_len-1 of the staging buffers hold the pending
        // incomplete group across chunk boundaries, so compression never leaves the device and never syncs.
        void* stage_k = nullptr;     // [4+kMaxPrefill,128] BF16 staged keys (tail rows then chunk rows)
        void* stage_g = nullptr;     // [4+kMaxPrefill,128] F32 staged gates
        int tail_len = 0;
        void* ver_k_bak = nullptr;   // verify keys [M,128] BF16 for tail reconstruction
        void* ver_g_bak = nullptr;   // verify gates [M,128] F32
        void* tail_k_bak = nullptr;  // pending tail keys [3,128] BF16 before verify
        void* tail_g_bak = nullptr;  // pending tail gates [3,128] F32
    };
    std::vector<KdaState> kda_state;
    std::vector<SparseState> sparse_state;
    bool rollback_enabled_ = false;
    bool rollback_snapshot_this_call_ = false;
    bool snap_valid_ = false;
    int snap_start_ = 0;
    int snap_M_ = 0;

    // Scratch arena: small decode/verify footprint at init; grown on the first wide prefill so the
    // expert slab is sized without it (the runtime reserve covers the one-time growth).
    static constexpr int kSmallRows = 31;
    static constexpr int kIxTileRows = 64;
    static constexpr int kKdaStripRows = 512;
    // Wide chunks run every layer in strips of this many rows: only what spans the whole chunk (residual stream, MoE
    // input / output / accumulators, router tables) is sized by M, every projection scratch by the strip. Scratch
    // for 32K rows is about 3 GiB instead of 11 GiB, so a 32K prompt prefills in one chunk and streams the
    // host-resident experts once instead of once per 8K chunk.
    static constexpr int kLayerStripRows = 2048;
    static constexpr int kKdaChunkRows = 64;                 // chunkwise WY recurrence from this many rows up
    static constexpr float kKdaChunkMinLowerBound = -8.0f;   // below, the 16-token decay factors can leave BF16 range
    struct ScratchAlloc {
        void* p = nullptr;
        size_t bytes = 0;
        bool loaned = false;
    };
    int scratch_rows_ = 0;
    bool scratch_has_grouped_ = false;
    bool scratch_compact_ = false;
    std::vector<ScratchAlloc> scratch_allocs_;
    // Routed grouped-prefill block limits (bit-exact across block boundaries: every token's experts are still added
    // in ascending order inside its wave). Smaller blocks shrink the routed-MoE pair scratch (pre_q8/gp/up/a8d/a_g) by
    // ~55 MiB at 32K rows; kDsv41MoeRowTile (512) is the lower bound of max_pairs.
    static constexpr int kMoeMaxPairs = 1024;
    static constexpr int kMoeMaxDecRows = 256;
    size_t pre_tab_dev_cap_ = 0;   // device pre_tab capacity (tables of one wide call)
    size_t pre_pairs_cap_ = 0;     // device pre_tok/pre_pw/pre_ord pair capacity
    size_t x_hc_bytes_ = 0;        // arena bytes of x_hc (direct P2P hand-off target)
    // Prefill scratch may temporarily borrow the tail of the persistent expert slab so a wide
    // chunk fits without evicting the whole cache; the loan is released after prefill.
    static constexpr int kLoanMinKeepSlots = 16;
    static constexpr size_t kLoanPadBytes = 64ULL * 1024;
    int loan_slots_ = 0;
    uint8_t* loan_base_ = nullptr;
    size_t loan_cap_ = 0;
    size_t loan_used_ = 0;
    size_t scratch_dev_bytes_ = 0;
    bool exl3_dp_enable_ = true;
    int decode_promote_ = 4;
    float mtp_conf_min_ = 0.0f;
    void* ids = nullptr;
    void* positions = nullptr;
    void* x_hc = nullptr;
    void* x1 = nullptr;
    void* x2 = nullptr;
    void* x3 = nullptr;
    void* x4 = nullptr;
    void* hc_pre = nullptr;
    void* hc_post = nullptr;
    void* hc_comb = nullptr;
    void* big1 = nullptr;
    void* big2 = nullptr;
    void* big3 = nullptr;
    void* route_logits = nullptr;
    void* route_ids = nullptr;
    void* route_w = nullptr;
    void* moe_acc = nullptr;
    void* gen_out = nullptr;   // per-expert path, wide chunks: expert outputs staged per row of the whole chunk
    void* topk_groups = nullptr;
    void* topk_phys = nullptr;
    void* ix_score = nullptr;
    void* ix_qt = nullptr;
    void* gate_f32 = nullptr;
    void* exl3_a = nullptr;
    void* exl3_dp_strip_buf = nullptr;
    void* exl3_xi8 = nullptr;
    void* exl3_sx = nullptr;
    void* exl3_xhat = nullptr;
    size_t exl3_a_elems = 0;
    void* kda_qhat = nullptr;
    void* kda_khat = nullptr;
    void* kda_decay = nullptr;
    void* kda_beta = nullptr;
    void* hc_split = nullptr;
    // Chunkwise KDA prefill tiles of one 512-row strip (glm5_kda_chunk_prep / glm5_kda_chunk_recur).
    void* kda_c_end = nullptr;
    void* kda_kp_hi = nullptr;
    void* kda_kp_lo = nullptr;
    void* kda_kc_hi = nullptr;
    void* kda_kc_lo = nullptr;
    void* kda_vv_hi = nullptr;
    void* kda_vv_lo = nullptr;
    void* kda_qe_hi = nullptr;
    void* kda_qe_lo = nullptr;
    void* kda_kd_hi = nullptr;
    void* kda_kd_lo = nullptr;
    void* kda_qk_hi = nullptr;
    void* kda_qk_lo = nullptr;
    void* kda_t_mat = nullptr;
    void* kda_s_hi = nullptr;
    void* kda_s_lo = nullptr;
    // XMX mHC mix: split mix matrix, then per-row mixes and norms of the chunk.
    void* hc_fn_hi = nullptr;
    void* hc_fn_lo = nullptr;
    void* hc_mixes = nullptr;
    void* hc_sq = nullptr;
    bool kda_prep_enable_ = true;
    bool kda_chunk_enable_ = true;    // XE_GLM5_KDA_CHUNK=0: token-serial KDA recurrence for prefill
    bool hc_xmx_enable_ = true;       // XE_GLM5_HC_XMX=0: per-token scalar mHC mix
    // Pipeline hand-off over P2P (link_producer / link_consumer).
    Glm5NextModel* link_next_ = nullptr;
    const L0Runtime* link_peer_ = nullptr;
    ze_event_handle_t link_ready_ev_ = nullptr;   // producer -> consumer: x_hc holds complete rows
    ze_event_handle_t link_free_ev_ = nullptr;    // consumer -> producer: x_hc is no longer being read
    bool link_producer_ = false;
    std::atomic<bool> link_consumer_{false};
    bool link_pending_ = false;       // producer: a push was made; the consumer's free signal is awaited before the next
    // Direct P2P hand-off: with two pipeline stages the producer writes a prefill chunk straight into the consumer
    // stage's own x_hc (no duplicate inbox buffer, no device copy-out), holding the consumer's free event until the
    // consumer's previous chunk has finished reading x_hc. The consumer publishes the x_hc capacity and rows of its
    // stable wide or decode-sized arena through these atomics; zero means no direct target is live (relay path).
    std::atomic<size_t> direct_xhc_bytes_{0};
    std::atomic<size_t> direct_rows_{0};
    bool direct_input_this_call_ = false;   // consumer: x_hc was written by the peer; signal free after this forward
    bool kda_nobar_enable_ = true;    // XE_GLM5_KDA_NOBAR=0: fallback to SLM-barrier prepped KDA recurrence
    bool sa32_enable_ = true;         // XE_GLM5_SA32=0: fallback to 128-GRF sparse attention for prefill (M >= 32)
    bool mla_xmx_enable_ = true;
    bool mla_vnni_enable_ = true;
    bool mla_vnni_active_ = false;
    bool hc_split_enable_ = true;
    void* sink_neg = nullptr;
    void* logits_dev = nullptr;
    void* mtp_argmax_dev_ = nullptr;
    void* topk64_part_val_ = nullptr;
    void* topk64_part_idx_ = nullptr;
    void* topk64_part_cmax_ = nullptr;
    void* topk64_part_mass_ = nullptr;
    void* topk64_part_nan_ = nullptr;
    void* topk64_dev_ = nullptr;
    int last_logits_rows_ = 0;
    void* lmhead_tmp = nullptr;
    size_t lmhead_tmp_elems = 0;
    size_t ix_score_elems = 0;
    // Pinned host staging for async uploads without host syncs.
    void* ids_host = nullptr;
    void* pos_host_pinned = nullptr;
    void* route_ids_h = nullptr;
    void* route_w_h = nullptr;
    void* logits_host = nullptr;
    void* mtp_argmax_host_ = nullptr;
    void* topk64_host_ = nullptr;
    size_t logits_host_elems = 0;
    // Router completion event pair.
    ze_event_pool_handle_t router_pool = nullptr;
    ze_event_handle_t router_ev = nullptr;
    ze_event_handle_t router_ev_spare = nullptr;
    bool router_ev_armed = false;
    // Kernel handles resolved once in load_all so the hot layer loop never builds strings or probes maps.
    struct Kernels {
        ze_kernel_handle_t bf16_linear_xmx = nullptr;
        ze_kernel_handle_t bf16_linear_xmx_blk = nullptr;
        ze_kernel_handle_t bf16_linear_r4 = nullptr;
        ze_kernel_handle_t bf16_to_f32 = nullptr;
        ze_kernel_handle_t fp8_linear_small = nullptr;
        ze_kernel_handle_t fp8_linear = nullptr;
        ze_kernel_handle_t fp8_xmx = nullptr;
        ze_kernel_handle_t fp8_xmx_512 = nullptr;
        ze_kernel_handle_t fp8_xmx_grouped = nullptr;
        ze_kernel_handle_t gather_rows = nullptr;
        ze_kernel_handle_t moe_accum_pair_rows = nullptr;
        ze_kernel_handle_t router_topk_small = nullptr;
        ze_kernel_handle_t router_topk = nullptr;
        ze_kernel_handle_t router_topk_par_small = nullptr;
        ze_kernel_handle_t router_topk_par = nullptr;
        ze_kernel_handle_t swiglu_rot_actq = nullptr;
        ze_kernel_handle_t hc_mix_small = nullptr;
        ze_kernel_handle_t hc_mix = nullptr;
        ze_kernel_handle_t hc_mix_x4_small = nullptr;
        ze_kernel_handle_t hc_mix_x4 = nullptr;
        ze_kernel_handle_t hc_fn_split = nullptr;
        ze_kernel_handle_t hc_mix_xmx = nullptr;
        ze_kernel_handle_t hc_sinkhorn = nullptr;
        ze_kernel_handle_t hc_pre_small = nullptr;
        ze_kernel_handle_t hc_pre = nullptr;
        ze_kernel_handle_t hc_post_small = nullptr;
        ze_kernel_handle_t hc_post = nullptr;
        ze_kernel_handle_t rmsnorm_small = nullptr;
        ze_kernel_handle_t rmsnorm = nullptr;
        ze_kernel_handle_t swiglu_small = nullptr;
        ze_kernel_handle_t swiglu = nullptr;
        ze_kernel_handle_t moe_swiglu_rot_slab = nullptr;
        ze_kernel_handle_t moe_accum_block = nullptr;
        ze_kernel_handle_t moe_finish_bf16 = nullptr;
        ze_kernel_handle_t moe_combine = nullptr;
        ze_kernel_handle_t moe_combine_f32 = nullptr;   // dsv41_moe_combine_f32 (--ep 2 local routed partial)
        ze_kernel_handle_t ep_ar_small = nullptr;       // dsv41_ep2_ar_small_f32
        ze_kernel_handle_t ep_barrier = nullptr;        // dsv41_ep2_barrier_peer
        ze_kernel_handle_t ep_reduce = nullptr;         // dsv41_ep2_reduce_f32
        ze_kernel_handle_t moe_acc_expert = nullptr;
        ze_kernel_handle_t moe_finish_shared = nullptr;
        ze_kernel_handle_t kda_conv_silu_small = nullptr;
        ze_kernel_handle_t kda_conv_silu = nullptr;
        ze_kernel_handle_t kda_conv_commit_small = nullptr;
        ze_kernel_handle_t kda_conv_commit = nullptr;
        ze_kernel_handle_t kda_step_small = nullptr;
        ze_kernel_handle_t kda_step = nullptr;
        ze_kernel_handle_t kda_prep_small = nullptr;
        ze_kernel_handle_t kda_prep = nullptr;
        ze_kernel_handle_t kda_step_prepped_small = nullptr;
        ze_kernel_handle_t kda_step_prepped = nullptr;
        ze_kernel_handle_t kda_step_nobar_small = nullptr;
        ze_kernel_handle_t kda_step_nobar = nullptr;
        ze_kernel_handle_t kda_chunk_prep = nullptr;
        ze_kernel_handle_t kda_chunk_recur = nullptr;
        ze_kernel_handle_t sparse_attn32 = nullptr;   // dsv41_sparse_attn from the 256-GRF module: 32 heads per work-group
        ze_kernel_handle_t kda_norm_gate_small = nullptr;
        ze_kernel_handle_t kda_norm_gate = nullptr;
        ze_kernel_handle_t index_compress4 = nullptr;
        ze_kernel_handle_t layernorm = nullptr;
        ze_kernel_handle_t index_expand4 = nullptr;
        ze_kernel_handle_t mla_qback_small = nullptr;
        ze_kernel_handle_t mla_qback = nullptr;
        ze_kernel_handle_t mla_vproj_small = nullptr;
        ze_kernel_handle_t mla_vproj = nullptr;
        ze_kernel_handle_t mla_qback_xmx = nullptr;
        ze_kernel_handle_t mla_vproj_xmx = nullptr;
        ze_kernel_handle_t mla_qback_vnni = nullptr;
        ze_kernel_handle_t mla_vproj_vnni = nullptr;
        ze_kernel_handle_t hc_mix_split_p1 = nullptr;
        ze_kernel_handle_t hc_mix_split_p2 = nullptr;
        ze_kernel_handle_t hc_mean_small = nullptr;
        ze_kernel_handle_t hc_mean = nullptr;
        ze_kernel_handle_t embed_expand = nullptr;
        ze_kernel_handle_t indexer_score = nullptr;
        ze_kernel_handle_t ix_q_tiles = nullptr;
        ze_kernel_handle_t indexer_score_xmx = nullptr;
        ze_kernel_handle_t topk_sorted = nullptr;
        ze_kernel_handle_t sparse_attn = nullptr;
        ze_kernel_handle_t exl3_repack_expert = nullptr;
        ze_kernel_handle_t argmax_rows = nullptr;
        ze_kernel_handle_t topk64_s1 = nullptr;
        ze_kernel_handle_t topk64_s2 = nullptr;
    } k_;
    // Optional split-KV sparse attention (used when the kernel pack provides it).
    ze_kernel_handle_t sa_split_k = nullptr;
    ze_kernel_handle_t sa_split_s2 = nullptr;
    void* sa_mid_o = nullptr;
    void* sa_mid_ml = nullptr;
    size_t sa_mid_o_bytes = 0;
    size_t sa_mid_ml_bytes = 0;

    // Embedding / final head.
    static constexpr int kEmbedHostStrip = 1024;
    void* embed = nullptr;
    bool embed_host_ = false;
    const TensorView* embed_tv_ = nullptr;
    void* h_embed_stage_[2] = {nullptr, nullptr};
    ze_event_pool_handle_t embed_ev_pool_ = nullptr;
    ze_event_handle_t embed_ev_[2] = {nullptr, nullptr};
    bool embed_ev_armed_[2] = {false, false};
    int embed_lane_ = 0;
    void* d_embed_stage_ = nullptr;
    void* d_embed_seq_ids_ = nullptr;
    void* final_norm = nullptr;
    G5Linear lm_head;

    // Pre-allocated fixed VRAM expert slab + zero-copy pinned/imported Host RAM slab + BCS copy engine.
    // Mirrors DeepSeek-V4.1's 3-tier architecture:
    //   1) Exclusive VRAM slab + zero-copy Host RAM slab (alloc_imported_host -> zero CPU memcpy on host hits/demotions).
    //   2) GPU-side cold EXL3 repack (dsv41_exl3_repack_expert) -> eliminates CPU exl3_pack_supertile bottleneck.
    //   3) Async BCS overlap: Hit-first Wave 0 on CCS runs in parallel with Wave 1 RAM-hit h2d_bcs, and evicted
    //      victims copy_bcs to d_demote_stage then drain d2h_bcs in the background while CCS continues.
    struct HostSlot {
        uint64_t key = UINT64_MAX;
        uint64_t tick = 0;
        uint32_t dec_hits = 0;
        bool occupied = false;
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
        XeFitqV4SlabExpertMeta xf{};
    };
    struct DevExpert {
        G5Linear g, u, d;
        uint64_t bytes = 0;
        uint64_t tick = 0;
        XeFitqV4SlabExpertMeta xf_meta{};
    };
    struct SlabSlot {
        uint64_t key = UINT64_MAX;
        uint64_t tick = 0;
        uint64_t last_use_epoch = 0;
        bool occupied = false;
        DevExpert dev;
    };
    struct RawColdMeta {
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
        Dsv41Repack3 rp{};
        XeFitqV4SlabExpertMeta xf{};
        std::array<std::vector<float>, 3> xf_s_row{};
    };
    std::string model_dir_;
    std::vector<int> shard_fd_buf_;
    bool cold_uring_ = true;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> cold_io_;
    Dsv41IoUring::AsyncBatch pre_cold_batch_;
    std::vector<RawColdMeta> pre_cold_metas_;
    std::vector<int> pre_cold_experts_;
    int pre_cold_layer_ = -1;
    bool pre_cold_submitted_ = false;
#endif
    std::unique_ptr<MoeHotProfile> hot_profile_;
    std::string hot_profile_path_;
    bool hot_profile_dirty_ = false;
    uint32_t hot_profile_records_ = 0;
    std::unique_ptr<SafetensorsStore::H2DStream> io_stream_;
    std::unordered_map<uint64_t, int> host_slot_map;
    std::unordered_set<int> host_inflight_;   // host slots read by in-flight BCS uploads
    std::unordered_set<int> host_pop_inflight_; // host slots with async cold-population D2H in flight
    std::unordered_set<uint64_t> ever_resident_; // every expert key ever loaded (compulsory vs repeat)
    bool cold_pop_live_ = false;
    Glm5HostTierMode host_tier_mode_ = Glm5HostTierMode::Auto;
    Glm5HostTierPolicy host_tier_;
    Glm5FreqTable expert_freq_;
    int cpu_cold_max_ = 0;   // XE_GLM5_CPU_COLD=0..8 (0 = off; portable self-tuning AVX2 CPU-in-RAM offload)
    std::unique_ptr<Exl3CpuColdMoePool> cpu_cold_pool_;
    Exl3CpuColdStats cpu_cold_stats_{};
    double cpu_cold_ms_est_ = 2.2;
    uint16_t* h_x_cpu_ = nullptr;
    float* h_cpu_acc_ = nullptr;
    void* d_cpu_acc_ = nullptr;
    size_t d_cpu_acc_bytes_ = 0;
    std::vector<Exl3CpuColdTask> cpu_cold_tasks_;
    std::vector<int> moe_cpu_hosts_;
    std::vector<int> moe_busy_hosts_;
    std::vector<HostSlot> host_slots;
    static constexpr int kHostChunkSlots = 256;
    std::vector<uint8_t*> host_chunks;
    uint64_t host_slab_bytes = 0;
    int host_cap_slots = 0;
    int host_free_cursor = 0;
    int host_clock_hand = 0;
    uint8_t* host_slot_ptr(int s) const {
        return host_chunks[(size_t)(s / kHostChunkSlots)] + (uint64_t)(s % kHostChunkSlots) * slab_slot_stride;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Layer-45 NextN draft block (last stage only; see src/glm5_mtp_seq.hpp for the position bookkeeping).
    //   x_p = eh_proj(concat(enorm(embed(t_{p+1})), hnorm(h_p)));  x += attn(input_norm(x));  x += moe(post_norm(x))
    //   draft token = argmax(lm_head(shared_head_norm(x)))
    // The block has no mHC streams (plain residual). Attention is the standard sparse MLA block with its own KV and
    // indexer state; the 288 routed experts live in a small VRAM LRU cache backed by pinned host images.
    // ------------------------------------------------------------------------------------------------------------
    static constexpr int kMtpRows = kGlm5MtpBatchRows;
    struct MtpExpertFmt {
        bool exl3 = false;
        uint64_t off_g_w = 0, off_g_aux = 0, off_g_svh = 0;
        uint64_t off_u_w = 0, off_u_aux = 0, off_u_svh = 0;
        uint64_t off_d_w = 0, off_d_aux = 0, off_d_svh = 0;
        uint64_t max_gu_w = 0, max_d_w = 0, max_gu_aux = 0, max_d_aux = 0;
        uint64_t stride = 0;
    };
    struct MtpExpertMeta {
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
    };
    bool mtp_on_ = false;
    bool mtp_capture_ = false;
    bool mtp_exl3_ = false;                 // shared + routed experts of the block are EXL3 (bundled block of an EXL3 checkpoint)
    int mtp_norm_mode_ = 3;                 // XE_GLM5_MTP_NORM=0..3
    bool mtp_norm_target_ = true;
    bool mtp_norm_recurrent_ = true;
    SafetensorsStore mtp_st_;               // sidecar tensors (unused when the block is bundled in the main checkpoint)
    const SafetensorsStore* mst_ = nullptr;
    Glm5MtpSeq mtp_seq_;
    LayerW mtp_lw_;
    G5Linear mtp_eh_;
    void* mtp_enorm_ = nullptr;
    void* mtp_hnorm_ = nullptr;
    void* mtp_head_norm_ = nullptr;
    void* mtp_ring_ = nullptr;              // [ring_rows, H] BF16 collapsed backbone hidden states
    void* mtp_hin_ = nullptr;               // [kMtpRows, H] gathered catch-up hidden states
    void* mtp_emb_dev_ = nullptr;           // [kMtpRows, H]
    void* mtp_cat_ = nullptr;               // [kMtpRows, 2H]
    void* mtp_x_ = nullptr;                 // [kMtpRows, H] eh_proj output
    void* mtp_x2_ = nullptr;                // [kMtpRows, H] after attention residual
    void* mtp_hout_ = nullptr;              // [kMtpRows, H] block output
    void* mtp_hlast_ = nullptr;             // [H] block output of the last committed row
    void* mtp_hprev_ = nullptr;             // [H] shared_head.norm of the previous speculative step
    void* mtp_cap_tmp_ = nullptr;           // [ring_rows, H] hc_mean scratch for target final_norm capture
    void* mtp_emb_host_ = nullptr;          // pinned [kMtpRows, H]
    void* mtp_tail_k_bak_ = nullptr;        // indexer tail snapshot around the speculative steps
    void* mtp_tail_g_bak_ = nullptr;
    int mtp_cache_pos_ = -1;                // proposal position whose first draft is cached (-1 = none)
    int mtp_cache_d1_ = -1;
    MtpExpertFmt mfmt_;
    std::vector<MtpExpertMeta> mmeta_;
    std::vector<uint8_t*> mhost_chunks_;
    int mhost_chunk_experts_ = 1;
    int mhost_n_ = 0;                       // experts with a pinned host image (the first mhost_n_)
    uint8_t* mcold_stage_ = nullptr;        // pinned one-expert staging for experts without a host image
    void* mdev_ = nullptr;
    uint64_t mdev_bytes_ = 0;
    int mdev_slots_ = 0;
    std::vector<DevExpert> mdev_exp_;
    std::vector<int> mdev_slot_expert_;     // slot -> expert (-1 free)
    std::vector<int> mdev_expert_slot_;     // expert -> slot (-1 absent)
    std::vector<uint64_t> mdev_tick_;
    uint64_t mdev_clock_ = 0;
    uint64_t mtp_stat_props_ = 0, mtp_stat_cached_ = 0, mtp_stat_rows_ = 0, mtp_stat_steps_ = 0;
    uint64_t mtp_stat_hits_ = 0, mtp_stat_host_ = 0, mtp_stat_cold_ = 0, mtp_stat_restarts_ = 0;
    double mtp_stat_ms_ = 0.0;

    std::unordered_map<uint64_t, int> dev_slot_map;
    std::vector<SlabSlot> slab_slots;
    void* expert_slab = nullptr;
    uint64_t expert_slab_bytes = 0;
    void* d_demote_stage = nullptr;
    uint64_t d_demote_stage_bytes = 0;
    // Cold-expert raw staging on the device. With the copy engine there are kRawLanes lanes: BCS uploads the next
    // chunk into one lane while the CCS repack of the other lane may still be reading. Each lane carries a CCS
    // "repack done" event (copy_event(kEvRawLane + lane)); BCS waits on it before overwriting the lane.
    static constexpr int kRawLanes = 2;
    static constexpr uint32_t kEvRawLane = 0;     // copy events 0..kRawLanes-1
    static constexpr uint32_t kEvHostPromote = 2; // host RAM -> VRAM promote batch
    static constexpr uint32_t kEvStreamDecode = 3;// decode host-resident streaming wave
    static constexpr uint32_t kEvMtpHost = 4;     // layer-45 draft block host expert upload
    static constexpr uint32_t kEvStreamBase = 5;  // copy events 5.. : (ready, free) pair per streamed prefill wave
    uint32_t cold_ev_base_ = 0;                   // ring of cold-pipe upload/repack events after stream events
    uint32_t cold_ev_count_ = 0;
    int cold_ev_next_ = 0;
    ze_event_handle_t cold_lane_repack_ev_[2] = {nullptr, nullptr};
    ze_event_handle_t cold_host_lane_up_ev_[2] = {nullptr, nullptr};
    uint32_t ev_swap_a_ = 0;                      // A-host-ready event for transactional exclusive swaps
    bool swap_a_ev_armed_ = false;
    bool swap_v2_ = true;                         // XE_GLM5_SWAP_V2
    bool cold_pipe_ = true;                       // XE_GLM5_COLD_PIPE
    bool cold_stream_ = true;                     // XE_GLM5_COLD_STREAM (zero-Belady grouped prefill cold tail-streaming)
    int cold_pipe_lane_ = 0;
    bool host_promote_ev_armed_ = false;
    bool stream_decode_ev_armed_ = false;
    bool mtp_host_ev_armed_ = false;
    void* d_raw_stage = nullptr;
    uint64_t d_raw_stage_bytes = 0;      // all lanes
    uint64_t d_raw_lane_bytes = 0;       // one lane
    bool raw_lane_armed_[kRawLanes] = {false, false};
    int raw_lane_next_ = 0;
    uint32_t stream_ev_waves_cap_ = 0;   // streamed-wave (ready, free) event pairs created at init
    uint32_t stream_ev_used_ = 0;        // streaming-wave events signalled by the previous grouped prefill call
    std::unique_ptr<ColdReadPool> cold_pool_;
    uint8_t* h_raw_stage = nullptr;
    uint64_t h_raw_stage_bytes = 0;
    bool h_raw_stage_imported = false;
    int h_raw_lanes_ = 1;
    uint64_t h_raw_lane_bytes_ = 0;
    int stage_cap_slots = 0;
    bool use_bcs = false;
    bool bcs_demote_live = false;
    bool gpu_repack_ok = false;

    // Batched slab MoE scratch (covers M <= kSmallRows) and grouped prefill scratch (bounded by block limits).
    static constexpr int kStreamBankSlots = 16;
    int stream_slots = 0; // Tail streaming slots [slab_cap_slots .. slab_cap_slots + stream_slots) for zero-D2H prefill!
    int batched_p_cap_ = 0;
    void* moe_a_g = nullptr;
    void* moe_a_u = nullptr;
    void* moe_gp = nullptr;
    void* moe_up = nullptr;
    void* moe_a_d = nullptr;
    void* moe_yp = nullptr;
    void* moe_tok = nullptr;
    void* moe_pw = nullptr;
    void* moe_ord = nullptr;
    void* moe_pslot = nullptr;
    void* moe_grp = nullptr;
    int32_t* h_moe_tok = nullptr;
    float* h_moe_pw = nullptr;
    int32_t* h_moe_ord = nullptr;
    int32_t* h_moe_slot = nullptr;
    int32_t* h_moe_grp = nullptr;
    void* h_moe_meta = nullptr;
    // Grouped prefill MoE device buffers and host metadata.
    void* pre_q8 = nullptr;
    void* pre_sx = nullptr;
    void* pre_xh = nullptr;
    void* pre_gp = nullptr;
    void* pre_up = nullptr;
    void* pre_a8d = nullptr;
    void* pre_sxd = nullptr;
    void* pre_xhd = nullptr;
    void* pre_a_g = nullptr;
    void* pre_a_u = nullptr;
    void* pre_a_d = nullptr;
    void* pre_wq = nullptr;
    size_t pre_wq_bytes = 0;
    void* pre_tok = nullptr;
    void* pre_pw = nullptr;
    void* pre_ord = nullptr;
    void* pre_tab = nullptr;
    void* pre_tok_h = nullptr;
    void* pre_pw_h = nullptr;
    void* pre_ord_h = nullptr;
    void* pre_tab_h = nullptr;
    size_t pre_tab_cap = 0;
    // Reusable host scratch for flat expert grouping (no per-layer heap churn).
    std::vector<int> moe_cnt_, moe_off_, moe_cur_, moe_flat_, moe_first_;
    std::vector<int> moe_uniq_, moe_hit_, moe_miss_, moe_ordered_;
    std::vector<int> moe_hit_slots_, moe_stream_slots_, moe_miss_slots_;
    std::vector<int> moe_stream_hosts_;
    std::vector<int> moe_pair_pos_, moe_tok_ord_pos_;
    std::vector<int> pre_slot_of_, pre_mark_;
    std::vector<int32_t> pre_old_tok_, pre_old_ord_, pre_tab_vec_;
    std::vector<float> pre_old_pw_;
    std::vector<Dsv41MoeBlockTables> pre_tbs_;
    Dsv41MoePlan pre_plan_;
    std::unordered_set<uint64_t> hit_keys_;
    std::vector<int> stream_h2d_slots_, stream_h2d_hosts_;
    std::vector<int> wave_cold_e_, wave_cold_slots_;
    std::vector<int> pre_wave_b0_, pre_wave_b1_, pre_wave_bank_;
    std::vector<uint8_t> pre_wave_stream_, pre_wave_uses_bank_;
    std::vector<std::vector<uint64_t>> pre_wave_hits_;
    bool exl3_prefill_i8_ = true;
    bool grouped_prefill_ok_ = false;
    // Every sparse layer of this stage runs the grouped prefill path for any router output (uniform expert bitrates
    // and a supported kernel family for every tile row count), so the Compact arena can never fall back to the
    // per-expert path mid-call. Set once in load_all.
    bool compact_prefill_ok_ = false;
    // Expert bitrate cache (per layer, lazy).
    std::vector<std::array<int, 3>> expert_bits_flat_;
    std::vector<uint8_t> expert_bits_built_;

    uint64_t slab_slot_stride = 0;
    uint64_t slab_off_g_w = 0, slab_off_g_aux = 0, slab_off_g_suh_bf16 = 0, slab_off_g_svh = 0;
    uint64_t slab_off_u_w = 0, slab_off_u_aux = 0, slab_off_u_suh_bf16 = 0, slab_off_u_svh = 0;
    uint64_t slab_off_d_w = 0, slab_off_d_aux = 0, slab_off_d_suh_bf16 = 0, slab_off_d_svh = 0;
    uint64_t slab_max_gu_w = 0, slab_max_d_w = 0;
    uint64_t slab_max_gu_aux = 0, slab_max_d_aux = 0;
    int slab_cap_slots = 0;
    int slab_free_cursor = 0;
    int slab_clock_hand = 0;
    uint64_t gpu_dispatch_epoch = 1;
    uint64_t gpu_synced_epoch = 0;
    uint64_t host_bytes = 0;
    uint64_t dev_expert_bytes = 0;
    uint64_t expert_tick = 0;
    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_cold_reads = 0, stat_evictions = 0;
    uint64_t stat_compulsory_cold = 0, stat_repeat_cold = 0;
    uint64_t stat_swaps = 0, stat_vram_displacements = 0, stat_host_displacements = 0, stat_loan_evictions = 0;
    double stat_cold_ms = 0.0, stat_h2d_ms = 0.0;
    bool log_stats = false;
    bool decode128_enable_ = true;
    bool fp8_xmx_enable_ = true;
    bool fp8_grouped_enable_ = true;
    int fp8_xmx_min_m_ = 17;
    int mla_xmx_min_m_ = kGlm5MlaXmxDefaultMinM;
    uint32_t arg_rebind_mask_ = 0;

    // XE_GLM5_PROF=1: wall time per prefill phase. Each phase is bracketed by rt.sync() so the number is the real
    // GPU+host time of that phase; this serializes the pipeline, so totals run slower than an unprofiled call.
    // Only prefill calls (M > kSmallRows) are profiled: decode may run recorded command lists.
    enum Phase : int {
        kPhHcNorm, kPhKda, kPhMlaProj, kPhIndexer, kPhQback, kPhSparseAttn, kPhVproj,
        kPhDense, kPhShared, kPhMoeGrouped, kPhHandoff, kPhCount
    };
    static constexpr const char* kPhaseName[kPhCount] = {
        "mhc+norm", "kda", "mla_proj", "indexer", "mla_qback", "sparse_attn", "mla_vproj+o",
        "dense_mlp", "shared_mlp", "moe_grouped", "stage_handoff"};
    bool prof_ = false;
    double prof_ms_[kPhCount] = {};
    uint64_t prof_calls_[kPhCount] = {};
    uint64_t prof_rows_ = 0;
    std::chrono::steady_clock::time_point prof_t0_;
    bool prof_on(int M) const { return prof_ && M > kSmallRows; }
    void prof_begin(int M) {
        if (!prof_on(M)) return;
        rt.sync();
        prof_t0_ = std::chrono::steady_clock::now();
    }
    void prof_end(Phase ph, int M) {
        if (!prof_on(M)) return;
        rt.sync();
        prof_ms_[ph] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_t0_).count();
        ++prof_calls_[ph];
    }
    void print_phase_profile() const {
        double total = 0.0;
        for (int i = 0; i < kPhCount; ++i) total += prof_ms_[i];
        if (total <= 0.0) return;
        std::fprintf(stderr, "[glm5_next] stage=[%d,%d) prefill phases (XE_GLM5_PROF, serialized): rows=%llu total=%.1f ms (%.1f us/row)\n",
                     lb, le, (unsigned long long)prof_rows_, total,
                     prof_rows_ ? 1000.0 * total / (double)prof_rows_ : 0.0);
        for (int i = 0; i < kPhCount; ++i) {
            if (prof_calls_[i] == 0) continue;
            std::fprintf(stderr, "[glm5_next]   %-14s %9.1f ms  %5.1f%%  calls=%llu  %.3f ms/call\n", kPhaseName[i],
                         prof_ms_[i], 100.0 * prof_ms_[i] / total, (unsigned long long)prof_calls_[i],
                         prof_ms_[i] / (double)prof_calls_[i]);
        }
    }

    explicit Impl(L0Runtime& r, const Glm5NextConfig& c, const Glm5NextOptions& o, int layer_begin, int layer_end)
        : rt(r), cfg(c), opt(o), lb(layer_begin), le(layer_end) {
        ep_size_ = opt.ep_size;
        ep_rank_ = opt.ep_rank;
        ep_peer_ = opt.ep_peer;
        if (ep_size_ != 1 && ep_size_ != 2 && ep_size_ != 4) {
            throw std::runtime_error("Fail-closed: glm5_next --ep must be 1, 2, or 4 (got " + std::to_string(ep_size_) + ")");
        }
        if (ep_size_ > 1) {
            if (ep_rank_ < 0 || ep_rank_ >= ep_size_) {
                throw std::runtime_error("Fail-closed: glm5_next --ep rank out of range (" + std::to_string(ep_rank_) + "/" +
                                         std::to_string(ep_size_) + ")");
            }
            if (cfg.routed_experts < ep_size_) {
                throw std::runtime_error("Fail-closed: glm5_next --ep " + std::to_string(ep_size_) +
                                         " needs at least " + std::to_string(ep_size_) + " routed experts per layer");
            }
            if (cfg.hidden % 256 != 0) {
                throw std::runtime_error("Fail-closed: glm5_next --ep " + std::to_string(ep_size_) +
                                         " needs hidden_size divisible by 256 (got " + std::to_string(cfg.hidden) + ")");
            }
            if (lb != 0 || le != cfg.layers) {
                throw std::runtime_error("Fail-closed: glm5_next --ep " + std::to_string(ep_size_) +
                                         " runs the full layer stack on every rank (got layers [" +
                                         std::to_string(lb) + ", " + std::to_string(le) + "))");
            }
            if (!ep_peer_) {
                throw std::runtime_error("Fail-closed: glm5_next --ep " + std::to_string(ep_size_) +
                                         " requires the pipeline peer coordinator");
            }
        }
        const char* env_s = std::getenv("XE_GLM5_STATS");
        log_stats = env_s && env_s[0] == '1';
        if (const char* pf = std::getenv("XE_GLM5_PROF")) {
            if (pf[0] != '\0') {
                const std::string v(pf);
                if (v == "1") prof_ = true;
                else if (v != "0") throw std::runtime_error("Fail-closed: XE_GLM5_PROF must be 0 or 1 (got '" + v + "')");
            }
        }
        // Speculative verify (SoloSpec, layer-45 MTP) needs rollback(): the session turns opt.rollback on whenever it
        // speculates. XE_GLM5_SOLOSPEC=1 still forces the snapshots; auto and 0 leave the option alone.
        rollback_enabled_ = opt.rollback;
        if (const char* rb = std::getenv("XE_GLM5_SOLOSPEC")) {
            if (rb[0] != '\0') {
                const std::string v(rb);
                if (v == "1") rollback_enabled_ = true;
                else if (v != "0" && v != "auto") {
                    throw std::runtime_error("Fail-closed: XE_GLM5_SOLOSPEC must be auto, 0 or 1 (got '" + v + "')");
                }
            }
        }
        if (const char* dp = std::getenv("XE_GLM5_DECODE_PROMOTE")) {
            if (dp[0] != '\0') {
                const std::string v(dp);
                char* end = nullptr;
                const long n = std::strtol(v.c_str(), &end, 10);
                if (!end || *end != '\0' || n < 0 || n > 16) {
                    throw std::runtime_error("Fail-closed: XE_GLM5_DECODE_PROMOTE must be 0..16 (got '" + v + "')");
                }
                decode_promote_ = (int)n;
            }
        }
        if (const char* mc = std::getenv("XE_GLM5_MTP_CONF")) {
            if (mc[0] != '\0') {
                const std::string v(mc);
                char* end = nullptr;
                const bool ok0 = (v[0] >= '0' && v[0] <= '9') || v[0] == '.';
                const double c = ok0 ? std::strtod(v.c_str(), &end) : -1.0;
                if (!ok0 || !end || *end != '\0' || !(c >= 0.0 && c <= 1.0)) {
                    throw std::runtime_error("Fail-closed: XE_GLM5_MTP_CONF must be in [0, 1] (got '" + v + "')");
                }
                mtp_conf_min_ = (float)c;
            }
        }
        host_tier_mode_ = glm5_parse_inclusive_host_mode(std::getenv("XE_GLM5_INCLUSIVE_HOST"));
        host_tier_ = Glm5HostTierPolicy(host_tier_mode_ == Glm5HostTierMode::Inclusive);
        swap_v2_ = glm5_parse_swap_v2(std::getenv("XE_GLM5_SWAP_V2")) != 0;
        cold_pipe_ = glm5_parse_cold_pipe(std::getenv("XE_GLM5_COLD_PIPE")) != 0;
        cold_stream_ = glm5_parse_cold_stream(std::getenv("XE_GLM5_COLD_STREAM")) != 0;
        cold_uring_ = glm5_parse_binary_switch("XE_GLM5_COLD_IO_URING", std::getenv("XE_GLM5_COLD_IO_URING"), 1) != 0;
        cpu_cold_max_ = exl3_cpu_cold_parse_max("XE_GLM5_CPU_COLD", std::getenv("XE_GLM5_CPU_COLD"), 0);
        mtp_norm_mode_ = glm5_mtp_parse_norm_mode(std::getenv("XE_GLM5_MTP_NORM"));
        mtp_norm_target_ = glm5_mtp_norm_target(mtp_norm_mode_);
        mtp_norm_recurrent_ = glm5_mtp_norm_recurrent(mtp_norm_mode_);
    }

    ~Impl() {
        if (hot_profile_ && hot_profile_dirty_ && !hot_profile_path_.empty()) {
            try {
                save_hot_profile();
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[glm5_next] warning: cannot save hot-expert profile: %s\n", ex.what());
            }
        }
        for (int fd : shard_fd_buf_) if (fd >= 0) ::close(fd);
        shard_fd_buf_.clear();
        xf_direct_reader_.close_all();
        if (prof_) print_phase_profile();
        if (log_stats && (stat_vram_hits || stat_host_hits || stat_cold_reads || host_slot_map.size())) {
            const uint64_t total = stat_vram_hits + stat_host_hits + stat_cold_reads;
            std::fprintf(stderr,
                         "[glm5_next] stage=[%d,%d) expert stats: total=%llu vram_hits=%llu (%.1f%%) "
                         "host_hits=%llu (%.1f%%) cold_reads=%llu (%.1f%%) compulsory_cold=%llu repeat_cold=%llu "
                         "swaps=%llu vram_displacements=%llu host_displacements=%llu loan_evictions=%llu "
                         "evictions=%llu | cold_io=%.1f ms h2d_sync=%.1f ms | bcs=%s gpu_repack=%s "
                         "swap_v2=%s cold_pipe=%s io_uring=%s\n",
                         lb, le, (unsigned long long)total,
                         (unsigned long long)stat_vram_hits, total ? 100.0 * stat_vram_hits / total : 0.0,
                         (unsigned long long)stat_host_hits, total ? 100.0 * stat_host_hits / total : 0.0,
                         (unsigned long long)stat_cold_reads, total ? 100.0 * stat_cold_reads / total : 0.0,
                         (unsigned long long)stat_compulsory_cold, (unsigned long long)stat_repeat_cold,
                         (unsigned long long)stat_swaps, (unsigned long long)stat_vram_displacements,
                         (unsigned long long)stat_host_displacements, (unsigned long long)stat_loan_evictions,
                         (unsigned long long)stat_evictions, stat_cold_ms, stat_h2d_ms,
                         use_bcs ? "on" : "off", gpu_repack_ok ? "on" : "off",
                         swap_v2_ ? "on" : "off", cold_pipe_ ? "on" : "off",
#ifdef DSV41_HAVE_LINUX_IO_URING
                         cold_io_ ? "on" : "off");
#else
                         "off");
#endif
        }
        if (log_stats && cpu_cold_stats_.jobs > 0) {
            std::fprintf(stderr,
                         "[glm5_next] stage=[%d,%d) cpu_cold: jobs=%llu experts=%llu pairs=%llu "
                         "total_cpu=%.1f ms avg_ms_per_exp=%.2f\n",
                         lb, le, (unsigned long long)cpu_cold_stats_.jobs,
                         (unsigned long long)cpu_cold_stats_.expert_tasks,
                         (unsigned long long)cpu_cold_stats_.pair_rows,
                         cpu_cold_stats_.total_cpu_ms,
                         cpu_cold_stats_.expert_tasks ? cpu_cold_stats_.total_cpu_ms / (double)cpu_cold_stats_.expert_tasks : 0.0);
        }
        if (cpu_cold_pool_) {
            cpu_cold_pool_->drain_noexcept();
            cpu_cold_pool_.reset();
        }
        if (use_bcs) rt.sync_bcs();
        rt.sync();
        if (h_x_cpu_) { rt.free_host(h_x_cpu_); h_x_cpu_ = nullptr; }
        if (h_cpu_acc_) { rt.free_host(h_cpu_acc_); h_cpu_acc_ = nullptr; }
        if (d_cpu_acc_) { rt.free_device(d_cpu_acc_, d_cpu_acc_bytes_); d_cpu_acc_ = nullptr; d_cpu_acc_bytes_ = 0; }
        if (xf_h16_) { rt.free_device(xf_h16_, xf_h16_bytes_); xf_h16_ = nullptr; xf_h16_bytes_ = 0; }
        if (xf_a8_) { rt.free_device(xf_a8_, xf_a8_bytes_); xf_a8_ = nullptr; xf_a8_bytes_ = 0; }
        if (xf_sx_) { rt.free_device(xf_sx_, xf_sx_bytes_); xf_sx_ = nullptr; xf_sx_bytes_ = 0; }
        if (xf_strip_) { rt.free_device(xf_strip_, xf_strip_bytes_); xf_strip_ = nullptr; xf_strip_bytes_ = 0; }
        if (router_pool) {
            if (router_ev) zeEventDestroy(router_ev);
            if (router_ev_spare) zeEventDestroy(router_ev_spare);
            zeEventPoolDestroy(router_pool);
            router_pool = nullptr;
            router_ev = nullptr;
            router_ev_spare = nullptr;
        }
        auto free_host_buf = [&](void*& p) {
            if (p) { rt.free_host(p); p = nullptr; }
        };
        free_host_buf(ids_host);
        free_host_buf(pos_host_pinned);
        free_host_buf(route_ids_h);
        free_host_buf(route_w_h);
        free_host_buf(logits_host);
        free_host_buf(mtp_argmax_host_);
        free_host_buf(topk64_host_);
        if (d_ep_recv_) { rt.free_device(d_ep_recv_, ep_recv_bytes_); d_ep_recv_ = nullptr; }
        if (d_ep_flags_) { rt.free_device(d_ep_flags_, 64); d_ep_flags_ = nullptr; }
        if (d_ep_sync_) { rt.free_device(d_ep_sync_, 256); d_ep_sync_ = nullptr; }
        if (d_ep_peer_bufs_) { rt.free_device(d_ep_peer_bufs_, 2 * sizeof(uint64_t)); d_ep_peer_bufs_ = nullptr; }
        if (d_ep_peer_flags_) { rt.free_device(d_ep_peer_flags_, 2 * sizeof(uint64_t)); d_ep_peer_flags_ = nullptr; }
        if (h_ep_host_) { rt.free_host(h_ep_host_); h_ep_host_ = nullptr; }
        free_host_buf(pre_tok_h);
        free_host_buf(pre_pw_h);
        free_host_buf(pre_ord_h);
        free_host_buf(pre_tab_h);
        for (int i = 0; i < 2; ++i) {
            if (h_embed_stage_[i]) { rt.free_host(h_embed_stage_[i]); h_embed_stage_[i] = nullptr; }
            embed_ev_armed_[i] = false;
        }
        if (embed_ev_pool_) {
            for (int i = 0; i < 2; ++i) {
                if (embed_ev_[i]) { zeEventDestroy(embed_ev_[i]); embed_ev_[i] = nullptr; }
            }
            zeEventPoolDestroy(embed_ev_pool_);
            embed_ev_pool_ = nullptr;
        }
        if (d_embed_stage_) { rt.free_device(d_embed_stage_, (size_t)kEmbedHostStrip * (size_t)cfg.hidden * 2u); d_embed_stage_ = nullptr; }
        if (d_embed_seq_ids_) { rt.free_device(d_embed_seq_ids_, (size_t)kEmbedHostStrip * 4u); d_embed_seq_ids_ = nullptr; }
        if (mtp_argmax_dev_) { rt.free_device(mtp_argmax_dev_, 64); mtp_argmax_dev_ = nullptr; }
        const size_t tk_part_elems = (size_t)kMaxVerify * (size_t)Glm5Top64Packed::kChunks * (size_t)Glm5Top64Packed::K;
        const size_t tk_chunk_elems = (size_t)kMaxVerify * (size_t)Glm5Top64Packed::kChunks;
        if (topk64_part_val_) { rt.free_device(topk64_part_val_, tk_part_elems * 4u); topk64_part_val_ = nullptr; }
        if (topk64_part_idx_) { rt.free_device(topk64_part_idx_, tk_part_elems * 4u); topk64_part_idx_ = nullptr; }
        if (topk64_part_cmax_) { rt.free_device(topk64_part_cmax_, tk_chunk_elems * 4u); topk64_part_cmax_ = nullptr; }
        if (topk64_part_mass_) { rt.free_device(topk64_part_mass_, tk_chunk_elems * 4u); topk64_part_mass_ = nullptr; }
        if (topk64_part_nan_) { rt.free_device(topk64_part_nan_, tk_chunk_elems * 4u); topk64_part_nan_ = nullptr; }
        if (topk64_dev_) { rt.free_device(topk64_dev_, (size_t)kMaxVerify * sizeof(Glm5Top64Packed)); topk64_dev_ = nullptr; }
        if (sa_mid_o) { rt.free_device(sa_mid_o, sa_mid_o_bytes); sa_mid_o = nullptr; sa_mid_o_bytes = 0; }
        if (sa_mid_ml) { rt.free_device(sa_mid_ml, sa_mid_ml_bytes); sa_mid_ml = nullptr; sa_mid_ml_bytes = 0; }
        if (lmhead_tmp) { rt.free_device(lmhead_tmp, lmhead_tmp_elems * 2); lmhead_tmp = nullptr; lmhead_tmp_elems = 0; }
        for (auto& a : scratch_allocs_) {
            if (a.p && !a.loaned) {
                rt.free_device(a.p, a.bytes);
                // Prevent L0Runtime KernelDispatchCache stale GraphicsAllocation* UAF across USM VA reuse
                // when L0Runtime::free_device does not flush kernel_dispatch_cache_.
                rt.arg_cache_enabled_ = false;
                arg_rebind_mask_ = 0x7u;
            }
        }
        scratch_allocs_.clear();
        if (h_moe_meta) { rt.free_host(h_moe_meta); h_moe_meta = nullptr; }
        if (h_raw_stage) {
            if (h_raw_stage_imported) rt.free_imported_host(h_raw_stage, (size_t)h_raw_stage_bytes);
            else rt.free_host(h_raw_stage);
            h_raw_stage = nullptr;
        }
        for (uint8_t* hc : host_chunks) {
            if (hc) rt.free_host(hc);
        }
        host_chunks.clear();
        if (d_raw_stage) { rt.free_device(d_raw_stage, (size_t)d_raw_stage_bytes); d_raw_stage = nullptr; }
        if (d_demote_stage) { rt.free_device(d_demote_stage, (size_t)d_demote_stage_bytes); d_demote_stage = nullptr; }
        if (expert_slab) { rt.free_device(expert_slab, (size_t)expert_slab_bytes); expert_slab = nullptr; }
        free_mtp();
    }

    void load_kernels() {
        auto kg = [&](const char* n) { return rt.get_kernel(mod_glm, n); };
        auto kg128 = [&](const char* n) {
            return (decode128_enable_ && mod_glm128) ? rt.get_kernel(mod_glm128, n) : rt.get_kernel(mod_glm, n);
        };
        auto kd = [&](const char* n) { return rt.get_kernel(mod_ds, n); };
        auto kd128 = [&](const char* n) {
            return (decode128_enable_ && mod_ds128) ? rt.get_kernel(mod_ds128, n) : rt.get_kernel(mod_ds, n);
        };
        auto kdt = [&](const char* n) { return rt.try_get_kernel(mod_ds, n); };
        auto kg_try = [&](const char* n) { return mod_glm ? rt.try_get_kernel(mod_glm, n) : nullptr; };
        auto kg128_try = [&](const char* n) {
            ze_kernel_handle_t h = (decode128_enable_ && mod_glm128) ? rt.try_get_kernel(mod_glm128, n) : nullptr;
            return h ? h : kg_try(n);
        };
        auto kd128_try = [&](const char* n) {
            ze_kernel_handle_t h = (decode128_enable_ && mod_ds128) ? rt.try_get_kernel(mod_ds128, n) : nullptr;
            return h ? h : kdt(n);
        };
        k_.bf16_linear_xmx = kd("dsv41_bf16_linear_xmx");
        k_.bf16_linear_xmx_blk = kdt("dsv41_bf16_linear_xmx_blk");
        k_.bf16_linear_r4 = kd128("dsv41_bf16_linear_r4");
        k_.bf16_to_f32 = kd128("dsv41_bf16_to_f32");
        k_.fp8_linear_small = kg128("glm5_fp8w128_linear_bf16");
        k_.fp8_linear = kg("glm5_fp8w128_linear_bf16");
        k_.fp8_xmx = kg128_try("glm5_fp8w128_xmx_bf16");
        k_.fp8_xmx_512 = kg_try("glm5_fp8w128_xmx_bf16_512");
        k_.fp8_xmx_grouped = kg128_try("glm5_fp8w128_xmx_grouped_bf16");
        k_.gather_rows = kd128("dsv41_gather_rows_bf16");
        k_.moe_accum_pair_rows = kg128_try("glm5_moe_accum_pair_rows_bf16");
        k_.router_topk_small = kg128("glm5_router_topk_sigmoid");
        k_.router_topk = kg("glm5_router_topk_sigmoid");
        k_.router_topk_par_small = kg128_try("glm5_router_topk_sigmoid_par");
        k_.router_topk_par = kg_try("glm5_router_topk_sigmoid_par");
        k_.swiglu_rot_actq = kd128_try("dsv41_moe_swiglu_rot_actq_slab");
        k_.hc_mix_small = kd128("dsv41_hc_mix_sinkhorn");
        k_.hc_mix = kd("dsv41_hc_mix_sinkhorn");
        k_.hc_mix_x4_small = kd128("dsv41_hc_mix_sinkhorn_x4");
        k_.hc_mix_x4 = kd("dsv41_hc_mix_sinkhorn_x4");
        // Prefill-only kernels of the 256-GRF build; an older kernel pack simply leaves them null.
        k_.hc_fn_split = kg_try("glm5_hc_fn_split");
        k_.hc_mix_xmx = kg_try("glm5_hc_mix_xmx");
        k_.hc_sinkhorn = kg_try("glm5_hc_sinkhorn");
        k_.hc_pre_small = kd128("dsv41_hc_pre");
        k_.hc_pre = kd("dsv41_hc_pre");
        k_.hc_post_small = kd128("dsv41_hc_post");
        k_.hc_post = kd("dsv41_hc_post");
        k_.rmsnorm_small = kd128("dsv41_rmsnorm_bf16");
        k_.rmsnorm = kd("dsv41_rmsnorm_bf16");
        k_.swiglu_small = kd128("dsv41_swiglu");
        k_.swiglu = kd("dsv41_swiglu");
        k_.moe_swiglu_rot_slab = kd128("dsv41_moe_swiglu_rot_slab");
        k_.moe_accum_block = kd128("dsv41_moe_accum_block_bf16");
        k_.moe_finish_bf16 = kd128("dsv41_moe_finish_bf16");
        k_.moe_combine = kd128("dsv41_moe_combine");
        k_.moe_combine_f32 = kd128_try("dsv41_moe_combine_f32");
        k_.ep_reduce = kd128_try("dsv41_ep2_reduce_f32");
        if (ep_size_ > 1) {
            // Zero-new-kernel --ep 2: reuse the four silicon-verified DeepSeek-V4.1 EP kernels from the same pack.
            k_.ep_ar_small = kd128_try("dsv41_ep2_ar_small_f32");
            k_.ep_barrier = kd128_try("dsv41_ep2_barrier_peer");
            need(k_.moe_combine_f32 && k_.ep_ar_small && k_.ep_barrier && k_.ep_reduce,
                 "--ep 2 needs kernels dsv41_moe_combine_f32, dsv41_ep2_ar_small_f32, dsv41_ep2_barrier_peer and "
                 "dsv41_ep2_reduce_f32 (rebuild the kernel pack with kernels/build_all.sh)");
        }
        k_.moe_acc_expert = kg128("glm5_moe_acc_expert_bf16");
        k_.moe_finish_shared = kg128("glm5_moe_finish_shared_bf16");
        k_.kda_conv_silu_small = kg128("glm5_kda_conv_silu_bf16");
        k_.kda_conv_silu = kg("glm5_kda_conv_silu_bf16");
        k_.kda_conv_commit_small = kg128("glm5_kda_conv_commit_bf16");
        k_.kda_conv_commit = kg("glm5_kda_conv_commit_bf16");
        k_.kda_step_small = kg128("glm5_kda_step_f32");
        k_.kda_step = kg("glm5_kda_step_f32");
        k_.kda_prep_small = kg128_try("glm5_kda_prep_f32");
        k_.kda_prep = kg_try("glm5_kda_prep_f32");
        k_.kda_step_prepped_small = kg128_try("glm5_kda_step_prepped_f32");
        k_.kda_step_prepped = kg_try("glm5_kda_step_prepped_f32");
        k_.kda_step_nobar_small = kg128_try("glm5_kda_step_nobar_f32");
        k_.kda_step_nobar = kg_try("glm5_kda_step_nobar_f32");
        k_.kda_chunk_prep = kg_try("glm5_kda_chunk_prep");
        k_.kda_chunk_recur = kg_try("glm5_kda_chunk_recur");
        k_.kda_norm_gate_small = kg128("glm5_kda_norm_gate_bf16");
        k_.kda_norm_gate = kg("glm5_kda_norm_gate_bf16");
        k_.index_compress4 = kg128("glm5_index_compress4_bf16");
        k_.layernorm = kg128("glm5_layernorm_bf16");
        k_.index_expand4 = kg128("glm5_index_expand4_bf16");
        k_.mla_qback_small = kg128("glm5_mla_qback_bf16");
        k_.mla_qback = kg("glm5_mla_qback_bf16");
        k_.mla_vproj_small = kg128("glm5_mla_vproj_bf16");
        k_.mla_vproj = kg("glm5_mla_vproj_bf16");
        k_.mla_qback_xmx = kg128_try("glm5_mla_qback_xmx_bf16");
        k_.mla_vproj_xmx = kg128_try("glm5_mla_vproj_xmx_bf16");
        k_.mla_qback_vnni = kg128_try("glm5_mla_qback_vnni_bf16");
        k_.mla_vproj_vnni = kg128_try("glm5_mla_vproj_vnni_bf16");
        static const char* kHcSplitP1Name = "dsv41_hc_mix_split_p1";
        static const char* kHcSplitP2Name = "dsv41_hc_mix_split_p2";
        k_.hc_mix_split_p1 = kd128_try(kHcSplitP1Name);
        k_.hc_mix_split_p2 = kd128_try(kHcSplitP2Name);
        k_.hc_mean_small = kg128("glm5_hc_mean_bf16");
        k_.hc_mean = kg("glm5_hc_mean_bf16");
        k_.embed_expand = kd128("dsv41_embed_expand");
        k_.indexer_score = kd128("dsv41_indexer_score");
        k_.ix_q_tiles = kd128_try("dsv41_ix_q_tiles");
        k_.indexer_score_xmx = kd128_try("dsv41_indexer_score_xmx");
        k_.topk_sorted = kd128("dsv41_topk_sorted");
        k_.exl3_repack_expert = kd128_try("dsv41_exl3_repack_expert");
        k_.argmax_rows = kd128_try("dsv41_argmax_rows");
        k_.topk64_s1 = kg128_try("glm5_topk64_mass_s1");
        k_.topk64_s2 = kg128_try("glm5_topk64_mass_s2");
        ze_module_handle_t ds128 = mod_ds128 ? mod_ds128 : mod_ds;
        k_.sparse_attn = rt.try_get_kernel(ds128, "dsv41_sparse_attn");
        if (!k_.sparse_attn) k_.sparse_attn = rt.get_kernel(ds128, "dsv41_sparse_attn");
        if (mod_ds128) k_.sparse_attn32 = rt.try_get_kernel(mod_ds, "dsv41_sparse_attn");
    }

    static uint64_t expert_key(int layer, int e, int E) { return (uint64_t)layer * (uint64_t)E + (uint64_t)e; }
    static uint64_t align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

    int ts_layer_ = -1;
    void project(const char* name, const G5Linear& w, const void* x, void* y, int M, bool out_f32 = false) {
        rt.ts_project(M, ts_layer_, name, [&] { return w.bytes; },
                      [&] { launch_linear(w, x, y, M, out_f32); });
    }

    void launch_linear(const G5Linear& l, const void* x, void* y, int M, bool out_f32 = false) {
        need(M >= 1 && M <= kMaxPrefill, "internal linear row count outside 1.." + std::to_string(kMaxPrefill));
        if (l.kind == G5Linear::Kind::BF16) {
            if (M >= 32 && (l.K % 32 == 0) && l.N >= 128 && k_.bf16_linear_xmx_blk != nullptr) {
                const int mg = (M + 31) / 32, ng = (l.N + 127) / 128;
                rt.launch(k_.bf16_linear_xmx_blk, (uint32_t)(mg * ng), 1u, 1u, 128u, 1u, 1u,
                          x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
            } else if (M >= 8 && (l.K % 16 == 0)) {
                rt.launch(k_.bf16_linear_xmx, (uint32_t)((l.N + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                          128u, 1u, 1u, x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
            } else {
                rt.launch(k_.bf16_linear_r4, (uint32_t)((l.N + 15) / 16), (uint32_t)((M + 7) / 8), 1u,
                          64u, 1u, 1u, x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
            }
        } else if (l.kind == G5Linear::Kind::FP8) {
            if (fp8_xmx_enable_ && k_.fp8_xmx_512 != nullptr && M >= 128 && M >= fp8_xmx_min_m_ &&
                (l.K % 64) == 0 && (((uintptr_t)x & 63u) == 0) && (((uintptr_t)l.w & 63u) == 0)) {
                rt.launch(k_.fp8_xmx_512, (uint32_t)((l.N + 127) / 128), (uint32_t)((M + 255) / 256), 1u,
                          512u, 1u, 1u, x, l.w, l.scales, y, M, l.N, l.K, out_f32 ? 1 : 0);
            } else if (fp8_xmx_enable_ && k_.fp8_xmx != nullptr && M >= fp8_xmx_min_m_) {
                rt.launch(k_.fp8_xmx, (uint32_t)((l.N + 63) / 64), (uint32_t)((M + 31) / 32), 1u,
                          128u, 1u, 1u, x, l.w, l.scales, y, M, l.N, l.K, out_f32 ? 1 : 0);
            } else {
                need(!out_f32, "FP8 linear helper currently outputs BF16");
                rt.launch(M <= 16 ? k_.fp8_linear_small : k_.fp8_linear,
                          (uint32_t)((l.N + 7) / 8), (uint32_t)M, 1u, 128u, 1u, 1u, x, l.w, l.scales, y, M, l.N, l.K, 0);
            }
        } else if (l.kind == G5Linear::Kind::EXL3) {
            const int slot = exl3_bits2_index(l.bits2);
            need(slot >= 0, "missing EXL3 decode kernel bits2=" + std::to_string(l.bits2));
            need((size_t)M * (size_t)l.K <= exl3_a_elems, "EXL3 activation scratch overflow K=" + std::to_string(l.K));
            if (!out_f32 && exl3_dp_enable_ && exk.dp_dense_ok && exl3_dp_strip_buf != nullptr &&
                exl3_dp_shape_ok(l.N, l.K)) {
                const Exl3PrefillDtype pol = exl3_prefill_i8_ ? Exl3PrefillDtype::Int8 : Exl3PrefillDtype::Fp16;
                const Exl3DpPath dp_path = exl3_dp_choose(pol, true, l.bits2, M, l.N, l.K, false);
                if (dp_path == Exl3DpPath::StripInt8 || dp_path == Exl3DpPath::StripFp16) {
                    Exl3DpScratch s{};
                    s.strip = exl3_dp_strip_buf;
                    if (dp_path == Exl3DpPath::StripInt8) {
                        s.a_i8 = exl3_xi8;
                        s.sx = exl3_sx;
                        s.xhat = exl3_xhat;
                        need(s.a_i8 != nullptr && s.sx != nullptr && s.xhat != nullptr,
                             "EXL3 INT8 strip scratch missing");
                    } else {
                        s.a_f16 = exl3_a;
                    }
                    Exl3DpPart p{};
                    p.x = x;
                    p.suh = l.suh;
                    p.w_pack = l.pack;
                    p.svh = l.svh;
                    p.out = y;
                    p.M = M;
                    p.N = l.N;
                    p.K = l.K;
                    p.bits2 = l.bits2;
                    p.ldc = l.N;
                    p.col_off = 0;
                    p.apply_h128 = 1;
                    p.prep_done = false;
                    exl3_dp_launch_part(rt, exk.dp_dense, s, dp_path, p);
                    return;
                }
            }
            if (!out_f32 && M >= 32 && exk.in_i8 != nullptr && exk.pre_i8[(size_t)slot] != nullptr && exl3_xi8 != nullptr) {
                rt.launch(exk.in_i8, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                          const_cast<void*>(x), l.suh, exl3_xi8, exl3_sx, exl3_xhat, M, l.K);
                rt.launch(exk.pre_i8[(size_t)slot], (uint32_t)((l.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                          128u, 1u, 1u, exl3_xi8, exl3_sx, exl3_xhat, l.pack, l.svh, y, M, l.N, l.K, 1);
                return;
            }
            if (!out_f32 && M >= 16 && exk.pre_f16[(size_t)slot] != nullptr) {
                rt.launch(exk.input_had128, (uint32_t)(l.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                          const_cast<void*>(x), l.suh, exl3_a, M, l.K);
                rt.launch(exk.pre_f16[(size_t)slot], (uint32_t)((l.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                          128u, 1u, 1u, exl3_a, l.pack, l.svh, y, M, l.N, l.K, 1);
                return;
            }
            for (int r0 = 0; r0 < M; r0 += 16) {
                const int rows = std::min(16, M - r0);
                const void* xr = (const uint8_t*)x + (size_t)r0 * l.K * 2;
                void* yr = out_f32 ? (void*)((float*)y + (size_t)r0 * l.N)
                                   : (void*)((uint16_t*)y + (size_t)r0 * l.N);
                rt.launch(exk.input_had128, (uint32_t)(l.K / 128), (uint32_t)rows, 1u, 16u, 1u, 1u,
                          const_cast<void*>(xr), l.suh, exl3_a, rows, l.K);
                if (out_f32) {
                    if (exk.lmhead_dec[(size_t)slot] != nullptr) {
                        exl3_dense_dec_launch(rt, exk.sk, exk.lmhead_dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh,
                                              yr, rows, l.N, l.K, 1, true);
                    } else {
                        need((size_t)rows * (size_t)l.N <= lmhead_tmp_elems,
                             "EXL3 fp32 output scratch overflow N=" + std::to_string(l.N));
                        exl3_dense_dec_launch(rt, exk.sk, exk.dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh,
                                              lmhead_tmp, rows, l.N, l.K, 1, false);
                        const int tot = rows * l.N;
                        rt.launch(k_.bf16_to_f32, (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                                  lmhead_tmp, yr, tot);
                    }
                } else {
                    exl3_dense_dec_launch(rt, exk.sk, exk.dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh, yr,
                                          rows, l.N, l.K, 1, false);
                }
            }
        } else if (l.kind == G5Linear::Kind::XeFitqV4) {
            need(l.xf != nullptr && l.xf->valid(), "XeFITQ v4.1 linear is not loaded");
            const XeFitqV4Linear& lin = *l.xf;
            need(lin.hdr.n_pad > 0u && lin.hdr.k_pad > 0u && lin.d_suh_bf16 != nullptr,
                 "XeFITQ v4.1 linear header/d_suh_bf16 not initialized");
            const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
            const int k_pad = static_cast<int>(lin.hdr.k_pad);
            const int n_pad = static_cast<int>(lin.hdr.n_pad);
            const int max_rows = std::max(1, static_cast<int>(xf_a8_bytes_ / std::max<size_t>(1u, static_cast<size_t>(k_pad))));
            const int row_step = out_f32 ? std::min(16, max_rows) : max_rows;
            const int use_suh = (lin.d_suh_bf16 != nullptr) ? 1 : 0;
            for (int r0 = 0; r0 < M; r0 += row_step) {
                const int rows = std::min(row_step, M - r0);
                const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(r0) * static_cast<size_t>(l.K) * 2u;
                void* yr_bf16 = out_f32
                    ? lmhead_tmp
                    : static_cast<void*>(static_cast<uint16_t*>(y) + static_cast<size_t>(r0) * static_cast<size_t>(l.N));
                if (out_f32) {
                    need(static_cast<size_t>(rows) * static_cast<size_t>(n_pad) <= lmhead_tmp_elems,
                         "XeFITQ fp32 output scratch overflow N=" + std::to_string(l.N));
                }
                const XeFitqV4Route route = select_xefitq_v4_route(rows, lin.hdr, xefitq_prefill_policy_,
                                                                   /*is_gemma4_12b=*/false, env);
                if (route == XeFitqV4Route::DecodeM1) {
                    xefitq_v4_launch_decode_m1_fused(rt, xefitq_kernels_, lin, xr, lin.d_suh_bf16, use_suh,
                                                     yr_bf16, xf_strip_, xf_strip_bytes_);
                } else if (route == XeFitqV4Route::ExactFp16) {
                    xefitq_v4_launch_prefill_fp16_exact(
                        rt, xefitq_kernels_, lin, xr, lin.d_suh_bf16, xf_h16_, xf_strip_,
                        xf_strip_bytes_, nullptr, yr_bf16, rows, l.N, 0, use_suh);
                } else {
                    const bool use_h128 = (lin.h_in == XeFitqV4HMode::H128);
                    xefitq_v4_launch_prefill_actq(rt, xefitq_kernels_, xr, lin.d_suh_bf16, xf_a8_, xf_sx_,
                                                  rows, k_pad, use_h128, use_suh);
                    if (route == XeFitqV4Route::VerifyXmxM2_16) {
                        xefitq_v4_launch_verify_m2_16(rt, xefitq_kernels_, lin, xf_a8_, xf_sx_, yr_bf16, rows);
                    } else {
                        xefitq_v4_launch_prefill_linear(
                            rt, xefitq_kernels_, lin, xf_a8_, xf_sx_, xf_strip_, xf_strip_bytes_,
                            nullptr, yr_bf16, rows, l.N, 0, xefitq_prefill_policy_,
                            /*is_gemma4_12b=*/false, env, [&]() {
                                xefitq_v4_launch_prefill_fp16_exact(
                                    rt, xefitq_kernels_, lin, xr, lin.d_suh_bf16, xf_h16_, xf_strip_,
                                    xf_strip_bytes_, nullptr, yr_bf16, rows, l.N, 0, use_suh);
                            });
                    }
                }
                if (out_f32) {
                    float* yr_f32 = static_cast<float*>(y) + static_cast<size_t>(r0) * static_cast<size_t>(l.N);
                    const int tot = rows * l.N;
                    rt.launch(k_.bf16_to_f32, (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                              lmhead_tmp, yr_f32, tot);
                }
            }
        } else {
            throw std::runtime_error("Fail-closed glm5_next: launching an unloaded linear");
        }
    }

    void launch_router(const void* x, void* logits_f32, int M, const LayerW& lw) {
        const int E = cfg.routed_experts;
        if (M >= 32 && (cfg.hidden % 32 == 0) && E >= 128 && k_.bf16_linear_xmx_blk != nullptr) {
            const int mg = (M + 31) / 32, ng = (E + 127) / 128;
            rt.launch(k_.bf16_linear_xmx_blk, (uint32_t)(mg * ng), 1u, 1u, 128u, 1u, 1u,
                      x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        } else if (M >= 8 && (cfg.hidden % 16 == 0)) {
            rt.launch(k_.bf16_linear_xmx, (uint32_t)((E + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                      128u, 1u, 1u, x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        } else {
            rt.launch(k_.bf16_linear_r4, (uint32_t)((E + 15) / 16), (uint32_t)((M + 7) / 8), 1u,
                      64u, 1u, 1u, x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        }
        static const bool topk_par = []() {
            const char* e = std::getenv("XE_GLM5_TOPK_PAR");
            if (!e || !*e) return true;
            const std::string s(e);
            if (s == "0" || s == "off" || s == "false") return false;
            if (s == "1" || s == "on" || s == "true") return true;
            throw std::runtime_error("Fail-closed: XE_GLM5_TOPK_PAR must be 0 or 1 (got '" + s + "')");
        }();
        const ze_kernel_handle_t tk = (topk_par && k_.router_topk_par_small && k_.router_topk_par && E <= 512)
            ? (M <= 16 ? k_.router_topk_par_small : k_.router_topk_par)
            : (M <= 16 ? k_.router_topk_small : k_.router_topk);
        rt.launch(tk,
                  (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  logits_f32, lw.mlp.router_bias, route_ids, route_w, M, E, cfg.experts_per_token,
                  cfg.routed_scaling_factor, 1);
    }

    // ------------------------------------------------------------------------------------------------------------
    // Pure Expert Parallelism (--ep 2): ownership, peer allocation and routed-MoE FP32 AllReduce.
    // ------------------------------------------------------------------------------------------------------------
    void setup_ep_alloc() {
        if (ep_size_ <= 1) return;
        if (ep_size_ != 2) {
            throw std::runtime_error("Fail-closed: glm5_next runtime P2P EP alloc currently supports ep_size=2 only (got " +
                                     std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
        }
        if (!ep_peer_) throw std::runtime_error("Fail-closed: glm5_next --ep 2 setup without peer coordinator");
        const int slot_rows = std::max(kDsv41EpSmallMaxRows, kDsv41EpArTileRows);
        ep_slot_elems_ = (size_t)slot_rows * (size_t)cfg.hidden;
        ep_recv_bytes_ = 2u * ep_slot_elems_ * sizeof(float);
        ep_host_bytes_ = ep_slot_elems_ * sizeof(float);
        if (ep_peer_->p2p) {
            d_ep_recv_ = rt.alloc_device_peer(ep_recv_bytes_, 4096);
            d_ep_flags_ = rt.alloc_device_peer(64, 64);
            d_ep_sync_ = rt.alloc_device_peer(256, 64);
            d_ep_peer_bufs_ = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
            d_ep_peer_flags_ = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
            rt.memset_zero(d_ep_sync_, 256);
            rt.memset_zero(d_ep_flags_, 64);
            ze_kernel_indirect_access_flags_t ind = ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
                                                    ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                                                    ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
            for (ze_kernel_handle_t k : {k_.ep_ar_small, k_.ep_barrier}) {
                ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(glm5 ep)");
            }
            rt.sync();
        } else {
            h_ep_host_ = static_cast<uint8_t*>(rt.alloc_host(ep_host_bytes_, 4096));
        }
        ep_peer_->publish_rank(ep_rank_, ep_peer_->p2p ? d_ep_recv_ : nullptr, ep_peer_->p2p ? d_ep_flags_ : nullptr,
                              ep_peer_->p2p ? nullptr : static_cast<void*>(h_ep_host_), ep_recv_bytes_, slot_rows,
                              ep_slot_elems_, ep_size_);
    }

    void link_ep_peers() {
        if (ep_size_ <= 1) return;
        if (ep_size_ != 2) {
            throw std::runtime_error("Fail-closed: glm5_next runtime P2P EP link currently supports ep_size=2 only (got " +
                                     std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
        }
        if (!ep_peer_) throw std::runtime_error("Fail-closed: glm5_next --ep 2 link without peer coordinator");
        if (!ep_peer_->p2p) {
            if (!h_ep_host_ || !ep_peer_->rank_host[1 - ep_rank_]) {
                throw std::runtime_error("Fail-closed: glm5_next --ep 2 host fallback buffer missing");
            }
            ep_peer_->mark_linked(ep_rank_);
            return;
        }
        if (!ep_peer_->rank_recv[0] || !ep_peer_->rank_recv[1] || !ep_peer_->rank_flags[0] || !ep_peer_->rank_flags[1]) {
            throw std::runtime_error("Fail-closed: glm5_next --ep 2 peer buffers were not published by both ranks");
        }
        const uint64_t bufs[2] = {reinterpret_cast<uint64_t>(ep_peer_->rank_recv[0]),
                                  reinterpret_cast<uint64_t>(ep_peer_->rank_recv[1])};
        const uint64_t flags[2] = {reinterpret_cast<uint64_t>(ep_peer_->rank_flags[0]),
                                   reinterpret_cast<uint64_t>(ep_peer_->rank_flags[1])};
        rt.h2d(d_ep_peer_bufs_, bufs, sizeof(bufs));
        rt.h2d(d_ep_peer_flags_, flags, sizeof(flags));
        rt.sync();
        ep_peer_recv_ = ep_peer_->rank_recv[1 - ep_rank_];
        const size_t rb = ep_peer_->recv_bytes ? ep_peer_->recv_bytes : ep_recv_bytes_;
        for (int r = 0; r < 2; ++r) {
            ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, ep_peer_->rank_recv[r], rb),
                     "zeContextMakeMemoryResident(glm5 ep recv)");
            ze_check(zeContextMakeMemoryResident(rt.context_, rt.device_, ep_peer_->rank_flags[r], 64),
                     "zeContextMakeMemoryResident(glm5 ep flags)");
        }
        ep_peer_->mark_linked(ep_rank_);
    }

    // out = BF16(acc + bf16(shared)), identical on both ranks once acc holds the ordered FP32 sum.
    void ep_finish_moe(void* acc, const void* shared, void* out, int M) {
        const int H = cfg.hidden;
        rt.launch(k_.moe_finish_shared, (uint32_t)(((size_t)M * (size_t)H + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                  acc, shared, out, M * H);
    }

    // FP32 AllReduce of the local routed-MoE partial [M, H], then add the shared expert once and round to BF16.
    // S <= 32 rows: one peer-store kernel; larger prefill calls: tiled d2d + barrier + reduce kernels; host-USM
    // staging fallback when peer access is unavailable (or XE_PP_NO_P2P=1).
    void ep_allreduce_routed(void* acc, const void* shared, void* out, int M) {
        if (ep_size_ <= 1) {
            ep_finish_moe(acc, shared, out, M);
            return;
        }
        if (M <= 0) return;
        if (ep_size_ != 2) {
            throw std::runtime_error("Fail-closed: glm5_next runtime P2P EP AllReduce currently supports ep_size=2 only (got " +
                                     std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
        }
        if (!ep_peer_) throw std::runtime_error("Fail-closed: glm5_next --ep 2 AllReduce without peer coordinator");
        const int H = cfg.hidden;
        if (ep_peer_->p2p) {
            // Align both CPU workers after their independent host/NVMe residency work so neither GPU enters the P2P
            // spin-wait while the peer is still stalled on cold expert uploads.
            ep_peer_->host_barrier(2);
        }
        if (!ep_peer_->p2p) {
            if (!h_ep_host_ || !ep_peer_->rank_host[1 - ep_rank_]) {
                throw std::runtime_error("Fail-closed: glm5_next --ep 2 host fallback buffer missing");
            }
            void* peer_host = ep_peer_->rank_host[1 - ep_rank_];
            for (int r0 = 0; r0 < M; r0 += kDsv41EpArTileRows) {
                const int tr = std::min(kDsv41EpArTileRows, M - r0);
                const size_t bytes = (size_t)tr * (size_t)H * sizeof(float);
                const size_t n = (size_t)tr * (size_t)H;
                rt.d2h(h_ep_host_, static_cast<uint8_t*>(acc) + (size_t)r0 * (size_t)H * 4, bytes);
                rt.sync();
                ep_peer_->host_barrier(2);
                float* own = reinterpret_cast<float*>(h_ep_host_);
                const float* peer = reinterpret_cast<const float*>(peer_host);
                if (ep_rank_ == 0) for (size_t i = 0; i < n; ++i) own[i] = own[i] + peer[i];
                else for (size_t i = 0; i < n; ++i) own[i] = peer[i] + own[i];
                ep_peer_->host_barrier(2);
                rt.h2d(static_cast<uint8_t*>(acc) + (size_t)r0 * (size_t)H * 4, h_ep_host_, bytes);
            }
            ep_finish_moe(acc, shared, out, M);
            return;
        }
        if (!d_ep_recv_ || !ep_peer_recv_ || !d_ep_sync_ || !d_ep_peer_bufs_ || !d_ep_peer_flags_) {
            throw std::runtime_error("Fail-closed: glm5_next --ep 2 peer buffers are not linked");
        }
        if (M <= kDsv41EpSmallMaxRows) {
            ++ep_epoch_;
            rt.launch(k_.ep_ar_small, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                      reinterpret_cast<float*>(acc), d_ep_peer_bufs_, d_ep_peer_flags_,
                      reinterpret_cast<uint32_t*>(d_ep_sync_), ep_rank_, M, H, (int)ep_slot_elems_);
            ep_finish_moe(acc, shared, out, M);
            return;
        }
        for (int r0 = 0; r0 < M; r0 += kDsv41EpArTileRows) {
            const int tr = std::min(kDsv41EpArTileRows, M - r0);
            const size_t bytes = (size_t)tr * (size_t)H * sizeof(float);
            const uint32_t slot = (++ep_epoch_) & 1u;
            const size_t off = (size_t)slot * ep_slot_elems_;
            rt.d2d(reinterpret_cast<float*>(ep_peer_recv_) + off,
                   reinterpret_cast<const float*>(acc) + (size_t)r0 * (size_t)H, bytes);
            rt.launch(k_.ep_barrier, 1u, 1u, 1u, 1u, 1u, 1u, d_ep_peer_flags_,
                      reinterpret_cast<uint32_t*>(d_ep_sync_), ep_rank_);
            const int n_elems = tr * H;
            const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 2) + 255u) / 256u);
            rt.launch(k_.ep_reduce, gx, 1u, 1u, 256u, 1u, 1u,
                      reinterpret_cast<float*>(acc) + (size_t)r0 * (size_t)H,
                      reinterpret_cast<const float*>(d_ep_recv_) + off, n_elems, ep_rank_);
        }
        ep_finish_moe(acc, shared, out, M);
    }

    void init_expert_slab() {
        int sparse_layers = 0;
        uint64_t max_gu_w = 0, max_d_w = 0;
        uint64_t max_gu_aux = 0, max_d_aux = 0;
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        const int owned_per_layer = glm5_ep_local_experts(cfg.routed_experts, ep_rank_, ep_size_);
        const int probe_expert = ep_layer() ? ep_rank_ : 0;
        if (xefitq) {
            xf_moe_meta_.resize((size_t)cfg.layers);
            xf_moe_slab_layout_.resize((size_t)cfg.layers);
        }
        for (int l = lb; l < le; ++l) {
            if (!cfg.is_sparse_mlp(l)) continue;
            ++sparse_layers;
            const std::string ep = "model.language_model.layers." + std::to_string(l) + ".mlp.experts." +
                                   std::to_string(probe_expert) + ".";
            if (xefitq) {
                const std::string hk = XeFitqV4Linear::find_header_key(st, ep + "gate_proj");
                need(!hk.empty(), "missing XeFITQ v4.1 routed expert header at " + ep + "gate_proj");
                std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
                st.read_tensor(st.get(hk), raw_hdr.data());
                XeFitqV4Header hdr{};
                std::string herr;
                need(parse_xefitq_v4_header(raw_hdr, hdr, &herr),
                     "invalid XeFITQ v4.1 routed expert header at " + hk + ": " + herr);
                XeFitqMoeExpertShape shape = (H == 4096 && I == 2048)
                    ? xefitq_glm53_expert_shape(hdr.n16)
                    : XeFitqMoeExpertShape{static_cast<uint32_t>(H), static_cast<uint32_t>(I),
                                           hdr.n16, !hdr.suh_is_fp16(), true};
                shape.bit1_suh = !hdr.suh_is_fp16();
                const bool zero_pad = (shape.raw_payload_bytes() % kMoeIoAlign) == 0;
                xf_moe_slab_layout_[(size_t)l] = validate_odirect_slab(
                    shape, static_cast<uint32_t>(cfg.routed_experts), 0, 0, zero_pad);
                xf_moe_meta_[(size_t)l].init(shape, static_cast<uint32_t>(cfg.routed_experts));
                max_gu_w = std::max<uint64_t>(max_gu_w, shape.gate_payload_bytes());
                max_d_w = std::max<uint64_t>(max_d_w, shape.down_payload_bytes());
                max_gu_aux = std::max<uint64_t>(max_gu_aux, shape.bit1_suh ? (uint64_t)H / 8ULL : (uint64_t)H * 2ULL);
                max_d_aux = std::max<uint64_t>(max_d_aux, shape.bit1_suh ? (uint64_t)I / 8ULL : (uint64_t)I * 2ULL);
                // Scan in-memory safetensors metadata across owned experts so mixed-bitrate (MOE_ROUTER_MCKP)
                // or mixed bit1/FP16 suh projections never overflow the uniform slab slot geometry.
                const std::string lp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
                auto scan_xf_meta = [&](const std::string& base, uint64_t& mw, uint64_t& maux) {
                    const std::string ehk = XeFitqV4Linear::find_header_key(st, base);
                    if (ehk.empty()) return;
                    const std::string stem = ehk.substr(0, ehk.size() - std::strlen(".header"));
                    for (const char* psuf : {".stream", ".packed", ".payload", ".trellis"}) {
                        if (st.has(stem + psuf)) {
                            mw = std::max<uint64_t>(mw, static_cast<uint64_t>(st.get(stem + psuf).nbytes));
                            break;
                        }
                    }
                    for (const char* ssuf : {".suh_f16", ".suh_bit1", ".suh"}) {
                        if (st.has(stem + ssuf)) {
                            maux = std::max<uint64_t>(maux, static_cast<uint64_t>(st.get(stem + ssuf).nbytes));
                            break;
                        }
                    }
                };
                for (int e = 0; e < cfg.routed_experts; ++e) {
                    if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
                    const std::string ebase = lp + std::to_string(e) + ".";
                    scan_xf_meta(ebase + "gate_proj", max_gu_w, max_gu_aux);
                    scan_xf_meta(ebase + "up_proj", max_gu_w, max_gu_aux);
                    scan_xf_meta(ebase + "down_proj", max_d_w, max_d_aux);
                }
            } else if (exl3) {
                auto scan = [&](const std::string& p, int N, int K, uint64_t& mw) {
                    const TensorView& tt = st.get(p + ".trellis");
                    const int bits2 = (int)tt.shape[2] / 8;
                    mw = std::max<uint64_t>(mw, (uint64_t)exl3_supertile_words(K, N, bits2) * 4ULL);
                };
                scan(ep + "gate_proj", I, H, max_gu_w);
                scan(ep + "up_proj", I, H, max_gu_w);
                scan(ep + "down_proj", H, I, max_d_w);
                max_gu_aux = std::max<uint64_t>(max_gu_aux, (uint64_t)H * 2ULL);
                max_d_aux = std::max<uint64_t>(max_d_aux, (uint64_t)I * 2ULL);
            } else {
                const TensorView& gw = st.get(ep + "gate_proj.weight");
                const TensorView& gs = st.get(ep + "gate_proj.weight_scale_inv");
                const TensorView& dw = st.get(ep + "down_proj.weight");
                const TensorView& ds = st.get(ep + "down_proj.weight_scale_inv");
                max_gu_w = std::max(max_gu_w, (uint64_t)gw.nbytes);
                max_gu_aux = std::max(max_gu_aux, (uint64_t)gs.nbytes);
                max_d_w = std::max(max_d_w, (uint64_t)dw.nbytes);
                max_d_aux = std::max(max_d_aux, (uint64_t)ds.nbytes);
            }
        }
        if (sparse_layers == 0) return;

        slab_max_gu_w = max_gu_w;
        slab_max_d_w = max_d_w;
        slab_max_gu_aux = max_gu_aux;
        slab_max_d_aux = max_d_aux;

        uint64_t off = 0;
        if (xefitq) {
            // Keep all three weight payload regions 4 KiB aligned for zero-pad O_DIRECT reads.
            // Store materialized BF16 suh + folded FP16 svh inside each slab slot so Host<->VRAM transfers
            // carry everything in one contiguous slab_slot_stride copy with zero extra GPU allocations.
            slab_off_g_w = off;        off += moe_align_up(max_gu_w);
            slab_off_u_w = off;        off += moe_align_up(max_gu_w);
            slab_off_d_w = off;        off += moe_align_up(max_d_w);
            slab_off_g_aux = off;      off += align256(max_gu_aux);
            slab_off_g_suh_bf16 = off; off += align256((uint64_t)H * 2ULL);
            slab_off_g_svh = off;      off += align256((uint64_t)I * 2ULL);
            slab_off_u_aux = off;      off += align256(max_gu_aux);
            slab_off_u_suh_bf16 = off; off += align256((uint64_t)H * 2ULL);
            slab_off_u_svh = off;      off += align256((uint64_t)I * 2ULL);
            slab_off_d_aux = off;      off += align256(max_d_aux);
            slab_off_d_suh_bf16 = off; off += align256((uint64_t)I * 2ULL);
            slab_off_d_svh = off;      off += align256((uint64_t)H * 2ULL);
            slab_slot_stride = moe_align_up(off);
        } else {
            const uint64_t gu_svh = exl3 ? align256((uint64_t)I * 2ULL) : 0;
            const uint64_t d_svh = exl3 ? align256((uint64_t)H * 2ULL) : 0;
            slab_off_g_w = off;   off += align256(max_gu_w);
            slab_off_g_aux = off; off += align256(max_gu_aux);
            slab_off_g_svh = off; off += gu_svh;
            slab_off_u_w = off;   off += align256(max_gu_w);
            slab_off_u_aux = off; off += align256(max_gu_aux);
            slab_off_u_svh = off; off += gu_svh;
            slab_off_d_w = off;   off += align256(max_d_w);
            slab_off_d_aux = off; off += align256(max_d_aux);
            slab_off_d_svh = off; off += d_svh;
            slab_slot_stride = align256(off);
        }

        // Events: raw-stage lanes, then a (ready, free) pair for every wave of one streamed grouped prefill call,
        // then the cold-pipe event ring and the transactional swap A-host-ready event.
        const uint32_t max_stream_waves = (uint32_t)((owned_per_layer + kStreamBankSlots - 1) / kStreamBankSlots);
        cold_ev_base_ = kEvStreamBase + 2u * max_stream_waves;
        cold_ev_count_ = 256u;
        cold_ev_next_ = 0;
        ev_swap_a_ = cold_ev_base_ + cold_ev_count_;
        use_bcs = rt.init_copy_engine(ev_swap_a_ + 1u);
        stream_ev_waves_cap_ = max_stream_waves;
        gpu_repack_ok = exl3 && (H % 128 == 0) && (I % 128 == 0) && k_.exl3_repack_expert != nullptr;
        h_raw_lanes_ = (cold_pipe_ && use_bcs && gpu_repack_ok) ? 2 : 1;

        // --ep 2: each rank owns e % 2 == rank_per_rank experts per sparse layer (144 of 288), so both the VRAM slab
        // and the host tier are sized for the local shard with zero expert duplication across ranks.
        const int total_stage_experts = glm5_ep_stage_experts(sparse_layers, cfg.routed_experts, ep_rank_, ep_size_);
        stage_cap_slots = std::max(1, std::min(8, total_stage_experts));

        // Pre-allocate small VRAM staging buffers before auto-sizing the main expert slab.
        if (gpu_repack_ok) {
            d_raw_lane_bytes = (uint64_t)stage_cap_slots * slab_slot_stride;
            d_raw_stage_bytes = d_raw_lane_bytes * (uint64_t)(use_bcs ? kRawLanes : 1);
            d_raw_stage = rt.alloc_device((size_t)d_raw_stage_bytes, 4096);
        }
        if (use_bcs && !opt.host_tier_disabled && opt.expert_host_bytes >= slab_slot_stride) {
            d_demote_stage_bytes = (uint64_t)stage_cap_slots * slab_slot_stride;
            d_demote_stage = rt.alloc_device((size_t)d_demote_stage_bytes, 4096);
        }

        int slots = opt.expert_vram_slots;
        if (slots <= 0) {
            const uint64_t reserve = opt.vram_reserve_bytes > 0 ? opt.vram_reserve_bytes : (2ULL << 30);
            const uint64_t used = rt.alloc_device_bytes_.load();
            const uint64_t avail = rt.total_vram_bytes_ > used + reserve ? (rt.total_vram_bytes_ - used - reserve) : 0;
            slots = (int)std::min<uint64_t>((uint64_t)total_stage_experts,
                                            std::max<uint64_t>(16ULL, avail / slab_slot_stride));
        }
        slots = std::max(1, std::min(slots, total_stage_experts));
        // Reserve 32 tail streaming slots (2x16 double-buffered) inside expert_slab when offloaded,
        // enabling zero-D2H, non-thrashing prefill streaming from host_chunks over BCS.
        stream_slots = (exl3 && use_bcs && !opt.host_tier_disabled && slots < total_stage_experts &&
                        slots > 3 * kStreamBankSlots)
                           ? (2 * kStreamBankSlots)
                           : 0;
        if (stream_slots > 0) slots -= stream_slots;
        slab_cap_slots = slots;
        const int total_alloc_slots = slots + stream_slots;
        expert_slab_bytes = (uint64_t)total_alloc_slots * slab_slot_stride;
        expert_slab = rt.alloc_device((size_t)expert_slab_bytes, 4096);
        slab_slots.resize((size_t)total_alloc_slots);
        uint8_t* base = static_cast<uint8_t*>(expert_slab);
        for (int s = 0; s < total_alloc_slots; ++s) {
            uint8_t* sb = base + (uint64_t)s * slab_slot_stride;
            DevExpert& de = slab_slots[(size_t)s].dev;
            if (xefitq) {
                auto make_view = [&](int N, int K, uint64_t w_off, uint64_t aux_off,
                                     uint64_t suh_bf16_off, uint64_t svh_off,
                                     uint64_t w_bytes, uint64_t aux_bytes) {
                    G5Linear gl;
                    gl.kind = G5Linear::Kind::XeFitqV4;
                    gl.N = N; gl.K = K;
                    gl.xf = std::make_shared<XeFitqV4Linear>();
                    gl.xf->l0 = nullptr; // non-owning view into expert_slab
                    gl.xf->d_payload = sb + w_off;
                    gl.xf->payload_bytes = static_cast<size_t>(w_bytes);
                    gl.xf->d_suh_bf16 = sb + suh_bf16_off;
                    gl.xf->suh_bf16_bytes = static_cast<size_t>(K) * 2u;
                    gl.xf->d_svh_f16 = sb + svh_off;
                    gl.xf->svh_f16_bytes = static_cast<size_t>(N) * 2u;
                    if (aux_bytes == static_cast<uint64_t>(K) / 8ULL) {
                        gl.xf->d_suh_bit1 = sb + aux_off;
                        gl.xf->suh_bit1_bytes = static_cast<size_t>(aux_bytes);
                    } else {
                        gl.xf->d_suh_f16 = sb + aux_off;
                        gl.xf->suh_f16_bytes = static_cast<size_t>(aux_bytes);
                    }
                    gl.bytes = w_bytes + aux_bytes + static_cast<uint64_t>(K) * 2ULL + static_cast<uint64_t>(N) * 2ULL;
                    return gl;
                };
                de.g = make_view(I, H, slab_off_g_w, slab_off_g_aux, slab_off_g_suh_bf16, slab_off_g_svh, max_gu_w, max_gu_aux);
                de.u = make_view(I, H, slab_off_u_w, slab_off_u_aux, slab_off_u_suh_bf16, slab_off_u_svh, max_gu_w, max_gu_aux);
                de.d = make_view(H, I, slab_off_d_w, slab_off_d_aux, slab_off_d_suh_bf16, slab_off_d_svh, max_d_w, max_d_aux);
            } else if (exl3) {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::EXL3;
                de.g.N = I; de.g.K = H; de.g.pack = sb + slab_off_g_w; de.g.suh = sb + slab_off_g_aux; de.g.svh = sb + slab_off_g_svh;
                de.u.N = I; de.u.K = H; de.u.pack = sb + slab_off_u_w; de.u.suh = sb + slab_off_u_aux; de.u.svh = sb + slab_off_u_svh;
                de.d.N = H; de.d.K = I; de.d.pack = sb + slab_off_d_w; de.d.suh = sb + slab_off_d_aux; de.d.svh = sb + slab_off_d_svh;
            } else {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::FP8;
                de.g.N = I; de.g.K = H; de.g.w = sb + slab_off_g_w; de.g.scales = sb + slab_off_g_aux;
                de.u.N = I; de.u.K = H; de.u.w = sb + slab_off_u_w; de.u.scales = sb + slab_off_u_aux;
                de.d.N = H; de.d.K = I; de.d.w = sb + slab_off_d_w; de.d.scales = sb + slab_off_d_aux;
            }
        }
        dev_slot_map.reserve((size_t)slots * 2);
        expert_freq_.reset((size_t)cfg.layers * (size_t)std::max(1, cfg.routed_experts));

        // Cold expert reads: XeFITQ v4.1 opens O_DIRECT shard fds via Glm5DirectSlabReader to bypass the
        // buffered page-cache roof on 4 KiB-aligned NVMe slabs; buffered fds remain available as fallback.
        if (shard_fd_buf_.empty()) {
            std::vector<std::string> shard_paths;
            shard_paths.reserve(st.num_files());
            for (size_t i = 0; i < st.num_files(); ++i) {
                const std::string sp = st.file_path((uint32_t)i);
                shard_paths.push_back(sp);
                const int fd = ::open(sp.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) throw std::runtime_error("glm5_next: cannot open shard " + sp);
                shard_fd_buf_.push_back(fd);
            }
            if (xefitq && xf_direct_reader_.empty()) {
                xf_direct_reader_.open_shards(shard_paths);
            }
        }
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (cold_uring_ && !cold_io_ && !shard_fd_buf_.empty()) {
            cold_io_ = std::make_unique<Dsv41IoUring>(128);
            if (!cold_io_->valid()) cold_io_.reset();
        }
#endif

        // XEH1 hot-expert profile: load the persisted router counts and seed the shared decayed-LFU table. The
        // identity binds the checkpoint, stage range, EP shard, top-k and per-layer slab signatures, so a stale or
        // foreign profile fails closed instead of silently warming the wrong residency set.
        if (!opt.moe_hot_profile.empty()) {
            std::vector<std::string> sigs;
            sigs.reserve((size_t)std::max(0, le - lb));
            for (int l = lb; l < le; ++l) {
                sigs.push_back("L" + std::to_string(l) + ":e" + std::to_string(ep_rank_) + "/" +
                               std::to_string(ep_size_) + ":" + (xefitq ? "xefitq_v4" : (exl3 ? "exl3" : "fp8")) + ":" +
                               std::to_string(slab_slot_stride));
            }
            const uint64_t mh = moe_hot_profile_identity(model_dir_, lb, le, cfg.routed_experts,
                                                         cfg.experts_per_token, sigs);
            hot_profile_path_ = opt.moe_hot_profile;
            auto loaded = MoeHotProfile::load(hot_profile_path_, mh, le - lb, cfg.routed_experts);
            hot_profile_ = std::make_unique<MoeHotProfile>(loaded ? std::move(*loaded)
                                                                  : MoeHotProfile(mh, le - lb, cfg.routed_experts));
            size_t seeded = 0;
            uint32_t max_cnt = 1;
            for (int loc_l = 0; loc_l < le - lb; ++loc_l) {
                for (int e = 0; e < cfg.routed_experts; ++e) max_cnt = std::max(max_cnt, hot_profile_->count(loc_l, e));
            }
            for (int loc_l = 0; loc_l < le - lb; ++loc_l) {
                const int layer = lb + loc_l;
                if (!cfg.is_sparse_mlp(layer)) continue;
                for (int e = 0; e < cfg.routed_experts; ++e) {
                    if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
                    const uint32_t cnt = hot_profile_->count(loc_l, e);
                    if (cnt == 0) continue;
                    const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                    const uint16_t sf = std::max<uint16_t>(
                        1u, (uint16_t)std::min<uint64_t>(64u, ((uint64_t)cnt * 64u + max_cnt - 1u) / max_cnt));
                    expert_freq_.freq[(size_t)key] = sf;
                    ++seeded;
                }
            }
            if (seeded > 0) {
                std::fprintf(stderr, "[glm5_next] stage=[%d,%d) hot-profile: loaded %zu expert frequencies from %s\n",
                             lb, le, seeded, hot_profile_path_.c_str());
            }
        }

        h_raw_lane_bytes_ = (uint64_t)stage_cap_slots * slab_slot_stride;
        h_raw_stage_bytes = h_raw_lane_bytes_ * (uint64_t)h_raw_lanes_;
        h_raw_stage = static_cast<uint8_t*>(rt.alloc_imported_host((size_t)h_raw_stage_bytes));
        h_raw_stage_imported = (h_raw_stage != nullptr);
        if (!h_raw_stage) h_raw_stage = static_cast<uint8_t*>(rt.alloc_host((size_t)h_raw_stage_bytes, 4096));

        // Zero-copy chunked pinned Host RAM expert tier (256-slot <=2 GiB chunks via alloc_host, matching DeepSeek-V4.1!).
        const uint64_t host_budget_slots =
            (!opt.host_tier_disabled && slab_slot_stride > 0) ? (opt.expert_host_bytes / slab_slot_stride) : 0ULL;
        host_tier_ = Glm5HostTierPolicy(
            glm5_resolve_inclusive_host(host_tier_mode_, host_budget_slots, (uint64_t)total_stage_experts));
        int reserve_slots = 0;
        if (!opt.host_tier_disabled && opt.expert_host_bytes >= slab_slot_stride && slots < total_stage_experts) {
            const int need_host = glm5_host_cap_slots(host_tier_.inclusive, total_stage_experts, slots,
                                                      host_budget_slots, /*loan_reserve_cap=*/512);
            host_cap_slots = (int)std::min<uint64_t>((uint64_t)need_host, host_budget_slots);
            reserve_slots = glm5_loan_reserve_slots(host_tier_.inclusive, total_stage_experts, slots,
                                                    host_budget_slots, /*loan_reserve_cap=*/512);
            ever_resident_.reserve((size_t)total_stage_experts * 2);
            if (host_cap_slots > 0) {
                host_slab_bytes = (uint64_t)host_cap_slots * slab_slot_stride;
                for (int done = 0; done < host_cap_slots; done += kHostChunkSlots) {
                    const int n = std::min(kHostChunkSlots, host_cap_slots - done);
                    host_chunks.push_back(static_cast<uint8_t*>(rt.alloc_host((size_t)n * (size_t)slab_slot_stride, 4096)));
                }
                host_slots.resize((size_t)host_cap_slots);
                host_slot_map.reserve((size_t)host_cap_slots * 2);
            }
        }
        std::fprintf(stderr,
                     "[glm5_next] stage=[%d,%d) VRAM slab: %d/%d slots (%.2f GiB, %.2f MiB/slot) | "
                     "host_slab: %d slots (%.2f GiB, %zu pinned chunks, %s, loan_reserve=%d) | bcs=%s gpu_repack=%s "
                     "swap_v2=%s cold_pipe=%s(%d host lanes)\n",
                     lb, le, slots, total_stage_experts, (double)expert_slab_bytes / (double)GiB,
                     (double)slab_slot_stride / (1024.0 * 1024.0),
                     host_cap_slots, (double)host_slab_bytes / (double)GiB, host_chunks.size(),
                     host_tier_.inclusive ? "inclusive" : "exclusive",
                     reserve_slots,
                     use_bcs ? "on" : "off", gpu_repack_ok ? "on" : "off",
                     swap_v2_ ? "on" : "off", cold_pipe_ ? "on" : "off", h_raw_lanes_);

        if (cpu_cold_max_ > 0 && exl3 && host_cap_slots > 0 && k_.moe_combine_f32 && k_.ep_reduce &&
            k_.moe_finish_bf16 && (cfg.hidden % 256 == 0) && (cfg.moe_intermediate % 128 == 0)) {
            const int nt = std::max(1, exl3_cpu_cold_default_threads() / std::max(1, ep_size_));
            cpu_cold_pool_ = std::make_unique<Exl3CpuColdMoePool>(
                cfg.hidden, cfg.moe_intermediate, nt, kExl3CpuColdMaxTokens, kExl3CpuColdMaxPairs,
                Exl3CpuColdIsa::Auto);
            h_x_cpu_ = static_cast<uint16_t*>(
                rt.alloc_host((size_t)kExl3CpuColdMaxTokens * (size_t)cfg.hidden * 2u, 64));
            d_cpu_acc_bytes_ = (size_t)kExl3CpuColdMaxTokens * (size_t)cfg.hidden * 4u;
            h_cpu_acc_ = static_cast<float*>(rt.alloc_host(d_cpu_acc_bytes_, 64));
            d_cpu_acc_ = rt.alloc_device(d_cpu_acc_bytes_, 64);
            std::fprintf(stderr,
                         "[glm5_next] stage=[%d,%d) cpu_cold: enabled (max=%d/layer, threads=%d, isa=%s)\n",
                         lb, le, cpu_cold_max_, nt, exl3_cpu_cold_isa_name(cpu_cold_pool_->isa()));
        }
        warm_start_hot_profile();
    }

    // Bind a promoted KroQ/XeFITQ v4.1 expert's parsed header & finalized slab offsets onto a VRAM SlabSlot view.
    void apply_slab_xefitq_meta(int slot, const XeFitqV4SlabExpertMeta& meta) {
        if (!xefitq) return;
        need(meta.populated, "KroQ/XeFITQ slab promotion missing parsed header metadata");
        uint8_t* sb = static_cast<uint8_t*>(expert_slab) + (uint64_t)slot * slab_slot_stride;
        DevExpert& de = slab_slots[(size_t)slot].dev;
        de.xf_meta = meta;
        auto bind_one = [&](G5Linear& gl, uint64_t off_w, uint64_t off_aux,
                            uint64_t off_suh_bf16, uint64_t off_svh,
                            const XeFitqV4SlabProjMeta& pm) {
            need(gl.xf != nullptr, "KroQ/XeFITQ slab slot missing XeFitqV4Linear view");
            bind_xefitq_v4_slab_view(*gl.xf, sb, off_w, off_aux, off_suh_bf16, off_svh, pm);
            gl.N = static_cast<int>(pm.hdr.n_out);
            gl.K = static_cast<int>(pm.hdr.k_in);
            gl.bytes = static_cast<uint64_t>(pm.payload_bytes + pm.suh_bytes + pm.suh_bf16_bytes + pm.svh_bytes);
        };
        bind_one(de.g, slab_off_g_w, slab_off_g_aux, slab_off_g_suh_bf16, slab_off_g_svh, meta.proj[0]);
        bind_one(de.u, slab_off_u_w, slab_off_u_aux, slab_off_u_suh_bf16, slab_off_u_svh, meta.proj[1]);
        bind_one(de.d, slab_off_d_w, slab_off_d_aux, slab_off_d_suh_bf16, slab_off_d_svh, meta.proj[2]);
    }

    // Materialize BF16 suh (bit1/FP16 -> BF16) and fold optional g_scale/s_row into FP16 svh in host staging memory.
    void finalize_xefitq_cold_slot_host(uint8_t* slot_host, RawColdMeta& meta) const {
        if (!xefitq) return;
        need(meta.xf.populated, "KroQ/XeFITQ cold slot missing parsed metadata");
        const std::array<uint64_t, 3> off_aux = {slab_off_g_aux, slab_off_u_aux, slab_off_d_aux};
        const std::array<uint64_t, 3> off_bf16 = {slab_off_g_suh_bf16, slab_off_u_suh_bf16, slab_off_d_suh_bf16};
        const std::array<uint64_t, 3> off_svh = {slab_off_g_svh, slab_off_u_svh, slab_off_d_svh};
        for (size_t pj = 0; pj < 3; ++pj) {
            finalize_xefitq_v4_slab_proj_host(
                meta.xf.proj[pj], meta.xf_s_row[pj],
                slot_host + off_aux[pj],
                reinterpret_cast<uint16_t*>(slot_host + off_bf16[pj]),
                reinterpret_cast<uint16_t*>(slot_host + off_svh[pj]));
            meta.xf_s_row[pj].clear();
            meta.xf_s_row[pj].shrink_to_fit();
        }
    }

    // Thread-safe cold expert read straight into a staging slot (raw trellis for GPU repack, or CPU-packed fallback).
    RawColdMeta read_cold_expert_into(int layer, int e, uint8_t* dst, bool raw_for_gpu_repack, int pack_threads) const {
        RawColdMeta meta;
        meta.kind = xefitq ? G5Linear::Kind::XeFitqV4 : (exl3 ? G5Linear::Kind::EXL3 : G5Linear::Kind::FP8);
        const std::string ep = "model.language_model.layers." + std::to_string(layer) +
                               ".mlp.experts." + std::to_string(e) + ".";
        auto read_one = [&](const std::string& base, int pj, int N, int K,
                            uint64_t off_w, uint64_t off_aux, uint64_t off_svh,
                            uint64_t max_w, uint64_t max_aux) -> int {
            if (xefitq) {
                XeFitqV4SlabProjHostPrep prep = prepare_xefitq_v4_slab_proj_meta(
                    st, base, static_cast<uint32_t>(N), static_cast<uint32_t>(K), max_w, max_aux);
                const TensorView& tw = *prep.tv_payload;
                const TensorView& tsuh = *prep.tv_suh;
                const TensorView& tsvh = *prep.tv_svh;
                if (xf_direct_reader_.can_read_direct(static_cast<uint32_t>(tw.file_idx), tw.file_off,
                                                      dst + off_w, tw.nbytes)) {
                    xf_direct_reader_.pread_exact(static_cast<uint32_t>(tw.file_idx), tw.file_off,
                                                  dst + off_w, tw.nbytes);
                } else {
                    st.read_tensor(tw, dst + off_w);
                }
                st.read_tensor(tsuh, dst + off_aux);
                st.read_tensor(tsvh, dst + off_svh);
                meta.xf.proj[(size_t)pj] = prep.meta;
                meta.xf_s_row[(size_t)pj] = std::move(prep.s_row);
                return 0;
            }
            if (exl3) {
                const TensorView& tt = st.get(base + ".trellis");
                const TensorView& tu = st.get(base + ".suh");
                const TensorView& tv = st.get(base + ".svh");
                need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
                     "bad expert EXL3 trellis " + base);
                const int bits2 = (int)tt.shape[2] / 8;
                need(tt.nbytes <= max_w && tu.nbytes <= max_aux && tv.nbytes == (size_t)N * 2,
                     "expert EXL3 tensor exceeds slab slot bounds: " + base);
                if (raw_for_gpu_repack) {
                    st.read_tensor(tt, dst + off_w);
                } else {
                    std::vector<uint16_t> trellis_host(tt.nbytes / 2);
                    st.read_tensor(tt, trellis_host.data());
                    std::vector<uint32_t> pack;
                    exl3_pack_supertile(trellis_host.data(), K, N, bits2, pack, std::max(1, pack_threads));
                    std::memcpy(dst + off_w, pack.data(), pack.size() * 4);
                }
                st.read_tensor(tu, dst + off_aux);
                st.read_tensor(tv, dst + off_svh);
                meta.rp.raw_off[pj * 3 + 0] = off_w;   meta.rp.dst_off[pj * 3 + 0] = off_w;
                meta.rp.raw_off[pj * 3 + 1] = off_aux; meta.rp.dst_off[pj * 3 + 1] = off_aux;
                meta.rp.raw_off[pj * 3 + 2] = off_svh; meta.rp.dst_off[pj * 3 + 2] = off_svh;
                meta.rp.k[pj] = K; meta.rp.n[pj] = N; meta.rp.bits2[pj] = bits2;
                return bits2;
            } else {
                const TensorView& tw = st.get(base + ".weight");
                const TensorView& ts = st.get(base + ".weight_scale_inv");
                need(tw.dtype == "F8_E4M3" && ts.dtype == "F32", "routed FP8 experts require e4m3 + scale_inv");
                need(tw.nbytes <= max_w && ts.nbytes <= max_aux,
                     "expert FP8 tensor exceeds slab slot bounds: " + base);
                st.read_tensor(tw, dst + off_w);
                st.read_tensor(ts, dst + off_aux);
                return 0;
            }
        };
        meta.g_bits2 = read_one(ep + "gate_proj", 0, cfg.moe_intermediate, cfg.hidden,
                                slab_off_g_w, slab_off_g_aux, slab_off_g_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.u_bits2 = read_one(ep + "up_proj", 1, cfg.moe_intermediate, cfg.hidden,
                                slab_off_u_w, slab_off_u_aux, slab_off_u_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.d_bits2 = read_one(ep + "down_proj", 2, cfg.hidden, cfg.moe_intermediate,
                                slab_off_d_w, slab_off_d_aux, slab_off_d_svh, slab_max_d_w, slab_max_d_aux);
        if (xefitq) {
            meta.xf.populated = true;
            finalize_xefitq_cold_slot_host(dst, meta);
        }
        return meta;
    }

#ifdef DSV41_HAVE_LINUX_IO_URING
    // Plan one raw expert read as io_uring tasks. For 4 KiB-aligned XeFITQ v4.1 expert payloads, route
    // through the O_DIRECT fd to eliminate the buffered Linux page-cache roof; unaligned tensors stay buffered.
    void append_cold_io_task(const TensorView& tv, uint8_t* dst, std::vector<Dsv41ReadTask>& tasks,
                             bool prefer_direct = false) const {
        if ((size_t)tv.file_idx >= shard_fd_buf_.size() || shard_fd_buf_[(size_t)tv.file_idx] < 0) {
            throw std::runtime_error("Fail-closed glm5_next: expert tensor has no readable shard fd");
        }
        Dsv41ReadTask t;
        t.fd_buf = shard_fd_buf_[(size_t)tv.file_idx];
        if (prefer_direct && xf_direct_reader_.can_read_direct(static_cast<uint32_t>(tv.file_idx),
                                                               tv.file_off, dst, tv.nbytes)) {
            t.fd = xf_direct_reader_.fd_for(static_cast<uint32_t>(tv.file_idx));
            t.direct = true;
        } else {
            t.fd = t.fd_buf;
            t.direct = false;
        }
        t.off = tv.file_off;
        t.len = tv.nbytes;
        t.need = tv.nbytes;
        t.dst = dst;
        tasks.push_back(t);
    }

    RawColdMeta plan_cold_expert_io(int layer, int e, uint8_t* dst, std::vector<Dsv41ReadTask>& tasks) const {
        RawColdMeta meta;
        meta.kind = xefitq ? G5Linear::Kind::XeFitqV4 : (exl3 ? G5Linear::Kind::EXL3 : G5Linear::Kind::FP8);
        const std::string ep = "model.language_model.layers." + std::to_string(layer) +
                               ".mlp.experts." + std::to_string(e) + ".";
        auto plan_one = [&](const std::string& base, int pj, int N, int K,
                            uint64_t off_w, uint64_t off_aux, uint64_t off_svh,
                            uint64_t max_w, uint64_t max_aux) -> int {
            if (xefitq) {
                XeFitqV4SlabProjHostPrep prep = prepare_xefitq_v4_slab_proj_meta(
                    st, base, static_cast<uint32_t>(N), static_cast<uint32_t>(K), max_w, max_aux);
                append_cold_io_task(*prep.tv_payload, dst + off_w, tasks, /*prefer_direct=*/true);
                append_cold_io_task(*prep.tv_suh, dst + off_aux, tasks, /*prefer_direct=*/false);
                append_cold_io_task(*prep.tv_svh, dst + off_svh, tasks, /*prefer_direct=*/false);
                meta.xf.proj[(size_t)pj] = prep.meta;
                meta.xf_s_row[(size_t)pj] = std::move(prep.s_row);
                return 0;
            }
            if (exl3) {
                const TensorView& tt = st.get(base + ".trellis");
                const TensorView& tu = st.get(base + ".suh");
                const TensorView& tv = st.get(base + ".svh");
                need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
                     "bad expert EXL3 trellis " + base);
                const int bits2 = (int)tt.shape[2] / 8;
                need(tt.nbytes <= max_w && tu.nbytes <= max_aux && tv.nbytes == (size_t)N * 2,
                     "expert EXL3 tensor exceeds slab slot bounds: " + base);
                append_cold_io_task(tt, dst + off_w, tasks);
                append_cold_io_task(tu, dst + off_aux, tasks);
                append_cold_io_task(tv, dst + off_svh, tasks);
                meta.rp.raw_off[pj * 3 + 0] = off_w;   meta.rp.dst_off[pj * 3 + 0] = off_w;
                meta.rp.raw_off[pj * 3 + 1] = off_aux; meta.rp.dst_off[pj * 3 + 1] = off_aux;
                meta.rp.raw_off[pj * 3 + 2] = off_svh; meta.rp.dst_off[pj * 3 + 2] = off_svh;
                meta.rp.k[pj] = K; meta.rp.n[pj] = N; meta.rp.bits2[pj] = bits2;
                return bits2;
            }
            const TensorView& tw = st.get(base + ".weight");
            const TensorView& ts = st.get(base + ".weight_scale_inv");
            need(tw.dtype == "F8_E4M3" && ts.dtype == "F32", "routed FP8 experts require e4m3 + scale_inv");
            need(tw.nbytes <= max_w && ts.nbytes <= max_aux,
                 "expert FP8 tensor exceeds slab slot bounds: " + base);
            append_cold_io_task(tw, dst + off_w, tasks);
            append_cold_io_task(ts, dst + off_aux, tasks);
            return 0;
        };
        meta.g_bits2 = plan_one(ep + "gate_proj", 0, cfg.moe_intermediate, cfg.hidden,
                                slab_off_g_w, slab_off_g_aux, slab_off_g_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.u_bits2 = plan_one(ep + "up_proj", 1, cfg.moe_intermediate, cfg.hidden,
                                slab_off_u_w, slab_off_u_aux, slab_off_u_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.d_bits2 = plan_one(ep + "down_proj", 2, cfg.hidden, cfg.moe_intermediate,
                                slab_off_d_w, slab_off_d_aux, slab_off_d_svh, slab_max_d_w, slab_max_d_aux);
        if (xefitq) meta.xf.populated = true;
        return meta;
    }

    void clear_pre_cold_noexcept() noexcept {
        if (cold_io_ && pre_cold_submitted_) cold_io_->drain_async_noexcept(pre_cold_batch_);
        pre_cold_submitted_ = false;
        pre_cold_layer_ = -1;
        pre_cold_experts_.clear();
        pre_cold_metas_.clear();
    }

    // Non-blocking PRE_COLD submission for the first decode cold chunk. The batch reads into host-staging lane 0;
    // sparse_mlp submits it before launching VRAM/RAM waves, while prepare_expert_batch reaps it only after those
    // waves and any victim/promotion copies have been queued.
    bool submit_pre_cold_experts(int layer, const std::vector<int>& es) {
        if (!cold_io_ || es.empty() || es.size() > (size_t)std::max(1, stage_cap_slots)) return false;
        if (pre_cold_submitted_) clear_pre_cold_noexcept();
        // Host lane 0 may still be read by a previous pipelined BCS upload. That is the only correct reuse point;
        // waiting here preserves correctness and still overlaps all subsequent GPU work in the common no-pipeline case.
        if (cold_host_lane_up_ev_[0] != nullptr) rt.event_host_sync(cold_host_lane_up_ev_[0]);
        uint8_t* hstage = h_raw_stage;
        pre_cold_batch_ = Dsv41IoUring::AsyncBatch{};
        pre_cold_batch_.tasks.reserve(es.size() * ((exl3 || xefitq) ? 9u : 6u));
        pre_cold_metas_.assign(es.size(), RawColdMeta{});
        for (size_t i = 0; i < es.size(); ++i) {
            pre_cold_metas_[i] = plan_cold_expert_io(layer, es[i], hstage + (uint64_t)i * slab_slot_stride,
                                                     pre_cold_batch_.tasks);
        }
        if (!cold_io_->submit_async(pre_cold_batch_)) {
            pre_cold_batch_ = Dsv41IoUring::AsyncBatch{};
            pre_cold_metas_.clear();
            cold_io_.reset();
            return false;
        }
        pre_cold_experts_ = es;
        pre_cold_layer_ = layer;
        pre_cold_submitted_ = true;
        return true;
    }

    bool pre_cold_matches(int layer, const std::vector<int>& es) const {
        return pre_cold_submitted_ && pre_cold_layer_ == layer && pre_cold_experts_.size() == es.size() &&
               std::equal(pre_cold_experts_.begin(), pre_cold_experts_.end(), es.begin());
    }

    // Submit one chunk of cold experts as one high-QD io_uring batch and reap it into `metas`. Returns false only
    // when the ring itself is unavailable before submission; real I/O and validation failures remain fail-closed.
    bool read_cold_experts_io_uring(int layer, const std::vector<int>& es, uint8_t* hstage,
                                    std::vector<RawColdMeta>& metas) {
        if (!cold_io_ || es.empty()) return false;
        metas.assign(es.size(), RawColdMeta{});
        Dsv41IoUring::AsyncBatch batch;
        batch.tasks.reserve(es.size() * ((exl3 || xefitq) ? 9u : 6u));
        for (size_t i = 0; i < es.size(); ++i) {
            metas[i] = plan_cold_expert_io(layer, es[i], hstage + (uint64_t)i * slab_slot_stride, batch.tasks);
        }
        if (!cold_io_->submit_async(batch)) {
            cold_io_.reset();
            return false;
        }
        std::string err;
        cold_io_->wait_async(batch, {}, nullptr, err);
        if (!err.empty()) throw std::runtime_error("glm5_next io_uring cold read: " + err);
        if (batch.done != batch.tasks.size()) {
            throw std::runtime_error("glm5_next io_uring cold read: incomplete batch");
        }
        if (xefitq) {
            for (size_t i = 0; i < es.size(); ++i) {
                finalize_xefitq_cold_slot_host(hstage + (uint64_t)i * slab_slot_stride, metas[i]);
            }
        }
        return true;
    }
#endif

    void save_hot_profile() {
        if (!hot_profile_ || !hot_profile_dirty_ || hot_profile_path_.empty()) return;
        hot_profile_->save_atomic(hot_profile_path_);
        hot_profile_dirty_ = false;
    }

    // XEH1 warm start: fill the cold-start residency tiers hottest-first. Host RAM is populated first (using the
    // empty VRAM slab as repack scratch for EXL3), then the persistent VRAM residents are loaded through the normal
    // transactional path. In inclusive mode the host tier intentionally starts at rank 0 (duplicating hot VRAM);
    // in exclusive mode it starts after the first slab_cap_slots ranks (zero duplicates).
    void warm_start_hot_profile() {
        if (!hot_profile_ || hot_profile_->pairs() == 0 || slab_cap_slots <= 0) return;
        if (glm5_parse_binary_switch("XE_GLM5_HOT_PRELOAD", std::getenv("XE_GLM5_HOT_PRELOAD"), 1) == 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        const int E = cfg.routed_experts;
        struct HotItem { int layer; int expert; };
        std::vector<HotItem> ranked;
        ranked.reserve(hot_profile_->pairs());
        for (const int32_t rk : hot_profile_->ranked_keys()) {
            const int loc_l = rk / E;
            const int e = rk % E;
            const int layer = lb + loc_l;
            if (loc_l < 0 || layer >= le || !cfg.is_sparse_mlp(layer)) continue;
            if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
            ranked.push_back({layer, e});
        }
        if (ranked.empty()) return;
        const size_t n_vram = std::min(ranked.size(), (size_t)slab_cap_slots);
        const size_t host_begin = host_tier_.inclusive ? 0 : n_vram;
        const size_t n_host = (host_cap_slots > 0 && host_begin < ranked.size())
                                  ? std::min(ranked.size() - host_begin, (size_t)host_cap_slots)
                                  : 0;
        size_t host_loaded = 0;

        // Host-tier preload. EXL3 host images must be GPU-repacked into slab format; if that kernel is unavailable
        // (a tiny/fixture fallback), skip host preloading rather than silently caching raw trellis in the wrong layout.
        const bool can_preload_host = n_host > 0 && (!exl3 || (gpu_repack_ok && k_.exl3_repack_expert && d_raw_stage));
        if (can_preload_host) {
            const size_t chunk_cap = (size_t)std::max(1, std::min(stage_cap_slots, slab_cap_slots));
            uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
            int next_host_slot = 0;
            for (size_t c0 = 0; c0 < n_host; c0 += chunk_cap) {
                const size_t cn = std::min(chunk_cap, n_host - c0);
                uint8_t* hstage = h_raw_stage;
                std::vector<RawColdMeta> metas(cn);
                bool io_done = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
                if (cold_io_) {
                    Dsv41IoUring::AsyncBatch batch;
                    batch.tasks.reserve(cn * ((exl3 || xefitq) ? 9u : 6u));
                    for (size_t i = 0; i < cn; ++i) {
                        const HotItem& it = ranked[host_begin + c0 + i];
                        metas[i] = plan_cold_expert_io(it.layer, it.expert,
                                                       hstage + (uint64_t)i * slab_slot_stride, batch.tasks);
                    }
                    if (cold_io_->submit_async(batch)) {
                        std::string err;
                        cold_io_->wait_async(batch, {}, nullptr, err);
                        if (!err.empty()) throw std::runtime_error("glm5_next io_uring warm read: " + err);
                        if (batch.done != batch.tasks.size()) {
                            throw std::runtime_error("glm5_next io_uring warm read: incomplete batch");
                        }
                        if (xefitq) {
                            for (size_t i = 0; i < cn; ++i) {
                                finalize_xefitq_cold_slot_host(hstage + (uint64_t)i * slab_slot_stride, metas[i]);
                            }
                        }
                        io_done = true;
                    } else {
                        cold_io_.reset();
                    }
                }
#endif
                if (!io_done) {
                    for (size_t i = 0; i < cn; ++i) {
                        const HotItem& it = ranked[host_begin + c0 + i];
                        metas[i] = read_cold_expert_into(it.layer, it.expert,
                                                         hstage + (uint64_t)i * slab_slot_stride,
                                                         gpu_repack_ok, std::max(1, opt.io_threads));
                    }
                }

                if (exl3) {
                    // Repack the raw chunk through device scratch slots 0..cn-1, then copy the slab images to RAM.
                    rt.h2d(d_raw_stage, hstage, (size_t)((uint64_t)cn * slab_slot_stride));
                    for (size_t i = 0; i < cn; ++i) {
                        const uint32_t ng = dsv41_repack_groups(metas[i].rp);
                        rt.launch(k_.exl3_repack_expert, ng, 1u, 1u, 256u, 1u, 1u,
                                  (uint8_t*)d_raw_stage + (uint64_t)i * slab_slot_stride,
                                  dev_base + (uint64_t)i * slab_slot_stride,
                                  metas[i].rp);
                    }
                    rt.sync();
                    for (size_t i = 0; i < cn; ++i) {
                        const int hs = next_host_slot++;
                        rt.d2h(host_slot_ptr(hs), dev_base + (uint64_t)i * slab_slot_stride, (size_t)slab_slot_stride);
                    }
                    rt.sync();
                } else {
                    // FP8 and finalized KroQ/XeFITQ host staging buffers are already in slab layout.
                    for (size_t i = 0; i < cn; ++i) {
                        const int hs = next_host_slot++;
                        std::memcpy(host_slot_ptr(hs), hstage + (uint64_t)i * slab_slot_stride, (size_t)slab_slot_stride);
                    }
                }
                for (size_t i = 0; i < cn; ++i) {
                    const HotItem& it = ranked[host_begin + c0 + i];
                    const int hs = (int)(host_loaded + i);
                    const uint64_t key = expert_key(it.layer, it.expert, cfg.routed_experts);
                    HostSlot& h = host_slots[(size_t)hs];
                    h.key = key;
                    h.tick = ++expert_tick;
                    h.occupied = true;
                    h.dec_hits = 0;
                    h.kind = metas[i].kind;
                    h.g_bits2 = metas[i].g_bits2;
                    h.u_bits2 = metas[i].u_bits2;
                    h.d_bits2 = metas[i].d_bits2;
                    h.xf = metas[i].xf;
                    host_slot_map[key] = hs;
                    host_bytes += slab_slot_stride;
                }
                host_loaded += cn;
            }
            gpu_synced_epoch = gpu_dispatch_epoch;
        }

        // VRAM preload, hottest-first, through the normal residency path so slot metadata, frequency and host
        // invariants exactly match steady-state operation.
        std::unordered_map<int, std::vector<int>> by_layer;
        for (size_t i = 0; i < n_vram; ++i) by_layer[ranked[i].layer].push_back(ranked[i].expert);
        size_t vram_loaded = 0;
        const size_t chunk_cap = (size_t)std::max(1, stage_cap_slots);
        for (auto& kv : by_layer) {
            const int layer = kv.first;
            const std::vector<int>& es = kv.second;
            for (size_t c0 = 0; c0 < es.size(); c0 += chunk_cap) {
                const size_t cn = std::min(chunk_cap, es.size() - c0);
                std::vector<int> batch(es.begin() + (ptrdiff_t)c0, es.begin() + (ptrdiff_t)(c0 + cn));
                std::vector<int> slots_out;
                prepare_expert_batch(layer, batch, slots_out);
                vram_loaded += cn;
            }
        }
        rt.sync();
        if (use_bcs) rt.sync_bcs();
        gpu_synced_epoch = gpu_dispatch_epoch;
        reset_bcs_events_after_sync();
        host_pop_inflight_.clear();
        cold_pop_live_ = false;
        bcs_demote_live = false;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[glm5_next] stage=[%d,%d) hot-profile warm-start: VRAM=%zu RAM=%zu experts (%.1fs)\n",
                     lb, le, vram_loaded, host_loaded, secs);
    }

    void ensure_cold_ev_room(int need_n) {
        if (!use_bcs || cold_ev_count_ == 0) return;
        if (cold_ev_next_ + need_n <= (int)cold_ev_count_) return;
        // Ring wrap: drain both queues, then all ring events are idle and can be reset safely before a chunk begins.
        rt.sync();
        rt.sync_bcs();
        for (uint32_t i = 0; i < cold_ev_count_; ++i) rt.event_host_reset(rt.copy_event(cold_ev_base_ + i));
        cold_ev_next_ = 0;
        cold_lane_repack_ev_[0] = cold_lane_repack_ev_[1] = nullptr;
        cold_host_lane_up_ev_[0] = cold_host_lane_up_ev_[1] = nullptr;
        host_inflight_.clear();
        host_pop_inflight_.clear();
        cold_pop_live_ = false;
        bcs_demote_live = false;
        if (swap_a_ev_armed_) {
            rt.event_host_reset(rt.copy_event(ev_swap_a_));
            swap_a_ev_armed_ = false;
        }
    }

    ze_event_handle_t alloc_cold_ev() {
        if (!use_bcs || cold_ev_count_ == 0) return nullptr;
        ensure_cold_ev_room(1);
        return rt.copy_event(cold_ev_base_ + (uint32_t)cold_ev_next_++);
    }

    int alloc_host_slot(const std::unordered_set<int>& busy_host_slots) {
        auto is_busy = [&](int s) {
            return busy_host_slots.count(s) || host_inflight_.count(s) || host_pop_inflight_.count(s);
        };
        auto pick = [&]() {
            return glm5_choose_slot_lfu(host_cap_slots, host_free_cursor, is_busy,
                                        [&](int s) { return host_slots[(size_t)s].occupied; },
                                        [&](int s) { return expert_freq_.get(host_slots[(size_t)s].key); },
                                        [&](int s) { return host_slots[(size_t)s].tick; });
        };
        Glm5SlotPick p = pick();
        if (p.slot < 0 && (host_inflight_.size() || host_pop_inflight_.size() || cold_pop_live_ || bcs_demote_live)) {
            if (use_bcs) {
                rt.sync_bcs();
                host_inflight_.clear();
                host_pop_inflight_.clear();
                cold_pop_live_ = false;
                bcs_demote_live = false;
                if (swap_a_ev_armed_) {
                    rt.event_host_reset(rt.copy_event(ev_swap_a_));
                    swap_a_ev_armed_ = false;
                }
            } else {
                host_inflight_.clear();
                host_pop_inflight_.clear();
                cold_pop_live_ = false;
            }
            p = pick();
        }
        if (p.slot < 0) {
            throw std::runtime_error("Fail-closed glm5_next: no free or evictable host expert slot (all slots busy/protected)");
        }
        host_free_cursor = (p.slot + 1) % std::max(1, host_cap_slots);
        host_clock_hand = host_free_cursor;
        HostSlot& vs = host_slots[(size_t)p.slot];
        if (vs.occupied) {
            auto it = host_slot_map.find(vs.key);
            if (it != host_slot_map.end() && it->second == p.slot) host_slot_map.erase(it);
            host_bytes -= slab_slot_stride;
            vs.occupied = false;
            ++stat_evictions;
            ++stat_host_displacements;
        }
        vs.dec_hits = 0;
        return p.slot;
    }

    // Allocate a genuinely free host slot without evicting any resident (or -1 when none is free).
    int alloc_host_free_slot_only(const std::unordered_set<int>& busy_host_slots) {
        for (int p = 0; p < host_cap_slots; ++p) {
            const int s = (host_free_cursor + p) % host_cap_slots;
            if (busy_host_slots.count(s) || host_inflight_.count(s) || host_pop_inflight_.count(s)) continue;
            if (host_slots[(size_t)s].occupied) continue;
            host_free_cursor = (s + 1) % std::max(1, host_cap_slots);
            return s;
        }
        return -1;
    }

    struct DemoteVictim {
        int slot = -1;
        uint64_t key = UINT64_MAX;
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
        XeFitqV4SlabExpertMeta xf{};
    };

    int alloc_slab_slot(const std::unordered_set<uint64_t>& pinned_keys,
                        const std::unordered_set<int>& reserved_slots, bool& need_drain_before_write,
                        DemoteVictim* victim_out) {
        const int cap = slab_cap_slots - loan_slots_;
        if (cap <= 0) throw std::runtime_error("Fail-closed glm5_next: expert slab fully lent to prefill scratch");
        const auto busy = [&](int s) {
            return reserved_slots.count(s) || pinned_keys.count(slab_slots[(size_t)s].key) != 0;
        };
        const auto occupied = [&](int s) { return slab_slots[(size_t)s].occupied; };
        const auto freq = [&](int s) { return expert_freq_.get(slab_slots[(size_t)s].key); };
        const auto tick = [&](int s) { return slab_slots[(size_t)s].tick; };
        const Glm5SlotPick p = glm5_choose_slot_lfu(cap, slab_free_cursor, busy, occupied, freq, tick);
        if (p.slot < 0) {
            throw std::runtime_error("Fail-closed glm5_next: all VRAM expert slab slots are protected; cannot allocate");
        }
        if (victim_out) *victim_out = DemoteVictim{};
        slab_free_cursor = (p.slot + 1) % cap;
        slab_clock_hand = slab_free_cursor;
        SlabSlot& vs = slab_slots[(size_t)p.slot];
        if (vs.occupied) {
            if (vs.last_use_epoch > gpu_synced_epoch) need_drain_before_write = true;
            if (victim_out) {
                victim_out->slot = p.slot;
                victim_out->key = vs.key;
                victim_out->kind = vs.dev.g.kind;
                victim_out->g_bits2 = vs.dev.g.bits2;
                victim_out->u_bits2 = vs.dev.u.bits2;
                victim_out->d_bits2 = vs.dev.d.bits2;
                victim_out->xf = vs.dev.xf_meta;
            }
            dev_slot_map.erase(vs.key);
            dev_expert_bytes -= vs.dev.bytes;
            vs.occupied = false;
            vs.key = UINT64_MAX;
            vs.tick = 0;
            vs.last_use_epoch = 0;
            ++stat_evictions;
            ++stat_vram_displacements;
        }
        return p.slot;
    }

    void finish_bcs_demote() {
        if (bcs_demote_live || cold_pop_live_) {
            if (use_bcs) rt.sync_bcs();
            host_inflight_.clear();
            host_pop_inflight_.clear();
            cold_pop_live_ = false;
            bcs_demote_live = false;
            if (swap_a_ev_armed_) {
                if (use_bcs) rt.event_host_reset(rt.copy_event(ev_swap_a_));
                swap_a_ev_armed_ = false;
            }
        }
    }

    // Call only after a host sync of CCS (all earlier device-side waits have passed) or a full BCS drain:
    // the copy events are idle and every host slot an in-flight BCS upload read is safe to reuse.
    void reset_bcs_events_after_sync() {
        if (use_bcs) {
            auto reset = [&](uint32_t idx, bool& armed) {
                if (!armed) return;
                rt.event_host_reset(rt.copy_event(idx));
                armed = false;
            };
            reset(kEvHostPromote, host_promote_ev_armed_);
            reset(kEvStreamDecode, stream_decode_ev_armed_);
            reset(kEvMtpHost, mtp_host_ev_armed_);
        }
        host_inflight_.clear();
    }

    // Batch-prepare all experts in `batch` (size <= slab_cap_slots):
    // Exclusive VRAM slab + zero-copy Host RAM slab + GPU dsv41_exl3_repack_expert + BCS async overlap.
    void prepare_expert_batch(int layer, const std::vector<int>& batch, std::vector<int>& out_slots,
                              const std::unordered_set<uint64_t>* extra_pinned = nullptr,
                              const std::vector<int>* extra_busy_host = nullptr) {
        out_slots.assign(batch.size(), -1);
        std::unordered_set<uint64_t> pinned;
        pinned.reserve(batch.size() * 2 + (extra_pinned ? extra_pinned->size() : 0));
        if (extra_pinned) pinned.insert(extra_pinned->begin(), extra_pinned->end());
        std::vector<size_t> miss_idx;
        for (size_t i = 0; i < batch.size(); ++i) {
            const uint64_t key = expert_key(layer, batch[i], cfg.routed_experts);
            pinned.insert(key);
            auto dit = dev_slot_map.find(key);
            if (dit != dev_slot_map.end()) {
                const int s = dit->second;
                slab_slots[(size_t)s].tick = ++expert_tick;
                slab_slots[(size_t)s].last_use_epoch = gpu_dispatch_epoch;
                out_slots[i] = s;
                ++stat_vram_hits;
            } else {
                miss_idx.push_back(i);
            }
        }
        if (miss_idx.empty()) return;

        // Classify misses into Host-RAM hits (zero-copy!) and Cold NVMe reads.
        struct HostHitInfo { size_t mi; int hslot; G5Linear::Kind kind; int g_b2, u_b2, d_b2; XeFitqV4SlabExpertMeta xf; };
        std::vector<HostHitInfo> ram_hits;
        std::vector<int> ram_hit_at_miss(miss_idx.size(), -1);
        std::vector<size_t> cold_pos;
        std::unordered_set<int> busy_host_slots;
        if (extra_busy_host) busy_host_slots.insert(extra_busy_host->begin(), extra_busy_host->end());
        for (size_t mi = 0; mi < miss_idx.size(); ++mi) {
            const int e = batch[miss_idx[mi]];
            const uint64_t key = expert_key(layer, e, cfg.routed_experts);
            auto hit = host_slot_map.find(key);
            if (hit != host_slot_map.end()) {
                const int hs = hit->second;
                const HostSlot& h = host_slots[(size_t)hs];
                ram_hit_at_miss[mi] = (int)ram_hits.size();
                ram_hits.push_back({mi, hs, h.kind, h.g_bits2, h.u_bits2, h.d_bits2, h.xf});
                busy_host_slots.insert(hs);
                host_slots[(size_t)hs].tick = ++expert_tick;
                ++stat_host_hits;
            } else {
                cold_pos.push_back(mi);
            }
        }

        // Allocate VRAM slots for every miss. Occupied victims are recorded before any metadata changes;
        // in transactional swap mode a victim of a RAM-hit promotion is paired with that hit's host slot.
        struct SwapPair {
            int vram_slot = -1;
            int host_slot = -1;
            int ram_idx = -1;
            size_t mi = 0;
            DemoteVictim victim;
        };
        std::vector<int> miss_slots(miss_idx.size(), -1);
        std::vector<DemoteVictim> normal_demotes;
        std::vector<SwapPair> swap_pairs;
        std::vector<char> ram_paired(ram_hits.size(), 0);
        bool need_drain = false;
        std::unordered_set<int> reserved_slots;
        const bool transactional_swap = swap_v2_ && use_bcs && host_tier_.erase_host_on_promote() &&
                                        host_cap_slots > 0 && d_demote_stage != nullptr;
        for (size_t mi = 0; mi < miss_idx.size(); ++mi) {
            DemoteVictim victim;
            const int s = alloc_slab_slot(pinned, reserved_slots, need_drain, &victim);
            reserved_slots.insert(s);
            miss_slots[mi] = s;
            const bool had_victim = victim.slot >= 0;
            if (had_victim) {
                const int ram_idx = ram_hit_at_miss[mi];
                if (transactional_swap && ram_idx >= 0 && host_slot_map.find(victim.key) == host_slot_map.end()) {
                    const HostHitInfo& rh = ram_hits[(size_t)ram_idx];
                    swap_pairs.push_back({s, rh.hslot, ram_idx, mi, victim});
                    ram_paired[(size_t)ram_idx] = 1;
                    ++stat_swaps;
                } else if (host_cap_slots > 0 &&
                           host_tier_.demote_on_evict(host_slot_map.find(victim.key) != host_slot_map.end())) {
                    normal_demotes.push_back(victim);
                }
            }
        }
        if (need_drain) {
            rt.sync();
            gpu_synced_epoch = gpu_dispatch_epoch;
            reset_bcs_events_after_sync();
        }

        // Exclusive promotions erase the promoted key's host mapping. With SWAP_V2 the host slot of a
        // displacement-paired promotion is immediately reassigned to the displaced VRAM victim A (zero capacity
        // loss); otherwise it becomes free once its upload completes.
        for (size_t ri = 0; ri < ram_hits.size(); ++ri) {
            if (!host_tier_.erase_host_on_promote()) continue;
            const HostHitInfo& rh = ram_hits[ri];
            const uint64_t key = expert_key(layer, batch[miss_idx[rh.mi]], cfg.routed_experts);
            if (ram_paired[ri]) continue;
            auto hit = host_slot_map.find(key);
            need(hit != host_slot_map.end() && hit->second == rh.hslot, "exclusive host promotion mapping mismatch");
            host_slot_map.erase(hit);
            HostSlot& h = host_slots[(size_t)rh.hslot];
            h.occupied = false;
            h.dec_hits = 0;
            host_bytes -= slab_slot_stride;
        }
        for (const SwapPair& sp : swap_pairs) {
            const HostHitInfo& rh = ram_hits[(size_t)sp.ram_idx];
            const uint64_t bkey = expert_key(layer, batch[miss_idx[rh.mi]], cfg.routed_experts);
            auto hit = host_slot_map.find(bkey);
            need(hit != host_slot_map.end() && hit->second == sp.host_slot, "swap host mapping mismatch");
            host_slot_map.erase(hit);
            HostSlot& h = host_slots[(size_t)sp.host_slot];
            h.key = sp.victim.key;
            h.tick = ++expert_tick;
            h.occupied = true;
            h.dec_hits = 0;
            h.kind = sp.victim.kind;
            h.g_bits2 = sp.victim.g_bits2;
            h.u_bits2 = sp.victim.u_bits2;
            h.d_bits2 = sp.victim.d_bits2;
            h.xf = sp.victim.xf;
            host_slot_map[sp.victim.key] = sp.host_slot;
            host_inflight_.insert(sp.host_slot);
        }

        // Assign host destinations for non-paired victim demotions.
        std::vector<int> normal_dest(normal_demotes.size(), -1);
        for (size_t i = 0; i < normal_demotes.size(); ++i) {
            const DemoteVictim& dv = normal_demotes[i];
            const int hs = alloc_host_slot(busy_host_slots);
            HostSlot& h = host_slots[(size_t)hs];
            h.key = dv.key;
            h.tick = ++expert_tick;
            h.occupied = true;
            h.dec_hits = 0;
            h.kind = dv.kind;
            h.g_bits2 = dv.g_bits2;
            h.u_bits2 = dv.u_bits2;
            h.d_bits2 = dv.d_bits2;
            h.xf = dv.xf;
            host_slot_map[dv.key] = hs;
            host_bytes += slab_slot_stride;
            normal_dest[i] = hs;
        }

        uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
        const auto th0 = std::chrono::steady_clock::now();

        // 1) Demotions + RAM-hit promotions. In-order BCS per victim chunk (<= stage_cap_slots):
        //    copy_bcs(A: VRAM -> stage), h2d_bcs(B: host hb -> VRAM), d2h_bcs(A: stage -> hb).
        //    A swap therefore reuses B's vacated host slot with zero capacity loss; CCS waits on the
        //    B-ready promote event before compute, while hb stays busy until A-host-ready.
        if (use_bcs) {
            finish_bcs_demote();
            if (!ram_hits.empty() && host_promote_ev_armed_) {
                rt.sync();
                gpu_synced_epoch = gpu_dispatch_epoch;
                reset_bcs_events_after_sync();
            }
            ze_event_handle_t promote_ev = rt.copy_event(kEvHostPromote);
            size_t ram_h2d_left = ram_hits.size();
            size_t swap_d2h_left = swap_pairs.size();
            ze_event_handle_t swap_a_ev = swap_d2h_left > 0 ? rt.copy_event(ev_swap_a_) : nullptr;
            auto enqueue_ram_h2d = [&](const HostHitInfo& rh, int slot) {
                const bool last = (--ram_h2d_left == 0);
                rt.h2d_bcs(dev_base + (uint64_t)slot * slab_slot_stride, host_slot_ptr(rh.hslot),
                           (size_t)slab_slot_stride, last ? promote_ev : nullptr);
                host_inflight_.insert(rh.hslot);
            };
            struct VictimMove { int vram_slot; int dest_host; int ram_idx; };
            std::vector<VictimMove> moves;
            moves.reserve(swap_pairs.size() + normal_demotes.size());
            for (const SwapPair& sp : swap_pairs) moves.push_back({sp.vram_slot, sp.host_slot, sp.ram_idx});
            for (size_t i = 0; i < normal_demotes.size(); ++i) {
                moves.push_back({normal_demotes[i].slot, normal_dest[i], -1});
            }
            const size_t stage_cap = (size_t)std::max(1, stage_cap_slots);
            uint8_t* stg_base = static_cast<uint8_t*>(d_demote_stage);
            bool used_bcs_stage = d_demote_stage != nullptr;
            if (used_bcs_stage && !moves.empty()) {
                for (size_t m0 = 0; m0 < moves.size(); m0 += stage_cap) {
                    const size_t m1 = std::min(moves.size(), m0 + stage_cap);
                    const size_t mn = m1 - m0;
                    for (size_t i = 0; i < mn; ++i) {
                        rt.copy_bcs(stg_base + (uint64_t)i * slab_slot_stride,
                                    dev_base + (uint64_t)moves[m0 + i].vram_slot * slab_slot_stride,
                                    (size_t)slab_slot_stride, nullptr);
                    }
                    for (size_t i = 0; i < mn; ++i) {
                        const VictimMove& mv = moves[m0 + i];
                        if (mv.ram_idx >= 0) enqueue_ram_h2d(ram_hits[(size_t)mv.ram_idx], mv.vram_slot);
                    }
                    for (size_t i = 0; i < mn; ++i) {
                        const VictimMove& mv = moves[m0 + i];
                        const bool is_swap = mv.ram_idx >= 0;
                        ze_event_handle_t sig = nullptr;
                        if (is_swap) {
                            const bool last = (--swap_d2h_left == 0);
                            if (last) {
                                sig = swap_a_ev;
                                swap_a_ev_armed_ = true;
                            }
                            host_inflight_.insert(mv.dest_host);
                        }
                        rt.d2h_bcs(host_slot_ptr(mv.dest_host), stg_base + (uint64_t)i * slab_slot_stride,
                                   (size_t)slab_slot_stride, sig);
                    }
                }
            } else if (!moves.empty()) {
                for (const VictimMove& mv : moves) {
                    const bool is_swap = mv.ram_idx >= 0;
                    if (is_swap) enqueue_ram_h2d(ram_hits[(size_t)mv.ram_idx], mv.vram_slot);
                    if (is_swap) {
                        const bool last = (--swap_d2h_left == 0);
                        if (last) {
                            rt.d2h_bcs(host_slot_ptr(mv.dest_host),
                                       dev_base + (uint64_t)mv.vram_slot * slab_slot_stride,
                                       (size_t)slab_slot_stride, swap_a_ev);
                            swap_a_ev_armed_ = true;
                        } else {
                            rt.d2h_bcs(host_slot_ptr(mv.dest_host),
                                       dev_base + (uint64_t)mv.vram_slot * slab_slot_stride,
                                       (size_t)slab_slot_stride, nullptr);
                        }
                        host_inflight_.insert(mv.dest_host);
                    } else {
                        rt.d2h_bcs(host_slot_ptr(mv.dest_host),
                                   dev_base + (uint64_t)mv.vram_slot * slab_slot_stride,
                                   (size_t)slab_slot_stride, nullptr);
                    }
                }
                bcs_demote_live = true;
            }
            if (used_bcs_stage && !moves.empty()) bcs_demote_live = true;
            // Unpaired RAM hits upload into free VRAM slots after the victim chunks.
            for (size_t ri = 0; ri < ram_hits.size(); ++ri) {
                if (ram_paired[ri]) continue;
                const HostHitInfo& rh = ram_hits[ri];
                enqueue_ram_h2d(rh, miss_slots[rh.mi]);
            }
            // Slab metadata for every RAM hit now that victim metadata was captured.
            for (size_t ri = 0; ri < ram_hits.size(); ++ri) {
                const HostHitInfo& rh = ram_hits[ri];
                const int e = batch[miss_idx[rh.mi]];
                const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                const int s = miss_slots[rh.mi];
                SlabSlot& sl = slab_slots[(size_t)s];
                sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = rh.kind;
                sl.dev.g.bits2 = rh.g_b2;
                sl.dev.u.bits2 = rh.u_b2;
                sl.dev.d.bits2 = rh.d_b2;
                apply_slab_xefitq_meta(s, rh.xf);
                sl.dev.bytes = slab_slot_stride;
                sl.key = key;
                sl.tick = ++expert_tick;
                sl.last_use_epoch = gpu_dispatch_epoch;
                sl.occupied = true;
                dev_slot_map[key] = s;
                dev_expert_bytes += sl.dev.bytes;
                out_slots[miss_idx[rh.mi]] = s;
            }
            if (!ram_hits.empty()) {
                rt.ccs_wait(promote_ev);
                host_promote_ev_armed_ = true;
            }
        } else {
            // No copy engine: synchronous fallback (transactional swap disabled).
            for (size_t i = 0; i < normal_demotes.size(); ++i) {
                const DemoteVictim& dv = normal_demotes[i];
                rt.d2h(host_slot_ptr(normal_dest[i]),
                       dev_base + (uint64_t)dv.slot * slab_slot_stride, (size_t)slab_slot_stride);
            }
            if (!normal_demotes.empty()) {
                rt.sync();
                gpu_synced_epoch = gpu_dispatch_epoch;
            }
            for (size_t ri = 0; ri < ram_hits.size(); ++ri) {
                const HostHitInfo& rh = ram_hits[ri];
                const int e = batch[miss_idx[rh.mi]];
                const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                const int s = miss_slots[rh.mi];
                rt.h2d(dev_base + (uint64_t)s * slab_slot_stride, host_slot_ptr(rh.hslot), (size_t)slab_slot_stride);
                SlabSlot& sl = slab_slots[(size_t)s];
                sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = rh.kind;
                sl.dev.g.bits2 = rh.g_b2;
                sl.dev.u.bits2 = rh.u_b2;
                sl.dev.d.bits2 = rh.d_b2;
                apply_slab_xefitq_meta(s, rh.xf);
                sl.dev.bytes = slab_slot_stride;
                sl.key = key;
                sl.tick = ++expert_tick;
                sl.last_use_epoch = gpu_dispatch_epoch;
                sl.occupied = true;
                dev_slot_map[key] = s;
                dev_expert_bytes += sl.dev.bytes;
                out_slots[miss_idx[rh.mi]] = s;
            }
            if (!ram_hits.empty()) {
                rt.sync();
                gpu_synced_epoch = gpu_dispatch_epoch;
                host_inflight_.clear();
            }
        }
        const auto th1 = std::chrono::steady_clock::now();
        stat_h2d_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();

        // 2) Cold NVMe reads -> GPU dsv41_exl3_repack_expert (or CPU fallback for FP8 / tiny tests).
        if (!cold_pos.empty()) {
            const auto tc0 = std::chrono::steady_clock::now();
            const size_t chunk_cap = (size_t)std::max(1, stage_cap_slots);
            ze_kernel_handle_t k_repack = gpu_repack_ok ? k_.exl3_repack_expert : nullptr;
            const bool pipelined = cold_pipe_ && use_bcs && gpu_repack_ok && k_repack != nullptr && h_raw_lanes_ == 2;
            // In exclusive mode a cold expert loaded into VRAM must NOT also occupy a host slot (otherwise
            // VRAM+RAM hold duplicate copies and lose half the host capacity). Only inclusive mode mirrors here.
            const bool host_populate = host_cap_slots > 0 && !opt.host_tier_disabled && !host_tier_.erase_host_on_promote();
            struct PopCand { int dev_slot; int host_slot; };
            std::vector<PopCand> pop_cands;
            ze_event_handle_t last_repack_ev = nullptr;
            for (size_t c0 = 0; c0 < cold_pos.size(); c0 += chunk_cap) {
                const size_t c1 = std::min(cold_pos.size(), c0 + chunk_cap);
                const size_t cn = c1 - c0;
                std::vector<int> es(cn);
                for (size_t local = 0; local < cn; ++local) es[local] = batch[miss_idx[cold_pos[c0 + local]]];
                bool use_pre_cold = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
                use_pre_cold = (c0 == 0) && pre_cold_matches(layer, es);
#endif
                const int hlane = use_pre_cold ? 0 : (pipelined ? (cold_pipe_lane_++ & 1) : 0);
                uint8_t* hstage = h_raw_stage + (uint64_t)hlane * h_raw_lane_bytes_;
                if (!use_pre_cold && pipelined && cold_host_lane_up_ev_[hlane] != nullptr) {
                    // The previous BCS upload from this pinned host lane must have read it before the CPU reuses it.
                    rt.event_host_sync(cold_host_lane_up_ev_[hlane]);
                }
                std::vector<RawColdMeta> metas(cn);
                bool io_done = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
                if (use_pre_cold) {
                    std::string err;
                    cold_io_->wait_async(pre_cold_batch_, {}, nullptr, err);
                    pre_cold_submitted_ = false;
                    if (!err.empty()) throw std::runtime_error("glm5_next io_uring PRE_COLD read: " + err);
                    if (pre_cold_batch_.done != pre_cold_batch_.tasks.size()) {
                        throw std::runtime_error("glm5_next io_uring PRE_COLD read: incomplete batch");
                    }
                    metas = pre_cold_metas_;
                    pre_cold_metas_.clear();
                    pre_cold_experts_.clear();
                    pre_cold_layer_ = -1;
                    if (xefitq) {
                        for (size_t local = 0; local < cn; ++local) {
                            finalize_xefitq_cold_slot_host(hstage + (uint64_t)local * slab_slot_stride, metas[local]);
                        }
                    }
                    io_done = true;
                } else if (gpu_repack_ok || !exl3) {
                    io_done = read_cold_experts_io_uring(layer, es, hstage, metas);
                }
#endif
                if (!io_done) {
                    if (cn == 1) {
                        const int e = batch[miss_idx[cold_pos[c0]]];
                        metas[0] = read_cold_expert_into(layer, e, hstage, gpu_repack_ok, std::max(1, opt.io_threads));
                    } else {
                        if (!cold_pool_) {
                            cold_pool_ = std::make_unique<ColdReadPool>((size_t)std::max(1, std::min(8, opt.io_threads * 2)));
                        }
                        cold_pool_->run(cn, [&](size_t local) {
                            const int e = batch[miss_idx[cold_pos[c0 + local]]];
                            metas[local] = read_cold_expert_into(
                                layer, e, hstage + (uint64_t)local * slab_slot_stride, gpu_repack_ok, 1);
                        });
                    }
                }

                if (gpu_repack_ok) {
                    if (pipelined) {
                        // Double-buffered pinned host staging + device raw lanes: BCS uploads chunk i while the
                        // CCS repack of chunk i-1 runs and the host reads chunk i+1 into the other host lane.
                        const int dlane = hlane;
                        ensure_cold_ev_room(2);
                        uint8_t* raw_dev = static_cast<uint8_t*>(d_raw_stage) + (uint64_t)dlane * d_raw_lane_bytes;
                        ze_event_handle_t up_ev = alloc_cold_ev();
                        ze_event_handle_t rep_ev = alloc_cold_ev();
                        if (cold_lane_repack_ev_[dlane] != nullptr) rt.bcs_wait(cold_lane_repack_ev_[dlane]);
                        rt.h2d_bcs(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride), up_ev);
                        rt.ccs_wait(up_ev);
                        cold_host_lane_up_ev_[hlane] = up_ev;
                        for (size_t local = 0; local < cn; ++local) {
                            const size_t mi = cold_pos[c0 + local];
                            const int s = miss_slots[mi];
                            const uint32_t ng = dsv41_repack_groups(metas[local].rp);
                            rt.launch(k_repack, ng, 1u, 1u, 256u, 1u, 1u,
                                      raw_dev + (uint64_t)local * slab_slot_stride,
                                      dev_base + (uint64_t)s * slab_slot_stride,
                                      metas[local].rp);
                        }
                        rt.ccs_barrier_signal(rep_ev);
                        cold_lane_repack_ev_[dlane] = rep_ev;
                        last_repack_ev = rep_ev;
                    } else {
                        // Legacy single-host-staging path (XE_GLM5_COLD_PIPE=0) or non-pipelined fallback.
                        const int lane = use_bcs ? raw_lane_next_ : 0;
                        if (use_bcs) raw_lane_next_ = (raw_lane_next_ + 1) % kRawLanes;
                        uint8_t* raw_dev = static_cast<uint8_t*>(d_raw_stage) + (uint64_t)lane * d_raw_lane_bytes;
                        ze_event_handle_t lane_ev = use_bcs ? rt.copy_event(kEvRawLane + (uint32_t)lane) : nullptr;
                        if (use_bcs) {
                            if (raw_lane_armed_[lane]) rt.bcs_wait(lane_ev);
                            rt.h2d_bcs(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride), nullptr);
                            rt.sync_bcs();  // the host staging buffer is reused by the next chunk's reads
                            host_inflight_.clear();
                            host_pop_inflight_.clear();
                            cold_pop_live_ = false;
                            bcs_demote_live = false;
                            if (swap_a_ev_armed_) {
                                rt.event_host_reset(rt.copy_event(ev_swap_a_));
                                swap_a_ev_armed_ = false;
                            }
                            if (raw_lane_armed_[lane]) {
                                rt.event_host_reset(lane_ev);
                                raw_lane_armed_[lane] = false;
                            }
                        } else {
                            rt.h2d(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride));
                        }
                        for (size_t local = 0; local < cn; ++local) {
                            const size_t mi = cold_pos[c0 + local];
                            const int s = miss_slots[mi];
                            const uint32_t ng = dsv41_repack_groups(metas[local].rp);
                            rt.launch(k_repack, ng, 1u, 1u, 256u, 1u, 1u,
                                      raw_dev + (uint64_t)local * slab_slot_stride,
                                      dev_base + (uint64_t)s * slab_slot_stride,
                                      metas[local].rp);
                        }
                        if (use_bcs) {
                            rt.ccs_barrier_signal(lane_ev);
                            raw_lane_armed_[lane] = true;
                            last_repack_ev = lane_ev;
                        } else {
                            rt.sync();
                            gpu_synced_epoch = gpu_dispatch_epoch;
                        }
                    }
                } else {
                    for (size_t local = 0; local < cn; ++local) {
                        const size_t mi = cold_pos[c0 + local];
                        const int s = miss_slots[mi];
                        rt.h2d(dev_base + (uint64_t)s * slab_slot_stride,
                               hstage + (uint64_t)local * slab_slot_stride, (size_t)slab_slot_stride);
                    }
                    rt.sync();
                    gpu_synced_epoch = gpu_dispatch_epoch;
                }

                for (size_t local = 0; local < cn; ++local) {
                    const size_t mi = cold_pos[c0 + local];
                    const int e = batch[miss_idx[mi]];
                    const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                    const int s = miss_slots[mi];
                    const bool compulsory = glm5_classify_cold_read(ever_resident_, key);
                    if (compulsory) ++stat_compulsory_cold;
                    else ++stat_repeat_cold;
                    SlabSlot& sl = slab_slots[(size_t)s];
                    sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = metas[local].kind;
                    sl.dev.g.bits2 = metas[local].g_bits2;
                    sl.dev.u.bits2 = metas[local].u_bits2;
                    sl.dev.d.bits2 = metas[local].d_bits2;
                    apply_slab_xefitq_meta(s, metas[local].xf);
                    sl.dev.bytes = slab_slot_stride;
                    sl.key = key; sl.tick = ++expert_tick; sl.last_use_epoch = gpu_dispatch_epoch; sl.occupied = true;
                    dev_slot_map[key] = s;
                    dev_expert_bytes += sl.dev.bytes;
                    out_slots[miss_idx[mi]] = s;
                    // Prefill cold-stream host population: cache the freshly loaded expert into a genuinely
                    // free host slot (never evicting a resident) so later prefills/decode hit RAM instead of NVMe.
                    if (host_populate && host_slot_map.find(key) == host_slot_map.end()) {
                        const int hs = alloc_host_free_slot_only(busy_host_slots);
                        if (hs >= 0) {
                            HostSlot& h = host_slots[(size_t)hs];
                            h.key = key; h.tick = ++expert_tick; h.occupied = true; h.dec_hits = 0;
                            h.kind = metas[local].kind;
                            h.g_bits2 = metas[local].g_bits2;
                            h.u_bits2 = metas[local].u_bits2;
                            h.d_bits2 = metas[local].d_bits2;
                            h.xf = metas[local].xf;
                            host_slot_map[key] = hs;
                            host_bytes += slab_slot_stride;
                            if (gpu_repack_ok) {
                                host_pop_inflight_.insert(hs);
                                cold_pop_live_ = true;
                                pop_cands.push_back({s, hs});
                            } else {
                                std::memcpy(host_slot_ptr(hs), hstage + (uint64_t)local * slab_slot_stride,
                                            (size_t)slab_slot_stride);
                            }
                        }
                    }
                }
            }
            if (!pop_cands.empty()) {
                if (pipelined) {
                    need(last_repack_ev != nullptr, "cold host population without a repack barrier");
                    rt.bcs_wait(last_repack_ev);
                    for (const PopCand& pc : pop_cands) {
                        rt.d2h_bcs(host_slot_ptr(pc.host_slot),
                                   dev_base + (uint64_t)pc.dev_slot * slab_slot_stride,
                                   (size_t)slab_slot_stride, nullptr);
                    }
                    cold_pop_live_ = true;
                } else if (use_bcs && last_repack_ev != nullptr) {
                    rt.bcs_wait(last_repack_ev);
                    for (const PopCand& pc : pop_cands) {
                        rt.d2h_bcs(host_slot_ptr(pc.host_slot),
                                   dev_base + (uint64_t)pc.dev_slot * slab_slot_stride,
                                   (size_t)slab_slot_stride, nullptr);
                    }
                    cold_pop_live_ = true;
                } else {
                    for (const PopCand& pc : pop_cands) {
                        rt.d2h(host_slot_ptr(pc.host_slot),
                               dev_base + (uint64_t)pc.dev_slot * slab_slot_stride,
                               (size_t)slab_slot_stride);
                    }
                    rt.sync();
                    host_pop_inflight_.clear();
                    cold_pop_live_ = false;
                }
            }
            const auto tc1 = std::chrono::steady_clock::now();
            stat_cold_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            stat_cold_reads += cold_pos.size();
        }
    }

    // Zero-Belady grouped-prefill cold tail-streaming: reads cold EXL3 experts from disk and repacks them
    // straight into the wave's tail streaming slots [slab_cap_slots + bank*16 ..) without evicting a single
    // persistent VRAM or host RAM slot. If genuinely free host RAM slots remain (initial warmup), copies the
    // repacked expert into a free host slot over BCS (zero evictions, zero duplicates with persistent VRAM).
    void stream_cold_experts_into_tail_bank(int layer, const std::vector<int>& cold_e,
                                            const std::vector<int>& tail_slots,
                                            const std::vector<int>& busy_host) {
        if (cold_e.empty()) return;
        need(cold_e.size() == tail_slots.size(), "cold tail-stream size mismatch");
        need(gpu_repack_ok && k_.exl3_repack_expert != nullptr, "cold tail-streaming requires GPU EXL3 repack");
        const auto tc0 = std::chrono::steady_clock::now();
        const size_t chunk_cap = (size_t)std::max(1, stage_cap_slots);
        uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
        ze_kernel_handle_t k_repack = k_.exl3_repack_expert;
        const bool pipelined = cold_pipe_ && use_bcs && h_raw_lanes_ == 2;
        const bool can_free_host_pop = host_cap_slots > 0 && !opt.host_tier_disabled;
        std::unordered_set<int> busy_host_set(busy_host.begin(), busy_host.end());
        struct PopCand { int dev_slot; int host_slot; };
        std::vector<PopCand> pop_cands;

        for (size_t c0 = 0; c0 < cold_e.size(); c0 += chunk_cap) {
            const size_t c1 = std::min(cold_e.size(), c0 + chunk_cap);
            const size_t cn = c1 - c0;
            const int lane = pipelined ? (cold_pipe_lane_++ & 1) : 0;
            uint8_t* hstage = h_raw_stage + (uint64_t)lane * h_raw_lane_bytes_;
            if (pipelined && cold_host_lane_up_ev_[lane] != nullptr) {
                rt.event_host_sync(cold_host_lane_up_ev_[lane]);
            }
            std::vector<RawColdMeta> metas(cn);
            bool io_done = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
            {
                std::vector<int> es(cold_e.begin() + (ptrdiff_t)c0, cold_e.begin() + (ptrdiff_t)c1);
                io_done = read_cold_experts_io_uring(layer, es, hstage, metas);
            }
#endif
            if (!io_done) {
                if (cn == 1) {
                    metas[0] = read_cold_expert_into(layer, cold_e[c0], hstage, true, std::max(1, opt.io_threads));
                } else {
                    if (!cold_pool_) {
                        cold_pool_ = std::make_unique<ColdReadPool>((size_t)std::max(1, std::min(8, opt.io_threads * 2)));
                    }
                    cold_pool_->run(cn, [&](size_t local) {
                        metas[local] = read_cold_expert_into(
                            layer, cold_e[c0 + local], hstage + (uint64_t)local * slab_slot_stride, true, 1);
                    });
                }
            }

            // Decide free-host-slot population before allocating events so ensure_cold_ev_room never wraps mid-chunk.
            pop_cands.clear();
            for (size_t local = 0; local < cn; ++local) {
                const int e = cold_e[c0 + local];
                const int vs = tail_slots[c0 + local];
                const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                const bool compulsory = glm5_classify_cold_read(ever_resident_, key);
                if (compulsory) ++stat_compulsory_cold;
                else ++stat_repeat_cold;
                SlabSlot& sl = slab_slots[(size_t)vs];
                sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = metas[local].kind;
                sl.dev.g.bits2 = metas[local].g_bits2;
                sl.dev.u.bits2 = metas[local].u_bits2;
                sl.dev.d.bits2 = metas[local].d_bits2;
                apply_slab_xefitq_meta(vs, metas[local].xf);
                sl.key = key;
                sl.tick = ++expert_tick;
                sl.last_use_epoch = gpu_dispatch_epoch;
                sl.occupied = false;
                if (can_free_host_pop && host_slot_map.find(key) == host_slot_map.end() &&
                    dev_slot_map.find(key) == dev_slot_map.end()) {
                    const int hs = alloc_host_free_slot_only(busy_host_set);
                    if (hs >= 0) {
                        HostSlot& h = host_slots[(size_t)hs];
                        h.key = key;
                        h.tick = ++expert_tick;
                        h.occupied = true;
                        h.dec_hits = 0;
                        h.kind = metas[local].kind;
                        h.g_bits2 = metas[local].g_bits2;
                        h.u_bits2 = metas[local].u_bits2;
                        h.d_bits2 = metas[local].d_bits2;
                        h.xf = metas[local].xf;
                        host_slot_map[key] = hs;
                        host_bytes += slab_slot_stride;
                        busy_host_set.insert(hs);
                        host_pop_inflight_.insert(hs);
                        cold_pop_live_ = true;
                        pop_cands.push_back({vs, hs});
                    }
                }
            }

            if (pipelined) {
                ensure_cold_ev_room(pop_cands.empty() ? 2 : 3);
                uint8_t* raw_dev = static_cast<uint8_t*>(d_raw_stage) + (uint64_t)lane * d_raw_lane_bytes;
                ze_event_handle_t up_ev = alloc_cold_ev();
                ze_event_handle_t rep_ev = alloc_cold_ev();
                ze_event_handle_t pop_ev = pop_cands.empty() ? nullptr : alloc_cold_ev();
                if (cold_lane_repack_ev_[lane] != nullptr) rt.bcs_wait(cold_lane_repack_ev_[lane]);
                rt.h2d_bcs(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride), up_ev);
                cold_host_lane_up_ev_[lane] = up_ev;
                rt.ccs_wait(up_ev);
                for (size_t local = 0; local < cn; ++local) {
                    const int vs = tail_slots[c0 + local];
                    const uint32_t ng = dsv41_repack_groups(metas[local].rp);
                    rt.launch(k_repack, ng, 1u, 1u, 256u, 1u, 1u,
                              raw_dev + (uint64_t)local * slab_slot_stride,
                              dev_base + (uint64_t)vs * slab_slot_stride,
                              metas[local].rp);
                }
                rt.ccs_barrier_signal(rep_ev);
                cold_lane_repack_ev_[lane] = rep_ev;
                if (!pop_cands.empty()) {
                    // Copy freshly repacked tail slots into genuinely free host RAM slots; CCS waits on pop_ev
                    // so the tail bank cannot be overwritten on a later wave before BCS finishes reading it.
                    rt.bcs_wait(rep_ev);
                    for (size_t i = 0; i < pop_cands.size(); ++i) {
                        const bool last = (i + 1 == pop_cands.size());
                        rt.d2h_bcs(host_slot_ptr(pop_cands[i].host_slot),
                                   dev_base + (uint64_t)pop_cands[i].dev_slot * slab_slot_stride,
                                   (size_t)slab_slot_stride, last ? pop_ev : nullptr);
                    }
                    rt.ccs_wait(pop_ev);
                }
            } else {
                const int rlane = use_bcs ? raw_lane_next_ : 0;
                if (use_bcs) raw_lane_next_ = (raw_lane_next_ + 1) % kRawLanes;
                uint8_t* raw_dev = static_cast<uint8_t*>(d_raw_stage) + (uint64_t)rlane * d_raw_lane_bytes;
                ze_event_handle_t lane_ev = use_bcs ? rt.copy_event(kEvRawLane + (uint32_t)rlane) : nullptr;
                if (use_bcs) {
                    if (raw_lane_armed_[rlane]) rt.bcs_wait(lane_ev);
                    rt.h2d_bcs(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride), nullptr);
                    rt.sync_bcs();
                    host_inflight_.clear();
                    host_pop_inflight_.clear();
                    cold_pop_live_ = false;
                    bcs_demote_live = false;
                    if (swap_a_ev_armed_) {
                        rt.event_host_reset(rt.copy_event(ev_swap_a_));
                        swap_a_ev_armed_ = false;
                    }
                    if (raw_lane_armed_[rlane]) {
                        rt.event_host_reset(lane_ev);
                        raw_lane_armed_[rlane] = false;
                    }
                } else {
                    rt.h2d(raw_dev, hstage, (size_t)((uint64_t)cn * slab_slot_stride));
                }
                for (size_t local = 0; local < cn; ++local) {
                    const int vs = tail_slots[c0 + local];
                    const uint32_t ng = dsv41_repack_groups(metas[local].rp);
                    rt.launch(k_repack, ng, 1u, 1u, 256u, 1u, 1u,
                              raw_dev + (uint64_t)local * slab_slot_stride,
                              dev_base + (uint64_t)vs * slab_slot_stride,
                              metas[local].rp);
                }
                if (use_bcs) {
                    rt.ccs_barrier_signal(lane_ev);
                    raw_lane_armed_[rlane] = true;
                    if (!pop_cands.empty()) {
                        rt.bcs_wait(lane_ev);
                        for (const PopCand& pc : pop_cands) {
                            rt.d2h_bcs(host_slot_ptr(pc.host_slot),
                                       dev_base + (uint64_t)pc.dev_slot * slab_slot_stride,
                                       (size_t)slab_slot_stride, nullptr);
                        }
                        rt.sync_bcs();
                        host_pop_inflight_.clear();
                        cold_pop_live_ = false;
                    }
                } else {
                    rt.sync();
                    gpu_synced_epoch = gpu_dispatch_epoch;
                    for (const PopCand& pc : pop_cands) {
                        rt.d2h(host_slot_ptr(pc.host_slot),
                               dev_base + (uint64_t)pc.dev_slot * slab_slot_stride,
                               (size_t)slab_slot_stride);
                    }
                    if (!pop_cands.empty()) {
                        rt.sync();
                        host_pop_inflight_.clear();
                        cold_pop_live_ = false;
                    }
                }
            }
        }
        const auto tc1 = std::chrono::steady_clock::now();
        stat_cold_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        stat_cold_reads += cold_e.size();
    }

    void* load_norm(const std::string& name) {
        return upload_bf16_tensor(rt, st.get(name));
    }

    HcW load_hc(const std::string& lp, const char* tag) {
        HcW h;
        const std::string p = lp + "hc_" + tag + "_";
        h.fn = upload_f32_tensor(rt, st.get(p + "fn"));
        h.base = upload_f32_tensor(rt, st.get(p + "base"));
        h.scale = upload_f32_tensor(rt, st.get(p + "scale"));
        return h;
    }

    void load_kda(LayerW& lw, const std::string& lp, SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "self_attn";
        const int qd = cfg.linear_qkv_dim();
        if (xefitq && XeFitqV4Linear::has_layer(st, p + ".qkv_proj")) {
            lw.kda.qkv = load_xefitq_linear(rt, st, p + ".qkv_proj", 3 * qd, cfg.hidden, &stream);
            lw.kda.conv = upload_bf16_tensor(rt, st.get(p + ".conv1d.weight"));
        } else if (exl3) {
            lw.kda.qkv = load_exl3_linear(rt, st, p + ".qkv_proj", 3 * qd, cfg.hidden, opt.io_threads);
            lw.kda.conv = upload_bf16_tensor(rt, st.get(p + ".conv1d.weight"));
        } else {
            lw.kda.qkv = load_split_kda_qkv(rt, st, p, qd, cfg.hidden, stream);
            // Concatenate q|k|v depthwise conv rows to the same fused layout.
            std::vector<uint16_t> all;
            for (const char* x : {"q", "k", "v"}) {
                auto one = tensor_as_bf16(st.get(p + "." + x + "_conv1d.weight"));
                all.insert(all.end(), one.begin(), one.end());
            }
            lw.kda.conv = rt.alloc_device(all.size() * 2, 64);
            rt.h2d(lw.kda.conv, all.data(), all.size() * 2);
            rt.sync();
        }
        lw.kda.f_a = load_linear(rt, st, p + ".f_a_proj", cfg.linear_head_dim, cfg.hidden, false, &stream);
        lw.kda.f_b = load_linear(rt, st, p + ".f_b_proj", qd, cfg.linear_head_dim, false, &stream);
        lw.kda.g_a = load_linear(rt, st, p + ".g_a_proj", cfg.linear_head_dim, cfg.hidden, false, &stream);
        lw.kda.g_b = load_linear(rt, st, p + ".g_b_proj", qd, cfg.linear_head_dim, false, &stream);
        lw.kda.b = load_linear(rt, st, p + ".b_proj", cfg.linear_num_heads, cfg.hidden, false, &stream);
        lw.kda.o = load_linear(rt, st, p + ".o_proj", cfg.hidden, qd, exl3, &stream, opt.io_threads);
        lw.kda.dt_bias = upload_f32_tensor(rt, st.get(p + ".dt_bias"));
        lw.kda.a_log = upload_f32_tensor(rt, st.get(p + ".A_log"));
        lw.kda.o_norm = upload_bf16_tensor(rt, st.get(p + ".o_norm.weight"));
    }

    void load_sparse(LayerW& lw, const std::string& lp, SafetensorsStore::H2DStream& stream) {
        load_sparse_from(st, exl3, lw, lp, stream);
    }

    // `st` is shadowed on purpose: the layer-45 draft block reads its tensors from the sidecar store, and its
    // attention projections are FP8 + BF16 whatever the backbone's quantization is (lin_exl3 = false).
    void load_sparse_from(const SafetensorsStore& st, bool exl3, LayerW& lw, const std::string& lp,
                          SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "self_attn";
        const int Hh = cfg.attention_heads;
        lw.sparse.q_a = load_linear(rt, st, p + ".q_a_proj", cfg.q_lora_rank, cfg.hidden, exl3, &stream, opt.io_threads);
        lw.sparse.q_b = load_linear(rt, st, p + ".q_b_proj", Hh * cfg.qk_head_dim, cfg.q_lora_rank, exl3, &stream, opt.io_threads);
        lw.sparse.kv_a = load_linear(rt, st, p + ".kv_a_proj_with_mqa", cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                                     cfg.hidden, exl3, &stream, opt.io_threads);
        lw.sparse.o = load_linear(rt, st, p + ".o_proj", cfg.hidden, Hh * cfg.v_head_dim, exl3, &stream, opt.io_threads);
        lw.sparse.q_norm = upload_bf16_tensor(rt, st.get(p + ".q_a_layernorm.weight"));
        lw.sparse.kv_norm = upload_bf16_tensor(rt, st.get(p + ".kv_a_layernorm.weight"));
        if (mla_vnni_active_) {
            auto h = tensor_as_bf16(st.get(p + ".kv_b_proj.weight"));
            if (h.size() != static_cast<size_t>(Hh) * 512u * 512u) {
                throw std::runtime_error("Fail-closed: unexpected kv_b_proj.weight size for VNNI pack");
            }
            std::vector<uint32_t> packed(static_cast<size_t>(Hh) * 131072u);
            glm5_pack_kv_b_vnni(h.data(), Hh, packed.data());
            const size_t bytes = packed.size() * 4u;
            void* dev = rt.alloc_device(bytes, 64);
            rt.h2d(dev, packed.data(), bytes);
            rt.sync();
            lw.sparse.kv_b = dev;
            lw.sparse.kv_b_vnni = true;
        } else {
            lw.sparse.kv_b = upload_bf16_tensor(rt, st.get(p + ".kv_b_proj.weight"));
            lw.sparse.kv_b_vnni = false;
        }

        const std::string ip = p + ".indexer.";
        const int iw = cfg.index_heads * cfg.index_head_dim;
        lw.sparse.ix_wq = load_linear(rt, st, ip + "wq_b", iw, cfg.q_lora_rank, exl3, &stream, opt.io_threads);
        lw.sparse.ix_wk = load_linear(rt, st, ip + "wk", cfg.index_head_dim, cfg.hidden, false, &stream);
        lw.sparse.ix_weights = load_linear(rt, st, ip + "weights_proj", cfg.index_heads, cfg.hidden, false, &stream);
        lw.sparse.ix_gate = load_bf16_linear_bare(rt, st, ip + "index_kpool_compress_gate", cfg.index_head_dim,
                                                  cfg.hidden, &stream);
        lw.sparse.ix_knorm_w = upload_bf16_tensor(rt, st.get(ip + "k_norm.weight"));
        lw.sparse.ix_knorm_b = upload_bf16_tensor(rt, st.get(ip + "k_norm.bias"));
        lw.sparse.ix_ape = upload_f32_tensor(rt, st.get(ip + "index_kpool_compress_ape"));
    }

    void load_mlp(LayerW& lw, const std::string& lp, bool sparse, SafetensorsStore::H2DStream& stream) {
        load_mlp_from(st, exl3, lw, lp, sparse, stream);
    }

    void load_mlp_from(const SafetensorsStore& st, bool exl3, LayerW& lw, const std::string& lp, bool sparse,
                       SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "mlp.";
        if (!sparse) {
            lw.mlp.gate = load_linear(rt, st, p + "gate_proj", cfg.dense_intermediate, cfg.hidden, exl3, &stream, opt.io_threads);
            lw.mlp.up = load_linear(rt, st, p + "up_proj", cfg.dense_intermediate, cfg.hidden, exl3, &stream, opt.io_threads);
            lw.mlp.down = load_linear(rt, st, p + "down_proj", cfg.hidden, cfg.dense_intermediate, exl3, &stream, opt.io_threads);
            return;
        }
        lw.mlp.shared_gate = load_linear(rt, st, p + "shared_experts.gate_proj", cfg.moe_intermediate, cfg.hidden,
                                         exl3, &stream, opt.io_threads);
        lw.mlp.shared_up = load_linear(rt, st, p + "shared_experts.up_proj", cfg.moe_intermediate, cfg.hidden,
                                       exl3, &stream, opt.io_threads);
        lw.mlp.shared_down = load_linear(rt, st, p + "shared_experts.down_proj", cfg.hidden, cfg.moe_intermediate,
                                         exl3, &stream, opt.io_threads);
        lw.mlp.router_w = upload_bf16_tensor(rt, st.get(p + "gate.weight"));
        lw.mlp.router_bias = upload_f32_tensor(rt, st.get(p + "gate.e_score_correction_bias"));
    }

    // Device table words of the grouped MoE over `max_rows` rows. Every block emits its slots (<= np) and its tokens
    // (<= np), three words per Dec tile, three per 128-row INT8 tile and four per 256-row strip tile (each tile has at
    // least one row, so at most np of them per block in total), and one word per strip item: under 10.1 words per
    // pair overall. tests/test_glm5_kda_chunk_cpu.cpp brute-forces the bound against the real planner.
    size_t prefill_tab_cap(int max_rows) const {
        const size_t P = (size_t)max_rows * (size_t)cfg.experts_per_token;
        return 12 * P + 16 * (size_t)cfg.routed_experts + 1024;
    }
    // Strip items per block of the grouped MoE plan. One item dequantizes to H * I bytes and the strip GEMM only
    // stays in cache while the items of its block fit the L2-strip budget (kExl3DpStripBytes).
    int moe_strip_item_cap() const {
        const size_t item = (size_t)cfg.hidden * (size_t)cfg.moe_intermediate;
        return (int)std::max<size_t>(1, kExl3DpStripBytes / std::max<size_t>(item, 1));
    }
    // (chunk, head) tiles of one 512-row strip for the chunkwise KDA kernels.
    size_t kda_chunk_tiles() const {
        return ((size_t)cfg.linear_num_heads * kKdaStripRows + 63) / 64;
    }

    void alloc_host_scratch() {
        auto A = [&](size_t bytes, void*& p) {
            p = rt.alloc_host(std::max<size_t>(bytes, 64), 64);
        };
        const size_t Pmax = (size_t)kMaxPrefill * (size_t)cfg.experts_per_token;
        A((size_t)kMaxPrefill * 4, ids_host);
        A((size_t)kMaxPrefill * 4, pos_host_pinned);
        A(Pmax * 4, route_ids_h);
        A(Pmax * 4, route_w_h);
        A(Pmax * 4, pre_tok_h);
        A(Pmax * 4, pre_pw_h);
        A(Pmax * 4, pre_ord_h);
        pre_tab_cap = prefill_tab_cap(kMaxPrefill);
        A(pre_tab_cap * 4, pre_tab_h);
        batched_p_cap_ = std::max(1, kSmallRows * cfg.experts_per_token);
        A((size_t)batched_p_cap_ * 7 * 4, h_moe_meta);
        auto* hm = static_cast<int32_t*>(h_moe_meta);
        h_moe_tok  = hm;
        h_moe_pw   = reinterpret_cast<float*>(hm + batched_p_cap_);
        h_moe_ord  = hm + 2 * batched_p_cap_;
        h_moe_slot = hm + 3 * batched_p_cap_;
        h_moe_grp  = hm + 4 * batched_p_cap_;
        logits_host_elems = (size_t)kMaxVerify * (size_t)cfg.vocab;
        A(logits_host_elems * 4, logits_host);
        static_assert((size_t)kMaxVerify * sizeof(int32_t) <= 64u, "mtp_argmax_host_ must hold kMaxVerify rows");
        A(64, mtp_argmax_host_);
        A((size_t)kMaxVerify * sizeof(Glm5Top64Packed), topk64_host_);
    }

    void alloc_constant_scratch() {
        sink_neg = rt.alloc_device((size_t)cfg.attention_heads * 4, 64);
        std::vector<float> neg((size_t)cfg.attention_heads, -std::numeric_limits<float>::infinity());
        rt.h2d(sink_neg, neg.data(), neg.size() * 4);
        rt.sync();
        if (le == cfg.layers) {
            logits_dev = rt.alloc_device((size_t)kMaxVerify * cfg.vocab * 4, 64);
            mtp_argmax_dev_ = rt.alloc_device(64, 64);
            if (ep_size_ <= 1 || ep_rank_ == 0) {
                const size_t tk_part_elems = (size_t)kMaxVerify * (size_t)Glm5Top64Packed::kChunks * (size_t)Glm5Top64Packed::K;
                const size_t tk_chunk_elems = (size_t)kMaxVerify * (size_t)Glm5Top64Packed::kChunks;
                topk64_part_val_  = rt.alloc_device(tk_part_elems * 4u, 64);
                topk64_part_idx_  = rt.alloc_device(tk_part_elems * 4u, 64);
                topk64_part_cmax_ = rt.alloc_device(tk_chunk_elems * 4u, 64);
                topk64_part_mass_ = rt.alloc_device(tk_chunk_elems * 4u, 64);
                topk64_part_nan_  = rt.alloc_device(tk_chunk_elems * 4u, 64);
                topk64_dev_       = rt.alloc_device((size_t)kMaxVerify * sizeof(Glm5Top64Packed), 64);
            }
        }
        lmhead_tmp_elems = (size_t)kMaxVerify * (size_t)cfg.vocab;
        lmhead_tmp = rt.alloc_device(lmhead_tmp_elems * 2, 64);
        static const char* kSplitName = "dsv41_sparse_attn_split";
        static const char* kSplitS2Name = "dsv41_sparse_attn_split_s2";
        sa_split_k = rt.try_get_kernel(mod_ds128, std::string(kSplitName));
        sa_split_s2 = rt.try_get_kernel(mod_ds128, std::string(kSplitS2Name));
        if (sa_split_k && sa_split_s2) {
            const int nc = cfg.index_topk + cfg.index_kpool - 1;
            const int max_seg = std::max(1, (nc + 127) / 128);
            sa_mid_o_bytes = (size_t)kMaxVerify * (size_t)cfg.attention_heads * (size_t)max_seg *
                             (size_t)cfg.kv_lora_rank * 4;
            sa_mid_ml_bytes = (size_t)kMaxVerify * (size_t)cfg.attention_heads * (size_t)max_seg * 2 * 4;
            sa_mid_o = rt.alloc_device(sa_mid_o_bytes, 64);
            sa_mid_ml = rt.alloc_device(sa_mid_ml_bytes, 64);
        }
        if (!rt.create_host_event_pair(router_pool, router_ev, router_ev_spare)) {
            router_pool = nullptr;
            router_ev = nullptr;
            router_ev_spare = nullptr;
        }
    }

    // Arena geometry of a forward with M rows. The layout itself is the pure planner in glm5_next_model.hpp
    // (glm5_plan_arena), which the CPU suites exercise directly.
    Glm5ArenaGeo arena_geo(int M, bool grouped, Glm5ArenaMode mode) const {
        Glm5ArenaGeo g;
        g.H = cfg.hidden;
        g.dense_intermediate = cfg.dense_intermediate;
        g.moe_intermediate = cfg.moe_intermediate;
        g.routed_experts = cfg.routed_experts;
        g.experts_per_token = cfg.experts_per_token;
        g.index_heads = cfg.index_heads;
        g.index_head_dim = cfg.index_head_dim;
        g.index_topk = cfg.index_topk;
        g.index_kpool = cfg.index_kpool;
        g.linear_num_heads = cfg.linear_num_heads;
        g.linear_qkv_dim = cfg.linear_qkv_dim();
        g.linear_head_dim = cfg.linear_head_dim;
        g.q_lora_rank = cfg.q_lora_rank;
        g.kv_lora_rank = cfg.kv_lora_rank;
        g.attention_heads = cfg.attention_heads;
        g.qk_head_dim = cfg.qk_head_dim;
        g.v_head_dim = cfg.v_head_dim;
        g.max_seq_len = opt.max_seq_len;
        g.rows = M;
        g.hc = kHc;
        g.layer_strip_rows = kLayerStripRows;
        g.kda_strip_rows = kKdaStripRows;
        g.ix_tile_rows = kIxTileRows;
        g.batch_pairs_cap = batched_p_cap_;
        g.moe_max_pairs = kMoeMaxPairs;
        g.moe_max_dec = kMoeMaxDecRows;
        g.strip_item_cap = moe_strip_item_cap();
        g.exl3 = exl3;
        g.kda_chunk = kda_chunk_enable_ && M > kSmallRows && cfg.linear_num_heads > 0;
        g.hc_xmx = hc_xmx_enable_;
        g.grouped = grouped;
        g.has_sparse_layers = cfg.first_k_dense_replace < cfg.layers;
        g.mode = mode;
        return g;
    }
    // Compact aliasing is used only for the routed grouped prefill arena and only when the load-time check guarantees
    // the grouped path cannot fall back to the per-expert path mid-call (see load_all); --ep 2 keeps the Safe
    // layout because its grouped path all-reduces through the shared output buffer.
    Glm5ArenaMode arena_mode(bool want_grouped) const {
        return (want_grouped && compact_prefill_ok_ && !ep_layer()) ? Glm5ArenaMode::Compact : Glm5ArenaMode::Safe;
    }
    Glm5ArenaPlan plan_arena(int M, bool want_grouped, size_t avail_dev) const {
        return glm5_plan_arena(arena_geo(M, want_grouped, arena_mode(want_grouped)), avail_dev);
    }

    uint64_t scratch_avail_dev() const {
        const uint64_t total = rt.total_vram_bytes_;
        if (total == 0) return 0;
        const uint64_t used = rt.alloc_device_bytes_.load();
        const uint64_t used_after = used > scratch_dev_bytes_ ? used - scratch_dev_bytes_ : 0;
        const uint64_t reserve = vram_reserve_bytes();
        const uint64_t keep = 64ULL << 20;
        return total > used_after + reserve + keep ? total - used_after - reserve - keep : 0;
    }

    int max_loan_slots() const {
        return std::max(0, slab_cap_slots - std::max(kLoanMinKeepSlots, cfg.experts_per_token));
    }

    void alloc_scratch_arena(int M, bool grouped, std::vector<ScratchAlloc>& out, size_t dev_budget) {
        const int H = cfg.hidden;
        const Glm5ArenaPlan plan = plan_arena(M, grouped, dev_budget);
        loan_used_ = 0;
        scratch_dev_bytes_ = 0;
        direct_xhc_bytes_.store(0, std::memory_order_release);
        direct_rows_.store(0, std::memory_order_release);
        uint8_t* dev_base = nullptr;
        uint8_t* loan_pool = nullptr;
        if (plan.dev_bytes > 0) {
            void* p = rt.alloc_device(plan.dev_bytes, 256);
            dev_base = static_cast<uint8_t*>(p);
            scratch_dev_bytes_ = plan.dev_bytes;
            out.push_back({p, plan.dev_bytes, false});
        }
        if (plan.loan_bytes > 0) {
            const size_t ab = (plan.loan_bytes + 255ULL) & ~255ULL;
            need(loan_base_ != nullptr && loan_used_ + ab <= loan_cap_,
                 "glm5_next prefill scratch exceeds VRAM and loan region");
            loan_pool = loan_base_ + loan_used_;
            loan_used_ += ab;
            out.push_back({loan_pool, plan.loan_bytes, true});
        }
        auto P = [&](int id) -> void* {
            const Glm5ArenaRegion& r = plan.regions[id];
            if (r.bytes == 0) return nullptr;
            uint8_t* base = r.in_loan ? loan_pool : dev_base;
            need(base != nullptr, "glm5_next scratch region has no pool");
            return base + r.offset;
        };
#define GLM5_BIND(member, id) member = P(kGab##id);
        GLM5_BIND(ids, Ids)
        GLM5_BIND(positions, Positions)
        GLM5_BIND(x_hc, Xhc)
        GLM5_BIND(x2, X2)
        GLM5_BIND(x4, X4)
        GLM5_BIND(hc_pre, HcPre)
        GLM5_BIND(hc_post, HcPost)
        GLM5_BIND(hc_comb, HcComb)
        GLM5_BIND(x3, X3)
        GLM5_BIND(gen_out, GenOut)
        GLM5_BIND(big1, Big1)
        GLM5_BIND(big2, Big2)
        GLM5_BIND(big3, Big3)
        GLM5_BIND(route_logits, RouteLogits)
        GLM5_BIND(route_ids, RouteIds)
        GLM5_BIND(route_w, RouteW)
        GLM5_BIND(moe_acc, MoeAcc)
        GLM5_BIND(topk_groups, TopkGroups)
        GLM5_BIND(topk_phys, TopkPhys)
        GLM5_BIND(ix_score, IxScore)
        GLM5_BIND(ix_qt, IxQt)
        GLM5_BIND(gate_f32, GateF32)
        GLM5_BIND(exl3_a, Exl3A)
        GLM5_BIND(exl3_dp_strip_buf, Exl3DpStrip)
        GLM5_BIND(exl3_xi8, Exl3Xi8)
        GLM5_BIND(exl3_sx, Exl3Sx)
        GLM5_BIND(exl3_xhat, Exl3Xhat)
        GLM5_BIND(moe_a_g, MoeAG)
        GLM5_BIND(moe_a_u, MoeAU)
        GLM5_BIND(moe_gp, MoeGp)
        GLM5_BIND(moe_up, MoeUp)
        GLM5_BIND(moe_a_d, MoeAD)
        GLM5_BIND(moe_yp, MoeYp)
        GLM5_BIND(moe_tok, MoeTok)
        GLM5_BIND(moe_pw, MoePw)
        GLM5_BIND(moe_ord, MoeOrd)
        GLM5_BIND(moe_pslot, MoePslot)
        GLM5_BIND(moe_grp, MoeGrp)
        GLM5_BIND(pre_q8, PreQ8)
        GLM5_BIND(pre_sx, PreSx)
        GLM5_BIND(pre_xh, PreXh)
        GLM5_BIND(pre_gp, PreGp)
        GLM5_BIND(pre_up, PreUp)
        GLM5_BIND(pre_a8d, PreA8d)
        GLM5_BIND(pre_sxd, PreSxd)
        GLM5_BIND(pre_xhd, PreXhd)
        GLM5_BIND(pre_a_g, PreAG)
        GLM5_BIND(pre_a_u, PreAU)
        GLM5_BIND(pre_a_d, PreAD)
        GLM5_BIND(pre_wq, PreWq)
        GLM5_BIND(pre_tok, PreTok)
        GLM5_BIND(pre_pw, PrePw)
        GLM5_BIND(pre_ord, PreOrd)
        GLM5_BIND(pre_tab, PreTab)
        GLM5_BIND(x1, X1)
        GLM5_BIND(hc_split, HcSplit)
        GLM5_BIND(hc_fn_hi, HcFnHi)
        GLM5_BIND(hc_fn_lo, HcFnLo)
        GLM5_BIND(hc_mixes, HcMixes)
        GLM5_BIND(hc_sq, HcSq)
        GLM5_BIND(kda_qhat, KdaQhat)
        GLM5_BIND(kda_khat, KdaKhat)
        GLM5_BIND(kda_decay, KdaDecay)
        GLM5_BIND(kda_beta, KdaBeta)
        GLM5_BIND(kda_c_end, KdaCEnd)
        GLM5_BIND(kda_kp_hi, KdaKpHi)
        GLM5_BIND(kda_kp_lo, KdaKpLo)
        GLM5_BIND(kda_kc_hi, KdaKcHi)
        GLM5_BIND(kda_kc_lo, KdaKcLo)
        GLM5_BIND(kda_vv_hi, KdaVvHi)
        GLM5_BIND(kda_vv_lo, KdaVvLo)
        GLM5_BIND(kda_qe_hi, KdaQeHi)
        GLM5_BIND(kda_qe_lo, KdaQeLo)
        GLM5_BIND(kda_kd_hi, KdaKdHi)
        GLM5_BIND(kda_kd_lo, KdaKdLo)
        GLM5_BIND(kda_qk_hi, KdaQkHi)
        GLM5_BIND(kda_qk_lo, KdaQkLo)
        GLM5_BIND(kda_t_mat, KdaTMat)
        GLM5_BIND(kda_s_hi, KdaSHi)
        GLM5_BIND(kda_s_lo, KdaSLo)
#undef GLM5_BIND
        const int max_exl3_k = std::max({cfg.hidden, cfg.dense_intermediate, cfg.moe_intermediate,
                                         cfg.q_lora_rank, cfg.kv_lora_rank, cfg.linear_qkv_dim(),
                                         cfg.attention_heads * cfg.v_head_dim,
                                         cfg.attention_heads * cfg.qk_head_dim});
        // EXL3 projections are only ever launched for at most a strip of rows (whole-chunk calls are BF16).
        exl3_a_elems = (size_t)std::min(M, kLayerStripRows) * (size_t)max_exl3_k;
        pre_wq_bytes = grouped ? (exl3 ? (size_t)moe_strip_item_cap() * (size_t)H * (size_t)cfg.moe_intermediate
                                       : (size_t)kMoeMaxPairs * (size_t)H * 2)
                               : 0;
        pre_tab_dev_cap_ = grouped ? prefill_tab_cap(M) : 0;
        pre_pairs_cap_ = grouped ? (size_t)M * (size_t)cfg.experts_per_token : 0;
        x_hc_bytes_ = plan.regions[kGabXhc].bytes;
        // Publish the direct P2P hand-off target for a wide grouped arena and for the stable
        // decode-sized arena (the producer writes x_hc straight into this stage; see link_push / link_take).
        if (grouped || M == kSmallRows) {
            direct_xhc_bytes_.store(x_hc_bytes_, std::memory_order_release);
            direct_rows_.store((size_t)M, std::memory_order_release);
        }
        const int ix_rows = std::min(kIxTileRows, std::max(1, M));
        ix_score_elems = (size_t)ix_rows * ((size_t)opt.max_seq_len / cfg.index_kpool + 2);
    }

    void free_scratch_and_loan() {
        // Withdraw the direct P2P hand-off target before the arena (and x_hc with it) goes away.
        direct_xhc_bytes_.store(0, std::memory_order_release);
        direct_rows_.store(0, std::memory_order_release);
        finish_bcs_demote();
        rt.sync();
        for (auto& a : scratch_allocs_) {
            if (a.p && !a.loaned) {
                rt.free_device(a.p, a.bytes);
                // Fallback UAF guard until L0Runtime::free_device clears kernel_dispatch_cache_.
                rt.arg_cache_enabled_ = false;
            }
        }
        scratch_allocs_.clear();
        scratch_dev_bytes_ = 0;
        loan_used_ = 0;
        loan_slots_ = 0;
        loan_base_ = nullptr;
        loan_cap_ = 0;
        scratch_rows_ = 0;
        scratch_has_grouped_ = false;
        scratch_compact_ = false;
        x_hc_bytes_ = 0;
    }

    void begin_prefill_loan(int n_slots) {
        need(n_slots > 0 && n_slots <= slab_cap_slots, "invalid prefill loan slot count");
        finish_bcs_demote();
        rt.sync();
        const int slot0 = slab_cap_slots - n_slots;
        uint8_t* base = static_cast<uint8_t*>(expert_slab);
        std::unordered_set<int> no_busy;
        for (int s = slot0; s < slab_cap_slots; ++s) {
            SlabSlot& sl = slab_slots[(size_t)s];
            if (!sl.occupied) continue;
            const uint64_t key = sl.key;
            if (host_cap_slots > 0 && host_tier_.demote_on_evict(host_slot_map.find(key) != host_slot_map.end())) {
                const int hs = alloc_host_slot(no_busy);
                HostSlot& h = host_slots[(size_t)hs];
                h.key = key;
                h.tick = ++expert_tick;
                h.occupied = true;
                h.dec_hits = 0;
                h.kind = sl.dev.g.kind;
                h.g_bits2 = sl.dev.g.bits2;
                h.u_bits2 = sl.dev.u.bits2;
                h.d_bits2 = sl.dev.d.bits2;
                h.xf = sl.dev.xf_meta;
                host_slot_map[key] = hs;
                host_bytes += slab_slot_stride;
                rt.d2h(host_slot_ptr(hs), base + (uint64_t)s * slab_slot_stride, (size_t)slab_slot_stride);
            }
            dev_slot_map.erase(key);
            dev_expert_bytes -= sl.dev.bytes;
            ++stat_evictions;
            ++stat_loan_evictions;
            sl.occupied = false;
            sl.key = UINT64_MAX;
            sl.tick = 0;
            sl.last_use_epoch = 0;
        }
        rt.sync();
        loan_slots_ = n_slots;
        loan_base_ = base + (uint64_t)slot0 * slab_slot_stride;
        loan_cap_ = (size_t)n_slots * (size_t)slab_slot_stride;
        loan_used_ = 0;
    }

    // Prefill-loan rehydration: after a scratch loan releases VRAM slab slots, pull the hottest RAM-tier
    // experts back into the freed VRAM slots over BCS (exclusive mode drops the host copy, keeping the
    // VRAM union RAM residency intact).
    void rehydrate_after_loan(int freed_slots) {
        if (freed_slots <= 0 || host_cap_slots <= 0 || slab_slot_stride == 0) return;
        std::vector<int> target_slots;
        const int slot0 = std::max(0, slab_cap_slots - freed_slots);
        for (int s = slot0; s < slab_cap_slots; ++s) {
            if (!slab_slots[(size_t)s].occupied) target_slots.push_back(s);
        }
        if (target_slots.empty()) return;
        auto eligible = [&](int hs) {
            const HostSlot& h = host_slots[(size_t)hs];
            if (!h.occupied || h.key == UINT64_MAX) return false;
            if (host_inflight_.count(hs) || host_pop_inflight_.count(hs)) return false;
            return dev_slot_map.find(h.key) == dev_slot_map.end();
        };
        const std::vector<int> cands = glm5_hottest_slots(
            host_cap_slots, (int)target_slots.size(),
            [&](int hs) {
                const HostSlot& h = host_slots[(size_t)hs];
                return ((uint64_t)expert_freq_.get(h.key) << 40) | (h.tick & ((1ULL << 40) - 1ULL));
            },
            eligible);
        if (cands.empty()) return;
        if (use_bcs) {
            finish_bcs_demote();
            if (host_promote_ev_armed_) {
                rt.sync();
                gpu_synced_epoch = gpu_dispatch_epoch;
                reset_bcs_events_after_sync();
            }
        }
        uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
        ze_event_handle_t promote_ev = use_bcs ? rt.copy_event(kEvHostPromote) : nullptr;
        for (size_t i = 0; i < cands.size(); ++i) {
            const int hs = cands[i];
            HostSlot& h = host_slots[(size_t)hs];
            const uint64_t key = h.key;
            const int vs = target_slots[i];
            const bool last = (i + 1 == cands.size());
            if (use_bcs) {
                rt.h2d_bcs(dev_base + (uint64_t)vs * slab_slot_stride, host_slot_ptr(hs),
                           (size_t)slab_slot_stride, last ? promote_ev : nullptr);
                host_inflight_.insert(hs);
            } else {
                rt.h2d(dev_base + (uint64_t)vs * slab_slot_stride, host_slot_ptr(hs), (size_t)slab_slot_stride);
            }
            SlabSlot& sl = slab_slots[(size_t)vs];
            sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = h.kind;
            sl.dev.g.bits2 = h.g_bits2;
            sl.dev.u.bits2 = h.u_bits2;
            sl.dev.d.bits2 = h.d_bits2;
            apply_slab_xefitq_meta(vs, h.xf);
            sl.dev.bytes = slab_slot_stride;
            sl.key = key;
            sl.tick = ++expert_tick;
            sl.last_use_epoch = gpu_dispatch_epoch;
            sl.occupied = true;
            dev_slot_map[key] = vs;
            dev_expert_bytes += sl.dev.bytes;
            if (host_tier_.erase_host_on_promote()) {
                auto hit = host_slot_map.find(key);
                if (hit != host_slot_map.end() && hit->second == hs) host_slot_map.erase(hit);
                h.occupied = false;
                h.dec_hits = 0;
                host_bytes -= slab_slot_stride;
            }
        }
        if (use_bcs) {
            rt.ccs_wait(promote_ev);
            host_promote_ev_armed_ = true;
        } else {
            rt.sync();
            gpu_synced_epoch = gpu_dispatch_epoch;
            host_inflight_.clear();
        }
    }

    void alloc_scratch() {
        alloc_host_scratch();
        alloc_constant_scratch();
        // Always start with the compact decode/verify arena: the persistent expert slab is sized
        // without the wide prefill scratch, and ensure_scratch_for() grows (borrowing the slab tail
        // when free VRAM is short) only while prefill is active.
        scratch_allocs_.clear();
        scratch_dev_bytes_ = 0;
        alloc_scratch_arena(kSmallRows, false, scratch_allocs_, std::numeric_limits<size_t>::max());
        scratch_rows_ = kSmallRows;
        scratch_has_grouped_ = false;
        scratch_compact_ = false;
    }

    bool can_prepare_scratch_for(int rows) const {
        need(rows >= 1 && rows <= kMaxPrefill, "glm5_next forward rows must be 1.." + std::to_string(kMaxPrefill));
        const bool want_grouped = (rows > kSmallRows) && grouped_prefill_ok_;
        if (scratch_rows_ >= rows && (!want_grouped || scratch_has_grouped_)) return true;
        const int new_rows = std::max(rows, kSmallRows);
        const uint64_t avail64 = scratch_avail_dev();
        const size_t avail = avail64 > (uint64_t)std::numeric_limits<size_t>::max()
                                 ? std::numeric_limits<size_t>::max()
                                 : (size_t)avail64;
        const Glm5ArenaPlan plan = plan_arena(new_rows, want_grouped, avail);
        if (plan.loan_bytes == 0) return true;
        if (slab_slot_stride == 0 || slab_cap_slots <= 0) return false;
        const size_t loan_need = plan.loan_bytes + kLoanPadBytes;
        const int n = (int)((loan_need + slab_slot_stride - 1) / slab_slot_stride);
        return n <= max_loan_slots();
    }

    void end_prefill_loan() {
        if (loan_slots_ == 0 && scratch_rows_ <= kSmallRows && !scratch_has_grouped_) return;
        const int freed_loan = loan_slots_;
        free_scratch_and_loan();
        alloc_scratch_arena(kSmallRows, false, scratch_allocs_, std::numeric_limits<size_t>::max());
        scratch_rows_ = kSmallRows;
        scratch_has_grouped_ = false;
        scratch_compact_ = false;
        if (freed_loan > 0) rehydrate_after_loan(freed_loan);
    }

    // ---- pipeline hand-off over P2P ------------------------------------------------------------------------------
    // Direct P2P hand-off writes the producer's residual rows straight into the consumer's x_hc when both
    // stages publish the same stable arena shape. Two events carry the ready/free handshake: the producer
    // signals link_ready_ev_ after its copy and the consumer signals link_free_ev_ when its forward no longer
    // reads x_hc. The producer waits for free only before reusing the target, so the steady-state pipeline does
    // not serialize on the copy. Missing peer access, XE_PP_NO_P2P=1, shape changes during arena rebuilds, or
    // XE_GLM5_PP_HOST_BOUNCE=1 fall back to the synchronized pinned-host relay.
    static bool link_env_ok() { return glm5_link_env_ok(); }
    void disable_link_consumer(const char* why) {
        if (link_consumer_.exchange(false)) {
            std::fprintf(stderr, "[glm5_next] stage hand-off over P2P off (%s): pinned host relay\n", why);
        }
    }
    // Producer side: `next` consumes this stage's residual stream.
    void link_producer(Glm5NextModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
        link_next_ = next;
        link_ready_ev_ = ready;
        link_free_ev_ = free_ev;
        link_producer_ = next && ready && free_ev;
        link_pending_ = false;
    }
    // Consumer side: direct hand-off writes into this stage's own x_hc. The arena atomics publish either the
    // wide grouped prefill arena or the stable decode-sized arena, whichever shape is currently live.
    void link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev) {
        link_peer_ = peer;
        link_ready_ev_ = ready;
        link_free_ev_ = free_ev;
        link_consumer_.store(ready && free_ev);
    }
    // A stopped sequence may leave a push that the consumer never took, or a free signal still queued on the
    // consumer's list: drain both lists, then forget the handshake before the next one.
    void link_reset() {
        if (!link_producer_) return;
        rt.sync();
        link_next_->impl_->rt.sync();
        rt.event_host_reset(link_ready_ev_);
        rt.event_host_reset(link_free_ev_);
        link_pending_ = false;
    }
    // Producer, last step of a non-final stage: the residual stream of this chunk is written straight into the
    // consumer's x_hc when the consumer publishes the same arena shape (direct P2P, no inbox copy and no duplicate
    // buffer), else it goes to the caller's pinned buffer, followed by a sync (the relay needs complete data before
    // the stage returns). Small prefill tails must bounce while a wide arena rebuild is pending; ordinary decode
    // keeps the stable kSmallRows arena. XE_GLM5_PP_HOST_BOUNCE=1 forces the small-row relay for diagnosis.
    void link_push(int M, Glm5StageState* io) {
        const size_t bytes = (size_t)M * kHc * (size_t)cfg.hidden * 2;
        io->via_p2p = false;
        static const bool host_bounce = [] {
            const char* e = std::getenv("XE_GLM5_PP_HOST_BOUNCE");
            return e && std::strcmp(e, "1") == 0;
        }();
        if ((M > kSmallRows || (M >= 1 && !host_bounce)) && link_producer_ && link_next_ != nullptr) {
            Impl& nx = *link_next_->impl_;
            const size_t nx_cap = nx.direct_xhc_bytes_.load(std::memory_order_acquire);
            const size_t nx_rows = nx.direct_rows_.load(std::memory_order_acquire);
            if (nx.link_consumer_.load() && nx_cap >= bytes && (size_t)M <= nx_rows && nx.x_hc != nullptr &&
                ((M > kSmallRows) == (nx_rows > (size_t)kSmallRows))) {
                if (link_pending_) rt.event_host_sync(link_free_ev_);
                link_pending_ = true;
                rt.event_host_reset(link_ready_ev_);
                rt.event_host_reset(link_free_ev_);
                rt.d2d(nx.x_hc, x_hc, bytes);
                rt.ccs_barrier_signal(link_ready_ev_);
                io->via_p2p = true;
                return;
            }
        }
        if (io->h_pinned && io->h_pinned_elems >= bytes / 2) {
            rt.d2h(io->h_pinned, x_hc, bytes);
        } else {
            io->h.resize(bytes / 2);
            rt.d2h(io->h.data(), x_hc, bytes);
        }
        rt.sync();
    }
    // Consumer, first step of a non-initial stage. A direct P2P push already sits in this stage's x_hc; the list only
    // waits for the producer's copy, and the free signal is queued at the end of this forward once every layer has
    // read x_hc (see direct_input_this_call_). Returns true when x_hc already holds the chunk's rows.
    bool link_take(int M, Glm5StageState* io, bool arena_rebuild_pending) {
        const size_t elems = (size_t)M * kHc * (size_t)cfg.hidden;
        const size_t bytes = elems * 2;
        if (!io || !io->via_p2p) return false;
        io->via_p2p = false;
        need(link_consumer_.load() && x_hc != nullptr && direct_xhc_bytes_.load(std::memory_order_acquire) >= bytes,
             "glm5_next stage input was pushed over P2P without a direct hand-off target for it");
        need(!arena_rebuild_pending, "glm5_next direct stage input cannot coexist with a scratch arena rebuild");
        rt.ccs_wait(link_ready_ev_);
        direct_input_this_call_ = true;
        return true;
    }

    void ensure_scratch_for(int M) {
        need(M >= 1 && M <= kMaxPrefill, "glm5_next forward rows must be 1.." + std::to_string(kMaxPrefill));
        const bool want_grouped = (M > kSmallRows) && grouped_prefill_ok_;
        if (scratch_rows_ >= M && (!want_grouped || scratch_has_grouped_)) return;
        const int new_rows = std::max(M, kSmallRows);
        free_scratch_and_loan();
        const uint64_t avail64 = scratch_avail_dev();
        const size_t avail = avail64 > (uint64_t)std::numeric_limits<size_t>::max()
                                 ? std::numeric_limits<size_t>::max()
                                 : (size_t)avail64;
        const Glm5ArenaPlan plan = plan_arena(new_rows, want_grouped, avail);
        const size_t total = plan.total_bytes();
        if (plan.loan_bytes > 0) {
            need(slab_slot_stride > 0 && slab_cap_slots > 0,
                 "glm5_next prefill scratch exceeds free VRAM with no expert slab to loan");
            const size_t loan_need = plan.loan_bytes + kLoanPadBytes;
            const int n = (int)((loan_need + slab_slot_stride - 1) / slab_slot_stride);
            const int max_loan = max_loan_slots();
            need(n <= max_loan,
                 "glm5_next prefill scratch needs " + std::to_string(total >> 20) + " MiB (" +
                     std::to_string(plan.loan_bytes >> 20) + " MiB over free VRAM) but only " +
                     std::to_string(max_loan) + " expert slots (" +
                     std::to_string(((uint64_t)max_loan * slab_slot_stride) >> 20) + " MiB) can be lent");
            begin_prefill_loan(n);
            std::fprintf(stderr,
                         "[glm5_next] stage=[%d,%d) prefill loan: %d slots (%.1f MiB) for %d rows "
                         "(scratch %.1f MiB, %.1f MiB device, %s arena)\n",
                         lb, le, n, (double)n * (double)slab_slot_stride / (1024.0 * 1024.0), new_rows,
                         (double)total / (1024.0 * 1024.0), (double)plan.dev_bytes / (1024.0 * 1024.0),
                         arena_mode(want_grouped) == Glm5ArenaMode::Compact ? "compact" : "safe");
        }
        alloc_scratch_arena(new_rows, want_grouped, scratch_allocs_, avail);
        scratch_rows_ = new_rows;
        scratch_has_grouped_ = want_grouped;
        scratch_compact_ = arena_mode(want_grouped) == Glm5ArenaMode::Compact;
    }

    int Hh() const { return cfg.attention_heads; }

    void alloc_state() {
        const int qd = cfg.linear_qkv_dim();
        kda_state.resize((size_t)cfg.layers);
        sparse_state.resize((size_t)cfg.layers + 1);   // the extra slot is the layer-45 draft block
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                s.state = rt.alloc_device((size_t)cfg.linear_num_heads * 128 * 128 * 4, 64);
                s.conv_ring = rt.alloc_device((size_t)16 * 3 * qd * 2, 64);
                rt.memset_zero(s.state, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
                rt.memset_zero(s.conv_ring, (size_t)16 * 3 * qd * 2);
                if (rollback_enabled_) {
                    const size_t C = (size_t)3 * qd;
                    s.state_bak = rt.alloc_device((size_t)cfg.linear_num_heads * 128 * 128 * 4, 64);
                    s.conv_bak = rt.alloc_device((size_t)16 * C * 2, 64);
                    s.raw_bak = rt.alloc_device((size_t)kMaxVerify * C * 2, 64);
                    s.qkv_conv_bak = rt.alloc_device((size_t)kMaxVerify * C * 2, 64);
                    s.a_in_bak = rt.alloc_device((size_t)kMaxVerify * (size_t)qd * 2, 64);
                    s.b_in_bak = rt.alloc_device((size_t)kMaxVerify * (size_t)cfg.linear_num_heads * 2, 64);
                }
            } else {
                auto& s = sparse_state[(size_t)l];
                s.kv = rt.alloc_device((size_t)opt.max_seq_len * cfg.kv_lora_rank * 2, 64);
                s.ix_keys = rt.alloc_device(((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2, 64);
                // Wide chunks append their keys strip by strip (kLayerStripRows rows at a time).
                s.stage_k = rt.alloc_device((size_t)(cfg.index_kpool + kLayerStripRows) * cfg.index_head_dim * 2, 64);
                s.stage_g = rt.alloc_device((size_t)(cfg.index_kpool + kLayerStripRows) * cfg.index_head_dim * 4, 64);
                rt.memset_zero(s.kv, (size_t)opt.max_seq_len * cfg.kv_lora_rank * 2);
                rt.memset_zero(s.ix_keys, ((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2);
                if (rollback_enabled_) {
                    const size_t D = (size_t)cfg.index_head_dim;
                    const size_t tail_rows = (size_t)std::max(1, cfg.index_kpool - 1);
                    s.ver_k_bak = rt.alloc_device((size_t)kMaxVerify * D * 2, 64);
                    s.ver_g_bak = rt.alloc_device((size_t)kMaxVerify * D * 4, 64);
                    s.tail_k_bak = rt.alloc_device(tail_rows * D * 2, 64);
                    s.tail_g_bak = rt.alloc_device(tail_rows * D * 4, 64);
                }
            }
        }
    }

    void load_all(const std::string& model_dir) {
        model_dir_ = model_dir;
        st.open_dir(model_dir);
        const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st);
        xefitq = (cfg.quant == Glm5QuantKind::XeFitqV4) ||
                 (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
        exl3 = !xefitq && (cfg.quant == Glm5QuantKind::Exl3Mul1);
        if (xefitq) {
            xefitq_state_ = std::make_unique<XeFitqV4EngineState>();
            xefitq_state_->info.detect = xf_det;
            xefitq_state_->info.num_layers = cfg.layers;
            xefitq_state_->info.layer_start = lb;
            xefitq_state_->info.layer_end = le;
            xefitq_state_->env = read_xefitq_v4_env_flags();
            xefitq_kernels_.try_load(rt, opt.kernel_dir);
            xefitq_kernels_.require_loaded("glm5_next");
            const size_t max_k = static_cast<size_t>(std::max({cfg.hidden, cfg.dense_intermediate, cfg.moe_intermediate,
                                                               cfg.linear_qkv_dim(), cfg.attention_heads * cfg.v_head_dim}));
            constexpr size_t kXfStripRows = 256u;
            xf_h16_bytes_ = kXfStripRows * max_k * sizeof(uint16_t);
            xf_a8_bytes_ = kXfStripRows * max_k;
            xf_sx_bytes_ = kXfStripRows * std::max<size_t>(1u, max_k / 128u) * sizeof(float);
            xf_strip_bytes_ = (12u << 20);
            xf_h16_ = rt.alloc_device(xf_h16_bytes_, 64);
            xf_a8_ = rt.alloc_device(xf_a8_bytes_, 64);
            xf_sx_ = rt.alloc_device(xf_sx_bytes_, 64);
            xf_strip_ = rt.alloc_device(xf_strip_bytes_, 64);
        }
        mod_glm = rt.load_module(opt.kernel_dir, "glm5_next_ops",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_glm128 = rt.load_module(opt.kernel_dir, "glm5_next_ops_decode128",
                                    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        mod_ds = rt.load_module(opt.kernel_dir, "deepseek_v41_ops",
                                "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_ds128 = rt.load_module(opt.kernel_dir, "deepseek_v41_ops_decode128",
                                   "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        if (const char* pd = std::getenv("XE_EXL3_PREFILL_DTYPE")) {
            if (pd[0] != '\0') {
                const std::string v(pd);
                if (v == "fp16") exl3_prefill_i8_ = false;
                else if (v == "int8" || v == "auto") exl3_prefill_i8_ = true;
                else throw std::runtime_error("Fail-closed: unsupported XE_EXL3_PREFILL_DTYPE='" + v + "' (expected auto|fp16|int8)");
            }
        } else if (const char* i8 = std::getenv("XE_EXL3_DENSE_I8")) {
            exl3_prefill_i8_ = !(i8[0] == '0');
        }
        if (const char* de = std::getenv("XE_EXL3_DENSE_STRIP")) {
            exl3_dp_enable_ = exl3_dp_parse_enable_env(de);
        }
        auto env_flag = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0') return def;
            const std::string s(v);
            if (s == "0") return false;
            if (s == "1") return true;
            throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + s + "')");
        };
        const bool kda_nobar_explicit = std::getenv("XE_GLM5_KDA_NOBAR") != nullptr &&
                                        std::getenv("XE_GLM5_KDA_NOBAR")[0] != '\0';
        const bool sa32_explicit = std::getenv("XE_GLM5_SA32") != nullptr &&
                                   std::getenv("XE_GLM5_SA32")[0] != '\0';
        kda_prep_enable_ = env_flag("XE_GLM5_KDA_PREP", true);
        const bool kda_chunk_explicit = std::getenv("XE_GLM5_KDA_CHUNK") != nullptr &&
                                         std::getenv("XE_GLM5_KDA_CHUNK")[0] != '\0';
        const bool hc_xmx_explicit = std::getenv("XE_GLM5_HC_XMX") != nullptr &&
                                      std::getenv("XE_GLM5_HC_XMX")[0] != '\0';
        kda_chunk_enable_ = env_flag("XE_GLM5_KDA_CHUNK", true);
        hc_xmx_enable_ = env_flag("XE_GLM5_HC_XMX", true);
        mla_xmx_enable_ = env_flag("XE_GLM5_MLA_XMX", true);
        mla_vnni_enable_ = env_flag("XE_GLM5_MLA_VNNI", true);
        decode128_enable_ = env_flag("XE_GLM5_DECODE128", true);
        fp8_xmx_enable_ = env_flag("XE_GLM5_FP8_XMX", true);
        fp8_grouped_enable_ = env_flag("XE_GLM5_FP8_GROUPED", true);
        auto env_int_range = [](const char* name, int def, int lo, int hi) {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0') return def;
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || n < lo || n > hi) {
                throw std::runtime_error(std::string("Fail-closed: ") + name + " out of range (got '" + v + "')");
            }
            return (int)n;
        };
        fp8_xmx_min_m_ = env_int_range("XE_GLM5_FP8_XMX_MIN_M", 17, 1, 4096);
        mla_xmx_min_m_ = env_int_range("XE_GLM5_MLA_XMX_MIN_M", kGlm5MlaXmxDefaultMinM, 1, 64);
        kda_nobar_enable_ = env_flag("XE_GLM5_KDA_NOBAR", true);
        sa32_enable_ = env_flag("XE_GLM5_SA32", true);
        hc_split_enable_ = env_flag("XE_DSV41_HC_SPLIT", true);
        if (exl3) exk.load(rt, opt.kernel_dir);
        if (!exl3_dp_enable_) {
            exk.dp_strip_ok = false;
            exk.dp_dense_ok = false;
        }
        load_kernels();
        if (kda_prep_enable_) {
            kda_prep_enable_ = k_.kda_prep_small && k_.kda_prep &&
                               k_.kda_step_prepped_small && k_.kda_step_prepped;
        }
        if (kda_chunk_enable_) {
            kda_chunk_enable_ = kda_prep_enable_ && k_.kda_chunk_prep && k_.kda_chunk_recur;
            if (!kda_chunk_enable_ && kda_chunk_explicit) {
                std::fprintf(stderr, "[glm5_next] XE_GLM5_KDA_CHUNK ignored: needs the prepped KDA path and the chunk kernels in the pack\n");
            }
        }
        if (hc_xmx_enable_) {
            hc_xmx_enable_ = k_.hc_fn_split && k_.hc_mix_xmx && k_.hc_sinkhorn;
            if (!hc_xmx_enable_ && hc_xmx_explicit) {
                std::fprintf(stderr, "[glm5_next] XE_GLM5_HC_XMX ignored: the mHC XMX kernels are not in the pack\n");
            }
        }
        if (lb == 0 && (!(k_.kda_chunk_prep && k_.kda_chunk_recur) ||
                        !(k_.hc_fn_split && k_.hc_mix_xmx && k_.hc_sinkhorn))) {
            std::fprintf(stderr,
                         "[glm5_next] this kernel pack has no chunkwise KDA / XMX mHC prefill kernels: wide prefill "
                         "runs the token loops until kernels/build_all.sh rebuilds the pack\n");
        }
        if (mla_xmx_enable_) mla_xmx_enable_ = k_.mla_qback_xmx && k_.mla_vproj_xmx;
        mla_vnni_active_ = mla_vnni_enable_ && mla_xmx_enable_ && mla_xmx_min_m_ == 1 &&
                           k_.mla_qback_vnni != nullptr && k_.mla_vproj_vnni != nullptr &&
                           cfg.qk_nope_head_dim == 256 && cfg.v_head_dim == 256 && cfg.kv_lora_rank == 512;
        if (kda_nobar_enable_) {
            kda_nobar_enable_ = kda_prep_enable_ && k_.kda_step_nobar_small && k_.kda_step_nobar;
            if (!kda_nobar_enable_ && kda_nobar_explicit) {
                std::fprintf(stderr, "[glm5_next] XE_GLM5_KDA_NOBAR ignored: needs the prepped KDA path and the nobar kernel in the pack\n");
            }
        }
        if (sa32_enable_ && !k_.sparse_attn32) {
            sa32_enable_ = false;
            if (sa32_explicit) {
                std::fprintf(stderr, "[glm5_next] XE_GLM5_SA32 ignored: 256-GRF dsv41_sparse_attn is not in the pack\n");
            }
        }
        if (hc_split_enable_) hc_split_enable_ = k_.hc_mix_split_p1 && k_.hc_mix_split_p2;
        grouped_prefill_ok_ = false;
        if (exl3 && (cfg.hidden % 128 == 0) && (cfg.moe_intermediate % 128 == 0) && exk.moe_actq &&
            exk.moe_rot_slab && exk.moe_dec_b3 != nullptr) {
            bool all_ok = true;
            for (auto k : exk.moe_dec_slab) if (!k) all_ok = false;
            for (auto k : exk.moe_pre_i8) if (!k) all_ok = false;
            if (all_ok && k_.swiglu && k_.moe_accum_block && k_.moe_finish_bf16) {
                grouped_prefill_ok_ = true;
            }
        } else if (!exl3 && !xefitq && fp8_xmx_enable_ && fp8_grouped_enable_ &&
                   (cfg.hidden % 128 == 0) && (cfg.moe_intermediate % 128 == 0) &&
                   k_.fp8_xmx_grouped && k_.gather_rows && k_.moe_accum_pair_rows &&
                   k_.swiglu && k_.moe_finish_shared) {
            // pre_wq is FP8-dead scratch in this path; the grouped arena sizes it as the
            // [kMoeMaxPairs,H] BF16 down-projection output slab.
            grouped_prefill_ok_ = true;
        }
        // Compact-arena safety net: verify up front that every sparse layer of this stage runs the grouped path for
        // ANY router output, so the aliased Compact arena can never drop into the per-expert path mid-call (whose
        // scratch overlaps the projection scratch in the Compact layout).
        const size_t E = (size_t)cfg.routed_experts;
        expert_bits_flat_.assign((size_t)cfg.layers * E, {0, 0, 0});
        expert_bits_built_.assign((size_t)cfg.layers, 0);
        compact_prefill_ok_ = false;
        if (grouped_prefill_ok_ && !ep_layer() && exl3 && cfg.first_k_dense_replace < cfg.layers &&
            cfg.linear_num_heads > 0 && cfg.experts_per_token > 0 && cfg.index_kpool > 0 &&
            cfg.index_topk >= cfg.index_kpool && (cfg.index_topk % cfg.index_kpool) == 0 &&
            cfg.attention_heads > 0 && cfg.qk_head_dim > 0) {
            bool ok = true;
            int common[3] = {-1, -1, -1};
            for (int l = cfg.first_k_dense_replace; l < cfg.layers && ok; ++l) {
                if (l < lb || l >= le) continue;
                const auto* eb = layer_expert_bits(l);
                for (int e = 0; e < cfg.routed_experts && ok; ++e) {
                    const auto& b = eb[e];
                    for (int m = 0; m < 3; ++m) {
                        if (common[m] < 0) common[m] = b[m];
                        else if (common[m] != b[m]) ok = false;
                    }
                    if (b[0] != b[1] || b[1] != b[2]) ok = false;   // dsv41_moe_plan requires one family per tile
                }
            }
            if (ok) {
                Dsv41Exl3PathCfg pcfg;
                pcfg.strip_on = exk.dp_strip_ok && exl3_prefill_i8_;
                pcfg.prefill_i8 = exl3_prefill_i8_;
                const int bits2[3] = {common[0], common[1], common[2]};
                const Dsv41MoeLimits lim{kMoeMaxPairs, kMoeMaxDecRows, moe_strip_item_cap()};
                Dsv41MoePlan probe;
                for (int rows = 1; rows <= kDsv41MoeRowTile && ok; ++rows) {
                    // A single expert owning `rows` pairs reproduces every tile shape the planner can emit
                    // (tile_cap <= 512, remainder rows included).
                    const std::vector<int> one = {0, rows};
                    if (!dsv41_moe_plan(one, 1, cfg.hidden, cfg.moe_intermediate, bits2, pcfg, lim, probe)) ok = false;
                }
            }
            compact_prefill_ok_ = ok;
        }
        alloc_scratch();
        alloc_state();

        io_stream_ = std::make_unique<SafetensorsStore::H2DStream>(rt);
        SafetensorsStore::H2DStream& stream = *io_stream_;
        const std::string root = "model.language_model.";
        if (lb == 0) {
            const TensorView& emb = st.get(root + "embed_tokens.weight");
            need(emb.dtype == "BF16", "embed_tokens must be BF16");
            // Host-gather BF16 embed rows from mmap on MoE-offload models (reclaims ~1.21 GiB = +160 VRAM expert slots
            // on Stage 0 with zero extra host RAM and bit-exact ndiff=0 output; XE_EMBED_HOST=0 keeps embed in VRAM).
            embed_host_ = env_flag("XE_EMBED_HOST", cfg.routed_experts >= 64);
            if (embed_host_) {
                need(emb.nbytes == (size_t)cfg.vocab * (size_t)cfg.hidden * 2u, "embed_tokens byte size mismatch");
                embed_tv_ = &emb;
                h_embed_stage_[0] = rt.alloc_host((size_t)kEmbedHostStrip * (size_t)cfg.hidden * 2u, 64);
                if (rt.create_host_event_pair(embed_ev_pool_, embed_ev_[0], embed_ev_[1])) {
                    h_embed_stage_[1] = rt.alloc_host((size_t)kEmbedHostStrip * (size_t)cfg.hidden * 2u, 64);
                } else {
                    embed_ev_pool_ = nullptr;
                    embed_ev_[0] = nullptr;
                    embed_ev_[1] = nullptr;
                }
                d_embed_stage_ = rt.alloc_device((size_t)kEmbedHostStrip * (size_t)cfg.hidden * 2u, 64);
                d_embed_seq_ids_ = rt.alloc_device((size_t)kEmbedHostStrip * 4u, 64);
                std::vector<int32_t> seq((size_t)kEmbedHostStrip);
                for (int i = 0; i < kEmbedHostStrip; ++i) seq[(size_t)i] = i;
                rt.h2d(d_embed_seq_ids_, seq.data(), seq.size() * 4u);
                rt.sync();
                std::fprintf(stderr,
                             "[glm5_next] stage=[%d,%d) embed_tokens: mmap host-gather (reclaimed %.1f MiB VRAM)\n",
                             lb, le, (double)emb.nbytes / (1024.0 * 1024.0));
            } else {
                embed = rt.alloc_device(emb.nbytes, 64);
                stream.upload(st, emb, embed);
            }
        }
        if (le == cfg.layers) {
            final_norm = upload_bf16_tensor(rt, st.get(root + "norm.weight"));
            // --ep 2: rank 0 owns lm_head (and the layer-N draft block); rank 1 skips both to keep its VRAM for its shard.
            if (ep_size_ <= 1 || ep_rank_ == 0) {
                if (xefitq && XeFitqV4Linear::has_layer(st, "lm_head")) {
                    lm_head = load_xefitq_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, &stream);
                } else if (exl3) {
                    lm_head = load_exl3_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, opt.io_threads);
                } else {
                    lm_head = load_bf16_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, &stream);
                }
            }
        }

        layers.resize((size_t)cfg.layers);
        for (int l = lb; l < le; ++l) {
            LayerW& lw = layers[(size_t)l];
            const std::string lp = root + "layers." + std::to_string(l) + ".";
            lw.input_norm = upload_bf16_tensor(rt, st.get(lp + "input_layernorm.weight"));
            lw.post_norm = upload_bf16_tensor(rt, st.get(lp + "post_attention_layernorm.weight"));
            lw.attn_hc = load_hc(lp, "attn");
            lw.ffn_hc = load_hc(lp, "ffn");
            if (cfg.is_linear_attention(l)) load_kda(lw, lp, stream);
            else load_sparse(lw, lp, stream);
            load_mlp(lw, lp, cfg.is_sparse_mlp(l), stream);
        }
        rt.sync();
        // --ep 2 peer buffers are allocated before the draft block and the expert slab auto-size against free VRAM.
        if (ep_size_ > 1) setup_ep_alloc();
        // The draft block's weights and caches are allocated before the expert slab auto-sizes itself on free VRAM.
        load_mtp(stream);
        init_expert_slab();
    }

    void hc_presplit(const HcW& w) {
        if (!hc_xmx_enable_ || !k_.hc_fn_split || !hc_fn_hi || !hc_fn_lo) return;
        const int D = kHc * cfg.hidden;
        rt.launch(k_.hc_fn_split, (uint32_t)((32 * D + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                  w.fn, hc_fn_hi, hc_fn_lo, (2 + kHc) * kHc, D);
    }

    // Hyper-connection mix of M rows of the residual stream `x`. The per-token tables (hc_pre, hc_post, hc_comb)
    // span the whole chunk and are indexed by token row, so tab0 is the first row of `x` inside the chunk: the FFN
    // tables of every strip of a wide chunk stay valid until the chunk-wide expert pass has run.
    // `fn_presplit`: the wide-chunk caller split the layer's immutable fn matrix once before its strip loop.
    void hc_mix(const HcW& w, const void* x, int M, int tab0 = 0, bool fn_presplit = false) {
        float* pre = static_cast<float*>(hc_pre) + (size_t)tab0 * kHc;
        float* post = static_cast<float*>(hc_post) + (size_t)tab0 * kHc;
        float* comb = static_cast<float*>(hc_comb) + (size_t)tab0 * kHc * kHc;
        const int split_max_m = (k_.argmax_rows != nullptr) ? 16 : 3;
        const uint32_t split_g = (k_.argmax_rows != nullptr) ? 32u : 16u;
        if (hc_split_enable_ && M <= split_max_m && hc_split != nullptr &&
            k_.hc_mix_split_p1 != nullptr && k_.hc_mix_split_p2 != nullptr) {
            rt.launch(k_.hc_mix_split_p1, split_g, (uint32_t)M, 1u, 256u, 1u, 1u,
                      x, w.fn, hc_split, kHc * cfg.hidden, (int)split_g);
            rt.launch(k_.hc_mix_split_p2, (uint32_t)M, 1u, 1u, 32u, 1u, 1u,
                      hc_split, w.scale, w.base, pre, post, comb,
                      kHc * cfg.hidden, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                      (int)split_g);
        } else if (M < 4) {
            rt.launch(M <= 16 ? k_.hc_mix_small : k_.hc_mix, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                      x, w.fn, w.scale, w.base, pre, post, comb,
                      kHc * cfg.hidden, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters);
        } else if (hc_xmx_enable_ && M >= 32 && k_.hc_fn_split && k_.hc_mix_xmx && k_.hc_sinkhorn &&
                   hc_fn_hi && hc_mixes && hc_sq) {
            // Batched mHC mix on XMX: [M, D] x [D, 24] with the FP32 mix matrix split to BF16 hi / lo (the split
            // kernel reads 1.5 MiB once per layer when hoisted out of the strip loop, or once per call otherwise).
            // x rows are D wide.
            const int D = kHc * cfg.hidden;
            if (!fn_presplit) {
                hc_presplit(w);
            }
            rt.launch(k_.hc_mix_xmx, (uint32_t)((M + 127) / 128), 1u, 1u, 128u, 1u, 1u,
                      x, hc_fn_hi, hc_fn_lo, hc_mixes, hc_sq, D, M);
            rt.launch(k_.hc_sinkhorn, (uint32_t)((M + 127) / 128), 1u, 1u, 128u, 1u, 1u,
                      hc_mixes, hc_sq, w.scale, w.base, pre, post, comb,
                      D, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, M);
        } else {
            rt.launch(M <= 16 ? k_.hc_mix_x4_small : k_.hc_mix_x4, (uint32_t)((M + 3) / 4), 1u, 1u, 256u, 1u, 1u,
                      x, w.fn, w.scale, w.base, pre, post, comb,
                      kHc * cfg.hidden, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, M);
        }
    }

    // The collapsed (normalized) stream of M rows into `out`: `residual` defaults to the whole residual stream and
    // is a strip of it for a wide chunk.
    void hc_collapse(void* out, int M, int tab0 = 0, const void* residual = nullptr) {
        rt.launch(M <= 16 ? k_.hc_pre_small : k_.hc_pre,
                  (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  residual ? residual : x_hc, static_cast<const float*>(hc_pre) + (size_t)tab0 * kHc,
                  out, cfg.hidden);
    }

    void hc_expand(const void* y, const void* residual, void* out, int M, int tab0 = 0) {
        rt.launch(M <= 16 ? k_.hc_post_small : k_.hc_post,
                  (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  y, residual, static_cast<const float*>(hc_post) + (size_t)tab0 * kHc,
                  static_cast<const float*>(hc_comb) + (size_t)tab0 * kHc * kHc, out, cfg.hidden);
    }

    void rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
        rt.launch(rows <= 16 ? k_.rmsnorm_small : k_.rmsnorm,
                  (uint32_t)rows, 1u, 1u, 128u, 1u, 1u,
                  x, w, y, N, N, N, cfg.rms_norm_eps);
    }

    void swiglu(const void* g, const void* u, void* out, int rows, int I, const void* rw = nullptr, bool weighted = false) {
        rt.launch(rows <= 16 ? k_.swiglu_small : k_.swiglu,
                  (uint32_t)((I + 15) / 16), (uint32_t)rows, 1u, 16u, 1u, 1u,
                  g, u, rw, out, I, cfg.swiglu_limit, weighted ? 1 : 0);
    }

    void dense_mlp(const LayerW& lw, const void* x, void* out, int M) {
        const int I = cfg.dense_intermediate;
        project("mlp.gate", lw.mlp.gate, x, big1, M);
        project("mlp.up", lw.mlp.up, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        project("mlp.down", lw.mlp.down, big3, out, M);
    }

    void shared_mlp(const LayerW& lw, const void* x, void* out, int M) {
        const int I = cfg.moe_intermediate;
        project("mlp.shared_gate", lw.mlp.shared_gate, x, big1, M);
        project("mlp.shared_up", lw.mlp.shared_up, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        project("mlp.shared_down", lw.mlp.shared_down, big3, out, M);
    }

    // The same in strips of kLayerStripRows rows: the gate / up / activation scratch is strip-sized.
    void shared_mlp_strips(const LayerW& lw, const void* x, void* out, int M) {
        const size_t row = (size_t)cfg.hidden * 2;
        for (int s0 = 0; s0 < M; s0 += kLayerStripRows) {
            const int rows = std::min(kLayerStripRows, M - s0);
            shared_mlp(lw, (const uint8_t*)x + (size_t)s0 * row, (uint8_t*)out + (size_t)s0 * row, rows);
        }
    }

    void expert_forward(const DevExpert& ep, const void* x, void* out, int M) {
        const int I = cfg.moe_intermediate;
        launch_linear(ep.g, x, big1, M);
        launch_linear(ep.u, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        launch_linear(ep.d, big3, out, M);
    }

    void launch_batched_exl3_moe_wave(const void* x, int pa, int np, int w0, int ng,
                                      int b2_g, int b2_u, int b2_d) {
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        const uint64_t sb = slab_slot_stride;
        auto get_dec = [&](int bits2) -> ze_kernel_handle_t {
            const int idx = exl3_bits2_index(bits2);
            ze_kernel_handle_t k = (idx >= 0) ? exk.moe_dec_slab[(size_t)idx] : nullptr;
            need(k != nullptr, "missing exl3_mul1_moe_dec_slab kernel for bits2=" + std::to_string(bits2));
            return k;
        };
        void* d_slot_w = (uint8_t*)moe_pslot + (size_t)pa * 4;
        void* d_grp_w  = (uint8_t*)moe_grp + (size_t)w0 * 3 * 4;
        rt.h2d(d_slot_w, h_moe_slot + pa, (size_t)np * 4);
        rt.h2d(d_grp_w, h_moe_grp + (size_t)w0 * 3, (size_t)ng * 3 * 4);
        void* a_g_w = (uint8_t*)moe_a_g + (size_t)pa * (size_t)H * 2;
        void* a_u_w = (uint8_t*)moe_a_u + (size_t)pa * (size_t)H * 2;
        rt.launch(exk.moe_rot_slab, (uint32_t)(H / 128), (uint32_t)np, 2u, 16u, 1u, 1u,
                  x, (uint8_t*)moe_tok + (size_t)pa * 4, d_slot_w, expert_slab, a_g_w, a_u_w,
                  sb, slab_off_g_aux, slab_off_u_aux, np, H);
        if (b2_g == b2_u) {
            rt.launch(get_dec(b2_g), (uint32_t)((I + 127) / 128), (uint32_t)ng, 2u, 512u, 1u, 1u,
                      moe_a_g, moe_a_u, expert_slab, d_grp_w, moe_gp, moe_up,
                      sb, slab_off_g_w, slab_off_g_svh, slab_off_u_w, slab_off_u_svh, I, H, 1);
        } else {
            rt.launch(get_dec(b2_g), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_g, moe_a_g, expert_slab, d_grp_w, moe_gp, moe_gp,
                      sb, slab_off_g_w, slab_off_g_svh, slab_off_g_w, slab_off_g_svh, I, H, 1);
            rt.launch(get_dec(b2_u), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_u, moe_a_u, expert_slab, d_grp_w, moe_up, moe_up,
                      sb, slab_off_u_w, slab_off_u_svh, slab_off_u_w, slab_off_u_svh, I, H, 1);
        }
        void* a_d_w = (uint8_t*)moe_a_d + (size_t)pa * (size_t)I * 2;
        rt.launch(k_.moe_swiglu_rot_slab, (uint32_t)(I / 128), (uint32_t)np, 1u, 16u, 1u, 1u,
                  (uint8_t*)moe_gp + (size_t)pa * (size_t)I * 2, (uint8_t*)moe_up + (size_t)pa * (size_t)I * 2,
                  (uint8_t*)moe_pw + (size_t)pa * 4, d_slot_w, expert_slab, a_d_w,
                  sb, slab_off_d_aux, np, I, cfg.swiglu_limit, 1);
        rt.launch(get_dec(b2_d), (uint32_t)((H + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                  moe_a_d, moe_a_d, expert_slab, d_grp_w, moe_yp, moe_yp,
                  sb, slab_off_d_w, slab_off_d_svh, slab_off_d_w, slab_off_d_svh, H, I, 1);
    }

    const std::array<int, 3>* layer_expert_bits(int layer) {
        const int E = cfg.routed_experts;
        if (!expert_bits_built_[(size_t)layer]) {
            const std::string lp = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
            for (int e = 0; e < E; ++e) {
                const std::string ep = lp + std::to_string(e) + ".";
                auto& b = expert_bits_flat_[(size_t)layer * (size_t)E + (size_t)e];
                b[0] = (int)st.get(ep + "gate_proj.trellis").shape[2] / 8;
                b[1] = (int)st.get(ep + "up_proj.trellis").shape[2] / 8;
                b[2] = (int)st.get(ep + "down_proj.trellis").shape[2] / 8;
            }
            expert_bits_built_[(size_t)layer] = 1;
        }
        return &expert_bits_flat_[(size_t)layer * (size_t)E];
    }

    // Grouped routed-expert compute for wide prefill chunks (M >= 32): one INT8/Dec/strip launch sequence per block
    // of pairs via src/dsv41_moe_prefill.hpp, with double-buffered BCS streaming of host-resident experts through the
    // tail slab slots so steady-state prefill never demotes VRAM victims.
    bool sparse_mlp_grouped(int layer, const void* x, void* out, int M, const int32_t* ids_h, const float* w_h) {
        if (!grouped_prefill_ok_ || !scratch_has_grouped_ || !pre_q8) return false;
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        const int E = cfg.routed_experts;
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        if (pre_tab == nullptr || pre_tok == nullptr || pre_pw == nullptr || pre_ord == nullptr ||
            (size_t)P > pre_pairs_cap_ || (size_t)prefill_tab_cap(M) > pre_tab_dev_cap_)
            return false;

        // Flat counting sort: pairs in ascending expert order.
        moe_cnt_.assign((size_t)E, 0);
        moe_flat_.resize((size_t)P);
        moe_tok_ord_pos_.resize((size_t)M);
        moe_pair_pos_.resize((size_t)P);
        if (ep_layer()) {
            // Rank-symmetric grouped-path eligibility: both --ep 2 ranks must take the identical grouped-vs-general
            // decision so their per-layer routed AllReduce sequence can never diverge.
            for (int p = 0; p < P; ++p) {
                const int e = ids_h[p];
                need(e >= 0 && e < E, "router id outside expert range");
                ++moe_cnt_[(size_t)e];
            }
            std::vector<int> all_first((size_t)E + 1, 0);
            for (int e = 0; e < E; ++e) all_first[(size_t)e + 1] = all_first[(size_t)e] + moe_cnt_[(size_t)e];
            const auto* ebits_all = layer_expert_bits(layer);
            int bits_all[3] = {0, 0, 0};
            int n_all = 0;
            for (int e = 0; e < E; ++e) {
                if (moe_cnt_[(size_t)e] == 0) continue;
                const auto& b = ebits_all[e];
                if (n_all == 0) {
                    bits_all[0] = b[0]; bits_all[1] = b[1]; bits_all[2] = b[2];
                } else if (b[0] != bits_all[0] || b[1] != bits_all[1] || b[2] != bits_all[2]) {
                    return false;
                }
                ++n_all;
            }
            if (n_all == 0) return false;
            const int usable_all = slab_cap_slots - loan_slots_;
            const bool streaming_all = (stream_slots >= 2 * kStreamBankSlots) && use_bcs &&
                                       (usable_all >= kStreamBankSlots);
            const int wave_all = streaming_all ? kStreamBankSlots : std::max(1, std::min(usable_all, n_all));
            Dsv41Exl3PathCfg pcfg_all;
            pcfg_all.strip_on = exk.dp_strip_ok && exl3_prefill_i8_;
            pcfg_all.prefill_i8 = exl3_prefill_i8_;
            Dsv41MoeLimits lim_all{kMoeMaxPairs, kMoeMaxDecRows, moe_strip_item_cap()};
            Dsv41MoePlan full_plan;
            if (!dsv41_moe_plan(all_first, wave_all, H, I, bits_all, pcfg_all, lim_all, full_plan)) return false;
            moe_cnt_.assign((size_t)E, 0);
        }
        for (int p = 0; p < P; ++p) {
            const int e = ids_h[p];
            need(e >= 0 && e < E, "router id outside expert range");
            if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
            ++moe_cnt_[(size_t)e];
        }
        moe_off_.resize((size_t)E + 1);
        moe_off_[0] = 0;
        for (int e = 0; e < E; ++e) moe_off_[(size_t)e + 1] = moe_off_[(size_t)e] + moe_cnt_[(size_t)e];
        moe_cur_.resize((size_t)E);
        for (int e = 0; e < E; ++e) moe_cur_[(size_t)e] = moe_off_[(size_t)e];
        for (int p = 0; p < P; ++p) {
            const int e = ids_h[p];
            if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
            moe_flat_[(size_t)moe_cur_[(size_t)e]++] = p;
        }
        moe_uniq_.clear();
        for (int e = 0; e < E; ++e) if (moe_cnt_[(size_t)e] > 0) moe_uniq_.push_back(e);
        const int n_exp = (int)moe_uniq_.size();
        if (n_exp == 0) {
            if (!ep_layer()) return false;
            // This rank owns no routed expert of the call: its partial is zero; still join the peer AllReduce.
            rt.memset_zero(moe_acc, (size_t)M * (size_t)H * 4);
            ep_allreduce_routed(moe_acc, x4, out, M);
            return true;
        }
        // VRAM-resident experts first, then the ones that stream from host RAM or disk, each class in ascending
        // expert order: every hit of the call is computed before any upload is waited for. The hits stay pinned for
        // the whole call (until their wave has run), so cold reads never evict a hit that has not computed yet.
        const uint64_t key_base = (uint64_t)layer * (uint64_t)E;
        const auto in_vram = [&](int e) { return dev_slot_map.find(key_base + (uint64_t)e) != dev_slot_map.end(); };
        std::stable_partition(moe_uniq_.begin(), moe_uniq_.end(), in_vram);
        hit_keys_.clear();
        for (int e : moe_uniq_) {
            if (in_vram(e)) hit_keys_.insert(key_base + (uint64_t)e);
        }

        const auto* ebits = layer_expert_bits(layer);
        const std::array<int, 3> b0 = ebits[moe_uniq_[0]];
        for (int e : moe_uniq_) {
            const std::array<int, 3>& b = ebits[e];
            if (b[0] != b0[0] || b[1] != b0[1] || b[2] != b0[2]) return false;
        }
        const int bits[3] = {b0[0], b0[1], b0[2]};

        // Old pair numbering: sequential in ascending expert order.
        moe_first_.resize((size_t)n_exp + 1);
        pre_old_tok_.resize((size_t)P);
        pre_old_pw_.resize((size_t)P);
        pre_old_ord_.resize((size_t)P);
        std::fill(moe_tok_ord_pos_.begin(), moe_tok_ord_pos_.begin() + M, 0);
        int q = 0;
        for (int i = 0; i < n_exp; ++i) {
            const int e = moe_uniq_[(size_t)i];
            moe_first_[(size_t)i] = q;
            for (int idx = moe_off_[(size_t)e]; idx < moe_off_[(size_t)e + 1]; ++idx) {
                const int p_orig = moe_flat_[(size_t)idx];
                const int tok = p_orig / topk;
                pre_old_tok_[(size_t)q] = tok;
                pre_old_pw_[(size_t)q] = w_h[p_orig];
                pre_old_ord_[(size_t)(tok * topk + moe_tok_ord_pos_[(size_t)tok]++)] = q;
                ++q;
            }
        }
        moe_first_[(size_t)n_exp] = q;
        const int P_local = q;
        if (ep_layer()) {
            // Unowned slots of each token point at the zero-row sentinel P_local (the combine kernels skip it).
            for (int t = 0; t < M; ++t)
                for (int j = moe_tok_ord_pos_[(size_t)t]; j < topk; ++j)
                    pre_old_ord_[(size_t)(t * topk + j)] = P_local;
        } else {
            need(q == P, "grouped MoE pair count mismatch");
        }

        const int usable_slots = slab_cap_slots - loan_slots_;
        const bool streaming = (stream_slots >= 2 * kStreamBankSlots) && use_bcs &&
                               (usable_slots >= kStreamBankSlots);
        const int wave_max = streaming ? kStreamBankSlots : std::max(1, std::min(usable_slots, n_exp));
        Dsv41Exl3PathCfg pcfg;
        pcfg.strip_on = exk.dp_strip_ok && exl3_prefill_i8_;
        pcfg.prefill_i8 = exl3_prefill_i8_;
        // At most kExl3DpStripBytes of dequantized weights per block, so a block's strip items stay in cache.
        Dsv41MoeLimits lim{kMoeMaxPairs, kMoeMaxDecRows, moe_strip_item_cap()};
        pre_plan_ = Dsv41MoePlan{};
        if (!dsv41_moe_plan(moe_first_, wave_max, H, I, bits, pcfg, lim, pre_plan_)) return false;
        if (pre_plan_.max_items > 0) {
            const size_t need_bytes = (size_t)lim.max_strip_items * (size_t)H * (size_t)I;
            need(pre_wq != nullptr && pre_wq_bytes >= need_bytes, "grouped prefill strip scratch missing");
        }

        int32_t* nt = static_cast<int32_t*>(pre_tok_h);
        float* np = static_cast<float*>(pre_pw_h);
        int32_t* no = static_cast<int32_t*>(pre_ord_h);
        for (int p = 0; p < P_local; ++p) {
            const int dst = pre_plan_.perm[(size_t)p];
            nt[dst] = pre_old_tok_[(size_t)p];
            np[dst] = pre_old_pw_[(size_t)p];
        }
        for (int i = 0; i < P; ++i) {
            const int v = pre_old_ord_[(size_t)i];
            no[i] = v < P_local ? pre_plan_.perm[(size_t)v] : P_local;
        }
        rt.h2d(pre_tok, nt, (size_t)P_local * 4);
        rt.h2d(pre_pw, np, (size_t)P_local * 4);
        rt.h2d(pre_ord, no, (size_t)P * 4);

        Dsv41MoePrefillKernels kp;
        kp.actq = exk.moe_actq;
        kp.rot = exk.moe_rot_slab;
        kp.dec_b3 = exk.moe_dec_b3;
        kp.dec = exk.moe_dec_slab;
        kp.pre_i8 = exk.moe_pre_i8;
        kp.strip = exk.dp_strip;
        kp.gemm = exk.dp_gemm_grp;
        kp.swiglu = k_.swiglu;
        {
            static const bool fused_down = []() {
                const char* e = std::getenv("XE_DS_MOE_FUSED_DOWN");
                if (!e || !*e) return false;
                const std::string s(e);
                if (s == "0" || s == "off" || s == "false") return false;
                if (s == "1" || s == "on" || s == "true") return true;
                throw std::runtime_error("Fail-closed: XE_DS_MOE_FUSED_DOWN must be 0 or 1 (got '" + s + "')");
            }();
            if (fused_down) kp.swiglu_rot_actq = k_.swiglu_rot_actq;
        }
        kp.accum = k_.moe_accum_block;
        Dsv41ExpertSlab es;
        es.slab = expert_slab;
        es.slot_bytes = slab_slot_stride;
        es.off = {slab_off_g_w, slab_off_g_aux, slab_off_g_svh,
                  slab_off_u_w, slab_off_u_aux, slab_off_u_svh,
                  slab_off_d_w, slab_off_d_aux, slab_off_d_svh};
        es.bits2 = {bits[0], bits[1], bits[2]};
        Dsv41MoePrefillBufs b;
        b.sz = dsv41_moe_scratch_sizes(pre_plan_, H, I);
        b.q8 = static_cast<uint8_t*>(pre_q8);
        b.sx = static_cast<uint8_t*>(pre_sx);
        b.xh = static_cast<uint8_t*>(pre_xh);
        b.gp = pre_gp;
        b.up = pre_up;
        b.a8d = pre_a8d;
        b.sxd = pre_sxd;
        b.xhd = pre_xhd;
        b.a_g = pre_a_g;
        b.a_u = pre_a_u;
        b.a_d = pre_a_d;
        b.wq = pre_wq;
        // The arena sized pre_* from kMoeMaxPairs / kMoeMaxDecRows; the runtime plan obeys the same limits.
        need(b.sz.q8 <= (size_t)kMoeMaxPairs * (size_t)H * 2 + 512 && b.sz.gp <= (size_t)kMoeMaxPairs * (size_t)I * 2 &&
                 b.sz.up <= (size_t)kMoeMaxPairs * (size_t)I * 2 && b.sz.a8d <= (size_t)kMoeMaxPairs * (size_t)I &&
                 b.sz.a_g <= (size_t)kMoeMaxDecRows * (size_t)H * 2 && b.sz.a_d <= (size_t)kMoeMaxDecRows * (size_t)I * 2 &&
                 b.sz.wq <= pre_wq_bytes,
             "grouped prefill scratch overflow");
        Dsv41MoeBlockIo io;
        io.x = x;
        io.d_tok = pre_tok;
        io.d_pw = pre_pw;
        io.d_ord = pre_ord;
        io.d_tab = pre_tab;
        io.acc = moe_acc;
        io.H = H;
        io.I = I;
        io.top_k = topk;
        io.swiglu_limit = cfg.swiglu_limit;

        rt.memset_zero(moe_acc, (size_t)M * (size_t)H * 4);
        pre_slot_of_.resize((size_t)n_exp);
        pre_mark_.assign((size_t)M, -1);
        pre_tab_vec_.clear();
        pre_tbs_.resize(pre_plan_.blocks.size());

        const int n_waves = (n_exp + wave_max - 1) / wave_max;
        pre_wave_b0_.assign((size_t)n_waves, 0);
        pre_wave_b1_.assign((size_t)n_waves, 0);
        pre_wave_bank_.assign((size_t)n_waves, 0);
        pre_wave_stream_.assign((size_t)n_waves, 0);
        pre_wave_uses_bank_.assign((size_t)n_waves, 0);
        pre_wave_hits_.assign((size_t)n_waves, {});
        {
            int bi = 0;
            for (int w = 0; w < n_waves; ++w) {
                pre_wave_b0_[(size_t)w] = bi;
                while (bi < (int)pre_plan_.blocks.size() && pre_plan_.blocks[(size_t)bi].wave == w) ++bi;
                pre_wave_b1_[(size_t)w] = bi;
                pre_wave_bank_[(size_t)w] = w & 1;
            }
        }

        // Streamed waves run on pure device dependencies (no host wait until the next layer's router sync):
        //   BCS: wait(bank_free[bank]) -> upload the wave's experts -> signal(ready[w])
        //   CCS: wait(ready[w]) -> grouped compute -> signal(free[w])  (this is the next upload's bank_free)
        // Every streamed wave owns one (ready, free) event pair, so nothing is reset while the call is in flight.
        // The previous call's events are reset here: sparse_mlp ran a host sync on the router barrier before
        // reaching this path, and CCS is in order, so every wait and signal of that call has completed.
        for (uint32_t i = 0; i < stream_ev_used_; ++i) rt.event_host_reset(rt.copy_event(kEvStreamBase + i));
        stream_ev_used_ = 0;
        auto ev_ready = [&](int w) { return rt.copy_event(kEvStreamBase + 2u * (uint32_t)w); };
        auto ev_free = [&](int w) { return rt.copy_event(kEvStreamBase + 2u * (uint32_t)w + 1u); };
        need(!streaming || (uint32_t)n_waves <= stream_ev_waves_cap_,
             "grouped prefill needs more copy events than the runtime created");
        ze_event_handle_t bank_free_ev[2] = {nullptr, nullptr};  // CCS-signalled once the bank's last streamed wave computed
        const bool can_cold_stream = cold_stream_ && streaming && gpu_repack_ok && k_.exl3_repack_expert != nullptr;

        auto prepare_wave_meta = [&](int w) {
            const int w0 = w * wave_max;
            const int w1 = std::min(n_exp, w0 + wave_max);
            ++gpu_dispatch_epoch;
            moe_miss_.clear();
            wave_cold_e_.clear();
            wave_cold_slots_.clear();
            pre_wave_hits_[(size_t)w].clear();
            stream_h2d_hosts_.clear();
            std::vector<int> pre_hit_slot((size_t)(w1 - w0), -1);
            std::vector<int> wave_cold_raw;
            for (int i = w0; i < w1; ++i) {
                const int e = moe_uniq_[(size_t)i];
                const uint64_t key = expert_key(layer, e, E);
                auto dit = dev_slot_map.find(key);
                if (dit != dev_slot_map.end()) {
                    pre_hit_slot[(size_t)(i - w0)] = dit->second;
                    pre_wave_hits_[(size_t)w].push_back(key);   // pinned since the call started
                } else if (streaming && host_slot_map.find(key) != host_slot_map.end()) {
                    stream_h2d_hosts_.push_back(host_slot_map.at(key));
                } else {
                    wave_cold_raw.push_back(e);
                }
            }
            if (!wave_cold_raw.empty()) {
                const int free_vram = std::max(0, (slab_cap_slots - loan_slots_) - (int)dev_slot_map.size());
                const Glm5ColdSplit split = glm5_grouped_cold_split((int)wave_cold_raw.size(), free_vram, can_cold_stream);
                for (int ci = 0; ci < split.fill_free_vram; ++ci) moe_miss_.push_back(wave_cold_raw[(size_t)ci]);
            }
            if (!moe_miss_.empty()) {
                prepare_expert_batch(layer, moe_miss_, moe_miss_slots_, &hit_keys_, &stream_h2d_hosts_);
                if (bcs_demote_live) finish_bcs_demote();
            }
            stream_h2d_slots_.clear();
            stream_h2d_hosts_.clear();
            const int bank = w & 1;
            int host_idx = 0;
            for (int i = w0; i < w1; ++i) {
                const int e = moe_uniq_[(size_t)i];
                const uint64_t key = expert_key(layer, e, E);
                int slot = -1;
                auto dit = dev_slot_map.find(key);
                if (dit != dev_slot_map.end()) {
                    slot = dit->second;
                    slab_slots[(size_t)slot].tick = ++expert_tick;
                    slab_slots[(size_t)slot].last_use_epoch = gpu_dispatch_epoch;
                    // Honest pre-lookup counter: only experts that were already in VRAM before this
                    // wave's residency preparation count as VRAM hits (a cold load is a cold read).
                    if (pre_hit_slot[(size_t)(i - w0)] >= 0) ++stat_vram_hits;
                } else {
                    auto hit = host_slot_map.find(key);
                    if (streaming && hit != host_slot_map.end()) {
                        const int hs = hit->second;
                        need(host_idx < kStreamBankSlots, "streaming wave exceeded bank capacity");
                        slot = slab_cap_slots + bank * kStreamBankSlots + host_idx;
                        const HostSlot& h = host_slots[(size_t)hs];
                        SlabSlot& sl = slab_slots[(size_t)slot];
                        sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = h.kind;
                        sl.dev.g.bits2 = h.g_bits2;
                        sl.dev.u.bits2 = h.u_bits2;
                        sl.dev.d.bits2 = h.d_bits2;
                        apply_slab_xefitq_meta(slot, h.xf);
                        sl.key = key;
                        sl.tick = ++expert_tick;
                        sl.last_use_epoch = gpu_dispatch_epoch;
                        sl.occupied = false;
                        stream_h2d_slots_.push_back(slot);
                        stream_h2d_hosts_.push_back(hs);
                        ++host_idx;
                        ++stat_host_hits;
                    } else {
                        need(can_cold_stream, "grouped prefill expert missing after residency preparation");
                        need(host_idx < kStreamBankSlots, "cold streaming wave exceeded bank capacity");
                        slot = slab_cap_slots + bank * kStreamBankSlots + host_idx;
                        wave_cold_e_.push_back(e);
                        wave_cold_slots_.push_back(slot);
                        ++host_idx;
                    }
                }
                pre_slot_of_[(size_t)i] = slot;
            }
            if (!wave_cold_e_.empty()) {
                stream_cold_experts_into_tail_bank(layer, wave_cold_e_, wave_cold_slots_, stream_h2d_hosts_);
            }
            const int b0i = pre_wave_b0_[(size_t)w], b1i = pre_wave_b1_[(size_t)w];
            const size_t tab_before = pre_tab_vec_.size();
            for (int bi = b0i; bi < b1i; ++bi) {
                pre_tbs_[(size_t)bi] = dsv41_moe_block_tables(pre_plan_, bi, pre_slot_of_, nt, pre_mark_, pre_tab_vec_);
            }
            const size_t tab_after = pre_tab_vec_.size();
            need(tab_after <= pre_tab_dev_cap_, "grouped prefill block table overflow");
            if (tab_after > tab_before) {
                std::memcpy(static_cast<int32_t*>(pre_tab_h) + tab_before, pre_tab_vec_.data() + tab_before,
                            (tab_after - tab_before) * 4);
                rt.h2d((uint8_t*)pre_tab + tab_before * 4, static_cast<int32_t*>(pre_tab_h) + tab_before,
                       (tab_after - tab_before) * 4);
            }
            pre_wave_stream_[(size_t)w] = stream_h2d_slots_.empty() ? 0 : 1;
            pre_wave_uses_bank_[(size_t)w] = (!stream_h2d_slots_.empty() || !wave_cold_slots_.empty()) ? 1 : 0;
            if (!stream_h2d_slots_.empty()) {
                if (bcs_demote_live) finish_bcs_demote();
                // The bank's previous streamed wave must have finished computing before its slots are overwritten.
                if (bank_free_ev[bank]) rt.bcs_wait(bank_free_ev[bank]);
                uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
                for (size_t i = 0; i < stream_h2d_slots_.size(); ++i) {
                    const int vs = stream_h2d_slots_[i];
                    const int hs = stream_h2d_hosts_[i];
                    const bool last = (i + 1 == stream_h2d_slots_.size());
                    rt.h2d_bcs(dev_base + (uint64_t)vs * slab_slot_stride, host_slot_ptr(hs),
                               (size_t)slab_slot_stride, last ? ev_ready(w) : nullptr);
                    host_inflight_.insert(hs);
                }
            }
            if (pre_wave_uses_bank_[(size_t)w]) {
                stream_ev_used_ = std::max(stream_ev_used_, 2u * (uint32_t)(w + 1));
            }
        };

        // Two waves in flight. A streamed wave uploads into the bank its predecessor on that bank has finished with,
        // and that predecessor's free event is only known once its compute is enqueued, so a wave is prepared once
        // the wave two before it is enqueued. With the VRAM hits first this primes both banks while the hits compute.
        int prepared = 0;
        auto prepare_upto = [&](int upto) {
            while (prepared < upto && prepared < n_waves) prepare_wave_meta(prepared++);
        };
        prepare_upto(2);
        for (int w = 0; w < n_waves; ++w) {
            if (pre_wave_stream_[(size_t)w]) rt.ccs_wait(ev_ready(w));  // device-side: uploads landed
            const int b0i = pre_wave_b0_[(size_t)w], b1i = pre_wave_b1_[(size_t)w];
            for (int bi = b0i; bi < b1i; ++bi) {
                dsv41_moe_prefill_block(rt, kp, es, b, pre_plan_.blocks[(size_t)bi], pre_tbs_[(size_t)bi], io);
            }
            if (pre_wave_uses_bank_[(size_t)w]) {
                rt.ccs_barrier_signal(ev_free(w));
                bank_free_ev[w & 1] = ev_free(w);
            }
            // The wave's hits have computed: their slots are fair game for the cold reads of later waves.
            for (uint64_t key : pre_wave_hits_[(size_t)w]) hit_keys_.erase(key);
            prepare_upto(w + 3);   // waves w + 1 and w + 2
        }
        if (ep_layer()) {
            ep_allreduce_routed(moe_acc, x4, out, M);
        } else {
            rt.launch(k_.moe_finish_bf16, (uint32_t)((H + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u,
                      moe_acc, x4, out, M, H);
        }
        return true;
    }

    // Grouped routed-expert compute for native FP8 checkpoints. Pairs are counting-sorted once on the host,
    // their token rows are gathered on the GPU into contiguous pair-major scratch, and every projection runs as
    // one multi-tile XMX launch per slab batch. The FP8 path keeps the router weight in the final accumulation
    // (unlike the EXL3 rotated-input path), so the small helper remains exactly the same elementwise swiglu.
    bool sparse_mlp_grouped_fp8(int layer, const void* x, void* out, int M, const int32_t* ids_h, const float* w_h) {
        if (exl3 || xefitq || !grouped_prefill_ok_ || !scratch_has_grouped_ || pre_q8 == nullptr || pre_gp == nullptr ||
            pre_up == nullptr || pre_a_g == nullptr || pre_wq == nullptr || pre_tok == nullptr || pre_pw == nullptr ||
            pre_tab == nullptr) {
            return false;
        }
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        const int E = cfg.routed_experts;
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        if ((size_t)P > pre_pairs_cap_ || pre_tok_h == nullptr || pre_pw_h == nullptr || pre_tab_h == nullptr) {
            return false;
        }

        moe_cnt_.assign((size_t)E, 0);
        moe_flat_.resize((size_t)P);
        for (int p = 0; p < P; ++p) {
            const int e = ids_h[p];
            need(e >= 0 && e < E, "router id outside expert range");
            if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
            ++moe_cnt_[(size_t)e];
        }
        moe_off_.resize((size_t)E + 1);
        moe_off_[0] = 0;
        for (int e = 0; e < E; ++e) moe_off_[(size_t)e + 1] = moe_off_[(size_t)e] + moe_cnt_[(size_t)e];
        moe_cur_.resize((size_t)E);
        for (int e = 0; e < E; ++e) moe_cur_[(size_t)e] = moe_off_[(size_t)e];
        for (int p = 0; p < P; ++p) {
            const int e = ids_h[p];
            if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
            moe_flat_[(size_t)moe_cur_[(size_t)e]++] = p;
        }
        const int P_local = moe_off_[(size_t)E];
        if (P_local == 0) {
            need(ep_layer(), "router selected no experts");
            rt.memset_zero(moe_acc, (size_t)M * (size_t)H * 4);
            ep_allreduce_routed(moe_acc, x4, out, M);
            return true;
        }

        std::vector<int> sorted_e((size_t)P_local);
        int32_t* nt = static_cast<int32_t*>(pre_tok_h);
        float* npw = static_cast<float*>(pre_pw_h);
        int q = 0;
        for (int e = 0; e < E; ++e) {
            for (int idx = moe_off_[(size_t)e]; idx < moe_off_[(size_t)e + 1]; ++idx) {
                const int p_orig = moe_flat_[(size_t)idx];
                sorted_e[(size_t)q] = e;
                nt[q] = p_orig / topk;
                npw[q] = w_h[p_orig];
                ++q;
            }
        }
        need(q == P_local, "grouped FP8 MoE pair count mismatch");
        rt.h2d(pre_tok, nt, (size_t)P_local * 4);
        rt.h2d(pre_pw, npw, (size_t)P_local * 4);
        rt.memset_zero(moe_acc, (size_t)M * (size_t)H * 4);

        struct Seg {
            int e = 0;
            int first = 0;
            int last = 0;
        };
        const int slot_cap = std::max(1, slab_cap_slots - loan_slots_);
        size_t tab_words_used = 0;
        for (int block0 = 0; block0 < P_local; block0 += kMoeMaxPairs) {
            const int block1 = std::min(P_local, block0 + kMoeMaxPairs);
            const int nb = block1 - block0;
            rt.launch(k_.gather_rows, (uint32_t)((H + 255) / 256), (uint32_t)nb, 1u, 256u, 1u, 1u,
                      x, (uint8_t*)pre_tok + (size_t)block0 * 4, pre_q8, nb, H);

            std::vector<Seg> segs;
            segs.reserve((size_t)std::min(nb, E));
            for (int pos = block0; pos < block1;) {
                const int e = sorted_e[(size_t)pos];
                int last = pos + 1;
                while (last < block1 && sorted_e[(size_t)last] == e) ++last;
                segs.push_back({e, pos, last});
                pos = last;
            }

            for (size_t s0 = 0; s0 < segs.size();) {
                const size_t s1 = std::min(segs.size(), s0 + (size_t)slot_cap);
                moe_ordered_.clear();
                moe_ordered_.reserve(s1 - s0);
                for (size_t si = s0; si < s1; ++si) moe_ordered_.push_back(segs[si].e);
                ++gpu_dispatch_epoch;
                prepare_expert_batch(layer, moe_ordered_, moe_miss_slots_);

                int32_t* tab_h = static_cast<int32_t*>(pre_tab_h) + tab_words_used;
                void* tab_d = (uint8_t*)pre_tab + tab_words_used * 4;
                struct SmallTile {
                    int slot = 0;
                    int row = 0;
                    int rows = 0;
                };
                std::vector<SmallTile> small_tiles;
                int n_tiles = 0;
                for (size_t si = s0; si < s1; ++si) {
                    const Seg& sg = segs[si];
                    const int slot = moe_miss_slots_[si - s0];
                    for (int pos = sg.first; pos < sg.last; pos += 32) {
                        const int rows = std::min(32, sg.last - pos);
                        const int row = pos - block0;
                        // Per-expert rollback chooses XMX per kLayerStripRows slice of the expert's
                        // token-ordered row list, not from the expert's total row count.
                        const int ord = pos - moe_off_[(size_t)sg.e];
                        const int strip0 = (ord / kLayerStripRows) * kLayerStripRows;
                        const int strip_rows = std::min(kLayerStripRows, moe_cnt_[(size_t)sg.e] - strip0);
                        if (strip_rows >= fp8_xmx_min_m_) {
                            tab_h[3 * n_tiles + 0] = slot;
                            tab_h[3 * n_tiles + 1] = row;
                            tab_h[3 * n_tiles + 2] = rows;
                            ++n_tiles;
                        } else {
                            small_tiles.push_back({slot, row, rows});
                        }
                    }
                }
                tab_words_used += (size_t)3 * (size_t)n_tiles;
                need(tab_words_used <= pre_tab_dev_cap_, "grouped FP8 prefill tile table overflow");
                rt.h2d(tab_d, tab_h, (size_t)3 * (size_t)n_tiles * 4);

                // Experts below XE_GLM5_FP8_XMX_MIN_M total rows keep the exact scalar projection of the per-expert
                // path; the grouped XMX launch covers every tile of an expert launch_linear would have given to XMX.
                const long sb = (long)slab_slot_stride;
                auto fp8_project = [&](const void*xin, void* yout, long woff, long soff, int N, int K) {
                    if (n_tiles > 0) {
                        rt.launch(k_.fp8_xmx_grouped, (uint32_t)((N + 63) / 64), (uint32_t)n_tiles, 1u,
                                  128u, 1u, 1u, xin, expert_slab, tab_d, yout,
                                  sb, woff, soff, N, K, 0);
                    }
                    for (const SmallTile& t : small_tiles) {
                        uint8_t* base = (uint8_t*)expert_slab + (size_t)t.slot * (size_t)sb;
                        void* xt = (uint8_t*)xin + (size_t)t.row * (size_t)K * 2;
                        void* yt = (uint8_t*)yout + (size_t)t.row * (size_t)N * 2;
                        rt.launch(t.rows <= 16 ? k_.fp8_linear_small : k_.fp8_linear,
                                  (uint32_t)((N + 7) / 8), (uint32_t)t.rows, 1u, 128u, 1u, 1u,
                                  xt, base + woff, base + soff, yt, t.rows, N, K, 0);
                    }
                };
                fp8_project(pre_q8, pre_gp, (long)slab_off_g_w, (long)slab_off_g_aux, I, H);
                fp8_project(pre_q8, pre_up, (long)slab_off_u_w, (long)slab_off_u_aux, I, H);

                const int brow0 = segs[s0].first - block0;
                const int brow1 = segs[s1 - 1].last - block0;
                const int brows = brow1 - brow0;
                uint8_t* gp_b = (uint8_t*)pre_gp + (size_t)brow0 * (size_t)I * 2;
                uint8_t* up_b = (uint8_t*)pre_up + (size_t)brow0 * (size_t)I * 2;
                // Keep the activation in the EXL3-dead pre_a_g scratch: restrict-qualified elementwise
                // kernels must never alias their input, and the gathered-x rows still live in pre_q8.
                swiglu(gp_b, up_b, (uint8_t*)pre_a_g + (size_t)brow0 * (size_t)I * 2, brows, I);

                fp8_project(pre_a_g, pre_wq, (long)slab_off_d_w, (long)slab_off_d_aux, H, I);
                for (size_t si = s0; si < s1; ++si) {
                    const int row0 = segs[si].first - block0;
                    const int rows = segs[si].last - segs[si].first;
                    rt.launch(k_.moe_accum_pair_rows, (uint32_t)((H + 255) / 256), (uint32_t)rows, 1u,
                              256u, 1u, 1u, moe_acc, pre_wq,
                              (uint8_t*)pre_tok + (size_t)block0 * 4,
                              (uint8_t*)pre_pw + (size_t)block0 * 4,
                              row0, rows, H);
                }
                s0 = s1;
            }
        }

        if (ep_layer()) {
            ep_allreduce_routed(moe_acc, x4, out, M);
        } else {
            rt.launch(k_.moe_finish_shared, (uint32_t)((M * H + 255) / 256), 1u, 1u,
                      256u, 1u, 1u, moe_acc, x4, out, M * H);
        }
        return true;
    }

    void sparse_mlp(int layer, const LayerW& lw, const void* x, void* out, int M) {
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        const int E = cfg.routed_experts;
        rt.ts_project(M, layer, "router.bf16", [&] { return size_t(E) * cfg.hidden * 2; },
                      [&] { launch_router(x, route_logits, M, lw); });
        auto* ids_p = static_cast<int32_t*>(route_ids_h);
        auto* w_p = static_cast<float*>(route_w_h);
        rt.d2h(ids_p, route_ids, (size_t)P * 4);
        rt.d2h(w_p, route_w, (size_t)P * 4);
        const bool cpu_cold_eligible =
            cpu_cold_pool_ != nullptr && exl3 && M <= kExl3CpuColdMaxTokens && M <= kSmallRows;
        if (cpu_cold_eligible) {
            rt.d2h(h_x_cpu_, x, (size_t)M * (size_t)cfg.hidden * 2u);
        }
        const bool router_async = router_ev != nullptr;
        if (router_async) {
            if (router_ev_armed) {
                rt.sync();
                rt.event_host_reset(router_ev);
                router_ev_armed = false;
            }
            rt.ccs_barrier_signal(router_ev);
            router_ev_armed = true;
        }
        // Shared expert runs on CCS immediately after the router barrier while the host wakes and plans experts.
        prof_begin(M);
        shared_mlp_strips(lw, x, x4, M);
        prof_end(kPhShared, M);
        if (router_async) {
            rt.event_host_sync(router_ev);
            rt.event_host_reset(router_ev);
            router_ev_armed = false;
        } else {
            rt.sync();
        }
        gpu_synced_epoch = gpu_dispatch_epoch;
        reset_bcs_events_after_sync();
        for (int p = 0; p < P; ++p) {
            need(ids_p[p] >= 0 && ids_p[p] < E, "router id outside expert range");
        }
        if (hot_profile_ && layer >= lb && layer < le && M <= kSmallRows) {
            if (!ep_layer()) {
                for (int m = 0; m < M; ++m) hot_profile_->record(layer - lb, ids_p + (size_t)m * topk, topk);
            } else {
                std::vector<int> owned((size_t)topk);
                for (int m = 0; m < M; ++m) {
                    int n = 0;
                    for (int k = 0; k < topk; ++k) {
                        const int e = ids_p[(size_t)m * topk + (size_t)k];
                        if (dsv41_ep_owns(e, ep_rank_, ep_size_)) owned[(size_t)n++] = e;
                    }
                    if (n > 0) hot_profile_->record(layer - lb, owned.data(), n);
                }
            }
            hot_profile_dirty_ = true;
            if (++hot_profile_records_ >= 4096u) {
                hot_profile_records_ = 0;
                save_hot_profile();
            }
        }

        const bool can_batched = exl3 && M <= kSmallRows && P <= batched_p_cap_ && moe_a_g != nullptr &&
                                 exk.moe_rot_slab != nullptr && slab_cap_slots >= topk;
        if (can_batched) {
            moe_cnt_.assign((size_t)E, 0);
            moe_flat_.resize((size_t)P);
            moe_pair_pos_.resize((size_t)P);
            moe_tok_ord_pos_.resize((size_t)M);
            for (int p = 0; p < P; ++p) ++moe_cnt_[(size_t)ids_p[p]];
            moe_off_.resize((size_t)E + 1);
            moe_off_[0] = 0;
            for (int e = 0; e < E; ++e) moe_off_[(size_t)e + 1] = moe_off_[(size_t)e] + moe_cnt_[(size_t)e];
            moe_cur_.resize((size_t)E);
            for (int e = 0; e < E; ++e) moe_cur_[(size_t)e] = moe_off_[(size_t)e];
            for (int p = 0; p < P; ++p) moe_flat_[(size_t)moe_cur_[(size_t)ids_p[p]]++] = p;
            moe_uniq_.clear();
            for (int e = 0; e < E; ++e) {
                if (moe_cnt_[(size_t)e] == 0) continue;
                if (ep_layer() && !dsv41_ep_owns(e, ep_rank_, ep_size_)) continue;
                moe_uniq_.push_back(e);
            }
            if (moe_uniq_.empty()) {
                // --ep 2: this rank owns no routed expert for any token of the call (its partial is exactly zero).
                need(ep_layer(), "router selected no experts");
                rt.memset_zero(moe_acc, (size_t)M * (size_t)cfg.hidden * 4);
                ep_allreduce_routed(moe_acc, x4, out, M);
                return;
            }

            moe_hit_.clear();
            moe_miss_.clear();
            moe_stream_slots_.clear();
            moe_stream_hosts_.clear();
            const bool can_stream = (stream_slots > 0) && use_bcs;
            const int active_vram_cap = std::max(0, slab_cap_slots - loan_slots_);
            int free_vram_left = std::max(0, active_vram_cap - (int)dev_slot_map.size());
            int promoted_displacements = 0;
            bool min_vram_freq_ready = false;
            uint32_t min_vram_freq = 0;
            // First pass: register VRAM hits and pin their keys before any LFU victim scan.
            hit_keys_.clear();
            for (int e : moe_uniq_) {
                const uint64_t key = expert_key(layer, e, E);
                if (dev_slot_map.find(key) != dev_slot_map.end()) {
                    expert_freq_.note_hit(key);
                    hit_keys_.insert(key);
                    moe_hit_.push_back(e);
                }
            }
            for (int e : moe_uniq_) {
                const uint64_t key = expert_key(layer, e, E);
                if (hit_keys_.count(key)) continue;
                auto hit = can_stream ? host_slot_map.find(key) : host_slot_map.end();
                if (hit != host_slot_map.end()) {
                    const uint32_t cand_freq = expert_freq_.note_hit(key);
                    bool promote = false;
                    if (free_vram_left > 0) {
                        promote = true;
                    } else if (decode_promote_ > 0 && promoted_displacements < 2 &&
                               (decode_promote_ == 1 || cand_freq >= (uint32_t)decode_promote_)) {
                        if (decode_promote_ >= 2 && !min_vram_freq_ready) {
                            min_vram_freq = glm5_min_vram_freq(
                                active_vram_cap,
                                [&](int s) { return hit_keys_.count(slab_slots[(size_t)s].key) != 0; },
                                [&](int s) { return slab_slots[(size_t)s].occupied; },
                                [&](int s) { return expert_freq_.get(slab_slots[(size_t)s].key); });
                            min_vram_freq_ready = true;
                        }
                        promote = glm5_should_promote_lfu(cand_freq, min_vram_freq, false, decode_promote_);
                    }
                    if (!promote && (int)moe_stream_hosts_.size() < stream_slots) {
                        moe_stream_slots_.push_back(e);
                        moe_stream_hosts_.push_back(hit->second);
                        HostSlot& h = host_slots[(size_t)hit->second];
                        if (h.dec_hits < UINT32_MAX) ++h.dec_hits;
                    } else {
                        if (free_vram_left > 0) --free_vram_left;
                        else ++promoted_displacements;
                        moe_miss_.push_back(e);
                    }
                } else {
                    expert_freq_.note_hit(key);
                    moe_miss_.push_back(e);
                }
            }
            if ((int)(moe_hit_.size() + moe_stream_slots_.size() + moe_miss_.size()) <= slab_cap_slots + stream_slots) {
                // Optional portable CPU-in-RAM EXL3 offload: peel off an optimal subset of RAM-hit experts
                // onto host AVX2 workers overlapped with GPU VRAM-hit compute + remaining BCS transfers.
                cpu_cold_tasks_.clear();
                moe_cpu_hosts_.clear();
                if (cpu_cold_eligible && !moe_stream_hosts_.empty()) {
                    const double bcs_ms_est =
                        ((double)slab_slot_stride / (1024.0 * 1024.0 * 1024.0)) / 12.0 * 1000.0;
                    const double vram_ms_est = (double)moe_hit_.size() * 0.025 +
                                               (double)moe_miss_.size() * 0.65;
                    const int want_cpu = exl3_cpu_cold_pick_count(
                        (int)moe_stream_hosts_.size(), cpu_cold_max_, cpu_cold_ms_est_, bcs_ms_est, vram_ms_est);
                    if (want_cpu > 0) {
                        std::vector<int> keep_e;
                        std::vector<int> keep_h;
                        keep_e.reserve(moe_stream_slots_.size());
                        keep_h.reserve(moe_stream_hosts_.size());
                        for (size_t i = 0; i < moe_stream_hosts_.size(); ++i) {
                            const int e = moe_stream_slots_[i];
                            const int hs = moe_stream_hosts_[i];
                            const HostSlot& h = host_slots[(size_t)hs];
                            const int nr = moe_off_[(size_t)e + 1] - moe_off_[(size_t)e];
                            const bool ok = (int)cpu_cold_tasks_.size() < want_cpu &&
                                            nr >= 1 && nr <= kExl3CpuColdMaxRowsPerExpert &&
                                            !host_inflight_.count(hs) && !host_pop_inflight_.count(hs) &&
                                            h.kind == G5Linear::Kind::EXL3 &&
                                            exl3_cpu_cold_bits2_supported(h.g_bits2) &&
                                            exl3_cpu_cold_bits2_supported(h.u_bits2) &&
                                            exl3_cpu_cold_bits2_supported(h.d_bits2);
                            if (ok) {
                                Exl3CpuColdTask t{};
                                t.slot = host_slot_ptr(hs);
                                t.off = {slab_off_g_w, slab_off_g_aux, slab_off_g_svh,
                                         slab_off_u_w, slab_off_u_aux, slab_off_u_svh,
                                         slab_off_d_w, slab_off_d_aux, slab_off_d_svh};
                                t.bits2 = {h.g_bits2, h.u_bits2, h.d_bits2};
                                t.n_rows = nr;
                                for (int r = 0; r < nr; ++r) {
                                    const int p_orig = moe_flat_[(size_t)(moe_off_[(size_t)e] + r)];
                                    t.rows[(size_t)r] = p_orig / topk;
                                    t.weights[(size_t)r] = w_p[p_orig];
                                }
                                cpu_cold_tasks_.push_back(t);
                                moe_cpu_hosts_.push_back(hs);
                                host_slots[(size_t)hs].tick = ++expert_tick;
                                ++stat_host_hits;
                            } else {
                                keep_e.push_back(e);
                                keep_h.push_back(hs);
                            }
                        }
                        if (!cpu_cold_tasks_.empty()) {
                            moe_stream_slots_.swap(keep_e);
                            moe_stream_hosts_.swap(keep_h);
                        }
                    }
                }
                struct CpuColdGuard {
                    Exl3CpuColdMoePool* p = nullptr;
                    ~CpuColdGuard() { if (p) p->drain_noexcept(); }
                } cpu_guard;
                const bool use_cpu_cold = !cpu_cold_tasks_.empty();
                if (use_cpu_cold) {
                    std::memset(h_cpu_acc_, 0, (size_t)M * (size_t)cfg.hidden * 4u);
                    cpu_cold_pool_->submit_async(h_x_cpu_, M, cpu_cold_tasks_.data(), (int)cpu_cold_tasks_.size(),
                                                 cfg.swiglu_limit, h_cpu_acc_);
                    cpu_guard.p = cpu_cold_pool_.get();
                }

#ifdef DSV41_HAVE_LINUX_IO_URING
                struct PreColdGuard {
                    Glm5NextModel::Impl* self = nullptr;
                    ~PreColdGuard() { if (self) self->clear_pre_cold_noexcept(); }
                } pre_cold_guard{this};
                if (!moe_miss_.empty() && (gpu_repack_ok || !exl3)) {
                    std::vector<int> cold_now;
                    cold_now.reserve(moe_miss_.size());
                    for (int e : moe_miss_) {
                        const uint64_t key = expert_key(layer, e, E);
                        if (host_slot_map.find(key) == host_slot_map.end()) cold_now.push_back(e);
                        if (cold_now.size() >= (size_t)std::max(1, stage_cap_slots)) break;
                    }
                    (void)submit_pre_cold_experts(layer, cold_now);
                }
#endif

                moe_ordered_.clear();
                moe_ordered_.insert(moe_ordered_.end(), moe_hit_.begin(), moe_hit_.end());
                moe_ordered_.insert(moe_ordered_.end(), moe_stream_slots_.begin(), moe_stream_slots_.end());
                moe_ordered_.insert(moe_ordered_.end(), moe_miss_.begin(), moe_miss_.end());
                moe_first_.resize(moe_ordered_.size() + 1);
                moe_pair_pos_.assign((size_t)P, -1);
                int p_cur = 0;
                for (size_t ei = 0; ei < moe_ordered_.size(); ++ei) {
                    moe_first_[ei] = p_cur;
                    const int e = moe_ordered_[ei];
                    for (int idx = moe_off_[(size_t)e]; idx < moe_off_[(size_t)e + 1]; ++idx) {
                        const int p_orig = moe_flat_[(size_t)idx];
                        h_moe_tok[p_cur] = p_orig / topk;
                        h_moe_pw[p_cur] = w_p[p_orig];
                        moe_pair_pos_[(size_t)p_orig] = p_cur;
                        ++p_cur;
                    }
                }
                moe_first_[moe_ordered_.size()] = p_cur;
                std::fill(moe_tok_ord_pos_.begin(), moe_tok_ord_pos_.begin() + M, 0);
                for (int e : moe_uniq_) {
                    for (int idx = moe_off_[(size_t)e]; idx < moe_off_[(size_t)e + 1]; ++idx) {
                        const int p_orig = moe_flat_[(size_t)idx];
                        const int pos = moe_pair_pos_[(size_t)p_orig];
                        if (pos < 0) continue;   // handled on CPU
                        const int tok = p_orig / topk;
                        h_moe_ord[tok * topk + moe_tok_ord_pos_[(size_t)tok]++] = pos;
                    }
                }
                if (ep_layer() || use_cpu_cold) {
                    // GPU pairs are 0..p_cur-1; unowned (--ep 2) or CPU-offloaded slots point at the all-zero row p_cur.
                    for (int t = 0; t < M; ++t)
                        for (int j = moe_tok_ord_pos_[(size_t)t]; j < topk; ++j)
                            h_moe_ord[t * topk + j] = p_cur;
                    for (int p = p_cur; p < P; ++p) {
                        h_moe_tok[p] = 0;
                        h_moe_pw[p] = 0.0f;
                    }
                    rt.memset_zero((uint8_t*)moe_yp + (size_t)p_cur * (size_t)cfg.hidden * 2, (size_t)cfg.hidden * 2);
                }
                if (!moe_ordered_.empty()) {
                    rt.h2d(moe_tok, h_moe_tok, (size_t)P * 4);
                    rt.h2d(moe_pw, h_moe_pw, (size_t)P * 4);
                    rt.h2d(moe_ord, h_moe_ord, (size_t)P * 4);
                }

                ++gpu_dispatch_epoch;
                hit_keys_.clear();
                int grp_cursor = 0;
                auto run_wave_slots = [&](size_t w0, size_t w1, const std::vector<int>& wslots) {
                    if (w0 == w1) return;
                    const int n_exp = (int)(w1 - w0);
                    const int pa = moe_first_[w0], np = moe_first_[w1] - pa;
                    const int g0 = grp_cursor;
                    bool uniform = true;
                    const DevExpert& d0 = slab_slots[(size_t)wslots[0]].dev;
                    const int bg = d0.g.bits2, bu = d0.u.bits2, bd = d0.d.bits2;
                    for (int i = 0; i < n_exp; ++i) {
                        const int s = wslots[(size_t)i];
                        const DevExpert& de = slab_slots[(size_t)s].dev;
                        if (de.g.bits2 != bg || de.u.bits2 != bu || de.d.bits2 != bd) uniform = false;
                        const int a = moe_first_[w0 + (size_t)i], b = moe_first_[w0 + (size_t)i + 1];
                        for (int p = a; p < b; ++p) h_moe_slot[p] = s;
                        for (int sub = a; sub < b; sub += 16) {
                            h_moe_grp[grp_cursor * 3 + 0] = s;
                            h_moe_grp[grp_cursor * 3 + 1] = sub;
                            h_moe_grp[grp_cursor * 3 + 2] = std::min(16, b - sub);
                            ++grp_cursor;
                        }
                    }
                    const int ng = grp_cursor - g0;
                    const size_t begin = rt.ts_cursor_;
                    if (uniform && exl3_bits2_index(bg) >= 0 && exk.moe_dec_slab[(size_t)exl3_bits2_index(bg)] != nullptr) {
                        launch_batched_exl3_moe_wave(x, pa, np, g0, ng, bg, bu, bd);
                    } else {
                        int gi = g0;
                        for (int i = 0; i < n_exp; ++i) {
                            const int a = moe_first_[w0 + (size_t)i], b = moe_first_[w0 + (size_t)i + 1];
                            const int sg = (b - a + 15) / 16;
                            const DevExpert& de = slab_slots[(size_t)wslots[(size_t)i]].dev;
                            launch_batched_exl3_moe_wave(x, a, b - a, gi, sg, de.g.bits2, de.u.bits2, de.d.bits2);
                            gi += sg;
                        }
                    }
                    if (M == 1 && rt.ts_mbu_active()) {
                        size_t bytes = 0;
                        for (int slot : wslots) {
                            const auto& e = slab_slots[(size_t)slot].dev;
                            bytes += exl3_weight_bytes(cfg.hidden, cfg.moe_intermediate, e.g.bits2)
                                   + exl3_weight_bytes(cfg.hidden, cfg.moe_intermediate, e.u.bits2)
                                   + exl3_weight_bytes(cfg.moe_intermediate, cfg.hidden, e.d.bits2);
                        }
                        rt.ts_mbu_.push_back({begin, rt.ts_cursor_, ts_projection_name(layer, "routed.exl3"), bytes});
                    }
                };
                // Host-resident experts stream through the tail slab slots over BCS while Wave 0 computes on CCS:
                // no promotion into the persistent slab and no victim demotion (cuts decode PCIe traffic ~2x).
                ze_event_handle_t stream_ev = use_bcs ? rt.copy_event(kEvStreamDecode) : nullptr;
                if (!moe_stream_hosts_.empty()) {
                    uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
                    for (size_t i = 0; i < moe_stream_hosts_.size(); ++i) {
                        const int hs = moe_stream_hosts_[i];
                        const int vs = slab_cap_slots + (int)i;
                        const HostSlot& h = host_slots[(size_t)hs];
                        SlabSlot& sl = slab_slots[(size_t)vs];
                        sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = h.kind;
                        sl.dev.g.bits2 = h.g_bits2;
                        sl.dev.u.bits2 = h.u_bits2;
                        sl.dev.d.bits2 = h.d_bits2;
                        apply_slab_xefitq_meta(vs, h.xf);
                        host_slots[(size_t)hs].tick = ++expert_tick;
                        moe_stream_slots_[i] = vs;
                        const bool last = (i + 1 == moe_stream_hosts_.size());
                        rt.h2d_bcs(dev_base + (uint64_t)vs * slab_slot_stride, host_slot_ptr(hs),
                                   (size_t)slab_slot_stride, last ? stream_ev : nullptr);
                        host_inflight_.insert(hs);
                        ++stat_host_hits;
                    }
                }
                if (!moe_hit_.empty()) {
                    moe_hit_slots_.resize(moe_hit_.size());
                    for (size_t i = 0; i < moe_hit_.size(); ++i) {
                        const uint64_t key = expert_key(layer, moe_hit_[i], E);
                        hit_keys_.insert(key);
                        const int s = dev_slot_map.at(key);
                        slab_slots[(size_t)s].tick = ++expert_tick;
                        slab_slots[(size_t)s].last_use_epoch = gpu_dispatch_epoch;
                        moe_hit_slots_[i] = s;
                        ++stat_vram_hits;
                    }
                    run_wave_slots(0, moe_hit_.size(), moe_hit_slots_);
                }
                if (!moe_stream_hosts_.empty()) {
                    rt.ccs_wait(stream_ev);
                    stream_decode_ev_armed_ = true;
                    run_wave_slots(moe_hit_.size(), moe_hit_.size() + moe_stream_hosts_.size(), moe_stream_slots_);
                }
                if (!moe_miss_.empty()) {
                    const std::vector<int>* busy_hosts = &moe_stream_hosts_;
                    if (use_cpu_cold) {
                        moe_busy_hosts_ = moe_stream_hosts_;
                        moe_busy_hosts_.insert(moe_busy_hosts_.end(), moe_cpu_hosts_.begin(), moe_cpu_hosts_.end());
                        busy_hosts = &moe_busy_hosts_;
                    }
                    prepare_expert_batch(layer, moe_miss_, moe_miss_slots_, &hit_keys_, busy_hosts);
                    run_wave_slots(moe_hit_.size() + moe_stream_hosts_.size(), moe_ordered_.size(), moe_miss_slots_);
                }
                if (use_cpu_cold) {
                    cpu_cold_pool_->wait(&cpu_cold_stats_);
                    cpu_guard.p = nullptr;
                    if (cpu_cold_stats_.last_cpu_ms > 0.0 && !cpu_cold_tasks_.empty()) {
                        const double sample = cpu_cold_stats_.last_cpu_ms / (double)cpu_cold_tasks_.size();
                        cpu_cold_ms_est_ = 0.8 * cpu_cold_ms_est_ + 0.2 * sample;
                    }
                    if (!moe_ordered_.empty()) {
                        rt.launch(k_.moe_combine_f32, (uint32_t)(cfg.hidden / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                                  moe_yp, moe_ord, moe_acc, cfg.hidden, topk);
                    } else {
                        rt.memset_zero(moe_acc, (size_t)M * (size_t)cfg.hidden * 4u);
                    }
                    const int n_elems = M * cfg.hidden;
                    rt.h2d(d_cpu_acc_, h_cpu_acc_, (size_t)n_elems * 4u);
                    const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 2) + 255u) / 256u);
                    rt.launch(k_.ep_reduce, gx, 1u, 1u, 256u, 1u, 1u, moe_acc, d_cpu_acc_, n_elems, 0);
                    if (ep_layer()) {
                        ep_allreduce_routed(moe_acc, x4, out, M);
                    } else {
                        rt.launch(k_.moe_finish_bf16, (uint32_t)((cfg.hidden + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u,
                                  moe_acc, x4, out, M, cfg.hidden);
                    }
                } else if (ep_layer()) {
                    // Local routed partial in FP32 (sentinel row p_cur reads as exact zero), pair AllReduce, then shared
                    // expert added once -> BF16 out identically on both ranks.
                    rt.launch(k_.moe_combine_f32, (uint32_t)(cfg.hidden / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                              moe_yp, moe_ord, moe_acc, cfg.hidden, topk);
                    ep_allreduce_routed(moe_acc, x4, out, M);
                } else {
                    rt.launch(k_.moe_combine, (uint32_t)(cfg.hidden / 16), (uint32_t)M, 1u, 16u, 1u, 1u,
                              moe_yp, moe_ord, x4, out, cfg.hidden, topk);
                }
                return;
            }
        }

        if (M > kSmallRows && !xefitq) {
            prof_begin(M);
            const bool grouped_ok = exl3 ? sparse_mlp_grouped(layer, x, out, M, ids_p, w_p)
                                     : sparse_mlp_grouped_fp8(layer, x, out, M, ids_p, w_p);
            prof_end(kPhMoeGrouped, M);
            if (grouped_ok) return;
            // The Compact arena overlays the per-expert staging/accumulator scratch with projection scratch that
            // is dead only on the grouped path; the load-time capability check makes this unreachable.
            need(!scratch_compact_, "Fail-closed: compact prefill arena cannot fall back to the per-expert MoE path");
        }

        // General path (FP8, tiny slab_cap_slots, or unsupported mixed expert layouts).
        if (M > kLayerStripRows && gen_out == nullptr) {
            // No whole-chunk staging for the per-expert path (an EXL3 layer whose layout the grouped path rejects):
            // row strips, each preparing its own experts.
            const size_t row = (size_t)cfg.hidden * 2;
            for (int s0 = 0; s0 < M; s0 += kLayerStripRows) {
                const int rows = std::min(kLayerStripRows, M - s0);
                sparse_mlp_general(layer, (const uint8_t*)x + (size_t)s0 * row, (uint8_t*)out + (size_t)s0 * row, rows,
                                   ids_p + (size_t)s0 * topk, w_p + (size_t)s0 * topk,
                                   (const int32_t*)route_ids + (size_t)s0 * topk, (const float*)route_w + (size_t)s0 * topk,
                                   (float*)moe_acc + (size_t)s0 * cfg.hidden, (uint8_t*)x4 + (size_t)s0 * row);
            }
            return;
        }
        sparse_mlp_general(layer, x, out, M, ids_p, w_p, (const int32_t*)route_ids, (const float*)route_w,
                           (float*)moe_acc, x4);
    }

    // Per-expert MoE of `M` rows: the touched experts in batches of slab_cap_slots, the rows of each expert through
    // the expert in strips of kLayerStripRows rows (gathered into x1 when they are not the whole chunk), staged
    // row by row in `stage` and accumulated per row with the router weights. ids_p / w_p are the host router
    // tables of these rows, ids_dev / w_dev their device copies; acc [M, H] FP32, shared and out [M, H] BF16.
    void sparse_mlp_general(int layer, const void* x, void* out, int M, const int32_t* ids_p,
                            const float* w_p, const int32_t* ids_dev, const float* w_dev, float* acc, void* shared) {
        need(!scratch_compact_, "Fail-closed: compact prefill arena cannot run the per-expert MoE path");
        (void)w_p;
        const int topk = cfg.experts_per_token;
        const int E = cfg.routed_experts;
        const int H = cfg.hidden;
        const size_t row_bytes = (size_t)H * 2;
        // Outputs go to their token rows: the whole chunk's staging when it exists, else big1 (a strip of rows).
        uint8_t* stage = (uint8_t*)(M > kLayerStripRows ? gen_out : big1);
        rt.memset_zero(acc, (size_t)M * H * 4);
        moe_uniq_.clear();
        moe_uniq_.reserve((size_t)M * topk);
        std::vector<std::vector<int>> rows_by_expert;
        if (M > 1) rows_by_expert.resize((size_t)E);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                const int v = ids_p[(size_t)m * (size_t)topk + (size_t)k];
                if (ep_layer() && !dsv41_ep_owns(v, ep_rank_, ep_size_)) continue;
                moe_uniq_.push_back(v);
                if (M > 1) {
                    auto& rv = rows_by_expert[(size_t)v];
                    if (rv.empty() || rv.back() != m) rv.push_back(m);
                }
            }
        }
        std::sort(moe_uniq_.begin(), moe_uniq_.end());
        moe_uniq_.erase(std::unique(moe_uniq_.begin(), moe_uniq_.end()), moe_uniq_.end());
        if (moe_uniq_.empty()) {
            need(ep_layer(), "router selected no experts");
            // Unowned rank: acc is already zero; join the AllReduce and add the shared expert once.
            ep_allreduce_routed(acc, shared, out, M);
            return;
        }

        const size_t max_batch = (size_t)std::max(1, slab_cap_slots);
        moe_ordered_.clear();
        for (size_t i0 = 0; i0 < moe_uniq_.size(); i0 += max_batch) {
            const size_t i1 = std::min(moe_uniq_.size(), i0 + max_batch);
            moe_ordered_.assign(moe_uniq_.begin() + (ptrdiff_t)i0, moe_uniq_.begin() + (ptrdiff_t)i1);
            ++gpu_dispatch_epoch;
            prepare_expert_batch(layer, moe_ordered_, moe_miss_slots_);
            for (size_t bi = 0; bi < moe_ordered_.size(); ++bi) {
                const int e = moe_ordered_[bi];
                const DevExpert& ep = slab_slots[(size_t)moe_miss_slots_[bi]].dev;
                if (M == 1) {
                    expert_forward(ep, x, stage, 1);
                } else {
                    const auto& rv = rows_by_expert[(size_t)e];
                    const int ke = (int)rv.size();
                    const bool all_rows = ke == M;
                    for (int j0 = 0; j0 < ke; j0 += kLayerStripRows) {
                        const int nr = std::min(kLayerStripRows, ke - j0);
                        if (all_rows) {
                            // Token rows j0 .. j0 + nr are this expert's output rows already in place.
                            expert_forward(ep, (const uint8_t*)x + (size_t)j0 * row_bytes,
                                           stage + (size_t)j0 * row_bytes, nr);
                            continue;
                        }
                        for (int i = 0; i < nr; ++i) {
                            rt.d2d((uint8_t*)x1 + (size_t)i * row_bytes,
                                   (const uint8_t*)x + (size_t)rv[(size_t)j0 + i] * row_bytes, row_bytes);
                        }
                        expert_forward(ep, x1, x3, nr);
                        for (int i = 0; i < nr; ++i) {
                            rt.d2d(stage + (size_t)rv[(size_t)j0 + i] * row_bytes,
                                   (const uint8_t*)x3 + (size_t)i * row_bytes, row_bytes);
                        }
                    }
                }
                rt.launch(k_.moe_acc_expert, (uint32_t)((H + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                          acc, stage, ids_dev, w_dev, e, topk, H);
            }
        }
        if (ep_layer()) {
            ep_allreduce_routed(acc, shared, out, M);
        } else {
            rt.launch(k_.moe_finish_shared, (uint32_t)((M * H + 255) / 256), 1u, 1u,
                      256u, 1u, 1u, acc, shared, out, M * H);
        }
    }

    // The normalized attention input `x` (x2) feeds many projections per layer. Every projection scratch
    // (x1, x3, x4, big1..3, gate_f32) must be a different buffer or a later projection reads corrupted input.
    void need_live_input_unaliased(const void* x, const char* who) const {
        const void* scratch[] = {x1, x3, x4, big1, big2, big3, gate_f32};
        for (const void* p : scratch) need(x != p, std::string(who) + ": live input aliases a scratch buffer");
    }

    // pos_rows: the position rows of this call inside the chunk-wide `positions` buffer (a strip of a wide chunk
    // passes its own rows; the convolution reads the first of them).
    void kda_forward(int layer, const LayerW& lw, const void* x, void* out, int M, int pos,
                     const int32_t* pos_rows = nullptr) {
        need_live_input_unaliased(x, "kda_forward");
        prof_begin(M);
        const int qd = cfg.linear_qkv_dim();
        const int C = 3 * qd;
        const int32_t* prow = pos_rows ? pos_rows : static_cast<const int32_t*>(positions);
        auto& stt = kda_state[(size_t)layer];
        if (rollback_snapshot_this_call_) {
            rt.d2d(stt.state_bak, stt.state, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
            rt.d2d(stt.conv_bak, stt.conv_ring, (size_t)16 * C * 2);
        }
        project("kda.qkv", lw.kda.qkv, x, big1, M);   // raw fused q|k|v [M,C]
        if (rollback_snapshot_this_call_) {
            rt.d2d(stt.raw_bak, big1, (size_t)M * C * 2);
        }
        // positions for this pass were uploaded once in forward_impl (identical across layers).
        // big2 holds the convolved stream (used directly by the recurrence), big3 the raw save rows.
        rt.launch(M <= 16 ? k_.kda_conv_silu_small : k_.kda_conv_silu,
                  (uint32_t)((C + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  big1, stt.conv_ring, lw.kda.conv, big2, big3, prow, C, C);
        rt.launch(M <= 16 ? k_.kda_conv_commit_small : k_.kda_conv_commit,
                  (uint32_t)((C + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                  big3, stt.conv_ring, C, M, pos);
        if (rollback_snapshot_this_call_) rt.d2d(stt.qkv_conv_bak, big2, (size_t)M * C * 2);

        project("kda.f_a", lw.kda.f_a, x, big1, M);     // low-rank forget projection input
        project("kda.f_b", lw.kda.f_b, big1, big3, M);  // a_in [M,qd]
        if (rollback_snapshot_this_call_) rt.d2d(stt.a_in_bak, big3, (size_t)M * (size_t)qd * 2);
        // x1 is dead after the input rmsnorm: it is the [M,H] projection scratch. x is the live normalized input and is never written.
        project("kda.b", lw.kda.b, x, x1, M);
        if (rollback_snapshot_this_call_) rt.d2d(stt.b_in_bak, x1, (size_t)M * (size_t)cfg.linear_num_heads * 2);
        if (kda_prep_enable_ && k_.kda_prep_small && k_.kda_prep &&
            k_.kda_step_prepped_small && k_.kda_step_prepped &&
            kda_qhat && kda_khat && kda_decay && kda_beta) {
            // Tile the pre-pass + recurrence in kKdaStripRows strips so the precomputed FP32
            // q/k/decay/beta scratch stays bounded (48 MiB at 512 rows x 64 heads) whatever the chunk
            // width; the recurrence carries state sequentially across strips.
            const int H = cfg.linear_num_heads;
            for (int r0 = 0; r0 < M; r0 += kKdaStripRows) {
                const int rows = std::min(kKdaStripRows, M - r0);
                const void* qkv_r = (const uint8_t*)big2 + (size_t)r0 * (size_t)C * 2;
                const void* a_r = (const uint8_t*)big3 + (size_t)r0 * (size_t)qd * 2;
                const void* b_r = (const uint8_t*)x1 + (size_t)r0 * (size_t)H * 2;
                void* o_r = (uint8_t*)big1 + (size_t)r0 * (size_t)qd * 2;
                const bool will_chunk = kda_chunk_enable_ && rows >= kKdaChunkRows &&
                                        cfg.linear_lower_bound >= kKdaChunkMinLowerBound &&
                                        k_.kda_chunk_prep && k_.kda_chunk_recur && kda_c_end != nullptr;
                rt.launch(rows <= 16 ? k_.kda_prep_small : k_.kda_prep,
                          (uint32_t)H, (uint32_t)rows, 1u, 16u, 1u, 1u,
                          qkv_r, a_r, b_r, lw.kda.a_log, lw.kda.dt_bias,
                          kda_qhat, kda_khat, kda_decay, kda_beta,
                          rows, H, will_chunk ? 1.0f : cfg.linear_lower_bound);
                // From 64 rows up the strip runs as chunkwise WY recurrence on XMX (64-token chunks, the FP32
                // state carried chunk to chunk) instead of one token-serial launch per token.
                if (will_chunk) {
                    const int n_chunks = (rows + kKdaChunkRows - 1) / kKdaChunkRows;
                    rt.launch(k_.kda_chunk_prep, (uint32_t)n_chunks, (uint32_t)H, 1u, 128u, 1u, 1u,
                              kda_qhat, kda_khat, a_r, lw.kda.a_log, lw.kda.dt_bias, kda_beta, qkv_r,
                              kda_c_end, kda_kp_hi, kda_kp_lo, kda_kc_hi, kda_kc_lo, kda_vv_hi, kda_vv_lo,
                              kda_qe_hi, kda_qe_lo, kda_kd_hi, kda_kd_lo, kda_qk_hi, kda_qk_lo, kda_t_mat,
                              stt.state, kda_s_hi, kda_s_lo, cfg.linear_lower_bound, rows, H, n_chunks);
                    rt.launch(k_.kda_chunk_recur, 4u, (uint32_t)H, 1u, 128u, 1u, 1u,
                              kda_kc_hi, kda_kc_lo, kda_vv_hi, kda_vv_lo, kda_qe_hi, kda_qe_lo, kda_kd_hi, kda_kd_lo,
                              kda_qk_hi, kda_qk_lo, kda_t_mat, kda_c_end, stt.state, kda_s_hi, kda_s_lo, o_r,
                              rows, H, n_chunks);
                    continue;
                }
                const bool few = rows <= 16;
                const ze_kernel_handle_t step_k =
                    kda_nobar_enable_ ? (few ? k_.kda_step_nobar_small : k_.kda_step_nobar)
                                      : (few ? k_.kda_step_prepped_small : k_.kda_step_prepped);
                rt.launch(step_k,
                          (uint32_t)H, 8u, 1u, 256u, 1u, 1u,
                          qkv_r, kda_qhat, kda_khat, kda_decay, kda_beta, stt.state, o_r,
                          rows, H, 1, 1);
            }
        } else {
            rt.launch(M <= 16 ? k_.kda_step_small : k_.kda_step,
                      (uint32_t)cfg.linear_num_heads, 16u, 1u, 128u, 1u, 1u,
                      big2, big3, x1, lw.kda.a_log, lw.kda.dt_bias, stt.state, big1,
                      M, cfg.linear_num_heads, cfg.linear_lower_bound, 1, 1);
        }

        project("kda.g_a", lw.kda.g_a, x, x1, M);
        project("kda.g_b", lw.kda.g_b, x1, big3, M);    // gate [M,qd]
        rt.launch(M <= 16 ? k_.kda_norm_gate_small : k_.kda_norm_gate,
                  (uint32_t)cfg.linear_num_heads, (uint32_t)M, 1u, 16u, 1u, 1u,
                  big1, big3, lw.kda.o_norm, big2, cfg.linear_num_heads, cfg.rms_norm_eps);
        project("kda.o", lw.kda.o, big2, out, M);
        prof_end(kPhKda, M);
    }

    static float bf16_to_float(uint16_t v) {
        uint32_t u = (uint32_t)v << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Device-side compression: stage the pending tail rows plus the whole chunk contiguously, compress all
    // complete groups in one launch straight into ix_keys, and rotate the incomplete remainder back to the
    // staging head. Group counts are pure host arithmetic on positions, so the pipeline never synchronizes.
    void update_indexer_keys_impl(int layer, const LayerW& lw, const void* keys_bf16, const void* gates_f32, int M) {
        auto& stt = sparse_state[(size_t)layer];
        const int D = cfg.index_head_dim;
        const int kp = cfg.index_kpool;
        need(kp == 4, "index compression kernel assumes index_kpool=4");
        need(stt.tail_len + M <= cfg.index_kpool + kLayerStripRows, "indexer key staging overflows: append the keys strip by strip");
        // Append this chunk's rows after the resident tail rows.
        rt.d2d((uint8_t*)stt.stage_k + (size_t)stt.tail_len * D * 2, keys_bf16, (size_t)M * D * 2);
        rt.d2d((uint8_t*)stt.stage_g + (size_t)stt.tail_len * D * 4, gates_f32, (size_t)M * D * 4);
        const int total = stt.tail_len + M;
        const int groups = total / kp;
        if (groups > 0) {
            rt.launch(k_.index_compress4, (uint32_t)((groups * D + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      stt.stage_k, stt.stage_g, lw.sparse.ix_ape,
                      (uint8_t*)stt.ix_keys + (size_t)stt.compressed_rows * D * 2, groups);
            stt.compressed_rows += groups;
        }
        const int rem = total - groups * kp;
        if (rem > 0) {
            // Rotate the incomplete tail to the staging head (ranges never overlap: rem < kp <= consumed headroom).
            const int off = groups * kp;
            if (rem != total) {
                rt.d2d(stt.stage_k, (uint8_t*)stt.stage_k + (size_t)off * D * 2, (size_t)rem * D * 2);
                rt.d2d(stt.stage_g, (uint8_t*)stt.stage_g + (size_t)off * D * 4, (size_t)rem * D * 4);
            }
        }
        stt.tail_len = rem;
    }

    void prepare_indexer_tail_state() {
        // Tails live entirely on device; there is no host state to prepare.
    }

    void sparse_forward(int layer, const LayerW& lw, const void* x, void* out, int M, int pos) {
        need_live_input_unaliased(x, "sparse_forward");
        const int Hh = cfg.attention_heads;
        const int Dlat = cfg.kv_lora_rank;
        auto& stt = sparse_state[(size_t)layer];

        prof_begin(M);
        project("sparse.q_a", lw.sparse.q_a, x, x1, M);
        rmsnorm(x1, lw.sparse.q_norm, x3, M, cfg.q_lora_rank);
        project("sparse.q_b", lw.sparse.q_b, x3, big1, M);       // q_nope [M,H*256]
        project("sparse.ix_wq", lw.sparse.ix_wq, x3, big2, M);     // indexer q [M,32*128]

        project("sparse.kv_a", lw.sparse.kv_a, x, x1, M);
        rmsnorm(x1, lw.sparse.kv_norm, x3, M, Dlat);
        rt.d2d((uint8_t*)stt.kv + (size_t)pos * Dlat * 2, x3, (size_t)M * Dlat * 2);
        prof_end(kPhMlaProj, M);

        // Indexer keys and compression gates are projections of the same normalized attention input.
        prof_begin(M);
        project("sparse.ix_wk", lw.sparse.ix_wk, x, x1, M);
        rt.launch(k_.layernorm, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  x1, lw.sparse.ix_knorm_w, lw.sparse.ix_knorm_b, x4, cfg.index_head_dim, 1e-6f);
        project("sparse.ix_gate", lw.sparse.ix_gate, x, gate_f32, M, true);
        if (rollback_snapshot_this_call_) {
            const size_t D = (size_t)cfg.index_head_dim;
            const size_t tail_rows = (size_t)std::max(1, cfg.index_kpool - 1);
            rt.d2d(stt.ver_k_bak, x4, (size_t)M * D * 2);
            rt.d2d(stt.ver_g_bak, gate_f32, (size_t)M * D * 4);
            rt.d2d(stt.tail_k_bak, stt.stage_k, tail_rows * D * 2);
            rt.d2d(stt.tail_g_bak, stt.stage_g, tail_rows * D * 4);
        }
        update_indexer_keys_impl(layer, lw, x4, gate_f32, M);

        project("sparse.ix_weights", lw.sparse.ix_weights, x, x1, M);
        const int Tc = stt.compressed_rows;
        const int kg = cfg.index_topk / cfg.index_kpool;
        const float wscale = (float)(std::pow((double)cfg.index_head_dim, -0.5) * std::pow((double)cfg.index_heads, -0.5));
        const int causal = pos + 1;
        // score rows use stride Tc, tiled in 64-row strips so ix_score stays compact even at 1M context.
        if (Tc > 0) {
            const int iw = cfg.index_heads * cfg.index_head_dim;
            const bool has_xmx_indexer = k_.ix_q_tiles != nullptr && k_.indexer_score_xmx != nullptr && ix_qt != nullptr;
            const int ix_tile = glm5_adaptive_indexer_rows(M, Tc);
            for (int r0 = 0; r0 < M; r0 += ix_tile) {
                const int rows = std::min(ix_tile, M - r0);
                need((size_t)rows * (size_t)Tc <= ix_score_elems, "indexer score scratch overflow");
                const int c_row = causal + r0;
                if (rows >= 8 && has_xmx_indexer) {
                    const size_t qt_elems = (size_t)((rows + 7) / 8) * 8 * (size_t)iw;
                    rt.launch(k_.ix_q_tiles, (uint32_t)((qt_elems + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                              (const uint8_t*)big2 + (size_t)r0 * (size_t)iw * 2, ix_qt, rows);
                    rt.launch(k_.indexer_score_xmx, (uint32_t)((Tc + 15) / 16), (uint32_t)((rows + 7) / 8), 1u,
                              16u, 1u, 1u, ix_qt, stt.ix_keys,
                              (const uint8_t*)x1 + (size_t)r0 * (size_t)cfg.index_heads * 2,
                              ix_score, Tc, Tc, c_row, cfg.index_kpool, Tc, wscale, rows);
                } else {
                    rt.launch(k_.indexer_score, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1u, 32u, 1u, 1u,
                              (const uint8_t*)big2 + (size_t)r0 * (size_t)iw * 2, stt.ix_keys,
                              (const uint8_t*)x1 + (size_t)r0 * (size_t)cfg.index_heads * 2,
                              ix_score, Tc, Tc, c_row, cfg.index_kpool, Tc, wscale);
                }
                rt.launch(k_.topk_sorted, (uint32_t)rows, 1u, 1u, 256u, 1u, 1u,
                          ix_score, ix_score, (uint8_t*)topk_groups + (size_t)r0 * (size_t)kg * 4,
                          Tc, Tc, kg, kg, 0, 0, Tc, 1, c_row, cfg.index_kpool);
            }
        } else {
            std::vector<int> none((size_t)M * kg, -1);
            rt.h2d(topk_groups, none.data(), none.size() * 4);
            rt.sync();
        }
        rt.launch(k_.index_expand4, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  topk_groups, topk_phys, M, kg, pos);
        prof_end(kPhIndexer, M);

        // MLA algebraic latent attention. qback turns per-head 256-dim q_nope into a 512-dim latent-space
        // query using the k half of kv_b; the sparse kernel then treats latent rows as both K and V exactly.
        // With VNNI-prepacked kv_b, M = 1..16 run in a single launch (dual 8-row accumulators for M = 9..16)
        // cutting verify kv_b reads 2x while preserving bit-exact M-invariance (ndiff = 0).
        const bool use_vnni = lw.sparse.kv_b_vnni && k_.mla_qback_vnni != nullptr && k_.mla_vproj_vnni != nullptr;
        const Glm5MlaXmxDispatchPlan mla_plan = glm5_plan_mla_xmx(
            M, mla_xmx_min_m_, kMaxVerify, mla_xmx_enable_,
            use_vnni || (k_.mla_qback_xmx != nullptr && k_.mla_vproj_xmx != nullptr),
            use_vnni);
        const ze_kernel_handle_t k_qback_xmx = use_vnni ? k_.mla_qback_vnni : k_.mla_qback_xmx;
        const ze_kernel_handle_t k_vproj_xmx = use_vnni ? k_.mla_vproj_vnni : k_.mla_vproj_xmx;
        prof_begin(M);
        if (mla_plan.use_xmx && mla_plan.sliced) {
            for (int si = 0; si < mla_plan.n_slices; ++si) {
                const int m_off = mla_plan.slices[si].m_off;
                const int m_sub = mla_plan.slices[si].m_sub;
                const void* q_sl = static_cast<const uint8_t*>(big1) + (size_t)m_off * (size_t)Hh * 256u * 2u;
                void* o_sl = static_cast<uint8_t*>(big3) + (size_t)m_off * (size_t)Hh * 512u * 2u;
                rt.launch(k_qback_xmx, 4u, (uint32_t)Hh, 1u,
                          128u, 1u, 1u, q_sl, lw.sparse.kv_b, o_sl, m_sub, Hh);
            }
        } else if (mla_plan.use_xmx) {
            rt.launch(k_qback_xmx, (uint32_t)(((M + 31) / 32) * 4), (uint32_t)Hh, 1u,
                      128u, 1u, 1u, big1, lw.sparse.kv_b, big3, M, Hh);
        } else {
            rt.launch(M <= 16 ? k_.mla_qback_small : k_.mla_qback,
                      2u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u,
                      big1, lw.sparse.kv_b, big3, Hh);
        }
        prof_end(kPhQback, M);
        const int nc = kg * cfg.index_kpool + cfg.index_kpool - 1;
        const float scale = 1.0f / std::sqrt((float)cfg.qk_head_dim);
        prof_begin(M);
        if (M <= kMaxVerify && Dlat == 512 && sa_split_k && sa_split_s2 && sa_mid_o && sa_mid_ml) {
            const int nseg = std::max(1, (nc + 127) / 128);
            rt.launch(sa_split_k, (uint32_t)((Hh + 15) / 16), (uint32_t)M, (uint32_t)nseg, 256u, 1u, 1u,
                      big3, stt.kv, stt.kv, topk_phys, topk_phys, sa_mid_o, sa_mid_ml,
                      Hh, opt.max_seq_len, 0, nc, nseg, scale);
            rt.launch(sa_split_s2, (uint32_t)Hh, (uint32_t)M, 1u, 128u, 1u, 1u,
                      sa_mid_o, sa_mid_ml, sink_neg, big1, Hh, nseg);
        } else if (sa32_enable_ && M >= 32 && Hh % 32 == 0) {
            // 32 heads per work-group: every gathered K/V row is read once for 32 heads instead of twice for 16.
            rt.launch(k_.sparse_attn32,
                      (uint32_t)(Hh / 32), (uint32_t)M, 1u,
                      256u, 1u, 1u, big3, stt.kv, stt.kv, sink_neg, topk_phys, topk_phys,
                      big1, Hh, opt.max_seq_len, 0, nc, scale);
        } else {
            rt.launch(k_.sparse_attn,
                      (uint32_t)((Hh + 15) / 16), (uint32_t)M, 1u,
                      256u, 1u, 1u, big3, stt.kv, stt.kv, sink_neg, topk_phys, topk_phys,
                      big1, Hh, opt.max_seq_len, 0, nc, scale);
        }
        prof_end(kPhSparseAttn, M);
        prof_begin(M);
        if (mla_plan.use_xmx && mla_plan.sliced) {
            for (int si = 0; si < mla_plan.n_slices; ++si) {
                const int m_off = mla_plan.slices[si].m_off;
                const int m_sub = mla_plan.slices[si].m_sub;
                const void* lat_sl = static_cast<const uint8_t*>(big1) + (size_t)m_off * (size_t)Hh * 512u * 2u;
                void* o_sl = static_cast<uint8_t*>(big2) + (size_t)m_off * (size_t)Hh * 256u * 2u;
                rt.launch(k_vproj_xmx, 2u, (uint32_t)Hh, 1u,
                          128u, 1u, 1u, lat_sl, lw.sparse.kv_b, o_sl, m_sub, Hh);
            }
        } else if (mla_plan.use_xmx) {
            rt.launch(k_vproj_xmx, (uint32_t)(((M + 31) / 32) * 2), (uint32_t)Hh, 1u,
                      128u, 1u, 1u, big1, lw.sparse.kv_b, big2, M, Hh);
        } else {
            rt.launch(M <= 16 ? k_.mla_vproj_small : k_.mla_vproj,
                      16u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u,
                      big1, lw.sparse.kv_b, big2, Hh);
        }
        project("sparse.o", lw.sparse.o, big2, out, M);
        prof_end(kPhVproj, M);
    }

    void layer_forward(int layer, const LayerW& lw, int M, int pos) {
        if (M > kLayerStripRows) {
            layer_forward_strips(layer, lw, M, pos);
            return;
        }
        prof_begin(M);
        hc_mix(lw.attn_hc, x_hc, M);
        hc_collapse(x1, M);
        rmsnorm(x1, lw.input_norm, x2, M, cfg.hidden);
        prof_end(kPhHcNorm, M);
        if (cfg.is_linear_attention(layer)) kda_forward(layer, lw, x2, x3, M, pos);
        else sparse_forward(layer, lw, x2, x3, M, pos);
        prof_begin(M);
        hc_expand(x3, x_hc, x_hc, M);

        hc_mix(lw.ffn_hc, x_hc, M);
        hc_collapse(x1, M);
        rmsnorm(x1, lw.post_norm, x2, M, cfg.hidden);
        prof_end(kPhHcNorm, M);
        if (cfg.is_sparse_mlp(layer)) {
            sparse_mlp(layer, lw, x2, x3, M);
        } else {
            prof_begin(M);
            dense_mlp(lw, x2, x3, M);
            prof_end(kPhDense, M);
        }
        prof_begin(M);
        hc_expand(x3, x_hc, x_hc, M);
        prof_end(kPhHcNorm, M);
    }

    // Wide chunk: every step of the layer runs on strips of kLayerStripRows rows, so all projection scratch stays
    // strip-sized (see scratch_sizes); only the residual stream, the MoE input / output and the per-token mHC
    // tables span the chunk. Attention works strip by strip and joins the residual rows in place (the expand kernel
    // reads a row's four streams before it writes them). The MLP normalizes every strip into the chunk-wide MoE
    // input first and runs the experts of the whole chunk once; each strip then joins with its own mHC tables,
    // which is what the table row offset (s0) of the mix calls is for.
    void layer_forward_strips(int layer, const LayerW& lw, int M, int pos) {
        const int H = cfg.hidden;
        const size_t row_hc = (size_t)kHc * (size_t)H * 2, row_h = (size_t)H * 2;
        auto for_each_strip = [&](auto&& fn) {
            for (int s0 = 0; s0 < M; s0 += kLayerStripRows) fn(s0, std::min(kLayerStripRows, M - s0));
        };
        const bool presplit = hc_xmx_enable_ && k_.hc_fn_split && hc_fn_hi && hc_fn_lo;
        if (presplit) hc_presplit(lw.attn_hc);
        for_each_strip([&](int s0, int rows) {
            uint8_t* res = (uint8_t*)x_hc + (size_t)s0 * row_hc;
            prof_begin(M);
            hc_mix(lw.attn_hc, res, rows, s0, presplit);
            hc_collapse(x1, rows, s0, res);
            rmsnorm(x1, lw.input_norm, x2, rows, H);
            prof_end(kPhHcNorm, M);
            // x2 rows [0, rows) hold the normalized attention input, x3 the attention output of the strip.
            if (cfg.is_linear_attention(layer)) {
                kda_forward(layer, lw, x2, x3, rows, pos + s0,
                            static_cast<const int32_t*>(positions) + (size_t)s0);
            } else {
                sparse_forward(layer, lw, x2, x3, rows, pos + s0);
            }
            prof_begin(M);
            hc_expand(x3, res, res, rows, s0);
            prof_end(kPhHcNorm, M);
        });
        if (presplit) hc_presplit(lw.ffn_hc);
        for_each_strip([&](int s0, int rows) {
            uint8_t* res = (uint8_t*)x_hc + (size_t)s0 * row_hc;
            prof_begin(M);
            hc_mix(lw.ffn_hc, res, rows, s0, presplit);
            hc_collapse(x1, rows, s0, res);
            rmsnorm(x1, lw.post_norm, (uint8_t*)x2 + (size_t)s0 * row_h, rows, H);
            prof_end(kPhHcNorm, M);
        });
        if (cfg.is_sparse_mlp(layer)) {
            // x2 is the chunk-wide MoE input, x4 its output (routed + shared experts).
            sparse_mlp(layer, lw, x2, x4, M);
            for_each_strip([&](int s0, int rows) {
                prof_begin(M);
                hc_expand((uint8_t*)x4 + (size_t)s0 * row_h, (uint8_t*)x_hc + (size_t)s0 * row_hc,
                          (uint8_t*)x_hc + (size_t)s0 * row_hc, rows, s0);
                prof_end(kPhHcNorm, M);
            });
        } else {
            for_each_strip([&](int s0, int rows) {
                uint8_t* res = (uint8_t*)x_hc + (size_t)s0 * row_hc;
                prof_begin(M);
                dense_mlp(lw, (const uint8_t*)x2 + (size_t)s0 * row_h, x3, rows);
                prof_end(kPhDense, M);
                prof_begin(M);
                hc_expand(x3, res, res, rows, s0);
                prof_end(kPhHcNorm, M);
            });
        }
    }

    bool has_gpu_topk64() const {
        return le == cfg.layers && (ep_size_ <= 1 || ep_rank_ == 0) &&
               k_.topk64_s1 != nullptr && k_.topk64_s2 != nullptr &&
               logits_dev != nullptr && topk64_part_val_ != nullptr && topk64_part_idx_ != nullptr &&
               topk64_part_cmax_ != nullptr && topk64_part_mass_ != nullptr && topk64_part_nan_ != nullptr &&
               topk64_dev_ != nullptr && topk64_host_ != nullptr;
    }

    void read_top64_and_mass_batch_impl(int rows, float temperature, GpuTop64Mass* out) {
        need(has_gpu_topk64(), "glm5_next GPU top-64 kernels or buffers are not available on this stage");
        need(rows >= 1 && rows <= kMaxVerify && rows <= last_logits_rows_,
             "glm5_next read_top64_and_mass_batch rows out of range");
        need(out != nullptr, "glm5_next read_top64_and_mass_batch null output");
        constexpr int n_chunks = Glm5Top64Packed::kChunks;
        rt.launch(k_.topk64_s1, (uint32_t)n_chunks, (uint32_t)rows, 1u, 256u, 1u, 1u,
                  logits_dev, topk64_part_val_, topk64_part_idx_, topk64_part_cmax_,
                  topk64_part_mass_, topk64_part_nan_, cfg.vocab, n_chunks, temperature);
        rt.launch(k_.topk64_s2, 1u, (uint32_t)rows, 1u, 256u, 1u, 1u,
                  topk64_part_val_, topk64_part_idx_, topk64_part_cmax_,
                  topk64_part_mass_, topk64_part_nan_, topk64_dev_, n_chunks, temperature);
        rt.d2h(topk64_host_, topk64_dev_, (size_t)rows * sizeof(Glm5Top64Packed));
        rt.sync();
        const auto* packed = static_cast<const Glm5Top64Packed*>(topk64_host_);
        for (int r = 0; r < rows; ++r) glm5_unpack_top64_mass(packed[r], out[r]);
    }

    void read_last_logits_row_impl(int row, std::vector<float>& out) {
        need(le == cfg.layers && (ep_size_ <= 1 || ep_rank_ == 0),
             "glm5_next read_last_logits_row must run on the head stage");
        need(row >= 0 && row < last_logits_rows_, "glm5_next read_last_logits_row row out of range");
        need(logits_dev != nullptr && logits_host != nullptr, "glm5_next logits scratch unavailable");
        auto* host = static_cast<float*>(logits_host);
        const uint8_t* src = static_cast<const uint8_t*>(logits_dev) + (size_t)row * (size_t)cfg.vocab * 4u;
        rt.d2h(host, src, (size_t)cfg.vocab * 4u);
        rt.sync();
        out.assign(host, host + cfg.vocab);
    }

    int finish_logits(int M, std::vector<float>* logits, bool all_logits, std::vector<int>* out_argmax_rows = nullptr,
                      bool skip_readback = false) {
        if (!all_logits) {
            // Prefill/decode only needs the final row's logits — skip running lm_head on the other M-1 rows!
            const uint8_t* x_hc_last = static_cast<const uint8_t*>(x_hc) + (size_t)(M - 1) * kHc * (size_t)cfg.hidden * 2;
            // x3 (last layer's attention/MLP output) is dead once the layer loop finished: use it instead of x1,
            // which the Compact arena overlays with the mid-layer projection scratch.
            rt.launch(k_.hc_mean_small, (uint32_t)((cfg.hidden + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      x_hc_last, x3, cfg.hidden, kHc);
            rmsnorm(x3, final_norm, x2, 1, cfg.hidden);
            project("lm_head", lm_head, x2, logits_dev, 1, true);
            last_logits_rows_ = 1;
            if (skip_readback && logits == nullptr && out_argmax_rows == nullptr && !prof_on(M) && !rt.ts_enabled_) return 0;
            if (logits == nullptr && k_.argmax_rows != nullptr && mtp_argmax_dev_ != nullptr &&
                mtp_argmax_host_ != nullptr) {
                rt.launch(k_.argmax_rows, 1u, 1u, 1u, 256u, 1u, 1u, logits_dev, mtp_argmax_dev_, cfg.vocab);
                rt.d2h(mtp_argmax_host_, mtp_argmax_dev_, sizeof(int32_t));
                rt.sync();
                const int best = *static_cast<const int32_t*>(mtp_argmax_host_);
                if (out_argmax_rows) out_argmax_rows->assign(1, best);
                return best;
            }
            auto* host = static_cast<float*>(logits_host);
            rt.d2h(host, logits_dev, (size_t)cfg.vocab * 4);
            rt.sync();
            if (logits) logits->assign(host, host + cfg.vocab);
            int best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg.vocab; ++i) {
                if (host[i] > bv) { bv = host[i]; best = i; }
            }
            if (out_argmax_rows) out_argmax_rows->assign(1, best);
            return best;
        }
        need(M <= kMaxVerify, "all_logits requires M <= kMaxVerify");
        rt.launch(k_.hc_mean, (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  x_hc, x3, cfg.hidden, kHc);
        rmsnorm(x3, final_norm, x2, M, cfg.hidden);
        project("lm_head", lm_head, x2, logits_dev, M, true);
        last_logits_rows_ = M;
        if (skip_readback && logits == nullptr && out_argmax_rows == nullptr && !prof_on(M) && !rt.ts_enabled_) return 0;
        if (logits == nullptr && k_.argmax_rows != nullptr && mtp_argmax_dev_ != nullptr &&
            mtp_argmax_host_ != nullptr) {
            rt.launch(k_.argmax_rows, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, logits_dev, mtp_argmax_dev_, cfg.vocab);
            rt.d2h(mtp_argmax_host_, mtp_argmax_dev_, (size_t)M * sizeof(int32_t));
            rt.sync();
            const auto* am = static_cast<const int32_t*>(mtp_argmax_host_);
            if (out_argmax_rows) {
                out_argmax_rows->resize((size_t)M);
                for (int r = 0; r < M; ++r) (*out_argmax_rows)[(size_t)r] = am[r];
            }
            return am[M - 1];
        }
        const size_t n_logits = (size_t)M * (size_t)cfg.vocab;
        need(n_logits <= logits_host_elems, "logits host scratch overflow");
        auto* host = static_cast<float*>(logits_host);
        rt.d2h(host, logits_dev, n_logits * 4);
        rt.sync();
        if (logits) logits->assign(host, host + n_logits);
        if (out_argmax_rows) {
            out_argmax_rows->resize((size_t)M);
            for (int r = 0; r < M; ++r) {
                const float* row_p = host + (size_t)r * (size_t)cfg.vocab;
                int best = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < cfg.vocab; ++i) {
                    if (row_p[i] > bv) { bv = row_p[i]; best = i; }
                }
                (*out_argmax_rows)[(size_t)r] = best;
            }
            return out_argmax_rows->back();
        }
        const float* last = host + ((size_t)M - 1) * (size_t)cfg.vocab;
        int best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < cfg.vocab; ++i) {
            if (last[i] > bv) { bv = last[i]; best = i; }
        }
        return best;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Layer-45 NextN draft block
    // ------------------------------------------------------------------------------------------------------------
    static int mtp_env_int(const char* name, int dflt, int lo, int hi) {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return dflt;
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || x < lo || x > hi) {
            throw std::runtime_error(std::string("Fail-closed: ") + name + " must be an integer in " +
                                     std::to_string(lo) + ".." + std::to_string(hi) + " (got '" + v + "')");
        }
        return (int)x;
    }
    static double mtp_env_gb(const char* name, double dflt) {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return dflt;
        char* end = nullptr;
        const double x = std::strtod(v, &end);
        if (end == v || *end != '\0' || !(x >= 0.0) || x > 4096.0) {
            throw std::runtime_error(std::string("Fail-closed: ") + name + " must be a number of GiB in 0..4096 (got '" + v + "')");
        }
        return x;
    }

    // Slot image of one routed expert of the block: weights, aux (FP8 scale_inv | EXL3 suh) and, for EXL3, svh, in the
    // layout mdev_exp_ points into. EXL3 trellises are packed to the decode super-tile layout on the CPU here.
    void mtp_build_expert_image(int e, uint8_t* dst, int pack_threads) const {
        const SafetensorsStore& ms = *mst_;
        const std::string ep = "model.language_model.layers." + std::to_string(cfg.layers) + ".mlp.experts." +
                               std::to_string(e) + ".";
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        const MtpExpertFmt& f = mfmt_;
        auto put = [&](const std::string& base, int N, int K, uint64_t off_w, uint64_t off_aux, uint64_t off_svh,
                       uint64_t max_w, uint64_t max_aux) {
            if (f.exl3) {
                const TensorView& tt = ms.get(base + ".trellis");
                const TensorView& tu = ms.get(base + ".suh");
                const TensorView& tv = ms.get(base + ".svh");
                need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
                     "bad draft-block expert trellis " + base);
                const int bits2 = (int)tt.shape[2] / 8;
                need(exl3_valid_bits2(bits2), "unsupported draft-block expert bits2 at " + base);
                const uint64_t words_bytes = exl3_supertile_words(K, N, bits2) * 4ULL;
                need(words_bytes <= max_w && tu.nbytes <= max_aux && tv.nbytes == (size_t)N * 2,
                     "draft-block expert exceeds its slot: " + base);
                std::vector<uint32_t> pack;
                exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tt.data), K, N, bits2, pack, std::max(1, pack_threads));
                need(pack.size() * 4 == words_bytes, "draft-block expert pack size mismatch: " + base);
                std::memcpy(dst + off_w, pack.data(), pack.size() * 4);
                std::memcpy(dst + off_aux, tu.data, tu.nbytes);
                std::memcpy(dst + off_svh, tv.data, tv.nbytes);
            } else {
                const TensorView& tw = ms.get(base + ".weight");
                const TensorView& ts = ms.get(base + ".weight_scale_inv");
                need(tw.dtype == "F8_E4M3" && ts.dtype == "F32", "draft-block experts need e4m3 + scale_inv: " + base);
                need(tw.nbytes <= max_w && ts.nbytes <= max_aux, "draft-block expert exceeds its slot: " + base);
                std::memcpy(dst + off_w, tw.data, tw.nbytes);
                std::memcpy(dst + off_aux, ts.data, ts.nbytes);
            }
        };
        put(ep + "gate_proj", I, H, f.off_g_w, f.off_g_aux, f.off_g_svh, f.max_gu_w, f.max_gu_aux);
        put(ep + "up_proj", I, H, f.off_u_w, f.off_u_aux, f.off_u_svh, f.max_gu_w, f.max_gu_aux);
        put(ep + "down_proj", H, I, f.off_d_w, f.off_d_aux, f.off_d_svh, f.max_d_w, f.max_d_aux);
    }

    void mtp_init_experts(const std::string& lp) {
        const SafetensorsStore& ms = *mst_;
        const int H = cfg.hidden, I = cfg.moe_intermediate, E = cfg.routed_experts;
        MtpExpertFmt& f = mfmt_;
        f = MtpExpertFmt{};
        f.exl3 = mtp_exl3_;
        mmeta_.assign((size_t)E, MtpExpertMeta{});
        for (int e = 0; e < E; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            MtpExpertMeta& m = mmeta_[(size_t)e];
            if (f.exl3) {
                auto scan = [&](const std::string& p, int N, int K, uint64_t& mw, int& bits2) {
                    const TensorView& tt = ms.get(p + ".trellis");
                    need(tt.shape.size() == 3 && tt.shape[2] % 8 == 0, "bad draft-block expert trellis " + p);
                    bits2 = (int)tt.shape[2] / 8;
                    need(exl3_valid_bits2(bits2), "unsupported draft-block expert bits2 at " + p);
                    mw = std::max<uint64_t>(mw, exl3_supertile_words(K, N, bits2) * 4ULL);
                };
                scan(ep + "gate_proj", I, H, f.max_gu_w, m.g_bits2);
                scan(ep + "up_proj", I, H, f.max_gu_w, m.u_bits2);
                scan(ep + "down_proj", H, I, f.max_d_w, m.d_bits2);
                f.max_gu_aux = std::max<uint64_t>(f.max_gu_aux, (uint64_t)H * 2ULL);
                f.max_d_aux = std::max<uint64_t>(f.max_d_aux, (uint64_t)I * 2ULL);
            } else {
                const TensorView& gw = ms.get(ep + "gate_proj.weight");
                const TensorView& gs = ms.get(ep + "gate_proj.weight_scale_inv");
                const TensorView& dw = ms.get(ep + "down_proj.weight");
                const TensorView& ds = ms.get(ep + "down_proj.weight_scale_inv");
                f.max_gu_w = std::max<uint64_t>(f.max_gu_w, gw.nbytes);
                f.max_gu_aux = std::max<uint64_t>(f.max_gu_aux, gs.nbytes);
                f.max_d_w = std::max<uint64_t>(f.max_d_w, dw.nbytes);
                f.max_d_aux = std::max<uint64_t>(f.max_d_aux, ds.nbytes);
            }
        }
        uint64_t off = 0;
        const uint64_t gu_svh = f.exl3 ? align256((uint64_t)I * 2ULL) : 0;
        const uint64_t d_svh = f.exl3 ? align256((uint64_t)H * 2ULL) : 0;
        f.off_g_w = off;   off += align256(f.max_gu_w);
        f.off_g_aux = off; off += align256(f.max_gu_aux);
        f.off_g_svh = off; off += gu_svh;
        f.off_u_w = off;   off += align256(f.max_gu_w);
        f.off_u_aux = off; off += align256(f.max_gu_aux);
        f.off_u_svh = off; off += gu_svh;
        f.off_d_w = off;   off += align256(f.max_d_w);
        f.off_d_aux = off; off += align256(f.max_d_aux);
        f.off_d_svh = off; off += d_svh;
        f.stride = align256(off);

        // VRAM LRU cache. When an EXL3 draft block fits 100% resident in <= 3 GiB (e.g. 2.12 GiB at 2.5 bpw)
        // and the caller kept the default 1536 MiB budget without an explicit env override, auto-expand so all
        // routed experts sit in VRAM with zero PCIe misses.
        const char* env_vram = std::getenv("XE_GLM5_MTP_VRAM_MB");
        const bool explicit_vram = (env_vram && env_vram[0] != '\0') || opt.mtp_vram_mb != 1536;
        uint64_t vram_mb = (uint64_t)mtp_env_int("XE_GLM5_MTP_VRAM_MB", opt.mtp_vram_mb, 64, 65536);
        if (f.exl3 && !explicit_vram) {
            const uint64_t full_mb = ((uint64_t)E * f.stride + (1ULL << 20) - 1ULL) >> 20;
            if (full_mb <= 3072ULL && full_mb > vram_mb) vram_mb = full_mb;
        }
        int slots = (int)std::min<uint64_t>((uint64_t)E, (vram_mb << 20) / f.stride);
        slots = std::max(slots, std::min(E, std::max(cfg.experts_per_token, 1)));
        mdev_slots_ = slots;
        mdev_bytes_ = (uint64_t)slots * f.stride;
        mdev_ = rt.alloc_device((size_t)mdev_bytes_, 4096);
        mdev_exp_.assign((size_t)slots, DevExpert{});
        mdev_slot_expert_.assign((size_t)slots, -1);
        mdev_expert_slot_.assign((size_t)E, -1);
        mdev_tick_.assign((size_t)slots, 0);
        for (int sl = 0; sl < slots; ++sl) {
            uint8_t* sb = static_cast<uint8_t*>(mdev_) + (uint64_t)sl * f.stride;
            DevExpert& de = mdev_exp_[(size_t)sl];
            if (f.exl3) {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::EXL3;
                de.g.N = I; de.g.K = H; de.g.pack = sb + f.off_g_w; de.g.suh = sb + f.off_g_aux; de.g.svh = sb + f.off_g_svh;
                de.u.N = I; de.u.K = H; de.u.pack = sb + f.off_u_w; de.u.suh = sb + f.off_u_aux; de.u.svh = sb + f.off_u_svh;
                de.d.N = H; de.d.K = I; de.d.pack = sb + f.off_d_w; de.d.suh = sb + f.off_d_aux; de.d.svh = sb + f.off_d_svh;
            } else {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::FP8;
                de.g.N = I; de.g.K = H; de.g.w = sb + f.off_g_w; de.g.scales = sb + f.off_g_aux;
                de.u.N = I; de.u.K = H; de.u.w = sb + f.off_u_w; de.u.scales = sb + f.off_u_aux;
                de.d.N = H; de.d.K = I; de.d.w = sb + f.off_d_w; de.d.scales = sb + f.off_d_aux;
            }
        }

        // When all E experts fit resident in VRAM, preload them straight into mdev_ and skip the permanent
        // pinned host copies (saves up to 6.75 GiB of pinned RAM on FP8 sidecars and avoids TTM OOM).
        mcold_stage_ = static_cast<uint8_t*>(rt.alloc_host((size_t)f.stride, 4096));
        if (slots == E) {
            mhost_n_ = 0;
            const int batch = std::max(1, std::min(8, E));
            uint8_t* tmp = static_cast<uint8_t*>(rt.alloc_host((size_t)batch * (size_t)f.stride, 4096));
            ColdReadPool pool((size_t)std::max(1, std::min(8, opt.io_threads * 2)));
            for (int e0 = 0; e0 < E; e0 += batch) {
                const int n = std::min(batch, E - e0);
                pool.run((size_t)n, [&](size_t i) {
                    mtp_build_expert_image(e0 + (int)i, tmp + (uint64_t)i * f.stride, 1);
                });
                rt.h2d(static_cast<uint8_t*>(mdev_) + (uint64_t)e0 * f.stride, tmp, (size_t)((uint64_t)n * f.stride));
                rt.sync();
                for (int i = 0; i < n; ++i) {
                    const int e = e0 + i;
                    DevExpert& de = mdev_exp_[(size_t)e];
                    de.g.bits2 = mmeta_[(size_t)e].g_bits2;
                    de.u.bits2 = mmeta_[(size_t)e].u_bits2;
                    de.d.bits2 = mmeta_[(size_t)e].d_bits2;
                    mdev_slot_expert_[(size_t)e] = e;
                    mdev_expert_slot_[(size_t)e] = e;
                    mdev_tick_[(size_t)e] = ++mdev_clock_;
                }
            }
            rt.free_host(tmp);
            if (mst_ != &st) mst_->drop_pages();
        } else {
            // Pinned host images: every expert unless XE_GLM5_MTP_HOST_GB (or the option) caps them; the rest are
            // read from the checkpoint on demand through one staging buffer.
            const double host_gb = mtp_env_gb("XE_GLM5_MTP_HOST_GB",
                                              opt.mtp_host_bytes ? (double)opt.mtp_host_bytes / (double)GiB : 0.0);
            const uint64_t host_cap = host_gb > 0.0 ? (uint64_t)(host_gb * (double)GiB) : (uint64_t)E * f.stride;
            mhost_n_ = (int)std::min<uint64_t>((uint64_t)E, host_cap / f.stride);
            mhost_chunk_experts_ = (int)std::max<uint64_t>(1, (1ULL << 31) / f.stride);
            for (int done = 0; done < mhost_n_; done += mhost_chunk_experts_) {
                const int n = std::min(mhost_chunk_experts_, mhost_n_ - done);
                mhost_chunks_.push_back(static_cast<uint8_t*>(rt.alloc_host((size_t)n * (size_t)f.stride, 4096)));
            }
            if (mhost_n_ > 0) {
                ColdReadPool pool((size_t)std::max(1, std::min(8, opt.io_threads * 2)));
                pool.run((size_t)mhost_n_, [&](size_t e) {
                    mtp_build_expert_image((int)e, mtp_host_ptr((int)e), 1);
                });
                if (mst_ != &st) mst_->drop_pages();  // the sidecar is only a staging source once the images are pinned
            }
        }
        std::fprintf(stderr,
                     "[glm5_next] layer-%d draft block: %s experts, %d/%d VRAM slots (%.2f GiB, %.1f MiB/slot) | "
                     "host images %d/%d (%.2f GiB)\n",
                     cfg.layers, f.exl3 ? "EXL3" : "FP8", slots, E, (double)mdev_bytes_ / (double)GiB,
                     (double)f.stride / (1024.0 * 1024.0), mhost_n_, E, (double)mhost_n_ * (double)f.stride / (double)GiB);
    }

    uint8_t* mtp_host_ptr(int e) const {
        return mhost_chunks_[(size_t)(e / mhost_chunk_experts_)] + (uint64_t)(e % mhost_chunk_experts_) * mfmt_.stride;
    }

    void load_mtp(SafetensorsStore::H2DStream& stream) {
        if (le != cfg.layers || opt.mtp_disable) return;
        if (ep_size_ > 1 && ep_rank_ != 0) return;   // --ep 2: the layer-N draft block runs on rank 0 only
        const bool bundled = cfg.has_mtp();
        const bool sidecar = !opt.mtp_weights_dir.empty();
        if (!bundled && !sidecar) return;
        need(!(bundled && sidecar), "an --mtp-weights sidecar cannot be combined with a checkpoint that keeps layer " +
                                        std::to_string(cfg.layers));
        if (sidecar) {
            mtp_st_.open_dir(opt.mtp_weights_dir);
            mst_ = &mtp_st_;
        } else {
            mst_ = &st;
        }
        const SafetensorsStore& ms = *mst_;
        const int H = cfg.hidden;
        const std::string lp = "model.language_model.layers." + std::to_string(cfg.layers) + ".";
        mtp_exl3_ = ms.has(lp + "mlp.experts.0.gate_proj.trellis");
        const bool mtp_attn_exl3 = ms.has(lp + "self_attn.q_a_proj.trellis");
        const bool mtp_shared_exl3 = ms.has(lp + "mlp.shared_experts.gate_proj.trellis");
        int mtp_ctx = opt.mtp_context;
        if (const char* ctx_v = std::getenv("XE_GLM5_MTP_CTX"); ctx_v && ctx_v[0] != '\0') {
            mtp_ctx = glm5_mtp_parse_context(ctx_v, mtp_ctx);
        } else {
            mtp_ctx = mtp_env_int("XE_GLM5_MTP_CONTEXT", opt.mtp_context, 1, kGlm5MtpMaxContext);
        }
        mtp_seq_ = Glm5MtpSeq(mtp_ctx, kMtpRows);
        mtp_eh_ = load_bf16_linear(rt, ms, lp + "eh_proj", H, 2 * H, &stream);
        mtp_enorm_ = upload_bf16_tensor(rt, ms.get(lp + "enorm.weight"));
        mtp_hnorm_ = upload_bf16_tensor(rt, ms.get(lp + "hnorm.weight"));
        mtp_head_norm_ = upload_bf16_tensor(rt, ms.get(lp + "shared_head.norm.weight"));
        mtp_lw_.input_norm = upload_bf16_tensor(rt, ms.get(lp + "input_layernorm.weight"));
        mtp_lw_.post_norm = upload_bf16_tensor(rt, ms.get(lp + "post_attention_layernorm.weight"));
        load_sparse_from(ms, mtp_attn_exl3, mtp_lw_, lp, stream);
        // Shared experts + router; the routed experts are cached separately (mtp_init_experts).
        load_mlp_from(ms, mtp_shared_exl3, mtp_lw_, lp, /*sparse=*/true, stream);
        mtp_init_experts(lp);

        // Per-block state: MLA latent rows, compressed indexer keys and their staging tail (same shapes as a backbone
        // sparse layer). Rows are addressed by the block's own local position.
        auto& s = sparse_state[(size_t)cfg.layers];
        s.kv = rt.alloc_device((size_t)opt.max_seq_len * cfg.kv_lora_rank * 2, 64);
        s.ix_keys = rt.alloc_device(((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2, 64);
        s.stage_k = rt.alloc_device((size_t)(cfg.index_kpool + kMaxPrefill) * cfg.index_head_dim * 2, 64);
        s.stage_g = rt.alloc_device((size_t)(cfg.index_kpool + kMaxPrefill) * cfg.index_head_dim * 4, 64);
        rt.memset_zero(s.kv, (size_t)opt.max_seq_len * cfg.kv_lora_rank * 2);
        rt.memset_zero(s.ix_keys, ((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2);
        const size_t tail_rows = (size_t)std::max(1, cfg.index_kpool - 1);
        mtp_tail_k_bak_ = rt.alloc_device(tail_rows * (size_t)cfg.index_head_dim * 2, 64);
        mtp_tail_g_bak_ = rt.alloc_device(tail_rows * (size_t)cfg.index_head_dim * 4, 64);

        const size_t R = (size_t)mtp_seq_.ring_rows();
        mtp_ring_ = rt.alloc_device(R * (size_t)H * 2, 64);
        mtp_hin_ = rt.alloc_device((size_t)kMtpRows * H * 2, 64);
        mtp_emb_dev_ = rt.alloc_device((size_t)kMtpRows * H * 2, 64);
        mtp_cat_ = rt.alloc_device((size_t)kMtpRows * 2 * H * 2, 64);
        mtp_x_ = rt.alloc_device((size_t)kMtpRows * H * 2, 64);
        mtp_x2_ = rt.alloc_device((size_t)kMtpRows * H * 2, 64);
        mtp_hout_ = rt.alloc_device((size_t)kMtpRows * H * 2, 64);
        mtp_hlast_ = rt.alloc_device((size_t)H * 2, 64);
        mtp_hprev_ = rt.alloc_device((size_t)H * 2, 64);
        mtp_cap_tmp_ = rt.alloc_device(R * (size_t)H * 2, 64);
        mtp_emb_host_ = rt.alloc_host((size_t)kMtpRows * H * 2, 64);
        rt.sync();
        mtp_on_ = true;
    }

    void free_mtp() {
        for (uint8_t* c : mhost_chunks_) {
            if (c) rt.free_host(c);
        }
        mhost_chunks_.clear();
        if (mcold_stage_) { rt.free_host(mcold_stage_); mcold_stage_ = nullptr; }
        if (mtp_emb_host_) { rt.free_host(mtp_emb_host_); mtp_emb_host_ = nullptr; }
        if (mdev_) { rt.free_device(mdev_, (size_t)mdev_bytes_); mdev_ = nullptr; }
    }

    void mtp_reset_indexer_state() {
        auto& s = sparse_state[(size_t)cfg.layers];
        s.compressed_rows = 0;
        s.tail_len = 0;
    }

    // Residency of one wave of routed experts (<= mdev_slots_ distinct): VRAM hit, pinned host image, or a staged
    // checkpoint read. All uploads are queued in order with the compute on the same list.
    void mtp_ensure_experts(const std::vector<int>& batch, std::vector<int>& slots_out) {
        need((int)batch.size() <= mdev_slots_, "draft-block expert wave exceeds the VRAM cache");
        slots_out.assign(batch.size(), -1);
        std::vector<char> pinned((size_t)mdev_slots_, 0);
        for (size_t i = 0; i < batch.size(); ++i) {
            const int s = mdev_expert_slot_[(size_t)batch[i]];
            if (s >= 0) {
                slots_out[i] = s;
                pinned[(size_t)s] = 1;
                mdev_tick_[(size_t)s] = ++mdev_clock_;
                ++mtp_stat_hits_;
            }
        }
        int host_uploads = 0;
        for (size_t i = 0; i < batch.size(); ++i) {
            if (slots_out[i] < 0 && batch[i] < mhost_n_) ++host_uploads;
        }
        const bool host_bcs = host_uploads > 0 && use_bcs && rt.has_copy_engine();
        if (host_bcs && mtp_host_ev_armed_) {
            rt.sync();
            reset_bcs_events_after_sync();
        }
        ze_event_handle_t host_ev = host_bcs ? rt.copy_event(kEvMtpHost) : nullptr;
        int host_remaining = host_uploads;
        for (size_t i = 0; i < batch.size(); ++i) {
            if (slots_out[i] >= 0) continue;
            int victim = -1;
            uint64_t best = UINT64_MAX;
            for (int s = 0; s < mdev_slots_; ++s) {
                if (pinned[(size_t)s]) continue;
                if (mdev_slot_expert_[(size_t)s] < 0) { victim = s; break; }
                if (mdev_tick_[(size_t)s] < best) { best = mdev_tick_[(size_t)s]; victim = s; }
            }
            need(victim >= 0, "draft-block expert cache has no free slot");
            const int old = mdev_slot_expert_[(size_t)victim];
            if (old >= 0) mdev_expert_slot_[(size_t)old] = -1;
            const int e = batch[i];
            uint8_t* dst = static_cast<uint8_t*>(mdev_) + (uint64_t)victim * mfmt_.stride;
            if (e < mhost_n_) {
                if (host_bcs) {
                    const bool last = (--host_remaining == 0);
                    rt.h2d_bcs(dst, mtp_host_ptr(e), (size_t)mfmt_.stride, last ? host_ev : nullptr);
                } else {
                    rt.h2d(dst, mtp_host_ptr(e), (size_t)mfmt_.stride);
                }
                ++mtp_stat_host_;
            } else {
                rt.sync();  // the staging buffer is reused
                mtp_build_expert_image(e, mcold_stage_, std::max(1, opt.io_threads));
                rt.h2d(dst, mcold_stage_, (size_t)mfmt_.stride);
                rt.sync();
                ++mtp_stat_cold_;
            }
            DevExpert& de = mdev_exp_[(size_t)victim];
            de.g.bits2 = mmeta_[(size_t)e].g_bits2;
            de.u.bits2 = mmeta_[(size_t)e].u_bits2;
            de.d.bits2 = mmeta_[(size_t)e].d_bits2;
            mdev_slot_expert_[(size_t)victim] = e;
            mdev_expert_slot_[(size_t)e] = victim;
            mdev_tick_[(size_t)victim] = ++mdev_clock_;
            pinned[(size_t)victim] = 1;
            slots_out[i] = victim;
        }
        if (host_bcs) {
            rt.ccs_wait(host_ev);
            mtp_host_ev_armed_ = true;
        }
    }

    // Grouped 5-launch EXL3 routed MoE for the layer-45 draft block: when all E experts are resident in
    // mdev_ (slots == E) and the batch is EXL3 with M <= 16, run the batched slab kernels over the
    // preloaded mdev_ slab instead of downloading router weights and looping 24+ expert_forward launches.
    bool mtp_try_grouped_exl3(const int32_t* ids_p, const float* w_p, const void* x, void* out, int M) {
        if (!mtp_exl3_ || !exl3) return false;
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        const int E = cfg.routed_experts;
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        if (M < 1 || M > 16 || mdev_slots_ != E) return false;
        if (P > batched_p_cap_ || !moe_a_g || !moe_a_u || !moe_gp || !moe_up || !moe_a_d ||
            !moe_yp || !moe_tok || !moe_pw || !moe_ord || !moe_pslot || !moe_grp) {
            return false;
        }
        if (!exk.moe_rot_slab || !k_.moe_swiglu_rot_slab || !k_.moe_combine) return false;
        int first_e = -1;
        int bg = 0, bu = 0, bd = 0;
        struct PairEnt { int e; int p; };
        std::vector<PairEnt> order;
        order.reserve((size_t)P);
        for (int p = 0; p < P; ++p) {
            const int e = ids_p[p];
            if (e < 0 || e >= E) return false;
            if (mdev_expert_slot_[(size_t)e] < 0) return false;
            const MtpExpertMeta& mm = mmeta_[(size_t)e];
            if (first_e < 0) {
                first_e = e;
                bg = mm.g_bits2; bu = mm.u_bits2; bd = mm.d_bits2;
            } else if (mm.g_bits2 != bg || mm.u_bits2 != bu || mm.d_bits2 != bd) {
                return false;  // mixed bitrates: keep the per-expert fallback
            }
            order.push_back({e, p});
        }
        if (first_e < 0) return false;
        const int ig = exl3_bits2_index(bg), iu = exl3_bits2_index(bu), id = exl3_bits2_index(bd);
        if (ig < 0 || iu < 0 || id < 0 || !exk.moe_dec_slab[(size_t)ig] ||
            !exk.moe_dec_slab[(size_t)iu] || !exk.moe_dec_slab[(size_t)id]) {
            return false;
        }
        std::sort(order.begin(), order.end(), [](const PairEnt& a, const PairEnt& b) {
            if (a.e != b.e) return a.e < b.e;
            return a.p < b.p;
        });
        int ng = 0;
        int prev_e = -1;
        int group_start = 0;
        for (int p = 0; p < P; ++p) {
            const int e = order[(size_t)p].e;
            const int orig = order[(size_t)p].p;
            h_moe_tok[p] = orig / topk;
            h_moe_pw[p] = w_p[orig];
            h_moe_ord[orig] = p;
            h_moe_slot[p] = mdev_expert_slot_[(size_t)e];
            if (e != prev_e) {
                if (prev_e >= 0) {
                    const int slot = mdev_expert_slot_[(size_t)prev_e];
                    ++mtp_stat_hits_;
                    for (int sub = group_start; sub < p; sub += 16) {
                        h_moe_grp[(size_t)ng * 3 + 0] = slot;
                        h_moe_grp[(size_t)ng * 3 + 1] = sub;
                        h_moe_grp[(size_t)ng * 3 + 2] = std::min(16, p - sub);
                        ++ng;
                    }
                }
                prev_e = e;
                group_start = p;
            }
        }
        if (prev_e >= 0) {
            const int slot = mdev_expert_slot_[(size_t)prev_e];
            ++mtp_stat_hits_;
            for (int sub = group_start; sub < P; sub += 16) {
                h_moe_grp[(size_t)ng * 3 + 0] = slot;
                h_moe_grp[(size_t)ng * 3 + 1] = sub;
                h_moe_grp[(size_t)ng * 3 + 2] = std::min(16, P - sub);
                ++ng;
            }
        }
        rt.h2d(moe_tok, h_moe_tok, (size_t)P * 4);
        rt.h2d(moe_pw, h_moe_pw, (size_t)P * 4);
        rt.h2d(moe_ord, h_moe_ord, (size_t)P * 4);
        rt.h2d(moe_pslot, h_moe_slot, (size_t)P * 4);
        rt.h2d(moe_grp, h_moe_grp, (size_t)ng * 3 * 4);
        const uint64_t sb = mfmt_.stride;
        uint8_t* base = static_cast<uint8_t*>(mdev_);
        rt.launch(exk.moe_rot_slab, (uint32_t)(H / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                  x, (uint8_t*)moe_tok, moe_pslot, base, moe_a_g, moe_a_u,
                  sb, mfmt_.off_g_aux, mfmt_.off_u_aux, P, H);
        if (bg == bu) {
            rt.launch(exk.moe_dec_slab[(size_t)ig], (uint32_t)((I + 127) / 128), (uint32_t)ng, 2u, 512u, 1u, 1u,
                      moe_a_g, moe_a_u, base, moe_grp, moe_gp, moe_up,
                      sb, mfmt_.off_g_w, mfmt_.off_g_svh, mfmt_.off_u_w, mfmt_.off_u_svh, I, H, 1);
        } else {
            rt.launch(exk.moe_dec_slab[(size_t)ig], (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_g, moe_a_g, base, moe_grp, moe_gp, moe_gp,
                      sb, mfmt_.off_g_w, mfmt_.off_g_svh, mfmt_.off_g_w, mfmt_.off_g_svh, I, H, 1);
            rt.launch(exk.moe_dec_slab[(size_t)iu], (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_u, moe_a_u, base, moe_grp, moe_up, moe_up,
                      sb, mfmt_.off_u_w, mfmt_.off_u_svh, mfmt_.off_u_w, mfmt_.off_u_svh, I, H, 1);
        }
        rt.launch(k_.moe_swiglu_rot_slab, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                  moe_gp, moe_up, moe_pw, moe_pslot, base, moe_a_d,
                  sb, mfmt_.off_d_aux, P, I, cfg.swiglu_limit, 1);
        rt.launch(exk.moe_dec_slab[(size_t)id], (uint32_t)((H + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                  moe_a_d, moe_a_d, base, moe_grp, moe_yp, moe_yp,
                  sb, mfmt_.off_d_w, mfmt_.off_d_svh, mfmt_.off_d_w, mfmt_.off_d_svh, H, I, 1);
        rt.launch(k_.moe_combine, (uint32_t)(cfg.hidden / 16), (uint32_t)M, 1u, 16u, 1u, 1u,
                  moe_yp, moe_ord, x4, out, cfg.hidden, topk);
        return true;
    }

    // The block's MoE: sigmoid router, shared expert and the routed experts, one expert at a time over the rows that
    // selected it (same accumulation order as the backbone's general path).
    void mtp_sparse_mlp(const LayerW& lw, const void* x, void* out, int M) {
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        const int E = cfg.routed_experts;
        const int H = cfg.hidden;
        launch_router(x, route_logits, M, lw);
        auto* ids_p = static_cast<int32_t*>(route_ids_h);
        auto* w_p = static_cast<float*>(route_w_h);
        rt.d2h(ids_p, route_ids, (size_t)P * 4);
        rt.d2h(w_p, route_w, (size_t)P * 4);
        shared_mlp(lw, x, x4, M);
        rt.sync();
        reset_bcs_events_after_sync();
        for (int p = 0; p < P; ++p) need(ids_p[p] >= 0 && ids_p[p] < E, "draft-block router id outside expert range");
        if (mtp_try_grouped_exl3(ids_p, w_p, x, out, M)) return;
        (void)w_p;
        rt.memset_zero(moe_acc, (size_t)M * H * 4);
        std::vector<std::vector<int>> rows_by_expert((size_t)E);
        std::vector<int> uniq;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                const int v = ids_p[(size_t)m * (size_t)topk + (size_t)k];
                auto& rv = rows_by_expert[(size_t)v];
                if (rv.empty()) uniq.push_back(v);
                if (rv.empty() || rv.back() != m) rv.push_back(m);
            }
        }
        std::sort(uniq.begin(), uniq.end());
        const size_t row_bytes = (size_t)H * 2;
        std::vector<int> wave, wave_slots;
        for (size_t i0 = 0; i0 < uniq.size(); i0 += (size_t)mdev_slots_) {
            const size_t i1 = std::min(uniq.size(), i0 + (size_t)mdev_slots_);
            wave.assign(uniq.begin() + (ptrdiff_t)i0, uniq.begin() + (ptrdiff_t)i1);
            mtp_ensure_experts(wave, wave_slots);
            for (size_t bi = 0; bi < wave.size(); ++bi) {
                const int e = wave[bi];
                const DevExpert& ep = mdev_exp_[(size_t)wave_slots[bi]];
                const auto& rv = rows_by_expert[(size_t)e];
                const int ke = (int)rv.size();
                if (ke == M) {
                    expert_forward(ep, x, big1, M);
                } else if (ke == 1) {
                    const size_t off = (size_t)rv[0] * row_bytes;
                    expert_forward(ep, (const uint8_t*)x + off, x3, 1);
                    rt.d2d((uint8_t*)big1 + off, x3, row_bytes);
                } else {
                    for (int j = 0; j < ke; ++j) {
                        rt.d2d((uint8_t*)x1 + (size_t)j * row_bytes, (const uint8_t*)x + (size_t)rv[(size_t)j] * row_bytes,
                               row_bytes);
                    }
                    expert_forward(ep, x1, x3, ke);
                    for (int j = 0; j < ke; ++j) {
                        rt.d2d((uint8_t*)big1 + (size_t)rv[(size_t)j] * row_bytes, (const uint8_t*)x3 + (size_t)j * row_bytes,
                               row_bytes);
                    }
                }
                rt.launch(k_.moe_acc_expert, (uint32_t)((H + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                          moe_acc, big1, route_ids, route_w, e, topk, H);
            }
        }
        rt.launch(k_.moe_finish_shared, (uint32_t)((M * H + 255) / 256), 1u, 1u, 256u, 1u, 1u, moe_acc, x4, out, M * H);
    }

    void mtp_rmsnorm_strided(const void* x, const void* w, void* y, int rows, int N, int x_stride, int y_stride) {
        rt.launch(rows <= 16 ? k_.rmsnorm_small : k_.rmsnorm, (uint32_t)rows, 1u, 1u, 128u, 1u, 1u,
                  x, w, y, N, x_stride, y_stride, cfg.rms_norm_eps);
    }

    // out = a + b (BF16, FP32 sum, one rounding): the residual add of the plain-residual draft block.
    void mtp_residual_add(const void* a, const void* b, void* out, int M) {
        const int n = M * cfg.hidden;
        rt.launch(k_.bf16_to_f32, (uint32_t)((n + 255) / 256), 1u, 1u, 256u, 1u, 1u, a, moe_acc, n);
        rt.launch(k_.moe_finish_shared, (uint32_t)((n + 255) / 256), 1u, 1u, 256u, 1u, 1u, moe_acc, b, out, n);
    }

    // One draft-block call over M rows. tokens[i] = t_{p+1}, h_dev row i = backbone (or drafted) hidden state at p,
    // local_pos = the block's own position of row 0. The block output (pre shared_head norm) lands in mtp_hout_.
    void mtp_run_rows(const int32_t* tokens, const void* h_dev, int M, int local_pos) {
        const int H = cfg.hidden;
        need(mtp_on_ && M >= 1 && M <= kMtpRows, "draft-block rows outside 1.." + std::to_string(kMtpRows));
        need(local_pos >= 0 && local_pos + M <= opt.max_seq_len, "draft-block position outside max_seq");
        const TensorView& emb = st.get("model.language_model.embed_tokens.weight");
        auto* eh = static_cast<uint8_t*>(mtp_emb_host_);
        for (int i = 0; i < M; ++i) {
            need(tokens[i] >= 0 && tokens[i] < cfg.vocab, "draft-block token id outside the vocabulary");
            std::memcpy(eh + (size_t)i * (size_t)H * 2, emb.data + (size_t)tokens[i] * (size_t)H * 2, (size_t)H * 2);
        }
        rt.h2d(mtp_emb_dev_, eh, (size_t)M * H * 2);
        mtp_rmsnorm_strided(mtp_emb_dev_, mtp_enorm_, mtp_cat_, M, H, H, 2 * H);
        mtp_rmsnorm_strided(h_dev, mtp_hnorm_, (uint8_t*)mtp_cat_ + (size_t)H * 2, M, H, H, 2 * H);
        launch_linear(mtp_eh_, mtp_cat_, mtp_x_, M);
        rmsnorm(mtp_x_, mtp_lw_.input_norm, x2, M, H);
        rollback_snapshot_this_call_ = false;
        sparse_forward(cfg.layers, mtp_lw_, x2, x3, M, local_pos);
        mtp_residual_add(mtp_x_, x3, mtp_x2_, M);
        rmsnorm(mtp_x2_, mtp_lw_.post_norm, x2, M, H);
        mtp_sparse_mlp(mtp_lw_, x2, x3, M);
        mtp_residual_add(mtp_x2_, x3, mtp_hout_, M);
    }

    // Greedy token of the block output row `h_row` (device [H] BF16): shared_head norm, then the backbone's lm_head.
    int mtp_argmax(const void* h_row) {
        const int H = cfg.hidden;
        mtp_rmsnorm_strided(h_row, mtp_head_norm_, x2, 1, H, H, H);
        project("lm_head", lm_head, x2, logits_dev, 1, true);
        if (k_.argmax_rows != nullptr && mtp_argmax_dev_ != nullptr && mtp_argmax_host_ != nullptr) {
            rt.launch(k_.argmax_rows, 1u, 1u, 1u, 256u, 1u, 1u, logits_dev, mtp_argmax_dev_, cfg.vocab);
            rt.d2h(mtp_argmax_host_, mtp_argmax_dev_, sizeof(int32_t));
            rt.sync();
            return *static_cast<const int32_t*>(mtp_argmax_host_);
        }
        auto* host = static_cast<float*>(logits_host);
        rt.d2h(host, logits_dev, (size_t)cfg.vocab * 4);
        rt.sync();
        int best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < cfg.vocab; ++i) {
            if (host[i] > bv) { bv = host[i]; best = i; }
        }
        return best;
    }

    void mtp_begin(int n_prompt) {
        if (!mtp_on_) return;
        mtp_seq_.begin(n_prompt);
        mtp_capture_ = true;
        mtp_cache_pos_ = -1;
        mtp_reset_indexer_state();
    }

    // Copy the collapsed (mHC-mean) hidden state of the newest rows into the ring. Runs after the last layer
    // of a forward on the final stage; the rows are exactly the ones lm_head reads. With XE_GLM5_MTP_NORM=1|3
    // the target hidden state is final_norm(hc_mean(x_hc)), matching upstream GLM5Next MTP.
    void mtp_capture(int M, int start_pos) {
        if (!mtp_on_ || !mtp_capture_ || !mtp_seq_.active()) return;
        Glm5MtpSeq::Seg seg[2];
        const int n = mtp_seq_.plan_capture(start_pos, M, seg);
        const int H = cfg.hidden;
        for (int i = 0; i < n; ++i) {
            const uint8_t* src = (const uint8_t*)x_hc + (size_t)seg[i].row * kHc * (size_t)H * 2;
            uint8_t* dst = (uint8_t*)mtp_ring_ + (size_t)seg[i].slot * (size_t)H * 2;
            if (mtp_norm_target_) {
                rt.launch(k_.hc_mean, (uint32_t)((H + 255) / 256), (uint32_t)seg[i].n, 1u, 256u, 1u, 1u,
                          src, mtp_cap_tmp_, H, kHc);
                mtp_rmsnorm_strided(mtp_cap_tmp_, final_norm, dst, seg[i].n, H, H, H);
            } else {
                rt.launch(k_.hc_mean, (uint32_t)((H + 255) / 256), (uint32_t)seg[i].n, 1u, 256u, 1u, 1u,
                          src, dst, H, kHc);
            }
        }
    }

    int mtp_sample_row(const void* h_row, const Glm5NextModel::MtpSampleFn& sample_fn,
                       std::vector<int>& q_ids, std::vector<float>& q_probs, float& tok_prob_out) {
        const int H = cfg.hidden;
        mtp_rmsnorm_strided(h_row, mtp_head_norm_, x2, 1, H, H, H);
        project("lm_head", lm_head, x2, logits_dev, 1, true);
        last_logits_rows_ = 1;
        auto* host = static_cast<float*>(logits_host);
        rt.d2h(host, logits_dev, (size_t)cfg.vocab * 4);
        rt.sync();
        const int tok = sample_fn(host, cfg.vocab, q_ids, q_probs);
        tok_prob_out = 0.0f;
        for (size_t i = 0; i < q_ids.size() && i < q_probs.size(); ++i) {
            if (q_ids[i] == tok) { tok_prob_out = q_probs[i]; break; }
        }
        return tok;
    }

    int mtp_sample_row_topk(const void* h_row, Sampler& sampler, const SamplingParams& sp,
                            std::vector<int>& q_ids, std::vector<float>& q_probs, float& tok_prob_out) {
        const int H = cfg.hidden;
        mtp_rmsnorm_strided(h_row, mtp_head_norm_, x2, 1, H, H, H);
        project("lm_head", lm_head, x2, logits_dev, 1, true);
        last_logits_rows_ = 1;
        int tok = 0;
        bool sampled_fast = false;
        static const bool no_nucleus_top64 = env_flag_on("XE_GLM5_NO_NUCLEUS_TOPK64");
        if (has_gpu_topk64() && glm5_can_use_gpu_topk64(sp)) {
            GpuTop64Mass g{};
            read_top64_and_mass_batch_impl(1, sp.temperature, &g);
            if (glm5_top64_exact_support(g, cfg.vocab, sp)) {
                tok = sampler.sample_topk_with_probs(g.val, g.idx, std::min(cfg.vocab, GpuTop64Mass::K),
                                                     sp, q_ids, q_probs);
                sampled_fast = true;
            } else if (!no_nucleus_top64 && Sampler::nucleus_from_topk_ok(sp) &&
                       sampler.sample_nucleus_with_probs(g, cfg.vocab, nullptr, 0, sp, q_ids, q_probs, tok)) {
                sampled_fast = true;
            }
        }
        if (!sampled_fast) {
            auto* host = static_cast<float*>(logits_host);
            rt.d2h(host, logits_dev, (size_t)cfg.vocab * 4);
            rt.sync();
            tok = sampler.sample_with_probs(host, cfg.vocab, sp, q_ids, q_probs);
        }
        tok_prob_out = 0.0f;
        for (size_t i = 0; i < q_ids.size() && i < q_probs.size(); ++i) {
            if (q_ids[i] == tok) { tok_prob_out = q_probs[i]; break; }
        }
        return tok;
    }

    int mtp_propose_impl(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out,
                         const Glm5NextModel::MtpSampleFn* sample_fn = nullptr,
                         std::vector<std::vector<int>>* out_q_ids = nullptr,
                         std::vector<std::vector<float>>* out_q_probs = nullptr,
                         Sampler* topk_sampler = nullptr,
                         const SamplingParams* topk_sp = nullptr) {
        need(mtp_on_, "draft block not loaded");
        // A draft proposal is a tiny decode-shaped forward: never run it inside a wide prefill arena (the wide
        // arena overlays decode-only buffers and may hold a slab loan).
        if (scratch_rows_ > kSmallRows || scratch_has_grouped_ || loan_slots_ > 0) end_prefill_loan();
        struct ArgCacheGuard {
            L0Runtime& r;
            bool saved;
            bool active;
            ~ArgCacheGuard() { if (active) r.arg_cache_enabled_ = saved; }
        };
        const bool rebind_mtp = (arg_rebind_mask_ & 4u) != 0u;
        if (rebind_mtp) arg_rebind_mask_ &= ~4u;
        ArgCacheGuard mtp_arg_guard{rt, rt.arg_cache_enabled_, rebind_mtp};
        if (rebind_mtp) rt.arg_cache_enabled_ = false;
        need(mtp_seq_.active(), "draft-block proposal needs prefill with capture_mtp=true on this sequence");
        need(pos >= 1 && (int)hist.size() == pos + 1, "draft-block history must hold pos + 1 tokens");
        k = std::min(std::clamp(k, 1, kGlm5MtpMaxK), opt.max_seq_len - pos - 1);
        if (k < 1) return 0;
        const bool use_topk_sample = topk_sampler != nullptr && topk_sp != nullptr &&
                                     out_q_ids != nullptr && out_q_probs != nullptr;
        const bool sampled = use_topk_sample || (sample_fn != nullptr && *sample_fn &&
                                                 out_q_ids != nullptr && out_q_probs != nullptr);
        auto sample_one_row = [&](const void* h_row, std::vector<int>& q_ids, std::vector<float>& q_probs, float& conf_out) {
            if (use_topk_sample) return mtp_sample_row_topk(h_row, *topk_sampler, *topk_sp, q_ids, q_probs, conf_out);
            return mtp_sample_row(h_row, *sample_fn, q_ids, q_probs, conf_out);
        };
        const auto t0 = std::chrono::steady_clock::now();
        const int H = cfg.hidden;
        ++mtp_stat_props_;
        const Glm5MtpSeq::Plan plan = mtp_seq_.plan_catchup(pos);
        if (plan.restart) {
            mtp_reset_indexer_state();
            mtp_cache_pos_ = -1;
            ++mtp_stat_restarts_;
        }
        int d1 = -1;
        float conf = 1.0f;
        std::vector<int> qi;
        std::vector<float> qp;
        if (plan.cached) {
            need(mtp_cache_pos_ == pos, "draft-block cached proposal is stale");
            if (sampled) {
                d1 = sample_one_row(mtp_hlast_, qi, qp, conf);
            } else {
                d1 = mtp_cache_d1_;
            }
            ++mtp_stat_cached_;
        } else {
            for (size_t bi = 0; bi < plan.batches.size(); ++bi) {
                const Glm5MtpSeq::Batch& b = plan.batches[bi];
                for (int si = 0; si < b.n_src; ++si) {
                    const Glm5MtpSeq::Seg& g = b.src[si];
                    rt.d2d((uint8_t*)mtp_hin_ + (size_t)g.row * (size_t)H * 2,
                           (const uint8_t*)mtp_ring_ + (size_t)g.slot * (size_t)H * 2, (size_t)g.n * (size_t)H * 2);
                }
                mtp_run_rows(hist.data() + b.first_pos + 1, mtp_hin_, b.rows, b.local_pos);
                mtp_stat_rows_ += (uint64_t)b.rows;
            }
            // The last catch-up row is the committed position pos - 1: its output predicts the token after hist[pos].
            const uint8_t* last = (const uint8_t*)mtp_hout_ + (size_t)(plan.batches.back().rows - 1) * (size_t)H * 2;
            rt.d2d(mtp_hlast_, last, (size_t)H * 2);
            if (sampled) {
                d1 = sample_one_row(mtp_hlast_, qi, qp, conf);
            } else {
                d1 = mtp_argmax(mtp_hlast_);
                mtp_cache_d1_ = d1;
            }
            mtp_seq_.commit(plan);
            mtp_cache_pos_ = pos;
        }
        out.push_back(d1);
        if (sampled) {
            out_q_ids->push_back(std::move(qi));
            out_q_probs->push_back(std::move(qp));
        }
        int produced = 1;
        const bool keep_drafting = !sampled || mtp_conf_min_ <= 0.0f || conf >= mtp_conf_min_;
        if (k > 1 && keep_drafting) {
            // Speculative steps write rows past the committed ones from drafted hidden states and advance the indexer's
            // compression state; snapshot that state and restore it, so the next catch-up starts from the committed rows.
            auto& s = sparse_state[(size_t)cfg.layers];
            const int snap_tail = s.tail_len, snap_comp = s.compressed_rows;
            const size_t tail_rows = (size_t)std::max(1, cfg.index_kpool - 1);
            const size_t D = (size_t)cfg.index_head_dim;
            rt.d2d(mtp_tail_k_bak_, s.stage_k, tail_rows * D * 2);
            rt.d2d(mtp_tail_g_bak_, s.stage_g, tail_rows * D * 4);
            const void* h_prev = mtp_hlast_;
            if (mtp_norm_recurrent_) {
                mtp_rmsnorm_strided(mtp_hlast_, mtp_head_norm_, mtp_hprev_, 1, H, H, H);
                h_prev = mtp_hprev_;
            }
            int32_t tok = d1;
            const int local0 = pos - plan.base;
            for (int step = 2; step <= k; ++step) {
                mtp_run_rows(&tok, h_prev, 1, local0 + step - 2);
                ++mtp_stat_steps_;
                if (sampled) {
                    qi.clear();
                    qp.clear();
                    tok = sample_one_row(mtp_hout_, qi, qp, conf);
                    out_q_ids->push_back(std::move(qi));
                    out_q_probs->push_back(std::move(qp));
                } else {
                    tok = mtp_argmax(mtp_hout_);
                }
                out.push_back(tok);
                ++produced;
                if (sampled && mtp_conf_min_ > 0.0f && conf < mtp_conf_min_) break;
                if (mtp_norm_recurrent_ && step < k) {
                    mtp_rmsnorm_strided(mtp_hout_, mtp_head_norm_, mtp_hprev_, 1, H, H, H);
                    h_prev = mtp_hprev_;
                } else {
                    h_prev = mtp_hout_;
                }
            }
            // In-order CCS queue ensures these restores finish before the next forward/propose touches the indexer.
            rt.d2d(s.stage_k, mtp_tail_k_bak_, tail_rows * D * 2);
            rt.d2d(s.stage_g, mtp_tail_g_bak_, tail_rows * D * 4);
            s.tail_len = snap_tail;
            s.compressed_rows = snap_comp;
        }
        mtp_stat_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return produced;
    }

    std::string mtp_stats_string() const {
        if (!mtp_on_) return "";
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "proposals=%llu cached=%llu catchup_rows=%llu spec_steps=%llu restarts=%llu "
                      "expert_vram_hits=%llu host_uploads=%llu cold_reads=%llu mean_ms=%.2f",
                      (unsigned long long)mtp_stat_props_, (unsigned long long)mtp_stat_cached_,
                      (unsigned long long)mtp_stat_rows_, (unsigned long long)mtp_stat_steps_,
                      (unsigned long long)mtp_stat_restarts_, (unsigned long long)mtp_stat_hits_,
                      (unsigned long long)mtp_stat_host_, (unsigned long long)mtp_stat_cold_,
                      mtp_stat_props_ ? mtp_stat_ms_ / (double)mtp_stat_props_ : 0.0);
        return buf;
    }

    int forward_impl(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                     std::vector<float>* logits, bool all_logits, bool skip_logits,
                     const std::function<bool()>* abort_fn = nullptr,
                     std::vector<int>* out_argmax_rows = nullptr,
                     bool skip_readback = false) {
        const int M = (int)tokens.size();
        need(M >= 1 && M <= kMaxPrefill, "glm5_next forward rows must be 1.." + std::to_string(kMaxPrefill));
        need(start_pos >= 0 && start_pos + M <= opt.max_seq_len, "forward outside max_seq");
        const size_t hidden_elems = (size_t)M * kHc * (size_t)cfg.hidden;
        // A hand-off that arrived over P2P is taken before anything can resize the arena.
        const bool rebuild = (M <= kSmallRows && (scratch_rows_ > kSmallRows || scratch_has_grouped_ || loan_slots_ > 0)) ||
                             !(scratch_rows_ >= M && (!((M > kSmallRows) && grouped_prefill_ok_) || scratch_has_grouped_));
        const bool x_on_device = link_take(M, io, rebuild);
        // Direct P2P input: normal completion queues the consumer-free signal on the device list at the end of this
        // call (after every layer and the hand-off read x_hc). If anything throws, host-signal after a sync so the
        // producing stage's host thread never waits forever.
        struct DirectFree {
            Impl* self;
            bool armed;
            ~DirectFree() {
                if (!armed || self == nullptr || !self->direct_input_this_call_) return;
                try {
                    self->rt.sync();
                    zeEventHostSignal(self->link_free_ev_);
                } catch (...) {
                }
                self->direct_input_this_call_ = false;
            }
        } direct_free{this, direct_input_this_call_};
        auto release_direct = [&]() {
            if (!direct_input_this_call_) return;
            rt.ccs_barrier_signal(link_free_ev_);
            direct_input_this_call_ = false;
            direct_free.armed = false;
        };
        if (M <= kSmallRows && (scratch_rows_ > kSmallRows || scratch_has_grouped_ || loan_slots_ > 0)) {
            end_prefill_loan();
        }
        ensure_scratch_for(M);
        struct ArgCacheGuard {
            L0Runtime& r;
            bool saved;
            bool active;
            ~ArgCacheGuard() { if (active) r.arg_cache_enabled_ = saved; }
        };
        const uint32_t m_bit = (M == 1) ? 1u : ((M <= kSmallRows) ? 2u : 0u);
        const bool force_rebind = (M > kSmallRows) || ((arg_rebind_mask_ & m_bit) != 0u);
        if (m_bit != 0u && (arg_rebind_mask_ & m_bit) != 0u) arg_rebind_mask_ &= ~m_bit;
        ArgCacheGuard fwd_arg_guard{rt, rt.arg_cache_enabled_, force_rebind};
        if (force_rebind) rt.arg_cache_enabled_ = false;
        rollback_snapshot_this_call_ = rollback_enabled_ && start_pos > 0 && M >= 2 && M <= kMaxVerify;
        if (rollback_snapshot_this_call_) {
            snap_start_ = start_pos;
            snap_M_ = M;
            snap_valid_ = false;
        }
        if (lb == 0) {
            if (embed_host_) {
                const size_t row_b = (size_t)cfg.hidden * 2u;
                const bool pipe_embed = (h_embed_stage_[1] != nullptr && embed_ev_[0] != nullptr && embed_ev_[1] != nullptr);
                for (int r0 = 0; r0 < M; r0 += kEmbedHostStrip) {
                    const int nr = std::min(kEmbedHostStrip, M - r0);
                    const int lane = pipe_embed ? (embed_lane_++ & 1) : 0;
                    if (pipe_embed && embed_ev_armed_[lane]) {
                        rt.event_host_sync(embed_ev_[lane]);
                        rt.event_host_reset(embed_ev_[lane]);
                        embed_ev_armed_[lane] = false;
                    }
                    auto* eh = static_cast<uint8_t*>(h_embed_stage_[lane]);
                    for (int i = 0; i < nr; ++i) {
                        const int tok = tokens[(size_t)(r0 + i)];
                        need(tok >= 0 && tok < cfg.vocab, "token id outside vocabulary");
                        std::memcpy(eh + (size_t)i * row_b, embed_tv_->data + (size_t)tok * row_b, row_b);
                    }
                    rt.h2d(d_embed_stage_, eh, (size_t)nr * row_b);
                    if (pipe_embed) {
                        rt.ccs_barrier_signal(embed_ev_[lane]);
                        embed_ev_armed_[lane] = true;
                    }
                    uint8_t* dst_hc = static_cast<uint8_t*>(x_hc) + (size_t)r0 * kHc * row_b;
                    rt.launch(k_.embed_expand, (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)nr, 1u, 256u, 1u, 1u,
                              d_embed_seq_ids_, d_embed_stage_, dst_hc, cfg.hidden);
                    if (!pipe_embed && r0 + nr < M) rt.sync();
                }
            } else {
                auto* ih = static_cast<int32_t*>(ids_host);
                std::memcpy(ih, tokens.data(), tokens.size() * 4);
                rt.h2d(ids, ih, tokens.size() * 4);
                rt.launch(k_.embed_expand, (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                          ids, embed, x_hc, cfg.hidden);
            }
        } else if (!x_on_device) {
            if (io && io->h_pinned && io->h_pinned_elems >= hidden_elems) {
                rt.h2d(x_hc, io->h_pinned, hidden_elems * 2);
            } else {
                need(io && io->h.size() == hidden_elems, "pipeline stage input has wrong hidden size");
                rt.h2d(x_hc, io->h.data(), io->h.size() * 2);
                rt.sync();
            }
        }
        auto* ph = static_cast<int32_t*>(pos_host_pinned);
        for (int i = 0; i < M; ++i) ph[i] = start_pos + i;
        rt.h2d(positions, ph, (size_t)M * 4);
        if (prof_on(M)) prof_rows_ += (uint64_t)M;
        const bool profile = rt.ts_mbu_decode(M);
        std::chrono::steady_clock::time_point start;
        if (profile) {
            rt.ts_begin();
            start = std::chrono::steady_clock::now();
        }
        auto finish_profile = [&] {
            if (!profile) return;
            rt.sync();
            rt.ts_dump("glm5 M=1", std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        };
        for (int l = lb; l < le; ++l) {
            if (abort_fn && *abort_fn && ep_size_ <= 1 && M > 64 && (*abort_fn)()) {
                rt.sync();
                release_direct();
                rollback_snapshot_this_call_ = false;
                snap_valid_ = false;
                return -2;
            }
            if (profile) ts_layer_ = l;
            layer_forward(l, layers[(size_t)l], M, start_pos);
        }
        if (profile) ts_layer_ = -1;
        if (le != cfg.layers) {
            finish_profile();
            prof_begin(M);
            link_push(M, io);
            prof_end(kPhHandoff, M);
            release_direct();
            if (rollback_snapshot_this_call_) {
                snap_valid_ = true;
                rollback_snapshot_this_call_ = false;
            }
            return -1;
        }
        mtp_capture(M, start_pos);
        // An intermediate prompt chunk needs neither logits nor its argmax: skip the LM head and its sync. Under --ep 2
        // only rank 0 owns lm_head and produces tokens; rank 1 runs the layer stack and join the AllReduces.
        const int tok = (skip_logits || (ep_size_ > 1 && ep_rank_ != 0)) ? -1 : finish_logits(M, logits, all_logits, out_argmax_rows, skip_readback);
        finish_profile();
        release_direct();
        if (rollback_snapshot_this_call_) {
            snap_valid_ = true;
            rollback_snapshot_this_call_ = false;
        }
        return tok;
    }

    void rollback_impl(int keep_pos) {
        if (!rollback_enabled_) {
            throw std::runtime_error("Fail-closed glm5_next: rollback needs the verify snapshots (Glm5NextOptions::rollback, or XE_GLM5_SOLOSPEC=1)");
        }
        if (!snap_valid_) {
            throw std::runtime_error("Fail-closed glm5_next: rollback without a verify snapshot");
        }
        if (keep_pos < snap_start_ || keep_pos > snap_start_ + snap_M_) {
            throw std::runtime_error("Fail-closed glm5_next: rollback keep_pos outside the verified span");
        }
        const int r = keep_pos - snap_start_;
        snap_valid_ = false;
        if (r == snap_M_) return;
        const int qd = cfg.linear_qkv_dim();
        const int C = 3 * qd;
        const int kp = cfg.index_kpool;
        const int D = cfg.index_head_dim;
        const int old_tail = snap_start_ % kp;
        const int old_start = snap_start_ - old_tail;
        const int new_tail = keep_pos % kp;
        const int new_comp = keep_pos / kp;
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                rt.d2d(s.state, s.state_bak, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
                rt.d2d(s.conv_ring, s.conv_bak, (size_t)16 * C * 2);
                const int j0 = std::max(0, r - 3);
                for (int j = j0; j < r; ++j) {
                    const int pos = snap_start_ + j;
                    rt.d2d((uint8_t*)s.conv_ring + (size_t)(pos & 15) * C * 2,
                           (const uint8_t*)s.raw_bak + (size_t)j * C * 2, (size_t)C * 2);
                }
                if (r > 0) {
                    rt.launch(k_.kda_step_small,
                              (uint32_t)cfg.linear_num_heads, 16u, 1u, 128u, 1u, 1u,
                              s.qkv_conv_bak, s.a_in_bak, s.b_in_bak,
                              layers[(size_t)l].kda.a_log, layers[(size_t)l].kda.dt_bias,
                              s.state, big1, r, cfg.linear_num_heads, cfg.linear_lower_bound, 1, 0);
                }
            } else {
                auto& s = sparse_state[(size_t)l];
                for (int j = 0; j < new_tail; ++j) {
                    const int p = keep_pos - new_tail + j;
                    const void* src_k = nullptr;
                    const void* src_g = nullptr;
                    if (p < snap_start_) {
                        const int idx = p - old_start;
                        src_k = (const uint8_t*)s.tail_k_bak + (size_t)idx * D * 2;
                        src_g = (const uint8_t*)s.tail_g_bak + (size_t)idx * D * 4;
                    } else {
                        const int idx = p - snap_start_;
                        src_k = (const uint8_t*)s.ver_k_bak + (size_t)idx * D * 2;
                        src_g = (const uint8_t*)s.ver_g_bak + (size_t)idx * D * 4;
                    }
                    rt.d2d((uint8_t*)s.stage_k + (size_t)j * D * 2, src_k, (size_t)D * 2);
                    rt.d2d((uint8_t*)s.stage_g + (size_t)j * D * 4, src_g, (size_t)D * 4);
                }
                s.compressed_rows = new_comp;
                s.tail_len = new_tail;
            }
        }
    }

    void reset_state() {
        mtp_seq_.reset();
        mtp_capture_ = false;
        mtp_cache_pos_ = -1;
        if (mtp_on_) mtp_reset_indexer_state();
        const int qd = cfg.linear_qkv_dim();
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                rt.memset_zero(s.state, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
                rt.memset_zero(s.conv_ring, (size_t)16 * 3 * qd * 2);
            } else {
                auto& s = sparse_state[(size_t)l];
                s.compressed_rows = 0;
                s.tail_len = 0;
            }
        }
        rt.sync();
    }

    Glm5NextModel::StagePrefixSnap capture_prefix_snapshot_impl() {
        Glm5NextModel::StagePrefixSnap snap;
        snap.lb = lb;
        snap.le = le;
        snap.has_mtp = mtp_on_ && mtp_capture_;
        const int qd = cfg.linear_qkv_dim();
        const size_t kda_state_b = (size_t)cfg.linear_num_heads * 128u * 128u * 4u;
        const size_t conv_b = (size_t)16u * 3u * (size_t)qd * 2u;
        const int D = cfg.index_head_dim;
        size_t n_kda = 0, n_sparse = 0;
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) ++n_kda;
            else ++n_sparse;
        }
        snap.kda.resize(n_kda);
        snap.sparse.resize(n_sparse);
        size_t ki = 0, si = 0;
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                auto& dst = snap.kda[ki++];
                dst.layer = l;
                dst.state.resize(kda_state_b);
                dst.conv_ring.resize(conv_b);
                rt.d2h(dst.state.data(), s.state, kda_state_b);
                rt.d2h(dst.conv_ring.data(), s.conv_ring, conv_b);
            } else {
                auto& s = sparse_state[(size_t)l];
                auto& dst = snap.sparse[si++];
                dst.layer = l;
                dst.compressed_rows = s.compressed_rows;
                dst.tail_len = s.tail_len;
                if (s.tail_len > 0) {
                    const size_t kb = (size_t)s.tail_len * (size_t)D * 2u;
                    const size_t gb = (size_t)s.tail_len * (size_t)D * 4u;
                    dst.stage_k.resize(kb);
                    dst.stage_g.resize(gb);
                    rt.d2h(dst.stage_k.data(), s.stage_k, kb);
                    rt.d2h(dst.stage_g.data(), s.stage_g, gb);
                }
            }
        }
        if (snap.has_mtp && mtp_ring_ != nullptr) {
            const size_t mb = (size_t)mtp_seq_.ring_rows() * (size_t)cfg.hidden * 2u;
            snap.mtp_ring.resize(mb);
            rt.d2h(snap.mtp_ring.data(), mtp_ring_, mb);
        }
        rt.sync();
        return snap;
    }

    void restore_prefix_snapshot_impl(const Glm5NextModel::StagePrefixSnap& snap) {
        if (snap.lb != lb || snap.le != le) {
            throw std::runtime_error("Fail-closed: glm5_next prefix snapshot stage mismatch");
        }
        const int qd = cfg.linear_qkv_dim();
        const size_t kda_state_b = (size_t)cfg.linear_num_heads * 128u * 128u * 4u;
        const size_t conv_b = (size_t)16u * 3u * (size_t)qd * 2u;
        const int D = cfg.index_head_dim;
        for (const auto& src : snap.kda) {
            if (src.layer < lb || src.layer >= le || !cfg.is_linear_attention(src.layer) ||
                src.state.size() != kda_state_b || src.conv_ring.size() != conv_b) {
                throw std::runtime_error("Fail-closed: glm5_next prefix snapshot KDA mismatch");
            }
            auto& s = kda_state[(size_t)src.layer];
            rt.h2d(s.state, src.state.data(), kda_state_b);      // h2d-batch-synced
            rt.h2d(s.conv_ring, src.conv_ring.data(), conv_b);   // h2d-batch-synced
        }
        for (const auto& src : snap.sparse) {
            if (src.layer < lb || src.layer >= le || cfg.is_linear_attention(src.layer) ||
                src.tail_len < 0 || src.tail_len >= cfg.index_kpool) {
                throw std::runtime_error("Fail-closed: glm5_next prefix snapshot sparse mismatch");
            }
            auto& s = sparse_state[(size_t)src.layer];
            s.compressed_rows = src.compressed_rows;
            s.tail_len = src.tail_len;
            if (src.tail_len > 0) {
                const size_t kb = (size_t)src.tail_len * (size_t)D * 2u;
                const size_t gb = (size_t)src.tail_len * (size_t)D * 4u;
                if (src.stage_k.size() != kb || src.stage_g.size() != gb) {
                    throw std::runtime_error("Fail-closed: glm5_next prefix snapshot sparse tail size mismatch");
                }
                rt.h2d(s.stage_k, src.stage_k.data(), kb);       // h2d-batch-synced
                rt.h2d(s.stage_g, src.stage_g.data(), gb);       // h2d-batch-synced
            }
        }
        if (mtp_on_ && snap.has_mtp && !snap.mtp_ring.empty() && mtp_ring_ != nullptr) {
            const size_t mb = (size_t)mtp_seq_.ring_rows() * (size_t)cfg.hidden * 2u;
            if (snap.mtp_ring.size() != mb) {
                throw std::runtime_error("Fail-closed: glm5_next prefix snapshot MTP ring size mismatch");
            }
            rt.h2d(mtp_ring_, snap.mtp_ring.data(), mb);         // h2d-batch-synced
        }
        // Complete all host-to-device uploads in one final sync before returning (caller owns snap buffers).
        rt.sync();
        snap_valid_ = false;
        rollback_snapshot_this_call_ = false;
        mtp_cache_pos_ = -1;
        if (mtp_on_) mtp_reset_indexer_state();
    }
};

// ------------------------------------------------------------------------------------------------------------
// Public model / pipeline wrappers
// ------------------------------------------------------------------------------------------------------------

Glm5NextModel::Glm5NextModel(const std::string& model_dir, const Glm5NextOptions& opt)
    : opt_(opt) {
    owned_rt_ = std::make_unique<L0Runtime>(opt.device);
    rt_ = owned_rt_.get();
    cfg_ = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg_.validate();
    lb_ = opt.layer_begin;
    le_ = opt.layer_end < 0 ? cfg_.layers : opt.layer_end;
    // Stage 0 validates the NextN sidecar once; later pipeline stages share the same option. Under --ep 2 only rank 0
    // loads the layer-N draft block.
    if (!opt.mtp_weights_dir.empty() && lb_ == 0 && (opt.ep_size <= 1 || opt.ep_rank == 0))
        (void)validate_mtp_sidecar(cfg_, opt.mtp_weights_dir);
    impl_ = std::make_unique<Impl>(*rt_, cfg_, opt_, lb_, le_);
    impl_->load_all(model_dir);
    impl_->prepare_indexer_tail_state();
    // State buffers (KDA recurrence, conv ring, indexer tails) must start zeroed: the pipeline constructor
    // is the only guaranteed initialization point, and tests/servers may never call reset() explicitly.
    impl_->reset_state();
}

Glm5NextModel::Glm5NextModel(L0Runtime& rt, const std::string& model_dir, const Glm5NextOptions& opt)
    : rt_(&rt), opt_(opt) {
    cfg_ = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg_.validate();
    lb_ = opt.layer_begin;
    le_ = opt.layer_end < 0 ? cfg_.layers : opt.layer_end;
    // Stage 0 validates the NextN sidecar once; later pipeline stages share the same option. Under --ep 2 only rank 0
    // loads the layer-N draft block.
    if (!opt.mtp_weights_dir.empty() && lb_ == 0 && (opt.ep_size <= 1 || opt.ep_rank == 0))
        (void)validate_mtp_sidecar(cfg_, opt.mtp_weights_dir);
    impl_ = std::make_unique<Impl>(*rt_, cfg_, opt_, lb_, le_);
    impl_->load_all(model_dir);
    impl_->prepare_indexer_tail_state();
    // State buffers (KDA recurrence, conv ring, indexer tails) must start zeroed: the pipeline constructor
    // is the only guaranteed initialization point, and tests/servers may never call reset() explicitly.
    impl_->reset_state();
}

Glm5NextModel::~Glm5NextModel() { impl_.reset(); }

void Glm5NextModel::save_hot_profile() {
    if (impl_) impl_->save_hot_profile();
}

namespace {
std::vector<Glm5TensorInfo> read_tensor_infos(const std::string& dir) {
    SafetensorsStore st;
    st.open_dir(dir);
    std::vector<Glm5TensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        Glm5TensorInfo ti;
        ti.name = kv.first;
        ti.dtype = kv.second.dtype;
        ti.shape = kv.second.shape;
        ti.nbytes = kv.second.nbytes;
        infos.push_back(std::move(ti));
    }
    return infos;
}
} // namespace

Glm5SchemaReport Glm5NextModel::validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::string& sidecar_dir) {
    return glm5_validate_mtp_sidecar(cfg, read_tensor_infos(sidecar_dir));
}

Glm5ValidateReport Glm5NextModel::validate(const std::string& model_dir) {
    Glm5ValidateReport out;
    const Glm5NextConfig cfg = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg.validate();
    const std::vector<Glm5TensorInfo> infos = read_tensor_infos(model_dir);
    out.schema = glm5_validate_text_schema(cfg, infos);
    out.memory = glm5_estimate_bf16_memory(cfg);
    out.summary = "tensors=" + std::to_string(out.schema.required_tensors) +
                  " quantized_linears=" + std::to_string(out.schema.quantized_linears) +
                  " bf16_reference_bytes=" + std::to_string(out.memory.total_bytes);
    return out;
}

int Glm5NextModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                           bool all_logits, bool skip_logits) {
    return impl_->forward_impl(tokens, start_pos, nullptr, logits, all_logits, skip_logits);
}

int Glm5NextModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                                 std::vector<float>* logits, bool all_logits, bool skip_logits,
                                 const std::function<bool()>* abort_fn, bool skip_readback) {
    return impl_->forward_impl(tokens, start_pos, io, logits, all_logits, skip_logits, abort_fn, nullptr, skip_readback);
}

void Glm5NextModel::forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                                        std::vector<int>& out_argmax) {
    (void)impl_->forward_impl(tokens, start_pos, io, nullptr, true, false, nullptr, &out_argmax);
}

bool Glm5NextModel::has_gpu_topk64() const { return impl_->has_gpu_topk64(); }

void Glm5NextModel::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    impl_->read_top64_and_mass_batch_impl(1, temperature, &out);
}

void Glm5NextModel::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    impl_->read_top64_and_mass_batch_impl(rows, temperature, out);
}

void Glm5NextModel::read_last_logits_row(int row, std::vector<float>& out) {
    impl_->read_last_logits_row_impl(row, out);
}

Glm5NextModel::StagePrefixSnap Glm5NextModel::capture_prefix_snapshot() {
    return impl_->capture_prefix_snapshot_impl();
}

void Glm5NextModel::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    impl_->restore_prefix_snapshot_impl(snap);
}

void Glm5NextModel::rollback(int keep_pos) { impl_->rollback_impl(keep_pos); }

bool Glm5NextModel::has_mtp() const { return impl_->mtp_on_; }

void Glm5NextModel::mtp_begin(int n_prompt) { impl_->mtp_begin(n_prompt); }

int Glm5NextModel::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    return impl_->mtp_propose_impl(hist, pos, k, out_drafts);
}

int Glm5NextModel::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k, const MtpSampleFn& sample_fn,
                                       std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                       std::vector<std::vector<float>>& out_q_probs) {
    return impl_->mtp_propose_impl(hist, pos, k, out_drafts, &sample_fn, &out_q_ids, &out_q_probs);
}

int Glm5NextModel::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, Sampler& sampler,
                                            const SamplingParams& sp, std::vector<int32_t>& out_drafts,
                                            std::vector<std::vector<int>>& out_q_ids,
                                            std::vector<std::vector<float>>& out_q_probs) {
    return impl_->mtp_propose_impl(hist, pos, k, out_drafts, nullptr, &out_q_ids, &out_q_probs, &sampler, &sp);
}

std::string Glm5NextModel::mtp_stats() const { return impl_->mtp_stats_string(); }

void Glm5NextModel::reset() { impl_->reset_state(); }

void Glm5NextModel::prepare_prefill_rows(int rows) { impl_->ensure_scratch_for(rows); }

bool Glm5NextModel::can_prepare_prefill_rows(int rows) const { return impl_->can_prepare_scratch_for(rows); }

void Glm5NextModel::end_prefill_loan() { impl_->end_prefill_loan(); }

void Glm5NextModel::link_producer(Glm5NextModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->link_producer(next, ready, free_ev);
}

void Glm5NextModel::link_consumer(const L0Runtime* peer, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->link_consumer(peer, ready, free_ev);
}

void Glm5NextModel::link_reset() { impl_->link_reset(); }

bool Glm5NextModel::link_inbox_ready(size_t bytes) const {
    // Legacy name: reports whether the consumer's direct x_hc target is published for this hand-off size.
    const size_t rows = impl_->direct_rows_.load(std::memory_order_acquire);
    const size_t cap = impl_->direct_xhc_bytes_.load(std::memory_order_acquire);
    const size_t row_bytes = (size_t)kHc * (size_t)impl_->cfg.hidden * 2;
    return impl_->link_consumer_.load() && row_bytes > 0 && rows >= (bytes + row_bytes - 1) / row_bytes && cap >= bytes;
}

void Glm5NextModel::link_ep_peers() { impl_->link_ep_peers(); }

std::string Glm5NextModel::describe() const {
    const Glm5MemoryEstimate mem = glm5_estimate_bf16_memory(cfg_);
    return "glm5_next layers=" + std::to_string(cfg_.layers) +
           " stage=[" + std::to_string(lb_) + "," + std::to_string(le_) + ")" +
           " H=" + std::to_string(cfg_.hidden) +
           " KDA:DSA=" + std::to_string(cfg_.kda_layers.size()) + ":" +
           std::to_string(cfg_.full_attention_layers.size()) +
           " E=" + std::to_string(cfg_.routed_experts) + "/" + std::to_string(cfg_.experts_per_token) +
           " quant=" + (cfg_.quant == Glm5QuantKind::XeFitqV4
                            ? "xefitq_v4p1"
                            : (cfg_.quant == Glm5QuantKind::Exl3Mul1 ? "exl3_mul1" : "fp8_e4m3")) +
           " bf16_ref=" + std::to_string(mem.total_bytes / GiB) + " GiB";
}

std::string Glm5NextModel::tier_stats() const {
    return "experts device=" + std::to_string(impl_->dev_slot_map.size()) +
           "/" + std::to_string(impl_->slab_cap_slots) +
           " host=" + std::to_string(impl_->host_slot_map.size()) +
           " host_hits=" + std::to_string(impl_->stat_host_hits) +
           " cold_reads=" + std::to_string(impl_->stat_cold_reads) +
           " compulsory_cold=" + std::to_string(impl_->stat_compulsory_cold) +
           " repeat_cold=" + std::to_string(impl_->stat_repeat_cold) +
           " swaps=" + std::to_string(impl_->stat_swaps) +
           " vram_displacements=" + std::to_string(impl_->stat_vram_displacements) +
           " host_displacements=" + std::to_string(impl_->stat_host_displacements) +
           " loan_evictions=" + std::to_string(impl_->stat_loan_evictions) +
           " evictions=" + std::to_string(impl_->stat_evictions) +
           " device_bytes=" + std::to_string(impl_->dev_expert_bytes) +
           " host_bytes=" + std::to_string(impl_->host_bytes);
}

std::string Glm5NextModel::prefill_features() const {
    std::string out = std::string("kda=") + (impl_->kda_chunk_enable_ ? "chunkwise" : "serial") +
                      " mhc=" + (impl_->hc_xmx_enable_ ? "xmx" : "scalar");
    if (!impl_->exl3) out += std::string(" fp8moe=") + (impl_->grouped_prefill_ok_ ? "grouped" : "per-expert");
    return out;
}

// Persistent two-rank worker pool for --ep 2: one reusable std::thread per rank, so a decode/verify step or prefill
// chunk never spawns a thread. Each submission runs rank 0 and rank 1 jobs concurrently; both are joined before an
// exception is rethrown so the peer never runs while the caller unwinds.
class Glm5EpWorkers {
public:
    explicit Glm5EpWorkers(Dsv41EpPeer* peer) : peer_(peer) {
        for (int i = 0; i < 2; ++i) {
            w_[i].th = std::thread([this, i] { run_worker(i); });
        }
    }
    ~Glm5EpWorkers() { stop(); }
    Glm5EpWorkers(const Glm5EpWorkers&) = delete;
    Glm5EpWorkers& operator=(const Glm5EpWorkers&) = delete;

    void run(std::function<void()> rank0_job, std::function<void()> rank1_job) {
        submit(0, std::move(rank0_job));
        submit(1, std::move(rank1_job));
        std::exception_ptr e0 = wait(0);
        std::exception_ptr e1 = wait(1);
        if (e0 || e1) {
            if (peer_) peer_->notify_failure();
            if (e0) std::rethrow_exception(e0);
            std::rethrow_exception(e1);
        }
    }

private:
    struct Worker {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::function<void()> job;
        uint64_t req = 0, done = 0;
        std::exception_ptr err;
        bool stop = false;
    };
    Dsv41EpPeer* peer_ = nullptr;
    Worker w_[2];

    void submit(int i, std::function<void()> fn) {
        Worker& w = w_[i];
        {
            std::lock_guard<std::mutex> lk(w.mu);
            if (w.stop) throw std::runtime_error("glm5_next: EP worker stopped");
            w.job = std::move(fn);
            w.err = nullptr;
            ++w.req;
        }
        w.cv.notify_one();
    }
    std::exception_ptr wait(int i) {
        Worker& w = w_[i];
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv.wait(lk, [&] { return w.done >= w.req || w.stop; });
        return w.err;
    }
    void run_worker(int i) {
        Worker& w = w_[i];
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] { return w.stop || w.req > w.done; });
                if (w.stop && w.req <= w.done) return;
                job = std::move(w.job);
            }
            std::exception_ptr err;
            try {
                if (job) job();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.job = nullptr;
                w.err = err;
                ++w.done;
            }
            if (err && peer_) peer_->notify_failure();
            w.cv.notify_all();
        }
    }
    void stop() noexcept {
        for (int i = 0; i < 2; ++i) {
            {
                std::lock_guard<std::mutex> lk(w_[i].mu);
                w_[i].stop = true;
            }
            w_[i].cv.notify_all();
        }
        for (int i = 0; i < 2; ++i) {
            if (w_[i].th.joinable()) {
                try { w_[i].th.join(); } catch (...) {}
            }
        }
    }
};

void Glm5NextPipeline::ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    if (!ep_workers_) throw std::runtime_error("glm5_next: EP worker pool is not initialized");
    ep_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

Glm5NextPipeline::Glm5NextPipeline(const std::string& model_dir, const Glm5NextPipelineOptions& opt)
    : opt_(opt) {
    if (opt.ep != 1 && opt.ep != 2) {
        throw std::runtime_error("Fail-closed: glm5_next --ep must be 1 or 2 (got " + std::to_string(opt.ep) + ")");
    }
    const bool ep_mode = opt.ep == 2;
    int pp = opt.pp;
    if (pp == 0) pp = opt.devices.size() >= 2 ? 2 : 1;
    if (pp != 1 && pp != 2) throw std::runtime_error("glm5_next supports --pp 1, --pp 2, or --pp auto");
    if (ep_mode && pp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --pp " + std::to_string(pp) +
                                 " (expert parallelism runs every layer on both GPUs)");
    }
    const Glm5NextConfig cfg = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg.validate();
    const int dense_prefix = std::clamp(cfg.first_k_dense_replace, 0, cfg.layers);
    const int moe_layers = cfg.layers - dense_prefix;
    const int pp2_split = (moe_layers >= 2 && cfg.layers >= 2)
                              ? std::clamp(dense_prefix + (moe_layers + 1) / 2, 1, cfg.layers - 1)
                              : (cfg.layers + 1) / 2;
    std::vector<int> devs = opt.devices;
    if (ep_mode) {
        if (devs.empty()) {
            const int nd = (int)L0Runtime::probe_devices().size();
            for (int d = 0; d < nd; ++d) devs.push_back(d);
        }
        if (devs.size() < 2) {
            throw std::runtime_error("Fail-closed: --ep 2 requires 2 devices (found " + std::to_string(devs.size()) + ")");
        }
        if (devs.size() > 2) devs.resize(2);
        if (cfg.routed_experts < 2) {
            throw std::runtime_error("Fail-closed: glm5_next --ep 2 needs at least 2 routed experts per layer");
        }
        if (cfg.hidden % 256 != 0) {
            throw std::runtime_error("Fail-closed: glm5_next --ep 2 needs hidden_size divisible by 256 (got " +
                                     std::to_string(cfg.hidden) + ")");
        }
        for (int r = 0; r < 2; ++r) {
            runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)r],
                                                             r == 0 ? nullptr : runtimes_.front()->context_));
            runtimes_.back()->force_spirv_ = opt.force_spirv;
        }
        // Pure Expert Parallelism: both ranks run the full layer stack with interleaved routed-expert shards.
        // Rank 0 owns lm_head and (when enabled) the layer-N NextN draft block, so it has fewer VRAM expert slots
        // than rank 1; balance the host RAM budget across ranks to equalize VRAM+RAM residency with exact sum.
        const uint64_t host_total = opt.host_budget_bytes > 0 ? opt.host_budget_bytes : opt.model.expert_host_bytes;
        const bool rank0_has_mtp = !opt.model.mtp_disable && (!opt.model.mtp_weights_dir.empty() || cfg.has_mtp());
        ep_peer_.size = 2;
        ep_peer_.p2p = L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1]);
        if (const char* e = std::getenv("XE_PP_NO_P2P"); e && *e && std::string(e) != "0") ep_peer_.p2p = false;
        for (int r = 0; r < 2; ++r) {
            Glm5NextOptions mo = opt.model;
            mo.device = devs[(size_t)r];
            mo.layer_begin = 0;
            mo.layer_end = cfg.layers;
            mo.ep_size = 2;
            mo.ep_rank = r;
            mo.ep_peer = &ep_peer_;
            if (!mo.moe_hot_profile.empty()) mo.moe_hot_profile += ".ep" + std::to_string(r);
            mo.expert_host_bytes = glm5_ep2_host_budget_for_rank(host_total, r, rank0_has_mtp);
            mo.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
            if (r == 1) {
                // Rank 0 owns lm_head and the layer-N NextN draft block; rank 1 keeps all VRAM for its expert shard.
                mo.mtp_weights_dir.clear();
                mo.mtp_disable = true;
            }
            stages_.push_back(std::make_unique<Glm5NextModel>(*runtimes_[(size_t)r], model_dir, mo));
        }
        for (auto& s : stages_) s->link_ep_peers();
        ep_workers_ = std::make_unique<Glm5EpWorkers>(&ep_peer_);
        ep_mode_ = true;
        std::fprintf(stderr,
                     "[glm5_next] ep=2/2 2 ranks, full %d-layer stack on 2 GPUs, routed experts split e%%2, AllReduce: %s\n",
                     cfg.layers, ep_peer_.p2p ? "p2p=on (P2P peer-store/tiled d2d)" : "p2p=host_fallback (host-USM staging)");
    } else {
        if (devs.empty()) devs.push_back(opt.model.device);
        while ((int)devs.size() < pp) devs.push_back(devs.back());
        const bool stage1_has_mtp = !opt.model.mtp_disable && (!opt.model.mtp_weights_dir.empty() || cfg.has_mtp());
        for (int stage = 0; stage < pp; ++stage) {
            runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)stage],
                                                             stage == 0 ? nullptr : runtimes_.front()->context_));
            runtimes_.back()->force_spirv_ = opt.force_spirv;
            Glm5NextOptions mo = opt.model;
            mo.device = devs[(size_t)stage];
            if (opt.host_budget_bytes > 0) {
                if (pp == 2) {
                    // Balance host RAM to match per-stage VRAM expert deficit: with mmap host-gather embed, stage 0
                    // reclaims ~1.21 GiB (+160 VRAM slots), so with MTP on stage 1 split 47.0%/53.0% (without MTP:
                    // 49.0%/51.0%) so both stages hold balanced positive loan_reserve. Total stays exact.
                    const uint64_t s0_bytes = (opt.host_budget_bytes * (stage1_has_mtp ? 470ull : 490ull)) / 1000ull;
                    mo.expert_host_bytes = (stage == 0) ? s0_bytes : (opt.host_budget_bytes - s0_bytes);
                } else {
                    mo.expert_host_bytes = opt.host_budget_bytes / (uint64_t)pp;
                }
            }
            mo.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
            if (pp > 1 && !mo.moe_hot_profile.empty()) mo.moe_hot_profile += ".s" + std::to_string(stage);
            mo.layer_begin = stage == 0 ? 0 : pp2_split;
            mo.layer_end = stage + 1 == pp ? cfg.layers : pp2_split;
            if (pp == 1) { mo.layer_begin = 0; mo.layer_end = cfg.layers; }
            stages_.push_back(std::make_unique<Glm5NextModel>(*runtimes_.back(), model_dir, mo));
        }
        // Stage hand-off: device to device when both cards sit in one Level Zero context and can reach each other,
        // else the pinned host relay (also with XE_PP_NO_P2P=1, or when the events cannot be created).
        if (stages_.size() == 2 && glm5_link_env_ok() &&
            L0Runtime::can_access_peer(*runtimes_[(size_t)0], *runtimes_[(size_t)1])) {
            try {
                peer_p2p_ = setup_link();
            } catch (const std::exception&) {
                peer_p2p_ = false;
            }
            if (!peer_p2p_) {
                std::fprintf(stderr, "[glm5_next] stage hand-off over P2P unavailable: pinned host relay\n");
            }
        }
    }
    // Community EXL3 repacks stripped layer 45. Tell the user how to get the draft block back (MIT-licensed upstream).
    const char* quiet = std::getenv("XE_GLM5_NO_TIPS");
    if (!has_mtp() && !cfg.has_mtp() && opt.model.mtp_weights_dir.empty() && !opt.model.mtp_disable && !(quiet && quiet[0] == '1')) {
        std::fprintf(stderr,
                     "[glm5_next] tip: no layer-%d draft block in this checkpoint. Unlock layer-45 MTP speculative decoding: "
                     "python3 tools/extract_glm5_mtp_sidecar.py --out <dir>, then --mtp-weights <dir> --mtp-k 3 "
                     "(zai-org/GLM-5.3-Flash is MIT licensed, so the extracted sidecar is redistributable; "
                     "silence with XE_GLM5_NO_TIPS=1)\n",
                     cfg.layers);
    }
}

void Glm5NextPipeline::ensure_decode_pinned(size_t elems) {
    if (decode_pinned_ && decode_pinned_elems_ >= elems) return;
    if (decode_pinned_) {
        runtimes_.front()->free_host(decode_pinned_);
        for (auto& r : runtimes_) if (r) r->arg_cache_enabled_ = false;
        decode_pinned_ = nullptr;
        decode_pinned_elems_ = 0;
    }
    if (elems == 0) return;
    decode_pinned_ = runtimes_.front()->alloc_host(elems * 2, 64);
    decode_pinned_elems_ = elems;
}

void Glm5NextPipeline::ensure_prefill_pinned(size_t slots, size_t elems) {
    if (pinned_ring_.size() >= slots && pinned_ring_elems_ >= elems) return;
    bool freed = false;
    for (void* p : pinned_ring_) {
        if (p) { runtimes_.front()->free_host(p); freed = true; }
    }
    if (freed) {
        for (auto& r : runtimes_) if (r) r->arg_cache_enabled_ = false;
    }
    pinned_ring_.clear();
    pinned_ring_elems_ = 0;
    if (slots == 0 || elems == 0) return;
    pinned_ring_.reserve(slots);
    for (size_t i = 0; i < slots; ++i) pinned_ring_.push_back(runtimes_.front()->alloc_host(elems * 2, 64));
    pinned_ring_elems_ = elems;
}

void Glm5NextPipeline::release_prefill_pinned() {
    if (!runtimes_.empty()) {
        bool freed = false;
        for (void* p : pinned_ring_) {
            if (p) { runtimes_.front()->free_host(p); freed = true; }
        }
        if (freed) {
            for (auto& r : runtimes_) if (r) r->arg_cache_enabled_ = false;
        }
    }
    pinned_ring_.clear();
    pinned_ring_elems_ = 0;
}

void Glm5NextPipeline::release_pinned() {
    if (!runtimes_.empty()) {
        for (void* p : pinned_ring_) {
            if (p) runtimes_.front()->free_host(p);
        }
        if (decode_pinned_) runtimes_.front()->free_host(decode_pinned_);
    }
    pinned_ring_.clear();
    pinned_ring_elems_ = 0;
    decode_pinned_ = nullptr;
    decode_pinned_elems_ = 0;
}

bool Glm5NextPipeline::setup_link() {
    ze_event_pool_desc_t pd{};
    pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = 2;
    ze_event_desc_t ed{};
    ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
    ed.wait = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
    // Context-level pool (no device list): both stages' lists signal and wait on these events.
    if (zeEventPoolCreate(runtimes_.front()->context_, &pd, 0, nullptr, &link_pool_) != ZE_RESULT_SUCCESS) {
        link_pool_ = nullptr;
        return false;
    }
    ed.index = 0;
    if (zeEventCreate(link_pool_, &ed, &link_ready_ev_) != ZE_RESULT_SUCCESS) {
        zeEventPoolDestroy(link_pool_);
        link_pool_ = nullptr;
        return false;
    }
    ed.index = 1;
    if (zeEventCreate(link_pool_, &ed, &link_free_ev_) != ZE_RESULT_SUCCESS) {
        zeEventDestroy(link_ready_ev_);
        zeEventPoolDestroy(link_pool_);
        link_ready_ev_ = nullptr;
        link_pool_ = nullptr;
        return false;
    }
    stages_[(size_t)0]->link_producer(stages_[(size_t)1].get(), link_ready_ev_, link_free_ev_);
    stages_[(size_t)1]->link_consumer(runtimes_.front().get(), link_ready_ev_, link_free_ev_);
    return true;
}

Glm5NextPipeline::~Glm5NextPipeline() {
    if (ep_workers_) {
        try { ep_workers_.reset(); } catch (...) {}
    }
    for (auto& r : runtimes_) {
        try { r->sync(); } catch (...) {}
    }
    release_pinned();
    stages_.clear();
    if (link_ready_ev_) zeEventDestroy(link_ready_ev_);
    if (link_free_ev_) zeEventDestroy(link_free_ev_);
    if (link_pool_) zeEventPoolDestroy(link_pool_);
    while (!runtimes_.empty()) runtimes_.pop_back();   // runtimes_[0] owns the shared context
}

void Glm5NextPipeline::save_hot_profile() {
    for (auto& st : stages_) st->save_hot_profile();
}

const Glm5NextConfig& Glm5NextPipeline::config() const { return stages_.front()->config(); }
int Glm5NextPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }

int Glm5NextPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                              bool all_logits, bool skip_logits, bool skip_readback) {
    if (ep_mode_) {
        int tok = -1;
        ep_parallel([&] {
            tok = stages_[0]->forward_stage(tokens, pos, nullptr, logits, all_logits, skip_logits, nullptr, skip_readback);
        }, [&] {
            (void)stages_[1]->forward_stage(tokens, pos, nullptr, nullptr, false, true);
        });
        return tok;
    }
    Glm5StageState io;
    if (stages_.size() > 1) {
        const size_t elems = (size_t)tokens.size() * kHc * (size_t)config().hidden;
        ensure_decode_pinned(elems);
        io.h_pinned = static_cast<uint16_t*>(decode_pinned_);
        io.h_pinned_elems = decode_pinned_elems_;
    }
    int tok = -1;
    for (size_t i = 0; i < stages_.size(); ++i) {
        const bool is_last = (i + 1 == stages_.size());
        tok = stages_[i]->forward_stage(tokens, pos, &io, logits, all_logits, skip_logits, nullptr, is_last && skip_readback);
    }
    return tok;
}

void Glm5NextPipeline::forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_argmax) {
    if (ep_mode_) {
        ep_parallel([&] {
            stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_argmax);
        }, [&] {
            (void)stages_[1]->forward_stage(tokens, pos, nullptr, nullptr, false, true);
        });
        return;
    }
    Glm5StageState io;
    if (stages_.size() > 1) {
        const size_t elems = (size_t)tokens.size() * kHc * (size_t)config().hidden;
        ensure_decode_pinned(elems);
        io.h_pinned = static_cast<uint16_t*>(decode_pinned_);
        io.h_pinned_elems = decode_pinned_elems_;
    }
    for (size_t i = 0; i + 1 < stages_.size(); ++i) {
        (void)stages_[i]->forward_stage(tokens, pos, &io, nullptr, false, true);
    }
    stages_.back()->forward_argmax_rows(tokens, pos, &io, out_argmax);
}

bool Glm5NextPipeline::has_gpu_topk64() const {
    if (stages_.empty()) return false;
    return (ep_mode_ ? stages_.front() : stages_.back())->has_gpu_topk64();
}

void Glm5NextPipeline::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    (ep_mode_ ? stages_.front() : stages_.back())->read_top64_and_mass(temperature, out);
}

void Glm5NextPipeline::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    (ep_mode_ ? stages_.front() : stages_.back())->read_top64_and_mass_batch(rows, temperature, out);
}

void Glm5NextPipeline::read_last_logits_row(int row, std::vector<float>& out) {
    (ep_mode_ ? stages_.front() : stages_.back())->read_last_logits_row(row, out);
}

int Glm5NextPipeline::forward_sample_topk64(const std::vector<int32_t>& tokens, int pos, Sampler& sampler,
                                            const SamplingParams& sp, bool structured_active) {
    const int vocab = config().vocab;
    if (has_gpu_topk64() && glm5_can_use_gpu_topk64(sp, structured_active)) {
        (void)forward(tokens, pos, nullptr, /*all_logits=*/false, /*skip_logits=*/false, /*skip_readback=*/true);
        GpuTop64Mass g{};
        read_top64_and_mass(sp.temperature, g);
        int tok = 0;
        if (glm5_try_sample_top64(g, vocab, sampler, sp, tok, structured_active)) {
            return tok;
        }
        std::vector<float> full_row;
        read_last_logits_row(0, full_row);
        return sampler.sample_one(full_row.data(), vocab, sp);
    }
    std::vector<float> logits;
    const int greedy_tok = forward(tokens, pos, sp.needs_cpu_selection() ? &logits : nullptr, false, false);
    if (!sp.needs_cpu_selection()) return greedy_tok;
    return sampler.sample_one(logits.data(), vocab, sp);
}

void Glm5NextPipeline::forward_verify_dist_topk64(const std::vector<int32_t>& tokens, int pos, const int* drafts,
                                                  int k, const std::vector<std::vector<int>>& q_ids,
                                                  const std::vector<std::vector<float>>& q_probs, Sampler& sampler,
                                                  const SamplingParams& sp, const std::set<int>& eos_ids,
                                                  int& out_acc, int& out_bonus) {
    const int vocab = config().vocab;
    const int rows = k + 1;
    out_acc = 0;
    out_bonus = 0;
    static const bool no_nucleus_top64 = env_flag_on("XE_GLM5_NO_NUCLEUS_TOPK64");
    const bool use_gpu = has_gpu_topk64() && glm5_can_use_gpu_topk64(sp) &&
                         (sp.uses_gpu_topk() || !no_nucleus_top64);
    if (!use_gpu) {
        std::vector<float> vlogits;
        (void)forward(tokens, pos, &vlogits, /*all_logits=*/true, /*skip_logits=*/false);
        bool rejected = false;
        for (int d = 0; d < k; ++d) {
            const float* row = vlogits.data() + (size_t)d * (size_t)vocab;
            int repl = 0;
            if (sampler.verify_draft_token_dist(row, vocab, drafts[d], q_ids[(size_t)d].data(),
                                                q_probs[(size_t)d].data(), (int)q_ids[(size_t)d].size(), sp, repl)) {
                if (eos_ids.count(drafts[d])) {
                    out_bonus = drafts[d];
                    rejected = true;
                    break;
                }
                ++out_acc;
            } else {
                out_bonus = repl;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            out_bonus = sampler.sample_one(vlogits.data() + (size_t)k * (size_t)vocab, vocab, sp);
        }
        return;
    }
    (void)forward(tokens, pos, nullptr, /*all_logits=*/true, /*skip_logits=*/false, /*skip_readback=*/true);
    std::vector<GpuTop64Mass> tk((size_t)rows);
    read_top64_and_mass_batch(rows, sp.temperature, tk.data());
    std::vector<float> full_row;
    bool rejected = false;
    for (int d = 0; d < k; ++d) {
        int repl = 0;
        bool accepted = false;
        bool certified = false;
        if (glm5_top64_exact_support(tk[(size_t)d], vocab, sp)) {
            accepted = sampler.verify_draft_token_dist_topk(
                tk[(size_t)d].val, tk[(size_t)d].idx, std::min(vocab, GpuTop64Mass::K),
                drafts[d], q_ids[(size_t)d].data(), q_probs[(size_t)d].data(),
                (int)q_ids[(size_t)d].size(), sp, repl);
            certified = true;
        } else if (!no_nucleus_top64 && Sampler::nucleus_from_topk_ok(sp)) {
            certified = sampler.verify_draft_nucleus(
                tk[(size_t)d], vocab, nullptr, 0, sp, drafts[d],
                q_ids[(size_t)d].data(), q_probs[(size_t)d].data(),
                (int)q_ids[(size_t)d].size(), accepted, repl);
        }
        if (!certified) {
            read_last_logits_row(d, full_row);
            accepted = sampler.verify_draft_token_dist(
                full_row.data(), vocab, drafts[d], q_ids[(size_t)d].data(),
                q_probs[(size_t)d].data(), (int)q_ids[(size_t)d].size(), sp, repl);
        }
        if (accepted) {
            if (eos_ids.count(drafts[d])) {
                out_bonus = drafts[d];
                rejected = true;
                break;
            }
            ++out_acc;
        } else {
            out_bonus = repl;
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        if (!glm5_try_sample_top64(tk[(size_t)k], vocab, sampler, sp, out_bonus)) {
            read_last_logits_row(k, full_row);
            out_bonus = sampler.sample_one(full_row.data(), vocab, sp);
        }
    }
}

bool Glm5NextPipeline::has_mtp() const {
    if (stages_.empty()) return false;
    return ep_mode_ ? stages_.front()->has_mtp() : stages_.back()->has_mtp();
}

int Glm5NextPipeline::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    if (!has_mtp()) throw std::runtime_error("Fail-closed glm5_next: no layer-45 draft block is loaded");
    return (ep_mode_ ? stages_.front() : stages_.back())->mtp_propose(hist, pos, k, out_drafts);
}

int Glm5NextPipeline::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                          const Glm5NextModel::MtpSampleFn& sample_fn,
                                          std::vector<int32_t>& out_drafts, std::vector<std::vector<int>>& out_q_ids,
                                          std::vector<std::vector<float>>& out_q_probs) {
    if (!has_mtp()) throw std::runtime_error("Fail-closed glm5_next: no layer-45 draft block is loaded");
    return (ep_mode_ ? stages_.front() : stages_.back())
        ->mtp_propose_sampled(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

int Glm5NextPipeline::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k, Sampler& sampler,
                                               const SamplingParams& sp, std::vector<int32_t>& out_drafts,
                                               std::vector<std::vector<int>>& out_q_ids,
                                               std::vector<std::vector<float>>& out_q_probs) {
    if (!has_mtp()) throw std::runtime_error("Fail-closed glm5_next: no layer-45 draft block is loaded");
    return (ep_mode_ ? stages_.front() : stages_.back())
        ->mtp_propose_sampled_topk(hist, pos, k, sampler, sp, out_drafts, out_q_ids, out_q_probs);
}

std::string Glm5NextPipeline::mtp_stats() const {
    if (!has_mtp()) return std::string();
    return (ep_mode_ ? stages_.front() : stages_.back())->mtp_stats();
}

int Glm5NextPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                              bool capture_mtp, const std::function<bool()>& abort_fn) {
    return prefill_from(prompt, 0, chunk, logits, capture_mtp, abort_fn, /*skip_output=*/false);
}

int Glm5NextPipeline::prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk,
                                   std::vector<float>* logits, bool capture_mtp,
                                   const std::function<bool()>& abort_fn, bool skip_output,
                                   const std::function<bool(int)>& on_progress) {
    if (prompt.empty()) throw std::runtime_error("glm5_next: empty prompt");
    const int n_prompt = (int)prompt.size();
    if (start_pos < 0 || start_pos >= n_prompt) {
        throw std::runtime_error("glm5_next: invalid prefill start_pos=" + std::to_string(start_pos) +
                                 " for prompt len=" + std::to_string(n_prompt));
    }
    const int n_new = n_prompt - start_pos;
    if (start_pos == 0) reset();
    // A previous sequence may have stopped with a hand-off in flight: start from a clean handshake.
    stages_.front()->link_reset();
    if (capture_mtp && has_mtp()) (ep_mode_ ? stages_.front() : stages_.back())->mtp_begin(n_prompt);
    int step = (chunk <= 0) ? Glm5NextModel::kMaxPrefill : std::min(chunk, Glm5NextModel::kMaxPrefill);
    step = std::min(step, n_new);
    const int depth = num_stages();
    auto fits_all = [&](int rows) {
        for (auto& s : stages_) if (!s->can_prepare_prefill_rows(rows)) return false;
        return true;
    };
    if (!fits_all(step)) {
        static constexpr int kFallback[] = {16384, 8192, 4096, 2048, 1024, 512};
        for (int c : kFallback) {
            if (c >= step) continue;
            if (fits_all(c)) { step = c; break; }
        }
    }
    struct LoanRelease {
        std::vector<std::unique_ptr<Glm5NextModel>>& stages;
        ~LoanRelease() {
            for (auto& s : stages) {
                try { s->end_prefill_loan(); } catch (...) {}
            }
        }
    } loan_release{stages_};
    try {
        for (auto& s : stages_) s->prepare_prefill_rows(step);
    } catch (...) {
        for (auto& s : stages_) { try { s->end_prefill_loan(); } catch (...) {} }
        throw;
    }
    const std::function<bool()>* abort_ptr = abort_fn ? &abort_fn : nullptr;
    int tok = -1;
    if (ep_mode_) {
        int pos = start_pos;
        while (pos < n_prompt) {
            if (abort_fn && abort_fn()) return -1;
            const int n = std::min(step, n_prompt - pos);
            std::vector<int32_t> part(prompt.begin() + pos, prompt.begin() + pos + n);
            const bool output = !skip_output && (pos + n == n_prompt);
            ep_parallel([&] {
                tok = stages_[0]->forward_stage(part, pos, nullptr, output ? logits : nullptr, false, !output);
            }, [&] {
                (void)stages_[1]->forward_stage(part, pos, nullptr, nullptr, false, true);
            });
            pos += n;
            if (on_progress && !on_progress(pos)) return -1;
        }
        return tok;
    }
    if (depth <= 1) {
        int pos = start_pos;
        while (pos < n_prompt) {
            if (abort_fn && abort_fn()) {
                stages_.front()->link_reset();
                return -1;
            }
            const int n = std::min(step, n_prompt - pos);
            std::vector<int32_t> part(prompt.begin() + pos, prompt.begin() + pos + n);
            const bool output = !skip_output && (pos + n == n_prompt);
            tok = stages_.front()->forward_stage(part, pos, nullptr, output ? logits : nullptr, false, !output, abort_ptr);
            if (tok == -2) {
                stages_.front()->link_reset();
                return -1;
            }
            pos += n;
            if (on_progress && !on_progress(pos)) {
                stages_.front()->link_reset();
                return -1;
            }
        }
        return tok;
    }
    const int chunks = 1 + (n_new - 1) / step;
    const size_t ring_size = (size_t)std::min(depth, chunks);
    const size_t hidden_elems = (size_t)step * kHc * (size_t)config().hidden;
    const bool handoff_on_device = peer_p2p_ && stages_.back()->link_inbox_ready(hidden_elems * 2);
    if (handoff_on_device) release_prefill_pinned();
    else ensure_prefill_pinned(ring_size, hidden_elems);
    struct Chunk {
        std::vector<int32_t> tokens;
        Glm5StageState io;
    };
    std::vector<Chunk> ring(ring_size);
    for (size_t i = 0; i < ring.size(); ++i) {
        ring[i].io.h_pinned = handoff_on_device ? nullptr : static_cast<uint16_t*>(pinned_ring_[i]);
        ring[i].io.h_pinned_elems = handoff_on_device ? 0 : pinned_ring_elems_;
    }
    for (int tick = 0; tick < chunks + depth - 1; ++tick) {
        if (abort_fn && abort_fn()) {
            stages_.front()->link_reset();
            return -1;
        }
        const int first = std::max(0, tick - chunks + 1);
        const int last = std::min(tick, depth - 1);
        auto run = [&, tick](int stage) {
            const int chunk_idx = tick - stage;
            const int pos = start_pos + chunk_idx * step;
            Chunk& slot = ring[(size_t)chunk_idx % ring.size()];
            if (stage == 0) {
                const int n = std::min(step, n_prompt - pos);
                slot.tokens.assign(prompt.begin() + pos, prompt.begin() + pos + n);
            }
            const bool output = !skip_output && (stage == depth - 1 && chunk_idx == chunks - 1);
            return stages_[(size_t)stage]->forward_stage(slot.tokens, pos, &slot.io,
                                                         output ? logits : nullptr, false, !output, abort_ptr);
        };
        std::vector<std::future<int>> pending;
        pending.reserve((size_t)(last - first));
        for (int stage = first; stage < last; ++stage) {
            pending.push_back(std::async(std::launch::async, run, stage));
        }
        tok = run(last);
        bool aborted = (tok == -2);
        for (auto& job : pending) {
            if (job.get() == -2) aborted = true;
        }
        if (aborted || (abort_fn && abort_fn())) {
            stages_.front()->link_reset();
            return -1;
        }
        if (on_progress && last == depth - 1) {
            const int done_chunk = tick - last;
            const int end = (done_chunk == chunks - 1) ? n_prompt : (start_pos + (done_chunk + 1) * step);
            if (!on_progress(end)) {
                stages_.front()->link_reset();
                return -1;
            }
        }
    }
    return tok;
}

Glm5NextPipeline::PrefixSnap Glm5NextPipeline::capture_prefix_snapshot() {
    PrefixSnap snap;
    snap.stages.resize(stages_.size());
    if (ep_mode_) {
        ep_parallel([&] { snap.stages[0] = stages_[0]->capture_prefix_snapshot(); },
                    [&] { snap.stages[1] = stages_[1]->capture_prefix_snapshot(); });
    } else {
        for (size_t i = 0; i < stages_.size(); ++i) snap.stages[i] = stages_[i]->capture_prefix_snapshot();
    }
    snap.has_mtp = has_mtp();
    return snap;
}

void Glm5NextPipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("Fail-closed: glm5_next prefix snapshot stage count mismatch");
    }
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->restore_prefix_snapshot(snap.stages[0]); },
                    [&] { stages_[1]->restore_prefix_snapshot(snap.stages[1]); });
    } else {
        for (size_t i = 0; i < stages_.size(); ++i) stages_[i]->restore_prefix_snapshot(snap.stages[i]);
    }
}

void Glm5NextPipeline::rollback(int keep_pos) {
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->rollback(keep_pos); }, [&] { stages_[1]->rollback(keep_pos); });
        return;
    }
    for (auto& s : stages_) s->rollback(keep_pos);
}

void Glm5NextPipeline::reset() {
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->reset(); }, [&] { stages_[1]->reset(); });
        return;
    }
    for (auto& s : stages_) s->reset();
}

std::string Glm5NextPipeline::describe() const {
    if (ep_mode_) {
        std::string out = "ep=2/2 2 ranks (full " + std::to_string(config().layers) +
                          " layers each, routed experts e%2) | AllReduce " +
                          (ep_peer_.p2p ? "p2p=on" : "p2p=host_fallback");
        for (size_t i = 0; i < stages_.size(); ++i) {
            out += " | r" + std::to_string(i) + "=[0," + std::to_string(stages_[i]->layer_end()) + ") " +
                   stages_[i]->describe();
        }
        out += " | prefill: " + stages_.front()->prefill_features();
        if (has_mtp()) out += " mtp=layer" + std::to_string(config().layers);
        return out;
    }
    std::string out = stages_.front()->describe() + " pp=" + std::to_string(num_stages());
    if (num_stages() > 1) out += peer_p2p_ ? " | stage hand-off: P2P" : " | stage hand-off: pinned host";
    out += " | prefill: " + stages_.front()->prefill_features();
    if (has_mtp()) out += " mtp=layer" + std::to_string(config().layers);
    for (size_t i = 0; i < stages_.size(); ++i) {
        out += " | s" + std::to_string(i) + "=[" + std::to_string(stages_[i]->layer_begin()) + "," +
               std::to_string(stages_[i]->layer_end()) + ")";
    }
    return out;
}

std::string Glm5NextPipeline::tier_stats() const {
    std::string out;
    for (size_t i = 0; i < stages_.size(); ++i) {
        if (i) out += " | ";
        out += "s" + std::to_string(i) + ":" + stages_[i]->tier_stats();
    }
    return out;
}

} // namespace xe2
