// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemochonk_model.hpp"
#include "auto_profile.hpp"
#include "host_util.hpp"
#include "platform_compat.hpp"
#include "nc_dflash.hpp"
#include "env_flag.hpp"
#include "host_profile.hpp"
#include "nemochonk_cpu_cold.hpp"
#include "nemochonk_exl3.hpp"
#include "nemochonk_exl3_pack_cache.hpp"
#include "nemochonk_exl3_variable.hpp"
#include "nemochonk_tier_io.hpp"
#include "nemochonk_memory.hpp"
#include "safetensors.hpp"
#include "vram_reserve.hpp"
#include "xe_core/command_pipeline.hpp"
#include "xe_core/tp_prefill_overlap.hpp"
#include "xefitq_v4_moe_dispatch.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_moe_slab.hpp"
#include "xefitq_v4_multigpu_plan.hpp"

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <filesystem>

namespace xe2 {

namespace {

inline float nc_bf2f_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t nc_f2bf_cpu(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline bool nc_env_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return env_bool(name);
}

// Process-wide weak-cached tok_embeddings sharing across TP2/PP2 stages (saves 2.75 GiB RAM on Flash 422B!).
std::shared_ptr<std::vector<uint16_t>> load_shared_tok_emb_host(
    const std::string& model_dir, const SafetensorsStore& st,
    SafetensorsStore::H2DStream& stream, size_t elems) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::weak_ptr<std::vector<uint16_t>>> cache;
    const std::string key = model_dir + "|" + std::to_string(elems);
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            if (auto sp = it->second.lock()) return sp;
        }
    }
    const auto& emb_tv = st.get("tok_embeddings.weight");
    auto buf = std::make_shared<std::vector<uint16_t>>(elems);
    stream.read_host(st, emb_tv, buf->data());
    {
        std::lock_guard<std::mutex> lk(mu);
        auto& wp = cache[key];
        if (auto sp = wp.lock()) return sp;
        wp = buf;
    }
    return buf;
}

inline uint8_t nc_f_to_e4m3_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 24) & 0x80u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) {
        uint32_t m = (uint32_t)std::nearbyint(a * 512.0f);
        return (uint8_t)(sign | m);
    }
    uint32_t b = 0;
    std::memcpy(&b, &a, sizeof(b));
    uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    return (uint8_t)(sign | (e << 3) | ((r >> 20) & 7u));
}

inline uint8_t nc_pow2_ceil_ue8m0_cpu(float v) {
    if (v <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t bits = (u + 0x007FFFFFu) & 0x7F800000u;
    uint32_t exp = bits >> 23;
    return (uint8_t)(exp > 254u ? 254u : exp);
}

inline float nc_ue8m0_to_f_cpu(uint8_t c) {
    if (c == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = (uint32_t)c << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Quantize BF16 [N, K] (K % 32 == 0) -> FP8 E4M3FN [N, K] + UE8M0 [N, K/32] on CPU (multi-threaded for large mats).
void quantize_bf16_to_fp8_1x32(const uint16_t* src, int N, int K,
                               std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_sc) {
    const int K32 = K / 32;
    out_q.resize((size_t)N * (size_t)K);
    out_sc.resize((size_t)N * (size_t)K32);
    auto worker = [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint16_t* srow = src + (size_t)n * (size_t)K;
            uint8_t* qrow = out_q.data() + (size_t)n * (size_t)K;
            uint8_t* scrow = out_sc.data() + (size_t)n * (size_t)K32;
            for (int b = 0; b < K32; ++b) {
                float amax = 0.0f;
                float vals[32];
                for (int i = 0; i < 32; ++i) {
                    float v = nc_bf2f_cpu(srow[b * 32 + i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                uint8_t e8 = nc_pow2_ceil_ue8m0_cpu(amax / 448.0f);
                scrow[b] = e8;
                float sc = nc_ue8m0_to_f_cpu(e8);
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    qrow[b * 32 + i] = nc_f_to_e4m3_cpu(vals[i] * inv);
                }
            }
        }
    };
    const int nth = ((size_t)N * (size_t)K >= (1ULL << 20) && N >= 256)
                        ? std::min<int>(8, std::max<int>(1, (int)std::thread::hardware_concurrency()))
                        : 1;
    if (nth <= 1) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve((size_t)nth);
    for (int t = 0; t < nth; ++t) {
        int n0 = (int)((int64_t)N * t / nth);
        int n1 = (int)((int64_t)N * (t + 1) / nth);
        if (n0 < n1) ts.emplace_back(worker, n0, n1);
    }
    for (auto& th : ts) th.join();
}

void pread_exact(int fd, uint64_t off, void* dst, size_t nbytes) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd, p + done, nbytes - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("NemoChonk pread failed: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("NemoChonk pread unexpected EOF");
        done += (size_t)n;
    }
}

void pread_odirect_or_buf(int fd_dir, int fd_buf, uint64_t off, void* dst, size_t nbytes,
                          uint8_t* aligned_buf, size_t aligned_cap) {
    if (fd_dir >= 0 && aligned_buf != nullptr) {
        const uint64_t aoff = off & ~4095ULL;
        const size_t skew = (size_t)(off - aoff);
        const size_t alen = (skew + nbytes + 4095ULL) & ~4095ULL;
        if (alen <= aligned_cap) {
            size_t done = 0;
            bool ok = true;
            while (done < alen) {
                ssize_t n = ::pread(fd_dir, aligned_buf + done, alen - done, (off_t)(aoff + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (n == 0) break; // EOF on final partial filesystem block
                done += (size_t)n;
            }
            if (ok && done >= skew + nbytes) {
                std::memcpy(dst, aligned_buf + skew, nbytes);
                return;
            }
        }
    }
    pread_exact(fd_buf, off, dst, nbytes);
    (void)::posix_fadvise(fd_buf, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
}

struct DevLinear {
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    bool is_i8_row = false;
    bool is_i4_g32 = false;
    int exl3_bits2 = 0;         // EXL3 output head: w_dev holds the packed trellis, suh / svh FP16 scales
    void* suh = nullptr;
    void* svh = nullptr;
    void* w_dev = nullptr;      // BF16 [N, K], FP8 E4M3 [N, K], INT8 [N, K], or Q4_0 [N, K/2]
    void* w_sc_dev = nullptr;   // UE8M0 [N, K/32] when is_fp8, FP32 [N] when is_i8_row, or BF16 [N, K/32] when is_i4_g32
    std::shared_ptr<XeFitqV4Linear> xefitq;
    std::vector<DevLinear> parts;
    std::vector<int> part_col_offs;
    size_t bytes = 0;
};

struct ExpertDiskLoc {
    uint32_t w1_fidx = 0, w1s_fidx = 0, w2_fidx = 0, w2s_fidx = 0;
    uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
};

struct MoeLayerWeights {
    int moe_idx = 0;
    int ffn_sublayer = 0;
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_read_logit = nullptr;
    void* sc_pre_norm_w = nullptr;
    DevLinear gate;             // [E, D] BF16
    void* router_bias = nullptr;// [E] F32
    DevLinear down_proj;        // [L, D] BF16
    void* latent_norm_w = nullptr; // [L] BF16
    DevLinear up_proj;          // [D, L] BF16 / FP8 / KroQ ColK slice
    int up_proj_col_off = 0;    // column start inside [M, L] latent (rk*L_loc or tile-aligned 512/256 for KroQ TP2)
    DevLinear shared_w1;        // [I, D] BF16 or FP8
    DevLinear shared_w2;        // [D, I] BF16 or FP8

    // Routed MXFP4 experts (either 100%-resident per-layer slab OR global 3-tier LRU slab).
    bool resident = true;
    int local_E = 0;
    void* w1_u8 = nullptr;      // [local_E, I, L/2] when resident
    void* w1_sc_u8 = nullptr;   // [local_E, I, L/32] when resident
    void* w2_u8 = nullptr;      // [local_E, L, I/2] when resident
    void* w2_sc_u8 = nullptr;   // [local_E, L, I/32] when resident
    void* slot_map_dev = nullptr; // [E] int32 -> slot id (>=0) or -1
    std::vector<ExpertDiskLoc> disk; // [E] for 3-tier streaming when !resident
    NcExl3ExpertLayout x3_lay;  // native per-layer EXL3 bitrate/layout (mixed-bit packs keep b6/b7/b12)
};

struct DenseFfnWeights {
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    DevLinear w1;               // [hidden_dim, D]
    DevLinear w2;               // [D, hidden_dim]
};

struct GdpWeights {
    int gdp_idx = 0;
    DevLinear wqkv_gate;        // [Q+K+V+O, D] BF16
    DevLinear w_decay_beta;     // [Hv + Hv*3, D] BF16
    DevLinear wo;               // [D, O] BF16
    void* qkv_conv_w = nullptr; // [Q+K+V, 4] BF16
    void* a_log = nullptr;      // [Hv] BF16
    void* dt_bias = nullptr;    // [Hv] BF16
    void* o_norm_w = nullptr;   // [O] BF16

    // One live slot plus the snapshots for a verify pass. Shared MTP keeps the native five-slot ring.
    static constexpr int kStateRingSlots = kNcGdpKernelSlots;
    static constexpr int kVerifySnapCap = kStateRingSlots - 1;
    void* s_state = nullptr;    // [slots, Hv, 64, 128] FP32
    void* conv_ring = nullptr;  // [slots, 3, Q+K+V] BF16
};

struct DsaWeights {
    int dsa_idx = 0;
    bool has_indexer = false;
    DevLinear wqkv;             // [H*256 + 256 + 256, D]
    DevLinear wkv_only;         // zero-VRAM sub-view of last 512 rows (K+V) of wqkv for MTP kv_only prefill!
    DevLinear wo;               // [D, H*256]
    // Indexer
    void* idx_q_ln_w = nullptr; // [D] BF16
    void* idx_q_ln_b = nullptr; // [D] BF16
    DevLinear idx_wq_b;         // [H_idx*128, D]
    DevLinear idx_wk_wproj;     // [128 + H_idx, D] BF16
    void* idx_k_ln_w = nullptr; // [128] BF16
    void* idx_k_ln_b = nullptr; // [128] BF16

    // KV + Indexer caches
    void* kv_cache = nullptr;   // [max_seq, 528] U8 (FP8) or [max_seq, 512] BF16
    void* idx_k_fp8 = nullptr;  // [max_seq, 128] U8
    void* idx_k_sc = nullptr;   // [max_seq] F32
    // Bytes per 128-row block of each array (the kernels' nc_kv_off): 128 * row for an array of its own, the slot's
    // whole block when the slots' KV arrays share one range (NcKvLayout). The same for every slot.
    uint32_t kv_blk = 0, idx_blk = 0, sc_blk = 0;
};

struct BlockRuntime {
    NemoChonkBlockSpec spec;
    void* attn_read_logit = nullptr;
    void* attn_write_logit = nullptr;
    void* attn_ret_logit = nullptr;
    void* attn_norm_w = nullptr;
    GdpWeights gdp;
    DsaWeights dsa;
    DenseFfnWeights dense_ffn;
    MoeLayerWeights moe;
};

struct MtpRuntime {
    bool loaded = false;
    DevLinear mtp_linear;       // [D, 2*D]
    void* mtp_norm_w = nullptr;
    void* mtp_norm_e_w = nullptr;
    void* mtp_norm_h_w = nullptr;
    void* attn_norm_w = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_pre_norm_w = nullptr;
    DsaWeights dsa;             // BF16 KV cache [max_seq, 512] BF16 + FP8 indexer
    MoeLayerWeights moe;        // routed MXFP4 + shared BF16/FP8

    // State tracking across generation
    void* recent_h_dev = nullptr; // [kRecentHCap, D] BF16 (recent target post-norm hidden states)
    int recent_h_start = 0;
    int recent_h_count = 0;
    static constexpr int kRecentHCap = 64;
    void* mtp_h_cur_dev = nullptr; // [D] BF16 (output hidden state of previous MTP depth step)
    int synced_pos = 0;         // number of tokens already pushed into MTP DSA KV/indexer cache
    int synced_pos_bak = 0;
    uint64_t proposed_total = 0;
    uint64_t calls_total = 0;
};

// Global 3-tier VRAM -> Pinned RAM -> NVMe LRU expert cache (used when free VRAM < total routed experts,
// e.g. 1x B70 Nano 95B or 2x B70 Flash 422B).
struct ExpertTierPool {
    bool active = false;
    int num_slots = 0;
    size_t w1_bytes = 0, w1s_bytes = 0, w2_bytes = 0, w2s_bytes = 0, expert_bytes = 0;
    void* w1_slab = nullptr;
    void* w1s_slab = nullptr;
    void* w2_slab = nullptr;
    void* w2s_slab = nullptr;

    // VRAM layout: [0 .. main_slots-1] = hot LRU main pool; [main_slots .. num_slots-1] = probation/prefill ring!
    int main_slots = 0;
    int prob_slots = 0;
    int prob_cursor = 0;
    int stripe_cap = 0; // <= prob_slots / 2 for double-buffered prefill stripes
    bool use_bcs = false;
    void* d_demote_stage = nullptr; // [expert_bytes] VRAM bounce for transactional VRAM->RAM demotion (18 us @ 608 GB/s!)

    // Pinned host RAM tier split into <= 1.5 GiB chunks (kHostChunkSlots = 128, strictly EXCLUSIVE from Main VRAM!)
    // Each piece (w1, w1s, w2, w2s) is 4KB-aligned with +8 KiB headroom so O_DIRECT io_uring DMAs straight into
    // pinned host memory with ZERO bounce buffer and ZERO CPU memcpy (BCS reads from base + piece_off[p] + head[p])!
    static constexpr int kHostChunkSlots = 128;

    // EXL3: VRAM and RAM together hold every expert, each in exactly one tier (plus probation copies). The suh / svh
    // pieces are stored per slab as [num_slots suh | num_slots svh], because the EXL3 kernels index both by slot.
    // When the pinned RAM tier is capped below ram_experts (--moe-host-gb), disk_overflow enables the NVMe tier:
    // the remaining experts live only in the repacked-expert cache files and stream in on misses.
    bool exclusive = false;
    bool disk_overflow = false;
    std::unique_ptr<NcExl3VariablePool> variable;
    size_t small_head[2] = {0, 0};  // suh bytes of the w1s / w2s piece; 0 = piece stored whole (MXFP4)

    template <class Copy>
    void for_small_parts(int which, int slot, Copy&& copy) const {
        uint8_t* slab = static_cast<uint8_t*>(which ? w2s_slab : w1s_slab);
        const size_t bytes = which ? w2s_bytes : w1s_bytes, head = small_head[which];
        if (head == 0) {
            copy(slab + (size_t)slot * bytes, (size_t)0, bytes);
            return;
        }
        copy(slab + (size_t)slot * head, (size_t)0, head);
        copy(slab + (size_t)num_slots * head + (size_t)slot * (bytes - head), head, bytes - head);
    }
    void require_resident(size_t n_missing) const {
        if (exclusive && !disk_overflow && n_missing != 0)
            throw std::runtime_error("NemoChonk EXL3: expert in neither VRAM nor RAM (fail-closed)");
    }

    struct PieceHeads { uint16_t h[4] = {0, 0, 0, 0}; };
    size_t piece_off[4] = {0, 0, 0, 0};
    size_t piece_cap[4] = {0, 0, 0, 0};
    size_t host_slot_bytes = 0;
    int host_slots = 0;
    int host_usable_slots = 0; // reserves >= 1 spare slot for zero-memcpy transactional VRAM<->RAM swap
    std::vector<uint8_t*> host_chunks;
    std::vector<PieceHeads> host_slot_heads;
    uint8_t* prefill_stage[2] = {nullptr, nullptr}; // [stripe_cap * host_slot_bytes] each, double-buffered pinned USM
    std::vector<int> free_host_slots;
    std::vector<uint8_t> tmp_read;

    void init_padded_layout() {
        auto pad4k = [](size_t n) -> size_t { return (n + 4095ULL) & ~4095ULL; };
        piece_off[0] = 0;                      piece_cap[0] = pad4k(w1_bytes + 8192ULL);
        piece_off[1] = piece_off[0] + piece_cap[0]; piece_cap[1] = pad4k(w1s_bytes + 8192ULL);
        piece_off[2] = piece_off[1] + piece_cap[1]; piece_cap[2] = pad4k(w2_bytes + 8192ULL);
        piece_off[3] = piece_off[2] + piece_cap[2]; piece_cap[3] = pad4k(w2s_bytes + 8192ULL);
        host_slot_bytes = piece_off[3] + piece_cap[3];
    }

    uint8_t* host_slot_ptr(int hslot) const {
        if (variable) return variable->host_ptr.at(hslot);
        return host_chunks[(size_t)(hslot / kHostChunkSlots)] +
               (size_t)(hslot % kHostChunkSlots) * host_slot_bytes;
    }

    static PieceHeads loc_heads(const ExpertDiskLoc& loc) {
        return {{(uint16_t)(loc.w1_off & 4095ULL), (uint16_t)(loc.w1s_off & 4095ULL),
                 (uint16_t)(loc.w2_off & 4095ULL), (uint16_t)(loc.w2s_off & 4095ULL)}};
    }

    // Persistent multi-threaded O_DIRECT NVMe reader pool (single-call coalesced read when contiguous on disk!)
    struct ReadJob {
        int w1_fd = -1, w1s_fd = -1, w2_fd = -1, w2s_fd = -1;
        int w1_dfd = -1, w1s_dfd = -1, w2_dfd = -1, w2s_dfd = -1;
        uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
        bool contiguous = false;
        bool padded_pieces = false;
        size_t piece_off[4] = {0, 0, 0, 0};
        uint8_t* dst = nullptr;
    };
    struct NvmeReadPool {
        explicit NvmeReadPool(int n_threads, size_t w1b, size_t w1sb, size_t w2b, size_t w2sb)
            : w1_b_(w1b), w1s_b_(w1sb), w2_b_(w2b), w2s_b_(w2sb), total_b_(w1b + w1sb + w2b + w2sb) {
            n_threads = std::max(1, std::min(16, n_threads));
            workers_.reserve((size_t)n_threads);
            for (int t = 0; t < n_threads; ++t) workers_.emplace_back([this] { loop(); });
        }
        ~NvmeReadPool() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                cv_.notify_all();
            }
            for (auto& th : workers_) if (th.joinable()) th.join();
        }
        void submit(std::vector<ReadJob> jobs) {
            if (jobs.empty()) return;
            std::lock_guard<std::mutex> lk(mu_);
            jobs_ = std::move(jobs);
            total_ = jobs_.size();
            next_idx_.store(0, std::memory_order_relaxed);
            done_ = 0;
            err_ = nullptr;
            busy_ = true;
            ++gen_;
            cv_.notify_all();
        }
        void wait() {
            std::exception_ptr err;
            {
                std::unique_lock<std::mutex> lk(mu_);
                done_cv_.wait(lk, [this] { return !busy_; });
                err = err_;
                err_ = nullptr;
            }
            if (err) std::rethrow_exception(err);
        }
    private:
        void loop() {
            const size_t cap = ((total_b_ + 8192ULL + 4095ULL) & ~4095ULL);
            void* raw_bounce = nullptr;
            uint8_t* bounce = nullptr;
            if (::posix_memalign(&raw_bounce, 4096, cap) == 0 && raw_bounce != nullptr) {
                bounce = static_cast<uint8_t*>(raw_bounce);
            }
            uint64_t seen = 0;
            for (;;) {
                size_t total = 0;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                    if (stop_) break;
                    seen = gen_;
                    total = total_;
                }
                for (;;) {
                    size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    const ReadJob& j = jobs_[idx];
                    try {
                        if (j.padded_pieces) {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst + j.piece_off[0], w1_b_, bounce, cap);
                            pread_odirect_or_buf(j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + j.piece_off[1], w1s_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2_dfd, j.w2_fd, j.w2_off, j.dst + j.piece_off[2], w2_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + j.piece_off[3], w2s_b_, bounce, cap);
                        } else if (j.contiguous) {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, total_b_, bounce, cap);
                        } else {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, w1_b_, bounce, cap);
                            pread_odirect_or_buf(j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + w1_b_, w1s_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2_dfd, j.w2_fd, j.w2_off, j.dst + w1_b_ + w1s_b_, w2_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + w1_b_ + w1s_b_ + w2_b_, w2s_b_, bounce, cap);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (!err_) err_ = std::current_exception();
                    }
                    std::lock_guard<std::mutex> lk(mu_);
                    if (++done_ == total) {
                        busy_ = false;
                        done_cv_.notify_one();
                    }
                }
            }
            if (raw_bounce) xe_aligned_free(raw_bounce);
        }
        size_t w1_b_, w1s_b_, w2_b_, w2s_b_, total_b_;
        std::mutex mu_;
        std::condition_variable cv_, done_cv_;
        std::vector<std::thread> workers_;
        std::vector<ReadJob> jobs_;
        std::atomic<size_t> next_idx_{0};
        size_t total_ = 0, done_ = 0;
        uint64_t gen_ = 0;
        bool busy_ = false, stop_ = false;
        std::exception_ptr err_;
    };
    std::unique_ptr<NvmeReadPool> io_pool;
    std::unique_ptr<NemoChonkIoUringReader> uring_reader;
    bool use_uring = false;

    // LRU + LFU tracking: key = (uint64_t(layer_tag) << 32) | uint32_t(expert_id)
    std::list<uint64_t> vram_lru;
    using MainEntry = std::pair<int, std::list<uint64_t>::iterator>;
    std::unordered_map<uint64_t, MainEntry> vram_map;

    std::list<uint64_t>& main_lru(int slot) {
        return variable ? variable->lru_by_rate[variable->gpu.at(slot).rate.key()] : vram_lru;
    }

    void touch_main(const MainEntry& entry) {
        auto& lru = main_lru(entry.first);
        lru.splice(lru.begin(), lru, entry.second);
    }

    std::vector<uint64_t> slot_owner; // [num_slots] key or UINT64_MAX
    // Probation ring live index (key -> slot in [main_slots..num_slots-1]): turns repeat probation hits into 0-byte VRAM hits!
    std::unordered_map<uint64_t, int> prob_map;
    std::unordered_map<uint64_t, uint32_t> freq_map;
    // Profile counts as loaded and the start value they gave freq_map, so that saving adds new uses to the full counts.
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> profile_counts;
    int dec_promote_override = -1; // XE_NC_DEC_PROMOTE override (-1 = auto: 2 serial, 3 verify)

    std::list<uint64_t> host_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> host_map;

    std::vector<int> shard_fds;
    std::vector<int> shard_direct_fds;
    uint64_t hits_vram = 0, hits_host = 0, hits_disk = 0, demotes_vram_to_ram = 0, hits_cpu_cold = 0;
    double io_wait_ms = 0.0, bcs_sync_ms = 0.0, cpu_cold_ms = 0.0;

    ~ExpertTierPool() {
        uring_reader.reset();
        io_pool.reset();
        for (int fd : shard_fds) if (fd >= 0) ::close(fd);
        for (int fd : shard_direct_fds) if (fd >= 0) ::close(fd);
    }

    static uint64_t make_key(int layer_tag, int e) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_tag)) << 32) | static_cast<uint32_t>(e);
    }

    NemoChonkExpertReadJob make_uring_job(const ExpertDiskLoc& loc, uint8_t* dst, size_t dst_cap, bool padded = false) const {
        NemoChonkExpertReadJob j;
        j.w1_fd = shard_fds.at(loc.w1_fidx);
        j.w1s_fd = shard_fds.at(loc.w1s_fidx);
        j.w2_fd = shard_fds.at(loc.w2_fidx);
        j.w2s_fd = shard_fds.at(loc.w2s_fidx);
        j.w1_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1_fidx);
        j.w1s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1s_fidx);
        j.w2_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2_fidx);
        j.w2s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2s_fidx);
        j.w1_off = loc.w1_off;
        j.w1s_off = loc.w1s_off;
        j.w2_off = loc.w2_off;
        j.w2s_off = loc.w2s_off;
        j.contiguous = (loc.w1_fidx == loc.w1s_fidx && loc.w1s_fidx == loc.w2_fidx && loc.w2_fidx == loc.w2s_fidx &&
                        loc.w1_off + w1_bytes == loc.w1s_off &&
                        loc.w1s_off + w1s_bytes == loc.w2_off &&
                        loc.w2_off + w2_bytes == loc.w2s_off);
        j.padded_pieces = padded;
        if (padded) {
            for (int p = 0; p < 4; ++p) { j.piece_off[p] = piece_off[p]; j.piece_cap[p] = piece_cap[p]; }
        }
        j.dst = dst;
        j.dst_cap = dst_cap;
        return j;
    }

    ReadJob make_read_job(const ExpertDiskLoc& loc, uint8_t* dst, bool padded = false) const {
        ReadJob j;
        j.w1_fd = shard_fds.at(loc.w1_fidx);
        j.w1s_fd = shard_fds.at(loc.w1s_fidx);
        j.w2_fd = shard_fds.at(loc.w2_fidx);
        j.w2s_fd = shard_fds.at(loc.w2s_fidx);
        j.w1_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1_fidx);
        j.w1s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1s_fidx);
        j.w2_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2_fidx);
        j.w2s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2s_fidx);
        j.w1_off = loc.w1_off;
        j.w1s_off = loc.w1s_off;
        j.w2_off = loc.w2_off;
        j.w2s_off = loc.w2s_off;
        j.contiguous = (loc.w1_fidx == loc.w1s_fidx && loc.w1s_fidx == loc.w2_fidx && loc.w2_fidx == loc.w2s_fidx &&
                        loc.w1_off + w1_bytes == loc.w1s_off &&
                        loc.w1s_off + w1s_bytes == loc.w2_off &&
                        loc.w2_off + w2_bytes == loc.w2s_off);
        j.padded_pieces = padded;
        if (padded) {
            for (int p = 0; p < 4; ++p) j.piece_off[p] = piece_off[p];
        }
        j.dst = dst;
        return j;
    }

    void h2d_expert(L0Runtime& rt, int slot, const uint8_t* src_ptr, bool prefer_bcs = false) const {
        if (prefer_bcs && use_bcs) {
            rt.h2d_bcs(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes, nullptr);
            for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d_bcs(d, src_ptr + w1_bytes + o, n, nullptr); });
            rt.h2d_bcs(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes, nullptr);
            for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d_bcs(d, src_ptr + w1_bytes + w1s_bytes + w2_bytes + o, n, nullptr); });
            return;
        }
        rt.h2d(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes);
        for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d(d, src_ptr + w1_bytes + o, n); });
        rt.h2d(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes);
        for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d(d, src_ptr + w1_bytes + w1s_bytes + w2_bytes + o, n); });
    }

    // The host record holds its original two rates, then four scale arrays,
    // then both compact trellises. Only the last transfer signals the stripe.
    template <class Copy>
    void for_variable_parts(int slot, Copy&& copy) const {
        using Layout = NcExl3VariablePool;
        const auto& g = variable->gpu.at(slot);
        const size_t up_bytes = g.rate.up * Layout::unit;
        copy(static_cast<uint8_t*>(w1_slab) + g.offset[0] * Layout::unit, Layout::w_off, up_bytes, false);
        copy(static_cast<uint8_t*>(w2_slab) + g.offset[1] * Layout::unit, Layout::w_off + up_bytes,
             g.rate.down * Layout::unit, false);
        for (int p = 0; p < 2; ++p) {
            for_small_parts(p, slot, [&](uint8_t* d, size_t o, size_t n) {
                copy(d, Layout::header + p * Layout::scales + o, n, p == 1 && o + n == Layout::scales);
            });
        }
    }

    void h2d_expert_padded(L0Runtime& rt, int slot, const uint8_t* src_base, const PieceHeads& hd,
                           bool prefer_bcs = false, ze_event_handle_t signal_last = nullptr) const {
        if (variable) {
            variable->assign(slot, NcExl3VariablePool::read_rate(src_base));
            for_variable_parts(slot, [&](uint8_t* d, size_t off, size_t n, bool last) {
                if (prefer_bcs && use_bcs) rt.h2d_bcs(d, src_base + off, n, last ? signal_last : nullptr);
                else rt.h2d(d, src_base + off, n);
            });
            return;
        }
        const uint8_t* p0 = src_base + piece_off[0] + hd.h[0];
        const uint8_t* p1 = src_base + piece_off[1] + hd.h[1];
        const uint8_t* p2 = src_base + piece_off[2] + hd.h[2];
        const uint8_t* p3 = src_base + piece_off[3] + hd.h[3];
        if (prefer_bcs && use_bcs) {
            rt.h2d_bcs(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, p0, w1_bytes, nullptr);
            for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d_bcs(d, p1 + o, n, nullptr); });
            rt.h2d_bcs(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, p2, w2_bytes, nullptr);
            const size_t last_parts = (small_head[1] == 0) ? 1 : 2;
            size_t part_i = 0;
            for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) {
                rt.h2d_bcs(d, p3 + o, n, (++part_i == last_parts) ? signal_last : nullptr);
            });
            return;
        }
        rt.h2d(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, p0, w1_bytes);
        for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d(d, p1 + o, n); });
        rt.h2d(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, p2, w2_bytes);
        for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) { rt.h2d(d, p3 + o, n); });
    }

    void demote_slot_to_host_padded(L0Runtime& rt, int slot, int dst_hs, bool prefer_bcs) {
        uint8_t* dst_base = host_slot_ptr(dst_hs);
        host_slot_heads[(size_t)dst_hs] = {{0, 0, 0, 0}};
        if (variable) {
            const auto rate = variable->gpu.at(slot).rate;
            if (rate != variable->host.at(dst_hs)) nc_exl3_fail("incompatible RAM slot for demotion");
            NcExl3VariablePool::set_rate(dst_base, rate);
            for_variable_parts(slot, [&](uint8_t* d, size_t off, size_t n, bool) {
                if (prefer_bcs && use_bcs) rt.d2h_bcs(dst_base + off, d, n, nullptr);
                else rt.d2h(dst_base + off, d, n);
            });
            return;
        }
        if (prefer_bcs && use_bcs) {
            rt.d2h_bcs(dst_base + piece_off[0], static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes, nullptr);
            for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.d2h_bcs(dst_base + piece_off[1] + o, d, n, nullptr); });
            rt.d2h_bcs(dst_base + piece_off[2], static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes, nullptr);
            for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) { rt.d2h_bcs(dst_base + piece_off[3] + o, d, n, nullptr); });
        } else {
            rt.d2h(dst_base + piece_off[0], static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes);
            for_small_parts(0, slot, [&](uint8_t* d, size_t o, size_t n) { rt.d2h(dst_base + piece_off[1] + o, d, n); });
            rt.d2h(dst_base + piece_off[2], static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes);
            for_small_parts(1, slot, [&](uint8_t* d, size_t o, size_t n) { rt.d2h(dst_base + piece_off[3] + o, d, n); });
        }
    }

    int alloc_host_slot_unprotected(const std::unordered_set<int>& protected_hslots) {
        if (!free_host_slots.empty()) {
            int h = free_host_slots.back();
            free_host_slots.pop_back();
            return h;
        }
        if (free_host_slots.empty() && exclusive && !disk_overflow)
            throw std::runtime_error("NemoChonk EXL3: no free RAM slot for an evicted expert (fail-closed)");
        for (auto rit = host_lru.rbegin(); rit != host_lru.rend(); ++rit) {
            int cand = host_map.at(*rit).first;
            if (protected_hslots.count(cand) == 0) {
                host_map.erase(*rit);
                host_lru.erase(std::next(rit).base());
                return cand;
            }
        }
        return -1;
    }

    // Scan the coldest tail of main VRAM LRU and pick the lowest-frequency unprotected victim (true LFU-LRU gate).
    int find_lfu_vram_victim(const std::unordered_set<int>& protected_vslots,
                             uint64_t* victim_key_out, uint32_t* victim_freq_out,
                             int window, int shape_slot) const {
        if (victim_key_out) *victim_key_out = UINT64_MAX;
        if (victim_freq_out) *victim_freq_out = UINT32_MAX;
        int best_slot = -1;
        uint64_t best_key = UINT64_MAX;
        uint32_t best_freq = UINT32_MAX;
        int scanned = 0;
        const auto& lru = variable ? variable->lru_by_rate[variable->host.at(shape_slot).key()] : vram_lru;
        for (auto rit = lru.rbegin(); rit != lru.rend() && scanned < window; ++rit) {
            int cand = vram_map.at(*rit).first;
            if (protected_vslots.count(cand) != 0) continue;
            auto fit = freq_map.find(*rit);
            const uint32_t cf = (fit != freq_map.end()) ? fit->second : 0u;
            if (best_slot < 0 || cf < best_freq) {
                best_slot = cand;
                best_key = *rit;
                best_freq = cf;
                if (best_freq <= 1u) break;
            }
            ++scanned;
        }
        if (victim_key_out) *victim_key_out = best_key;
        if (victim_freq_out) *victim_freq_out = best_freq;
        return best_slot;
    }

    int alloc_main_vram_slot(const std::unordered_set<int>& protected_vslots, uint64_t* evicted_key_out = nullptr,
                              int shape_slot = -1) {
        if (evicted_key_out) *evicted_key_out = UINT64_MAX;
        if (variable && shape_slot < 0) nc_exl3_fail("missing source rate for main VRAM slot");
        if ((int)vram_map.size() < main_slots) {
            return (int)vram_map.size();
        }
        uint64_t vkey = UINT64_MAX;
        uint32_t vfreq = UINT32_MAX;
        int cand = find_lfu_vram_victim(protected_vslots, &vkey, &vfreq, 32, shape_slot);
        if (cand >= 0 && vkey != UINT64_MAX) {
            auto vit = vram_map.find(vkey);
            if (vit != vram_map.end()) {
                if (evicted_key_out) *evicted_key_out = vkey;
                main_lru(cand).erase(vit->second.second);
                vram_map.erase(vit);
                return cand;
            }
        }
        // A variable main slot must match both projections. Never take
        // the shape-agnostic fallback, even when every peer is protected.
        if (variable) return -1;
        for (auto rit = vram_lru.rbegin(); rit != vram_lru.rend(); ++rit) {
            int c2 = vram_map.at(*rit).first;
            if (protected_vslots.count(c2) == 0) {
                if (evicted_key_out) *evicted_key_out = *rit;
                vram_map.erase(*rit);
                vram_lru.erase(std::next(rit).base());
                return c2;
            }
        }
        return -1;
    }

    // Two-wave hit-first decode/verify batch state (allows CCS Wave 0 VRAM hits to overlap O_DIRECT NVMe + BCS!).
    struct DecodeWaveState {
        struct RamHit { int e; uint64_t key; int hslot; };
        struct DiskMiss { int e; uint64_t key; int hslot; uint8_t* buf; bool padded; PieceHeads heads; };
        std::unordered_set<int> prot_vslots;
        std::unordered_set<int> prot_hslots;
        std::vector<RamHit> ram_hits;
        std::vector<RamHit> cpu_ram_hits;
        std::vector<DiskMiss> disk_misses;
        std::vector<DiskMiss> cpu_disk_hits;
        std::vector<int> promoted_hslots;
        int n_vram_hits = 0;
        bool used_tmp_stage = false;
        bool ram_bcs_started = false;
        bool has_w1 = false;
    };

    // Wave 0 setup: fills smap_w0 with Main-VRAM + Probation-VRAM hits AND immediately kicks off O_DIRECT NVMe reads!
    DecodeWaveState begin_decode_waves(int layer_tag, const std::vector<int>& unique_exps,
                                       const std::vector<ExpertDiskLoc>& disk_locs, int32_t* smap_w0) {
        DecodeWaveState st;
        for (int e : unique_exps) {
            const uint64_t key = make_key(layer_tag, e);
            // MTP layer (9999) executes 3x per verify round -> weight its frequency 3x so hot MTP experts pin in VRAM!
            freq_map[key] += (layer_tag == 9999 && !exclusive) ? 3u : 1u;
            auto vit = vram_map.find(key);
            if (vit != vram_map.end()) {
                touch_main(vit->second);
                smap_w0[e] = vit->second.first;
                st.prot_vslots.insert(vit->second.first);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto pit = prob_map.find(key);
            if (pit != prob_map.end() && slot_owner[(size_t)pit->second] == key) {
                smap_w0[e] = pit->second;
                st.prot_vslots.insert(pit->second);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto hit = host_map.find(key);
            if (hit != host_map.end()) {
                st.ram_hits.push_back({e, key, hit->second.first});
                st.prot_hslots.insert(hit->second.first);
            } else {
                st.disk_misses.push_back({e, key, -1, nullptr, false, {{0, 0, 0, 0}}});
            }
        }
        require_resident(st.disk_misses.size());
        std::vector<ReadJob> jobs;
        std::vector<NemoChonkExpertReadJob> ujobs;
        const bool do_uring = use_uring && uring_reader && uring_reader->active();
        if (do_uring) ujobs.reserve(st.disk_misses.size());
        else jobs.reserve(st.disk_misses.size());
        size_t tmp_cursor = 0;
        for (auto& dm : st.disk_misses) {
            if (host_slots > 0 && !host_chunks.empty()) {
                int hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (hs >= 0) {
                    dm.hslot = hs;
                    dm.buf = host_slot_ptr(hs);
                    dm.padded = true;
                    st.prot_hslots.insert(hs);
                }
            }
            if (!dm.buf) {
                if (prefill_stage[0] && (int)tmp_cursor < stripe_cap) {
                    dm.buf = prefill_stage[0] + tmp_cursor * host_slot_bytes;
                    dm.padded = true;
                } else {
                    if (tmp_read.size() < st.disk_misses.size() * expert_bytes) {
                        tmp_read.resize(st.disk_misses.size() * expert_bytes);
                    }
                    dm.buf = tmp_read.data() + tmp_cursor * expert_bytes;
                    dm.padded = false;
                }
                ++tmp_cursor;
                st.used_tmp_stage = true;
            }
            if (do_uring) {
                dm.heads = dm.padded ? loc_heads(disk_locs[(size_t)dm.e]) : PieceHeads{{0, 0, 0, 0}};
                if (dm.hslot >= 0) host_slot_heads[(size_t)dm.hslot] = dm.heads;
                ujobs.push_back(make_uring_job(disk_locs[(size_t)dm.e], dm.buf, dm.padded ? host_slot_bytes : expert_bytes, dm.padded));
            } else {
                dm.heads = {{0, 0, 0, 0}};
                if (dm.hslot >= 0) host_slot_heads[(size_t)dm.hslot] = dm.heads;
                jobs.push_back(make_read_job(disk_locs[(size_t)dm.e], dm.buf, dm.padded));
            }
        }
        if (do_uring) {
            if (!ujobs.empty()) uring_reader->submit_async(ujobs);
        } else if (!jobs.empty() && io_pool) {
            io_pool->submit(std::move(jobs));
        }
        return st;
    }

    int alloc_prob_slot_unprotected(const std::unordered_set<int>& prot_vslots) {
        for (int tries = 0; tries < prob_slots; ++tries) {
            int cand = main_slots + prob_cursor;
            prob_cursor = (prob_cursor + 1) % prob_slots;
            if (prot_vslots.count(cand) == 0) {
                uint64_t old_k = slot_owner[(size_t)cand];
                if (old_k != UINT64_MAX) {
                    auto pit = prob_map.find(old_k);
                    if (pit != prob_map.end() && pit->second == cand) prob_map.erase(pit);
                }
                return cand;
            }
        }
        return -1;
    }

    // Wave 1a (RAM hits -> BCS or AVX2 CPU-Cold): safe to invoke immediately after pre-mixer ev2 completes (previous block is 100% done
    // on IN_ORDER CCS, and st.prot_vslots protects all Wave 0 slots!), overlapping RAM BCS H2D with mixer + shared + Wave 0!
    void start_decode_ram_bcs(L0Runtime& rt, DecodeWaveState& st, int32_t* smap_w1, int M, bool cpu_cold = false) {
        if (st.ram_bcs_started || st.ram_hits.empty()) {
            st.ram_bcs_started = true;
            return;
        }
        st.ram_bcs_started = true;
        const uint32_t promote_thresh = (uint32_t)((dec_promote_override >= 0) ? dec_promote_override : (M > 1 ? 3 : 2));
        st.promoted_hslots.reserve(st.ram_hits.size());
        if (cpu_cold) st.cpu_ram_hits.reserve(st.ram_hits.size());
        for (const auto& rh : st.ram_hits) {
            const uint32_t f = freq_map[rh.key];
            const bool have_free_main = ((int)vram_map.size() < main_slots);
            bool want_promote = have_free_main;
            if (!want_promote && promote_thresh > 0 && f >= promote_thresh) {
                uint32_t vfreq = UINT32_MAX;
                int vslot = find_lfu_vram_victim(st.prot_vslots, nullptr, &vfreq, 32, rh.hslot);
                const uint32_t min_hot = vfreq + std::max<uint32_t>(4u, vfreq / 2u);
                want_promote = (vslot >= 0 && vfreq != UINT32_MAX && f >= min_hot);
            }
            if (exclusive && free_host_slots.empty()) want_promote = false;  // the evicted expert needs a RAM slot
            if (variable && want_promote && !variable->select_spare(variable->host.at(rh.hslot), free_host_slots))
                want_promote = false;
            if (cpu_cold && !want_promote) {
                // Hybrid CPU-Cold: evaluate non-promoted Tier-2 RAM expert directly in host DDR4 (~45 GB/s AVX2+FMA)
                // -> ZERO 11.5 MiB/expert PCIe H2D transfer and ZERO VRAM probation-slot thrash!
                st.cpu_ram_hits.push_back(rh);
                auto hit = host_map.find(rh.key);
                if (hit != host_map.end()) {
                    host_lru.erase(hit->second.second);
                    host_lru.push_front(rh.key);
                    hit->second.second = host_lru.begin();
                }
                ++hits_host;
                ++hits_cpu_cold;
                continue;
            }
            int slot = -1;
            if (!want_promote && prob_slots > 0) {
                slot = alloc_prob_slot_unprotected(st.prot_vslots);
            }
            if (slot >= main_slots) {
                st.has_w1 = true;
                h2d_expert_padded(rt, slot, host_slot_ptr(rh.hslot), host_slot_heads[(size_t)rh.hslot], use_bcs);
                slot_owner[(size_t)slot] = rh.key;
                prob_map[rh.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[rh.e] = slot;
                auto hit = host_map.find(rh.key);
                if (hit != host_map.end()) {
                    host_lru.erase(hit->second.second);
                    host_lru.push_front(rh.key);
                    hit->second.second = host_lru.begin();
                }
                ++hits_host;
                continue;
            }
            st.has_w1 = true;
            uint64_t victim_key = UINT64_MAX;
            if (variable && !want_promote) nc_exl3_fail("probation slots exhausted in variable-rate wave");
            slot = alloc_main_vram_slot(st.prot_vslots, &victim_key, rh.hslot);
            if (slot < 0) throw std::runtime_error("NemoChonk 3-tier main VRAM pool exhausted");
            if (victim_key != UINT64_MAX && host_slots > 0 && !host_chunks.empty()) {
                int dst_hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (dst_hs >= 0) {
                    demote_slot_to_host_padded(rt, slot, dst_hs, use_bcs);
                    host_lru.push_front(victim_key);
                    host_map[victim_key] = {dst_hs, host_lru.begin()};
                    st.prot_hslots.insert(dst_hs);
                    ++demotes_vram_to_ram;
                }
            }
            h2d_expert_padded(rt, slot, host_slot_ptr(rh.hslot), host_slot_heads[(size_t)rh.hslot], use_bcs);
            auto& lru = main_lru(slot);
            lru.push_front(rh.key);
            vram_map[rh.key] = {slot, lru.begin()};
            slot_owner[(size_t)slot] = rh.key;
            st.prot_vslots.insert(slot);
            smap_w1[rh.e] = slot;
            auto hit = host_map.find(rh.key);
            if (hit != host_map.end()) {
                host_lru.erase(hit->second.second);
                host_map.erase(hit);
                st.promoted_hslots.push_back(rh.hslot);
            }
            ++hits_host;
        }
    }

    // Wave 1b (runs while CCS computes Wave 0!): completes RAM BCS (if not started early) + waits for O_DIRECT NVMe reads!
    // When cpu_cold_disk=true and Main VRAM is full, disk_misses stay in pinned host RAM (L3 V-Cache hot right after io_uring!)
    // and execute on AVX2+FMA CPU-Cold -> ZERO BCS PCIe copy, ZERO probation VRAM thrash, ZERO Wave-1 GPU launch!
    bool finish_decode_waves(L0Runtime& rt, DecodeWaveState& st, int32_t* smap_w1, int M, bool cpu_cold_disk = false) {
        if (st.ram_hits.empty() && st.disk_misses.empty()) return false;
        if (!st.ram_bcs_started) {
            start_decode_ram_bcs(rt, st, smap_w1, M, cpu_cold_disk);
        }
        if (!st.disk_misses.empty()) {
            if (cpu_cold_disk) st.cpu_disk_hits.reserve(st.disk_misses.size());
            auto place_disk_miss = [&](const DecodeWaveState::DiskMiss& dm) {
                if (cpu_cold_disk && (int)vram_map.size() >= main_slots && dm.buf != nullptr) {
                    if (dm.hslot >= 0) {
                        host_lru.push_front(dm.key);
                        host_map[dm.key] = {dm.hslot, host_lru.begin()};
                    }
                    st.cpu_disk_hits.push_back(dm);
                    ++hits_disk;
                    ++hits_cpu_cold;
                    return;
                }
                st.has_w1 = true;
                int slot = -1;
                if ((int)vram_map.size() < main_slots) {
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                } else if (prob_slots > 0) {
                    slot = alloc_prob_slot_unprotected(st.prot_vslots);
                }
                if (slot < 0) {
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    if (slot < 0) throw std::runtime_error("NemoChonk 3-tier VRAM pool exhausted");
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                }
                if (dm.padded) h2d_expert_padded(rt, slot, dm.buf, dm.heads, use_bcs);
                else           h2d_expert(rt, slot, dm.buf, use_bcs);
                slot_owner[(size_t)slot] = dm.key;
                if (slot >= main_slots) prob_map[dm.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[dm.e] = slot;
                if (dm.hslot >= 0 && slot >= main_slots) {
                    host_lru.push_front(dm.key);
                    host_map[dm.key] = {dm.hslot, host_lru.begin()};
                } else if (dm.hslot >= 0) {
                    st.used_tmp_stage = true;
                    st.promoted_hslots.push_back(dm.hslot);
                }
                ++hits_disk;
            };
            const auto ti0 = std::chrono::steady_clock::now();
            if (use_uring && uring_reader && uring_reader->active()) {
                uring_reader->wait_async([&](size_t ji) {
                    place_disk_miss(st.disk_misses[ji]);
                });
                io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
            } else {
                if (io_pool) io_pool->wait();
                io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                for (const auto& dm : st.disk_misses) place_disk_miss(dm);
            }
        }
        if (st.has_w1) {
            const auto tb1 = std::chrono::steady_clock::now();
            if (use_bcs) {
                if (st.promoted_hslots.empty() && !st.used_tmp_stage && !env_flag_on("XE_NC_SYNC_BCS_DECODE")) {
                    ze_event_handle_t ev = rt.copy_event(8);
                    ze_check(zeCommandListAppendBarrier(rt.copy_cl_, ev, 0, nullptr), "Barrier(bcs,decode_w1)");
                    rt.ccs_wait(ev);
                    ze_check(zeCommandListAppendEventReset(rt.active_cl_, ev), "EventReset(ccs,decode_w1)");
                } else {
                    rt.sync_bcs();
                }
            } else if (st.used_tmp_stage || !st.promoted_hslots.empty()) rt.sync();
            bcs_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
        }
        for (int hs : st.promoted_hslots) free_host_slots.push_back(hs);
        return st.has_w1;
    }

    // Preload hottest VRAM + Pinned RAM experts from a saved .nchp hot-expert profile!
    void preload_hot_profile(L0Runtime& rt, const std::string& base_path, uint32_t dim, uint32_t num_experts,
                             int bb, int be, int ep_rk, int ep_sz,
                             const std::unordered_map<int, const std::vector<ExpertDiskLoc>*>& layer_disks) {
        if (base_path.empty()) return;
        const std::string spath = nemochonk_hot_profile_stage_path(base_path, bb, be, ep_rk, ep_sz);
        const auto entries = nemochonk_load_hot_profile(spath, dim, num_experts, bb, be);
        if (entries.empty()) return;

        const auto t0 = std::chrono::steady_clock::now();
        struct Target { uint64_t key; int ltag; int e; uint32_t freq; const ExpertDiskLoc* loc; };
        std::vector<Target> valid;
        valid.reserve(entries.size());
        for (const auto& en : entries) {
            const int ltag = (int)(uint32_t)(en.key >> 32);
            const int e = (int)(uint32_t)(en.key & 0xFFFFFFFFu);
            auto it = layer_disks.find(ltag);
            if (it == layer_disks.end() || e < 0 || (size_t)e >= it->second->size()) continue;
            const uint32_t eff_f = (ltag == 9999) ? (en.freq * 8u) : en.freq;
            valid.push_back({en.key, ltag, e, eff_f, &(*it->second)[(size_t)e]});
            // Cap seeded LFU frequencies so prefill/historical .nchp counts never freeze VRAM adaptation on new prompts!
            freq_map[en.key] = std::max(1u, std::min(eff_f, (ltag == 9999) ? 48u : 12u));
        }
        if (valid.empty()) return;
        std::sort(valid.begin(), valid.end(), [](const Target& a, const Target& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });

        const int want_vram = std::min<int>((int)valid.size(), main_slots);
        const int want_host = std::min<int>((int)valid.size() - want_vram,
                                            (host_usable_slots > 0 && !host_chunks.empty())
                                                ? std::min<int>(host_usable_slots, (int)free_host_slots.size()) : 0);

        // Sort VRAM targets in disk order for sequential 6.5 GB/s NVMe preload!
        std::vector<size_t> v_ord((size_t)want_vram);
        std::iota(v_ord.begin(), v_ord.end(), 0);
        std::sort(v_ord.begin(), v_ord.end(), [&](size_t a, size_t b) {
            const auto* la = valid[a].loc;
            const auto* lb = valid[b].loc;
            return (la->w1_fidx != lb->w1_fidx) ? (la->w1_fidx < lb->w1_fidx) : (la->w1_off < lb->w1_off);
        });
        const int batch_sz = std::max(1, (stripe_cap > 0) ? stripe_cap : 16);
        std::vector<uint8_t> fallback_stage;
        uint8_t* stage_buf = prefill_stage[0];
        const bool stage_padded = (stage_buf != nullptr);
        if (!stage_buf) {
            fallback_stage.resize((size_t)batch_sz * expert_bytes);
            stage_buf = fallback_stage.data();
        }
        int loaded_vram = 0;
        for (int i0 = 0; i0 < want_vram; i0 += batch_sz) {
            const int i1 = std::min(want_vram, i0 + batch_sz);
            const int cnt = i1 - i0;
            if (use_uring && uring_reader && uring_reader->active()) {
                std::vector<NemoChonkExpertReadJob> ujobs;
                ujobs.reserve((size_t)cnt);
                for (int k = 0; k < cnt; ++k) {
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    ujobs.push_back(make_uring_job(*valid[v_ord[(size_t)(i0 + k)]].loc, dst,
                                                   stage_padded ? host_slot_bytes : expert_bytes, stage_padded));
                }
                uring_reader->submit_async(ujobs);
                uring_reader->wait_async([&](size_t k) {
                    const auto& t = valid[v_ord[(size_t)(i0 + (int)k)]];
                    const int slot = (int)vram_map.size();
                    uint8_t* dst = stage_buf + k * (stage_padded ? host_slot_bytes : expert_bytes);
                    if (stage_padded) h2d_expert_padded(rt, slot, dst, loc_heads(*t.loc), use_bcs);
                    else              h2d_expert(rt, slot, dst, use_bcs);
                    vram_lru.push_back(t.key);
                    vram_map[t.key] = {slot, std::prev(vram_lru.end())};
                    slot_owner[(size_t)slot] = t.key;
                    ++loaded_vram;
                });
                if (use_bcs) rt.sync_bcs();
                else rt.sync();
            } else {
                std::vector<ReadJob> jobs;
                jobs.reserve((size_t)cnt);
                for (int k = 0; k < cnt; ++k) {
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    jobs.push_back(make_read_job(*valid[v_ord[(size_t)(i0 + k)]].loc, dst, stage_padded));
                }
                if (io_pool) { io_pool->submit(std::move(jobs)); io_pool->wait(); }
                for (int k = 0; k < cnt; ++k) {
                    const auto& t = valid[v_ord[(size_t)(i0 + k)]];
                    const int slot = (int)vram_map.size();
                    uint8_t* dst = stage_buf + (size_t)k * (stage_padded ? host_slot_bytes : expert_bytes);
                    if (stage_padded) h2d_expert_padded(rt, slot, dst, PieceHeads{{0, 0, 0, 0}}, false);
                    else              h2d_expert(rt, slot, dst, false);
                    vram_lru.push_back(t.key);
                    vram_map[t.key] = {slot, std::prev(vram_lru.end())};
                    slot_owner[(size_t)slot] = t.key;
                    ++loaded_vram;
                }
                rt.sync();
            }
        }
        if (use_bcs && loaded_vram > 0) rt.barrier();

        // Sort RAM targets in disk order and read directly into zero-copy padded pinned host_chunks!
        std::vector<size_t> h_ord((size_t)want_host);
        for (int k = 0; k < want_host; ++k) h_ord[(size_t)k] = (size_t)(want_vram + k);
        std::sort(h_ord.begin(), h_ord.end(), [&](size_t a, size_t b) {
            const auto* la = valid[a].loc;
            const auto* lb = valid[b].loc;
            return (la->w1_fidx != lb->w1_fidx) ? (la->w1_fidx < lb->w1_fidx) : (la->w1_off < lb->w1_off);
        });
        int loaded_host = 0;
        const int h_batch = 64;
        for (int i0 = 0; i0 < want_host; i0 += h_batch) {
            const int i1 = std::min(want_host, i0 + h_batch);
            std::vector<int> hslots;
            hslots.reserve((size_t)(i1 - i0));
            if (use_uring && uring_reader && uring_reader->active()) {
                std::vector<NemoChonkExpertReadJob> ujobs;
                ujobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    if (free_host_slots.size() <= 1) break;
                    int hs = free_host_slots.back();
                    free_host_slots.pop_back();
                    hslots.push_back(hs);
                    const auto& loc = *valid[h_ord[(size_t)i]].loc;
                    host_slot_heads[(size_t)hs] = loc_heads(loc);
                    ujobs.push_back(make_uring_job(loc, host_slot_ptr(hs), host_slot_bytes, true));
                }
                if (ujobs.empty()) break;
                uring_reader->submit_async(ujobs);
                uring_reader->wait_async(nullptr);
            } else {
                std::vector<ReadJob> jobs;
                jobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    if (free_host_slots.size() <= 1) break;
                    int hs = free_host_slots.back();
                    free_host_slots.pop_back();
                    hslots.push_back(hs);
                    host_slot_heads[(size_t)hs] = {{0, 0, 0, 0}};
                    jobs.push_back(make_read_job(*valid[h_ord[(size_t)i]].loc, host_slot_ptr(hs), true));
                }
                if (jobs.empty()) break;
                if (io_pool) { io_pool->submit(std::move(jobs)); io_pool->wait(); }
            }
            for (size_t k = 0; k < hslots.size(); ++k) {
                const auto& t = valid[h_ord[(size_t)i0 + k]];
                host_lru.push_back(t.key);
                host_map[t.key] = {hslots[k], std::prev(host_lru.end())};
                ++loaded_host;
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[nc-hot] stage %d..%d%s preloaded %d VRAM + %d RAM experts from %s in %.2f s\n",
                    bb, be, (ep_sz > 1 ? (std::string(" r") + std::to_string(ep_rk)).c_str() : ""),
                    loaded_vram, loaded_host, spath.c_str(), sec);
        std::fflush(stdout);
    }

    void save_hot_profile(const std::string& base_path, uint32_t dim, uint32_t num_experts,
                          int bb, int be, int ep_rk, int ep_sz) const {
        if (base_path.empty() || freq_map.empty()) return;
        const std::string spath = nemochonk_hot_profile_stage_path(base_path, bb, be, ep_rk, ep_sz);
        if (profile_counts.empty()) {
            (void)nemochonk_save_hot_profile(spath, dim, num_experts, bb, be, freq_map);
            return;
        }
        auto counts = freq_map;
        for (const auto& [key, v] : profile_counts) {
            uint32_t& c = counts[key];
            c = (uint32_t)std::min<uint64_t>(UINT32_MAX, (uint64_t)v.first + (c > v.second ? c - v.second : 0u));
        }
        (void)nemochonk_save_hot_profile(spath, dim, num_experts, bb, be, counts);
    }

    // Merges this pool's usage counts with the counts loaded from a .nchp profile / saved at exit.
    void append_hot_counts(std::unordered_map<uint64_t, uint32_t>& out) const {
        for (const auto& kv : freq_map) {
            uint64_t c = kv.second;
            auto pit = profile_counts.find(kv.first);
            if (pit != profile_counts.end() && kv.second > pit->second.second)
                c = (uint64_t)pit->second.first + (uint64_t)(kv.second - pit->second.second);
            uint32_t& dst = out[kv.first];
            dst = (uint32_t)std::max<uint64_t>(dst, std::min<uint64_t>(UINT32_MAX, c));
        }
    }
};

} // namespace

// ============================================================================================================
// NemoChonkModel::Impl
// ============================================================================================================

struct NemoChonkModel::Impl {
    std::unique_ptr<NcDFlash> dflash;
    float draft_floor = 0.f;
    const NcDFlashTree* active_tree = nullptr;
    uint32_t* tree_masks = nullptr;
    bool fast_verify = false;
    bool tight_verify_gather = false;
    float verify_gather_margin = 8.f;
    void* tree_masks_dev = nullptr;

    // Both fused GDP kernels take a null ancestry table for a chain. A
    // fork's host table remains available to tree_commit for compaction.
    void* verify_masks() const {
        return fast_verify ? (active_tree ? tree_masks_dev : nullptr) : tree_masks;
    }

    ze_kernel_handle_t k_tree_mask = nullptr, k_tree_dense = nullptr;
    ze_kernel_handle_t k_tree_mask_dev = nullptr, k_tree_dense_dev = nullptr;
    ze_kernel_handle_t k_tree_conv = nullptr, k_tree_recur = nullptr;
    ze_kernel_handle_t k_gdp_conv_ring_dev = nullptr, k_gdp_recur_ring_dev = nullptr;
    L0Runtime* rt = nullptr;
    NemoChonkConfig cfg;
    NemoChonkOptions opt;
    std::string model_dir;
    int bb = 0, be = 0;

    // Kernels
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_module_handle_t mod_xe2 = nullptr;
    ze_kernel_handle_t k_topk_s1 = nullptr;
    ze_kernel_handle_t k_topk_s2 = nullptr;
    ze_kernel_handle_t k_mass_s1 = nullptr;
    ze_kernel_handle_t k_mass_s2 = nullptr;
    ze_kernel_handle_t k_wide_init = nullptr;
    ze_kernel_handle_t k_wide_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write = nullptr;
    ze_kernel_handle_t k_wide_write_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write_ar_i8_read = nullptr;
    ze_kernel_handle_t k_wide_write_ar_i8_read2 = nullptr;
    ze_kernel_handle_t k_rmsnorm = nullptr;
    ze_kernel_handle_t k_layernorm = nullptr;
    ze_kernel_handle_t k_mtp_concat_rmsnorm = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm_nt = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm_nt_f32 = nullptr;
    ze_kernel_handle_t k_bf16_transpose_t = nullptr;
    ze_kernel_handle_t k_fp8_xmx_gemm = nullptr;
    ze_kernel_handle_t k_fp8_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_fp8_dequant_bf16_t = nullptr;
    ze_kernel_handle_t k_act_bf16_to_i8_g128 = nullptr;
    ze_kernel_handle_t k_fp8_dequant_i8_g128_t = nullptr;
    ze_kernel_handle_t k_i8_xmx_gemm_nt_g128 = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16 = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16_dyn = nullptr;
    ze_kernel_handle_t k_bf16_gemv = nullptr;
    ze_kernel_handle_t k_bf16_narrow_gemv_f32 = nullptr;
    ze_kernel_handle_t k_i8_row_gemv = nullptr;
    ze_kernel_handle_t k_q4_0_gemv = nullptr;
    ze_kernel_handle_t k_fp8_gemv = nullptr;
    ze_kernel_handle_t k_fp8_full[5]{};
    ze_kernel_handle_t k_fp8_narrow_gemv = nullptr;
    ze_kernel_handle_t k_fp8_smallk_gemv = nullptr;
    // M = 5..16 single-pass weight-sharing row-invariant twins (ndiff = 0 vs M = 1)
    ze_kernel_handle_t k_bf16_gemv_m16 = nullptr;
    ze_kernel_handle_t k_bf16_narrow_gemv_f32_m16 = nullptr;
    ze_kernel_handle_t k_i8_row_gemv_m16 = nullptr;
    ze_kernel_handle_t k_fp8_gemv_m16 = nullptr;
    ze_kernel_handle_t k_fp8_pair8 = nullptr;
    ze_kernel_handle_t k_fp8_narrow_gemv_m16 = nullptr;
    ze_kernel_handle_t k_fp8_smallk_gemv_m16 = nullptr;
    ze_kernel_handle_t k_moe_group_m16 = nullptr;
    bool have_m16_kernels() const {
        return k_bf16_gemv_m16 && k_bf16_narrow_gemv_f32_m16 && k_i8_row_gemv_m16 &&
               k_fp8_gemv_m16 && k_fp8_narrow_gemv_m16 && k_fp8_smallk_gemv_m16 && k_moe_group_m16;
    }
    ze_kernel_handle_t k_clamped_relu2 = nullptr;
    ze_kernel_handle_t k_gdp_conv_silu = nullptr;
    ze_kernel_handle_t k_gdp_conv_silu_prefill = nullptr;
    ze_kernel_handle_t k_gdp_conv_commit_ring = nullptr;
    ze_kernel_handle_t k_gdp_recur_h3 = nullptr;
    ze_kernel_handle_t k_gdp_wy_prep_c16 = nullptr;
    ze_kernel_handle_t k_gdp_wy_recur_c16 = nullptr;
    ze_kernel_handle_t k_gdp_gated_rmsnorm = nullptr;
    ze_kernel_handle_t k_router_topk = nullptr;
    ze_kernel_handle_t k_moe_w1_relu2 = nullptr;
    ze_kernel_handle_t k_moe_w2 = nullptr;
    ze_kernel_handle_t k_moe_group_small_m = nullptr;
    ze_kernel_handle_t k_moe_group_prefill_plan = nullptr;
    ze_kernel_handle_t k_moe_w1_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped_dyn = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_dyn = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_accum_f32 = nullptr;
    ze_kernel_handle_t k_moe_gather_i8_g32 = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped_i8 = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_i8 = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped_i8_accum_f32 = nullptr;
    ze_kernel_handle_t k_lat_f32_to_rmsnorm = nullptr;
    ze_kernel_handle_t k_moe_reduce_rmsnorm = nullptr;
    ze_kernel_handle_t k_ep2_latent_sum_rmsnorm = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_idx_k_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_q_quant_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8_bm = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_pair = nullptr, k_dsa_idx_score_triple = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_pair_slots = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8_xmx = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8_xmx_bm = nullptr;
    ze_kernel_handle_t k_dsa_topk_sorted = nullptr;
    ze_kernel_handle_t k_dsa_topk_blockmax = nullptr;
    ze_kernel_handle_t k_dsa_topk_blockmax_dec = nullptr;
    // Shared decode step of several slots (kernels/nemochonk_ops.cl *_slots; tests/test_nemochonk_slots_ocl_cpu.cpp).
    ze_kernel_handle_t k_gdp_conv_silu_slots = nullptr;
    ze_kernel_handle_t k_gdp_recur_h3_slots = nullptr;
    ze_kernel_handle_t k_gdp_conv_pair = nullptr;
    ze_kernel_handle_t k_gdp_recur_pair = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_fp8_slots = nullptr;
    ze_kernel_handle_t k_dsa_idx_k_store_fp8_slots = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8_slots = nullptr;
    ze_kernel_handle_t k_dsa_topk_sorted_slots = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_splitk_slots = nullptr;
    ze_kernel_handle_t k_dsa_topk_hist_wg = nullptr;
    ze_kernel_handle_t k_dsa_topk_pick = nullptr;
    ze_kernel_handle_t k_dsa_topk_wg_count = nullptr;
    ze_kernel_handle_t k_dsa_topk_wg_scatter = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx_v2 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx_m4 = nullptr;
    ze_kernel_handle_t k_dsa_kv_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_xmx_m4 = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_xmx = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_splitk = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_splitk = nullptr;
    ze_kernel_handle_t k_dsa_splitk_reduce = nullptr;
    ze_kernel_handle_t k_add_bf16 = nullptr;
    ze_kernel_handle_t k_argmax_s1 = nullptr;
    ze_kernel_handle_t k_argmax_s2 = nullptr;
    ze_kernel_handle_t k_argmax_s2_val = nullptr;
    ze_kernel_handle_t k_minp_gather = nullptr;
    ze_kernel_handle_t k_tp2_ar_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_add_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_latent_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_moe_reduce_ar_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_wide_write_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_wide_write_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_ar_mix_moe_wide_read = nullptr;
    ze_kernel_handle_t k_tp2_ar_pack_i8_p2p = nullptr;
    ze_kernel_handle_t k_tp2_ar_unpack_add_i8 = nullptr;
    ze_kernel_handle_t k_ep2_ar_pack_i8_p2p = nullptr;
    ze_kernel_handle_t k_ep2_ar_unpack_rmsnorm_i8 = nullptr;
    ze_kernel_handle_t k_tp2_barrier_peer = nullptr;
    ze_kernel_handle_t k_tp2_reduce_bf16 = nullptr;

    // EXL3 experts (qwen4_exl3.cl): input rotation, decode and prefill projections, wide-prefill accumulation.
    // Mixed-bit packs (native b6/b7 trunk + b12 MTP) keep one kernel set and one compact ExpertTierPool per
    // (bits1,bits2) pair instead of lossily recoding every expert to a single bitrate.
    bool x3 = false;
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
    std::vector<NcXeFitqMoeLayerSlab> xf_moe_slabs_;
    std::vector<XeFitqMoeMetaArena> xf_moe_meta_;
    std::vector<int> xf_moe_layer_tags_;
    std::vector<std::string> xf_moe_prefixes_;
    std::vector<std::vector<uint8_t>> xf_moe_host_;
    std::vector<std::vector<XeFitqV4SlabExpertMeta>> xf_moe_final_;
    std::vector<std::vector<uint16_t>> xf_moe_h_suh_;
    std::vector<std::vector<uint16_t>> xf_moe_h_svh_;
    std::vector<void*> xf_moe_d_payloads_;
    std::vector<size_t> xf_moe_d_payload_bytes_;
    std::vector<void*> xf_moe_d_suh_;
    std::vector<size_t> xf_moe_d_suh_bytes_;
    std::vector<void*> xf_moe_d_svh_;
    std::vector<size_t> xf_moe_d_svh_bytes_;
    std::vector<void*> xf_moe_d_meta_w1_;
    std::vector<void*> xf_moe_d_meta_w2_;
    std::vector<size_t> xf_moe_d_meta_bytes_;
    std::vector<void*> xf_moe_d_suh_w1_;
    std::vector<size_t> xf_moe_d_suh_w1_bytes_;
    std::vector<void*> xf_moe_d_svh_w1_;
    std::vector<size_t> xf_moe_d_svh_w1_bytes_;
    std::vector<void*> xf_moe_d_suh_w2_;
    std::vector<size_t> xf_moe_d_suh_w2_bytes_;
    std::vector<void*> xf_moe_d_svh_w2_;
    std::vector<size_t> xf_moe_d_svh_w2_bytes_;
    std::vector<int> xf_moe_eff_k_;
    std::vector<bool> xf_moe_w2d_;
    std::vector<bool> xf_moe_h128_out_;
    void* xf_moe_stage_ = nullptr;
    size_t xf_moe_stage_bytes_ = 0;
    void* xf_moe_x_ = nullptr;
    size_t xf_moe_x_bytes_ = 0;
    void* xf_moe_h_ = nullptr;
    size_t xf_moe_h_bytes_ = 0;
    void* xf_moe_y_ = nullptr;
    size_t xf_moe_y_bytes_ = 0;
    void* xf_moe_ptok_ = nullptr;
    size_t xf_moe_ptok_bytes_ = 0;
    void* xf_moe_a8_ = nullptr;
    size_t xf_moe_a8_bytes_ = 0;
    void* xf_moe_sx_ = nullptr;
    size_t xf_moe_sx_bytes_ = 0;
    void* xf_moe_id_smap_ = nullptr;
    size_t xf_moe_id_smap_bytes_ = 0;
    void* xf_moe_zero_idx_ = nullptr;
    size_t xf_moe_zero_idx_bytes_ = 0;
    int32_t* xf_moe_h_ids_ = nullptr;
    int32_t* xf_moe_h_ptok_ = nullptr;
    int xf_moe_pair_cap_ = 0;
    bool xf_moe_all_resident() const {
        if (xf_moe_slabs_.empty() || xf_moe_d_payloads_.size() != xf_moe_slabs_.size()) return false;
        for (size_t i = 0; i < xf_moe_slabs_.size(); ++i) {
            if (!xf_moe_d_payloads_[i] || !xf_moe_d_meta_w1_[i] || !xf_moe_d_meta_w2_[i]) return false;
        }
        return xefitq_kernels_.k_moe_grouped_m1_down != nullptr &&
               xefitq_kernels_.k_moe_bucket_actq_s8 != nullptr;
    }
    struct X3KernelSet {
        NcExl3ExpertLayout lay;
        ze_kernel_handle_t dec[2] = {nullptr, nullptr};
        ze_kernel_handle_t nc_up = nullptr;
        ze_kernel_handle_t nc_down_s1 = nullptr, nc_down = nullptr, nc_down_s4 = nullptr;
        ze_kernel_handle_t pre[2] = {nullptr, nullptr};
        ze_kernel_handle_t pre_raw[2] = {nullptr, nullptr};
        ze_kernel_handle_t pre_i8[2] = {nullptr, nullptr};
    };
    static int x3_bits_key(int b1, int b2) { return (b1 << 8) | b2; }
    static int x3_bits_key(const NcExl3ExpertLayout& y) { return x3_bits_key(y.bits1, y.bits2); }
    std::map<int, NcExl3ExpertLayout> x3_layouts;   // bit-pair key -> layout
    std::vector<NcExl3Rate> x3_variable_rates;     // only locally owned projections with variable addressing
    std::map<int, X3KernelSet> x3_kernels;          // bit-pair key -> kernels
    std::map<int, int> x3_layer_key;                // layer_tag -> bit-pair key
    std::map<int, std::unique_ptr<ExpertTierPool>> x3_tiers; // bit-pair key -> compact tier pool (tier path only)
    ze_kernel_handle_t k_x3_rot = nullptr;
    const X3KernelSet& x3_ks(const NcExl3ExpertLayout& y) const {
        auto it = x3_kernels.find(x3_bits_key(y));
        if (it == x3_kernels.end()) throw std::runtime_error("NemoChonk EXL3: no kernels loaded for this expert bitrate");
        return it->second;
    }
    ExpertTierPool& x3_pool(const NcExl3ExpertLayout& y) {
        auto it = x3_tiers.find(x3_bits_key(y));
        if (it == x3_tiers.end()) throw std::runtime_error("NemoChonk EXL3: no tier pool for this expert bitrate");
        return *it->second;
    }
    const ExpertTierPool& x3_pool(const NcExl3ExpertLayout& y) const {
        auto it = x3_tiers.find(x3_bits_key(y));
        if (it == x3_tiers.end()) throw std::runtime_error("NemoChonk EXL3: no tier pool for this expert bitrate");
        return *it->second;
    }
    ExpertTierPool& tier_for_moe(const MoeLayerWeights& moe) {
        return (x3 && !moe.resident) ? x3_pool(moe.x3_lay) : tier;
    }
    const ExpertTierPool& tier_for_moe(const MoeLayerWeights& moe) const {
        return (x3 && !moe.resident) ? x3_pool(moe.x3_lay) : tier;
    }
    void* s_x3_ids = nullptr;       // Two banks of pair slots, tile count, and optional per-tile up/down descriptors
    void* s_x3_asum = nullptr;      // [moe_subset_pairs_cap + 16] FP32: exact FP16 row sum for raw_t256 MoE prefill
    int32_t* x3_ids_pinned = nullptr;  // [2 banks][x3_ids_cap] I32 host staging, one bank per bank of tile descriptors
    int x3_ids_cap = 0;                // elements of ONE bank
    void* x3_dec_dev = nullptr;     // [2 waves][x3_wave_ints()] I32: pair slots, then the expert groups
    int32_t* x3_dec_pinned = nullptr;
    void* x3_dec_a = nullptr;       // [x3_dec_pairs, L] FP16 rotated decode input
    ze_kernel_handle_t k_x3_plan_small = nullptr, k_x3_plan_m16 = nullptr, k_x3_pair_slots = nullptr;
    ze_kernel_handle_t k_x3_expert_rot = nullptr, k_x3_expert_rot_wg = nullptr;
    ze_kernel_handle_t k_x3_expert_rot_asum = nullptr, k_x3_expert_rot_i8 = nullptr;
    static constexpr int kX3DecPairs = 64;
    static constexpr int kX3MaxPairs = 16 * 16;
    int x3_dec_pairs = kX3DecPairs;
    bool x3_wide_verify = false;
    int x3_wave_ints() const { return (x3_variable_rates.empty() ? 5 : 7) * x3_dec_pairs; }
    bool x3_verify_batch(int M) const {
        return x3_wide_verify && slot_step && M > kNemoChonkRowChunk && M <= opt.verify_rows;
    }
    bool x3_can_resident_small(int M) const {
        const int TK = cfg.num_experts_per_tok;
        const int P = M * TK;
        if (!k_x3_plan_small || !k_x3_expert_rot || M < 1 || TK > 16 || P > x3_dec_pairs) return false;
        if (M <= 8) return P <= (k_x3_plan_m16 ? 128 : 64);
        return (M <= 16) && (P <= 256) && (k_x3_plan_m16 != nullptr);
    }

    static const void* x3_suh(const ExpertTierPool& tp, int proj) { return proj ? tp.w2s_slab : tp.w1s_slab; }
    static const void* x3_svh(const ExpertTierPool& tp, int proj) {
        return static_cast<const uint8_t*>(x3_suh(tp, proj)) + (size_t)tp.num_slots * tp.small_head[proj];
    }

    void x3_launch_expert_rot(const void* x_bf16, const void* pair_row, const void* suh, const void* ids,
                              void* out_f16, int P, int K, int in_div, float clamp_scale, float inv_clamp_scale) {
        static const bool no_wg = env_flag_on("XE_NC_NO_X3_ROT_WG");
        const uint32_t n_blk = (uint32_t)P * (uint32_t)(K / 128);
        if (k_x3_expert_rot_wg && !no_wg && n_blk >= 128u) {
            const uint32_t n_wg = (n_blk + 15u) / 16u;
            rt->launch(k_x3_expert_rot_wg, n_wg, 1, 1, 256, 1, 1, x_bf16, pair_row, suh, ids, out_f16,
                       P, K, in_div, clamp_scale, inv_clamp_scale);
        } else {
            rt->launch(k_x3_expert_rot, (uint32_t)(K / 128), (uint32_t)P, 1, 16, 1, 1, x_bf16, pair_row, suh, ids, out_f16,
                       P, K, in_div, clamp_scale, inv_clamp_scale);
        }
    }

    // Both waves share the routing order. Each group reads its expert once per eight active rows.
    // exl3_mul1_moe_dec expects a bit per row and a nibble per routed index (one word per 8 rows).
    void x3_run_wave(const int32_t* host_ids, const int32_t* smap, int M, int wave, const MoeLayerWeights& moe) {
        ExpertTierPool& tp = tier_for_moe(moe);
        const X3KernelSet& ks = x3_ks(moe.x3_lay);
        const int TK = cfg.num_experts_per_tok, L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim, P = M * TK;
        if (P > x3_dec_pairs || M > 16 || TK > 16 || (M > 8 && !x3_verify_batch(M)))
            throw std::runtime_error("NemoChonk EXL3: too many decode pairs");
        const bool mixed = (bool)tp.variable;
        const int hi = (M > 8 || mixed) ? 1 : 0;
        const int id_words = (P + 15) & ~15;
        const size_t wave_offset = (size_t)wave * x3_wave_ints();
        int32_t* ids = x3_dec_pinned + wave_offset;
        int32_t* grp = ids + id_words;
        int gs = 0;
        int32_t ge[kX3MaxPairs];
        uint32_t gmask[kX3MaxPairs], gslot[2][kX3MaxPairs];
        for (int p = 0; p < P; ++p) {
            const int32_t e = host_ids[p];
            const int32_t sl = (e >= 0 && e < cfg.num_experts) ? smap[e] : -1;
            ids[p] = sl;
            if (sl < 0) continue;
            int u = 0;
            // The Nano kernel reduces four rows per group. Split repeated
            // experts in wider verification waves without changing pair IDs.
            while (u < gs && (ge[u] != sl || (mixed && std::popcount(gmask[u]) == 4))) ++u;
            if (u == gs) {
                ge[gs] = sl;
                gmask[gs] = gslot[0][gs] = gslot[1][gs] = 0;
                ++gs;
            }
            const int t = p / TK;
            gmask[u] |= 1u << t;
            gslot[t / 8][u] |= (uint32_t)(p - t * TK) << (4 * (t & 7));
        }
        if (gs == 0) return;
        for (int u = 0; u < gs; ++u) {
            grp[u] = ge[u];
            grp[gs + u] = (int32_t)gmask[u];
            grp[2 * gs + u] = (int32_t)gslot[0][u];
            if (hi) grp[3 * gs + u] = (int32_t)gslot[1][u];
            if (mixed) {
                grp[4 * gs + u] = tp.variable->descriptor(ge[u], 0);
                grp[5 * gs + u] = tp.variable->descriptor(ge[u], 1);
            }
        }
        uint8_t* dev = static_cast<uint8_t*>(x3_dec_dev) + wave_offset * 4;
        void* dids = dev;
        void* dgrp = dev + (size_t)id_words * 4;
        rt->h2d(dids, ids, (size_t)(id_words + (mixed ? 6 : 3 + hi) * gs) * 4);
        void* none = nullptr;
        const int E = tp.num_slots;
        if (k_x3_expert_rot) {
            x3_launch_expert_rot(s_moe_u, none, x3_suh(tp, 0), dids, x3_dec_a, P, L, TK, 0.0f, 0.0f);
        } else {
            rt->launch(k_x3_rot, (uint32_t)(L / 128), (uint32_t)P, 1, 16, 1, 1, s_moe_u, x3_suh(tp, 0), dids, none, x3_dec_a, P, L, E, TK);
        }
        if (mixed || (M <= 4 && ks.nc_up)) {
            rt->launch(ks.nc_up, (uint32_t)(I / 128), 1, (uint32_t)gs, 256, 1, 1,
                       x3_dec_a, tp.w1_slab, x3_svh(tp, 0), s_moe_h, dgrp, gs, TK);
        } else {
            rt->launch(ks.dec[0], (uint32_t)(I / 128), 1, (uint32_t)gs, 512, 1, 1, x3_dec_a, tp.w1_slab, x3_svh(tp, 0), s_moe_h,
                       x3_dec_a, tp.w1_slab, x3_svh(tp, 0), s_moe_h, dids, dgrp, P, I, L, E, TK, gs, hi, 1);
        }
        if (k_x3_expert_rot) {
            const float cs = cfg.squared_relu_tanh_clamp_scale;
            x3_launch_expert_rot(s_moe_h, none, x3_suh(tp, 1), dids, s_moe_h, P, I, 1, cs, 1.0f / cs);
        } else {
            x3_relu2(P);
            rt->launch(k_x3_rot, (uint32_t)(I / 128), (uint32_t)P, 1, 16, 1, 1, s_moe_h, x3_suh(tp, 1), dids, none, s_moe_h, P, I, E, 1);
        }
        // The narrow projection has just six output tiles per expert. Keep
        // more K partitions in flight for small or mostly cold waves.
        const int tiles = gs * (L / 128);
        const int splits = tiles <= 64 ? 4 : tiles <= 128 ? 2 : 1;
        const auto down = splits == 4 ? ks.nc_down_s4 : splits == 2 ? ks.nc_down : ks.nc_down_s1;
        if (mixed || (M <= 4 && down)) {
            rt->launch(down, (uint32_t)(L / 128), 1, (uint32_t)gs, 128 * splits, 1, 1,
                       s_moe_h, tp.w2_slab, x3_svh(tp, 1), s_moe_y, dgrp, gs, TK);
        } else {
            rt->launch(ks.dec[1], (uint32_t)(L / 128), 1, (uint32_t)gs, 512, 1, 1, s_moe_h, tp.w2_slab, x3_svh(tp, 1), s_moe_y,
                       s_moe_h, tp.w2_slab, x3_svh(tp, 1), s_moe_y, dids, dgrp, P, L, I, E, TK, gs, hi, 1);
        }
    }

    bool x3_has_resident_kernels() const { return k_x3_plan_small && k_x3_pair_slots && k_x3_expert_rot; }

    // Resident experts (one slab per layer), M <= 16: the GPU plans the expert groups, so the step has no host round trip
    // and can be recorded. Same projections and group order as x3_run_wave.
    void x3_run_resident_small(const MoeLayerWeights& moe, int M, int layer_tag) {
        const int E = moe.local_E, TK = cfg.num_experts_per_tok, L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim, P = M * TK;
        const auto& y = moe.x3_lay;
        const X3KernelSet& ks = x3_ks(y);
        if (!x3_can_resident_small(M)) throw std::runtime_error("NemoChonk EXL3: too many decode pairs");
        void* none = nullptr;
        const int hi = (M > 8) ? 1 : 0;
        const int id_words = (P + 15) & ~15;
        // One row with every expert on this GPU needs no plan: the slot is the expert id and every pair its own group.
        const bool plan = M > 1 || E != cfg.num_experts;
        void* ids = plan ? x3_dec_dev : s_moe_ids;
        void* grp = plan ? static_cast<uint8_t*>(x3_dec_dev) + (size_t)id_words * 4 : none;
        const void* svh1 = static_cast<const uint8_t*>(moe.w1_sc_u8) + (size_t)E * y.w1s_head;
        const void* svh2 = static_cast<const uint8_t*>(moe.w2_sc_u8) + (size_t)E * y.w2s_head;
        const float cs = cfg.squared_relu_tanh_clamp_scale;
        rt->ts_project(M, layer_tag, "moe_routed_exl3",
            [&] { return (size_t)TK * y.total() / (size_t)eff_ep_size(); },
            [&] {
                if (plan) {
                    if (hi) {
                        rt->launch(k_x3_plan_m16, 1, 1, 1, 256, 1, 1, s_moe_ids, moe.slot_map_dev, ids, grp, M, TK, cfg.num_experts);
                    } else {
                        const uint32_t plan_lsz = (k_x3_plan_m16 != nullptr) ? 128u : 64u;
                        rt->launch(k_x3_plan_small, 1, 1, 1, plan_lsz, 1, 1, s_moe_ids, moe.slot_map_dev, ids, grp, M, TK, cfg.num_experts);
                    }
                }
                x3_launch_expert_rot(s_moe_u, none, moe.w1_sc_u8, ids, x3_dec_a, P, L, TK, 0.0f, 0.0f);
                rt->launch(ks.dec[0], (uint32_t)(I / 128), 1, (uint32_t)P, 512, 1, 1, x3_dec_a, moe.w1_u8, svh1, s_moe_h,
                           x3_dec_a, moe.w1_u8, svh1, s_moe_h, ids, grp, P, I, L, E, TK, P, hi, 1);
                x3_launch_expert_rot(s_moe_h, none, moe.w2_sc_u8, ids, s_moe_h, P, I, 1, cs, 1.0f / cs);
                rt->launch(ks.dec[1], (uint32_t)(L / 128), 1, (uint32_t)P, 512, 1, 1, s_moe_h, moe.w2_u8, svh2, s_moe_y,
                           s_moe_h, moe.w2_u8, svh2, s_moe_y, ids, grp, P, L, I, E, TK, P, hi, 1);
            });
    }

    // Resident experts, prompt rows: grouping, gather and both projections without host synchronisation.
    void x3_run_resident_grouped(const MoeLayerWeights& moe, int M) {
        const int E = moe.local_E, TK = cfg.num_experts_per_tok, L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim, P = M * TK;
        const auto& y = moe.x3_lay;
        const X3KernelSet& ks = x3_ks(y);
        const uint32_t max_tiles = (uint32_t)std::min(P, (P + 127) / 128 + E);
        void* n_tiles = static_cast<uint8_t*>(s_moe_tile_cnt) + sizeof(int32_t);
        void* none = nullptr;
        const void* svh1 = static_cast<const uint8_t*>(moe.w1_sc_u8) + (size_t)E * y.w1s_head;
        const void* svh2 = static_cast<const uint8_t*>(moe.w2_sc_u8) + (size_t)E * y.w2s_head;
        const float cs = cfg.squared_relu_tanh_clamp_scale;
        rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1, s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk,
                   s_moe_tile_cnt, M, TK, cfg.num_experts, E);
        rt->launch(k_x3_pair_slots, (uint32_t)((P + 255) / 256), 1, 1, 256, 1, 1, s_moe_ids, moe.slot_map_dev, s_moe_pmk,
                   s_moe_tile_cnt, s_x3_ids, P);
        const bool use_i8_w1 = env_flag_on("XE_NC_X3_I8_PRE") && k_x3_expert_rot_i8 != nullptr &&
                               ks.pre_i8[0] != nullptr && s_x3_asum != nullptr &&
                               (L % 128 == 0) && (I % 128 == 0);
        const bool use_raw = (k_x3_expert_rot_asum != nullptr && ks.pre_raw[0] != nullptr && ks.pre_raw[1] != nullptr &&
                              s_x3_asum != nullptr && (I % 256 == 0) && (L % 256 == 0) && !env_flag_on("XE_NC_NO_X3_RAW_PRE"));
        if (use_i8_w1) {
            const size_t sx_off = ((size_t)P * (size_t)L + 255ULL) & ~255ULL;
            void* s_u_sx = static_cast<uint8_t*>(s_moe_u_sorted) + sx_off;
            rt->launch(k_x3_expert_rot_i8, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_u, s_moe_ptok, moe.w1_sc_u8, s_x3_ids,
                       s_moe_u_sorted, s_u_sx, s_x3_asum, P, L, 1, 0.0f, 0.0f);
            rt->launch(ks.pre_i8[0], max_tiles * (uint32_t)(I / 128), 1, 1, 128, 1, 1, s_moe_u_sorted, s_u_sx, s_x3_asum,
                       moe.w1_u8, svh1, none, s_moe_tiles, n_tiles, s_moe_h, P, I, L, E, 1);
            if (use_raw) {
                rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_h, none, moe.w2_sc_u8, s_x3_ids,
                           s_moe_h, s_x3_asum, P, I, 1, cs, 1.0f / cs);
                rt->launch(ks.pre_raw[1], max_tiles * (uint32_t)(L / 256), 1, 1, 256, 1, 1, s_moe_h, s_x3_asum,
                           moe.w2_u8, svh2, s_moe_pmk, s_moe_tiles, n_tiles, none, none, s_moe_y, none, P, L, I, E, 1);
            } else {
                x3_launch_expert_rot(s_moe_h, none, moe.w2_sc_u8, s_x3_ids, s_moe_h, P, I, 1, cs, 1.0f / cs);
                rt->launch(ks.pre[1], max_tiles * (uint32_t)(L / 128), 1, 1, 128, 1, 1, s_moe_h, moe.w2_u8, svh2, s_moe_pmk,
                           s_moe_tiles, n_tiles, s_moe_y, P, L, I, E, 1);
            }
        } else if (use_raw) {
            rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_u, s_moe_ptok, moe.w1_sc_u8, s_x3_ids,
                       s_moe_u_sorted, s_x3_asum, P, L, 1, 0.0f, 0.0f);
            rt->launch(ks.pre_raw[0], max_tiles * (uint32_t)(I / 256), 1, 1, 256, 1, 1, s_moe_u_sorted, s_x3_asum,
                       moe.w1_u8, svh1, none, s_moe_tiles, n_tiles, none, none, s_moe_h, none, P, I, L, E, 1);
            rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_h, none, moe.w2_sc_u8, s_x3_ids,
                       s_moe_h, s_x3_asum, P, I, 1, cs, 1.0f / cs);
            rt->launch(ks.pre_raw[1], max_tiles * (uint32_t)(L / 256), 1, 1, 256, 1, 1, s_moe_h, s_x3_asum,
                       moe.w2_u8, svh2, s_moe_pmk, s_moe_tiles, n_tiles, none, none, s_moe_y, none, P, L, I, E, 1);
        } else {
            x3_launch_expert_rot(s_moe_u, s_moe_ptok, moe.w1_sc_u8, s_x3_ids, s_moe_u_sorted, P, L, 1, 0.0f, 0.0f);
            rt->launch(ks.pre[0], max_tiles * (uint32_t)(I / 128), 1, 1, 128, 1, 1, s_moe_u_sorted, moe.w1_u8, svh1, none,
                       s_moe_tiles, n_tiles, s_moe_h, P, I, L, E, 1);
            x3_launch_expert_rot(s_moe_h, none, moe.w2_sc_u8, s_x3_ids, s_moe_h, P, I, 1, cs, 1.0f / cs);
            rt->launch(ks.pre[1], max_tiles * (uint32_t)(L / 128), 1, 1, 128, 1, 1, s_moe_h, moe.w2_u8, svh2, s_moe_pmk,
                       s_moe_tiles, n_tiles, s_moe_y, P, L, I, E, 1);
        }
    }

    void x3_relu2(int P) {
        const int64_t tot = (int64_t)P * cfg.expert_hidden_dim;
        rt->launch(k_clamped_relu2, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1, s_moe_h, s_moe_h, tot,
                   cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
    }

    // Prompt rows: when k_x3_expert_rot is present, fuses gather (src_u + pair_tok) and clamped_relu2 into the
    // input rotations; otherwise uses s_moe_u_sorted + k_x3_rot. `tiles` (slot, first pair, <= 128 pairs) is already
    // on the device in s_moe_tiles. perm = sorted pair -> output row in original routing order.
    void x3_run_tiles(const int32_t* tiles, int n_tiles, int P, void* perm, void* output, int tiles_bank,
                      const MoeLayerWeights& moe, void* src_u = nullptr, void* pair_tok = nullptr) {
        ExpertTierPool& tp = tier_for_moe(moe);
        const X3KernelSet& ks = x3_ks(moe.x3_lay);
        const int L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim, E = tp.num_slots;
        const int words = P + 1 + (tp.variable ? 2 * n_tiles : 0);
        if (words > x3_ids_cap) nc_exl3_fail("pair batch exceeds its buffer");
        // Async prefill lets two stripes coexist. Double-buffer BOTH host and device ID banks by tiles_bank
        // so the completion event guarding a bank of tile descriptors also guards that bank's EXL3 ID upload.
        int32_t* host_ids = x3_ids_pinned + (size_t)tiles_bank * x3_ids_cap;
        void* dev_ids = static_cast<uint8_t*>(s_x3_ids) + (size_t)tiles_bank * (size_t)x3_ids_cap * sizeof(int32_t);
        for (int t = 0; t < n_tiles; ++t) {
            for (int k = 0; k < tiles[3 * t + 2]; ++k) host_ids[tiles[3 * t + 1] + k] = tiles[3 * t];
        }
        host_ids[P] = n_tiles;
        if (tp.variable) {
            for (int t = 0; t < n_tiles; ++t) {
                host_ids[P + 1 + t * 2] = tp.variable->descriptor(tiles[3 * t], 0);
                host_ids[P + 2 + t * 2] = tp.variable->descriptor(tiles[3 * t], 1);
            }
        }
        rt->h2d(dev_ids, host_ids, (size_t)words * sizeof(int32_t));
        void* nt = static_cast<uint8_t*>(dev_ids) + (size_t)P * 4;
        void* none = nullptr;
        const bool use_i8_w1 = env_flag_on("XE_NC_X3_I8_PRE") && src_u != nullptr && pair_tok != nullptr &&
                               k_x3_expert_rot_i8 != nullptr && ks.pre_i8[0] != nullptr &&
                               s_x3_asum != nullptr && (L % 128 == 0) && (I % 128 == 0);
        const bool use_raw = (k_x3_expert_rot_asum != nullptr && ks.pre_raw[0] != nullptr && ks.pre_raw[1] != nullptr &&
                              s_x3_asum != nullptr && (I % 256 == 0) && (L % 256 == 0) && !env_flag_on("XE_NC_NO_X3_RAW_PRE"));
        if (tp.variable && !use_raw) nc_exl3_fail("variable-rate prefill requires the raw FP16 kernel");
        if (use_i8_w1) {
            const size_t sx_off = ((size_t)P * (size_t)L + 255ULL) & ~255ULL;
            void* s_u_sx = static_cast<uint8_t*>(s_moe_u_sorted) + sx_off;
            rt->launch(k_x3_expert_rot_i8, (uint32_t)P, 1, 1, 256, 1, 1, src_u, pair_tok, x3_suh(tp, 0), dev_ids,
                       s_moe_u_sorted, s_u_sx, s_x3_asum, P, L, 1, 0.0f, 0.0f);
            rt->launch(ks.pre_i8[0], (uint32_t)(n_tiles * (I / 128)), 1, 1, 128, 1, 1, s_moe_u_sorted, s_u_sx, s_x3_asum,
                       tp.w1_slab, x3_svh(tp, 0), none, s_moe_tiles, nt, s_moe_h, P, I, L, E, 1);
            const float cs = cfg.squared_relu_tanh_clamp_scale;
            if (use_raw) {
                rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_h, none, x3_suh(tp, 1), dev_ids,
                           s_moe_h, s_x3_asum, P, I, 1, cs, 1.0f / cs);
                rt->launch(ks.pre_raw[1], (uint32_t)(n_tiles * (L / 256)), 1, 1, 256, 1, 1, s_moe_h, s_x3_asum,
                           tp.w2_slab, x3_svh(tp, 1), perm, s_moe_tiles, nt, none, none, output, none, P, L, I, E, 1);
            } else {
                x3_launch_expert_rot(s_moe_h, none, x3_suh(tp, 1), dev_ids, s_moe_h, P, I, 1, cs, 1.0f / cs);
                rt->launch(ks.pre[1], (uint32_t)(n_tiles * (L / 128)), 1, 1, 128, 1, 1, s_moe_h, tp.w2_slab, x3_svh(tp, 1), perm,
                           s_moe_tiles, nt, output, P, L, I, E, 1);
            }
            return;
        }
        if (use_raw) {
            void* u_in = (src_u != nullptr && pair_tok != nullptr) ? src_u : s_moe_u_sorted;
            void* p_row = (src_u != nullptr && pair_tok != nullptr) ? pair_tok : none;
            rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, u_in, p_row, x3_suh(tp, 0), dev_ids,
                       s_moe_u_sorted, s_x3_asum, P, L, 1, 0.0f, 0.0f);
            rt->launch(ks.pre_raw[0], (uint32_t)(n_tiles * (I / 256)), 1, 1, 256, 1, 1, s_moe_u_sorted, s_x3_asum,
                       tp.w1_slab, x3_svh(tp, 0), none, s_moe_tiles, nt, none, none, s_moe_h, none, P, I, L, E, 1);
            const float cs = cfg.squared_relu_tanh_clamp_scale;
            rt->launch(k_x3_expert_rot_asum, (uint32_t)P, 1, 1, 256, 1, 1, s_moe_h, none, x3_suh(tp, 1), dev_ids,
                       s_moe_h, s_x3_asum, P, I, 1, cs, 1.0f / cs);
            rt->launch(ks.pre_raw[1], (uint32_t)(n_tiles * (L / 256)), 1, 1, 256, 1, 1, s_moe_h, s_x3_asum,
                       tp.w2_slab, x3_svh(tp, 1), perm, s_moe_tiles, nt, none, none, output, none, P, L, I, E, 1);
            return;
        }
        // The rotation writes exactly the 128 columns it has read, so it can run in place.
        if (k_x3_expert_rot && src_u != nullptr && pair_tok != nullptr) {
            x3_launch_expert_rot(src_u, pair_tok, x3_suh(tp, 0), dev_ids, s_moe_u_sorted, P, L, 1, 0.0f, 0.0f);
        } else {
            if (src_u != nullptr && pair_tok != nullptr) {
                rt->launch(k_moe_gather_bf16, (uint32_t)P, 1, 1, 256, 1, 1, src_u, pair_tok, s_moe_u_sorted, L);
            }
            rt->launch(k_x3_rot, (uint32_t)(L / 128), (uint32_t)P, 1, 16, 1, 1, s_moe_u_sorted, x3_suh(tp, 0), dev_ids, none,
                       s_moe_u_sorted, P, L, E, 1);
        }
        rt->launch(ks.pre[0], (uint32_t)(n_tiles * (I / 128)), 1, 1, 128, 1, 1, s_moe_u_sorted, tp.w1_slab, x3_svh(tp, 0), none,
                   s_moe_tiles, nt, s_moe_h, P, I, L, E, 1);
        if (k_x3_expert_rot) {
            const float cs = cfg.squared_relu_tanh_clamp_scale;
            x3_launch_expert_rot(s_moe_h, none, x3_suh(tp, 1), dev_ids, s_moe_h, P, I, 1, cs, 1.0f / cs);
        } else {
            x3_relu2(P);
            rt->launch(k_x3_rot, (uint32_t)(I / 128), (uint32_t)P, 1, 16, 1, 1, s_moe_h, x3_suh(tp, 1), dev_ids, none, s_moe_h, P, I, E, 1);
        }
        rt->launch(ks.pre[1], (uint32_t)(n_tiles * (L / 128)), 1, 1, 128, 1, 1, s_moe_h, tp.w2_slab, x3_svh(tp, 1), perm,
                   s_moe_tiles, nt, output, P, L, I, E, 1);
    }
    bool any_tier_active() const {
        if (tier.active) return true;
        for (const auto& kv : x3_tiers) if (kv.second && kv.second->active) return true;
        return false;
    }
    bool any_tier_use_bcs() const {
        if (tier.active && tier.use_bcs) return true;
        for (const auto& kv : x3_tiers) if (kv.second && kv.second->use_bcs) return true;
        return false;
    }
    bool any_tier_uring() const {
        if (tier.use_uring && tier.uring_reader && tier.uring_reader->active()) return true;
        for (const auto& kv : x3_tiers)
            if (kv.second && kv.second->use_uring && kv.second->uring_reader && kv.second->uring_reader->active()) return true;
        return false;
    }
    uint64_t tier_hits_vram_total() const {
        uint64_t v = tier.hits_vram;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->hits_vram;
        return v;
    }
    uint64_t tier_hits_host_total() const {
        uint64_t v = tier.hits_host;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->hits_host;
        return v;
    }
    uint64_t tier_hits_disk_total() const {
        uint64_t v = tier.hits_disk;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->hits_disk;
        return v;
    }
    uint64_t tier_demotes_total() const {
        uint64_t v = tier.demotes_vram_to_ram;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->demotes_vram_to_ram;
        return v;
    }
    double tier_bcs_sync_ms_total() const {
        double v = tier.active ? tier.bcs_sync_ms : 0.0;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->bcs_sync_ms;
        return v;
    }
    double tier_io_wait_ms_total() const {
        double v = tier.active ? tier.io_wait_ms : 0.0;
        for (const auto& kv : x3_tiers) if (kv.second) v += kv.second->io_wait_ms;
        return v;
    }
    void release_tier_pool(ExpertTierPool& t) {
        if (t.io_pool) t.io_pool.reset();
        t.uring_reader.reset();
        if (t.prefill_stage[0] && rt) rt->free_host(t.prefill_stage[0]);
        if (t.prefill_stage[1] && rt) rt->free_host(t.prefill_stage[1]);
        t.prefill_stage[0] = t.prefill_stage[1] = nullptr;
        for (uint8_t* ch : t.host_chunks) {
            if (ch && rt) rt->free_host(ch);
        }
        t.host_chunks.clear();
        if (t.d_demote_stage && rt) rt->free_device(t.d_demote_stage, t.expert_bytes);
        t.d_demote_stage = nullptr;
    }

    // Decode specializations share the general kernels' numerical contract.
    // Older packs are usable, but a missing specialization must be visible at load time.
    ze_kernel_handle_t decode_variant(ze_module_handle_t mod, const char* name) const {
        auto kernel = rt->try_get_kernel(mod, name);
        if (!kernel) {
            std::fprintf(stderr, "[nemochonk] missing %s, using general decode for affected shapes. "
                                 "Rebuild the kernel pack to enable this variant.\n", name);
        }
        return kernel;
    }

    void x3_load_kernels();
    ze_kernel_handle_t k_x3_head_rot = nullptr, k_x3_head_dec = nullptr;
    ze_kernel_handle_t k_x3_proj_rot = nullptr, k_x3_proj_dec = nullptr;
    bool draft_proj_check = false;
    void* x3_head_a = nullptr;  // [16, K] FP16 rotated input of the output head
    void x3_load_experts(SafetensorsStore& st, bool with_mtp);
    void x3_load_experts_resident(SafetensorsStore& st, bool with_mtp);

    int tp_size() const { return std::max(1, opt.tp_size); }
    int tp_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : 0; }
    int eff_ep_size() const { return std::max(opt.ep_size, tp_size()); }
    int eff_ep_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank; }
    int local_gdp_hv() const { return cfg.gdp_n_v_heads / tp_size(); }
    int local_gdp_qkv() const { return cfg.gdp_conv_channels() / tp_size(); }
    int local_gdp_out() const { return cfg.gdp_out_dim() / tp_size(); }
    int local_dsa_heads() const { return cfg.n_heads / tp_size(); }
    int local_hd() const { return cfg.hidden_dim / tp_size(); }
    int local_shared_i() const { return cfg.expert_hidden_dim / tp_size(); }
    int local_lat_k() const { return cfg.expert_latent_dim / tp_size(); }
    int local_vocab() const { return cfg.vocab_size / tp_size(); }
    int vocab_off() const { return tp_rank() * local_vocab(); }

    // Embeddings (shared host RAM across stages!) + final norm / readout / lm_head
    std::shared_ptr<std::vector<uint16_t>> tok_emb_host_ptr; // [vocab, dim] BF16 (shared across TP2/PP2 stages!)
    // Per-position input-embedding overrides (vision [IMG] rows), sorted by pos; empty outside multimodal prefill.
    std::vector<NemoChonkEmbedSpan> emb_overrides;

    // Overwrite rows of a host [M, dim] BF16 embedding block covering absolute positions [start_pos, start_pos + M).
    void apply_embed_overrides(uint16_t* dst, int start_pos, int M) const {
        if (emb_overrides.empty() || start_pos < 0) return;
        const size_t D = (size_t)cfg.dim;
        const int end = start_pos + M;
        for (const auto& sp : emb_overrides) {
            const int lo = std::max(sp.pos, start_pos);
            const int hi = std::min(sp.pos + sp.count, end);
            if (lo >= hi) continue;
            std::memcpy(dst + (size_t)(lo - start_pos) * D,
                        sp.rows_bf16 + (size_t)(lo - sp.pos) * D,
                        (size_t)(hi - lo) * D * sizeof(uint16_t));
        }
    }
    void* final_read_logit = nullptr;   // [3] BF16
    void* final_norm_w = nullptr;       // [dim] BF16
    DevLinear lm_head;                  // [vocab, dim] BF16 or INT8 (last stage, rank 0 in EP=2)
    DevLinear lm_head_mtp_i4;           // [vocab, dim] Q4_0 group-32 MTP-only shadow head (226 MiB/GPU on Nano, ndiff=0!)

    std::vector<BlockRuntime> blocks;
    MtpRuntime mtp;
    ExpertTierPool tier;

    // Scratch buffers (resized dynamically for prefill chunks, sized for kMaxVerify initially)
    int scratch_rows = 0;
    void* s_emb = nullptr;              // [M, dim] BF16
    void* s_streams = nullptr;          // [M, 3*dim] BF16
    void* s_streams_alt = nullptr;      // [M, 3*dim] BF16 (double-buffered BCS wide prefill)
    void* s_x = nullptr;                // [M, dim] BF16
    void* s_sc_x = nullptr;             // [M, dim] BF16 (pre-mixer shortcut MoE input)
    void* s_mixer_out = nullptr;        // [M, dim] BF16
    void* s_ffn_out = nullptr;          // [M, dim] BF16
    void* s_shared_out = nullptr;       // [M, dim] BF16
    void* s_gdp_qkvg = nullptr;         // [M, Q+K+V+O] BF16
    void* s_gdp_conv = nullptr;         // [M, Q+K+V] BF16
    void* s_gdp_db = nullptr;           // [M, Hv*4] BF16
    void* s_gdp_o = nullptr;            // [M, O] BF16
    void* s_wy_w = nullptr;             // [Hv, n_chunks, 48, 128] BF16 (chunkwise WY XMX GDP prefill)
    void* s_wy_u = nullptr;             // [Hv, n_chunks, 48, 64] BF16
    void* s_wy_kd = nullptr;            // [Hv, n_chunks, 128, 48] BF16
    void* s_wy_qd = nullptr;            // [Hv, n_chunks, 16, 128] BF16
    void* s_wy_qk = nullptr;            // [Hv, n_chunks, 16, 48] BF16
    void* s_wy_gend = nullptr;          // [Hv, n_chunks] F32
    void* s_dsa_qkv = nullptr;          // [M, H*256+512] BF16
    void* s_dsa_attn = nullptr;         // [M, H*256] BF16
    void* s_idx_q_in = nullptr;         // [M, dim] BF16
    void* s_idx_q = nullptr;            // [M, H_idx*128] BF16
    void* s_idx_kw = nullptr;           // [M, 128 + H_idx] BF16
    void* s_idx_q_fp8 = nullptr;        // [M, H_idx*128] U8
    void* s_idx_w_sc = nullptr;         // [M, H_idx] F32
    void* s_idx_scores = nullptr;       // [M, max_seq] F32
    void* s_idx_bmax = nullptr;         // [idx_bmax_cap_elems] F32 (8-key causal block max for 2-stage exact top-k)
    void* s_idx_topk = nullptr;         // [M, dsa_topk] I32
    void* s_idx_hist = nullptr;         // [16, 2048] U32 (multi-WG parallel radix top-k histogram, kept zeroed)
    void* s_idx_meta = nullptr;         // [16, 8] U32
    void* s_idx_wg_cnt = nullptr;       // [16, 32, 2] I32
    void* s_dense_h = nullptr;          // [M, hidden_dim] BF16
    void* s_moe_logits = nullptr;       // [M, E] F32
    void* s_moe_ids = nullptr;          // [M, top_k] I32
    void* s_moe_w = nullptr;            // [M, top_k] F32
    void* s_moe_u = nullptr;            // [M, L] BF16
    void* s_moe_u_sorted = nullptr;     // [M * top_k, L] contiguous BF16 for 2D-block-read MXFP4 prefill
    void* s_moe_h = nullptr;            // [M * top_k, I] BF16
    void* s_moe_y = nullptr;            // [M * top_k, L] BF16
    void* s_w_bf16 = nullptr;           // [s_w_bf16_elems] BF16 L2-strip dequant scratch for FP8 prefill
    size_t s_w_bf16_elems = 0;
    int32_t* moe_ids_pinned = nullptr;
    int32_t* moe_tiles_pinned = nullptr;
    int32_t* moe_ptok_pinned = nullptr;
    int32_t* moe_pmk_pinned = nullptr;
    int32_t* moe_tiles_pinned_b1 = nullptr;
    int32_t* moe_ptok_pinned_b1 = nullptr;
    int32_t* moe_pmk_pinned_b1 = nullptr;
    int32_t* moe_smap_pinned[2] = {nullptr, nullptr};
    void* s_moe_smap_w1 = nullptr;
    std::unique_ptr<NcCpuColdPool> cpu_cold_pool;
    uint16_t* moe_u_pinned = nullptr;
    uint16_t* moe_y_cpu_pinned[2] = {nullptr, nullptr};
    int cpu_cold_bank = 0;
    bool cpu_cold_enabled = false;
    int moe_pinned_cap = 0;
    size_t moe_subset_pairs_cap = 0;
    int idx_score_rows_cap = 32;
    size_t idx_bmax_cap_elems = 0;
    static constexpr int kSplitKMaxM = 64;
    static constexpr int kSplitKChunk = 32;
    void* s_dsa_part_max = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_sum = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_out = nullptr;     // [kSplitKMaxM, H, max_splits, 256] F32
    void* s_moe_tiles = nullptr;        // [M * top_k * 3] I32 (grouped prefill/verify tiles)
    void* s_moe_ptok = nullptr;         // [M * top_k] I32
    void* s_moe_pmk = nullptr;          // [M * top_k] I32
    void* s_moe_tile_cnt = nullptr;     // [1] I32 (GPU-side small-M tile count)
    void* s_moe_lat_f32 = nullptr;      // [M, L] F32
    void* s_moe_lat_bf16 = nullptr;     // [M, L] BF16
    void* s_wide_u = nullptr;           // [wide_cap_rows, L] BF16 (s_moe_y for EXL3, phase_arena otherwise)
    void* s_wide_lat_f32 = nullptr;     // [wide_cap_rows, L] F32  (aliased inside phase_arena!)
    void* s_wide_w = nullptr;           // [wide_cap_rows, TK] F32 (aliased inside phase_arena!)
    void* s_wide_y = nullptr;           // EXL3 [wide_cap_rows, TK, L] BF16, in router order
    void* s_wide_ids = nullptr;         // EXL3 [wide_cap_rows, TK] I32
    int   wide_cap_rows = 0;
    void* s_shared_h = nullptr;         // [M, I] BF16
    void* s_mtp_cat = nullptr;          // [M, 2*D] BF16
    void* s_mtp_x = nullptr;            // [M, D] BF16
    void* s_mtp_res = nullptr;          // [M, D] BF16
    void* s_logits = nullptr;           // [M_logits, vocab] F32
    void* s_argmax_v = nullptr;         // [M_logits, 256] F32
    void* s_argmax_i = nullptr;         // [M_logits, 256] I32
    void* s_argmax_tok = nullptr;       // [M_logits] I32
    void* s_argmax_val = nullptr;       // [M_logits] F32
    void* s_topk_pv = nullptr;          // [M_logits, 128 * 64] F32
    void* s_topk_pi = nullptr;          // [M_logits, 128 * 64] I32
    void* s_topk_ov = nullptr;          // [M_logits, 64] F32
    void* s_topk_oi = nullptr;          // [M_logits, 64] I32
    void* s_minp_cnt = nullptr;         // [M_logits] I32
    float* topk_val_pinned = nullptr;   // [kMaxVerify, 64] F32 pinned host readback
    int*   topk_idx_pinned = nullptr;   // [kMaxVerify, 64] I32 pinned host readback
    float* mass_pinned = nullptr;       // [kMaxVerify, 2] F32 pinned host (softmax mass, NaN flag)
    int*   minp_cnt_pinned = nullptr;   // [kMaxVerify] I32 pinned host readback
    int*   argmax_tok_pinned = nullptr; // [kMaxVerify] I32 pinned host readback
    float* argmax_val_pinned = nullptr; // [kMaxVerify] F32 pinned host readback
    void* emb_pinned_host = nullptr;    // [kMaxVerify, D] BF16 pinned host staging for zero-sync decode embed
    void* emb_prefill_pinned[2] = {nullptr, nullptr}; // [kTpArMaxRows, D] BF16 double-buffered pinned host staging for zero-stall prefill embed
    bool  emb_prefill_busy[2] = {false, false};
    int   emb_prefill_slot = 0;
    std::vector<std::pair<void*, size_t>> scratch_allocs;
    bool scratch_frozen = false;  // several slots: allocated once at load for the worst forward, never regrown
    bool tier_all_vram = false;   // every local routed expert is loaded in VRAM (EXL3 preloads; not a capacity check)
    bool wide_sweep_enabled() const {
        const NcWideReduce red = !x3 ? NcWideReduce::Atomic
                                     : (eff_ep_size() > 1 ? NcWideReduce::None : NcWideReduce::Ordered);
        return nc_wide_sweep_enabled(any_tier_active(), tier_all_vram, opt.slots, env_flag_on("XE_NC_NO_WIDE_PREFILL"),
                                     env_flag_on("XE_NC_WIDE_PREFILL"), red);
    }
    size_t scratch_bytes() const {
        size_t b = 0;
        for (const auto& p : scratch_allocs) b += p.second;
        return b;
    }

    // P2P stage link & EP-2/TP-2 peer buffers (separate in/out events so 4x/8x PP chains support full GPU-Direct P2P!)
    NemoChonkModel* next_stage = nullptr;
    ze_event_handle_t in_link_ready = nullptr;
    ze_event_handle_t in_link_free = nullptr;
    ze_event_handle_t out_link_ready = nullptr;
    ze_event_handle_t out_link_free = nullptr;
    void* link_inbox_dev = nullptr;
    size_t link_inbox_bytes = 0;

    static constexpr int kTpArMaxRows = 6144;
    size_t tp_slot_bytes = 0;
    void* tp_recv_dev = nullptr;        // [2 * tp_slot_bytes] peer-written double-buffered recv
    void* tp_pack_local_dev = nullptr;  // [tp_slot_bytes] local INT8 pack buffer for hardware DMA P2P copy!
    void* tp_flags_dev = nullptr;       // [64 B] peer-written uint32[2] epoch flags
    void* tp_sync_dev = nullptr;        // [128 B] local [0]=epoch, [8]=arrival, [16]=err
    void* tp_peer_bufs_dev = nullptr;   // [2 * uint64] P2P: both ranks' tp_recv_dev; --tp 2 host relay: see tp2_fused()
    void* tp_peer_flags_dev = nullptr;  // [2 * uint64]
    void* tp_host_buf = nullptr;        // [tp_slot_bytes] host-USM relay for XE_TP_NO_P2P=1
    uint32_t tp_epoch = 0;

    // A longer verification window is restricted to a single sequence on one device.
    int gdp_slots() const { return opt.rollback ? std::max(GdpWeights::kStateRingSlots, opt.verify_rows + 1) : 1; }

    // --tp 2 host relay through the fused P2P kernels' arithmetic (default; XE_NC_TP_RELAY_UNFUSED=1 restores the
    // separate relay kernels, whose reductions run in another order).
    bool tp2_relay_fused() const {
        return tp_size() > 1 && opt.ep_peer != nullptr && !opt.ep_peer->p2p &&
               !env_flag_on("XE_NC_TP_RELAY_UNFUSED");
    }
    // One fused --tp 2 collective. P2P: one launch that exchanges through the peer's memory. Host relay: phase 1 of the
    // same kernel writes this rank's contribution to its outbox, the host swaps the two contributions, phase 2 finishes
    // with the peer's one: the same arithmetic, so XE_TP_NO_P2P=1 and P2P give the same bits. The kernels take
    // rank | (mode << 8). In relay mode nothing advances their epoch (sync[0] stays 0), so they use slot 1 of tp_recv_dev:
    // its first half receives the peer's contribution, its second half is the outbox (tp_peer_bufs_dev[peer] points half a
    // slot further). A contribution has at most kDsv41EpSmallMaxRows rows, far below half a slot, so the relay needs no
    // device memory beyond what P2P takes.
    // Both ranks must run the same collectives in the same order. Each rank decides on its own whether its experts fit in
    // VRAM, so the relay takes the single-barrier block only when both do; else both keep the two separate exchanges.
    bool tp2_single_barrier_ok() const {
        return opt.ep_peer->p2p || (opt.ep_peer->experts_resident[0] && opt.ep_peer->experts_resident[1]);
    }
    size_t tp2_relay_outbox_off() const { return tp_slot_bytes / 2; }
    template <class Launch>
    void tp2_fused(int rank, size_t contrib_bytes, Launch&& launch) {
        Dsv41EpPeer* peer = opt.ep_peer;
        if (peer->p2p) {
            ++tp_epoch;
            launch(rank);
            return;
        }
        if (contrib_bytes > tp2_relay_outbox_off()) throw std::logic_error("NemoChonk: relay contribution exceeds its slot");
        uint8_t* inbox = static_cast<uint8_t*>(tp_recv_dev) + tp_slot_bytes;
        launch(rank | (1 << 8));
        rt->d2h(tp_host_buf, inbox + tp2_relay_outbox_off(), contrib_bytes);
        rt->sync();
        peer->host_barrier(2);
        rt->h2d(inbox, peer->rank_host[1 - rank], contrib_bytes);
        launch(rank | (2 << 8));
        rt->sync();
        peer->host_barrier(2);  // the peer has read our host buffer before either rank writes it again
    }

    int cur_pos = 0;
    int bak_pos = 0;
    int verify_len = 0;
    int gdp_cur_slot = 0;
    bool bak_valid = false;
    bool verify_pending_commit = false;
    bool using_fp8_dense = false;
    float last_argmax_v = -std::numeric_limits<float>::infinity();
    uint64_t weight_vram_bytes = 0;
    uint64_t kv_vram_bytes = 0;

    // Recorded L0 command-list replay state (100% resident decode/verify + MTP step -> 1 submit instead of ~650 launches!)
    int32_t* pos_pinned_host = nullptr; // [4] pinned host: {start_pos, seq_len, -1, -1}
    void*    dev_pos_buf = nullptr;     // [4] int32 VRAM: [0..1] live replay pos, [2..3] {-1,-1} sentinel
    void*    dev_null_pos_buf = nullptr;// dev_pos_buf + 8 ({-1, -1}, always non-null for Level Zero!)
    void*    active_pos_dev = nullptr;  // non-null while recording a replay command list
    bool     imm_dirty = true;          // true if immediate cmdlist_ has un-synced work before queue_ replay
    std::unordered_map<uint64_t, ze_command_list_handle_t> fwd_replay_cache;
    std::unordered_map<uint64_t, ze_command_list_handle_t> mtp_replay_cache;

    void clear_replay_cache() {
        if (rt && (!fwd_replay_cache.empty() || !mtp_replay_cache.empty())) {
            rt->sync_queue();
            for (auto& kv : fwd_replay_cache) rt->destroy_recorded(kv.second);
            for (auto& kv : mtp_replay_cache) rt->destroy_recorded(kv.second);
        }
        fwd_replay_cache.clear();
        mtp_replay_cache.clear();
    }

    // --- sequence slots -------------------------------------------------------------------------------------------
    // Everything that belongs to one sequence. The active slot's values live in blocks[] / mtp / the fields above;
    // activate_slot() swaps them, so the forward paths need no slot argument.
    struct SeqState {
        std::vector<std::array<void*, 5>> blk; // [s_state, conv_ring, kv_cache, idx_k_fp8, idx_k_sc]
        std::array<void*, 5> mtp_p{};          // [kv_cache, idx_k_fp8, idx_k_sc, recent_h_dev, mtp_h_cur_dev]
        int cur_pos = 0, bak_pos = 0, verify_len = 0, gdp_cur_slot = 0;
        bool bak_valid = false, verify_pending_commit = false;
        int recent_h_start = 0, recent_h_count = 0, synced_pos = 0, synced_pos_bak = 0;
    };
    std::vector<SeqState> seqs;
    int active_seq = 0;
    // Shared steps and long speculative verification must keep the same reduction order as serial decode.
    bool slot_step = false;
    struct SlotStepScope {
        bool& flag;
        bool previous;
        explicit SlotStepScope(bool& f, bool enable = true) : flag(f), previous(f) { if (enable) flag = true; }
        ~SlotStepScope() { flag = previous; }
        SlotStepScope(const SlotStepScope&) = delete;
        SlotStepScope& operator=(const SlotStepScope&) = delete;
    };
    // Device tables of the *_slots kernels. slot_tab_dev: [block][kSlotTabKinds][slots] base pointers of every slot's
    // GDP state ring, conv ring, DSA KV, indexer keys and key scales (fixed after alloc_slots: each slot owns its
    // allocation or virtual KV range, so slots are not contiguous). slot_rows_dev: [3][kMaxVerify] int32 per step
    // (slot, position, live GDP ring entry of every row), uploaded from slot_rows_pinned.
    static constexpr int kSlotTabKinds = 5;
    void* slot_tab_dev = nullptr;
    size_t slot_tab_bytes = 0;
    void* slot_rows_dev = nullptr;
    int32_t* slot_rows_pinned = nullptr;
    bool slot_kernels_step = false;  // this shared step runs GDP/DSA through the *_slots kernels
    bool slot_dsa_step = false;      // DSA can also batch distinct positions in the same slot
    int slot_rows_max_seq = 0;       // largest (position + 1) of the step's rows
    void* slot_tab(int bi, int kind) const {
        return static_cast<uint8_t*>(slot_tab_dev) + ((size_t)bi * kSlotTabKinds + (size_t)kind) * (size_t)opt.slots * 8ULL;
    }
    void* slot_rows_part(int part) const {
        return static_cast<uint8_t*>(slot_rows_dev) + (size_t)part * (size_t)kMaxVerify * sizeof(int32_t);
    }
    bool have_slot_kernels() const {
        return k_gdp_conv_silu_slots && k_gdp_recur_h3_slots && k_dsa_kv_store_fp8_slots && k_dsa_idx_k_store_fp8_slots &&
               k_dsa_idx_score_fp8_slots && k_dsa_topk_sorted_slots && k_dsa_attn_fp8_splitk_slots;
    }
    // Builds the slot pointer table once every slot's state exists. The table never changes afterwards.
    void build_slot_tables() {
        slot_tab_bytes = blocks.size() * (size_t)kSlotTabKinds * (size_t)opt.slots * 8ULL;
        std::vector<uint64_t> tab(blocks.size() * (size_t)kSlotTabKinds * (size_t)opt.slots, 0ULL);
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            for (int sl = 0; sl < opt.slots; ++sl) {
                const auto& q = seqs[(size_t)sl].blk[bi];
                for (int k = 0; k < kSlotTabKinds; ++k) {
                    tab[(bi * kSlotTabKinds + (size_t)k) * (size_t)opt.slots + (size_t)sl] = (uint64_t)(uintptr_t)q[(size_t)k];
                }
            }
        }
        slot_tab_dev = rt->alloc_device(slot_tab_bytes);
        slot_rows_dev = rt->alloc_device(3ULL * kMaxVerify * sizeof(int32_t));
        slot_rows_pinned = static_cast<int32_t*>(rt->alloc_host(3ULL * kMaxVerify * sizeof(int32_t), 4096));
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->h2d(slot_tab_dev, tab.data(), slot_tab_bytes);
        rt->sync();
    }

    void seq_store(SeqState& q) const {
        q.blk.resize(blocks.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            const auto& b = blocks[i];
            q.blk[i] = {b.gdp.s_state, b.gdp.conv_ring, b.dsa.kv_cache, b.dsa.idx_k_fp8, b.dsa.idx_k_sc};
        }
        q.mtp_p = {mtp.dsa.kv_cache, mtp.dsa.idx_k_fp8, mtp.dsa.idx_k_sc, mtp.recent_h_dev, mtp.mtp_h_cur_dev};
        q.cur_pos = cur_pos;
        q.bak_pos = bak_pos;
        q.verify_len = verify_len;
        q.gdp_cur_slot = gdp_cur_slot;
        q.bak_valid = bak_valid;
        q.verify_pending_commit = verify_pending_commit;
        q.recent_h_start = mtp.recent_h_start;
        q.recent_h_count = mtp.recent_h_count;
        q.synced_pos = mtp.synced_pos;
        q.synced_pos_bak = mtp.synced_pos_bak;
    }
    void seq_load(const SeqState& q) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            auto& b = blocks[i];
            b.gdp.s_state = q.blk[i][0];
            b.gdp.conv_ring = q.blk[i][1];
            b.dsa.kv_cache = q.blk[i][2];
            b.dsa.idx_k_fp8 = q.blk[i][3];
            b.dsa.idx_k_sc = q.blk[i][4];
        }
        mtp.dsa.kv_cache = q.mtp_p[0];
        mtp.dsa.idx_k_fp8 = q.mtp_p[1];
        mtp.dsa.idx_k_sc = q.mtp_p[2];
        mtp.recent_h_dev = q.mtp_p[3];
        mtp.mtp_h_cur_dev = q.mtp_p[4];
        cur_pos = q.cur_pos;
        bak_pos = q.bak_pos;
        verify_len = q.verify_len;
        gdp_cur_slot = q.gdp_cur_slot;
        bak_valid = q.bak_valid;
        verify_pending_commit = q.verify_pending_commit;
        mtp.recent_h_start = q.recent_h_start;
        mtp.recent_h_count = q.recent_h_count;
        mtp.synced_pos = q.synced_pos;
        mtp.synced_pos_bak = q.synced_pos_bak;
    }
    void activate_slot(int slot) {
        if (slot == active_seq) return;
        if (slot < 0 || slot >= (int)seqs.size()) throw std::runtime_error("NemoChonk: no such sequence slot");
        seq_store(seqs[(size_t)active_seq]);
        seq_load(seqs[(size_t)slot]);
        active_seq = slot;
    }
    // One decode step for several sequences: linear layers, experts and head run on all rows together, recurrent state,
    // KV cache and attention per sequence.
    void forward_slots(const std::vector<NemoChonkSlotRow>& rows, std::vector<NemoChonkTopKRow>& out_rows) {
        if (rows.empty() || (int)rows.size() > kNemoChonkSlotRowsMax || seqs.size() < 2) {
            throw std::runtime_error("NemoChonk: shared step needs 1.." + std::to_string(kNemoChonkSlotRowsMax) +
                                     " rows and several slots");
        }
        std::vector<int32_t> toks;
        int top = 0;
        uint32_t used = 0;
        bool has_drafts = false;
        seq_store(seqs[(size_t)active_seq]);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            if (i > 0 && rows[i - 1].slot == r.slot) {  // a draft after the slot's pending token
                has_drafts = true;
                SeqState& q = seqs[(size_t)r.slot];
                if (!opt.rollback || r.pos != rows[i - 1].pos + 1) {
                    throw std::runtime_error("NemoChonk: shared step got an invalid draft row");
                }
                if (q.verify_len == 0) {
                    q.bak_pos = q.cur_pos;
                    q.bak_valid = q.verify_pending_commit = true;
                    q.synced_pos_bak = q.synced_pos;
                    q.verify_len = 1;
                }
                if (++q.verify_len > GdpWeights::kVerifySnapCap) throw std::runtime_error("NemoChonk: too many draft rows");
                kv_need(r.slot, r.pos + 1);
                toks.push_back(r.token);
                top = std::max(top, r.pos);
                continue;
            }
            if (r.slot < 0 || r.slot >= (int)seqs.size() || (used & (1u << r.slot)) || r.pos < 1) {
                throw std::runtime_error("NemoChonk: shared step got an invalid row");
            }
            used |= 1u << r.slot;
            SeqState& q = seqs[(size_t)r.slot];
            if (q.verify_pending_commit) {
                if (opt.rollback && q.bak_valid && q.verify_len > 0) {
                    q.gdp_cur_slot = (q.gdp_cur_slot + q.verify_len) % GdpWeights::kStateRingSlots;
                }
                q.verify_pending_commit = q.bak_valid = false;
            }
            q.verify_len = 0;
            if (q.cur_pos != r.pos) throw std::runtime_error("NemoChonk: shared step is out of step with its sequence");
            kv_need(r.slot, r.pos + 1);
            toks.push_back(r.token);
            top = std::max(top, r.pos);
        }
        const int M = (int)rows.size();
        const int max_sl = top + 1;  // DSA uses the real maximum, not the forward-stage allocation bound.
        if (top + M > opt.max_seq_len) top = opt.max_seq_len - M;  // only a bound here, every row has its own position
        // Only single-token steps support the original in-place GDP and full replay.
        // For drafts, store all K/V rows before scoring. Each query's position
        // bounds both index selection and attention, including rejected drafts.
        struct KernelsStepScope {
            bool& in_place;
            bool& dsa;
            ~KernelsStepScope() { in_place = dsa = false; }
        } kernels_scope{slot_kernels_step, slot_dsa_step};
        const bool slot_tables = slot_tab_dev && have_slot_kernels() && cfg.dsa_fp8_kv_cache &&
                                 !env_flag_on("XE_NC_SLOTS_PER_ROW");
        slot_kernels_step = !has_drafts && slot_tables;
        slot_dsa_step = slot_kernels_step ||
                        (slot_tables && has_drafts && M <= kNemoChonkRowChunk && M <= idx_score_rows_cap &&
                         k_dsa_idx_score_pair_slots && (max_sl <= cfg.dsa_topk * 8 || decode_radix(M, max_sl)) &&
                         !env_flag_on("XE_NC_NO_PAIR_DSA"));
        if (slot_dsa_step) {
            if (imm_dirty || !nc_env_default_on("XE_NC_GRAPH_REPLAY") || env_flag_on("XE_NC_NO_SLOT_REPLAY")) {
                rt->sync(); // the previous immediate upload of slot_rows_pinned is done before overwriting
                imm_dirty = false;
            }
            slot_rows_max_seq = max_sl;
            for (int i = 0; i < M; ++i) {
                const SeqState& q = seqs[(size_t)rows[(size_t)i].slot];
                slot_rows_pinned[i] = rows[(size_t)i].slot;
                slot_rows_pinned[kMaxVerify + i] = rows[(size_t)i].pos;
                slot_rows_pinned[2 * kMaxVerify + i] = q.gdp_cur_slot;
            }
            // rt->h2d(slot_rows_dev, slot_rows_pinned, ...) is issued inside forward_stage so replay records it.
        }
        SlotStepScope step_scope(slot_step);
        forward_stage(toks, top, nullptr, nullptr, /*all_logits=*/true, false, nullptr, OutputMode::TopK, nullptr, nullptr,
                      &out_rows, &rows);
        seq_load(seqs[(size_t)active_seq]);
    }
    // --- shared KV memory of the slots ------------------------------------------------------------------------------
    // With several slots every slot keeps all its KV arrays in one virtual range (NcKvLayout) that reserves addresses
    // for the full context but gets memory only for the tokens it holds, from one pool for all slots. The memory saved
    // holds experts; one range per slot rounds up to whole pages once, not once per array.
    struct KvSlot {
        int id = -1;
        uint8_t* va = nullptr;
    };
    NcKvLayout kv_lay;
    std::vector<KvSlot> kv_slots;                 // per slot; empty = one device array per KV array
    std::vector<int> kv_mapped;                   // per slot: tokens with memory
    int kv_pool_tokens = 0;
    std::function<bool()> kv_make_room;           // frees memory of an idle slot; false when there is none

    // Array index in the layout: three per DSA block (KV rows, indexer keys, key scales), then MTP's three.
    static constexpr int kKvRows = 0, kKvIdxK = 1, kKvIdxSc = 2;
    int kv_arr(int dsa_idx, int part) const { return 3 * dsa_idx + part; }
    int kv_arr_mtp(int part) const { return 3 * cfg.num_dsa_layers + part; }

    void kv_pool_init(bool with_mtp) {
        if (opt.slots < 2) return;
        const size_t T = (size_t)opt.max_seq_len;
        size_t pool = T + (size_t)(opt.slots - 1) * 32768ULL;
        if (const char* ev = std::getenv("XE_NC_KV_POOL_TOKENS")) pool = (size_t)std::max(0, std::atoi(ev));
        kv_pool_tokens = (int)std::clamp(pool, T, T * (size_t)opt.slots);
        std::vector<uint64_t> rows;
        for (const auto& b : cfg.blocks) {
            if (b.is_gdp) continue;
            if ((int)rows.size() != 3 * b.dsa_idx) throw std::logic_error("NemoChonk: DSA blocks out of order");
            rows.push_back(cfg.dsa_fp8_kv_cache ? 528ULL : 1024ULL);
            rows.push_back(b.has_indexer ? 128ULL : 0ULL);
            rows.push_back(b.has_indexer ? sizeof(float) : 0ULL);
        }
        if (with_mtp) {
            rows.push_back(cfg.mtp_dsa_fp8_kv_cache ? 528ULL : 1024ULL);
            rows.push_back(128ULL);
            rows.push_back(sizeof(float));
        }
        kv_lay = nc_kv_layout(rows);
        if (!rt->vmem_init(nc_kv_pool_bytes((uint64_t)kv_pool_tokens, kv_lay, opt.slots, 2ULL << 20))) {
            throw std::runtime_error("NemoChonk: the driver refused the shared KV memory of the slots");
        }
        kv_slots.resize((size_t)opt.slots);
        for (auto& k : kv_slots) {
            void* va = nullptr;
            k.id = rt->vmem_reserve(kv_lay.bytes_for(opt.max_seq_len), &va);
            k.va = static_cast<uint8_t*>(va);
        }
        kv_mapped.assign((size_t)opt.slots, 0);
    }
    // KV array `arr` (kv_arr / kv_arr_mtp) of `slot`, `row_bytes` per token; *blk = its bytes per 128-row block.
    void* kv_alloc(size_t row_bytes, int slot, int arr, uint32_t* blk) {
        if (kv_slots.empty()) {
            const size_t bytes = (size_t)opt.max_seq_len * row_bytes;
            kv_vram_bytes += bytes;
            *blk = (uint32_t)(row_bytes * (size_t)kNcKvBlockTokens);
            return rt->alloc_device(bytes);
        }
        if (arr < 0 || (size_t)arr >= kv_lay.row.size() || kv_lay.row[(size_t)arr] != row_bytes) {
            throw std::logic_error("NemoChonk: KV array outside the slots' layout");
        }
        *blk = (uint32_t)kv_lay.block;
        return kv_slots[(size_t)slot].va + kv_lay.off[(size_t)arr];
    }
    // Takes the whole pool from the driver once, so that the expert tier is sized around it and growth cannot fail later.
    void kv_pool_fill() {
        if (kv_slots.empty()) return;
        const size_t full = kv_lay.bytes_for(opt.max_seq_len);
        for (auto& k : kv_slots) {
            const size_t page = rt->vmem_chunk_bytes();
            const size_t want = std::min(rt->vmem_available_chunks(), (full + page - 1) / page);
            if (want > 0 && !rt->vmem_ensure_mapped(k.id, std::min(want * page, full))) {
                throw std::runtime_error("NemoChonk: not enough VRAM for the shared KV memory" + rt->vmem_last_failure());
            }
        }
        kv_vram_bytes += rt->vmem_physical_chunks() * rt->vmem_chunk_bytes();
        for (int s = 0; s < (int)kv_slots.size(); ++s) kv_release(s);
    }
    void kv_release(int slot) {
        if (kv_slots.empty()) return;
        rt->sync();
        // A failed trim can already have unmapped a suffix. Force the next
        // admission to check the real mapping even when the driver throws.
        kv_mapped[(size_t)slot] = 0;
        (void)rt->vmem_trim(kv_slots[(size_t)slot].id, 0);
    }
    bool kv_fits(int slot, int tokens) {
        if (kv_slots.empty() || tokens <= kv_mapped[(size_t)slot]) return true;
        auto grow = [&](int want) {
            if (!rt->vmem_ensure_mapped(kv_slots[(size_t)slot].id, kv_lay.bytes_for(want))) return false;
            kv_mapped[(size_t)slot] = want;
            return true;
        };
        return grow(std::min(opt.max_seq_len, ((tokens + 4095) / 4096) * 4096)) || grow(std::min(opt.max_seq_len, tokens));
    }
    // Before a forward that writes positions below `tokens` (and the drafts right behind them).
    void kv_need(int slot, int tokens) {
        if (kv_slots.empty()) return;
        tokens = std::min(opt.max_seq_len, tokens + 16);
        while (!kv_fits(slot, tokens)) {
            if (!kv_make_room || !kv_make_room()) {
                throw std::runtime_error("NemoChonk: the shared KV memory (" + std::to_string(kv_pool_tokens) +
                                         " tokens for all requests) is used up" + rt->vmem_last_failure());
            }
        }
    }

    // Called once after the first slot's state exists and before the expert tier takes the remaining VRAM.
    void alloc_slots() {
        const size_t ring = opt.rollback ? (size_t)GdpWeights::kStateRingSlots : 1ULL;
        const size_t s_b = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float), c_b = 3ULL * (size_t)local_gdp_qkv() * 2;
        seqs.resize((size_t)opt.slots);
        seq_store(seqs[0]);
        auto take = [&](size_t bytes) {
            kv_vram_bytes += bytes;
            return rt->alloc_device(bytes);
        };
        for (size_t s = 1; s < seqs.size(); ++s) {
            SeqState& q = seqs[s];
            q.blk.resize(blocks.size());
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto& b = blocks[i];
                q.blk[i] = {};
                if (b.gdp.s_state) {
                    q.blk[i][0] = take(ring * s_b);
                    q.blk[i][1] = take(ring * c_b);
                    rt->memset_zero(q.blk[i][0], s_b);
                    rt->memset_zero(q.blk[i][1], c_b);
                }
                uint32_t blk = 0;  // the same block as slot 0's (kept in b.dsa)
                const int di = b.spec.dsa_idx;
                if (b.dsa.kv_cache) q.blk[i][2] = kv_alloc(cfg.dsa_fp8_kv_cache ? 528ULL : 1024ULL, (int)s, kv_arr(di, kKvRows), &blk);
                if (b.dsa.idx_k_fp8) q.blk[i][3] = kv_alloc(128, (int)s, kv_arr(di, kKvIdxK), &blk);
                if (b.dsa.idx_k_sc) q.blk[i][4] = kv_alloc(sizeof(float), (int)s, kv_arr(di, kKvIdxSc), &blk);
            }
            if (!mtp.loaded) continue;
            uint32_t blk = 0;
            q.mtp_p = {kv_alloc(cfg.mtp_dsa_fp8_kv_cache ? 528ULL : 1024ULL, (int)s, kv_arr_mtp(kKvRows), &blk),
                       kv_alloc(128, (int)s, kv_arr_mtp(kKvIdxK), &blk), kv_alloc(sizeof(float), (int)s, kv_arr_mtp(kKvIdxSc), &blk),
                       take((size_t)MtpRuntime::kRecentHCap * (size_t)cfg.dim * 2), take((size_t)cfg.dim * 2)};
        }
    }

    void* gdp_live_s(const GdpWeights& g) const {
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        return static_cast<uint8_t*>(g.s_state) + (size_t)gdp_cur_slot * s_bytes;
    }
    void* gdp_live_c(const GdpWeights& g) const {
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        return static_cast<uint8_t*>(g.conv_ring) + (size_t)gdp_cur_slot * c_bytes;
    }
    void commit_pending_verify_if_needed() {
        if (!verify_pending_commit) return;
        if (opt.rollback && bak_valid && verify_len > 0) {
            gdp_cur_slot = (gdp_cur_slot + verify_len) % gdp_slots();
        }
        verify_pending_commit = false;
        bak_valid = false;
    }

    ~Impl() {
        clear_replay_cache();
        if (rt) rt->sync();
        if (tree_masks_dev && rt) rt->free_device(tree_masks_dev, (NcDFlashTree::capacity + 1) * sizeof(uint32_t));
        if (tree_masks && rt) rt->free_host(tree_masks);
        if (dev_pos_buf && rt) rt->free_device(dev_pos_buf, 64);
        if (slot_tab_dev && rt) rt->free_device(slot_tab_dev, slot_tab_bytes);
        if (slot_rows_dev && rt) rt->free_device(slot_rows_dev, 3ULL * kMaxVerify * sizeof(int32_t));
        if (slot_rows_pinned && rt) rt->free_host(slot_rows_pinned);
        if (pos_pinned_host && rt) rt->free_host(pos_pinned_host);
        for (auto& p : scratch_allocs) {
            if (p.first && rt) rt->free_device(p.first, p.second);
        }
        if (link_inbox_dev && rt) rt->free_device(link_inbox_dev, link_inbox_bytes);
        if (emb_pinned_host && rt) rt->free_host(emb_pinned_host);
        if (emb_prefill_pinned[0] && rt) rt->free_host(emb_prefill_pinned[0]);
        if (emb_prefill_pinned[1] && rt) rt->free_host(emb_prefill_pinned[1]);
        if (topk_val_pinned && rt) rt->free_host(topk_val_pinned);
        if (topk_idx_pinned && rt) rt->free_host(topk_idx_pinned);
        if (mass_pinned && rt) rt->free_host(mass_pinned);
        if (minp_cnt_pinned && rt) rt->free_host(minp_cnt_pinned);
        if (argmax_tok_pinned && rt) rt->free_host(argmax_tok_pinned);
        if (argmax_val_pinned && rt) rt->free_host(argmax_val_pinned);
        if (tp_host_buf && rt) rt->free_host(tp_host_buf);
        if (x3_ids_pinned && rt) rt->free_host(x3_ids_pinned);
        if (moe_ids_pinned && rt) rt->free_host(moe_ids_pinned);
        if (moe_tiles_pinned && rt) rt->free_host(moe_tiles_pinned);
        if (moe_ptok_pinned && rt) rt->free_host(moe_ptok_pinned);
        if (moe_pmk_pinned && rt) rt->free_host(moe_pmk_pinned);
        if (moe_tiles_pinned_b1 && rt) rt->free_host(moe_tiles_pinned_b1);
        if (moe_ptok_pinned_b1 && rt) rt->free_host(moe_ptok_pinned_b1);
        if (moe_pmk_pinned_b1 && rt) rt->free_host(moe_pmk_pinned_b1);
        if (moe_smap_pinned[0] && rt) rt->free_host(moe_smap_pinned[0]);
        if (moe_smap_pinned[1] && rt) rt->free_host(moe_smap_pinned[1]);
        if (s_moe_smap_w1 && rt) rt->free_device(s_moe_smap_w1, 1024 * sizeof(int32_t));
        cpu_cold_pool.reset();
        if (moe_u_pinned && rt) rt->free_host(moe_u_pinned);
        if (moe_y_cpu_pinned[0] && rt) rt->free_host(moe_y_cpu_pinned[0]);
        if (moe_y_cpu_pinned[1] && rt) rt->free_host(moe_y_cpu_pinned[1]);
        release_tier_pool(tier);
        for (auto& kv : x3_tiers) if (kv.second) release_tier_pool(*kv.second);
        x3_tiers.clear();
        if (xf_h16_ && rt) rt->free_device(xf_h16_, xf_h16_bytes_);
        if (xf_a8_ && rt) rt->free_device(xf_a8_, xf_a8_bytes_);
        if (xf_sx_ && rt) rt->free_device(xf_sx_, xf_sx_bytes_);
        if (xf_strip_ && rt) rt->free_device(xf_strip_, xf_strip_bytes_);
        if (xf_moe_stage_ && rt) rt->free_device(xf_moe_stage_, xf_moe_stage_bytes_);
        if (xf_moe_x_ && rt) rt->free_device(xf_moe_x_, xf_moe_x_bytes_);
        if (xf_moe_h_ && rt) rt->free_device(xf_moe_h_, xf_moe_h_bytes_);
        if (xf_moe_y_ && rt) rt->free_device(xf_moe_y_, xf_moe_y_bytes_);
        if (xf_moe_ptok_ && rt) rt->free_device(xf_moe_ptok_, xf_moe_ptok_bytes_);
        if (xf_moe_a8_ && rt) rt->free_device(xf_moe_a8_, xf_moe_a8_bytes_);
        if (xf_moe_sx_ && rt) rt->free_device(xf_moe_sx_, xf_moe_sx_bytes_);
        if (xf_moe_id_smap_ && rt) rt->free_device(xf_moe_id_smap_, xf_moe_id_smap_bytes_);
        if (xf_moe_zero_idx_ && rt) rt->free_device(xf_moe_zero_idx_, xf_moe_zero_idx_bytes_);
        if (xf_moe_h_ids_ && rt) rt->free_host(xf_moe_h_ids_);
        if (xf_moe_h_ptok_ && rt) rt->free_host(xf_moe_h_ptok_);
        for (size_t i = 0; i < xf_moe_d_payloads_.size(); ++i) {
            if (xf_moe_d_payloads_[i] && rt) rt->free_device(xf_moe_d_payloads_[i], xf_moe_d_payload_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_suh_.size(); ++i) {
            if (xf_moe_d_suh_[i] && rt) rt->free_device(xf_moe_d_suh_[i], xf_moe_d_suh_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_svh_.size(); ++i) {
            if (xf_moe_d_svh_[i] && rt) rt->free_device(xf_moe_d_svh_[i], xf_moe_d_svh_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_meta_w1_.size(); ++i) {
            if (xf_moe_d_meta_w1_[i] && rt) rt->free_device(xf_moe_d_meta_w1_[i], xf_moe_d_meta_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_meta_w2_.size(); ++i) {
            if (xf_moe_d_meta_w2_[i] && rt) rt->free_device(xf_moe_d_meta_w2_[i], xf_moe_d_meta_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_suh_w1_.size(); ++i) {
            if (xf_moe_d_suh_w1_[i] && rt) rt->free_device(xf_moe_d_suh_w1_[i], xf_moe_d_suh_w1_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_svh_w1_.size(); ++i) {
            if (xf_moe_d_svh_w1_[i] && rt) rt->free_device(xf_moe_d_svh_w1_[i], xf_moe_d_svh_w1_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_suh_w2_.size(); ++i) {
            if (xf_moe_d_suh_w2_[i] && rt) rt->free_device(xf_moe_d_suh_w2_[i], xf_moe_d_suh_w2_bytes_[i]);
        }
        for (size_t i = 0; i < xf_moe_d_svh_w2_.size(); ++i) {
            if (xf_moe_d_svh_w2_[i] && rt) rt->free_device(xf_moe_d_svh_w2_[i], xf_moe_d_svh_w2_bytes_[i]);
        }
    }

    void* alloc_scratch(size_t bytes) {
        bytes = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(bytes);
        scratch_allocs.push_back({p, bytes});
        return p;
    }

    void alloc_x3_prefill_ids() {
        const int cap = (int)moe_subset_pairs_cap + 16;
        nc_exl3_ensure_id_banks(*rt, x3_variable_rates.empty() ? cap : 3 * cap, x3_ids_pinned, x3_ids_cap);
        s_x3_ids = alloc_scratch(2ULL * (size_t)x3_ids_cap * sizeof(int32_t));
        s_x3_asum = alloc_scratch((size_t)cap * sizeof(float));
    }

    void ensure_scratch(int rows) {
        const int want = std::max(rows, kMaxVerify);
        if (want <= scratch_rows) return;
        if (scratch_frozen) {  // never allocate device memory in the middle of a request with several slots
            throw std::runtime_error("NemoChonk: a forward of " + std::to_string(rows) + " rows exceeds the " +
                                     std::to_string(scratch_rows) + " rows of scratch reserved at load for the slots");
        }
        clear_replay_cache();
        rt->sync();
        for (auto& p : scratch_allocs) rt->free_device(p.first, p.second);
        scratch_allocs.clear();

        const size_t M = (size_t)want;
        const size_t D = (size_t)cfg.dim;
        const size_t QKV = (size_t)local_gdp_qkv();
        const size_t GO = (size_t)local_gdp_out();
        const size_t Hv = (size_t)local_gdp_hv();
        const size_t H_loc = (size_t)local_dsa_heads();
        const size_t H256 = H_loc * (size_t)cfg.head_dim;
        const size_t H_idx = (size_t)std::max(cfg.dsa_n_heads, cfg.mtp_dsa_n_heads);
        const size_t topk_dsa = (size_t)std::max(cfg.dsa_topk, cfg.mtp_dsa_topk);
        const size_t E = (size_t)cfg.num_experts;
        const size_t TK = (size_t)cfg.num_experts_per_tok;
        const size_t L = (size_t)cfg.expert_latent_dim;
        const size_t I = (size_t)cfg.expert_hidden_dim;
        const size_t I_sh = (size_t)local_shared_i();
        const size_t HD = (size_t)local_hd();
        const size_t V_loc = (size_t)local_vocab();
        const size_t M_log = (size_t)std::min(want, kMaxVerify);

        s_emb = alloc_scratch(M * D * 2);
        s_streams = alloc_scratch(M * 3 * D * 2);
        const bool wide_scratch = want >= 1024 && wide_sweep_enabled();  // only the wide sweep uses these two
        s_streams_alt = wide_scratch ? alloc_scratch(M * 3 * D * 2) : nullptr;
        s_x = alloc_scratch(M * D * 2);
        s_sc_x = alloc_scratch(M * D * 2);
        s_mixer_out = alloc_scratch(M * D * 2);
        s_ffn_out = alloc_scratch(M * D * 2);
        s_shared_out = alloc_scratch(M * D * 2);
        // Disjoint phase arena: GDP (qkvg + conv + WY), DSA (qkv + attn), and 3-tier wide-prefill (u + lat_f32 + w)
        // never execute concurrently -> saves ~132 MiB on standard prefill and adds 0 B extra VRAM for 32K 1-sweep!
        const size_t gdp_qkvg_b = (M * (QKV + GO + Hv * 4) * 2 + 255) & ~255ULL;
        const size_t gdp_conv_b = (M * QKV * 2 + 255) & ~255ULL;
        const size_t dsa_qkv_b = (M * (H256 + 512) * 2 + 255) & ~255ULL;
        const size_t dsa_attn_b = (M * H256 * 2 + 255) & ~255ULL;
        const size_t mixer_core_b = std::max(gdp_qkvg_b + gdp_conv_b, dsa_qkv_b + dsa_attn_b);
        const bool wy_l2_slice = !env_flag_on("XE_NC_NO_WY_L2_SLICE");
        const size_t wy_rows = wy_l2_slice ? std::min<size_t>(M, 512ULL) : M;
        const size_t n_wy_chunks = (want > kMaxVerify) ? ((wy_rows + 15) / 16) : 0ULL;
        const size_t wy_w_b = (Hv * n_wy_chunks * 48 * 128 * 2 + 255) & ~255ULL;
        const size_t wy_u_b = (Hv * n_wy_chunks * 48 * 64 * 2 + 255) & ~255ULL;
        const size_t wy_kd_b = (Hv * n_wy_chunks * 128 * 48 * 2 + 255) & ~255ULL;
        const size_t wy_qd_b = (Hv * n_wy_chunks * 16 * 128 * 2 + 255) & ~255ULL;
        const size_t wy_qk_b = (Hv * n_wy_chunks * 16 * 48 * 2 + 255) & ~255ULL;
        const size_t wy_gend_b = (Hv * n_wy_chunks * 4 + 255) & ~255ULL;
        const size_t mixer_total_b = mixer_core_b + wy_w_b + wy_u_b + wy_kd_b + wy_qd_b + wy_qk_b + wy_gend_b;

        size_t wide_total_b = 0;
        wide_cap_rows = 0;
        if (wide_scratch) {
            int wc = 32768;
            if (const char* ev = std::getenv("XE_NC_WIDE_MAX")) {
                const int v = std::atoi(ev);
                if (v >= 2048 && v <= 65536) wc = v;
            }
            const size_t wu = ((size_t)wc * L * 2 + 255) & ~255ULL;
            const size_t wl = ((size_t)wc * L * 4 + 255) & ~255ULL;
            const size_t ww = ((size_t)wc * TK * 4 + 255) & ~255ULL;
            wide_total_b = wu + wl + ww;
            wide_cap_rows = wc;
        }
        uint8_t* phase_arena = static_cast<uint8_t*>(alloc_scratch(std::max(mixer_total_b, wide_total_b)));
        s_gdp_qkvg = phase_arena;
        s_gdp_conv = phase_arena + gdp_qkvg_b;
        s_gdp_db = alloc_scratch(M * (Hv * 4) * 2);
        s_gdp_o = alloc_scratch(M * GO * 2);
        if (want > kMaxVerify) {
            uint8_t* wp = phase_arena + mixer_core_b;
            s_wy_w = wp; wp += wy_w_b;
            s_wy_u = wp; wp += wy_u_b;
            s_wy_kd = wp; wp += wy_kd_b;
            s_wy_qd = wp; wp += wy_qd_b;
            s_wy_qk = wp; wp += wy_qk_b;
            s_wy_gend = wp;
        } else {
            s_wy_w = s_wy_u = s_wy_kd = s_wy_qd = s_wy_qk = s_wy_gend = nullptr;
        }
        s_wide_y = s_wide_ids = nullptr;
        if (wide_cap_rows > 0 && !x3) {
            const size_t wu = ((size_t)wide_cap_rows * L * 2 + 255) & ~255ULL;
            const size_t wl = ((size_t)wide_cap_rows * L * 4 + 255) & ~255ULL;
            s_wide_u = phase_arena;
            s_wide_lat_f32 = phase_arena + wu;
            s_wide_w = phase_arena + wu + wl;
        } else {
            s_wide_u = s_wide_lat_f32 = s_wide_w = nullptr;
        }
        s_dsa_qkv = phase_arena;
        s_dsa_attn = phase_arena + dsa_qkv_b;
        s_idx_q_in = alloc_scratch(M * D * 2);
        s_idx_q = alloc_scratch(M * H_idx * 128 * 2);
        s_idx_kw = alloc_scratch(M * (128 + H_idx) * 2);
        s_idx_q_fp8 = alloc_scratch(M * H_idx * 128);
        s_idx_w_sc = alloc_scratch(M * H_idx * 4);
        const bool tier_on = any_tier_active();
        const size_t idx_score_budget = tier_on ? 33554432ULL : 134217728ULL;
        const size_t max_idx_by_mem = std::max<size_t>(32ULL, idx_score_budget / std::max<size_t>(1ULL, (size_t)opt.max_seq_len * 4ULL));
        idx_score_rows_cap = (int)std::min<size_t>(M, std::min<size_t>(256ULL, max_idx_by_mem));
        const size_t idx_score_m = (size_t)idx_score_rows_cap;
        const size_t max_splits = (topk_dsa + kSplitKChunk - 1) / kSplitKChunk;
        s_idx_scores = alloc_scratch(idx_score_m * (size_t)opt.max_seq_len * 4);
        idx_bmax_cap_elems = std::max<size_t>(idx_score_m * (((size_t)opt.max_seq_len + 7ULL) / 8ULL) + 256ULL, 256ULL * 256ULL);
        s_idx_bmax = alloc_scratch(idx_bmax_cap_elems * sizeof(float));
        s_idx_topk = alloc_scratch(M * topk_dsa * 4);
        s_idx_hist = alloc_scratch(16ULL * 2048ULL * 4ULL);
        s_idx_meta = alloc_scratch(16ULL * 8ULL * 4ULL);
        s_idx_wg_cnt = alloc_scratch(16ULL * 32ULL * 2ULL * 4ULL);
        rt->memset_zero(s_idx_hist, 16ULL * 2048ULL * 4ULL);
        s_dsa_part_max = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_sum = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_out = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 256 * 4);
        s_moe_logits = alloc_scratch(M * E * 4);
        s_moe_ids = alloc_scratch(M * TK * 4);
        s_moe_w = alloc_scratch(M * TK * 4);
        s_moe_u = alloc_scratch(M * L * 2);
        // Bound 3-tier intermediate MoE buffers so Flash 422B fits in <= 1.05 GiB scratch (+274 extra VRAM slots!);
        // Nano (dim < 4096) uses 32768 pairs so 4K wide-prefill VRAM sweeps finish in 1 batch with zero mid-sweep sync().
        const size_t tier_pair_limit = (cfg.dim < 4096) ? 32768ULL : 16384ULL;
        moe_subset_pairs_cap = tier_on
                                   ? ((wide_cap_rows > 0 && cfg.dim < 4096)
                                          ? std::max<size_t>(M * TK, tier_pair_limit)
                                          : std::min<size_t>(M * TK, std::max<size_t>(M, tier_pair_limit)))
                                   : (M * TK);
        s_moe_u_sorted = (want > kMaxVerify) ? alloc_scratch(moe_subset_pairs_cap * L * 2) : nullptr;
        s_moe_h = alloc_scratch(std::max(moe_subset_pairs_cap * I * 2, M * HD * 2));
        if (x3 && want > kMaxVerify) alloc_x3_prefill_ids();
        s_dense_h = s_moe_h;
        s_moe_y = alloc_scratch(M * TK * L * 2);
        if (x3 && wide_cap_rows > 0) {
            // Wide pass 2 runs between mixer strips. Reuse their entire arena and the
            // ordinary MoE output buffer, keeping the existing VRAM reservation.
            wide_cap_rows = nc_exl3_wide_rows(wide_cap_rows, std::max(mixer_total_b, wide_total_b),
                                               M * TK, cfg.expert_latent_dim, cfg.num_experts_per_tok);
            const size_t pairs = (size_t)wide_cap_rows * TK;
            s_wide_u = s_moe_y;
            s_wide_y = phase_arena;
            s_wide_w = phase_arena + pairs * L * sizeof(uint16_t);
            s_wide_ids = phase_arena + pairs * (L * sizeof(uint16_t) + sizeof(float));
        }
        s_w_bf16_elems = (want > kMaxVerify)
                             ? (tier_on ? ((cfg.dim >= 4096) ? (32768ULL * 512ULL) : (4096ULL * 6144ULL))
                                        : (10240ULL * 4096ULL))
                             : 0ULL;
        s_w_bf16 = (s_w_bf16_elems > 0) ? alloc_scratch(s_w_bf16_elems * 2) : nullptr;
        const size_t moe_pairs_buf = std::max<size_t>(M * TK, moe_subset_pairs_cap);
        if ((want > kMaxVerify || tier_on) && (int)moe_pairs_buf > moe_pinned_cap) {
            if (moe_ids_pinned) rt->free_host(moe_ids_pinned);
            if (moe_tiles_pinned) rt->free_host(moe_tiles_pinned);
            if (moe_ptok_pinned) rt->free_host(moe_ptok_pinned);
            if (moe_pmk_pinned) rt->free_host(moe_pmk_pinned);
            if (moe_tiles_pinned_b1) rt->free_host(moe_tiles_pinned_b1);
            if (moe_ptok_pinned_b1) rt->free_host(moe_ptok_pinned_b1);
            if (moe_pmk_pinned_b1) rt->free_host(moe_pmk_pinned_b1);
            moe_pinned_cap = (int)moe_pairs_buf;
            moe_ids_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_tiles_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * 3 * sizeof(int32_t), 4096));
            moe_ptok_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_pmk_pinned = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_tiles_pinned_b1 = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * 3 * sizeof(int32_t), 4096));
            moe_ptok_pinned_b1 = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
            moe_pmk_pinned_b1 = static_cast<int32_t*>(rt->alloc_host_cached((size_t)moe_pinned_cap * sizeof(int32_t), 4096));
        }
        const size_t max_tiles_cap = std::max<size_t>(moe_pairs_buf, (moe_pairs_buf + 31) / 32 + E);
        s_moe_tiles = alloc_scratch(max_tiles_cap * 3 * 4);
        s_moe_ptok = alloc_scratch(moe_pairs_buf * 4);
        s_moe_pmk = alloc_scratch(moe_pairs_buf * 4);
        s_moe_tile_cnt = alloc_scratch(64);
        s_moe_lat_f32 = alloc_scratch(M * L * 4);
        s_moe_lat_bf16 = alloc_scratch(M * L * 2);
        s_shared_h = alloc_scratch(M * I_sh * 2);
        if (mtp.loaded) {
            s_mtp_cat = alloc_scratch(M * 2 * D * 2);
            s_mtp_x = alloc_scratch(M * D * 2);
            s_mtp_res = alloc_scratch(M * D * 2);
        } else {
            s_mtp_cat = nullptr;
            s_mtp_x = nullptr;
            s_mtp_res = nullptr;
        }
        if (be == cfg.num_blocks() && (opt.tp_size > 1 || opt.ep_size == 1 || opt.ep_rank == 0)) {
            s_logits = alloc_scratch(M_log * V_loc * 4);
            s_argmax_v = alloc_scratch(M_log * 256 * 4);
            s_argmax_i = alloc_scratch(M_log * 256 * 4);
            s_argmax_tok = alloc_scratch(M_log * 4);
            s_argmax_val = alloc_scratch(M_log * 4);
            s_topk_pv = alloc_scratch(M_log * 128ULL * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_pi = alloc_scratch(M_log * 128ULL * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_ov = alloc_scratch(M_log * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_topk_oi = alloc_scratch(M_log * (size_t)NemoChonkTopKRow::kShardK * 4);
            s_minp_cnt = alloc_scratch(M_log * 4);
        }
        scratch_rows = want;
    }

    void* upload_tensor(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream, const std::string& name) {
        const auto& tv = st.get(name);
        void* dev = rt->alloc_device(tv.nbytes);
        stream.upload(st, tv, dev);
        weight_vram_bytes += tv.nbytes;
        return dev;
    }

    void* upload_tensor_slice(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const std::string& name, size_t byte_off, size_t byte_cnt) {
        const auto& tv = st.get(name);
        if (byte_off == 0 && byte_cnt == tv.nbytes) return upload_tensor(st, stream, name);
        std::vector<uint8_t> full(tv.nbytes);
        stream.read_host(st, tv, full.data());
        void* dev = rt->alloc_device(byte_cnt);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(dev, full.data() + byte_off, byte_cnt);
            rt->sync();
        }
        weight_vram_bytes += byte_cnt;
        return dev;
    }

    DevLinear upload_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::string& base_name, bool allow_fp8,
                                    int row_start, int row_cnt, int col_start, int col_cnt) {
        if (xefitq && XeFitqV4Linear::has_layer(st, base_name)) {
            const std::string hdr_key = XeFitqV4Linear::find_header_key(st, base_name);
            const auto& tv_hdr = st.get(hdr_key);
            if (tv_hdr.nbytes != kXeFitqV4HeaderWords * sizeof(uint32_t)) {
                throw std::runtime_error("NemoChonk KroQ: header byte count != 48 for '" + hdr_key + "'");
            }
            std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
            st.read_tensor(tv_hdr, raw_hdr.data());
            XeFitqV4Header parsed{};
            std::string err;
            if (!parse_xefitq_v4_header(raw_hdr, parsed, &err)) {
                throw std::runtime_error("NemoChonk KroQ: invalid header '" + hdr_key + "': " + err);
            }
            const int full_N = static_cast<int>(parsed.n_out);
            const int full_K = static_cast<int>(parsed.k_in);
            if (row_cnt <= 0) row_cnt = full_N;
            if (col_cnt <= 0) col_cnt = full_K;
            const bool slice_row = (row_start != 0 || row_cnt != full_N);
            const bool slice_col = (col_start != 0 || col_cnt != full_K);
            if (slice_row && slice_col) {
                throw std::runtime_error("NemoChonk KroQ: 2D row+col sharding is not supported for '" + base_name + "'");
            }
            XeFitqV4ShardSpec sh{};
            if (slice_row) {
                sh.axis = XeFitqV4ShardAxis::RowN;
                sh.rank = tp_rank();
                sh.world = tp_size();
                sh.explicit_begin = static_cast<uint32_t>(row_start);
                sh.explicit_count = static_cast<uint32_t>(row_cnt);
            } else if (slice_col) {
                sh.axis = XeFitqV4ShardAxis::ColK;
                sh.rank = tp_rank();
                sh.world = tp_size();
                sh.explicit_begin = static_cast<uint32_t>(col_start);
                sh.explicit_count = static_cast<uint32_t>(col_cnt);
            }
            auto xfl = std::make_shared<XeFitqV4Linear>();
            xfl->load(*rt, st, &stream, base_name, sh);
            nc_xefitq_validate_header(xfl->hdr, base_name);
            DevLinear lin;
            lin.N = static_cast<int>(xfl->hdr.n_out);
            lin.K = static_cast<int>(xfl->hdr.k_in);
            lin.bytes = xfl->total_vram_bytes();
            lin.xefitq = std::move(xfl);
            weight_vram_bytes += lin.bytes;
            return lin;
        }
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int full_K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (col_cnt <= 0) col_cnt = full_K;
        if (row_start == 0 && row_cnt == full_N && col_start == 0 && col_cnt == full_K) {
            return upload_linear(st, stream, base_name, allow_fp8);
        }
        std::vector<uint16_t> full((size_t)full_N * (size_t)full_K);
        stream.read_host(st, tv, full.data());
        std::vector<uint16_t> sub((size_t)row_cnt * (size_t)col_cnt);
        for (int r = 0; r < row_cnt; ++r) {
            std::memcpy(sub.data() + (size_t)r * (size_t)col_cnt,
                        full.data() + (size_t)(row_start + r) * (size_t)full_K + (size_t)col_start,
                        (size_t)col_cnt * sizeof(uint16_t));
        }
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = col_cnt;
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(sub.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.bytes = sub.size() * sizeof(uint16_t);
            lin.w_dev = rt->alloc_device(lin.bytes);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, sub.data(), lin.bytes);
                rt->sync();
            }
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    struct ConcatSliceSpec {
        std::string base_name;
        int row_start = 0;
        int row_cnt = -1; // -1 = all rows
    };

    DevLinear upload_concat_linears_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                            const std::vector<ConcatSliceSpec>& specs, bool allow_fp8) {
        if (xefitq) {
            bool any_xf = false;
            for (const auto& sp : specs) {
                if (XeFitqV4Linear::has_layer(st, sp.base_name)) { any_xf = true; break; }
            }
            if (any_xf) {
                DevLinear lin;
                lin.parts.reserve(specs.size());
                lin.part_col_offs.reserve(specs.size());
                int col_off = 0;
                for (const auto& sp : specs) {
                    DevLinear part = upload_linear_sharded(st, stream, sp.base_name, allow_fp8,
                                                           sp.row_start, sp.row_cnt, 0, -1);
                    if (lin.K == 0) lin.K = part.K;
                    else if (lin.K != part.K) {
                        throw std::runtime_error("NemoChonk KroQ: concat K mismatch on " + sp.base_name);
                    }
                    lin.part_col_offs.push_back(col_off);
                    col_off += part.N;
                    lin.bytes += part.bytes;
                    lin.parts.push_back(std::move(part));
                }
                lin.N = col_off;
                return lin;
            }
        }
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        bool any_sliced = false;
        for (const auto& sp : specs) {
            const auto& tv = st.get(sp.base_name + ".weight");
            const int full_N = (int)tv.shape.at(0);
            const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
            if (sp.row_start != 0 || rc != full_N) any_sliced = true;
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + sp.base_name);
            total_N += rc;
        }
        if (!any_sliced) {
            std::vector<std::string> names;
            names.reserve(specs.size());
            for (const auto& sp : specs) names.push_back(sp.base_name);
            return upload_concat_linears(st, stream, names, allow_fp8);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(full.data() + (size_t)sp.row_start * (size_t)K, rc, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K * 2,
                            full.data() + (size_t)sp.row_start * (size_t)K,
                            (size_t)rc * (size_t)K * 2);
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear build_q4_g32_from_bf16(const uint16_t* src_base, int N, int K) {
        DevLinear q4;
        q4.N = N;
        q4.K = K;
        q4.is_i4_g32 = true;
        const int K2 = K >> 1;
        const int K32 = K >> 5;
        std::vector<uint8_t> pq((size_t)N * (size_t)K2);
        std::vector<uint16_t> psc((size_t)N * (size_t)K32);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (N * ti) / n_threads;
            const int r1 = (N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = src_base + (size_t)n * (size_t)K;
                    uint8_t* qrow = pq.data() + (size_t)n * (size_t)K2;
                    uint16_t* scrow = psc.data() + (size_t)n * (size_t)K32;
                    for (int kb = 0; kb < K32; ++kb) {
                        const uint16_t* g = srow + (size_t)(kb << 5);
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            float av = std::fabs(nc_bf2f_cpu(g[i]));
                            if (av > amax) amax = av;
                        }
                        const float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                        const uint16_t sc_bf = nc_f2bf_cpu(sc);
                        const float sc_q = nc_bf2f_cpu(sc_bf);
                        const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                        scrow[kb] = sc_bf;
                        uint8_t* dst = qrow + (size_t)(kb << 4);
                        for (int i = 0; i < 16; ++i) {
                            int q0 = std::clamp((int)std::nearbyint(nc_bf2f_cpu(g[2 * i]) * inv), -7, 7) + 8;
                            int q1 = std::clamp((int)std::nearbyint(nc_bf2f_cpu(g[2 * i + 1]) * inv), -7, 7) + 8;
                            dst[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        q4.w_dev = rt->alloc_device(pq.size());
        q4.w_sc_dev = rt->alloc_device(psc.size() * sizeof(uint16_t));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(q4.w_dev, pq.data(), pq.size());
            rt->h2d(q4.w_sc_dev, psc.data(), psc.size() * sizeof(uint16_t));
            rt->sync();
        }
        q4.bytes = pq.size() + psc.size() * sizeof(uint16_t);
        weight_vram_bytes += q4.bytes;
        return q4;
    }

    DevLinear upload_i8_row_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                           const std::string& base_name, int row_start, int row_cnt,
                                           DevLinear* out_q4_shadow = nullptr) {
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (row_start == 0 && row_cnt == full_N) return upload_i8_row_linear(st, stream, base_name, out_q4_shadow);
        std::vector<uint16_t> full((size_t)full_N * (size_t)K);
        stream.read_host(st, tv, full.data());
        const uint16_t* src_base = full.data() + (size_t)row_start * (size_t)K;
        if (out_q4_shadow != nullptr && (K % 32 == 0)) {
            *out_q4_shadow = build_q4_g32_from_bf16(src_base, row_cnt, K);
        }
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = K;
        lin.is_i8_row = true;
        std::vector<int8_t> q((size_t)lin.N * (size_t)K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = src_base + (size_t)n * (size_t)K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)K;
                    float amax = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                            const std::string& base_name, bool allow_fp8) {
        if (xefitq && XeFitqV4Linear::has_layer(st, base_name)) {
            auto xfl = std::make_shared<XeFitqV4Linear>();
            xfl->load(*rt, st, &stream, base_name);
            nc_xefitq_validate_header(xfl->hdr, base_name);
            DevLinear lin;
            lin.N = static_cast<int>(xfl->hdr.n_out);
            lin.K = static_cast<int>(xfl->hdr.k_in);
            lin.bytes = xfl->total_vram_bytes();
            lin.xefitq = std::move(xfl);
            weight_vram_bytes += lin.bytes;
            return lin;
        }
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
            stream.read_host(st, tv, bf16.data());
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(bf16.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.w_dev = rt->alloc_device(tv.nbytes);
            stream.upload(st, tv, lin.w_dev);
            lin.bytes = tv.nbytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_concat_linears(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::vector<std::string>& base_names, bool allow_fp8) {
        if (xefitq) {
            for (const auto& bn : base_names) {
                if (XeFitqV4Linear::has_layer(st, bn)) {
                    std::vector<ConcatSliceSpec> specs;
                    specs.reserve(base_names.size());
                    for (const auto& s : base_names) specs.push_back({s, 0, -1});
                    return upload_concat_linears_sharded(st, stream, specs, allow_fp8);
                }
            }
        }
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        for (const auto& bn : base_names) {
            const auto& tv = st.get(bn + ".weight");
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + bn);
            total_N += (int)tv.shape.at(0);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                const int n_i = (int)tv.shape.at(0);
                std::vector<uint16_t> bf16((size_t)n_i * (size_t)K);
                stream.read_host(st, tv, bf16.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(bf16.data(), n_i, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)n_i;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t byte_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                stream.upload(st, tv, static_cast<uint8_t*>(lin.w_dev) + byte_off);
                byte_off += tv.nbytes;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    // EXL3 output head as stored: half the bytes of the INT8 copy and no second rounding. With --tp 2 each rank packs
    // only its vocab rows, so the head stays vocab-sharded like the INT8/BF16 heads.
    DevLinear upload_exl3_head(const SafetensorsStore& st, const std::string& base,
                               int row_start = 0, int row_cnt = -1) {
        const auto& tr = st.get(base + ".trellis");
        const auto& su = st.get(base + ".suh");
        const auto& sv = st.get(base + ".svh");
        DevLinear lin;
        const int full_N = (int)sv.shape.at(0);
        if (row_cnt < 0) row_cnt = full_N - row_start;
        lin.K = (int)su.shape.at(0);
        lin.N = row_cnt;
        lin.exl3_bits2 = (int)tr.shape.at(2) / 8;
        if (lin.K != cfg.dim || full_N != cfg.vocab_size || row_start < 0 || row_cnt <= 0 ||
            row_start + row_cnt > full_N || (row_start & 15) || (row_cnt & 127) ||
            lin.K % 128 || su.dtype != "F16" || sv.dtype != "F16") {
            throw std::runtime_error("NemoChonk EXL3: unexpected output head layout");
        }
        std::vector<uint32_t> w;
        exl3_pack_supertile_slice(reinterpret_cast<const uint16_t*>(tr.data), lin.K, full_N, lin.exl3_bits2,
                                  0, lin.K, row_start, row_cnt, w);
        lin.w_dev = rt->alloc_device(w.size() * 4);
        lin.suh = rt->alloc_device((size_t)lin.K * 2);
        lin.svh = rt->alloc_device((size_t)lin.N * 2);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, w.data(), w.size() * 4);
            rt->h2d(lin.suh, su.data, (size_t)lin.K * 2);
            rt->h2d(lin.svh, reinterpret_cast<const uint8_t*>(sv.data) + (size_t)row_start * 2, (size_t)lin.N * 2);
            rt->sync();
        }
        ze_module_handle_t m128 = rt->load_module(opt.kernel_dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        k_x3_head_rot = rt->get_kernel(m128, "exl3_input_had128_bf16");
        k_x3_head_dec = rt->get_kernel(m128, "exl3_mul1_lmhead_dec_b" + std::to_string(lin.exl3_bits2));
        if (!opt.dflash2_dir.empty() && lin.exl3_bits2 == 8 && nc_dflash_default_on("XE_NC_DFLASH_FUSED_PROJ")) {
            k_x3_proj_rot = rt->try_get_kernel(m128, "exl3_input_had128_bf16_asum4");
            k_x3_proj_dec = rt->try_get_kernel(m128, "exl3_mul1_lmhead_dec_b8_asum4");
        }
        x3_head_a = rt->alloc_device((size_t)16 * (size_t)lin.K * 2);
        lin.bytes = w.size() * 4 + (size_t)(lin.K + lin.N) * 2;
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_i8_row_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                   const std::string& base_name, DevLinear* out_q4_shadow = nullptr) {
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        lin.is_i8_row = true;
        std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
        stream.read_host(st, tv, bf16.data());
        if (out_q4_shadow != nullptr && (lin.K % 32 == 0)) {
            *out_q4_shadow = build_q4_g32_from_bf16(bf16.data(), lin.N, lin.K);
        }
        std::vector<int8_t> q((size_t)lin.N * (size_t)lin.K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = bf16.data() + (size_t)n * (size_t)lin.K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)lin.K;
                    float amax = 0.0f;
                    for (int k = 0; k < lin.K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < lin.K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    // Dispatch BF16, W8A16 per-row INT8, or FP8 linear: C[M, c_stride] (at c_col_off) = A[M, a_stride] @ W[N, K]^T.
    // For M <= 4 (decode & Depth-3 MTP verify): uses high-bandwidth 128-GRF vectorized multi-row GEMV
    // (8 SGs/WG = 8 rows/WG; or 1 row/WG 4-SG K-split for narrow BF16 routers) reading weights ONCE across M=1..4
    // with fixed ascending K order -> bit-exact M-invariance (ndiff=0)!
    // For M > 4 (prefill): uses 256-GRF XMX Tensor Core blocked GEMM!
    void run_linear(const DevLinear& W, void* A, void* C, int M, int a_stride,
                    int c_stride, int c_col_off = 0, bool out_f32 = false,
                    int ts_layer = -2, const char* ts_name = nullptr, int fp8_parent_n = 0) {
        if (!W.parts.empty()) {
            for (size_t pi = 0; pi < W.parts.size(); ++pi) {
                run_linear(W.parts[pi], A, C, M, a_stride, c_stride, c_col_off + W.part_col_offs[pi],
                           out_f32, ts_layer, ts_name, fp8_parent_n);
            }
            return;
        }
        const bool narrow_fp8 = nc_fp8_narrow(W.N, W.K, fp8_parent_n);
        const bool m16_allowed = (M > kNemoChonkRowChunk && M <= 16) && !env_flag_on("XE_NC_NO_M16_KERNELS") &&
                                 (W.exl3_bits2 == 0) && !W.is_i4_g32 && !W.xefitq && (W.K % 128 == 0);
        const bool can_m16 = m16_allowed && (
            W.is_i8_row ? (k_i8_row_gemv_m16 != nullptr)
            : (out_f32 && !W.is_fp8 && W.N <= 1024 && (W.K % 512 == 0)) ? (k_bf16_narrow_gemv_f32_m16 != nullptr)
            : W.is_fp8 ? (!out_f32 && (narrow_fp8 ? (k_fp8_narrow_gemv_m16 != nullptr)
                                       : (W.K <= 1024) ? (k_fp8_smallk_gemv_m16 != nullptr)
                                       : (k_fp8_gemv_m16 != nullptr)))
            : (k_bf16_gemv_m16 != nullptr));
        // The native EXL3 head already handles 16 rows per weight read.
        const bool verify_exl3_head = opt.verify_rows > GdpWeights::kVerifySnapCap && W.exl3_bits2 != 0;
        if (slot_step && M > kNemoChonkRowChunk && !can_m16 && !verify_exl3_head) {
            const size_t c_elem = out_f32 ? 4 : 2;
            for (const NcRowChunk& ch : nc_row_chunks(M)) {
                run_linear(W, static_cast<uint8_t*>(A) + (size_t)ch.r0 * (size_t)a_stride * 2,
                           static_cast<uint8_t*>(C) + (size_t)ch.r0 * (size_t)c_stride * c_elem,
                           ch.n, a_stride, c_stride, c_col_off, out_f32, ts_layer, ts_name, fp8_parent_n);
            }
            return;
        }
        auto dispatch = [&]() {
            if (W.xefitq) {
                if (out_f32) {
                    throw std::runtime_error("NemoChonk XeFITQ v4.1: expected BF16 output");
                }
                const XeFitqV4Linear& lin = *W.xefitq;
                const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
                const int k_pad = static_cast<int>(lin.hdr.k_pad);
                const bool use_h128 = (lin.h_in == XeFitqV4HMode::H128);
                int use_suh = 0;
                const void* suh_ptr = xefitq_v4_suh_ptr(lin, use_suh);
                constexpr int kXfStripRows = 256;
                for (int r0 = 0; r0 < M; r0 += kXfStripRows) {
                    const int rows = std::min(kXfStripRows, M - r0);
                    const void* xr = static_cast<const uint8_t*>(A) + static_cast<size_t>(r0) * static_cast<size_t>(a_stride) * 2u;
                    void* yr = static_cast<uint8_t*>(C) + static_cast<size_t>(r0) * static_cast<size_t>(c_stride) * 2u;
                    const XeFitqV4Route route = select_xefitq_v4_route(rows, lin.hdr, xefitq_prefill_policy_,
                                                                       /*is_gemma4_12b=*/false, env);
                    if (rows > 1 && a_stride != W.K) {
                        void* compact_dst = (route == XeFitqV4Route::ExactFp16) ? xf_moe_x_ : xf_h16_;
                        const size_t need_b = static_cast<size_t>(rows) * static_cast<size_t>(W.K) * 2u;
                        const size_t cap_b = (route == XeFitqV4Route::ExactFp16) ? xf_moe_x_bytes_ : xf_h16_bytes_;
                        if (compact_dst == nullptr || cap_b < need_b) {
                            throw std::runtime_error("NemoChonk KroQ: strided input compaction scratch too small");
                        }
                        for (int rr = 0; rr < rows; ++rr) {
                            rt->d2d(static_cast<uint8_t*>(compact_dst) + static_cast<size_t>(rr) * static_cast<size_t>(W.K) * 2u,
                                    static_cast<const uint8_t*>(xr) + static_cast<size_t>(rr) * static_cast<size_t>(a_stride) * 2u,
                                    static_cast<size_t>(W.K) * 2u);
                        }
                        xr = compact_dst;
                    }
                    if (route == XeFitqV4Route::DecodeM1) {
                        void* yr_col = static_cast<uint8_t*>(yr) + static_cast<size_t>(c_col_off) * 2u;
                        xefitq_v4_launch_decode_m1_fused(*rt, xefitq_kernels_, lin, xr, suh_ptr, use_suh,
                                                         yr_col, xf_strip_, xf_strip_bytes_);
                    } else if (route == XeFitqV4Route::ExactFp16) {
                        xefitq_v4_launch_prefill_fp16_exact(
                            *rt, xefitq_kernels_, lin, xr, suh_ptr, xf_h16_, xf_strip_,
                            xf_strip_bytes_, nullptr, yr, rows, c_stride, c_col_off, use_suh);
                    } else if (route == XeFitqV4Route::VerifyXmxM2_16 && c_col_off == 0 && c_stride == W.N) {
                        xefitq_v4_launch_prefill_actq(*rt, xefitq_kernels_, xr, suh_ptr,
                                                      xf_a8_, xf_sx_, rows, k_pad, use_h128, use_suh);
                        xefitq_v4_launch_verify_m2_16(*rt, xefitq_kernels_, lin, xf_a8_, xf_sx_, yr, rows);
                    } else {
                        xefitq_v4_launch_prefill_actq(*rt, xefitq_kernels_, xr, suh_ptr,
                                                      xf_a8_, xf_sx_, rows, k_pad, use_h128, use_suh);
                        xefitq_v4_launch_prefill_linear(
                            *rt, xefitq_kernels_, lin, xf_a8_, xf_sx_, xf_strip_, xf_strip_bytes_,
                            nullptr, yr, rows, c_stride, c_col_off, xefitq_prefill_policy_,
                            /*is_gemma4_12b=*/false, env,
                            [&]() {
                                xefitq_v4_launch_prefill_fp16_exact(
                                    *rt, xefitq_kernels_, lin, xr, suh_ptr, xf_h16_, xf_strip_,
                                    xf_strip_bytes_, nullptr, yr, rows, c_stride, c_col_off, use_suh);
                            });
                    }
                }
                return;
            }
            if (W.exl3_bits2 != 0) {
                if (!out_f32 || c_col_off != 0 || a_stride != W.K || c_stride != W.N) {
                    throw std::runtime_error("NemoChonk: the EXL3 output head writes whole FP32 rows");
                }
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int nr = std::min(16, M - r0);
                    rt->launch(k_x3_head_rot, (uint32_t)(W.K / 128), (uint32_t)nr, 1, 16, 1, 1,
                               static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)W.K * 2, W.suh, x3_head_a, nr, W.K);
                    rt->launch(k_x3_head_dec, (uint32_t)((W.N + 127) / 128), 1, 1, 512, 1, 1,
                               x3_head_a, W.w_dev, W.svh, static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)W.N * 4,
                               nr, W.N, W.K, 1);
                }
                return;
            }
            if (W.is_i4_g32) {
                if (M != 1 || !out_f32 || c_col_off != 0 || k_q4_0_gemv == nullptr) {
                    throw std::runtime_error("NemoChonk: Q4_0 shadow head requires M==1 FP32 output");
                }
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                rt->launch(k_q4_0_gemv, n_wg, 1, 1, 128, 1, 1,
                           A, W.w_dev, W.w_sc_dev, C, W.N, W.K);
                return;
            }
            if (W.is_i8_row) {
                if (can_m16) {
                    const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                    rt->launch(k_i8_row_gemv_m16, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                    return;
                }
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * (out_f32 ? 4 : 2);
                    rt->launch(k_i8_row_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            if (out_f32 && !W.is_fp8 && W.N <= 1024 && (W.K % 512 == 0)) {
                if (M <= 4) {
                    rt->launch(k_bf16_narrow_gemv_f32, (uint32_t)W.N, 1, 1, 64, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    return;
                }
                if (can_m16) {
                    rt->launch(k_bf16_narrow_gemv_f32_m16, (uint32_t)W.N, 1, 1, 64, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    return;
                }
            }
            if (M <= 4 && (W.K % 128 == 0)) {
                if (W.is_fp8) {
                    if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                    if (narrow_fp8) {
                        rt->launch(k_fp8_narrow_gemv, (uint32_t)W.N, 1, 1, 64, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else if (W.K <= 1024) {
                        const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                        rt->launch(k_fp8_smallk_gemv, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else if (M > 0 && W.K % 256 == 0 && W.N % 8 == 0 && a_stride % 8 == 0 && k_fp8_full[M]) {
                        rt->launch(k_fp8_full[M], (uint32_t)(W.N / 8), 1, 1, 64, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else {
                        const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                        rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    }
                } else {
                    const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                    rt->launch(k_bf16_gemv, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            // Single-pass weight-sharing M=5..16 (128-GRF SWAR pair8 for M=5..8 wide FP8, _m16 for M=5..16)
            if (can_m16 && (slot_step || (W.is_fp8 && M <= 8))) {
                if (W.is_fp8) {
                    if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                    if (narrow_fp8) {
                        rt->launch(k_fp8_narrow_gemv_m16, (uint32_t)W.N, 1, 1, 64, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else if (k_fp8_pair8 &&
                               nc_dflash_pair8_shape(M, W.N, W.K, a_stride, A, W.w_dev)) {
                        const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                        rt->launch(k_fp8_pair8, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else if (W.K <= 1024) {
                        const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                        rt->launch(k_fp8_smallk_gemv_m16, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    } else {
                        const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                        rt->launch(k_fp8_gemv_m16, n_wg, 1, 1, 128, 1, 1,
                                   A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                    }
                } else {
                    const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                    rt->launch(k_bf16_gemv_m16, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            // Fallback for older kernel packs without _m16: small prefill tail chunks (M=5..8) on FP8 weights
            if (W.is_fp8 && M <= 8 && (W.K % 128 == 0)) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                const uint32_t n_wg = (uint32_t)((W.N + 15) / 16);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * 2;
                    rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off);
                }
                return;
            }
            const uint32_t m_groups = (uint32_t)((M + 31) / 32);
            if (W.is_fp8) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                const bool can_i8_nt = (M >= 128) && !slot_step && (s_w_bf16 != nullptr) &&
                                       (k_act_bf16_to_i8_g128 != nullptr) && (k_fp8_dequant_i8_g128_t != nullptr) &&
                                       (k_i8_xmx_gemm_nt_g128 != nullptr) &&
                                       (W.K % 128 == 0) && (W.N % 16 == 0) && (a_stride % 8 == 0) &&
                                       (c_stride % 8 == 0) && (c_col_off % 8 == 0) &&
                                       !env_flag_on("XE_NC_NO_I8_DENSE_PRE") && !env_flag_on("XE_NC_NO_GEMM_NT");
                if (can_i8_nt) {
                    auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
                    const size_t total_b = s_w_bf16_elems * 2ULL;
                    const size_t k128 = (size_t)(W.K >> 7);
                    const size_t a_i8_b = align256((size_t)M * (size_t)W.K);
                    const size_t a_sc_b = align256(k128 * (size_t)M * sizeof(float));
                    const size_t a_tot = a_i8_b + a_sc_b;
                    const size_t w_min_b = align256(128ULL * (size_t)W.K) + align256(128ULL * k128 * sizeof(float));
                    if (a_tot + w_min_b <= total_b) {
                        const size_t rem_b = total_b - a_tot;
                        const size_t w_full_b = align256((size_t)W.N * (size_t)W.K) +
                                                align256((size_t)W.N * k128 * sizeof(float));
                        int strip_n = W.N;
                        if (w_full_b > rem_b) {
                            const size_t per_n = (size_t)W.K + k128 * sizeof(float);
                            strip_n = (int)(((rem_b > 512ULL ? rem_b - 512ULL : 0ULL) / per_n) & ~127ULL);
                            while (strip_n > 128 &&
                                   align256((size_t)strip_n * (size_t)W.K) +
                                       align256((size_t)strip_n * k128 * sizeof(float)) > rem_b) {
                                strip_n -= 128;
                            }
                        }
                        if (strip_n >= 128 || strip_n == W.N) {
                            auto* base = static_cast<uint8_t*>(s_w_bf16);
                            void* a_i8 = base;
                            void* a_sc = base + a_i8_b;
                            void* wt_i8 = base + a_tot;
                            rt->launch(k_act_bf16_to_i8_g128, (uint32_t)M, 1, 1, 256, 1, 1,
                                       A, a_i8, a_sc, M, W.K, a_stride);
                            const int K32 = W.K >> 5;
                            const uint32_t gy = (uint32_t)((M + 255) / 256);
                            for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                                const int nr = std::min(strip_n, W.N - n0);
                                void* wt_sc = base + a_tot + align256((size_t)nr * (size_t)W.K);
                                void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                                void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                                rt->launch(k_fp8_dequant_i8_g128_t, (uint32_t)((nr + 63) / 64), (uint32_t)k128, 1,
                                           64, 1, 1, wp, sp, wt_i8, wt_sc, nr, W.K);
                                const uint32_t gx = (uint32_t)((nr + 127) / 128);
                                rt->launch(k_i8_xmx_gemm_nt_g128, gx, gy, 1, 512, 1, 1,
                                           a_i8, a_sc, wt_i8, wt_sc, C, M, nr, W.K, c_stride, c_col_off + n0);
                            }
                            return;
                        }
                    }
                }
                const bool can_nt = (M >= 32) && (s_w_bf16 != nullptr) && (W.K % 32 == 0) && (W.N % 16 == 0) &&
                                    (a_stride % 8 == 0) && (c_stride % 8 == 0) &&
                                    (s_w_bf16_elems >= (size_t)128 * (size_t)W.K) && !env_flag_on("XE_NC_NO_GEMM_NT");
                if (can_nt) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const int K32 = W.K >> 5;
                    const uint32_t gy = (uint32_t)((M + 255) / 256);
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                        void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                        rt->launch(k_fp8_dequant_bf16_t, (uint32_t)((nr + 63) / 64), (uint32_t)(W.K / 32), 1, 64, 1, 1,
                                   wp, sp, s_w_bf16, nr, W.K);
                        const uint32_t gx = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_bf16_xmx_gemm_nt, gx, gy, 1, 512, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0);
                    }
                    return;
                }
                if (s_w_bf16 != nullptr && (W.K % 256 == 0) && s_w_bf16_elems >= (size_t)128 * (size_t)W.K) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const int K32 = W.K >> 5;
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                        void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                        rt->launch(k_fp8_dequant_bf16, (uint32_t)nr, (uint32_t)(W.K / 256), 1, 256, 1, 1,
                                   wp, sp, s_w_bf16, nr, W.K);
                        const uint32_t ng = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_bf16_xmx_gemm, m_groups * ng, 1, 1, 128, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0, 0);
                    }
                    return;
                }
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_fp8_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
            } else {
                const bool can_bf16_nt = (M >= 32) && (s_w_bf16 != nullptr) && (W.K % 32 == 0) &&
                                         (W.N % 16 == 0) && (a_stride % 8 == 0) && (c_stride % 8 == 0) &&
                                         (s_w_bf16_elems >= (size_t)128 * (size_t)W.K) && !env_flag_on("XE_NC_NO_GEMM_NT");
                if (can_bf16_nt) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const uint32_t gy = out_f32 ? (uint32_t)((M + 127) / 128) : (uint32_t)((M + 255) / 256);
                    ze_kernel_handle_t k_nt = out_f32 ? k_bf16_xmx_gemm_nt_f32 : k_bf16_xmx_gemm_nt;
                    const uint32_t lsz = out_f32 ? 256u : 512u;
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K * 2ULL;
                        rt->launch(k_bf16_transpose_t, (uint32_t)((nr + 63) / 64), (uint32_t)(W.K / 32), 1, 64, 1, 1,
                                   wp, s_w_bf16, nr, W.K);
                        const uint32_t gx = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_nt, gx, gy, 1, lsz, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0);
                    }
                    return;
                }
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_bf16_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
            }
        };
        if (ts_name != nullptr) {
            rt->ts_project(M, ts_layer, ts_name, [&] { return W.bytes; }, dispatch);
        } else {
            dispatch();
        }
    }

    void launch_tp_barrier_peer(int rank) {
        rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
    }

    void tp2_allreduce_bf16(int M, int H, void* buf) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = tp_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (H % 8 == 0)) {
                ++tp_epoch;
                const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                rt->launch(k_tp2_ar_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                           buf, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, M, H, slot_bf16_stride);
                return;
            }
            const bool use_i8_ar = nc_tp_i8_collectives(std::getenv("XE_NC_TP_I8_AR"), opt.tp_collective_i8) && (H % 4 == 0);
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                if (use_i8_ar) {
                    const bool use_bcs_p2p = (tp_pack_local_dev != nullptr && rt->has_copy_engine() && !env_flag_on("XE_NC_NO_P2P_BCS_AR"));
                    if (use_bcs_p2p) {
                        const size_t packed_bytes = core::tp_int8_row_f32_slice_bytes(nr, H);
                        ze_event_handle_t ev4 = rt->copy_event(4);
                        ze_event_handle_t ev5 = rt->copy_event(5);
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, tp_pack_local_dev, nr, H, 0, 0);
                        core::tp_bcs_handoff_copy(*rt, ev4, peer_slot, tp_pack_local_dev, packed_bytes, ev5);
                        core::tp_ccs_finish_bcs_and_barrier(*rt, ev5, [&] { launch_tp_barrier_peer(rank); });
                    } else if (tp_pack_local_dev != nullptr && env_flag_on("XE_NC_P2P_DMA_COPY")) {
                        const size_t packed_bytes = core::tp_int8_row_f32_slice_bytes(nr, H);
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, tp_pack_local_dev, nr, H, 0, 0);
                        rt->d2d(peer_slot, tp_pack_local_dev, packed_bytes);
                        launch_tp_barrier_peer(rank);
                        rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                    } else {
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src, src, peer_slot, nr, H, 0, 0);
                        launch_tp_barrier_peer(rank);
                        rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                    }
                    rt->launch(k_tp2_ar_unpack_add_i8, (uint32_t)nr, 1, 1, 256, 1, 1, src, my_slot, nr, H);
                } else {
                    rt->d2d(peer_slot, src, bytes);
                    launch_tp_barrier_peer(rank);
                    rt->barrier();
                    rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                               src, my_slot, (int64_t)elems, rank);
                }
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                           src, tp_recv_dev, (int64_t)elems, rank);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    // Exchange disjoint byte slices between TP-2 ranks (my_src -> peer's peer_dst) via P2P BCS or host relay.
    void tp2_exchange_bytes(const void* my_src, size_t my_bytes, void* peer_dst, size_t peer_bytes) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = tp_rank();
        const int other = 1 - rank;
        const size_t max_bytes = std::max(my_bytes, peer_bytes);
        if (max_bytes == 0 || tp_slot_bytes == 0) return;
        for (size_t off = 0; off < max_bytes; off += tp_slot_bytes) {
            const size_t send_n = (off < my_bytes) ? std::min(tp_slot_bytes, my_bytes - off) : 0ULL;
            const size_t recv_n = (off < peer_bytes) ? std::min(tp_slot_bytes, peer_bytes - off) : 0ULL;
            if (peer->p2p) {
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                bool bcs_used = false;
                if (send_n > 0) {
                    const void* src_p = static_cast<const uint8_t*>(my_src) + off;
                    if (rt->has_copy_engine() && !env_flag_on("XE_NC_NO_P2P_BCS_AR")) {
                        core::tp_bcs_handoff_copy(*rt, rt->copy_event(4), peer_slot, src_p, send_n, rt->copy_event(5));
                        bcs_used = true;
                    } else {
                        rt->d2d(peer_slot, src_p, send_n);
                    }
                }
                if (bcs_used) {
                    core::tp_ccs_finish_bcs_and_barrier(*rt, rt->copy_event(5), [&] { launch_tp_barrier_peer(rank); });
                } else {
                    launch_tp_barrier_peer(rank);
                    rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                }
                if (recv_n > 0) {
                    rt->d2d(static_cast<uint8_t*>(peer_dst) + off, my_slot, recv_n);
                }
            } else {
                if (send_n > 0) {
                    rt->d2h(tp_host_buf, static_cast<const uint8_t*>(my_src) + off, send_n);
                }
                rt->sync();
                peer->host_barrier(2);
                if (recv_n > 0) {
                    rt->h2d(static_cast<uint8_t*>(peer_dst) + off, peer->rank_host[other], recv_n);
                }
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    // On large Xe2 devices one work group per query leaves most execution
    // units idle during the repeated scans. The 32-group cut has the same
    // tie order and its extra launches pay off even at modest lengths.
    bool decode_radix(int rows, int sl) const {
        return rows <= 4 && sl > 4096 && rt->arch_tag_ == "bmg_g31" && s_idx_hist && k_dsa_idx_score_pair &&
               !env_flag_on("XE_NC_SINGLE_TOPK") && !env_flag_on("XE_NC_NO_DECODE_RADIX");
    }

    void run_idx_radix(int nm, int row_sp, int seq_len, int topk, void* pos_p, void* tk_ptr) {
        for (int pass = 0; pass < 3; ++pass) {
            rt->launch(k_dsa_topk_hist_wg, 32, (uint32_t)nm, 1, 256, 1, 1,
                       s_idx_scores, s_idx_meta, s_idx_hist, row_sp, seq_len, pass, pos_p);
            rt->launch(k_dsa_topk_pick, (uint32_t)nm, 1, 1, 256, 1, 1,
                       s_idx_hist, s_idx_meta, topk, pass);
        }
        rt->launch(k_dsa_topk_wg_count, 32, (uint32_t)nm, 1, 256, 1, 1,
                   s_idx_scores, s_idx_meta, s_idx_wg_cnt, row_sp, seq_len, pos_p);
        rt->launch(k_dsa_topk_wg_scatter, 32, (uint32_t)nm, 1, 256, 1, 1,
                   s_idx_scores, s_idx_meta, s_idx_wg_cnt, tk_ptr, row_sp, seq_len, topk, pos_p);
    }

    // A view into one slot between batched projections.
    struct DsaRow {
        int index;
        void *kv, *idx_k, *idx_sc;
    };
    void run_dsa(DsaWeights& dsa, void* x_norm, void* out_buf, int M, int start_pos, bool fp8_kv, int topk,
                 int ts_layer = -2, bool defer_ar = false, const DsaRow* row = nullptr) {
        const int D = cfg.dim;
        const int H = local_dsa_heads();
        const int H256 = H * cfg.head_dim;
        const int qkv_stride = H256 + 512;
        const int seq_len = start_pos + M;
        const size_t r0 = row ? (size_t)row->index : 0ULL;
        void* qkv_p = static_cast<uint8_t*>(s_dsa_qkv) + r0 * (size_t)qkv_stride * 2;
        void* kw_p = s_idx_kw;
        void* attn_p = static_cast<uint8_t*>(s_dsa_attn) + r0 * (size_t)H256 * 2;
        void* const kv_c = row ? row->kv : dsa.kv_cache;
        void* const idx_k_c = row ? row->idx_k : dsa.idx_k_fp8;
        void* const idx_sc_c = row ? row->idx_sc : dsa.idx_k_sc;

        // 1. Fused QKV projection -> [M, H*256 + 256 + 256]
        if (!row) run_linear(dsa.wqkv, x_norm, qkv_p, M, D, qkv_stride, 0, false, ts_layer, "dsa_wqkv");

        // 2. Store K & V into KV cache
        void* pos_p = active_pos_dev ? active_pos_dev : dev_null_pos_buf;
        if (fp8_kv) {
            rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                       qkv_p, qkv_p, kv_c, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256, pos_p, dsa.kv_blk);
        } else {
            rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                       qkv_p, qkv_p, kv_c, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256, pos_p, dsa.kv_blk);
        }

        // 3. Always update Indexer K cache so future long-context steps (> topk) have exact keys (zero d2d_2d!).
        const int n_idx_heads = dsa.idx_wq_b.N / 128;
        const int kw_stride = 128 + n_idx_heads;
        if (dsa.has_indexer) {
            run_linear(dsa.idx_wk_wproj, x_norm, kw_p, M, D, kw_stride, 0, false);
            rt->launch(k_dsa_idx_k_store_fp8, (uint32_t)M, 1, 1, 128, 1, 1,
                       kw_p, dsa.idx_k_ln_w, dsa.idx_k_ln_b, idx_k_c, idx_sc_c,
                       start_pos, kw_stride, cfg.dsa_norm_eps, pos_p, dsa.idx_blk, dsa.sc_blk);
        }

        // 4. Only run indexer Q + scoring + radix top-k on rows where (start_pos + m + 1) > topk!
        //    Rows with pos < topk are 100% dense causal -> run fast 4-token KV-reusing m4 FlashAttention!
        const bool is_sparse = dsa.has_indexer && (seq_len > topk);
        const int dense_m = (is_sparse && M > kSplitKMaxM && fp8_kv && (H % 8 == 0) && start_pos < topk)
                                ? std::min(M, topk - start_pos)
                                : 0;
        const int sparse_m = M - dense_m;
        if (is_sparse && sparse_m > 0) {
            // Replicated indexer work on TP-2: shard query rows 50/50 across ranks only when seq_len > topk * 8
            // (at short context 4K, 8-layer indexer compute is <1 ms while P2P exchange + barriers cost ~6-9 ms).
            const bool tp_shard_idx = (tp_size() == 2 && opt.ep_peer != nullptr && !row && !slot_step &&
                                       !active_pos_dev && !active_tree && sparse_m >= 64 && seq_len > topk * 8 &&
                                       !env_flag_on("XE_NC_NO_TP_IDX_SHARD"));
            int my_m0 = 0, my_m = sparse_m, peer_m0 = 0, peer_m = 0;
            if (tp_shard_idx) {
                int m_split = ((sparse_m / 2) + 31) & ~31;
                if (m_split >= sparse_m) m_split = sparse_m / 2;
                if (tp_rank() == 0) {
                    my_m0 = 0; my_m = m_split; peer_m0 = m_split; peer_m = sparse_m - m_split;
                } else {
                    my_m0 = m_split; my_m = sparse_m - m_split; peer_m0 = 0; peer_m = m_split;
                }
            }
            void* x_sp = static_cast<uint8_t*>(x_norm) + (size_t)(dense_m + my_m0) * (size_t)D * 2;
            void* kw_sp = static_cast<uint8_t*>(kw_p) + (size_t)(dense_m + my_m0) * (size_t)kw_stride * 2;
            rt->launch(k_layernorm, (uint32_t)my_m, 1, 1, 256, 1, 1,
                       x_sp, dsa.idx_q_ln_w, dsa.idx_q_ln_b, s_idx_q_in, D, cfg.dsa_norm_eps);
            run_linear(dsa.idx_wq_b, s_idx_q_in, s_idx_q, my_m, D, n_idx_heads * 128, 0, false);
            const float w_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt((float)n_idx_heads));
            rt->launch(k_dsa_idx_q_quant_fp8, (uint32_t)my_m, (uint32_t)n_idx_heads, 1, 128, 1, 1,
                       s_idx_q, kw_sp, s_idx_q_fp8, s_idx_w_sc, n_idx_heads, kw_stride, 128, w_scale);
            const uint32_t score_gx = active_pos_dev ? (uint32_t)(((seq_len + 1023) / 1024) * 8)
                                                     : (uint32_t)((seq_len + 127) / 128);
            const int step_m = nc_indexer_dynamic_batch_rows(idx_score_rows_cap, opt.max_seq_len, seq_len,
                                                             my_m, active_pos_dev != nullptr);
            const int n_blocks = (seq_len + 7) / 8;
            for (int m0 = 0; m0 < my_m; m0 += step_m) {
                const int nm = std::min(step_m, my_m - m0);
                const int row_sp = start_pos + dense_m + my_m0 + m0;
                void* q_ptr = static_cast<uint8_t*>(s_idx_q_fp8) + (size_t)m0 * (size_t)n_idx_heads * 128;
                void* w_ptr = static_cast<uint8_t*>(s_idx_w_sc) + (size_t)m0 * (size_t)n_idx_heads * 4;
                void* tk_ptr = static_cast<uint8_t*>(s_idx_topk) + (size_t)(dense_m + my_m0 + m0) * (size_t)topk * 4;
                const bool use_bm_topk = (!slot_step && !active_pos_dev && !active_tree && (n_idx_heads % 4 == 0) &&
                                          nm >= 8 && seq_len > topk * 8 &&
                                          k_dsa_idx_score_fp8_xmx_bm != nullptr &&
                                          k_dsa_topk_blockmax != nullptr && s_idx_bmax != nullptr &&
                                          (size_t)nm * (size_t)n_blocks <= idx_bmax_cap_elems &&
                                          !env_flag_on("XE_NC_NO_IDX_XMX") && !env_flag_on("XE_NC_NO_BLOCKMAX_TOPK"));
                if (use_bm_topk) {
                    const uint32_t n_qtiles = (uint32_t)((nm + 31) / 32);
                    const uint32_t n_kblks = (uint32_t)((seq_len + 127) / 128);
                    rt->launch(k_dsa_idx_score_fp8_xmx_bm, n_qtiles * n_kblks, 1, 1, 128, 1, 1,
                               q_ptr, w_ptr, idx_k_c, idx_sc_c, s_idx_scores, s_idx_bmax,
                               nm, row_sp, seq_len, n_idx_heads, dsa.idx_blk, dsa.sc_blk);
                    rt->launch(k_dsa_topk_blockmax, (uint32_t)nm, 1, 1, 256, 1, 1,
                               s_idx_scores, s_idx_bmax, tk_ptr, row_sp, seq_len, topk, pos_p);
                } else {
                    const bool parallel_cut = !active_tree && decode_radix(nm, seq_len);
                    const int max_bm_blocks = ((active_pos_dev ? opt.max_seq_len : seq_len) + 7) / 8;
                    const bool use_dec_bm_topk = (!parallel_cut && !active_tree && nm <= 16 && seq_len > topk * 8 &&
                                                  k_dsa_idx_score_fp8_bm != nullptr &&
                                                  k_dsa_topk_blockmax_dec != nullptr && s_idx_bmax != nullptr &&
                                                  (size_t)nm * (size_t)max_bm_blocks <= idx_bmax_cap_elems &&
                                                  !env_flag_on("XE_NC_NO_DECODE_BM_TOPK"));
                    if (use_dec_bm_topk) {
                        // Replay-safe 128-GRF block-max decode path: 2 launches instead of 9 (cuts 56 launches/step + 8x top-k DRAM!).
                        rt->launch(k_dsa_idx_score_fp8_bm, score_gx, (uint32_t)nm, 1, 128, 1, 1,
                                   q_ptr, w_ptr, idx_k_c, idx_sc_c, s_idx_scores, s_idx_bmax,
                                   row_sp, seq_len, n_idx_heads, pos_p, dsa.idx_blk, dsa.sc_blk);
                        rt->launch(k_dsa_topk_blockmax_dec, (uint32_t)nm, 1, 1, 256, 1, 1,
                                   s_idx_scores, s_idx_bmax, tk_ptr, row_sp, seq_len, topk, pos_p);
                    } else {
                        // Verification needs the serial reduction order and replay's dynamic position buffer.
                        const auto grouped = nm == 3 ? k_dsa_idx_score_triple : k_dsa_idx_score_pair;
                        if (parallel_cut && n_idx_heads == 4 && nm >= 2 && grouped) {
                            const uint32_t wg = nm == 3 ? 64 : 16;
                            rt->launch(grouped, score_gx * (128 / wg), nm == 4 ? 2 : 1, 1, wg, 1, 1,
                                       q_ptr, w_ptr, idx_k_c, idx_sc_c, s_idx_scores,
                                       row_sp, seq_len, pos_p, dsa.idx_blk, dsa.sc_blk);
                        } else if (!slot_step && !active_pos_dev && (n_idx_heads % 4 == 0) && nm >= 8 && !env_flag_on("XE_NC_NO_IDX_XMX")) {
                            rt->launch(k_dsa_idx_score_fp8_xmx, score_gx, (uint32_t)((nm + 15) / 16), 1, 128, 1, 1,
                                       q_ptr, w_ptr, idx_k_c, idx_sc_c, s_idx_scores,
                                       nm, row_sp, seq_len, n_idx_heads, dsa.idx_blk, dsa.sc_blk);
                        } else {
                            rt->launch(k_dsa_idx_score_fp8, score_gx, (uint32_t)nm, 1, 128, 1, 1,
                                       q_ptr, w_ptr, idx_k_c, idx_sc_c, s_idx_scores,
                                       row_sp, seq_len, n_idx_heads, pos_p, dsa.idx_blk, dsa.sc_blk);
                        }
                        if (active_tree) {
                            static_assert(NcDFlashTree::capacity + 1 <= kSplitKMaxM);
                            if (active_pos_dev && k_tree_mask_dev) {
                                rt->launch(k_tree_mask_dev, 1, (uint32_t)nm, 1, 16, 1, 1,
                                           s_idx_scores, verify_masks(), pos_p, dense_m + my_m0 + m0);
                            } else {
                                rt->launch(k_tree_mask, 1, (uint32_t)nm, 1, 16, 1, 1,
                                           s_idx_scores, verify_masks(), start_pos, seq_len, dense_m + my_m0 + m0);
                            }
                        }
                        if (parallel_cut || (nm <= 16 && seq_len >= 24576 && s_idx_hist && !env_flag_on("XE_NC_SINGLE_TOPK"))) {
                            run_idx_radix(nm, row_sp, seq_len, topk, pos_p, tk_ptr);
                        } else {
                            rt->launch(k_dsa_topk_sorted, (uint32_t)nm, 1, 1, 256, 1, 1,
                                       s_idx_scores, tk_ptr, row_sp, seq_len, topk, pos_p);
                        }
                    }
                }
            }
            if (tp_shard_idx) {
                const void* my_tk = static_cast<const uint8_t*>(s_idx_topk) + (size_t)(dense_m + my_m0) * (size_t)topk * sizeof(int32_t);
                void* peer_tk = static_cast<uint8_t*>(s_idx_topk) + (size_t)(dense_m + peer_m0) * (size_t)topk * sizeof(int32_t);
                tp2_exchange_bytes(my_tk, (size_t)my_m * (size_t)topk * sizeof(int32_t),
                                   peer_tk, (size_t)peer_m * (size_t)topk * sizeof(int32_t));
            }
        }

        // 5. Split-K FlashDecoding for decode/verify; XMX DPAS MQA FlashAttention for FP8 KV prefill!
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        if (M <= kSplitKMaxM) {
            const int max_steps = is_sparse ? topk : seq_len;
            const int n_splits = std::max(1, (max_steps + kSplitKChunk - 1) / kSplitKChunk);
            const int tree_stride = (active_pos_dev && active_tree && !is_sparse)
                                        ? std::min(topk, n_splits * kSplitKChunk)
                                        : max_steps;
            // Dense trees share one index table across blocks. A batch
            // straddling the cutoff needs fresh indices after each top-k.
            if (active_tree && start_pos < topk && (!fast_verify || is_sparse)) {
                if (active_pos_dev && k_tree_dense_dev) {
                    rt->launch(k_tree_dense_dev, (uint32_t)((tree_stride + 127) / 128), (uint32_t)M, 1, 128, 1, 1,
                               s_idx_topk, verify_masks(), pos_p, tree_stride);
                } else {
                    rt->launch(k_tree_dense, (uint32_t)((tree_stride + 127) / 128), (uint32_t)M, 1, 128, 1, 1,
                               s_idx_topk, verify_masks(), start_pos, tree_stride);
                }
            }
            const int key_stride = active_tree ? tree_stride : topk;
            const int use_indices = (is_sparse || active_tree) ? 1 : 0;
            if (fp8_kv) {
                rt->launch(k_dsa_attn_fp8_splitk, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                           qkv_p, kv_c, s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                           start_pos, H, qkv_stride, key_stride, use_indices, attn_scale, n_splits, pos_p, dsa.kv_blk);
            } else {
                rt->launch(k_dsa_attn_bf16_splitk, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                           qkv_p, kv_c, s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                           start_pos, H, qkv_stride, key_stride, use_indices, attn_scale, n_splits, pos_p, dsa.kv_blk);
            }
            rt->launch(k_dsa_splitk_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1,
                       s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out, attn_p, H, n_splits);
        } else if (fp8_kv && !is_sparse && (H % 8 == 0)) {
            if (s_w_bf16 != nullptr && (size_t)seq_len * 512ULL <= s_w_bf16_elems && !env_flag_on("XE_NC_NO_KV_DEQUANT")) {
                rt->launch(k_dsa_kv_dequant_bf16, (uint32_t)seq_len, 1, 1, 64, 1, 1,
                           kv_c, s_w_bf16, seq_len, dsa.kv_blk);
                rt->launch(k_dsa_attn_bf16_xmx_m4, (uint32_t)(H / 8), (uint32_t)((M + 3) / 4), 1, 128, 1, 1,
                           qkv_p, s_w_bf16, attn_p, M, start_pos, H, qkv_stride, attn_scale);
            } else {
                rt->launch(k_dsa_attn_fp8_xmx_m4, (uint32_t)(H / 8), (uint32_t)((M + 3) / 4), 1, 128, 1, 1,
                           qkv_p, kv_c, attn_p, M, start_pos, H, qkv_stride, attn_scale, dsa.kv_blk);
            }
        } else if (fp8_kv && (H % 8 == 0)) {
            // Below the s_w_bf16 capacity (~80K rows), amortizing one BF16 KV dequant across all M queries
            // avoids inline FP8 unpack in the 2048-key loop; above the cap, k_dsa_attn_fp8_xmx_v2 replaces the
            // legacy 4-SG K_slm kernel with an 8-SG 32-key/iter direct-FP8 XMX kernel (eliminating the 80K cliff).
            const bool use_deq_kv = (s_w_bf16 != nullptr && (size_t)seq_len * 512ULL <= s_w_bf16_elems &&
                                     !env_flag_on("XE_NC_NO_KV_DEQUANT"));
            const bool use_fp8_v2 = (!use_deq_kv && k_dsa_attn_fp8_xmx_v2 != nullptr && !env_flag_on("XE_NC_NO_FP8_ATTN_V2"));
            if (use_deq_kv) {
                rt->launch(k_dsa_kv_dequant_bf16, (uint32_t)seq_len, 1, 1, 64, 1, 1,
                           kv_c, s_w_bf16, seq_len, dsa.kv_blk);
            }
            if (dense_m > 0) {
                if (use_deq_kv) {
                    rt->launch(k_dsa_attn_bf16_xmx_m4, (uint32_t)(H / 8), (uint32_t)((dense_m + 3) / 4), 1, 128, 1, 1,
                               qkv_p, s_w_bf16, attn_p, dense_m, start_pos, H, qkv_stride, attn_scale);
                } else {
                    rt->launch(k_dsa_attn_fp8_xmx_m4, (uint32_t)(H / 8), (uint32_t)((dense_m + 3) / 4), 1, 128, 1, 1,
                               qkv_p, kv_c, attn_p, dense_m, start_pos, H, qkv_stride, attn_scale, dsa.kv_blk);
                }
            }
            if (sparse_m > 0) {
                void* q_sp = static_cast<uint8_t*>(qkv_p) + (size_t)dense_m * (size_t)qkv_stride * 2;
                void* tk_sp = static_cast<uint8_t*>(s_idx_topk) + (size_t)dense_m * (size_t)topk * 4;
                void* o_sp = static_cast<uint8_t*>(attn_p) + (size_t)dense_m * (size_t)H256 * 2;
                if (use_deq_kv) {
                    rt->launch(k_dsa_attn_bf16_xmx, (uint32_t)(H / 8), (uint32_t)sparse_m, 1, 128, 1, 1,
                               q_sp, s_w_bf16, tk_sp, o_sp,
                               start_pos + dense_m, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
                } else if (use_fp8_v2) {
                    rt->launch(k_dsa_attn_fp8_xmx_v2, (uint32_t)(H / 8), (uint32_t)sparse_m, 1, 128, 1, 1,
                               q_sp, kv_c, tk_sp, o_sp,
                               start_pos + dense_m, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, dsa.kv_blk);
                } else {
                    rt->launch(k_dsa_attn_fp8_xmx, (uint32_t)(H / 8), (uint32_t)sparse_m, 1, 64, 1, 1,
                               q_sp, kv_c, tk_sp, o_sp,
                               start_pos + dense_m, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, dsa.kv_blk);
                }
            }
        } else {
            ze_kernel_handle_t k_attn = fp8_kv ? k_dsa_attn_fp8 : k_dsa_attn_bf16;
            rt->launch(k_attn, (uint32_t)((H + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       qkv_p, kv_c, s_idx_topk, attn_p,
                       start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, dsa.kv_blk);
        }

        // 6. Output projection (+ TP-2 AllReduce unless deferred to fused AR+wide_write_read!)
        if (row) return;
        run_linear(dsa.wo, attn_p, out_buf, M, H256, D, 0, false, ts_layer, "dsa_wo");
        if (tp_size() > 1 && !defer_ar) {
            tp2_allreduce_bf16(M, D, out_buf);
        }
    }

    // Batched DSA between projections. Each query has its own causal
    // limit, even when two rows write the same slot. Empty splits do not
    // contribute to the reduction for a shorter sequence.
    void run_dsa_slots(DsaWeights& dsa, int bi, int M, int topk, bool two_pairs) {
        const int D = cfg.dim;
        const int H = local_dsa_heads();
        const int H256 = H * cfg.head_dim;
        const int qkv_stride = H256 + 512;
        void* rs = slot_rows_part(0);
        void* rp = slot_rows_part(1);
        const int max_sl = slot_rows_max_seq;
        if (M > kMaxVerify || max_sl < 1 || max_sl > opt.max_seq_len) {
            throw std::logic_error("NemoChonk: shared DSA step outside its row tables");
        }
        rt->launch(k_dsa_kv_store_fp8_slots, (uint32_t)M, 4, 1, 128, 1, 1,
                   s_dsa_qkv, s_dsa_qkv, slot_tab(bi, 2), rs, rp, opt.max_seq_len, qkv_stride, H256, qkv_stride, H256 + 256,
                   dsa.kv_blk);
        const int n_idx_heads = dsa.idx_wq_b.N / 128;
        const int kw_stride = 128 + n_idx_heads;
        if (dsa.has_indexer) {
            run_linear(dsa.idx_wk_wproj, s_x, s_idx_kw, M, D, kw_stride, 0, false);
            rt->launch(k_dsa_idx_k_store_fp8_slots, (uint32_t)M, 1, 1, 128, 1, 1,
                       s_idx_kw, dsa.idx_k_ln_w, dsa.idx_k_ln_b, slot_tab(bi, 3), slot_tab(bi, 4),
                       rs, rp, opt.max_seq_len, kw_stride, cfg.dsa_norm_eps, dsa.idx_blk, dsa.sc_blk);
        }
        if (dsa.has_indexer && max_sl > topk) {  // some row is sparse; dense rows' top-k is never read
            if (M > idx_score_rows_cap) throw std::logic_error("NemoChonk: shared DSA step exceeds the indexer scratch");
            rt->launch(k_layernorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_x, dsa.idx_q_ln_w, dsa.idx_q_ln_b, s_idx_q_in, D, cfg.dsa_norm_eps);
            run_linear(dsa.idx_wq_b, s_idx_q_in, s_idx_q, M, D, n_idx_heads * 128, 0, false);
            const float w_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt((float)n_idx_heads));
            rt->launch(k_dsa_idx_q_quant_fp8, (uint32_t)M, (uint32_t)n_idx_heads, 1, 128, 1, 1,
                       s_idx_q, s_idx_kw, s_idx_q_fp8, s_idx_w_sc, n_idx_heads, kw_stride, 128, w_scale);
            const int score_stride = (active_pos_dev && slot_kernels_step)
                                         ? std::min(opt.max_seq_len, ((max_sl + 1023) / 1024) * 1024)
                                         : max_sl;
            const uint32_t groups = (uint32_t)((score_stride + 127) / 128);
            // New packs implement per-row bounds in the parallel radix kernels.
            const bool parallel_cut = k_dsa_idx_score_pair_slots && decode_radix(M, score_stride);
            if (two_pairs && n_idx_heads == 4 && parallel_cut) {
                rt->launch(k_dsa_idx_score_pair_slots, (uint32_t)((score_stride + 15) / 16), 2, 1, 16, 1, 1,
                           s_idx_q_fp8, s_idx_w_sc, slot_tab(bi, 3), slot_tab(bi, 4), s_idx_scores, rs, rp,
                           score_stride, dsa.idx_blk, dsa.sc_blk);
            } else {
                rt->launch(k_dsa_idx_score_fp8_slots, groups, (uint32_t)M, 1, 128, 1, 1,
                           s_idx_q_fp8, s_idx_w_sc, slot_tab(bi, 3), slot_tab(bi, 4), s_idx_scores, rs, rp,
                           score_stride, n_idx_heads, dsa.idx_blk, dsa.sc_blk);
            }
            if (parallel_cut) {
                run_idx_radix(M, -1, score_stride, topk, rp, s_idx_topk);
            } else {
                rt->launch(k_dsa_topk_sorted_slots, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_idx_scores, s_idx_topk, rs, rp, score_stride, topk);
            }
        }
        const int max_steps = (dsa.has_indexer && max_sl > topk) ? topk : max_sl;
        const int n_splits = std::max(1, (max_steps + kSplitKChunk - 1) / kSplitKChunk);
        if (n_splits > (cfg.dsa_topk + kSplitKChunk - 1) / kSplitKChunk || M > kSplitKMaxM) {
            throw std::logic_error("NemoChonk: shared DSA step exceeds the split-K scratch");
        }
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        rt->launch(k_dsa_attn_fp8_splitk_slots, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                   s_dsa_qkv, slot_tab(bi, 2), s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                   rs, rp, H, qkv_stride, topk, dsa.has_indexer ? 1 : 0, attn_scale, n_splits, dsa.kv_blk);
        rt->launch(k_dsa_splitk_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1,
                   s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out, s_dsa_attn, H, n_splits);
    }

    void ep2_allreduce_latent(int M, int L, void* local_f32_buf, void* norm_w, void* out_bf16) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = eff_ep_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (L % 4 == 0)) {
                ++tp_epoch;
                const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
                rt->launch(k_tp2_ar_latent_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           local_f32_buf, norm_w, out_bf16,
                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, L, slot_f32_stride, cfg.norm_eps);
                return;
            }
            const bool use_i8_ar = nc_tp_i8_collectives(std::getenv("XE_NC_TP_I8_AR"), opt.tp_collective_i8) && (L % 4 == 0);
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                if (use_i8_ar) {
                    if (tp_pack_local_dev != nullptr && env_flag_on("XE_NC_P2P_DMA_COPY")) {
                        const size_t packed_bytes = ((((size_t)nr * (size_t)L) + 15ULL) & ~15ULL) + (size_t)nr * sizeof(float);
                        rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src_chunk, tp_pack_local_dev, nr, L);
                        rt->d2d(peer_slot, tp_pack_local_dev, packed_bytes);
                    } else {
                        rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)nr, 1, 1, 256, 1, 1, src_chunk, peer_slot, nr, L);
                    }
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier(); // Unconditional L1/L2 cache invalidate after peer P2P write to my_slot!
                    rt->launch(k_ep2_ar_unpack_rmsnorm_i8, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src_chunk, my_slot, norm_w, dst_bf16, nr, L, cfg.norm_eps);
                } else {
                    rt->d2d(peer_slot, src_chunk, bytes);
                    rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                    rt->barrier();
                    rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                               src_chunk, my_slot, norm_w, dst_bf16, L, cfg.norm_eps);
                }
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src_chunk, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                           src_chunk, tp_recv_dev, norm_w, dst_bf16, L, cfg.norm_eps);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    int xf_moe_index(int layer_tag) const {
        for (size_t i = 0; i < xf_moe_layer_tags_.size(); ++i) {
            if (xf_moe_layer_tags_[i] == layer_tag) return static_cast<int>(i);
        }
        return -1;
    }

    void xf_moe_ensure_scratch(int pairs) {
        const int cap = std::max(pairs, 16);
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        const int TK = std::max(1, cfg.num_experts_per_tok);
        if (!xf_moe_id_smap_ && E > 0) {
            std::vector<int32_t> id_smap((size_t)E);
            for (int e = 0; e < E; ++e) id_smap[(size_t)e] = e;
            xf_moe_id_smap_bytes_ = (size_t)E * sizeof(int32_t);
            xf_moe_id_smap_ = rt->alloc_device(xf_moe_id_smap_bytes_, 64);
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(xf_moe_id_smap_, id_smap.data(), xf_moe_id_smap_bytes_);
            rt->sync();
        }
        if (pairs <= xf_moe_pair_cap_ && xf_moe_x_ && xf_moe_h_ids_ && xf_moe_a8_ && xf_moe_zero_idx_) return;
        if (xf_moe_x_) rt->free_device(xf_moe_x_, xf_moe_x_bytes_);
        if (xf_moe_h_) rt->free_device(xf_moe_h_, xf_moe_h_bytes_);
        if (xf_moe_y_) rt->free_device(xf_moe_y_, xf_moe_y_bytes_);
        if (xf_moe_ptok_) rt->free_device(xf_moe_ptok_, xf_moe_ptok_bytes_);
        if (xf_moe_a8_) rt->free_device(xf_moe_a8_, xf_moe_a8_bytes_);
        if (xf_moe_sx_) rt->free_device(xf_moe_sx_, xf_moe_sx_bytes_);
        if (xf_moe_zero_idx_) rt->free_device(xf_moe_zero_idx_, xf_moe_zero_idx_bytes_);
        if (xf_moe_h_ids_) rt->free_host(xf_moe_h_ids_);
        if (xf_moe_h_ptok_) rt->free_host(xf_moe_h_ptok_);
        xf_moe_x_bytes_ = (size_t)cap * (size_t)L * 2u;
        xf_moe_h_bytes_ = (size_t)cap * (size_t)I * 2u;
        xf_moe_y_bytes_ = (size_t)cap * (size_t)L * 2u;
        xf_moe_ptok_bytes_ = (size_t)cap * 2u * sizeof(int32_t);
        xf_moe_a8_bytes_ = (size_t)cap * (size_t)std::max(L, I);
        xf_moe_sx_bytes_ = (size_t)cap * sizeof(float);
        xf_moe_zero_idx_bytes_ = (size_t)cap * sizeof(int32_t);
        xf_moe_x_ = rt->alloc_device(xf_moe_x_bytes_, 64);
        xf_moe_h_ = rt->alloc_device(xf_moe_h_bytes_, 64);
        xf_moe_y_ = rt->alloc_device(xf_moe_y_bytes_, 64);
        xf_moe_ptok_ = rt->alloc_device(xf_moe_ptok_bytes_, 64);
        xf_moe_a8_ = rt->alloc_device(xf_moe_a8_bytes_, 64);
        xf_moe_sx_ = rt->alloc_device(xf_moe_sx_bytes_, 64);
        xf_moe_zero_idx_ = rt->alloc_device(xf_moe_zero_idx_bytes_, 64);
        xf_moe_h_ids_ = static_cast<int32_t*>(rt->alloc_host((size_t)cap * sizeof(int32_t), 64));
        xf_moe_h_ptok_ = static_cast<int32_t*>(rt->alloc_host(xf_moe_ptok_bytes_, 64));
        std::vector<int32_t> pair_to_tok((size_t)cap);
        for (int p = 0; p < cap; ++p) pair_to_tok[(size_t)p] = p / TK;
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(xf_moe_zero_idx_, pair_to_tok.data(), xf_moe_zero_idx_bytes_);
            rt->sync();
        }
        xf_moe_pair_cap_ = cap;
    }

    void load_xefitq_moe_slabs(SafetensorsStore& st) {
        if (!xefitq || xf_moe_slabs_.empty()) return;
        const int tp_sz = tp_size();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();
        if (tp_sz != 1 && tp_sz != 2) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slab dispatch supports tp_size 1 or 2");
        }
        if (ep_sz != 1 && ep_sz != 2) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slab dispatch supports ep_size 1 or 2");
        }
        if (ep_rk < 0 || ep_rk >= ep_sz) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slab ep_rank out of range");
        }
        if (ep_sz > 1 && !opt.ep_peer) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slab multi-GPU requires ep_peer coordinator");
        }
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        if (L <= 0 || I <= 0 || (L % 256) != 0 || (I % 256) != 0) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slabs require L and I multiples of 256");
        }
        if (tp_sz > 1 && (L % tp_sz) != 0) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slabs require L divisible by tp_size");
        }
        const size_t n_layers = xf_moe_slabs_.size();
        xf_moe_host_.assign(n_layers, {});
        xf_moe_final_.assign(n_layers, {});
        xf_moe_h_suh_.assign(n_layers, {});
        xf_moe_h_svh_.assign(n_layers, {});
        xf_moe_d_payloads_.assign(n_layers, nullptr);
        xf_moe_d_payload_bytes_.assign(n_layers, 0);
        xf_moe_d_suh_.assign(n_layers, nullptr);
        xf_moe_d_suh_bytes_.assign(n_layers, 0);
        xf_moe_d_svh_.assign(n_layers, nullptr);
        xf_moe_d_svh_bytes_.assign(n_layers, 0);
        xf_moe_d_meta_w1_.assign(n_layers, nullptr);
        xf_moe_d_meta_w2_.assign(n_layers, nullptr);
        xf_moe_d_meta_bytes_.assign(n_layers, 0);
        xf_moe_d_suh_w1_.assign(n_layers, nullptr);
        xf_moe_d_suh_w1_bytes_.assign(n_layers, 0);
        xf_moe_d_svh_w1_.assign(n_layers, nullptr);
        xf_moe_d_svh_w1_bytes_.assign(n_layers, 0);
        xf_moe_d_suh_w2_.assign(n_layers, nullptr);
        xf_moe_d_suh_w2_bytes_.assign(n_layers, 0);
        xf_moe_d_svh_w2_.assign(n_layers, nullptr);
        xf_moe_d_svh_w2_bytes_.assign(n_layers, 0);
        xf_moe_eff_k_.assign(n_layers, 0);
        xf_moe_w2d_.assign(n_layers, false);
        xf_moe_h128_out_.assign(n_layers, false);
        const bool allow_w2d = !env_flag_on("XE_KROQ_NO_W2D") &&
                               !env_flag_on("XE_KROQ_NO_GROUPED_MOE") &&
                               !env_flag_on("XE_KROQ_NO_PRE_M128") &&
                               ((L & 127) == 0) && ((I & 127) == 0);
        int resident_layers = 0;
        for (size_t li = 0; li < n_layers; ++li) {
            const XeFitqMoeExpertShape& shape = xf_moe_slabs_[li].shape;
            const bool zero_pad = (shape.raw_payload_bytes() % kMoeIoAlign) == 0;
            const XeFitqMoeEpPlan ep_plan = plan_xefitq_moe_ep(
                shape, static_cast<uint32_t>(E), ep_rk, ep_sz, /*file_base_offset=*/0ULL,
                /*expert_stride_bytes=*/0ULL, /*require_zero_pad=*/zero_pad);
            xf_moe_slabs_[li].layout = ep_plan.layout;
            const XeFitqMoeSlabLayout& lay = xf_moe_slabs_[li].layout;
            if (lay.expert_stride_bytes == 0 || (lay.expert_stride_bytes % 4096ULL) != 0 ||
                lay.up_off != lay.down_off) {
                throw std::runtime_error("Fail-closed: NemoChonk KroQ 2-proj slab layout invalid");
            }
            const int E_loc = static_cast<int>(ep_plan.local_experts);
            xf_moe_meta_[li].init(shape, static_cast<uint32_t>(E_loc));
            auto& host = xf_moe_host_[li];
            host.assign((size_t)lay.total_slab_bytes(), 0);
            const uint32_t suh_stride = (uint32_t)(L + I);
            const uint32_t svh_stride = (uint32_t)(I + L);
            xf_moe_final_[li].assign((size_t)E_loc, XeFitqV4SlabExpertMeta{});
            xf_moe_h_suh_[li].assign((size_t)E_loc * suh_stride, 0);
            xf_moe_h_svh_[li].assign((size_t)E_loc * svh_stride, 0);
            std::vector<uint16_t> h_suh_w1((size_t)(2 * I) + (size_t)E_loc * (size_t)L, 0);
            std::vector<uint16_t> h_svh_w1((size_t)(2 * L) + (size_t)E_loc * (size_t)I, 0);
            std::vector<uint16_t> h_suh_w2((size_t)(2 * L) + (size_t)E_loc * (size_t)I, 0);
            std::vector<uint16_t> h_svh_w2((size_t)(2 * I) + (size_t)E_loc * (size_t)L, 0);
            std::vector<XeFitqV4MoeExpertDevMeta> h_meta_w1((size_t)E_loc);
            std::vector<XeFitqV4MoeExpertDevMeta> h_meta_w2((size_t)E_loc);
            const uint64_t max_w = std::max(lay.up_off - lay.gate_off, lay.expert_raw_bytes - lay.down_off);
            const uint64_t max_aux = (uint64_t)std::max(L, I) * 2ULL;
            std::vector<uint8_t> exp_k4((size_t)E_loc, 0), exp_k3((size_t)E_loc, 0), exp_h128((size_t)E_loc, 0);
            std::atomic<int> next_le{0};
            std::exception_ptr worker_exc;
            std::mutex exc_mu;
            const unsigned nth = std::min<unsigned>(
                std::max(1u, std::min(8u, std::thread::hardware_concurrency())), (unsigned)E_loc);
            auto worker = [&]() {
                try {
                    for (;;) {
                        const int le = next_le.fetch_add(1, std::memory_order_relaxed);
                        if (le >= E_loc) break;
                        const int ge = ep_plan.global_expert_id(static_cast<uint32_t>(le));
                        const std::string ep = nc_exl3_expert_base(xf_moe_prefixes_[li], ge);
                        XeFitqV4SlabProjHostPrep w1 = prepare_xefitq_v4_slab_proj_meta(
                            st, ep + "w1", (uint32_t)I, (uint32_t)L, max_w, max_aux);
                        XeFitqV4SlabProjHostPrep w2 = prepare_xefitq_v4_slab_proj_meta(
                            st, ep + "w2", (uint32_t)L, (uint32_t)I, max_w, max_aux);
                        std::vector<uint8_t> p1(w1.tv_payload->nbytes), p2(w2.tv_payload->nbytes);
                        st.read_tensor(*w1.tv_payload, p1.data());
                        st.read_tensor(*w2.tv_payload, p2.data());
                        pack_xefitq_moe_expert_payload(
                            lay, p1, {}, p2,
                            std::span<uint8_t>(host.data() + (size_t)le * (size_t)lay.expert_stride_bytes,
                                               (size_t)lay.expert_stride_bytes));
                        std::vector<uint8_t> suh1(w1.tv_suh->nbytes), suh2(w2.tv_suh->nbytes);
                        st.read_tensor(*w1.tv_suh, suh1.data());
                        st.read_tensor(*w2.tv_suh, suh2.data());
                        std::vector<uint16_t> svh1(w1.tv_svh->nbytes / 2u), svh2(w2.tv_svh->nbytes / 2u);
                        st.read_tensor(*w1.tv_svh, svh1.data());
                        st.read_tensor(*w2.tv_svh, svh2.data());
                        auto& fin = xf_moe_final_[li][(size_t)le];
                        fin.proj[0] = w1.meta;
                        fin.proj[2] = w2.meta;
                        uint16_t* suh_base = xf_moe_h_suh_[li].data() + (size_t)le * suh_stride;
                        uint16_t* svh_base = xf_moe_h_svh_[li].data() + (size_t)le * svh_stride;
                        finalize_xefitq_v4_slab_proj_host(fin.proj[0], w1.s_row, suh1.data(), suh_base, svh1.data());
                        finalize_xefitq_v4_slab_proj_host(fin.proj[2], w2.s_row, suh2.data(), suh_base + L, svh2.data());
                        std::memcpy(svh_base, svh1.data(), svh1.size() * sizeof(uint16_t));
                        std::memcpy(svh_base + I, svh2.data(), svh2.size() * sizeof(uint16_t));
                        fin.populated = true;
                        uint16_t* dst_suh1 = h_suh_w1.data() + (size_t)(2 * I) + (size_t)le * (size_t)L;
                        uint16_t* dst_suh2 = h_suh_w2.data() + (size_t)(2 * L) + (size_t)le * (size_t)I;
                        std::memcpy(dst_suh1, suh_base, (size_t)L * sizeof(uint16_t));
                        std::memcpy(dst_suh2, suh_base + L, (size_t)I * sizeof(uint16_t));
                        std::memcpy(h_svh_w1.data() + (size_t)(2 * L) + (size_t)le * (size_t)I, svh1.data(), (size_t)I * sizeof(uint16_t));
                        std::memcpy(h_svh_w2.data() + (size_t)(2 * I) + (size_t)le * (size_t)L, svh2.data(), (size_t)L * sizeof(uint16_t));
                        const XeFitqV4HMode hin1 = fin.proj[0].h_in;
                        const XeFitqV4HMode hout1 = fin.proj[0].h_out;
                        const XeFitqV4HMode hin2 = fin.proj[2].h_in;
                        const XeFitqV4HMode hout2 = fin.proj[2].h_out;
                        const float g1 = fin.proj[0].scales_folded_into_svh ? 1.0f : fin.proj[0].g_scale;
                        const float g2 = fin.proj[2].scales_folded_into_svh ? 1.0f : fin.proj[2].g_scale;
                        h_meta_w1[(size_t)le] = make_xefitq_v4_moe_dev_meta(
                            lay.gate_off, 0ULL, lay.gate_off,
                            fin.proj[0].hdr, XeFitqV4Header{}, fin.proj[0].hdr,
                            hin1, hout1, 1u, g1,
                            XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f,
                            hin1, hout1, 1u, g1, false);
                        h_meta_w2[(size_t)le] = make_xefitq_v4_moe_dev_meta(
                            lay.down_off, 0ULL, lay.down_off,
                            fin.proj[2].hdr, XeFitqV4Header{}, fin.proj[2].hdr,
                            hin2, hout2, 1u, g2,
                            XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f,
                            hin2, hout2, 1u, g2, false);
                        const auto& h1 = fin.proj[0].hdr;
                        const auto& h2 = fin.proj[2].hdr;
                        const bool plain_b16 = (h1.state_bits != 18u && h2.state_bits != 18u &&
                                                h1.mask16 == 0u && h2.mask16 == 0u);
                        exp_k4[(size_t)le] = (plain_b16 && h1.n16 == 64u && h2.n16 == 64u) ? 1u : 0u;
                        exp_k3[(size_t)le] = (plain_b16 && h1.n16 == 48u && h2.n16 == 48u) ? 1u : 0u;
                        exp_h128[(size_t)le] = (hin1 == XeFitqV4HMode::H128 && hout1 == XeFitqV4HMode::H128 &&
                                                hin2 == XeFitqV4HMode::H128 && hout2 == XeFitqV4HMode::H128) ? 1u : 0u;
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mu);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };
            if (nth <= 1u) {
                worker();
            } else {
                std::vector<std::thread> threads;
                threads.reserve(nth);
                for (unsigned t = 0; t < nth; ++t) threads.emplace_back(worker);
                for (auto& t : threads) t.join();
            }
            if (worker_exc) std::rethrow_exception(worker_exc);
            bool all_k4 = (E_loc > 0), all_k3 = (E_loc > 0), all_h128 = (E_loc > 0);
            for (int le = 0; le < E_loc; ++le) {
                all_k4 = all_k4 && (exp_k4[(size_t)le] != 0u);
                all_k3 = all_k3 && (exp_k3[(size_t)le] != 0u);
                all_h128 = all_h128 && (exp_h128[(size_t)le] != 0u);
            }
            const int eff_k = all_k4 ? 4 : (all_k3 ? 3 : 0);
            const bool has_pre_k = (eff_k == 4)
                ? (xefitq_kernels_.k_moe_pre_m128_t256_k4 != nullptr &&
                   ((I & 511) != 0 || xefitq_kernels_.k_moe_pre_m128_t512_k4 != nullptr))
                : ((eff_k == 3)
                    ? (xefitq_kernels_.k_moe_pre_m128_t256_k3 != nullptr &&
                       ((I & 511) != 0 || xefitq_kernels_.k_moe_pre_m128_t512_k3 != nullptr))
                    : false);
            const bool can_w2d = allow_w2d && (eff_k == 3 || eff_k == 4) && all_h128 && has_pre_k &&
                                 xefitq_kernels_.k_moe_grouped_m1_down != nullptr &&
                                 xefitq_kernels_.k_moe_bucket_actq_s8 != nullptr;
            xf_moe_eff_k_[li] = eff_k;
            xf_moe_h128_out_[li] = all_h128;

            void* resident = nullptr;
            try {
                resident = rt->alloc_device(host.size(), 4096);
                if (can_w2d) {
                    std::atomic<int> next_r{0};
                    auto repack_w = [&]() {
                        for (;;) {
                            const int le = next_r.fetch_add(1, std::memory_order_relaxed);
                            if (le >= E_loc) break;
                            uint8_t* slot = host.data() + (size_t)le * (size_t)lay.expert_stride_bytes;
                            xefitq_v4_moe_repack_w2d_inplace(slot + lay.gate_off, L, I, eff_k);
                            xefitq_v4_moe_repack_w2d_inplace(slot + lay.down_off, I, L, eff_k);
                            h_meta_w1[(size_t)le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                            h_meta_w1[(size_t)le].down_flags |= kXeFitqMoeFlagW2dLayout;
                            h_meta_w2[(size_t)le].gate_flags |= kXeFitqMoeFlagW2dLayout;
                            h_meta_w2[(size_t)le].down_flags |= kXeFitqMoeFlagW2dLayout;
                        }
                    };
                    if (nth <= 1u) {
                        repack_w();
                    } else {
                        std::vector<std::thread> threads;
                        threads.reserve(nth);
                        for (unsigned t = 0; t < nth; ++t) threads.emplace_back(repack_w);
                        for (auto& t : threads) t.join();
                    }
                    xf_moe_w2d_[li] = true;
                }
                const size_t meta_b = h_meta_w1.size() * sizeof(XeFitqV4MoeExpertDevMeta);
                const size_t suh1_b = h_suh_w1.size() * sizeof(uint16_t);
                const size_t svh1_b = h_svh_w1.size() * sizeof(uint16_t);
                const size_t suh2_b = h_suh_w2.size() * sizeof(uint16_t);
                const size_t svh2_b = h_svh_w2.size() * sizeof(uint16_t);
                xf_moe_d_meta_w1_[li] = rt->alloc_device(meta_b, 64);
                xf_moe_d_meta_w2_[li] = rt->alloc_device(meta_b, 64);
                xf_moe_d_meta_bytes_[li] = meta_b;
                xf_moe_d_suh_w1_[li] = rt->alloc_device(suh1_b, 64);
                xf_moe_d_suh_w1_bytes_[li] = suh1_b;
                xf_moe_d_svh_w1_[li] = rt->alloc_device(svh1_b, 64);
                xf_moe_d_svh_w1_bytes_[li] = svh1_b;
                xf_moe_d_suh_w2_[li] = rt->alloc_device(suh2_b, 64);
                xf_moe_d_suh_w2_bytes_[li] = suh2_b;
                xf_moe_d_svh_w2_[li] = rt->alloc_device(svh2_b, 64);
                xf_moe_d_svh_w2_bytes_[li] = svh2_b;
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(xf_moe_d_meta_w1_[li], h_meta_w1.data(), meta_b);
                    rt->h2d(xf_moe_d_meta_w2_[li], h_meta_w2.data(), meta_b);
                    rt->h2d(xf_moe_d_suh_w1_[li], h_suh_w1.data(), suh1_b);
                    rt->h2d(xf_moe_d_svh_w1_[li], h_svh_w1.data(), svh1_b);
                    rt->h2d(xf_moe_d_suh_w2_[li], h_suh_w2.data(), suh2_b);
                    rt->h2d(xf_moe_d_svh_w2_[li], h_svh_w2.data(), svh2_b);
                    rt->h2d(resident, host.data(), host.size());
                    rt->sync();
                }
                xf_moe_d_payloads_[li] = resident;
                xf_moe_d_payload_bytes_[li] = host.size();
                // Release host copies once resident in VRAM so 2x B70 keeps host RSS low.
                std::vector<uint8_t>().swap(xf_moe_host_[li]);
                std::vector<uint16_t>().swap(xf_moe_h_suh_[li]);
                std::vector<uint16_t>().swap(xf_moe_h_svh_[li]);
                const int tag = xf_moe_layer_tags_[li];
                if (tag >= 0 && tag < (int)blocks.size() && blocks[(size_t)tag].spec.moe_idx >= 0) {
                    blocks[(size_t)tag].moe.resident = true;
                    blocks[(size_t)tag].moe.local_E = E_loc;
                } else if (tag < 0 && mtp.loaded) {
                    mtp.moe.resident = true;
                    mtp.moe.local_E = E_loc;
                }
                ++resident_layers;
            } catch (...) {
                if (resident) { try { rt->free_device(resident, host.size()); } catch (...) {} }
                auto free_if = [&](void*& p, size_t& b) {
                    if (p) { try { rt->free_device(p, b); } catch (...) {} p = nullptr; b = 0; }
                };
                free_if(xf_moe_d_meta_w1_[li], xf_moe_d_meta_bytes_[li]);
                if (xf_moe_d_meta_w2_[li]) {
                    try { rt->free_device(xf_moe_d_meta_w2_[li], h_meta_w2.size() * sizeof(XeFitqV4MoeExpertDevMeta)); } catch (...) {}
                    xf_moe_d_meta_w2_[li] = nullptr;
                }
                free_if(xf_moe_d_suh_w1_[li], xf_moe_d_suh_w1_bytes_[li]);
                free_if(xf_moe_d_svh_w1_[li], xf_moe_d_svh_w1_bytes_[li]);
                free_if(xf_moe_d_suh_w2_[li], xf_moe_d_suh_w2_bytes_[li]);
                free_if(xf_moe_d_svh_w2_[li], xf_moe_d_svh_w2_bytes_[li]);
                xf_moe_w2d_[li] = false;
                const size_t suh_b = xf_moe_h_suh_[li].size() * sizeof(uint16_t);
                const size_t svh_b = xf_moe_h_svh_[li].size() * sizeof(uint16_t);
                xf_moe_d_suh_[li] = rt->alloc_device(suh_b, 64);
                xf_moe_d_suh_bytes_[li] = suh_b;
                xf_moe_d_svh_[li] = rt->alloc_device(svh_b, 64);
                xf_moe_d_svh_bytes_[li] = svh_b;
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(xf_moe_d_suh_[li], xf_moe_h_suh_[li].data(), suh_b);
                    rt->h2d(xf_moe_d_svh_[li], xf_moe_h_svh_[li].data(), svh_b);
                    rt->sync();
                }
                if (!xf_moe_stage_ || xf_moe_stage_bytes_ < (size_t)lay.expert_stride_bytes) {
                    if (xf_moe_stage_) {
                        rt->free_device(xf_moe_stage_, xf_moe_stage_bytes_);
                        xf_moe_stage_ = nullptr;
                        xf_moe_stage_bytes_ = 0;
                    }
                    xf_moe_stage_bytes_ = (size_t)lay.expert_stride_bytes;
                    xf_moe_stage_ = rt->alloc_device(xf_moe_stage_bytes_, 4096);
                }
            }
        }
        xf_moe_ensure_scratch(std::max(16, cfg.num_experts_per_tok * 512));
        if (resident_layers > 0) {
            std::fprintf(stderr, "[nemochonk] KroQ MoE slabs (gpu%d): %d/%zu layers VRAM-resident (w2d=%d, eff_k=%d, ep=%d/%d)\n",
                         opt.device, resident_layers, n_layers,
                         (!xf_moe_w2d_.empty() && xf_moe_w2d_[0]) ? 1 : 0,
                         !xf_moe_eff_k_.empty() ? xf_moe_eff_k_[0] : 0, ep_rk, ep_sz);
        }
    }

    void run_xefitq_moe(int layer_tag, int M) {
        const int li = xf_moe_index(layer_tag);
        if (li < 0) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slabs missing for this layer");
        }
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int TK = cfg.num_experts_per_tok;
        const int E = cfg.num_experts;
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();
        const int P = M * TK;
        const XeFitqMoeSlabLayout& lay = xf_moe_slabs_[(size_t)li].layout;
        const int E_loc = static_cast<int>(lay.num_experts);
        const bool gpu_resident = (xf_moe_d_payloads_[(size_t)li] != nullptr) &&
                                  (xf_moe_d_meta_w1_[(size_t)li] != nullptr) &&
                                  (xf_moe_d_meta_w2_[(size_t)li] != nullptr) &&
                                  (xefitq_kernels_.k_moe_grouped_m1_down != nullptr) &&
                                  !env_flag_on("XE_KROQ_NO_GROUPED_MOE");

        // 100% GPU-driven zero-sync resident path (graph-replayable, TP=2 / EP=2 enabled).
        if (gpu_resident) {
            if (P > xf_moe_pair_cap_) {
                if (rt->active_cl_ != rt->cmdlist_) {
                    throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE scratch capacity exceeded during graph capture");
                }
                xf_moe_ensure_scratch(P);
            }
            const int eff_k = xf_moe_eff_k_[(size_t)li];
            const bool can_pre_m128 =
                (M > 8) && (eff_k == 3 || eff_k == 4) && xf_moe_h128_out_[(size_t)li] &&
                (xefitq_kernels_.k_moe_bucket_actq_s8 != nullptr) &&
                (k_moe_group_prefill_plan != nullptr) &&
                !env_flag_on("XE_KROQ_NO_PRE_M128") &&
                ((eff_k == 4 && xefitq_kernels_.k_moe_pre_m128_t256_k4 != nullptr) ||
                 (eff_k == 3 && xefitq_kernels_.k_moe_pre_m128_t256_k3 != nullptr));

            if (!can_pre_m128) {
                // Fast GPU-driven grouped path (M=1..8 decode/verify, or mixed-bitrate/non-H128 fallback):
                // 4 GPU launches, 0 host syncs, automatically zeroes remote EP slots.
                rt->launch(k_moe_gather_bf16, (uint32_t)P, 1, 1, 256, 1, 1,
                           s_moe_u, xf_moe_zero_idx_, xf_moe_x_, L);
                xefitq_v4_launch_moe_grouped_m1_down(
                    *rt, xefitq_kernels_, xf_moe_d_payloads_[(size_t)li], xf_moe_d_meta_w1_[(size_t)li],
                    xf_moe_d_suh_w1_[(size_t)li], xf_moe_d_svh_w1_[(size_t)li],
                    s_moe_ids, xf_moe_x_, s_moe_h,
                    lay.expert_stride_bytes, (uint32_t)L, (uint32_t)I,
                    I, L, P, E, E_loc, ep_rk, ep_sz);
                const int64_t tot = (int64_t)P * (int64_t)I;
                rt->launch(k_clamped_relu2, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_moe_h, s_moe_h, tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                xefitq_v4_launch_moe_grouped_m1_down(
                    *rt, xefitq_kernels_, xf_moe_d_payloads_[(size_t)li], xf_moe_d_meta_w2_[(size_t)li],
                    xf_moe_d_suh_w2_[(size_t)li], xf_moe_d_svh_w2_[(size_t)li],
                    s_moe_ids, s_moe_h, s_moe_y,
                    lay.expert_stride_bytes, (uint32_t)I, (uint32_t)L,
                    L, I, P, E, E_loc, ep_rk, ep_sz);
                return;
            }

            // Full Xe2 XMX DPAS prefill path (M > 8): 6 GPU launches, 0 host syncs.
            const int max_tiles = std::min(P, (P + 127) / 128 + E);
            void* n_tiles = static_cast<uint8_t*>(s_moe_tile_cnt) + sizeof(int32_t);
            const void* suh_w1_0 = static_cast<const uint16_t*>(xf_moe_d_suh_w1_[(size_t)li]) + (size_t)(2 * I);
            const void* svh_w1_0 = static_cast<const uint16_t*>(xf_moe_d_svh_w1_[(size_t)li]) + (size_t)(2 * L);
            const void* suh_w2_0 = static_cast<const uint16_t*>(xf_moe_d_suh_w2_[(size_t)li]) + (size_t)(2 * L);
            const void* svh_w2_0 = static_cast<const uint16_t*>(xf_moe_d_svh_w2_[(size_t)li]) + (size_t)(2 * I);
            rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1,
                       s_moe_ids, xf_moe_id_smap_, s_moe_tiles, s_moe_ptok, s_moe_pmk,
                       s_moe_tile_cnt, M, TK, E, E);
            xefitq_v4_launch_moe_bucket_actq_s8(
                *rt, xefitq_kernels_, s_moe_u, s_moe_pmk, s_moe_ids,
                xf_moe_d_meta_w1_[(size_t)li], suh_w1_0, xf_moe_a8_, xf_moe_sx_,
                (uint32_t)L, L, P, TK, /*pj=*/0, E, E_loc, ep_rk, ep_sz);
            xefitq_v4_launch_moe_pre_m128_pure(
                *rt, xefitq_kernels_, eff_k, /*prefer_t512=*/true,
                xf_moe_d_payloads_[(size_t)li], xf_moe_d_meta_w1_[(size_t)li], svh_w1_0,
                s_moe_tiles, n_tiles, s_moe_pmk, xf_moe_a8_, xf_moe_sx_, s_moe_h,
                lay.expert_stride_bytes, (uint32_t)I,
                P, max_tiles, L, I, /*I_local=*/0, /*proj_base=*/0, /*proj_cnt=*/1, E, E_loc, ep_rk, ep_sz);
            const int64_t tot = (int64_t)P * (int64_t)I;
            rt->launch(k_clamped_relu2, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_moe_h, s_moe_h, tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            xefitq_v4_launch_moe_bucket_actq_s8(
                *rt, xefitq_kernels_, s_moe_h, s_moe_pmk, s_moe_ids,
                xf_moe_d_meta_w2_[(size_t)li], suh_w2_0, xf_moe_a8_, xf_moe_sx_,
                (uint32_t)I, I, P, /*top_k=*/1, /*pj=*/0, E, E_loc, ep_rk, ep_sz);
            xefitq_v4_launch_moe_pre_m128_pure(
                *rt, xefitq_kernels_, eff_k, /*prefer_t512=*/false,
                xf_moe_d_payloads_[(size_t)li], xf_moe_d_meta_w2_[(size_t)li], svh_w2_0,
                s_moe_tiles, n_tiles, s_moe_pmk, xf_moe_a8_, xf_moe_sx_, s_moe_y,
                lay.expert_stride_bytes, (uint32_t)L,
                P, max_tiles, I, L, /*I_local=*/0, /*proj_base=*/2, /*proj_cnt=*/1, E, E_loc, ep_rk, ep_sz);
            return;
        }

        // Host-staged fallback (VRAM-overflow / non-resident layers only).
        if (rt->active_cl_ != rt->cmdlist_) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ host-staged MoE routing is host-dependent and cannot record a graph");
        }
        if (xf_moe_host_[(size_t)li].empty()) {
            throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE slabs missing for this layer");
        }
        xf_moe_ensure_scratch(P);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->d2h(xf_moe_h_ids_, s_moe_ids, (size_t)P * sizeof(int32_t));
            rt->sync();
        }
        const XeFitqV4RowScratch sc{xf_h16_, xf_a8_, xf_sx_, xf_strip_, xf_strip_bytes_};
        const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
        const uint32_t suh_stride = (uint32_t)(L + I);
        const uint32_t svh_stride = (uint32_t)(I + L);
        auto local_slot = [&](int e) -> int {
            if (e < 0 || e >= E) throw std::runtime_error("Fail-closed: NemoChonk KroQ expert id outside [0, E)");
            if (ep_sz > 1 && !dsv41_ep_owns(e, ep_rk, ep_sz)) return -1;
            const int le = (ep_sz > 1) ? (e / ep_sz) : e;
            if (le < 0 || le >= E_loc) {
                throw std::runtime_error("Fail-closed: NemoChonk KroQ local expert slot outside [0, E_loc)");
            }
            return le;
        };
        auto expert_payload = [&](int le) -> uint8_t* {
            if (le < 0 || le >= E_loc) {
                throw std::runtime_error("Fail-closed: NemoChonk KroQ local expert slot outside [0, E_loc)");
            }
            if (xf_moe_d_payloads_[(size_t)li]) {
                return static_cast<uint8_t*>(xf_moe_d_payloads_[(size_t)li]) +
                       (size_t)le * (size_t)lay.expert_stride_bytes;
            }
            if (!xf_moe_stage_) throw std::runtime_error("Fail-closed: NemoChonk KroQ host-staged slot missing");
            const uint8_t* src = xefitq_moe_expert_slot_ptr(
                std::span<const uint8_t>(xf_moe_host_[(size_t)li].data(), xf_moe_host_[(size_t)li].size()),
                lay, (uint32_t)le);
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(xf_moe_stage_, src, (size_t)lay.expert_stride_bytes);
            rt->sync();
            return static_cast<uint8_t*>(xf_moe_stage_);
        };
        auto bind_proj = [&](XeFitqV4Linear& w, uint8_t* slot, int le, int pj, uint64_t off) {
            const auto& meta = xf_moe_final_[(size_t)li][(size_t)le];
            if (!meta.populated) throw std::runtime_error("Fail-closed: NemoChonk KroQ expert metadata missing");
            uint16_t* suh = static_cast<uint16_t*>(xf_moe_d_suh_[(size_t)li]) + (size_t)le * suh_stride;
            uint16_t* svh = static_cast<uint16_t*>(xf_moe_d_svh_[(size_t)li]) + (size_t)le * svh_stride;
            void* d_suh = (pj == 0) ? suh : (suh + L);
            void* d_svh = (pj == 0) ? svh : (svh + I);
            bind_xefitq_v4_moe_proj_ptrs(w, slot + off, d_suh, d_svh, meta.proj[pj == 0 ? 0 : 2]);
        };

        if (M == 1) {
            for (int p = 0; p < P; ++p) {
                const int le = local_slot(xf_moe_h_ids_[p]);
                if (le < 0) continue;
                uint8_t* slot = expert_payload(le);
                XeFitqV4Linear w1, w2;
                bind_proj(w1, slot, le, 0, lay.gate_off);
                bind_proj(w2, slot, le, 1, lay.down_off);
                void* u = s_moe_u;
                void* h = static_cast<uint16_t*>(s_moe_h) + (size_t)p * (size_t)I;
                void* y = static_cast<uint16_t*>(s_moe_y) + (size_t)p * (size_t)L;
                xefitq_v4_launch_linear_rows(*rt, xefitq_kernels_, w1, u, h, 1, sc, xefitq_prefill_policy_, env);
                const int64_t tot = I;
                rt->launch(k_clamped_relu2, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           h, h, tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                xefitq_v4_launch_linear_rows(*rt, xefitq_kernels_, w2, h, y, 1, sc, xefitq_prefill_policy_, env);
            }
            return;
        }

        std::vector<int> counts((size_t)E_loc, 0);
        for (int p = 0; p < P; ++p) {
            const int le = local_slot(xf_moe_h_ids_[p]);
            if (le < 0) continue;
            ++counts[(size_t)le];
        }
        std::vector<int> exp_off((size_t)E_loc, 0);
        std::vector<int> exp_cursor((size_t)E_loc, 0);
        int total_local = 0;
        for (int le = 0; le < E_loc; ++le) {
            if (counts[(size_t)le] <= 0) continue;
            exp_off[(size_t)le] = total_local;
            exp_cursor[(size_t)le] = total_local;
            total_local += counts[(size_t)le];
        }
        if (total_local <= 0) return;

        int32_t* h_ptok_base = xf_moe_h_ptok_;
        int32_t* h_dst_base = xf_moe_h_ptok_ + P;
        for (int p = 0; p < P; ++p) {
            const int le = local_slot(xf_moe_h_ids_[p]);
            if (le < 0) continue;
            const int idx = exp_cursor[(size_t)le]++;
            h_ptok_base[idx] = p / TK;
            h_dst_base[idx] = p;
        }
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(xf_moe_ptok_, xf_moe_h_ptok_, (size_t)P * 2u * sizeof(int32_t));
            rt->sync();
        }
        const bool use_batch_helpers = xefitq_kernels_.has_moe_batch_helpers();
        int32_t* d_ptok_base = static_cast<int32_t*>(xf_moe_ptok_);
        int32_t* d_dst_base = d_ptok_base + P;

        for (int le = 0; le < E_loc; ++le) {
            const int n = counts[(size_t)le];
            if (n <= 0) continue;
            const int off_e = exp_off[(size_t)le];
            rt->launch(k_moe_gather_bf16, (uint32_t)n, 1, 1, 256, 1, 1,
                       s_moe_u, d_ptok_base + off_e, xf_moe_x_, L);
            uint8_t* slot = expert_payload(le);
            XeFitqV4Linear w1, w2;
            bind_proj(w1, slot, le, 0, lay.gate_off);
            bind_proj(w2, slot, le, 1, lay.down_off);
            xefitq_v4_launch_linear_rows(*rt, xefitq_kernels_, w1, xf_moe_x_, xf_moe_h_, n, sc,
                                         xefitq_prefill_policy_, env);
            const int64_t tot = (int64_t)n * I;
            rt->launch(k_clamped_relu2, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       xf_moe_h_, xf_moe_h_, tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            xefitq_v4_launch_linear_rows(*rt, xefitq_kernels_, w2, xf_moe_h_, xf_moe_y_, n, sc,
                                         xefitq_prefill_policy_, env);
            if (use_batch_helpers) {
                xefitq_v4_launch_moe_scatter_rows(*rt, xefitq_kernels_, xf_moe_y_, s_moe_y, d_dst_base + off_e, n, L);
            } else {
                for (int r = 0; r < n; ++r) {
                    const int dst_p = h_dst_base[off_e + r];
                    rt->d2d(static_cast<uint16_t*>(s_moe_y) + (size_t)dst_p * (size_t)L,
                            static_cast<uint16_t*>(xf_moe_y_) + (size_t)r * (size_t)L,
                            (size_t)L * 2u);
                }
            }
        }
    }

    void run_moe(MoeLayerWeights& moe, void* routed_in, void* shared_in, void* out_routed, void* out_shared,
                 int M, int layer_tag, bool defer_ar = false, bool pre_routed = false,
                 ExpertTierPool::DecodeWaveState* pre_wstate = nullptr,
                 int32_t* pre_smap = nullptr, int32_t* pre_smap_w1 = nullptr,
                 bool pre_down_done = false, bool pre_cpu_launched = false,
                 uint16_t* pre_y_cpu_buf = nullptr,
                 std::chrono::steady_clock::time_point pre_t_cpu0 = {}) {
        const bool can_moe_m16 = (M <= 16) && (M * cfg.num_experts_per_tok <= 256) &&
                                 moe.resident && (x3 ? x3_can_resident_small(M) : (k_moe_group_m16 != nullptr)) &&
                                 !env_flag_on("XE_NC_NO_M16_KERNELS");
        if (slot_step && M > kNemoChonkRowChunk && !can_moe_m16 && !x3_verify_batch(M)) {
            // Grouped XMX experts (M > 4) reduce in another order than the per-row decode kernels: chunk instead.
            if (pre_routed || pre_wstate != nullptr || pre_down_done || pre_cpu_launched) {
                throw std::logic_error("NemoChonk: a shared step cannot pre-route more than 4 rows");
            }
            const size_t row_b = (size_t)cfg.dim * 2;
            for (const NcRowChunk& ch : nc_row_chunks(M)) {
                run_moe(moe, static_cast<uint8_t*>(routed_in) + (size_t)ch.r0 * row_b,
                        static_cast<uint8_t*>(shared_in) + (size_t)ch.r0 * row_b,
                        static_cast<uint8_t*>(out_routed) + (size_t)ch.r0 * row_b,
                        static_cast<uint8_t*>(out_shared) + (size_t)ch.r0 * row_b,
                        ch.n, layer_tag, defer_ar);
            }
            return;
        }
        const int D = cfg.dim;
        const int E = cfg.num_experts;
        const int TK = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int I_sh = local_shared_i();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();
        ExpertTierPool& tier = tier_for_moe(moe);

        // ensure_scratch() keeps the grouped prefill buffer only for M > kMaxVerify (16). Short prompts
        // with 5..16 rows would otherwise fall into the M <= 4 decode wave path and fail its pair cap.
        if (M > 4 && !slot_step && s_moe_u_sorted == nullptr) {
            s_moe_u_sorted = alloc_scratch((size_t)moe_subset_pairs_cap * (size_t)L * 2);
        }
        if (x3 && M > 4 && !slot_step && s_x3_ids == nullptr) alloc_x3_prefill_ids();
        const bool use_grouped = (M > 4) && !slot_step && (s_moe_u_sorted != nullptr);
        if (slot_step && use_grouped) throw std::logic_error("NemoChonk: a shared step reached the grouped expert path");
        const int total_mk_est = M * TK;
        const bool hoist_router = pre_routed || (!moe.resident && !use_grouped && tier.use_bcs &&
                                                 moe_ids_pinned != nullptr && total_mk_est <= moe_pinned_cap);
        const bool want_cpu_cold = cpu_cold_enabled && cpu_cold_pool != nullptr && !moe.resident &&
                                   !use_grouped && M <= 4 && moe_u_pinned != nullptr &&
                                   moe_y_cpu_pinned[0] != nullptr;
        bool ev3_signaled = false;
        bool u_pinned_ready = pre_down_done;

        if (hoist_router) {
            // Router Hoist (3-tier decode/verify): if !pre_routed, launch router + async D2H + event BEFORE shared_w1/w2
            // (when pre_routed=true, forward_stage ALREADY launched them BEFORE the block's GDP/DSA mixer -> 2.5x longer hide window!).
            if (!pre_routed) {
                run_linear(moe.gate, routed_in, s_moe_logits, M, D, E, 0, true, layer_tag, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                rt->d2h(moe_ids_pinned, s_moe_ids, (size_t)total_mk_est * sizeof(int32_t));
                rt->ccs_barrier_signal(rt->copy_event(2));
            }
            if (want_cpu_cold && !pre_down_done) {
                // Launch down_proj + tiny 3-12 KiB D2H + ev3 BEFORE shared_w1/w2 so CPU AVX2+FMA overlaps shared + Wave 0!
                run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
                rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                rt->ccs_barrier_signal(rt->copy_event(3));
                ev3_signaled = true;
            }

            run_linear(moe.shared_w1, shared_in, s_shared_h, M, D, I_sh, 0, false, layer_tag, "moe_sh_w1");
            const int64_t sh_tot = (int64_t)M * I_sh;
            rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            run_linear(moe.shared_w2, s_shared_h, out_shared, M, I_sh, D, 0, false, layer_tag, "moe_sh_w2");
            if (!want_cpu_cold && !pre_down_done) {
                run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
            }
        } else {
            // 1. Shared expert (runs on shared_in; sharded across hidden dim I_sh in --tp 2!)
            run_linear(moe.shared_w1, shared_in, s_shared_h, M, D, I_sh, 0, false, layer_tag, "moe_sh_w1");
            const int64_t sh_tot = (int64_t)M * I_sh;
            rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                       1.0f / cfg.squared_relu_tanh_clamp_scale);
            run_linear(moe.shared_w2, s_shared_h, out_shared, M, I_sh, D, 0, false, layer_tag, "moe_sh_w2");

            // 2. Router logits [M, E] FP32 + fast 4-SG top-k sigmoid selection
            run_linear(moe.gate, routed_in, s_moe_logits, M, D, E, 0, true, layer_tag, "moe_router");
            rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                       s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                       E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);

            // 3. Latent down-projection u = routed_in @ down_proj^T [M, L]
            run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");
        }

        if (xefitq && !xf_moe_slabs_.empty()) {
            run_xefitq_moe(layer_tag, M);
            // 5. Weighted reduce over top-k (+ EP-2/TP-2 P2P or Host-USM AllReduce) + latent RMSNorm
            if (ep_sz == 2 && opt.ep_peer != nullptr && (opt.ep_peer->p2p || tp2_relay_fused()) &&
                M <= kDsv41EpSmallMaxRows && L <= 1536) {
                const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
                tp2_fused(ep_rk, (size_t)M * (size_t)L * sizeof(float), [&](int rk_mode) {
                    rt->launch(k_tp2_moe_reduce_ar_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_bf16,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               rk_mode, TK, L, slot_f32_stride, cfg.norm_eps);
                });
            } else {
                const int do_norm = (ep_sz == 1) ? 1 : 0;
                rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w,
                           s_moe_lat_f32, s_moe_lat_bf16, TK, L, cfg.norm_eps,
                           ep_rk, ep_sz, do_norm);
                if (ep_sz > 1) {
                    if (!opt.ep_peer) {
                        throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE EP/TP allreduce without peer coordinator");
                    }
                    ep2_allreduce_latent(M, L, s_moe_lat_f32, moe.latent_norm_w, s_moe_lat_bf16);
                }
            }
            // 6. Latent up-projection -> [M, D] (+ in --tp 2: fused add + ONE AllReduce unless deferred)
            if (tp_size() > 1) {
                void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)moe.up_proj_col_off * 2;
                run_linear(moe.up_proj, lat_slice, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
                if (!defer_ar) {
                    if (opt.ep_peer != nullptr && opt.ep_peer->p2p && M <= kDsv41EpSmallMaxRows && (D % 8 == 0)) {
                        ++tp_epoch;
                        const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                        rt->launch(k_tp2_ar_add_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                                   out_routed, out_shared, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   tp_rank(), M, D, slot_bf16_stride);
                    } else {
                        const int64_t tot = (int64_t)M * D;
                        rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                                   out_routed, out_shared, out_routed, tot);
                        tp2_allreduce_bf16(M, D, out_routed);
                    }
                }
            } else {
                run_linear(moe.up_proj, s_moe_lat_bf16, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
            }
            return;
        }

        // 4. Routed MXFP4 experts:
        //    - M <= 4 (decode & verify): 256B-burst uint2/uint4 1-block/lane kernel (zero host sync when resident, ndiff=0!)
        //    - M > 4 (prefill): 64B-coalesced 32M x 128N SLM-unpacked XMX DPAS grouped MXFP4 (32 tokens/tile)!
        void* w1_ptr = moe.resident ? moe.w1_u8 : tier.w1_slab;
        void* w1s_ptr = moe.resident ? moe.w1_sc_u8 : tier.w1s_slab;
        void* w2_ptr = moe.resident ? moe.w2_u8 : tier.w2_slab;
        void* w2s_ptr = moe.resident ? moe.w2_sc_u8 : tier.w2s_slab;

        const size_t one_exp_b = (size_t)I * (size_t)(L / 2) + (size_t)I * (size_t)(L / 32)
                               + (size_t)L * (size_t)(I / 2) + (size_t)L * (size_t)(I / 32);
        const bool use_gpu_grouped = moe.resident && use_grouped && (moe.local_E <= 512) && (x3 || !env_flag_on("XE_NC_CPU_GROUP"));
        const char* sg_env = std::getenv("XE_NC_SMALL_GROUP");
        const bool small_group_on = (sg_env == nullptr || !*sg_env) ? true : (std::string(sg_env) != "0" && std::string(sg_env) != "off");

        if (use_gpu_grouped && x3) {
            x3_run_resident_grouped(moe, M);
        } else if (use_gpu_grouped) {
            const int total_mk = M * TK;
            const int max_tiles = std::min(total_mk, (total_mk + 127) / 128 + moe.local_E);
            const bool use_i8_moe = (M >= 64) && (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                    env_flag_on("XE_NC_MOE_I8_XMX");
            rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1,
                       s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt,
                       M, TK, E, moe.local_E);
            if (use_i8_moe) {
                const int sc_stride = (int)moe_subset_pairs_cap;
                void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                rt->launch(k_moe_gather_i8_g32, (uint32_t)total_mk, 1, 1, 128, 1, 1,
                           s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 1);
                rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                           s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h, s_h_sc,
                           I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 1);
                rt->launch(k_moe_w2_grouped_i8, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                           s_moe_h, s_h_sc, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y,
                           L, I, sc_stride, 1);
            } else {
                rt->launch(k_moe_gather_bf16_dyn, (uint32_t)total_mk, 1, 1, 256, 1, 1,
                           s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, L);
                rt->launch(k_moe_w1_grouped_dyn, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                           s_moe_u_sorted, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                           I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                rt->launch(k_moe_w2_grouped_dyn, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                           s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
            }
        } else if (!moe.resident || use_grouped) {
            const int total_mk = M * TK;
            std::vector<int32_t> host_ids_vec;
            int32_t* host_ids = nullptr;
            if (pre_wstate != nullptr) {
                host_ids = moe_ids_pinned;
            } else if (hoist_router) {
                host_ids = moe_ids_pinned;
                rt->event_host_sync(rt->copy_event(2));
                rt->event_host_reset(rt->copy_event(2));
            } else if (moe_ids_pinned != nullptr && total_mk <= moe_pinned_cap) {
                host_ids = moe_ids_pinned;
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            } else {
                host_ids_vec.resize((size_t)total_mk);
                host_ids = host_ids_vec.data();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            }
            int32_t smap[1024];
            if (E > 1024) throw std::runtime_error("NemoChonk: E > 1024 unsupported in fast smap");
            for (int e = 0; e < E; ++e) smap[e] = -1;

            // Fast path A: 3-tier zero-thrash double-buffered stripe prefill (M > 4, !moe.resident)!
            // Partitions touched experts into {VRAM hits, RAM stripes, NVMe stripes} with 8-thread parallel
            // NVMe reads overlapped against GPU XMX compute -> zero hot VRAM eviction, 100% bit-exact ndiff=0!
            if (!moe.resident && use_grouped && tier.stripe_cap > 0) {
                std::vector<int32_t> exp_counts((size_t)E, 0);
                std::vector<int> touched;
                touched.reserve((size_t)std::min(E, total_mk));
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        if (exp_counts[(size_t)e] == 0) touched.push_back(e);
                        ++exp_counts[(size_t)e];
                    }
                }
                std::vector<int32_t> exp_offs((size_t)E, 0);
                int run_e = 0;
                for (int e = 0; e < E; ++e) {
                    exp_offs[(size_t)e] = run_e;
                    run_e += exp_counts[(size_t)e];
                }
                std::vector<int32_t> exp_pmk((size_t)run_e), exp_ptok((size_t)run_e);
                std::vector<int32_t> cur_e = exp_offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        const int pos = cur_e[(size_t)e]++;
                        exp_pmk[(size_t)pos] = mk;
                        exp_ptok[(size_t)pos] = mk / TK;
                    }
                }

                // Partition touched experts into VRAM hits, Host-RAM hits, and Cold NVMe misses
                std::vector<std::pair<int, int>> vram_pairs;
                std::vector<std::pair<int, int>> ram_list;
                std::vector<int> disk_list;
                vram_pairs.reserve(touched.size());
                ram_list.reserve(touched.size());
                disk_list.reserve(touched.size());
                for (int e : touched) {
                    const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                    auto vit = tier.vram_map.find(key);
                    if (vit != tier.vram_map.end()) {
                        tier.touch_main(vit->second);
                        vram_pairs.push_back({e, vit->second.first});
                        ++tier.hits_vram;
                        continue;
                    }
                    auto hit = tier.host_map.find(key);
                    if (hit != tier.host_map.end()) {
                        tier.host_lru.erase(hit->second.second);
                        tier.host_lru.push_front(key);
                        hit->second.second = tier.host_lru.begin();
                        ram_list.push_back({e, hit->second.first});
                        ++tier.hits_host;
                    } else {
                        disk_list.push_back(e);
                    }
                }

                // Helper to run grouped XMX w1+w2 for an arbitrary subset of (expert_id, vram_slot) pairs,
                // automatically chunking into <= moe_subset_pairs_cap mini-batches so M=4096 uses fixed 224 MiB s_moe_h!
                const bool use_i8_fa = (M >= 64) && (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                       env_flag_on("XE_NC_MOE_I8_XMX") && !x3;
                auto dispatch_chunk = [&](const std::pair<int, int>* sub_ptr, size_t sub_n, int sub_pairs, int tiles_bank = 0) {
                    if (sub_n == 0 || sub_pairs == 0) return;
                    std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                    int32_t* tiles_p = (tiles_bank && moe_tiles_pinned_b1) ? moe_tiles_pinned_b1 : moe_tiles_pinned;
                    int32_t* ptok_p = (tiles_bank && moe_ptok_pinned_b1) ? moe_ptok_pinned_b1 : moe_ptok_pinned;
                    int32_t* pmk_p = (tiles_bank && moe_pmk_pinned_b1) ? moe_pmk_pinned_b1 : moe_pmk_pinned;
                    const bool use_pinned = (tiles_p != nullptr && sub_pairs <= moe_pinned_cap);
                    if (!use_pinned) {
                        tiles_v.resize((size_t)sub_pairs * 3);
                        ptok_v.resize((size_t)sub_pairs);
                        pmk_v.resize((size_t)sub_pairs);
                        tiles_p = tiles_v.data();
                        ptok_p = ptok_v.data();
                        pmk_p = pmk_v.data();
                    }
                    int out_pos = 0;
                    int n_tiles = 0;
                    for (size_t k = 0; k < sub_n; ++k) {
                        const int e = sub_ptr[k].first;
                        const int sl = sub_ptr[k].second;
                        const int c = exp_counts[(size_t)e];
                        const int src_base = exp_offs[(size_t)e];
                        const int dst_base = out_pos;
                        std::memcpy(ptok_p + dst_base, exp_ptok.data() + src_base, (size_t)c * sizeof(int32_t));
                        std::memcpy(pmk_p + dst_base, exp_pmk.data() + src_base, (size_t)c * sizeof(int32_t));
                        out_pos += c;
                        for (int off = 0; off < c; off += 128) {
                            const int np = std::min(128, c - off);
                            tiles_p[3 * n_tiles + 0] = sl;
                            tiles_p[3 * n_tiles + 1] = dst_base + off;
                            tiles_p[3 * n_tiles + 2] = np;
                            ++n_tiles;
                        }
                    }
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    if (x3) {
                        x3_run_tiles(tiles_p, n_tiles, sub_pairs, s_moe_pmk, s_moe_y, tiles_bank, moe, s_moe_u, s_moe_ptok);
                        return;
                    }
                    if (use_i8_fa) {
                        const int sc_stride = (int)moe_subset_pairs_cap;
                        void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                        void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                        rt->launch(k_moe_gather_i8_g32, (uint32_t)sub_pairs, 1, 1, 128, 1, 1,
                                   s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 0);
                        rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                                   s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h, s_h_sc,
                                   I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 0);
                        rt->launch(k_moe_w2_grouped_i8, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                                   s_moe_h, s_h_sc, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y,
                                   L, I, sc_stride, 0);
                        return;
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)sub_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                };
                auto dispatch_subset = [&](const std::vector<std::pair<int, int>>& sub, int tiles_bank = 0) {
                    if (sub.empty()) return;
                    const int pair_cap = (int)moe_subset_pairs_cap;
                    size_t start = 0;
                    while (start < sub.size()) {
                        size_t end = start;
                        int acc = 0;
                        while (end < sub.size()) {
                            const int c = exp_counts[(size_t)sub[end].first];
                            if (end > start && acc + c > pair_cap) break;
                            acc += c;
                            ++end;
                        }
                        dispatch_chunk(sub.data() + start, end - start, acc, tiles_bank);
                        if (end < sub.size() && moe_tiles_pinned != nullptr) {
                            // Sync before overwriting pinned tile/ptok/pmk buffers for the next mini-batch.
                            rt->sync();
                        }
                        start = end;
                    }
                };

                tier.require_resident(disk_list.size());
                // Sort cold NVMe experts in ascending (shard, offset) order for sequential 6.5 GB/s SSD sweeps!
                std::sort(disk_list.begin(), disk_list.end(), [&](int a, int b) {
                    const auto& la = moe.disk[(size_t)a];
                    const auto& lb = moe.disk[(size_t)b];
                    return (la.w1_fidx != lb.w1_fidx) ? (la.w1_fidx < lb.w1_fidx) : (la.w1_off < lb.w1_off);
                });

                const int S = tier.stripe_cap;
                const int n_disk = (int)disk_list.size();
                const int n_stripes = (n_disk + S - 1) / S;
                const bool do_uring = tier.use_uring && tier.uring_reader && tier.uring_reader->active();

                struct StripeTarget { int e; uint64_t key; int hslot; uint8_t* ptr; ExpertTierPool::PieceHeads heads; };
                std::vector<StripeTarget> stripe_targets[2];
                bool used_prefill_stage[2] = {false, false};
                const bool async_stripe = tier.use_bcs && !env_flag_on("XE_NC_NO_ASYNC_STRIPE") &&
                                          moe_tiles_pinned_b1 != nullptr;
                ze_event_handle_t ev_bcs[2] = {async_stripe ? rt->copy_event(8) : nullptr, async_stripe ? rt->copy_event(9) : nullptr};
                ze_event_handle_t ev_ccs[2] = {async_stripe ? rt->copy_event(10) : nullptr, async_stripe ? rt->copy_event(11) : nullptr};
                bool bank_ccs_inflight[2] = {false, false};
                auto drain_bank = [&](int b) {
                    if (bank_ccs_inflight[b]) {
                        rt->event_host_sync(ev_ccs[b]);
                        rt->event_host_reset(ev_ccs[b]);
                        bank_ccs_inflight[b] = false;
                    }
                };

                // Kick off stripe si of cold NVMe reads DIRECTLY into zero-copy padded host_slab slots (0 memcpy!) when available!
                const int disk_bank_off = (async_stripe && ram_list.empty() && !vram_pairs.empty()) ? 1 : 0;
                auto submit_disk_stripe = [&](int si) {
                    const int i0 = si * S;
                    const int i1 = std::min(n_disk, i0 + S);
                    const int bank = (si + disk_bank_off) & 1;
                    stripe_targets[bank].clear();
                    stripe_targets[bank].reserve((size_t)(i1 - i0));
                    used_prefill_stage[bank] = false;
                    std::vector<ExpertTierPool::ReadJob> jobs;
                    std::vector<NemoChonkExpertReadJob> ujobs;
                    if (do_uring) ujobs.reserve((size_t)(i1 - i0));
                    else jobs.reserve((size_t)(i1 - i0));
                    for (int i = i0; i < i1; ++i) {
                        const int e = disk_list[(size_t)i];
                        const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                        int hs = -1;
                        uint8_t* dst = nullptr;
                        if (tier.host_usable_slots > 0 && !tier.host_chunks.empty() &&
                            tier.free_host_slots.size() > 1 &&
                            tier.host_map.count(key) == 0 && tier.vram_map.count(key) == 0) {
                            hs = tier.free_host_slots.back();
                            tier.free_host_slots.pop_back();
                            dst = tier.host_slot_ptr(hs);
                        } else {
                            dst = tier.prefill_stage[bank] + (size_t)(i - i0) * tier.host_slot_bytes;
                            used_prefill_stage[bank] = true;
                        }
                        const auto hd = do_uring ? ExpertTierPool::loc_heads(moe.disk[(size_t)e])
                                                 : ExpertTierPool::PieceHeads{{0, 0, 0, 0}};
                        if (hs >= 0) tier.host_slot_heads[(size_t)hs] = hd;
                        stripe_targets[bank].push_back({e, key, hs, dst, hd});
                        if (do_uring) ujobs.push_back(tier.make_uring_job(moe.disk[(size_t)e], dst, tier.host_slot_bytes, true));
                        else jobs.push_back(tier.make_read_job(moe.disk[(size_t)e], dst, true));
                    }
                    if (do_uring) tier.uring_reader->submit_async(ujobs);
                    else if (tier.io_pool) tier.io_pool->submit(std::move(jobs));
                };
                if (n_stripes > 0) submit_disk_stripe(0);

                // Overlap 1: Run all Main-VRAM-resident experts while NVMe reads stripe 0!
                dispatch_subset(vram_pairs, 0);
                // Main VRAM hits never touch probation banks, so async BCS can copy stripe 0 immediately!
                // Wait only on bank 0's pinned tiles (when async_stripe) or full sync (fallback).
                if (!ram_list.empty() || n_stripes > 0) {
                    if (async_stripe && !vram_pairs.empty()) {
                        rt->ccs_barrier_signal(ev_ccs[0]);
                        bank_ccs_inflight[0] = true;
                    } else if (!async_stripe) {
                        rt->sync();
                    }
                }

                // Overlap 2: Stream Host-RAM-resident experts in stripes through probation VRAM banks (event-chained BCS/CCS ping-pong)!
                // Start stripe 0 on bank 1 when bank 0 holds the inflight VRAM sweep so BCS overlaps 100% behind CCS!
                const int ram_bank_off = (async_stripe && bank_ccs_inflight[0]) ? 1 : 0;
                int pipe_idx = 0;
                for (size_t ri = 0; ri < ram_list.size(); ri += (size_t)S, ++pipe_idx) {
                    const size_t r1 = std::min(ram_list.size(), ri + (size_t)S);
                    const int bank = (pipe_idx + ram_bank_off) & 1;
                    if (async_stripe) drain_bank(bank);
                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(r1 - ri);
                    for (size_t j = ri; j < r1; ++j) {
                        const int slot = tier.main_slots + bank * S + (int)(j - ri);
                        const int hs = ram_list[j].second;
                        const bool is_last = (j + 1 == r1);
                        tier.h2d_expert_padded(*rt, slot, tier.host_slot_ptr(hs), tier.host_slot_heads[(size_t)hs],
                                               tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                        sub.push_back({ram_list[j].first, slot});
                    }
                    if (async_stripe) {
                        rt->ccs_wait(ev_bcs[bank]);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                        rt->barrier();
                        dispatch_subset(sub, bank);
                        rt->ccs_barrier_signal(ev_ccs[bank]);
                        bank_ccs_inflight[bank] = true;
                    } else {
                        if (tier.use_bcs) { rt->sync_bcs(); rt->barrier(); }
                        dispatch_subset(sub, 0);
                        rt->sync();
                    }
                }

                // Overlap 3: Double-buffered cold O_DIRECT NVMe stripes (event-chained BCS/CCS ping-pong, zero per-stripe sync()!)
                for (int si = 0; si < n_stripes; ++si) {
                    const int bank = (si + disk_bank_off) & 1;
                    const auto cur_targets = stripe_targets[bank];
                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(cur_targets.size());
                    if (async_stripe) drain_bank(bank);
                    const auto ti0 = std::chrono::steady_clock::now();
                    if (do_uring) {
                        size_t done_cnt = 0;
                        // Arrival-order BCS overlap: DMA each expert to VRAM the moment its NVMe read completes!
                        tier.uring_reader->wait_async([&](size_t idx) {
                            const int slot = tier.main_slots + bank * S + (int)idx;
                            const bool is_last = (++done_cnt == cur_targets.size());
                            tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads,
                                                   tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                        });
                        tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                        for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                            const auto& t = cur_targets[idx];
                            if (t.hslot >= 0) {
                                tier.host_lru.push_front(t.key);
                                tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                            }
                            sub.push_back({t.e, tier.main_slots + bank * S + (int)idx});
                            ++tier.hits_disk;
                        }
                        if (si + 1 < n_stripes) {
                            const int nb = (si + 1 + disk_bank_off) & 1;
                            if (async_stripe && used_prefill_stage[nb]) drain_bank(nb);
                            submit_disk_stripe(si + 1);
                        }
                        if (async_stripe && !sub.empty()) {
                            rt->ccs_wait(ev_bcs[bank]);
                            ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                            rt->barrier();
                        } else if (tier.use_bcs) {
                            rt->sync_bcs();
                            rt->barrier();
                        }
                    } else {
                        if (tier.io_pool) tier.io_pool->wait();
                        tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                        for (const auto& t : cur_targets) {
                            if (t.hslot >= 0) {
                                tier.host_lru.push_front(t.key);
                                tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                            }
                        }
                        if (si + 1 < n_stripes) {
                            const int nb = (si + 1 + disk_bank_off) & 1;
                            if (async_stripe && used_prefill_stage[nb]) drain_bank(nb);
                            submit_disk_stripe(si + 1);
                        }
                        for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                            const int slot = tier.main_slots + bank * S + (int)idx;
                            const bool is_last = (idx + 1 == cur_targets.size());
                            tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads,
                                                   tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                            sub.push_back({cur_targets[idx].e, slot});
                            ++tier.hits_disk;
                        }
                        if (async_stripe && !sub.empty()) {
                            rt->ccs_wait(ev_bcs[bank]);
                            ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                            rt->barrier();
                        } else if (tier.use_bcs) {
                            rt->sync_bcs();
                            rt->barrier();
                        }
                    }
                    if (async_stripe) {
                        if (!sub.empty()) {
                            dispatch_subset(sub, bank);
                            rt->ccs_barrier_signal(ev_ccs[bank]);
                            bank_ccs_inflight[bank] = true;
                        }
                    } else {
                        dispatch_subset(sub, 0);
                        rt->sync();
                    }
                }
                if (async_stripe) {
                    drain_bank(0);
                    drain_bank(1);
                }
                tier.prob_map.clear();
            } else if (!moe.resident && !use_grouped) {
                // Fast path B: Hit-First Two-Wave Decode/Verify (up to 16 rows for EXL3 DFlash2).
                // When pre_wstate != nullptr, NVMe io_uring AND RAM BCS H2D ALREADY started right after the mixer was queued!
                const uint32_t mk = (uint32_t)(M * TK);
                ExpertTierPool::DecodeWaveState local_wstate;
                ExpertTierPool::DecodeWaveState* wsp = pre_wstate;
                int32_t* w0_smap_ptr = pre_smap ? pre_smap : smap;
                int32_t local_smap_w1[1024];
                int32_t* w1_smap_ptr = pre_smap_w1 ? pre_smap_w1 : local_smap_w1;
                if (wsp == nullptr) {
                    std::vector<int> unique_exps;
                    unique_exps.reserve((size_t)std::min(E, total_mk));
                    std::vector<uint8_t> seen((size_t)E, 0);
                    for (int i = 0; i < total_mk; ++i) {
                        const int32_t e = host_ids[i];
                        if (e < 0 || e >= E) continue;
                        if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                        if (seen[(size_t)e]) continue;
                        seen[(size_t)e] = 1;
                        unique_exps.push_back(e);
                    }
                    for (int e = 0; e < E; ++e) w1_smap_ptr[e] = -1;
                    local_wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, w0_smap_ptr);
                    if (want_cpu_cold) {
                        tier.start_decode_ram_bcs(*rt, local_wstate, w1_smap_ptr, M, true);
                    }
                    wsp = &local_wstate;
                }
                if (x3) {
                    if (wsp->n_vram_hits > 0) x3_run_wave(host_ids, w0_smap_ptr, M, 0, moe);
                } else if (wsp->n_vram_hits > 0) {
                    if (moe_smap_pinned[0] != nullptr) {
                        std::memcpy(moe_smap_pinned[0], w0_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->h2d(moe.slot_map_dev, moe_smap_pinned[0], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(moe.slot_map_dev, w0_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    if (M >= 2 && M <= 4 && (M * TK <= 64) && small_group_on) {
                        const uint32_t smg_gy = (ep_sz > 1) ? std::min<uint32_t>(mk, 32u) : std::min<uint32_t>(mk, 36u);
                        rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                                   s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                        rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                                   s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                                   I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                                   s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    } else {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    }
                    // CCS now executes Wave 0 asynchronously with ZERO host sync while O_DIRECT NVMe + BCS + CPU-Cold run!
                }
                bool cpu_cold_launched = pre_cpu_launched;
                uint16_t* y_cpu_buf = pre_y_cpu_buf;
                std::chrono::steady_clock::time_point t_cpu0 = pre_t_cpu0;
                auto ensure_u_pinned = [&]() {
                    if (u_pinned_ready) return;
                    if (ev3_signaled) {
                        rt->event_host_sync(rt->copy_event(3));
                        rt->event_host_reset(rt->copy_event(3));
                        ev3_signaled = false;
                    } else {
                        rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                        rt->sync();
                    }
                    u_pinned_ready = true;
                };
                if (!cpu_cold_launched && want_cpu_cold && !wsp->cpu_ram_hits.empty()) {
                    ensure_u_pinned();
                    std::vector<NcCpuColdExpertJob> cjobs;
                    cjobs.reserve(wsp->cpu_ram_hits.size());
                    for (const auto& rh : wsp->cpu_ram_hits) {
                        NcCpuColdExpertJob job;
                        const uint8_t* hbase = tier.host_slot_ptr(rh.hslot);
                        const auto& hd = tier.host_slot_heads[(size_t)rh.hslot];
                        job.w1 = hbase + tier.piece_off[0] + hd.h[0];
                        job.w1s = hbase + tier.piece_off[1] + hd.h[1];
                        job.w2 = hbase + tier.piece_off[2] + hd.h[2];
                        job.w2s = hbase + tier.piece_off[3] + hd.h[3];
                        for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                            if (host_ids[mk_i] == rh.e && job.count < 4) {
                                job.tok_idx[job.count] = mk_i / TK;
                                job.mk_idx[job.count] = mk_i;
                                ++job.count;
                            }
                        }
                        if (job.count > 0) cjobs.push_back(job);
                    }
                    if (!cjobs.empty()) {
                        y_cpu_buf = moe_y_cpu_pinned[cpu_cold_bank];
                        cpu_cold_bank ^= 1;
                        t_cpu0 = std::chrono::steady_clock::now();
                        cpu_cold_pool->start_async(moe_u_pinned, M, L, I,
                                                   cfg.squared_relu_tanh_clamp_scale,
                                                   1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                   std::move(cjobs), y_cpu_buf);
                        cpu_cold_launched = true;
                    }
                } else if (ev3_signaled && wsp->disk_misses.empty()) {
                    rt->event_host_sync(rt->copy_event(3));
                    rt->event_host_reset(rt->copy_event(3));
                    ev3_signaled = false;
                    u_pinned_ready = true;
                }
                if (tier.finish_decode_waves(*rt, *wsp, w1_smap_ptr, M, want_cpu_cold)) {
                    // Invalidate CCS L1/L2 caches after BCS copy engine writes into reused VRAM/probation slots!
                    if (tier.use_bcs) rt->barrier();
                    void* w1_smap_dev = s_moe_smap_w1 ? s_moe_smap_w1 : moe.slot_map_dev;
                    if (x3) {
                        x3_run_wave(host_ids, w1_smap_ptr, M, 1, moe);
                    } else if (moe_smap_pinned[1] != nullptr && s_moe_smap_w1 != nullptr) {
                        std::memcpy(moe_smap_pinned[1], w1_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->h2d(w1_smap_dev, moe_smap_pinned[1], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(w1_smap_dev, w1_smap_ptr, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    if (x3) {
                    } else if (M >= 2 && M <= 4 && (M * TK <= 64) && small_group_on) {
                        const uint32_t smg_gy = (ep_sz > 1) ? std::min<uint32_t>(mk, 32u) : std::min<uint32_t>(mk, 36u);
                        rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                                   s_moe_ids, w1_smap_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                        rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                                   s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                                   I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                                   s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    } else {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, w1_smap_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, w1_smap_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    }
                }
                const size_t row_b = (size_t)L * sizeof(uint16_t);
                if (cpu_cold_launched) {
                    cpu_cold_pool->wait();
                    tier.cpu_cold_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
                    const auto& cjobs = cpu_cold_pool->jobs();
                    const auto& offs = cpu_cold_pool->out_offs();
                    for (size_t ji = 0; ji < cjobs.size(); ++ji) {
                        const auto& j = cjobs[ji];
                        const int base = offs[ji];
                        for (int c = 0; c < j.count; ++c) {
                            const int mk_i = j.mk_idx[c];
                            rt->h2d(static_cast<uint8_t*>(s_moe_y) + (size_t)mk_i * row_b,
                                    y_cpu_buf + (size_t)(base + c) * (size_t)L, row_b);
                        }
                    }
                }
                if (want_cpu_cold && !wsp->cpu_disk_hits.empty()) {
                    ensure_u_pinned();
                    std::vector<NcCpuColdExpertJob> djobs;
                    djobs.reserve(wsp->cpu_disk_hits.size());
                    for (const auto& dm : wsp->cpu_disk_hits) {
                        NcCpuColdExpertJob job;
                        if (dm.padded) {
                            job.w1 = dm.buf + tier.piece_off[0] + dm.heads.h[0];
                            job.w1s = dm.buf + tier.piece_off[1] + dm.heads.h[1];
                            job.w2 = dm.buf + tier.piece_off[2] + dm.heads.h[2];
                            job.w2s = dm.buf + tier.piece_off[3] + dm.heads.h[3];
                        } else {
                            job.w1 = dm.buf;
                            job.w1s = dm.buf + tier.w1_bytes;
                            job.w2 = dm.buf + tier.w1_bytes + tier.w1s_bytes;
                            job.w2s = dm.buf + tier.w1_bytes + tier.w1s_bytes + tier.w2_bytes;
                        }
                        for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                            if (host_ids[mk_i] == dm.e && job.count < 4) {
                                job.tok_idx[job.count] = mk_i / TK;
                                job.mk_idx[job.count] = mk_i;
                                ++job.count;
                            }
                        }
                        if (job.count > 0) djobs.push_back(job);
                    }
                    if (!djobs.empty()) {
                        uint16_t* yd_buf = moe_y_cpu_pinned[cpu_cold_bank];
                        cpu_cold_bank ^= 1;
                        const auto td0 = std::chrono::steady_clock::now();
                        cpu_cold_pool->start_async(moe_u_pinned, M, L, I,
                                                   cfg.squared_relu_tanh_clamp_scale,
                                                   1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                   std::move(djobs), yd_buf);
                        cpu_cold_pool->wait();
                        tier.cpu_cold_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        const auto& dj = cpu_cold_pool->jobs();
                        const auto& doffs = cpu_cold_pool->out_offs();
                        for (size_t ji = 0; ji < dj.size(); ++ji) {
                            const auto& j = dj[ji];
                            const int base = doffs[ji];
                            for (int c = 0; c < j.count; ++c) {
                                const int mk_i = j.mk_idx[c];
                                rt->h2d(static_cast<uint8_t*>(s_moe_y) + (size_t)mk_i * row_b,
                                        yd_buf + (size_t)(base + c) * (size_t)L, row_b);
                            }
                        }
                    }
                } else if (ev3_signaled) {
                    rt->event_host_sync(rt->copy_event(3));
                    rt->event_host_reset(rt->copy_event(3));
                    ev3_signaled = false;
                }
            } else {
            if (x3) throw std::runtime_error("NemoChonk EXL3: expert path without a transfer stripe (fail-closed)");
            if (moe.resident) {
                for (int e = 0; e < E; ++e) {
                    if (dsv41_ep_owns(e, ep_rk, ep_sz)) smap[e] = e / ep_sz;
                }
            } else {
                std::vector<int> unique_exps;
                unique_exps.reserve((size_t)std::min(E, total_mk));
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int i = 0; i < total_mk; ++i) {
                    const int32_t e = host_ids[i];
                    if (e < 0 || e >= E) continue;
                    if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                    if (seen[(size_t)e]) continue;
                    seen[(size_t)e] = 1;
                    unique_exps.push_back(e);
                }
                auto wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, smap);
                (void)tier.finish_decode_waves(*rt, wstate, smap, M);
                if (tier.use_bcs) rt->barrier();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(moe.slot_map_dev, smap, (size_t)E * sizeof(int32_t));
                rt->sync();
            }

            if (use_grouped) {
                // Zero-alloc flat counting sort into pinned host buffers!
                const int n_slots = moe.resident ? moe.local_E : tier.num_slots;
                std::vector<int32_t> counts((size_t)n_slots, 0);
                int n_pairs = 0;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        ++counts[(size_t)smap[e]];
                        ++n_pairs;
                    }
                }
                std::vector<int32_t> offs((size_t)n_slots, 0);
                int run = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    offs[(size_t)sl] = run;
                    run += counts[(size_t)sl];
                }
                std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                int32_t* tiles_p = moe_tiles_pinned;
                int32_t* ptok_p = moe_ptok_pinned;
                int32_t* pmk_p = moe_pmk_pinned;
                const bool use_pinned = (tiles_p != nullptr && total_mk <= moe_pinned_cap);
                if (!use_pinned) {
                    tiles_v.resize((size_t)total_mk * 3);
                    ptok_v.resize((size_t)total_mk);
                    pmk_v.resize((size_t)total_mk);
                    tiles_p = tiles_v.data();
                    ptok_p = ptok_v.data();
                    pmk_p = pmk_v.data();
                }
                std::vector<int32_t> cur = offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        const int pos = cur[(size_t)smap[e]]++;
                        pmk_p[pos] = mk;
                        ptok_p[pos] = mk / TK;
                    }
                }
                int n_tiles = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    const int c = counts[(size_t)sl];
                    const int base = offs[(size_t)sl];
                    for (int off = 0; off < c; off += 128) {
                        const int np = std::min(128, c - off);
                        tiles_p[3 * n_tiles + 0] = sl;
                        tiles_p[3 * n_tiles + 1] = base + off;
                        tiles_p[3 * n_tiles + 2] = np;
                        ++n_tiles;
                    }
                }
                if (n_tiles > 0) {
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)n_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                }
            } else {
                const uint32_t mk = (uint32_t)(M * TK);
                rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                    [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                    [&] {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                                   s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    });
            }
            }
        } else if (x3) {
            x3_run_resident_small(moe, M, layer_tag);
        } else if (((M >= 2 && M <= 4 && (M * TK <= 64)) ||
                    (M >= 5 && M <= 16 && (M * TK <= 256) && k_moe_group_m16 != nullptr &&
                     !env_flag_on("XE_NC_NO_M16_KERNELS"))) && small_group_on) {
            const uint32_t mk = (uint32_t)(M * TK);
            const uint32_t smg_gy = (M > 4)
                                  ? ((ep_sz > 1) ? std::min<uint32_t>(mk, 64u) : std::min<uint32_t>(mk, 96u))
                                  : ((ep_sz > 1) ? std::min<uint32_t>(mk, 32u) : std::min<uint32_t>(mk, 36u));
            ze_kernel_handle_t k_grp = (M > 4) ? k_moe_group_m16 : k_moe_group_small_m;
            const uint32_t grp_lsz = (M > 4) ? 256u : 64u;
            rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                [&] {
                    rt->launch(k_grp, 1, 1, 1, grp_lsz, 1, 1,
                               s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                    rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), smg_gy, 1, 128, 1, 1,
                               s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), smg_gy, 1, 64, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
                });
        } else {
            const uint32_t mk = (uint32_t)(M * TK);
            rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                [&] {
                    rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), mk, 1, 64, 1, 1,
                               s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                               TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), mk, 1, 64, 1, 1,
                               s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                });
        }

        // 5. Weighted reduce over top-k (+ EP-2/TP-2 zero-CPU-sync P2P AllReduce) + latent RMSNorm
        if (ep_sz == 2 && opt.ep_peer != nullptr && (opt.ep_peer->p2p || tp2_relay_fused()) &&
            M <= kDsv41EpSmallMaxRows && L <= 1536) {
            const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
            tp2_fused(ep_rk, (size_t)M * (size_t)L * sizeof(float), [&](int rk_mode) {
                rt->launch(k_tp2_moe_reduce_ar_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_bf16,
                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rk_mode, TK, L, slot_f32_stride, cfg.norm_eps);
            });
        } else {
            const int do_norm = (ep_sz == 1) ? 1 : 0;
            rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w,
                       s_moe_lat_f32, s_moe_lat_bf16, TK, L, cfg.norm_eps,
                       ep_rk, ep_sz, do_norm);
            if (ep_sz > 1) {
                ep2_allreduce_latent(M, L, s_moe_lat_f32, moe.latent_norm_w, s_moe_lat_bf16);
            }
        }

        // 6. Latent up-projection -> [M, D] (+ in --tp 2: fused add + ONE AllReduce unless deferred to fused AR+wide_write_read!)
        if (tp_size() > 1) {
            void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)moe.up_proj_col_off * 2;
            run_linear(moe.up_proj, lat_slice, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
            if (!defer_ar) {
                if (opt.ep_peer != nullptr && opt.ep_peer->p2p && M <= kDsv41EpSmallMaxRows && (D % 8 == 0)) {
                    ++tp_epoch;
                    const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                    rt->launch(k_tp2_ar_add_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               out_routed, out_shared, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               tp_rank(), M, D, slot_bf16_stride);
                } else {
                    const int64_t tot = (int64_t)M * D;
                    rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               out_routed, out_shared, out_routed, tot);
                    tp2_allreduce_bf16(M, D, out_routed);
                }
            }
        } else {
            run_linear(moe.up_proj, s_moe_lat_bf16, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
        }
    }

    void snapshot_verify_state() {
        if (!opt.rollback) return;
        // Keep the live slot untouched until the length of the accepted prefix is known.
        bak_pos = cur_pos;
        bak_valid = true;
        verify_pending_commit = true;
        if (mtp.loaded) {
            mtp.synced_pos_bak = mtp.synced_pos;
        }
    }

    void restore_verify_state(int keep_pos) {
        if (!opt.rollback || !bak_valid) return;
        if (keep_pos >= bak_pos && keep_pos <= bak_pos + verify_len) {
            // O(1) zero-copy ring commit: 0 d2d copies, 0 GPU launches!
            const int accepted = keep_pos - bak_pos;
            if (accepted > 0) {
                gdp_cur_slot = (gdp_cur_slot + accepted) % gdp_slots();
            }
            cur_pos = keep_pos;
            verify_pending_commit = false;
            bak_valid = false;
        }
    }

    void reset_states() {
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        for (auto& b : blocks) {
            if (!b.spec.is_gdp) continue;
            rt->memset_zero(b.gdp.s_state, s_bytes);
            rt->memset_zero(b.gdp.conv_ring, c_bytes);
        }
        cur_pos = 0;
        bak_pos = 0;
        verify_len = 0;
        gdp_cur_slot = 0;
        bak_valid = false;
        verify_pending_commit = false;
        imm_dirty = true;
        if (mtp.loaded) {
            mtp.synced_pos = 0;
            mtp.synced_pos_bak = 0;
        }
    }

    void stage_embed_tokens_pinned(const std::vector<int32_t>& tokens, int start_pos = -1) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        const uint16_t* emb_base = tok_emb_host_ptr->data();
        uint16_t* dst = static_cast<uint16_t*>(emb_pinned_host);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = tokens[(size_t)m];
            if (tid < 0 || tid >= cfg.vocab_size) {
                throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
            }
            std::memcpy(dst + (size_t)m * (size_t)D,
                        emb_base + (size_t)tid * (size_t)D,
                        (size_t)D * sizeof(uint16_t));
        }
        apply_embed_overrides(dst, start_pos, M);
    }

    // start_pos >= 0 applies emb_overrides for absolute positions [start_pos, start_pos + M).
    void embed_tokens_to_dev(const std::vector<int32_t>& tokens, void* dst_dev, int start_pos = -1, bool catchup = false) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        const uint16_t* emb_base = tok_emb_host_ptr->data();
        // The next proposal can overwrite the decode staging buffer while a
        // catch-up upload is pending. Reuse the fenced prefill buffers for it.
        if (!catchup && M <= kMaxVerify && emb_pinned_host != nullptr) {
            if (!active_pos_dev) stage_embed_tokens_pinned(tokens, start_pos);
            rt->h2d(dst_dev, emb_pinned_host, (size_t)M * (size_t)D * sizeof(uint16_t));
            return;
        }
        if (M <= kTpArMaxRows) {
            const int sl = emb_prefill_slot;
            emb_prefill_slot ^= 1;
            if (!emb_prefill_pinned[sl]) {
                emb_prefill_pinned[sl] = rt->alloc_host((size_t)kTpArMaxRows * (size_t)D * sizeof(uint16_t), 4096);
            }
            if (emb_prefill_busy[sl]) {
                rt->sync();
                emb_prefill_busy[0] = false;
                emb_prefill_busy[1] = false;
            }
            uint16_t* dst = static_cast<uint16_t*>(emb_prefill_pinned[sl]);
            for (int m = 0; m < M; ++m) {
                const int32_t tid = tokens[(size_t)m];
                if (tid < 0 || tid >= cfg.vocab_size) {
                    throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
                }
                std::memcpy(dst + (size_t)m * (size_t)D,
                            emb_base + (size_t)tid * (size_t)D,
                            (size_t)D * sizeof(uint16_t));
            }
            apply_embed_overrides(dst, start_pos, M);
            rt->h2d(dst_dev, emb_prefill_pinned[sl], (size_t)M * (size_t)D * sizeof(uint16_t));
            emb_prefill_busy[sl] = true;
            return;
        }
        std::vector<uint16_t> host_emb((size_t)M * (size_t)D);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = tokens[(size_t)m];
            if (tid < 0 || tid >= cfg.vocab_size) {
                throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
            }
            std::memcpy(host_emb.data() + (size_t)m * (size_t)D,
                        emb_base + (size_t)tid * (size_t)D,
                        (size_t)D * sizeof(uint16_t));
        }
        apply_embed_overrides(host_emb.data(), start_pos, M);
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->h2d(dst_dev, host_emb.data(), host_emb.size() * sizeof(uint16_t));
        rt->sync();
    }

    // Run one forward step of the built-in Depth-3 MoE MTP block on (tokens, h_in_dev) at start_pos.
    // Produces post-mtp_norm hidden states in s_mtp_x [M, D] BF16.
    // When kv_only=true (prefill sync & mtp_catchup), only populates MTP DSA KV + indexer K cache
    // using zero-VRAM wkv_only (N=512, 9x-17x less GEMM than full wqkv) and skips attention + MoE!
    void run_mtp_forward(const std::vector<int32_t>& tokens, void* h_in_dev, int start_pos, bool kv_only = false,
                         const std::vector<NemoChonkSlotRow>* slot_rows = nullptr, bool catchup = false) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        ensure_scratch(M);
        embed_tokens_to_dev(tokens, s_emb, -1, kv_only);

        // 1. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> s_mtp_cat [M, 2*D]
        rt->launch(k_mtp_concat_rmsnorm, (uint32_t)M, 2, 1, 256, 1, 1,
                   s_emb, h_in_dev, mtp.mtp_norm_e_w, mtp.mtp_norm_h_w, s_mtp_cat, D, cfg.norm_eps);

        // 2. x = s_mtp_cat @ mtp_linear^T -> s_mtp_res [M, D] (single residual stream!)
        run_linear(mtp.mtp_linear, s_mtp_cat, s_mtp_res, M, 2 * D, D, 0, false);

        // 3. Pre-attention RMSNorm -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mtp_res, mtp.attn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 0);

        if (kv_only) {
            void* null_pos = dev_null_pos_buf;
            if (mtp.dsa.wkv_only.w_dev != nullptr) {
                // The catch-up K/V subview must use the same dot product as the
                // corresponding rows of a complete draft step, including rounding.
                run_linear(mtp.dsa.wkv_only, s_x, s_dsa_qkv, M, D, 512, 0, false, -2, nullptr,
                           catchup ? mtp.dsa.wqkv.N : 0);
                if (cfg.mtp_dsa_fp8_kv_cache) {
                    rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               512, 0, 512, 256, null_pos, mtp.dsa.kv_blk);
                } else {
                    rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               512, 0, 512, 256, null_pos, mtp.dsa.kv_blk);
                }
            } else {
                const int H = local_dsa_heads();
                const int H256 = H * cfg.head_dim;
                const int qkv_stride = H256 + 512;
                run_linear(mtp.dsa.wqkv, s_x, s_dsa_qkv, M, D, qkv_stride, 0, false);
                if (cfg.mtp_dsa_fp8_kv_cache) {
                    rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               qkv_stride, H256, qkv_stride, H256 + 256, null_pos, mtp.dsa.kv_blk);
                } else {
                    rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_dsa_qkv, s_dsa_qkv, mtp.dsa.kv_cache, start_pos,
                               qkv_stride, H256, qkv_stride, H256 + 256, null_pos, mtp.dsa.kv_blk);
                }
            }
            if (mtp.dsa.has_indexer) {
                const int n_idx_heads = mtp.dsa.idx_wq_b.N / 128;
                const int kw_stride = 128 + n_idx_heads;
                run_linear(mtp.dsa.idx_wk_wproj, s_x, s_idx_kw, M, D, kw_stride, 0, false);
                rt->launch(k_dsa_idx_k_store_fp8, (uint32_t)M, 1, 1, 128, 1, 1,
                           s_idx_kw, mtp.dsa.idx_k_ln_w, mtp.dsa.idx_k_ln_b, mtp.dsa.idx_k_fp8, mtp.dsa.idx_k_sc,
                           start_pos, kw_stride, cfg.dsa_norm_eps, null_pos, mtp.dsa.idx_blk, mtp.dsa.sc_blk);
            }
            imm_dirty = true;
            return;
        }

        // 4. Optional shortcut pre-norm on pre-attention residual -> s_sc_x
        if (cfg.mtp_shortcut_moe) {
            rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_mtp_res, mtp.sc_pre_norm_w, s_sc_x, s_mtp_res, D, cfg.norm_eps, 0);
        }

        // 5. DSA Sparse MQA (BF16 KV cache!) -> s_mixer_out
        if (slot_rows) {  // every row belongs to its own sequence
            const int H256 = local_dsa_heads() * cfg.head_dim;
            run_linear(mtp.dsa.wqkv, s_x, s_dsa_qkv, M, D, H256 + 512, 0, false);
            for (int r = 0; r < M; ++r) {
                const auto& sr = (*slot_rows)[(size_t)r];
                const auto& qm = seqs[(size_t)sr.slot].mtp_p;
                const DsaRow dr{r, qm[0], qm[1], qm[2]};
                run_dsa(mtp.dsa, static_cast<uint8_t*>(s_x) + (size_t)r * (size_t)D * 2, nullptr, 1, sr.pos,
                        cfg.mtp_dsa_fp8_kv_cache, cfg.mtp_dsa_topk, -2, false, &dr);
            }
            run_linear(mtp.dsa.wo, s_dsa_attn, s_mixer_out, M, H256, D, 0, false);
            if (tp_size() > 1) tp2_allreduce_bf16(M, D, s_mixer_out);  // as run_dsa does on the serial MTP path
        } else {
            run_dsa(mtp.dsa, s_x, s_mixer_out, M, start_pos, cfg.mtp_dsa_fp8_kv_cache, cfg.mtp_dsa_topk);
        }

        // 6. residual += attn_out; normed_ffn = RMSNorm(residual, ffn_norm) -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mixer_out, mtp.ffn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 1);

        // 7. Shortcut Latent MXFP4 MoE
        void* routed_in = cfg.mtp_shortcut_moe ? s_sc_x : s_x;
        run_moe(mtp.moe, routed_in, s_x, s_ffn_out, s_shared_out, M, /*layer_tag=*/9999);

        // 8. ffn_total = routed + shared (already summed + AllReduced in --tp 2!); h_out = RMSNorm(residual + ffn_total, mtp_norm) -> s_mtp_x
        if (tp_size() == 1) {
            const int64_t tot = (int64_t)M * D;
            rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                       s_ffn_out, s_shared_out, s_ffn_out, tot);
        }
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_ffn_out, mtp.mtp_norm_w, s_mtp_x, s_mtp_res, D, cfg.norm_eps, 1);
    }

    int run_lm_head_and_argmax(void* h_dev, int M_rows, std::vector<float>* logits, bool all_logits,
                               bool use_mtp_head = false) {
        const int V_full = cfg.vocab_size;
        const DevLinear& head = (use_mtp_head && !all_logits && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        const int nrows = all_logits ? M_rows : 1;
        void* h_src = all_logits ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");

        int tok = -1;
        last_argmax_v = -std::numeric_limits<float>::infinity();
        if (logits != nullptr) {
            if (tp_size() == 1) {
                logits->resize((size_t)nrows * (size_t)V_full);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data(), s_logits, logits->size() * sizeof(float));
                    rt->sync();
                }
                const float* last_row = logits->data() + (size_t)(nrows - 1) * (size_t)V_full;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_full; ++i) {
                    if (last_row[i] > bv) { bv = last_row[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi;
            } else {
                // Caller pre-resized logits to nrows * V_full; each TP rank copies its vocab shard in parallel!
                if (nrows == 1) {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data() + (size_t)v_off, s_logits, (size_t)V_loc * sizeof(float));
                    rt->sync();
                } else {
                    std::vector<float> tmp((size_t)nrows * (size_t)V_loc);
                    {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->d2h(tmp.data(), s_logits, tmp.size() * sizeof(float));
                        rt->sync();
                    }
                    for (int r = 0; r < nrows; ++r) {
                        std::memcpy(logits->data() + (size_t)r * (size_t)V_full + (size_t)v_off,
                                    tmp.data() + (size_t)r * (size_t)V_loc,
                                    (size_t)V_loc * sizeof(float));
                    }
                }
                const float* last_shard = logits->data() + (size_t)(nrows - 1) * (size_t)V_full + (size_t)v_off;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_loc; ++i) {
                    if (last_shard[i] > bv) { bv = last_shard[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi + v_off;
            }
        } else {
            // Fast 2-stage GPU argmax on last row only
            void* last_logits = static_cast<uint8_t*>(s_logits) + (size_t)(nrows - 1) * (size_t)V_loc * sizeof(float);
            const int num_wg = 256;
            rt->launch(k_argmax_s1, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       last_logits, s_argmax_v, s_argmax_i, V_loc, num_wg);
            if (tp_size() > 1) {
                rt->launch(k_argmax_s2_val, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, num_wg);
                float val = -std::numeric_limits<float>::infinity();
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->d2h(&val, s_argmax_val, sizeof(float));
                    rt->sync();
                }
                last_argmax_v = val;
                tok += v_off;
            } else {
                rt->launch(k_argmax_s2, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, num_wg);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->sync();
                }
            }
        }
        return tok;
    }

    void run_lm_head_and_argmax_rows(void* h_dev, int M_rows, std::vector<int>& out_toks,
                                     std::vector<float>* out_vals) {
        const int V_loc = lm_head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        run_linear(lm_head, h_dev, s_logits, M_rows, D, V_loc, 0, true, -1, "lm_head");
        const int num_wg = 256;
        rt->launch(k_argmax_s1, (uint32_t)num_wg, (uint32_t)M_rows, 1, 256, 1, 1,
                   s_logits, s_argmax_v, s_argmax_i, V_loc, num_wg);
        rt->launch(k_argmax_s2_val, (uint32_t)M_rows, 1, 1, 256, 1, 1,
                   s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, num_wg);
        out_toks.resize((size_t)M_rows);
        if (out_vals) out_vals->resize((size_t)M_rows);
        if (M_rows <= kMaxVerify && argmax_tok_pinned != nullptr && argmax_val_pinned != nullptr) {
            rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (out_vals) rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)M_rows * sizeof(float));
            rt->sync();
            for (int r = 0; r < M_rows; ++r) {
                out_toks[(size_t)r] = argmax_tok_pinned[r] + v_off;
                if (out_vals) (*out_vals)[(size_t)r] = argmax_val_pinned[r];
            }
        } else {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->d2h(out_toks.data(), s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (out_vals) rt->d2h(out_vals->data(), s_argmax_val, (size_t)M_rows * sizeof(float));
            rt->sync();
            for (int r = 0; r < M_rows; ++r) out_toks[(size_t)r] += v_off;
        }
    }

    // Validate the entire projected vocabulary before any top-K filtering.
    // Diagnostics are opt-in and intentionally excluded from throughput runs.
    void check_draft_projection(void* input, int rows) {
        const size_t count = (size_t)rows * (size_t)lm_head.N;
        std::vector<uint32_t> fused(count), baseline(count);
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->d2h(fused.data(), s_logits, count * sizeof(uint32_t));
        run_linear(lm_head, input, s_logits, rows, lm_head.K, lm_head.N, 0, true, -1, "lm_head");
        rt->d2h(baseline.data(), s_logits, count * sizeof(uint32_t));
        rt->sync();
        const auto diff = std::mismatch(fused.begin(), fused.end(), baseline.begin());
        if (diff.first != fused.end()) {
            const size_t at = (size_t)(diff.first - fused.begin());
            std::fprintf(stderr, "[nc-dflash2-proj] rows=%d index=%zu fused=%08x reference=%08x\n",
                         rows, at, fused[at], baseline[at]);
            throw std::runtime_error("NemoChonk DFlash2: fused EXL3 projection mismatch");
        }
        std::fprintf(stderr, "[nc-dflash2-proj] rows=%d logits=%zu ndiff=0\n", rows, count);
    }

    void run_lm_head_and_topk(void* h_dev, int M_rows, bool all_rows, std::vector<NemoChonkTopKRow>& out_rows,
                              bool use_mtp_head = false, bool full_topk = false) {
        // The DFlash2 selector consumes exactly 32 sorted pairs. Keep the
        // target's Min-P certificate and its overflow fallback at full size.
        static_assert(nc_dflash_detail::kTop <= NemoChonkTopKRow::kShardK);
        const int K = full_topk ? nc_dflash_detail::kTop : NemoChonkTopKRow::kShardK;
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        const int nrows = all_rows ? M_rows : 1;
        void* h_src = all_rows ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        if (!use_mtp_head && k_x3_proj_dec && nrows >= 1 && nrows <= 8 &&
            D == 3072 && V_loc == nc_dflash_detail::kVocab && v_off == 0) {
            // s_argmax_v has >= 256 floats. Its first 32 slots hold four
            // disjoint row sums until projection finishes on the in-order list.
            rt->ts_project(nrows, -1, full_topk ? "dflash_lm_head" : "lm_head", [&] { return head.bytes; }, [&] {
                rt->launch(k_x3_proj_rot, 4, (uint32_t)nrows, 1, 16, 1, 1,
                           h_src, head.suh, x3_head_a, s_argmax_v, nrows, D);
                rt->launch(k_x3_proj_dec, (uint32_t)(V_loc / 128), 1, 1, 512, 1, 1,
                           x3_head_a, s_argmax_v, head.w_dev, head.svh, s_logits, nrows, V_loc, D);
            });
            if (draft_proj_check) check_draft_projection(h_src, nrows);
        } else {
            run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
        }

        if (full_topk && dflash && dflash->draft_head.enabled()) {
            dflash->draft_head.collect(*rt, nrows, V_loc, v_off, s_logits, s_topk_pv, s_topk_pi,
                                       s_argmax_v, s_argmax_i, s_topk_ov, s_topk_oi, k_topk_s1, k_topk_s2,
                                       topk_val_pinned, topk_idx_pinned, out_rows);
            return;
        }

        // Ultra-fast 1-pass threshold gather (~25 us vs 512 us topk_f32_stage1/2 -> saves ~1.8 ms/step on MTP-K3!).
        // Guarantees every unreturned logit is strictly < tail_bound (exact certificate; automatic fallback on overflow).
        if (!full_topk && (V_loc % 4 == 0) && k_minp_gather != nullptr && s_minp_cnt != nullptr &&
            nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr &&
            minp_cnt_pinned != nullptr && argmax_val_pinned != nullptr && argmax_tok_pinned != nullptr &&
            !env_flag_on("XE_NC_USE_TOPK_SORT")) {
            // Target verification only. The stricter window reduces the
            // number of 64-way overflows. Consumers check the actual tail
            // against each request and fetch full logits if necessary.
            const bool tight = tight_verify_gather && all_rows && !use_mtp_head && nrows > 1;
            rt->launch(k_argmax_s1, 256, (uint32_t)nrows, 1, 256, 1, 1,
                       s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
            rt->launch(k_argmax_s2_val, (uint32_t)nrows, 1, 1, 256, 1, 1,
                       s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
            const float margin = nc_verify_gather(tight ? verify_gather_margin : minp_gather_margin(), minp_cnt_pinned,
                                                   nrows, K, [&](float width) {
                rt->memset_zero(s_minp_cnt, (size_t)nrows * sizeof(int));
                rt->launch(k_minp_gather, 32, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_argmax_val, s_topk_ov, s_topk_oi, s_minp_cnt, V_loc, K, width);
                const size_t n_el = (size_t)nrows * (size_t)K;
                rt->d2h(minp_cnt_pinned, s_minp_cnt, (size_t)nrows * sizeof(int));
                if (!tight) {
                    rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)nrows * sizeof(float));
                    rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)nrows * sizeof(int));
                }
                rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
                rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
                rt->sync();
            });
            out_rows.resize((size_t)nrows);
            int over_rows[kMaxVerify];
            int n_over = 0;
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                const int cnt = minp_cnt_pinned[r];
                if (cnt > 0 && cnt <= K) {
                    const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                    const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                    dst.count = cnt;
                    for (int i = 0; i < cnt; ++i) {
                        dst.val[i] = vp[i];
                        dst.idx[i] = ip[i] + v_off;
                    }
                    nc_sort_topk_row(dst);
                    // A nonempty gather without overflow contains the
                    // row maximum. Sorting puts it in the first entry.
                    dst.tail_bound = (tight ? dst.val[0] : argmax_val_pinned[r]) - margin;
                } else {
                    over_rows[n_over++] = r;
                }
            }
            if (n_over > 0) {
                run_topk64_overflow_rows(V_loc, v_off, over_rows, n_over, out_rows);
            }
            return;
        }

        constexpr int num_wg = 128;
        rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)nrows, 1, 256, 1, 1,
                   s_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
        rt->launch(k_topk_s2, 1, (uint32_t)nrows, 1, 256, 1, 1,
                   s_topk_pv, s_topk_pi, s_topk_ov, s_topk_oi, num_wg * K, K, V_loc);

        out_rows.resize((size_t)nrows);
        const size_t n_el = (size_t)nrows * (size_t)K;
        if (nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr) {
            rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
            rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            rt->sync();
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                dst.count = K;
                for (int i = 0; i < K; ++i) {
                    dst.val[i] = vp[i];
                    dst.idx[i] = ip[i] + v_off;
                }
                dst.tail_bound = vp[K - 1];
            }
        } else {
            std::vector<float> hv(n_el);
            std::vector<int> hi(n_el);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(hv.data(), s_topk_ov, n_el * sizeof(float));
                rt->d2h(hi.data(), s_topk_oi, n_el * sizeof(int));
                rt->sync();
            }
            for (int r = 0; r < nrows; ++r) {
                auto& dst = out_rows[(size_t)r];
                dst.count = K;
                for (int i = 0; i < K; ++i) {
                    dst.val[i] = hv[(size_t)r * (size_t)K + (size_t)i];
                    dst.idx[i] = hi[(size_t)r * (size_t)K + (size_t)i] + v_off;
                }
                dst.tail_bound = dst.val[K - 1];
            }
        }
    }

    // The candidates of the last step's rows again, within `width` of each row's best logit (nc_widen_topk_rows).
    // False without the threshold gather. The logits and row maxima of the step are still on the GPU.
    bool regather_topk(int n, float width, std::vector<NemoChonkTopKRow>& out_rows) {
        constexpr int K = NemoChonkTopKRow::kShardK;
        const int V_loc = lm_head.N, v_off = vocab_off();
        if (n < 1 || n > kMaxVerify || !use_fast_minp_gather(V_loc, n)) return false;
        const size_t n_el = (size_t)n * (size_t)K;
        rt->memset_zero(s_minp_cnt, (size_t)n * sizeof(int));
        rt->launch(k_minp_gather, 32, (uint32_t)n, 1, 256, 1, 1,
                   s_logits, s_argmax_val, s_topk_ov, s_topk_oi, s_minp_cnt, V_loc, K, width);
        rt->d2h(minp_cnt_pinned, s_minp_cnt, (size_t)n * sizeof(int));
        rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)n * sizeof(float));
        rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
        rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
        rt->sync();
        out_rows.assign((size_t)n, {});
        int over[kMaxVerify], n_over = 0;
        for (int r = 0; r < n; ++r) {
            const int cnt = minp_cnt_pinned[r];
            if (cnt <= 0 || cnt > K) {
                over[n_over++] = r;
                continue;
            }
            auto& dst = out_rows[(size_t)r];
            dst.count = cnt;
            for (int i = 0; i < cnt; ++i) {
                dst.val[i] = topk_val_pinned[(size_t)r * (size_t)K + (size_t)i];
                dst.idx[i] = topk_idx_pinned[(size_t)r * (size_t)K + (size_t)i] + v_off;
            }
            nc_sort_topk_row(dst);
            dst.tail_bound = argmax_val_pinned[r] - width;
        }
        if (n_over > 0) run_topk64_overflow_rows(V_loc, v_off, over, n_over, out_rows);
        return true;
    }

    void run_topk64_overflow_rows(int V_loc, int v_off, const int* rows, int n_over,
                                  std::vector<NemoChonkTopKRow>& out_rows) {
        if (n_over <= 0) return;
        constexpr int K = NemoChonkTopKRow::kShardK;
        constexpr int num_wg = 128;
        auto run_span = [&](int r_beg, int span) {
            void* row_logits = static_cast<uint8_t*>(s_logits) + (size_t)r_beg * (size_t)V_loc * sizeof(float);
            void* dst_v = static_cast<uint8_t*>(s_topk_ov) + (size_t)r_beg * (size_t)K * sizeof(float);
            void* dst_i = static_cast<uint8_t*>(s_topk_oi) + (size_t)r_beg * (size_t)K * sizeof(int);
            rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)span, 1, 256, 1, 1,
                       row_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
            rt->launch(k_topk_s2, 1, (uint32_t)span, 1, 256, 1, 1,
                       s_topk_pv, s_topk_pi, dst_v, dst_i, num_wg * K, K, V_loc);
            rt->d2h(topk_val_pinned + (size_t)r_beg * (size_t)K, dst_v, (size_t)span * (size_t)K * sizeof(float));
            rt->d2h(topk_idx_pinned + (size_t)r_beg * (size_t)K, dst_i, (size_t)span * (size_t)K * sizeof(int));
        };
        const int r_first = rows[0];
        const int r_last = rows[n_over - 1];
        const int full_span = r_last - r_first + 1;
        if (n_over == 1 || full_span <= n_over * 2) {
            run_span(r_first, full_span);
        } else {
            for (int i = 0; i < n_over; ) {
                int j = i + 1;
                while (j < n_over && rows[j] == rows[j - 1] + 1) ++j;
                run_span(rows[i], j - i);
                i = j;
            }
        }
        rt->sync();
        for (int i = 0; i < n_over; ++i) {
            const int r = rows[i];
            auto& dst = out_rows[(size_t)r];
            const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
            const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
            dst.count = K;
            for (int j = 0; j < K; ++j) {
                dst.val[j] = vp[j];
                dst.idx[j] = ip[j] + v_off;
            }
            dst.tail_bound = vp[K - 1];
        }
    }

    void read_last_logits_row(int row, float* dst_shard) {
        const int V_loc = lm_head.N;
        const size_t bytes = (size_t)V_loc * sizeof(float);
        void* src = static_cast<uint8_t*>(s_logits) + (size_t)row * bytes;
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->d2h(dst_shard, src, bytes);
        rt->sync();
    }

    // Batched exact sorted top-64 + per-row softmax mass (reuses dead s_topk_pv / s_topk_pi after k_topk_s2: 0 extra VRAM).
    void read_top64_and_mass_rows(int rows, const float* temperatures, GpuTop64Mass* out) {
        if (rows < 1 || rows > kMaxVerify) {
            throw std::runtime_error("NemoChonk: read_top64_and_mass_rows invalid rows");
        }
        if (!temperatures || !out) {
            throw std::runtime_error("NemoChonk: read_top64_and_mass_rows null pointer");
        }
        if (!s_logits || !s_topk_pv || !s_topk_pi || !s_topk_ov || !s_topk_oi ||
            !topk_val_pinned || !topk_idx_pinned || !mass_pinned || !k_mass_s1 || !k_mass_s2) {
            throw std::runtime_error("NemoChonk: read_top64_and_mass_rows missing topk/mass scratch");
        }
        constexpr int K = GpuTop64Mass::K;
        constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
        static_assert(K == NemoChonkTopKRow::kShardK, "GpuTop64Mass::K must match NemoChonkTopKRow::kShardK");
        const int V_loc = lm_head.N;
        const int v_off = vocab_off();
        rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)rows, 1, 256, 1, 1,
                   s_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
        rt->launch(k_topk_s2, 1, (uint32_t)rows, 1, 256, 1, 1,
                   s_topk_pv, s_topk_pi, s_topk_ov, s_topk_oi, num_wg * K, K, V_loc);
        const size_t n_el = (size_t)rows * (size_t)K;
        rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
        rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
        for (int r = 0; r < rows; ++r) {
            if (temperatures[r] > 0.0f) {
                void* row_logits = static_cast<uint8_t*>(s_logits) + (size_t)r * (size_t)V_loc * sizeof(float);
                void* row_topv = static_cast<uint8_t*>(s_topk_ov) + (size_t)r * (size_t)K * sizeof(float);
                void* part = static_cast<uint8_t*>(s_topk_pv) + (size_t)r * (size_t)num_wg * 2ULL * sizeof(float);
                void* mout = static_cast<uint8_t*>(s_topk_pi) + (size_t)r * 2ULL * sizeof(float);
                rt->launch(k_mass_s1, (uint32_t)num_wg, 1, 1, 256, 1, 1, row_logits, row_topv, part, V_loc, temperatures[r]);
                rt->launch(k_mass_s2, 1, 1, 1, 256, 1, 1, part, mout, num_wg);
                rt->d2h(mass_pinned + (size_t)r * 2ULL, mout, 2ULL * sizeof(float));
            }
        }
        rt->sync();
        for (int r = 0; r < rows; ++r) {
            GpuTop64Mass& g = out[r];
            const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
            const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
            for (int i = 0; i < K; ++i) {
                g.val[i] = vp[i];
                g.idx[i] = ip[i] + v_off;
            }
            if (temperatures[r] > 0.0f) {
                g.mass = mass_pinned[(size_t)r * 2ULL];
                g.row_has_nan = mass_pinned[(size_t)r * 2ULL + 1ULL] != 0.0f;
            } else {
                g.mass = 0.0f;
                g.row_has_nan = false;
            }
        }
    }

    enum class OutputMode { Normal, ArgmaxRows, TopK };

    // Record-safe (zero rt->sync()) lm_head + argmax/top-K gather + pinned D2H staging for M <= kMaxVerify!
    bool use_fast_minp_gather(int V_loc, int nrows) const {
        return (V_loc % 4 == 0) && k_minp_gather != nullptr && s_minp_cnt != nullptr &&
               nrows <= kMaxVerify && topk_val_pinned != nullptr && topk_idx_pinned != nullptr &&
               minp_cnt_pinned != nullptr && argmax_val_pinned != nullptr && argmax_tok_pinned != nullptr &&
               !env_flag_on("XE_NC_USE_TOPK_SORT");
    }

    static float minp_gather_margin() {
        static const float val = [] {
            if (const char* ev = std::getenv("XE_NC_MINP_MARGIN")) {
                const float v = std::strtof(ev, nullptr);
                if (v >= 2.0f && v <= 20.0f) return v;
            }
            return 6.0f;
        }();
        return val;
    }

    void emit_lm_head_decode_pinned(void* h_dev, int M_rows, bool all_rows, OutputMode out_mode,
                                    bool want_vals, bool use_mtp_head) {
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int D = cfg.dim;
        if (out_mode == OutputMode::ArgmaxRows) {
            run_linear(head, h_dev, s_logits, M_rows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
            rt->launch(k_argmax_s1, 256, (uint32_t)M_rows, 1, 256, 1, 1,
                       s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
            rt->launch(k_argmax_s2_val, (uint32_t)M_rows, 1, 1, 256, 1, 1,
                       s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
            rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)M_rows * sizeof(int));
            if (want_vals) rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)M_rows * sizeof(float));
            return;
        }
        const int nrows = all_rows ? M_rows : 1;
        void* h_src = all_rows ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, use_mtp_head ? "mtp_lm_head" : "lm_head");
        if (out_mode == OutputMode::TopK) {
            constexpr int K = NemoChonkTopKRow::kShardK;
            const size_t n_el = (size_t)nrows * (size_t)K;
            if (use_fast_minp_gather(V_loc, nrows)) {
                const float kMargin = minp_gather_margin();
                rt->launch(k_argmax_s1, 256, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_argmax_v, s_argmax_i, V_loc, 256);
                rt->launch(k_argmax_s2_val, (uint32_t)nrows, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
                rt->memset_zero(s_minp_cnt, (size_t)nrows * sizeof(int));
                rt->launch(k_minp_gather, 32, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_argmax_val, s_topk_ov, s_topk_oi, s_minp_cnt, V_loc, K, kMargin);
                rt->d2h(minp_cnt_pinned, s_minp_cnt, (size_t)nrows * sizeof(int));
                rt->d2h(argmax_val_pinned, s_argmax_val, (size_t)nrows * sizeof(float));
                rt->d2h(argmax_tok_pinned, s_argmax_tok, (size_t)nrows * sizeof(int));
                rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
                rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            } else {
                constexpr int num_wg = 128;
                rt->launch(k_topk_s1, (uint32_t)num_wg, (uint32_t)nrows, 1, 256, 1, 1,
                           s_logits, s_topk_pv, s_topk_pi, V_loc, K, num_wg);
                rt->launch(k_topk_s2, 1, (uint32_t)nrows, 1, 256, 1, 1,
                           s_topk_pv, s_topk_pi, s_topk_ov, s_topk_oi, num_wg * K, K, V_loc);
                rt->d2h(topk_val_pinned, s_topk_ov, n_el * sizeof(float));
                rt->d2h(topk_idx_pinned, s_topk_oi, n_el * sizeof(int));
            }
            return;
        }
        // OutputMode::Normal (argmax on last row only, logits == nullptr)
        void* last_logits = static_cast<uint8_t*>(s_logits) + (size_t)(nrows - 1) * (size_t)V_loc * sizeof(float);
        rt->launch(k_argmax_s1, 256, 1, 1, 256, 1, 1, last_logits, s_argmax_v, s_argmax_i, V_loc, 256);
        rt->launch(k_argmax_s2_val, 1, 1, 1, 256, 1, 1, s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, 256);
        rt->d2h(argmax_tok_pinned, s_argmax_tok, sizeof(int));
        rt->d2h(argmax_val_pinned, s_argmax_val, sizeof(float));
    }

    int read_lm_head_decode_pinned(int M_rows, bool all_rows, OutputMode out_mode,
                                   std::vector<int>* out_argmax_toks, std::vector<float>* out_argmax_vals,
                                   std::vector<NemoChonkTopKRow>* out_topk, bool use_mtp_head) {
        const DevLinear& head = (use_mtp_head && !all_rows && lm_head_mtp_i4.w_dev != nullptr) ? lm_head_mtp_i4 : lm_head;
        const int V_loc = head.N;
        const int v_off = vocab_off();
        if (out_mode == OutputMode::ArgmaxRows && out_argmax_toks != nullptr) {
            out_argmax_toks->resize((size_t)M_rows);
            if (out_argmax_vals) out_argmax_vals->resize((size_t)M_rows);
            for (int r = 0; r < M_rows; ++r) {
                (*out_argmax_toks)[(size_t)r] = argmax_tok_pinned[r] + v_off;
                if (out_argmax_vals) (*out_argmax_vals)[(size_t)r] = argmax_val_pinned[r];
            }
            return out_argmax_toks->empty() ? -1 : out_argmax_toks->back();
        }
        const int nrows = all_rows ? M_rows : 1;
        if (out_mode == OutputMode::TopK && out_topk != nullptr) {
            constexpr int K = NemoChonkTopKRow::kShardK;
            out_topk->resize((size_t)nrows);
            if (use_fast_minp_gather(V_loc, nrows)) {
                const float kMargin = minp_gather_margin();
                int over_rows[kMaxVerify];
                int n_over = 0;
                for (int r = 0; r < nrows; ++r) {
                    auto& dst = (*out_topk)[(size_t)r];
                    const int cnt = minp_cnt_pinned[r];
                    if (cnt > 0 && cnt <= K) {
                        const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                        const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                        dst.count = cnt;
                        for (int i = 0; i < cnt; ++i) {
                            dst.val[i] = vp[i];
                            dst.idx[i] = ip[i] + v_off;
                        }
                        nc_sort_topk_row(dst);
                        dst.tail_bound = argmax_val_pinned[r] - kMargin;
                    } else {
                        over_rows[n_over++] = r;
                    }
                }
                if (n_over > 0) {
                    run_topk64_overflow_rows(V_loc, v_off, over_rows, n_over, *out_topk);
                }
            } else {
                for (int r = 0; r < nrows; ++r) {
                    auto& dst = (*out_topk)[(size_t)r];
                    const float* vp = topk_val_pinned + (size_t)r * (size_t)K;
                    const int* ip = topk_idx_pinned + (size_t)r * (size_t)K;
                    dst.count = K;
                    for (int i = 0; i < K; ++i) {
                        dst.val[i] = vp[i];
                        dst.idx[i] = ip[i] + v_off;
                    }
                    dst.tail_bound = vp[K - 1];
                }
            }
            return out_topk->empty() ? -1 : out_topk->back().idx[0];
        }
        last_argmax_v = argmax_val_pinned[0];
        return argmax_tok_pinned[0] + v_off;
    }

    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      std::vector<float>* logits, bool all_logits, bool skip_logits,
                      const std::function<bool()>* abort_fn,
                      OutputMode out_mode = OutputMode::Normal,
                      std::vector<int>* out_argmax_toks = nullptr,
                      std::vector<float>* out_argmax_vals = nullptr,
                      std::vector<NemoChonkTopKRow>* out_topk = nullptr,
                      const std::vector<NemoChonkSlotRow>* slot_rows = nullptr) {
        if (dflash) NcDFlashReplay<L0Runtime>::require_healthy(*rt);
        const int M = (int)tokens.size();
        if (M <= 0) throw std::runtime_error("NemoChonk: empty token batch");
        if (all_logits && !skip_logits && M > kMaxVerify)
            throw std::runtime_error("NemoChonk: too many rows for the verification head");
        if (!slot_rows && all_logits && opt.rollback && M > gdp_slots() - 1)
            throw std::runtime_error("NemoChonk: verify batch exceeds the reserved rollback window");
        if (start_pos < 0 || start_pos + M > opt.max_seq_len) {
            throw std::runtime_error("NemoChonk: sequence length " + std::to_string(start_pos + M) +
                                     " exceeds max_seq_len " + std::to_string(opt.max_seq_len));
        }

        // Commit any previous full-accept verify slot in O(1) before running next step!
        // slot_rows: every row is the next token of its own sequence (start_pos is only the largest position).
        if (!slot_rows) kv_need(active_seq, start_pos + M);
        if (!slot_rows) commit_pending_verify_if_needed();

        // Preserve the short MTP path. Only an all-row call can be a longer verification pass.
        const bool do_verify_snap = !slot_rows && opt.rollback && M > 1 && start_pos > 0 &&
                                    (M <= GdpWeights::kVerifySnapCap || all_logits);
        const bool extended_snap = do_verify_snap && gdp_slots() > GdpWeights::kStateRingSlots;
        SlotStepScope verify_scope(slot_step, extended_snap);
        if (do_verify_snap) {
            snapshot_verify_state();
            verify_len = M;
        } else if (!slot_rows) {
            verify_len = 0;
        }
        // Even a first prompt of just 5..16 tokens needs the grouped
        // prefill buffers. Otherwise it may exceed a decode wave's pair cap.
        ensure_scratch(dflash && !all_logits && M > kNemoChonkRowChunk ? std::max(M, kMaxVerify + 1) : M);

        const int D = cfg.dim;
        const size_t stream_bytes = (size_t)M * 3 * (size_t)D * sizeof(uint16_t);

        const auto ts_t0 = std::chrono::steady_clock::now();
        const bool ts_prefill = env_flag_on("XE_NC_TS_PREFILL");
        const bool do_ts = rt->ts_enabled_ && (ts_prefill ? (M <= kTpArMaxRows) : ((M <= 16) && (start_pos > 0)));
        if (do_ts) rt->ts_begin();
        // XE_NC_STEP_PROF=1: one line per decode step with its wall time, RAM experts, transfer wait and host phases
        static const bool step_prof = env_flag_on("XE_NC_STEP_PROF");
        const bool do_step = step_prof && M <= 16 && start_pos > 0;
        const uint64_t sp_ram0 = tier_hits_host_total(), sp_vram0 = tier_hits_vram_total();
        const double sp_bcs0 = tier_bcs_sync_ms_total();
        const uint64_t sp_back0 = tier_demotes_total();
        if (do_step) HostProfile::local().reset();

        // Recorded L0 Command-List Replay for 100%-resident decode/verify (M = 1..16) and shared slot steps (C=2..16):
        // Collapses ~600 eager Level-Zero launches/step into ONE zeCommandQueueExecuteCommandLists call (-2.0..2.5 ms/step)!
        const bool is_prefill_chunk = !slot_rows && mtp.loaded && (M > 1) && (start_pos == 0 || mtp.synced_pos == start_pos - 1);
        const bool can_replay_slots = slot_rows && slot_kernels_step && (opt.slots >= 2) &&
                                      (out_mode == OutputMode::TopK) && all_logits &&
                                      !env_flag_on("XE_NC_NO_SLOT_REPLAY");
        const bool can_replay_tree = !active_tree ||
                                     (fast_verify && k_tree_mask_dev != nullptr && k_tree_dense_dev != nullptr &&
                                      tree_masks_dev != nullptr && tree_masks != nullptr &&
                                      !(start_pos < cfg.dsa_topk && start_pos + M > cfg.dsa_topk));
        const bool can_replay = nc_env_default_on("XE_NC_GRAPH_REPLAY") && !do_ts && can_replay_tree &&
                                ((!slot_rows && opt.slots <= 1) || can_replay_slots) &&
                                bb == 0 && be == cfg.num_blocks() &&
                                M >= 1 && M <= kMaxVerify && (can_replay_slots || start_pos > 0) &&
                                !any_tier_active() && !(xefitq && !xf_moe_slabs_.empty() && !xf_moe_all_resident()) &&
                                logits == nullptr && !skip_logits && !is_prefill_chunk &&
                                (tp_size() == 1 || (opt.ep_peer != nullptr && opt.ep_peer->p2p)) &&
                                (opt.tp_size > 1 || opt.ep_size == 1 || opt.ep_rank == 0) &&
                                dev_pos_buf != nullptr && pos_pinned_host != nullptr && emb_pinned_host != nullptr &&
                                argmax_tok_pinned != nullptr && argmax_val_pinned != nullptr &&
                                (!can_replay_slots || (slot_rows_dev != nullptr && slot_rows_pinned != nullptr)) &&
                                (out_mode != OutputMode::TopK ||
                                 (topk_val_pinned != nullptr && topk_idx_pinned != nullptr && minp_cnt_pinned != nullptr));

        // forward_slots has validated contiguous ranges and disjoint slot IDs.
        // Only a two-writer speculative step needs the two rollback rings.
        const SeqState* pair_a = nullptr;
        const SeqState* pair_b = nullptr;
        int pair_split = 0;
        if (slot_rows && !slot_kernels_step && M >= 3 && M <= 4 && opt.rollback &&
            !env_flag_on("XE_NC_SLOTS_PER_ROW") && slot_rows->front().slot != slot_rows->back().slot) {
            pair_a = &seqs[(size_t)slot_rows->front().slot];
            pair_b = &seqs[(size_t)slot_rows->back().slot];
            const int na = std::max(1, pair_a->verify_len), nb = std::max(1, pair_b->verify_len);
            if (na + nb == M && na <= 2 && nb <= 2) pair_split = na;
        }
        static_assert(GdpWeights::kStateRingSlots == 5);
        const bool pair_gdp = pair_split && k_gdp_conv_pair && k_gdp_recur_pair &&
                              !env_flag_on("XE_NC_NO_PAIR_GDP");
        auto update_slot_seq_states = [&](bool skip_d2d) {
            for (int r = 0; slot_rows && r < M; ++r) {
                SeqState& q = seqs[(size_t)(*slot_rows)[(size_t)r].slot];
                const int p = (*slot_rows)[(size_t)r].pos;
                q.cur_pos = p + 1;
                if (!mtp.loaded) continue;
                if (skip_d2d) {
                    // Only <= 2 writers ever run mtp_propose_slots; clear gap so a later solo turn never uses stale h.
                    q.recent_h_start = p + 1;
                    q.recent_h_count = 0;
                    continue;
                }
                const auto plan = nc_mtp_append(q.recent_h_start, q.recent_h_count, p, q.synced_pos,
                                                q.verify_pending_commit ? q.bak_pos : -1, MtpRuntime::kRecentHCap);
                auto* h = static_cast<uint8_t*>(q.mtp_p[3]);
                const size_t row_bytes = (size_t)D * 2;
                if (plan.copy) {
                    rt->d2d(h, h + (q.recent_h_count - plan.copy) * row_bytes, plan.copy * row_bytes);
                }
                rt->d2d(h + plan.row * row_bytes, static_cast<const uint8_t*>(s_x) + r * row_bytes, row_bytes);
                q.recent_h_start = plan.start;
                q.recent_h_count = plan.row + 1;
            }
        };

        ze_command_list_handle_t recording_cl = nullptr;
        uint64_t replay_key = 0;
        struct RecordGuard {
            void** active_pos = nullptr;
            bool armed = false;
            xe2::core::RecordedListGuard<L0Runtime> list;
            void arm(L0Runtime& rt, void** pos, ze_command_list_handle_t cl) noexcept {
                active_pos = pos;
                list.arm(rt, cl);
                armed = true;
            }
            void disarm() noexcept {
                list.disarm();
                armed = false;
            }
            ~RecordGuard() {
                if (armed && active_pos) *active_pos = nullptr;
            }
        } rec_guard;

        const bool use_dev_ring_slot = !can_replay_slots && (k_gdp_conv_ring_dev != nullptr && k_gdp_recur_ring_dev != nullptr) &&
                                       (M < 16 || do_verify_snap || active_tree != nullptr);
        if (can_replay) {
            stage_embed_tokens_pinned(tokens, slot_rows ? -1 : start_pos);
            const int seq_len = slot_kernels_step ? slot_rows_max_seq : (start_pos + M);
            pos_pinned_host[0] = start_pos;
            pos_pinned_host[1] = seq_len;
            pos_pinned_host[4] = gdp_cur_slot;
            const bool is_sparse = (seq_len > cfg.dsa_topk);
            const bool use_radix = !can_replay_slots && is_sparse && (seq_len >= 24576) && (s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
            const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
            const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg.dsa_topk : seq_len) + kSplitKChunk - 1) / kSplitKChunk);
            uint64_t mode_k = 0;
            if (out_mode == OutputMode::ArgmaxRows) mode_k = (out_argmax_vals != nullptr) ? 2ULL : 1ULL;
            else if (out_mode == OutputMode::TopK)  mode_k = all_logits ? 4ULL : 3ULL;
            replay_key = nc_forward_replay_key(M, use_dev_ring_slot ? 0 : gdp_cur_slot, do_verify_snap, is_sparse, use_radix,
                                               can_replay_slots, mode_k, n_splits, score_bkt, active_tree != nullptr);

            auto it = fwd_replay_cache.find(replay_key);
            if (it != fwd_replay_cache.end()) {
                if (imm_dirty) { rt->sync(); imm_dirty = false; }
                rt->execute_recorded(it->second);
                if (can_replay_slots) {
                    update_slot_seq_states(M > 2);
                    if (mtp.loaded && M <= 2) rt->sync();
                } else {
                    cur_pos = start_pos + M;
                    if (mtp.loaded) {
                        const int keep = std::min(M, MtpRuntime::kRecentHCap);
                        mtp.recent_h_start = start_pos + (M - keep);
                        mtp.recent_h_count = keep;
                    }
                }
                return read_lm_head_decode_pinned(M, all_logits, out_mode, out_argmax_toks, out_argmax_vals, out_topk, false);
            }
            if (fwd_replay_cache.size() >= 128) {
                rt->sync_queue();
                for (auto& kv : fwd_replay_cache) rt->destroy_recorded(kv.second);
                fwd_replay_cache.clear();
            }
            recording_cl = rt->begin_record();
            rec_guard.arm(*rt, &active_pos_dev, recording_cl);
            active_pos_dev = dev_pos_buf;
            if (slot_kernels_step) {
                rt->h2d(slot_rows_dev, slot_rows_pinned, 3ULL * kMaxVerify * sizeof(int32_t));
            } else {
                rt->h2d(dev_pos_buf, pos_pinned_host, (use_dev_ring_slot ? 5ULL : 2ULL) * sizeof(int32_t));
            }
            if (active_tree && tree_masks_dev && tree_masks) {
                rt->h2d(tree_masks_dev, tree_masks, (size_t)(NcDFlashTree::capacity + 1) * sizeof(uint32_t));
            }
        } else {
            if (slot_dsa_step) {
                rt->h2d(slot_rows_dev, slot_rows_pinned, 3ULL * kMaxVerify * sizeof(int32_t));
            }
            if (active_tree && tree_masks_dev && tree_masks) {
                rt->h2d(tree_masks_dev, tree_masks, (size_t)(NcDFlashTree::capacity + 1) * sizeof(uint32_t));
            }
            imm_dirty = true;
        }

        // Stage input: first stage embeds tokens -> 3 wide residual streams; later stages receive streams
        if (bb == 0) {
            embed_tokens_to_dev(tokens, s_emb, start_pos);
            const uint32_t tot = (uint32_t)(M * D);
            rt->launch(k_wide_init, (tot + 255) / 256, 1, 1, 256, 1, 1, s_emb, s_streams, M, D);
        } else {
            if (!io) throw std::runtime_error("NemoChonk: non-first stage requires NemoChonkStageState");
            if (io->via_p2p && link_inbox_dev && in_link_ready) {
                rt->ccs_wait(in_link_ready);
                rt->d2d(s_streams, link_inbox_dev, stream_bytes);
            } else if (io->streams_pinned != nullptr) {
                rt->h2d(s_streams, io->streams_pinned, stream_bytes);
            } else {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(s_streams, io->streams.data(), stream_bytes);
                rt->sync();
            }
        }

        // All DFlash2 tree blocks use the same top-k cutoff. No indexer
        // writes s_idx_topk until a physical row crosses that cutoff.
        if (fast_verify && active_tree && start_pos + M <= cfg.dsa_topk) {
            if (active_pos_dev && k_tree_dense_dev) {
                const int n_splits = std::max(1, (start_pos + M + kSplitKChunk - 1) / kSplitKChunk);
                const int tree_stride = std::min(cfg.dsa_topk, n_splits * kSplitKChunk);
                rt->launch(k_tree_dense_dev, (uint32_t)((tree_stride + 127) / 128), (uint32_t)M, 1, 128, 1, 1,
                           s_idx_topk, verify_masks(), active_pos_dev, tree_stride);
            } else {
                const int stride = start_pos + M;
                rt->launch(k_tree_dense, (uint32_t)((stride + 127) / 128), (uint32_t)M, 1, 128, 1, 1,
                           s_idx_topk, verify_masks(), start_pos, stride);
            }
        }

        // Execute all blocks [bb, be) with fused block-boundary wide_write + next wide_read(2)_rmsnorm
        // AND fused TP2 P2P AllReduce + Wide Residual (-72 launches/tok on decode/verify, 100% bit-exact ndiff=0)!
        bool next_inputs_ready = false;
        const bool use_wy_gdp = (M >= 32) && !do_verify_snap && (s_wy_w != nullptr) && !env_flag_on("XE_NC_SCALAR_GDP");
        const bool fuse_tp2_wide = (tp_size() > 1 && opt.ep_peer != nullptr && (opt.ep_peer->p2p || tp2_relay_fused()) &&
                                    M <= kDsv41EpSmallMaxRows && (D % 8 == 0) && be == cfg.num_blocks());
        const int tp_slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                rt->sync();
                return -1;
            }
            auto& b = blocks[bi];
            const auto& sp = b.spec;

            // 1. Read mixer input (+ shortcut MoE input in ONE fused kernel when ShortcutMoe!)
            if (!next_inputs_ready) {
                if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
                    rt->launch(k_wide_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, b.attn_read_logit, b.attn_norm_w, s_x,
                               b.moe.sc_read_logit, b.moe.sc_pre_norm_w, s_sc_x, D, cfg.norm_eps);
                } else {
                    rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, b.attn_read_logit, b.attn_norm_w, s_x, D, cfg.norm_eps);
                }
            }
            // Both the fused and standalone reads leave the previous block's
            // normalized readout in s_x. Capture it before this mixer runs.
            if (dflash) dflash->capture(sp.block_idx - 1, s_x, 0, M);
            next_inputs_ready = false;

            // 1b. Pre-Mixer Router (+ down_proj for CPU-Cold!) Hoist (3-tier decode/verify): s_sc_x is ALREADY ready before the GDP/DSA mixer!
            //     Launch router + top-k (+ down_proj when CPU-Cold is ON) + async D2H + event BEFORE the mixer so NVMe io_uring,
            //     BCS, AND AVX2 CPU-Cold ALL run 100% in parallel with the entire GDP/DSA mixer + shared + Wave-0 VRAM MoE!
            const bool pre_route_moe = (sp.ffn == NemoChonkFfnKind::ShortcutMoe && !b.moe.resident &&
                                        (M <= 4 || x3_verify_batch(M)) &&
                                        any_tier_use_bcs() && moe_ids_pinned != nullptr &&
                                        M * cfg.num_experts_per_tok <= moe_pinned_cap);
            const bool pre_down_moe = pre_route_moe && cpu_cold_enabled && cpu_cold_pool != nullptr &&
                                      moe_u_pinned != nullptr && moe_y_cpu_pinned[0] != nullptr;
            if (pre_route_moe) {
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                run_linear(b.moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, b.moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                rt->d2h(moe_ids_pinned, s_moe_ids, (size_t)(M * TK) * sizeof(int32_t));
                if (pre_down_moe) {
                    const int L = cfg.expert_latent_dim;
                    run_linear(b.moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");
                    rt->d2h(moe_u_pinned, s_moe_u, (size_t)M * (size_t)L * sizeof(uint16_t));
                }
                rt->ccs_barrier_signal(rt->copy_event(2));
            }

            const bool i8_ar_on = nc_tp_i8_collectives(std::getenv("XE_NC_TP_I8_AR"), opt.tp_collective_i8);
            const bool overlap_bcs_ar = (sp.ffn == NemoChonkFfnKind::ShortcutMoe) && !fuse_tp2_wide && i8_ar_on &&
                                        tp_size() > 1 && opt.ep_peer != nullptr && opt.ep_peer->p2p &&
                                        b.moe.resident && b.moe.local_E <= 512 && rt->has_copy_engine() &&
                                        tp_pack_local_dev != nullptr && M > kDsv41EpSmallMaxRows && M <= kTpArMaxRows &&
                                        (D % 16 == 0) && (cfg.expert_latent_dim % 4 == 0) &&
                                        !env_flag_on("XE_NO_NC_TP_OVERLAP") &&
                                        !env_flag_on("XE_NC_NO_BCS_AR") && !env_flag_on("XE_NC_CPU_GROUP");

            // 2. Mixer (GDP or DSA)
            if (sp.is_gdp) {
                auto& g = b.gdp;
                const int QKV = local_gdp_qkv();
                const int GO = local_gdp_out();
                const int Hv = local_gdp_hv();
                const int db_stride = Hv * 4;
                const int qkvg_stride = QKV + GO + db_stride;

                run_linear(g.wqkv_gate, s_x, s_gdp_qkvg, M, D, qkvg_stride, 0, false, sp.block_idx, "gdp_wqkvgdb");

                void* live_c = gdp_live_c(g);
                void* live_s = gdp_live_s(g);
                if (pair_gdp) {
                    rt->launch(k_gdp_conv_pair, (uint32_t)((QKV + 255) / 256), 2, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, pair_a->blk[bi][1], pair_b->blk[bi][1], s_gdp_conv,
                               M, pair_split, pair_a->gdp_cur_slot, pair_b->gdp_cur_slot, QKV, qkvg_stride);
                    rt->launch(k_gdp_recur_pair, (uint32_t)(Hv * 8), 2, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias, pair_a->blk[bi][0], pair_b->blk[bi][0],
                               s_gdp_o, M, pair_split, pair_a->gdp_cur_slot, pair_b->gdp_cur_slot, Hv, qkvg_stride,
                               QKV + GO, cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                } else if (slot_rows && slot_kernels_step) {
                    rt->launch(k_gdp_conv_silu_slots, (uint32_t)((QKV + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, slot_tab((int)bi, 1), s_gdp_conv,
                               slot_rows_part(0), slot_rows_part(2), QKV, qkvg_stride, 1);
                    rt->launch(k_gdp_recur_h3_slots, (uint32_t)(Hv * 8), (uint32_t)M, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias, slot_tab((int)bi, 0), s_gdp_o,
                               slot_rows_part(0), slot_rows_part(2), Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                }
                const size_t s_b = (size_t)Hv * 64 * 128 * sizeof(float), c_b = 3ULL * (size_t)QKV * 2;
                auto gdp_span = [&](int r, int nr, void* q_s, void* q_c, void* dst_s, void* dst_c, int snap) {
                    void* in_r = static_cast<uint8_t*>(s_gdp_qkvg) + (size_t)r * (size_t)qkvg_stride * 2;
                    void* conv_r = static_cast<uint8_t*>(s_gdp_conv) + (size_t)r * (size_t)QKV * 2;
                    void* o_r = static_cast<uint8_t*>(s_gdp_o) + (size_t)r * (size_t)GO * 2;
                    rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               in_r, g.qkv_conv_w, q_c, dst_c, conv_r, nr, QKV, qkvg_stride, 1, snap ? 0 : 1, snap);
                    rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               conv_r, in_r, g.a_log, g.dt_bias, q_s, dst_s, o_r, nr, Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound, snap ? 0 : 1, snap);
                };
                for (int r = 0, nr = 1; slot_rows && !slot_kernels_step && !pair_gdp && r < M; r += nr) {
                    const SeqState& q = seqs[(size_t)(*slot_rows)[(size_t)r].slot];
                    nr = std::max(1, q.verify_len);  // the pending token and its drafts
                    const int snap = nr > 1 ? ((q.gdp_cur_slot + 1) % GdpWeights::kStateRingSlots) + 1 : 0;
                    void* q_s = static_cast<uint8_t*>(q.blk[bi][0]) + (size_t)q.gdp_cur_slot * s_b;
                    void* q_c = static_cast<uint8_t*>(q.blk[bi][1]) + (size_t)q.gdp_cur_slot * c_b;
                    gdp_span(r, nr, q_s, q_c, snap ? q.blk[bi][0] : q_s, snap ? q.blk[bi][1] : q_c, snap);
                }
                const int snap_code = do_verify_snap ? (((gdp_cur_slot + 1) % GdpWeights::kStateRingSlots) + 1) : 0;
                const bool run_ring_dev = (active_pos_dev != nullptr && use_dev_ring_slot && !slot_rows && start_pos > 0 && !use_wy_gdp);
                if (run_ring_dev) {
                    const int cap = gdp_slots();
                    const int snap_flag = do_verify_snap ? 1 : 0;
                    void* anc_ptr = active_tree ? verify_masks() : nullptr;
                    rt->launch(k_gdp_conv_ring_dev, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, g.conv_ring, s_gdp_conv,
                               M, QKV, qkvg_stride, cap, snap_flag, active_pos_dev, anc_ptr);
                    rt->launch(k_gdp_recur_ring_dev, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias, g.s_state, s_gdp_o,
                               M, Hv, qkvg_stride, QKV + GO, cfg.gdp_has_decay_lower_bound ? 1 : 0,
                               cfg.gdp_decay_lower_bound, cap, snap_flag, active_pos_dev, anc_ptr);
                } else if (k_tree_conv && (active_tree || (extended_snap && (!k_tree_mask || fast_verify)))) {
                    // A chain is the special case where every row extends the previous one.
                    const int cap = gdp_slots(), first = (gdp_cur_slot + 1) % cap;
                    rt->launch(k_tree_conv, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, g.conv_ring, s_gdp_conv,
                               M, QKV, qkvg_stride, first, cap, verify_masks());
                    rt->launch(k_tree_recur, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias, live_s, g.s_state, s_gdp_o,
                               M, Hv, qkvg_stride, QKV + GO, cfg.gdp_has_decay_lower_bound ? 1 : 0,
                               cfg.gdp_decay_lower_bound, first, cap, verify_masks());
                } else if (active_tree) {
                    // The pending row starts from the committed state. Each other
                    // row reads its parent, with a separate destination per node.
                    auto* states = static_cast<uint8_t*>(g.s_state);
                    auto* rings = static_cast<uint8_t*>(g.conv_ring);
                    const int cap = gdp_slots();
                    for (int first = 0; first < M;) {
                        const int live = (gdp_cur_slot + (first == 0 ? 0 : active_tree->parents[first - 1] + 2)) % cap;
                        const int dst = (gdp_cur_slot + first + 1) % cap;
                        int n = 1;
                        while (first + n < M && n < kNcGdpKernelSlots && dst + n < cap &&
                               active_tree->parents[first + n - 1] == first + n - 2) ++n;
                        gdp_span(first, n, states + live * s_b, rings + live * c_b,
                                 states + dst * s_b, rings + dst * c_b, 1);
                        first += n;
                    }
                } else if (extended_snap) {
                    auto* states = static_cast<uint8_t*>(g.s_state);
                    auto* rings = static_cast<uint8_t*>(g.conv_ring);
                    nc_verify_slices(gdp_slots(), gdp_cur_slot, M, [&](int first, int n, int live, int dst) {
                        // A one-row tail still writes a snapshot. Committing it in place would destroy its predecessor.
                        gdp_span(first, n, states + live * s_b, rings + live * c_b, states + dst * s_b, rings + dst * c_b, 1);
                    });
                } else if (slot_rows) {
                } else if (M >= 16 && !do_verify_snap) {
                    rt->launch(k_gdp_conv_silu_prefill, (uint32_t)((((QKV + 7) / 8) + 127) / 128), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, s_gdp_conv, M, QKV, qkvg_stride, (start_pos > 0) ? 1 : 0);
                    rt->launch(k_gdp_conv_commit_ring, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, live_c, M, QKV, qkvg_stride);
                } else {
                    rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, g.conv_ring, s_gdp_conv,
                               M, QKV, qkvg_stride, (start_pos > 0) ? 1 : 0, do_verify_snap ? 0 : 1, snap_code);
                }

                if (slot_rows || extended_snap || active_tree || run_ring_dev) {
                } else if (use_wy_gdp) {
                    const int wy_step = env_flag_on("XE_NC_NO_WY_L2_SLICE") ? M : 512;
                    for (int w0 = 0; w0 < M; w0 += wy_step) {
                        const int wm = std::min(wy_step, M - w0);
                        const int n_chunks = (wm + 15) / 16;
                        void* conv_p = static_cast<uint8_t*>(s_gdp_conv) + (size_t)w0 * (size_t)QKV * 2ULL;
                        void* qkvg_p = static_cast<uint8_t*>(s_gdp_qkvg) + (size_t)w0 * (size_t)qkvg_stride * 2ULL;
                        void* out_p  = static_cast<uint8_t*>(s_gdp_o)    + (size_t)w0 * (size_t)GO * 2ULL;
                        rt->launch(k_gdp_wy_prep_c16, (uint32_t)n_chunks, (uint32_t)Hv, 1, 96, 1, 1,
                                   conv_p, qkvg_p, g.a_log, g.dt_bias,
                                   s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                                   wm, Hv, n_chunks, qkvg_stride, QKV + GO,
                                   cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                        rt->launch(k_gdp_wy_recur_c16, 4, (uint32_t)Hv, 1, 128, 1, 1,
                                   s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                                   live_s, out_p, wm, Hv, n_chunks);
                    }
                } else {
                    rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               live_s, g.s_state, s_gdp_o, M, Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound,
                               do_verify_snap ? 0 : 1, snap_code);
                }

                rt->launch(k_gdp_gated_rmsnorm, (uint32_t)(M * Hv), 1, 1, 64, 1, 1,
                           s_gdp_o, s_gdp_qkvg, g.o_norm_w, s_gdp_o, Hv, qkvg_stride, QKV, cfg.norm_eps);

                run_linear(g.wo, s_gdp_o, s_mixer_out, M, GO, D, 0, false, sp.block_idx, "gdp_wo");
                if (tp_size() > 1 && !fuse_tp2_wide && !overlap_bcs_ar) {
                    tp2_allreduce_bf16(M, D, s_mixer_out);
                }
            } else if (slot_rows) {
                const int H256 = local_dsa_heads() * cfg.head_dim;
                run_linear(b.dsa.wqkv, s_x, s_dsa_qkv, M, D, H256 + 512, 0, false, sp.block_idx, "dsa_wqkv");
                const bool dsa_slots = slot_dsa_step && (b.dsa.has_indexer || slot_rows_max_seq <= cfg.dsa_topk);
                if (dsa_slots) run_dsa_slots(b.dsa, (int)bi, M, cfg.dsa_topk, M == 4 && pair_split == 2);
                for (int r = 0, nr = 1; !dsa_slots && r < M; r += nr) {
                    const auto& sr = (*slot_rows)[(size_t)r];
                    const auto& qb = seqs[(size_t)sr.slot].blk[bi];
                    nr = std::max(1, seqs[(size_t)sr.slot].verify_len);
                    const DsaRow dr{r, qb[2], qb[3], qb[4]};
                    run_dsa(b.dsa, static_cast<uint8_t*>(s_x) + (size_t)r * (size_t)D * 2, nullptr, nr, sr.pos,
                            cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, false, &dr);
                }
                run_linear(b.dsa.wo, s_dsa_attn, s_mixer_out, M, H256, D, 0, false, sp.block_idx, "dsa_wo");
                // Same reduction as run_dsa's own (serial) path: fused into the block end when P2P allows it.
                if (tp_size() > 1 && !fuse_tp2_wide && !overlap_bcs_ar) {
                    tp2_allreduce_bf16(M, D, s_mixer_out);
                }
            } else {
                run_dsa(b.dsa, s_x, s_mixer_out, M, start_pos, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, fuse_tp2_wide || overlap_bcs_ar);
            }

            // Helper to fuse end-of-block (optional TP2 AR +) wide_write with next block's wide_read(2)_rmsnorm or final readout!
            auto emit_block_end_write = [&](void* upd, void* ext, void* w_logit, void* ret_logit, int has_ext) {
                if (bi + 1 < blocks.size()) {
                    auto& nb = blocks[bi + 1];
                    if (nb.spec.ffn == NemoChonkFfnKind::ShortcutMoe) {
                        if (fuse_tp2_wide) {
                            tp2_fused(tp_rank(), (size_t)M * (size_t)D * 2, [&](int rk_mode) {
                                rt->launch(k_tp2_ar_wide_write_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                           s_streams, upd, ext, w_logit, ret_logit,
                                           nb.attn_read_logit, nb.attn_norm_w, s_x,
                                           nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                           rk_mode, D, tp_slot_bf16_stride,
                                           cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                            });
                        } else {
                            rt->launch(k_wide_write_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                       D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        }
                    } else {
                        if (fuse_tp2_wide) {
                            tp2_fused(tp_rank(), (size_t)M * (size_t)D * 2, [&](int rk_mode) {
                                rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                           s_streams, upd, ext, w_logit, ret_logit,
                                           nb.attn_read_logit, nb.attn_norm_w, s_x,
                                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                           rk_mode, D, tp_slot_bf16_stride,
                                           cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                            });
                        } else {
                            rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        }
                    }
                    next_inputs_ready = true;
                } else if (be == cfg.num_blocks()) {
                    if (fuse_tp2_wide) {
                        tp2_fused(tp_rank(), (size_t)M * (size_t)D * 2, [&](int rk_mode) {
                            rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, upd, ext, w_logit, ret_logit,
                                       final_read_logit, final_norm_w, s_x,
                                       tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                       rk_mode, D, tp_slot_bf16_stride,
                                       cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                        });
                    } else {
                        rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, upd, ext, w_logit, ret_logit,
                                   final_read_logit, final_norm_w, s_x,
                                   D, cfg.wide_residual_max_forget, cfg.norm_eps, has_ext);
                    }
                    next_inputs_ready = true;
                } else {
                    const uint32_t tot = (uint32_t)(M * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, upd, ext, w_logit, ret_logit,
                               M, D, cfg.wide_residual_max_forget, has_ext);
                }
            };

            // 3. FFN (None, Dense, or ShortcutMoe) + Fused (TP2 AR +) Wide Residual Write/Read
            if (sp.ffn == NemoChonkFfnKind::None) {
                emit_block_end_write(s_mixer_out, s_mixer_out, b.attn_write_logit, b.attn_ret_logit, 0);
            } else if (sp.ffn == NemoChonkFfnKind::Dense) {
                if (fuse_tp2_wide) {
                    tp2_fused(tp_rank(), (size_t)M * (size_t)D * 2, [&](int rk_mode) {
                        rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, s_mixer_out, s_mixer_out,
                                   b.attn_write_logit, b.attn_ret_logit,
                                   b.dense_ffn.ffn_read_logit, b.dense_ffn.ffn_norm_w, s_x,
                                   tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   rk_mode, D, tp_slot_bf16_stride,
                                   cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                    });
                } else {
                    rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.dense_ffn.ffn_read_logit, b.dense_ffn.ffn_norm_w, s_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                }

                const int HD = local_hd();
                run_linear(b.dense_ffn.w1, s_x, s_dense_h, M, D, HD, 0, false, sp.block_idx, "dense_w1");
                const int64_t dtot = (int64_t)M * HD;
                rt->launch(k_clamped_relu2, (uint32_t)((((dtot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_dense_h, s_dense_h, dtot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(b.dense_ffn.w2, s_dense_h, s_ffn_out, M, HD, D, 0, false, sp.block_idx, "dense_w2");
                if (tp_size() > 1 && !fuse_tp2_wide) {
                    tp2_allreduce_bf16(M, D, s_ffn_out);
                }

                emit_block_end_write(s_ffn_out, s_ffn_out, b.dense_ffn.ffn_write_logit, b.dense_ffn.ffn_ret_logit, 0);
            } else if (overlap_bcs_ar) {
                // OVERLAPPED BCS P2P SHORTCUT-MoE PREFILL (100% bit-exact ndiff=0!):
                // Because ShortcutMoE routed_in (s_sc_x) does NOT depend on s_mixer_out, we hide BOTH
                // mixer TP2 P2P AllReduce behind routed MoE XMX AND EP2 latent P2P AllReduce behind shared expert XMX!
                Dsv41EpPeer* peer = opt.ep_peer;
                const int rk = tp_rank();
                const int other = 1 - rk;
                const int L = cfg.expert_latent_dim;
                const int I = cfg.expert_hidden_dim;
                const int I_sh = local_shared_i();
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                auto& moe = b.moe;

                // 3a. Kick off mixer s_mixer_out P2P transfer on hardware Copy Engine (BCS)
                const uint32_t ep1 = ++tp_epoch;
                const uint32_t sl1 = ep1 & 1u;
                void* peer_sl1 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl1 * tp_slot_bytes;
                void* my_sl1 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl1 * tp_slot_bytes;
                const size_t pack_d_b = core::tp_int8_row_f32_slice_bytes(M, D);
                ze_event_handle_t ev4 = rt->copy_event(4);
                ze_event_handle_t ev5 = rt->copy_event(5);
                rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1, s_mixer_out, s_mixer_out, tp_pack_local_dev, M, D, 0, 0);
                core::tp_bcs_handoff_copy(*rt, ev4, peer_sl1, tp_pack_local_dev, pack_d_b, ev5);

                // 3b. Run routed MoE on CCS (100% overlapped with mixer BCS P2P transfer!)
                run_linear(moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                run_linear(moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");
                if (xefitq) {
                    run_xefitq_moe(sp.block_idx, M);
                } else {
                    const int total_mk = M * TK;
                    const int max_tiles = std::min(total_mk, (total_mk + 127) / 128 + moe.local_E);
                    const bool use_i8_moe = (M >= 64) && (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                            env_flag_on("XE_NC_MOE_I8_XMX");
                    if (!x3) {
                        rt->launch(k_moe_group_prefill_plan, 1, 1, 1, 256, 1, 1,
                                   s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt,
                                   M, TK, E, moe.local_E);
                    }
                    if (x3) {
                        x3_run_resident_grouped(moe, M);
                    } else if (use_i8_moe) {
                        const int sc_stride = (int)moe_subset_pairs_cap;
                        void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                        void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                        rt->launch(k_moe_gather_i8_g32, (uint32_t)total_mk, 1, 1, 128, 1, 1,
                                   s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 1);
                        rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                                   s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h, s_h_sc,
                                   I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 1);
                        rt->launch(k_moe_w2_grouped_i8, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 128, 1, 1,
                                   s_moe_h, s_h_sc, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y,
                                   L, I, sc_stride, 1);
                    } else {
                        rt->launch(k_moe_gather_bf16_dyn, (uint32_t)total_mk, 1, 1, 256, 1, 1,
                                   s_moe_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, L);
                        rt->launch(k_moe_w1_grouped_dyn, (uint32_t)((I + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                                   s_moe_u_sorted, s_moe_tiles, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                                   I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2_grouped_dyn, (uint32_t)((L + 127) / 128), (uint32_t)max_tiles, 1, 256, 1, 1,
                                   s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                    }
                }
                rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_f32, s_moe_lat_bf16,
                           TK, L, cfg.norm_eps, eff_ep_rank(), eff_ep_size(), 0);

                // 3c. Complete mixer TP2 AR (BCS transfer already done!) + FUSED AR-unpack + wide_write_read_rmsnorm -> s_x
                static const bool skip_tp2_ar_bar = env_flag_on("XE_NC_SKIP_TP2_AR_BARRIERS");
                core::tp_ccs_finish_bcs_and_barrier(*rt, ev5, [&] { launch_tp_barrier_peer(rk); }, !skip_tp2_ar_bar);
                rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, my_sl1,
                           b.attn_write_logit, b.attn_ret_logit,
                           moe.ffn_read_logit, moe.ffn_norm_w, s_x,
                           M, D, cfg.wide_residual_max_forget, cfg.norm_eps);

                // 3d. Kick off EP2 latent P2P transfer on BCS & overlap with shared expert XMX on CCS!
                const uint32_t ep2 = ++tp_epoch;
                const uint32_t sl2 = ep2 & 1u;
                void* peer_sl2 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl2 * tp_slot_bytes;
                void* my_sl2 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl2 * tp_slot_bytes;
                const size_t pack_l_b = core::tp_int8_row_f32_slice_bytes(M, L);
                ze_event_handle_t ev6 = rt->copy_event(6);
                ze_event_handle_t ev7 = rt->copy_event(7);
                rt->launch(k_ep2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1, s_moe_lat_f32, tp_pack_local_dev, M, L);
                core::tp_bcs_handoff_copy(*rt, ev6, peer_sl2, tp_pack_local_dev, pack_l_b, ev7);

                run_linear(moe.shared_w1, s_x, s_shared_h, M, D, I_sh, 0, false, sp.block_idx, "moe_sh_w1");
                const int64_t sh_tot = (int64_t)M * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, M, I_sh, D, 0, false, sp.block_idx, "moe_sh_w2");

                core::tp_ccs_finish_bcs_and_barrier(*rt, ev7, [&] { launch_tp_barrier_peer(rk); }, !skip_tp2_ar_bar);
                rt->launch(k_ep2_ar_unpack_rmsnorm_i8, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_moe_lat_f32, my_sl2, moe.latent_norm_w, s_moe_lat_bf16, M, L, cfg.norm_eps);

                // 3e. 2-Half Pipelined up_proj + fused (add shared + INT8 pack) + BCS P2P + FUSED unpack + wide_write_read!
                // Overlaps Half-0 6 MiB BCS P2P behind Half-1 up_proj + eliminates 28 k_add_bf16 launches (-2.1 GiB BF16 traffic)!
                void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)moe.up_proj_col_off * 2;
                if (M <= kTpArMaxRows && (D % 16 == 0) && k_wide_write_ar_i8_read != nullptr &&
                    (bi + 1 < blocks.size() || be == cfg.num_blocks())) {
                    const uint32_t ep3 = ++tp_epoch;
                    const uint32_t sl3 = ep3 & 1u;
                    void* peer_sl3 = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)sl3 * tp_slot_bytes;
                    void* my_sl3 = static_cast<uint8_t*>(tp_recv_dev) + (size_t)sl3 * tp_slot_bytes;
                    const bool use_bcs_p2p = (tp_pack_local_dev != nullptr && rt->has_copy_engine() && !env_flag_on("XE_NC_NO_P2P_BCS_AR"));
                    if (use_bcs_p2p && M >= 512 && !env_flag_on("XE_NC_NO_HALF_PIPE")) {
                        const int M0 = (M / 2) & ~15;
                        const int M1 = M - M0;
                        const size_t h0_b = (size_t)M0 * (size_t)D;
                        auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
                        const size_t total_b = s_w_bf16_elems * 2ULL;
                        const size_t up_k128 = (size_t)(moe.up_proj.K >> 7);
                        const size_t up_w_i8_b = align256((size_t)moe.up_proj.N * (size_t)moe.up_proj.K);
                        const size_t up_w_sc_b = align256((size_t)moe.up_proj.N * up_k128 * sizeof(float));
                        const size_t up_a_max_m = (size_t)std::max(M0, M1);
                        const size_t up_a_i8_b = align256(up_a_max_m * (size_t)moe.up_proj.K);
                        const size_t up_a_sc_b = align256(up_k128 * up_a_max_m * sizeof(float));
                        const bool hoist_up_i8 = (moe.up_proj.is_fp8 && s_w_bf16 != nullptr &&
                                                  k_act_bf16_to_i8_g128 != nullptr && k_fp8_dequant_i8_g128_t != nullptr &&
                                                  k_i8_xmx_gemm_nt_g128 != nullptr &&
                                                  (moe.up_proj.K % 128 == 0) && (moe.up_proj.N % 16 == 0) &&
                                                  (L % 8 == 0) && (D % 8 == 0) &&
                                                  (up_w_i8_b + up_w_sc_b + up_a_i8_b + up_a_sc_b <= total_b) &&
                                                  !env_flag_on("XE_NC_NO_I8_DENSE_PRE") && !env_flag_on("XE_NC_NO_GEMM_NT"));
                        const bool hoist_up_deq = (!hoist_up_i8 && moe.up_proj.is_fp8 && s_w_bf16 != nullptr &&
                                                   s_w_bf16_elems >= (size_t)moe.up_proj.N * (size_t)moe.up_proj.K &&
                                                   (moe.up_proj.K % 32 == 0) && (moe.up_proj.N % 16 == 0) &&
                                                   (L % 8 == 0) && (D % 8 == 0) && !env_flag_on("XE_NC_NO_GEMM_NT"));
                        auto* up_base = static_cast<uint8_t*>(s_w_bf16);
                        void* up_wt_i8 = up_base;
                        void* up_wt_sc = up_base + up_w_i8_b;
                        void* up_a_i8 = up_base + up_w_i8_b + up_w_sc_b;
                        void* up_a_sc = up_base + up_w_i8_b + up_w_sc_b + up_a_i8_b;
                        if (hoist_up_i8) {
                            rt->launch(k_fp8_dequant_i8_g128_t, (uint32_t)((moe.up_proj.N + 63) / 64),
                                       (uint32_t)up_k128, 1, 64, 1, 1,
                                       moe.up_proj.w_dev, moe.up_proj.w_sc_dev, up_wt_i8, up_wt_sc,
                                       moe.up_proj.N, moe.up_proj.K);
                        } else if (hoist_up_deq) {
                            rt->launch(k_fp8_dequant_bf16_t, (uint32_t)((moe.up_proj.N + 63) / 64),
                                       (uint32_t)(moe.up_proj.K / 32), 1, 64, 1, 1,
                                       moe.up_proj.w_dev, moe.up_proj.w_sc_dev, s_w_bf16, moe.up_proj.N, moe.up_proj.K);
                        }
                        // Half 0: up_proj + fused add_pack -> kick off BCS P2P (no wait!)
                        if (hoist_up_i8) {
                            rt->launch(k_act_bf16_to_i8_g128, (uint32_t)M0, 1, 1, 256, 1, 1,
                                       lat_slice, up_a_i8, up_a_sc, M0, moe.up_proj.K, L);
                            rt->launch(k_i8_xmx_gemm_nt_g128, (uint32_t)((moe.up_proj.N + 127) / 128),
                                       (uint32_t)((M0 + 255) / 256), 1, 512, 1, 1,
                                       up_a_i8, up_a_sc, up_wt_i8, up_wt_sc, s_ffn_out,
                                       M0, moe.up_proj.N, moe.up_proj.K, D, 0);
                        } else if (hoist_up_deq) {
                            rt->launch(k_bf16_xmx_gemm_nt, (uint32_t)((moe.up_proj.N + 127) / 128),
                                       (uint32_t)((M0 + 255) / 256), 1, 512, 1, 1,
                                       lat_slice, s_w_bf16, s_ffn_out, M0, moe.up_proj.N, moe.up_proj.K, L, D, 0);
                        } else {
                            run_linear(moe.up_proj, lat_slice, s_ffn_out, M0, L, D, 0, false, sp.block_idx, "moe_up");
                        }
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M0, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, 0, 1);
                        core::tp_bcs_handoff_copy(*rt, ev4, peer_sl3, tp_pack_local_dev, h0_b, nullptr);
                        // Half 1: overlaps 100% with Half 0 BCS P2P, then copies Half-1 chars + ALL M scales in one DMA!
                        void* lat1 = static_cast<uint8_t*>(lat_slice) + (size_t)M0 * (size_t)L * 2ULL;
                        void* ffn1 = static_cast<uint8_t*>(s_ffn_out) + (size_t)M0 * (size_t)D * 2ULL;
                        if (hoist_up_i8) {
                            rt->launch(k_act_bf16_to_i8_g128, (uint32_t)M1, 1, 1, 256, 1, 1,
                                       lat1, up_a_i8, up_a_sc, M1, moe.up_proj.K, L);
                            rt->launch(k_i8_xmx_gemm_nt_g128, (uint32_t)((moe.up_proj.N + 127) / 128),
                                       (uint32_t)((M1 + 255) / 256), 1, 512, 1, 1,
                                       up_a_i8, up_a_sc, up_wt_i8, up_wt_sc, ffn1,
                                       M1, moe.up_proj.N, moe.up_proj.K, D, 0);
                        } else if (hoist_up_deq) {
                            rt->launch(k_bf16_xmx_gemm_nt, (uint32_t)((moe.up_proj.N + 127) / 128),
                                       (uint32_t)((M1 + 255) / 256), 1, 512, 1, 1,
                                       lat1, s_w_bf16, ffn1, M1, moe.up_proj.N, moe.up_proj.K, L, D, 0);
                        } else {
                            run_linear(moe.up_proj, lat1, ffn1, M1, L, D, 0, false, sp.block_idx, "moe_up");
                        }
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M1, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, M0, 1);
                        core::tp_bcs_handoff_copy(*rt, ev6,
                                                  static_cast<uint8_t*>(peer_sl3) + h0_b,
                                                  static_cast<uint8_t*>(tp_pack_local_dev) + h0_b,
                                                  pack_d_b - h0_b, ev5);
                        core::tp_ccs_finish_bcs_and_barrier(*rt, ev5, [&] { launch_tp_barrier_peer(rk); }, !skip_tp2_ar_bar);
                    } else if (use_bcs_p2p) {
                        run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, tp_pack_local_dev, M, D, 0, 1);
                        core::tp_bcs_handoff_copy(*rt, ev4, peer_sl3, tp_pack_local_dev, pack_d_b, ev5);
                        core::tp_ccs_finish_bcs_and_barrier(*rt, ev5, [&] { launch_tp_barrier_peer(rk); }, !skip_tp2_ar_bar);
                    } else {
                        run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                        rt->launch(k_tp2_ar_pack_i8_p2p, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_ffn_out, s_shared_out, peer_sl3, M, D, 0, 1);
                        launch_tp_barrier_peer(rk);
                        if (!skip_tp2_ar_bar) rt->barrier();
                    }
                    if (bi + 1 < blocks.size()) {
                        auto& nb = blocks[bi + 1];
                        if (nb.spec.ffn == NemoChonkFfnKind::ShortcutMoe) {
                            rt->launch(k_wide_write_ar_i8_read2, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       nb.moe.sc_read_logit, nb.moe.sc_pre_norm_w, s_sc_x,
                                       M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                        } else {
                            rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                                       s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                       nb.attn_read_logit, nb.attn_norm_w, s_x,
                                       M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                        }
                    } else {
                        rt->launch(k_wide_write_ar_i8_read, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, s_ffn_out, my_sl3, moe.ffn_write_logit, moe.ffn_ret_logit,
                                   final_read_logit, final_norm_w, s_x,
                                   M, D, cfg.wide_residual_max_forget, cfg.norm_eps);
                    }
                    next_inputs_ready = true;
                } else {
                    run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                    const int64_t tot = (int64_t)M * D;
                    rt->launch(k_add_bf16, (uint32_t)((((tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               s_ffn_out, s_shared_out, s_ffn_out, tot);
                    tp2_allreduce_bf16(M, D, s_ffn_out);
                    emit_block_end_write(s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit, 0);
                }
            } else if (fuse_tp2_wide && tp2_single_barrier_ok() && b.moe.resident && M <= kDsv41EpSmallMaxRows &&
                       (!x3 || x3_can_resident_small(M)) &&
                       k_tp2_ar_mix_moe_wide_read != nullptr && !env_flag_on("XE_NC_NO_SINGLE_BARRIER_MOE")) {
                // SINGLE-BARRIER COMBINED MIXER + SHORTCUT-MoE DECODE/VERIFY (100% bit-exact ndiff=0!):
                // Runs routed MoE (s_sc_x -> y_k) BEFORE any P2P barrier, then exchanges BOTH s_mixer_out [M, D]
                // and routed latent [M, L] in ONE SINGLE P2P BARRIER (-28 P2P round-trips & -28 launches/step)!
                auto& moe = b.moe;
                const int L = cfg.expert_latent_dim;
                const int I = cfg.expert_hidden_dim;
                const int I_sh = local_shared_i();
                const int E = cfg.num_experts;
                const int TK = cfg.num_experts_per_tok;
                const int rk = tp_rank();

                run_linear(moe.gate, s_sc_x, s_moe_logits, M, D, E, 0, true, sp.block_idx, "moe_router");
                rt->launch(k_router_topk, (uint32_t)M, 1, 1, 64, 1, 1,
                           s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                           E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                run_linear(moe.down_proj, s_sc_x, s_moe_u, M, D, L, 0, false, sp.block_idx, "moe_down");

                const bool use_small_grp = ((M >= 2 && M <= 4 && (M * TK <= 64)) ||
                                            (M >= 5 && M <= 16 && (M * TK <= 256) && k_moe_group_m16 != nullptr &&
                                             !env_flag_on("XE_NC_NO_M16_KERNELS"))) &&
                                           !env_flag_on("XE_NC_NO_SMALL_GROUP");
                if (xefitq) {
                    run_xefitq_moe(sp.block_idx, M);
                } else if (x3) {
                    x3_run_resident_small(moe, M, sp.block_idx);
                } else rt->ts_project(
                    M, sp.block_idx, "moe_routed_mxfp4",
                    [&]() -> size_t {
                        const size_t one_exp_b = (size_t)I * (size_t)(L / 2 + L / 32) + (size_t)L * (size_t)(I / 2 + I / 32);
                        return (size_t)(TK / std::max(1, eff_ep_size())) * one_exp_b;
                    },
                    [&]() {
                        if (use_small_grp) {
                            const uint32_t mk = (uint32_t)(M * TK);
                            const uint32_t max_t = (M > 4)
                                                       ? ((eff_ep_size() > 1) ? std::min<uint32_t>(mk, 64u) : std::min<uint32_t>(mk, 96u))
                                                       : ((eff_ep_size() > 1) ? std::min<uint32_t>(mk, 32u) : std::min<uint32_t>(mk, 36u));
                            ze_kernel_handle_t k_grp = (M > 4) ? k_moe_group_m16 : k_moe_group_small_m;
                            const uint32_t grp_lsz = (M > 4) ? 256u : 64u;
                            rt->launch(k_grp, 1, 1, 1, grp_lsz, 1, 1,
                                       s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
                            rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 15) / 16), max_t, 1, 128, 1, 1,
                                       s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                                       I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                            rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 7) / 8), max_t, 1, 64, 1, 1,
                                       s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                        } else {
                            rt->launch(k_moe_w1_relu2, (uint32_t)((I + 7) / 8), (uint32_t)(M * TK), 1, 64, 1, 1,
                                       s_moe_u, s_moe_ids, moe.slot_map_dev, moe.w1_u8, moe.w1_sc_u8, s_moe_h,
                                       TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                            rt->launch(k_moe_w2, (uint32_t)((L + 7) / 8), (uint32_t)(M * TK), 1, 64, 1, 1,
                                       s_moe_h, s_moe_ids, moe.slot_map_dev, moe.w2_u8, moe.w2_sc_u8, s_moe_y, L, I);
                        }
                    });

                // ONE SINGLE P2P BARRIER for BOTH s_mixer_out [M, D] AND s_moe_lat [M, L]!
                const int lat_boff = (int)((((size_t)M * (size_t)D * 2ULL) + 63ULL) & ~63ULL);
                tp2_fused(rk, (size_t)lat_boff + (size_t)M * (size_t)L * sizeof(float), [&](int rk_mode) {
                    rt->launch(k_tp2_ar_mix_moe_wide_read, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               moe.ffn_read_logit, moe.ffn_norm_w, s_x,
                               s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w, s_moe_lat_bf16,
                               tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                               rk_mode, M, D, L, TK, (int)tp_slot_bytes, lat_boff,
                               cfg.wide_residual_max_forget, cfg.norm_eps);
                });

                // Shared expert (from s_x) + up_proj (from s_moe_lat_bf16) -> 1 final fused P2P barrier!
                run_linear(moe.shared_w1, s_x, s_shared_h, M, D, I_sh, 0, false, sp.block_idx, "moe_sh_w1");
                const int64_t sh_tot = (int64_t)M * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, M, I_sh, D, 0, false, sp.block_idx, "moe_sh_w2");
                void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)moe.up_proj_col_off * 2;
                run_linear(moe.up_proj, lat_slice, s_ffn_out, M, L, D, 0, false, sp.block_idx, "moe_up");
                emit_block_end_write(s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit, 1);
            } else {
                if (fuse_tp2_wide) {
                    tp2_fused(tp_rank(), (size_t)M * (size_t)D * 2, [&](int rk_mode) {
                        rt->launch(k_tp2_ar_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                                   s_streams, s_mixer_out, s_mixer_out,
                                   b.attn_write_logit, b.attn_ret_logit,
                                   b.moe.ffn_read_logit, b.moe.ffn_norm_w, s_x,
                                   tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                                   rk_mode, D, tp_slot_bf16_stride,
                                   cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                    });
                } else {
                    rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out,
                               b.attn_write_logit, b.attn_ret_logit,
                               b.moe.ffn_read_logit, b.moe.ffn_norm_w, s_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                }

                // True Pre-Mixer NVMe + BCS + AVX2 CPU-Cold Overlap: router (+ down_proj) finished BEFORE the mixer started,
                // so wait on ev2 now and IMMEDIATELY fire O_DIRECT io_uring NVMe reads, RAM BCS H2D, AND AVX2 CPU-Cold
                // while CCS is STILL executing the entire GDP/DSA mixer + wide_write_read_rmsnorm + shared + Wave 0!
                ExpertTierPool& tier = tier_for_moe(b.moe);
                ExpertTierPool::DecodeWaveState pre_ws;
                int32_t pre_smap_w0[1024], pre_smap_w1[1024];
                bool have_pre_ws = false;
                bool pre_cpu_launched = false;
                uint16_t* pre_y_cpu_buf = nullptr;
                std::chrono::steady_clock::time_point pre_t_cpu0{};
                if (pre_route_moe && cfg.num_experts <= 1024) {
                    const int E = cfg.num_experts;
                    const int TK = cfg.num_experts_per_tok;
                    const int ep_rk = eff_ep_rank();
                    const int ep_sz = eff_ep_size();
                    rt->event_host_sync(rt->copy_event(2));
                    rt->event_host_reset(rt->copy_event(2));
                    std::vector<int> uexps;
                    uexps.reserve((size_t)std::min(E, M * TK));
                    std::vector<uint8_t> seen((size_t)E, 0);
                    for (int i = 0; i < M * TK; ++i) {
                        const int32_t e = moe_ids_pinned[i];
                        if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz) && !seen[(size_t)e]) {
                            seen[(size_t)e] = 1;
                            uexps.push_back(e);
                        }
                    }
                    for (int e = 0; e < E; ++e) { pre_smap_w0[e] = -1; pre_smap_w1[e] = -1; }
                    pre_ws = tier.begin_decode_waves(sp.block_idx, uexps, b.moe.disk, pre_smap_w0);
                    tier.start_decode_ram_bcs(*rt, pre_ws, pre_smap_w1, M, cpu_cold_enabled);
                    have_pre_ws = true;
                    if (pre_down_moe && !pre_ws.cpu_ram_hits.empty()) {
                        const int total_mk = M * TK;
                        std::vector<NcCpuColdExpertJob> cjobs;
                        cjobs.reserve(pre_ws.cpu_ram_hits.size());
                        for (const auto& rh : pre_ws.cpu_ram_hits) {
                            NcCpuColdExpertJob job;
                            const uint8_t* hbase = tier.host_slot_ptr(rh.hslot);
                            const auto& hd = tier.host_slot_heads[(size_t)rh.hslot];
                            job.w1 = hbase + tier.piece_off[0] + hd.h[0];
                            job.w1s = hbase + tier.piece_off[1] + hd.h[1];
                            job.w2 = hbase + tier.piece_off[2] + hd.h[2];
                            job.w2s = hbase + tier.piece_off[3] + hd.h[3];
                            for (int mk_i = 0; mk_i < total_mk; ++mk_i) {
                                if (moe_ids_pinned[mk_i] == rh.e && job.count < 4) {
                                    job.tok_idx[job.count] = mk_i / TK;
                                    job.mk_idx[job.count] = mk_i;
                                    ++job.count;
                                }
                            }
                            if (job.count > 0) cjobs.push_back(job);
                        }
                        if (!cjobs.empty()) {
                            pre_y_cpu_buf = moe_y_cpu_pinned[cpu_cold_bank];
                            cpu_cold_bank ^= 1;
                            pre_t_cpu0 = std::chrono::steady_clock::now();
                            cpu_cold_pool->start_async(moe_u_pinned, M, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                                                       cfg.squared_relu_tanh_clamp_scale,
                                                       1.0f / cfg.squared_relu_tanh_clamp_scale,
                                                       std::move(cjobs), pre_y_cpu_buf);
                            pre_cpu_launched = true;
                        }
                    }
                }

                run_moe(b.moe, s_sc_x, s_x, s_ffn_out, s_shared_out, M, sp.block_idx, fuse_tp2_wide, pre_route_moe,
                        have_pre_ws ? &pre_ws : nullptr,
                        have_pre_ws ? pre_smap_w0 : nullptr,
                        have_pre_ws ? pre_smap_w1 : nullptr,
                        pre_down_moe, pre_cpu_launched, pre_y_cpu_buf, pre_t_cpu0);

                emit_block_end_write(s_ffn_out, s_shared_out, b.moe.ffn_write_logit, b.moe.ffn_ret_logit,
                                     (tp_size() > 1 && !fuse_tp2_wide) ? 0 : 1);
            }
        }

        if (!slot_rows) cur_pos = start_pos + M;

        // Intermediate pipeline stage hand-off
        if (be < cfg.num_blocks()) {
            if (!io) throw std::runtime_error("NemoChonk: non-last stage requires NemoChonkStageState");
            io->start_pos = start_pos;
            if (io->allow_p2p && next_stage && next_stage->link_inbox_ready(stream_bytes) && out_link_ready) {
                // Safe: next stage already completed waiting on the previous signal (and copying link_inbox_dev)
                // during the previous pipeline step (last stage always syncs on logits/argmax or skip_logits sync).
                rt->event_host_reset(out_link_ready);
                rt->d2d(next_stage->impl_->link_inbox_dev, s_streams, stream_bytes);
                rt->ccs_barrier_signal(out_link_ready);
                io->via_p2p = true;
            } else {
                io->via_p2p = false;
                uint16_t* dst_pinned = io->out_streams_pinned ? io->out_streams_pinned : io->streams_pinned;
                if (dst_pinned != nullptr && io->streams_pinned_elems >= (size_t)M * 3 * (size_t)D) {
                    rt->d2h(dst_pinned, s_streams, stream_bytes);
                    rt->sync();
                } else {
                    io->streams.resize((size_t)M * 3 * (size_t)D);
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(io->streams.data(), s_streams, stream_bytes);
                    rt->sync();
                }
            }
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_s0 M=%d pos=%d", M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }

        // Last stage: final wide residual readout + RMSNorm -> s_x [M, D] (already fused into last block write!)
        if (!next_inputs_ready) {
            rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
        }
        if (dflash) dflash->capture(be - 1, s_x, 0, M);

        // A recorded step does this after it ran. can_replay_slots alone is not enough: the host relay and the expert tier
        // (every EXL3 checkpoint) allow slot replay but run the step here.
        if (recording_cl == nullptr) update_slot_seq_states(false);
        // Save recent target post-norm hidden states for MTP (and keep MTP KV synced during prefill!)
        if (mtp.loaded && !slot_rows) {
            const bool is_prefill_chunk = (M > 1) && (start_pos == 0 || mtp.synced_pos == start_pos - 1);
            if (is_prefill_chunk && tokens.size() == (size_t)M) {
                // Save last row s_x[M-1] into mtp_h_cur_dev before run_mtp_forward reuses s_x
                rt->d2d(mtp.mtp_h_cur_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2,
                        (size_t)D * 2);
                if (start_pos == 0) {
                    std::vector<int32_t> shifted(tokens.begin() + 1, tokens.end());
                    rt->d2d(s_streams, s_x, (size_t)(M - 1) * (size_t)D * 2);
                    run_mtp_forward(shifted, s_streams, 0, /*kv_only=*/true);
                    mtp.synced_pos = M - 1;
                } else {
                    // Pair previous chunk's final h (at start_pos - 1) with tokens[0], then h[0..M-2] with tokens[1..M-1]
                    const int prev_idx = (start_pos - 1) - mtp.recent_h_start;
                    if (prev_idx >= 0 && prev_idx < mtp.recent_h_count) {
                        rt->d2d(s_streams,
                                static_cast<const uint8_t*>(mtp.recent_h_dev) + (size_t)prev_idx * (size_t)D * 2,
                                (size_t)D * 2);
                        rt->d2d(static_cast<uint8_t*>(s_streams) + (size_t)D * 2, s_x, (size_t)(M - 1) * (size_t)D * 2);
                        run_mtp_forward(tokens, s_streams, start_pos - 1, /*kv_only=*/true);
                        mtp.synced_pos = start_pos + M - 1;
                    }
                }
                // Restore last row into s_x[M-1] for lm_head and into recent_h_dev[0]
                rt->d2d(static_cast<uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2, mtp.mtp_h_cur_dev, (size_t)D * 2);
                rt->d2d(mtp.recent_h_dev, mtp.mtp_h_cur_dev, (size_t)D * 2);
                mtp.recent_h_start = start_pos + M - 1;
                mtp.recent_h_count = 1;
            } else {
                const int keep = std::min(M, MtpRuntime::kRecentHCap);
                const int src_row = M - keep;
                rt->d2d(mtp.recent_h_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)src_row * (size_t)D * 2,
                        (size_t)keep * (size_t)D * 2);
                mtp.recent_h_start = start_pos + src_row;
                mtp.recent_h_count = keep;
            }
        }

        if (skip_logits) {
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }
        if (opt.tp_size == 1 && opt.ep_size > 1 && opt.ep_rank != 0) {
            rt->sync();
            return -1;
        }
        if (recording_cl != nullptr) {
            emit_lm_head_decode_pinned(s_x, M, all_logits, out_mode, out_argmax_vals != nullptr, false);
            rt->end_record(recording_cl);
            active_pos_dev = nullptr;
            fwd_replay_cache[replay_key] = recording_cl;
            rec_guard.disarm();
            if (imm_dirty) { rt->sync(); imm_dirty = false; }
            rt->execute_recorded(recording_cl);
            if (can_replay_slots) {
                update_slot_seq_states(M > 2);
                if (mtp.loaded && M <= 2) rt->sync();
            }
            return read_lm_head_decode_pinned(M, all_logits, out_mode, out_argmax_toks, out_argmax_vals, out_topk, false);
        }

        int out_tok = -1;
        if (out_mode == OutputMode::ArgmaxRows && out_argmax_toks != nullptr) {
            run_lm_head_and_argmax_rows(s_x, M, *out_argmax_toks, out_argmax_vals);
            out_tok = out_argmax_toks->empty() ? -1 : out_argmax_toks->back();
        } else if (out_mode == OutputMode::TopK && out_topk != nullptr) {
            run_lm_head_and_topk(s_x, M, all_logits, *out_topk);
            out_tok = out_topk->empty() ? -1 : out_topk->back().idx[0];
        } else {
            out_tok = run_lm_head_and_argmax(s_x, M, logits, all_logits);
        }
        if (do_ts) {
            rt->sync();
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
            rt->ts_dump(tag, wms);
        }
        if (do_step) {
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
            std::fprintf(stderr, "[NC-STEP] M=%d pos=%d wall=%.3f vram=%llu ram=%llu bcs_wait=%.3f back=%llu | %s\n", M, start_pos, wms,
                         (unsigned long long)(tier_hits_vram_total() - sp_vram0), (unsigned long long)(tier_hits_host_total() - sp_ram0),
                         tier_bcs_sync_ms_total() - sp_bcs0, (unsigned long long)(tier_demotes_total() - sp_back0), HostProfile::local().summary().c_str());
        }
        return out_tok;
    }

    // 1-Sweep Strip-Layered Wide Prefill for 3-tier Flash 422B / 1x-GPU Nano 95B:
    // Sweeps each ShortcutMoE layer's 512 experts ONCE across up to 32,768 tokens (sorted monotonic
    // O_DIRECT io_uring NVMe reads + BCS VRAM overlap) while keeping VRAM scratch <= 1.0 GiB (kStrip=2048)
    // with no additional VRAM. EXL3 bounds the sweep by the scratch available for ordered reduction.
    int forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                 std::vector<float>* logits, bool skip_logits,
                                 const std::function<bool()>* abort_fn) {
        if (dflash) NcDFlashReplay<L0Runtime>::require_healthy(*rt);
        commit_pending_verify_if_needed();
        const int M_wide = (int)tokens.size();
        if (M_wide <= 0) throw std::runtime_error("NemoChonk: empty wide prefill batch");
        if (start_pos < 0 || start_pos + M_wide > opt.max_seq_len) {
            throw std::runtime_error("NemoChonk: wide prefill sequence length exceeds max_seq_len");
        }
        kv_need(active_seq, start_pos + M_wide);
        const int kStrip = kNcWideStrip;
        ensure_scratch(std::min(M_wide, kStrip));
        const bool has_results = x3 ? (s_wide_y && s_wide_ids) : s_wide_lat_f32 != nullptr;
        if (!s_wide_u || !s_wide_w || !has_results || M_wide > wide_cap_rows) {
            throw std::runtime_error("NemoChonk: wide prefill exceeds phase_arena capacity");
        }

        const int D = cfg.dim;
        const int E = cfg.num_experts;
        const int TK = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int I_sh = local_shared_i();
        const int HD = local_hd();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();
        const bool do_uring = any_tier_uring();
        const bool wide_prof = env_flag_on("XE_NC_WIDE_PROF");
        double wp_embed_ms = 0.0, wp_non_moe_ms = 0.0, wp_pass1_ms = 0.0, wp_vram_ms = 0.0, wp_ram_ms = 0.0;
        double wp_disk_ms = 0.0, wp_disk_bcs_ms = 0.0, wp_disk_ccs_ms = 0.0, wp_barrier_ms = 0.0, wp_pass3_ms = 0.0, wp_mtp_ms = 0.0;
        imm_dirty = true;
        auto wp_now = [] { return std::chrono::steady_clock::now(); };
        auto wp_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // First stage initializes shared pinned h_streams[0..M_wide-1, 3*D] from token embeddings (Rank 0 only in --tp 2 -> -2.2 GiB RAM!)
        const auto wp_te0 = wp_now();
        if (bb == 0) {
            if (tp_size() == 1 || tp_rank() == 0) {
                for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                    // Not with two ranks: only one runs this loop, and both must make the same checks (NcRankAbort).
                    if (tp_size() == 1 && abort_fn && (*abort_fn) && (*abort_fn)()) { rt->sync(); return -1; }
                    const int n_s = std::min(kStrip, M_wide - t0);
                    std::vector<int32_t> sl(tokens.begin() + t0, tokens.begin() + t0 + n_s);
                    embed_tokens_to_dev(sl, s_emb, start_pos + t0);
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_init, (tot + 255) / 256, 1, 1, 256, 1, 1, s_emb, s_streams, n_s, D);
                    rt->d2h(h_streams + (size_t)t0 * 3ULL * (size_t)D, s_streams,
                            (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t));
                }
                if (tp_size() > 1) rt->sync();
            }
            if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->host_barrier(2);
        }
        if (wide_prof) { rt->sync(); wp_embed_ms += wp_ms(wp_te0, wp_now()); }

        // Reusable CACHED PINNED host staging for ShortcutMoE blocks across all M_wide tokens (zero-bounce DMA + fast CPU sort!).
        struct PinnedWideGuard {
            L0Runtime* rt = nullptr;
            uint16_t* h_u = nullptr;
            int32_t*  h_ids = nullptr;
            float*    h_w = nullptr;
            ~PinnedWideGuard() {
                if (rt) {
                    rt->sync();
                    if (rt->has_copy_engine()) rt->sync_bcs();
                    if (h_u) rt->free_host(h_u);
                    if (h_ids) rt->free_host(h_ids);
                    if (h_w) rt->free_host(h_w);
                }
            }
        } wg{rt};
        const size_t h_u_elems = (size_t)M_wide * (size_t)L;
        const size_t h_tk_elems = (size_t)M_wide * (size_t)TK;
        wg.h_u = static_cast<uint16_t*>(rt->alloc_host_cached(h_u_elems * sizeof(uint16_t), 4096));
        wg.h_ids = static_cast<int32_t*>(rt->alloc_host_cached(h_tk_elems * sizeof(int32_t), 4096));
        wg.h_w = static_cast<float*>(rt->alloc_host_cached(h_tk_elems * sizeof(float), 4096));

        // Double-buffered BCS h_streams runner: overlaps strip s+1 H2D + strip s-1 D2H on hardware Copy Engine (BCS)
        // with strip s XMX compute on CCS! In --tp 2, BOTH ranks share one pinned h_streams and ONLY Rank 0 writes back
        // (-2.21 GiB pinned RAM, -64 GiB PCIe D2H; race-free because every body_fn contains a TP2 P2P AllReduce per strip!).
        const bool use_bcs_streams = (s_streams_alt != nullptr && any_tier_use_bcs() && !env_flag_on("XE_NC_NO_BCS_STREAMS"));
        const bool write_back_streams = (tp_size() == 1 || tp_rank() == 0);
        auto run_striped_streams = [&](auto&& body_fn) -> bool {
            const int n_strips = (M_wide + kStrip - 1) / kStrip;
            if (!use_bcs_streams || n_strips <= 1) {
                for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                    if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                        rt->sync(); // both ranks stop here (NcRankAbort): no failure to report to the peer
                        return false;
                    }
                    const int n_s = std::min(kStrip, M_wide - t0);
                    const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                    uint16_t* hs = h_streams + (size_t)t0 * 3ULL * (size_t)D;
                    rt->h2d(s_streams, hs, sb);
                    body_fn(t0, n_s);
                    if (write_back_streams) rt->d2h(hs, s_streams, sb);
                }
                if (tp_size() > 1 && opt.ep_peer != nullptr) {
                    if (write_back_streams) rt->sync();
                    opt.ep_peer->host_barrier(2);
                }
                return true;
            }
            void* orig_s = s_streams;
            void* bufs[2] = {orig_s, s_streams_alt};
            ze_event_handle_t ev_h2d[2] = {rt->copy_event(0), rt->copy_event(1)};
            ze_event_handle_t ev_ccs[2] = {rt->copy_event(2), rt->copy_event(3)};
            rt->sync();
            rt->sync_bcs();
            for (int i = 0; i < 2; ++i) {
                rt->event_host_reset(ev_h2d[i]);
                rt->event_host_reset(ev_ccs[i]);
            }
            const int n0 = std::min(kStrip, M_wide);
            rt->h2d_bcs(bufs[0], h_streams, (size_t)n0 * 3ULL * (size_t)D * sizeof(uint16_t), ev_h2d[0]);
            for (int si = 0; si < n_strips; ++si) {
                if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                    s_streams = orig_s;
                    rt->sync();
                    rt->sync_bcs();
                    return false;
                }
                const int cur = si & 1;
                const int nxt = cur ^ 1;
                const int t0 = si * kStrip;
                const int n_s = std::min(kStrip, M_wide - t0);
                const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                uint16_t* hs = h_streams + (size_t)t0 * 3ULL * (size_t)D;

                rt->ccs_wait(ev_h2d[cur]);
                ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_h2d[cur]), "EventReset(ccs,ev_h2d)");
                rt->barrier(); // Invalidate CCS L1/L2 after BCS wrote bufs[cur]

                if (si + 1 < n_strips) {
                    const int t_next = (si + 1) * kStrip;
                    const int n_next = std::min(kStrip, M_wide - t_next);
                    const size_t sb_next = (size_t)n_next * 3ULL * (size_t)D * sizeof(uint16_t);
                    rt->h2d_bcs(bufs[nxt], h_streams + (size_t)t_next * 3ULL * (size_t)D, sb_next, ev_h2d[nxt]);
                }

                s_streams = bufs[cur];
                body_fn(t0, n_s);

                // BOTH ranks must signal ev_ccs[cur] -> bcs_wait(ev_ccs[cur]) so BCS never overwrites bufs[cur]
                // or re-signals ev_h2d[cur] before CCS finishes strip si! Only Rank 0 writes back to shared h_streams.
                rt->ccs_barrier_signal(ev_ccs[cur]);
                rt->bcs_wait(ev_ccs[cur]);
                ze_check(zeCommandListAppendEventReset(rt->copy_cl_, ev_ccs[cur]), "EventReset(bcs,ev_ccs)");
                if (write_back_streams) {
                    rt->d2h_bcs(hs, bufs[cur], sb, nullptr);
                }
            }
            s_streams = orig_s;
            rt->sync_bcs();
            if (tp_size() > 1 && opt.ep_peer != nullptr) opt.ep_peer->host_barrier(2);
            return true;
        };

        auto run_mixer_strip = [&](BlockRuntime& b, int n_s, int pos_s) {
            const auto& sp = b.spec;
            if (sp.is_gdp) {
                auto& g = b.gdp;
                const int QKV = local_gdp_qkv();
                const int GO = local_gdp_out();
                const int Hv = local_gdp_hv();
                const int db_stride = Hv * 4;
                const int qkvg_stride = QKV + GO + db_stride;
                void* live_c = gdp_live_c(g);
                void* live_s = gdp_live_s(g);
                run_linear(g.wqkv_gate, s_x, s_gdp_qkvg, n_s, D, qkvg_stride, 0, false);
                if (n_s >= 16) {
                    rt->launch(k_gdp_conv_silu_prefill, (uint32_t)((((QKV + 7) / 8) + 127) / 128), (uint32_t)((n_s + 31) / 32), 1, 128, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, s_gdp_conv, n_s, QKV, qkvg_stride, (pos_s > 0) ? 1 : 0);
                    rt->launch(k_gdp_conv_commit_ring, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, live_c, n_s, QKV, qkvg_stride);
                } else {
                    rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                               s_gdp_qkvg, g.qkv_conv_w, live_c, g.conv_ring, s_gdp_conv,
                               n_s, QKV, qkvg_stride, (pos_s > 0) ? 1 : 0, 1, 0);
                }
                if (n_s >= 32 && s_wy_w != nullptr && !env_flag_on("XE_NC_SCALAR_GDP")) {
                    const int wy_step = env_flag_on("XE_NC_NO_WY_L2_SLICE") ? n_s : 512;
                    for (int w0 = 0; w0 < n_s; w0 += wy_step) {
                        const int wm = std::min(wy_step, n_s - w0);
                        const int n_chunks = (wm + 15) / 16;
                        void* conv_p = static_cast<uint8_t*>(s_gdp_conv) + (size_t)w0 * (size_t)QKV * 2ULL;
                        void* qkvg_p = static_cast<uint8_t*>(s_gdp_qkvg) + (size_t)w0 * (size_t)qkvg_stride * 2ULL;
                        void* out_p  = static_cast<uint8_t*>(s_gdp_o)    + (size_t)w0 * (size_t)GO * 2ULL;
                        rt->launch(k_gdp_wy_prep_c16, (uint32_t)n_chunks, (uint32_t)Hv, 1, 96, 1, 1,
                                   conv_p, qkvg_p, g.a_log, g.dt_bias,
                                   s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                                   wm, Hv, n_chunks, qkvg_stride, QKV + GO,
                                   cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound);
                        rt->launch(k_gdp_wy_recur_c16, 4, (uint32_t)Hv, 1, 128, 1, 1,
                                   s_wy_w, s_wy_u, s_wy_kd, s_wy_qd, s_wy_qk, s_wy_gend,
                                   live_s, out_p, wm, Hv, n_chunks);
                    }
                } else {
                    rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                               s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                               live_s, g.s_state, s_gdp_o, n_s, Hv, qkvg_stride, QKV + GO,
                               cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound, 1, 0);
                }
                rt->launch(k_gdp_gated_rmsnorm, (uint32_t)(n_s * Hv), 1, 1, 64, 1, 1,
                           s_gdp_o, s_gdp_qkvg, g.o_norm_w, s_gdp_o, Hv, qkvg_stride, QKV, cfg.norm_eps);
                run_linear(g.wo, s_gdp_o, s_mixer_out, n_s, GO, D, 0, false);
                if (tp_size() > 1) tp2_allreduce_bf16(n_s, D, s_mixer_out);
            } else {
                run_dsa(b.dsa, s_x, s_mixer_out, n_s, pos_s, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx, false);
            }
        };

        auto run_non_moe_block_strip = [&](size_t k, int t0, int n_s) {
            auto& bk = blocks[k];
            rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                       s_streams, bk.attn_read_logit, bk.attn_norm_w, s_x, D, cfg.norm_eps);
            run_mixer_strip(bk, n_s, start_pos + t0);
            if (bk.spec.ffn == NemoChonkFfnKind::None) {
                const uint32_t tot = (uint32_t)(n_s * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                           n_s, D, cfg.wide_residual_max_forget, 0);
            } else {
                rt->launch(k_wide_write_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                           bk.dense_ffn.ffn_read_logit, bk.dense_ffn.ffn_norm_w, s_x,
                           D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);
                run_linear(bk.dense_ffn.w1, s_x, s_dense_h, n_s, D, HD, 0, false);
                const int64_t dtot = (int64_t)n_s * HD;
                rt->launch(k_clamped_relu2, (uint32_t)((((dtot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_dense_h, s_dense_h, dtot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(bk.dense_ffn.w2, s_dense_h, s_ffn_out, n_s, HD, D, 0, false);
                if (tp_size() > 1) tp2_allreduce_bf16(n_s, D, s_ffn_out);
                const uint32_t tot = (uint32_t)(n_s * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_ffn_out, s_ffn_out, bk.dense_ffn.ffn_write_logit, bk.dense_ffn.ffn_ret_logit,
                           n_s, D, cfg.wide_residual_max_forget, 0);
            }
        };

        auto run_moe_pass1_strip = [&](size_t k, int t0, int n_s) {
            auto& bk = blocks[k];
            auto& kmoe = bk.moe;
            rt->launch(k_wide_read2_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                       s_streams, bk.attn_read_logit, bk.attn_norm_w, s_x,
                       kmoe.sc_read_logit, kmoe.sc_pre_norm_w, s_sc_x, D, cfg.norm_eps);
            run_mixer_strip(bk, n_s, start_pos + t0);
            const uint32_t tot = (uint32_t)(n_s * D);
            rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                       s_streams, s_mixer_out, s_mixer_out, bk.attn_write_logit, bk.attn_ret_logit,
                       n_s, D, cfg.wide_residual_max_forget, 0);
            run_linear(kmoe.gate, s_sc_x, s_moe_logits, n_s, D, E, 0, true);
            rt->launch(k_router_topk, (uint32_t)n_s, 1, 1, 64, 1, 1,
                       s_moe_logits, kmoe.router_bias, s_moe_ids, s_moe_w,
                       E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
            run_linear(kmoe.down_proj, s_sc_x, s_moe_u, n_s, D, L, 0, false);
            rt->d2h(wg.h_ids + (size_t)t0 * (size_t)TK, s_moe_ids, (size_t)n_s * (size_t)TK * sizeof(int32_t));
            rt->d2h(wg.h_w + (size_t)t0 * (size_t)TK, s_moe_w, (size_t)n_s * (size_t)TK * sizeof(float));
            rt->d2h(wg.h_u + (size_t)t0 * (size_t)L, s_moe_u, (size_t)n_s * (size_t)L * sizeof(uint16_t));
        };

        bool pass1_done = false;
        for (size_t bi = 0; bi < blocks.size(); ) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) { rt->sync(); return -1; }

            // Contiguous run of non-MoE blocks (None / Dense) + FUSED next ShortcutMoE Pass 1 (saves 1 full h_streams pass!)
            if (blocks[bi].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                const auto wp_tn0 = wp_now();
                size_t bi_end = bi;
                while (bi_end + 1 < blocks.size() && blocks[bi_end + 1].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                    ++bi_end;
                }
                const bool fuse_first_moe = (bi_end + 1 < blocks.size());
                if (!run_striped_streams([&](int t0, int n_s) {
                    for (size_t k = bi; k <= bi_end; ++k) run_non_moe_block_strip(k, t0, n_s);
                    if (fuse_first_moe) run_moe_pass1_strip(bi_end + 1, t0, n_s);
                })) return -1;
                if (wide_prof) { rt->sync(); wp_non_moe_ms += wp_ms(wp_tn0, wp_now()); }
                bi = bi_end + 1;
                pass1_done = fuse_first_moe;
                continue;
            }

            // ShortcutMoE block: Pass 1 (causal Mixer + Router + down_proj), Pass 2 (ONE 512-expert sweep!),
            // Pass 3 (Shared + up_proj + wide_write, FUSED with ALL trailing non-MoE blocks + next ShortcutMoE Pass 1!).
            auto& b = blocks[bi];
            auto& moe = b.moe;
            const int layer_tag = b.spec.block_idx;
            ExpertTierPool& tier = tier_for_moe(moe);

            // Pass 1: causal strips 0..M_wide-1 (skipped if already fused into previous block's Pass 3 or non-MoE run!)
            const auto wp_tp1 = wp_now();
            if (!pass1_done) {
                if (!run_striped_streams([&](int t0, int n_s) {
                    run_moe_pass1_strip(bi, t0, n_s);
                })) return -1;
            }
            pass1_done = false;
            // Single sync so CPU can read pinned wg.h_ids & GPU can safely upload wg.h_u/wg.h_w into phase_arena!
            rt->sync();
            if (wide_prof) wp_pass1_ms += wp_ms(wp_tp1, wp_now());

            // Pass 2: ONE 512-expert sweep across ALL M_wide tokens (using phase_arena -> 0 B extra VRAM!)
            rt->h2d(s_wide_u, wg.h_u, h_u_elems * sizeof(uint16_t));
            rt->h2d(s_wide_w, wg.h_w, h_tk_elems * sizeof(float));
            if (x3) rt->h2d(s_wide_ids, wg.h_ids, h_tk_elems * sizeof(int32_t));
            else rt->memset_zero(s_wide_lat_f32, h_u_elems * sizeof(float));

            const int total_mk = M_wide * TK;
            std::vector<int32_t> exp_counts((size_t)E, 0);
            std::vector<int> touched;
            touched.reserve((size_t)E);
            for (int mk = 0; mk < total_mk; ++mk) {
                const int32_t e = wg.h_ids[(size_t)mk];
                if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                    if (exp_counts[(size_t)e] == 0) touched.push_back(e);
                    ++exp_counts[(size_t)e];
                }
            }
            std::vector<int32_t> exp_offs((size_t)E, 0);
            int run_e = 0;
            for (int e = 0; e < E; ++e) { exp_offs[(size_t)e] = run_e; run_e += exp_counts[(size_t)e]; }
            std::vector<int32_t> exp_pmk((size_t)run_e), exp_ptok((size_t)run_e);
            std::vector<int32_t> cur_e = exp_offs;
            for (int mk = 0; mk < total_mk; ++mk) {
                const int32_t e = wg.h_ids[(size_t)mk];
                if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                    const int pos = cur_e[(size_t)e]++;
                    exp_pmk[(size_t)pos] = mk;
                    exp_ptok[(size_t)pos] = mk / TK;
                }
            }

            std::vector<std::pair<int, int>> vram_pairs, ram_list;
            std::vector<int> disk_list;
            vram_pairs.reserve(touched.size());
            ram_list.reserve(touched.size());
            disk_list.reserve(touched.size());
            const bool seed_wide_freq = tier.freq_map.empty();
            for (int e : touched) {
                const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                // NEVER pollute decode Zipfian hot-expert rankings with flat 512-expert wide-prefill sweeps!
                if (seed_wide_freq) {
                    auto& f = tier.freq_map[key];
                    if (f < 2u) ++f;
                }
                auto vit = tier.vram_map.find(key);
                if (vit != tier.vram_map.end()) {
                    tier.touch_main(vit->second);
                    vram_pairs.push_back({e, vit->second.first});
                    ++tier.hits_vram;
                    continue;
                }
                auto hit = tier.host_map.find(key);
                if (hit != tier.host_map.end()) {
                    tier.host_lru.erase(hit->second.second);
                    tier.host_lru.push_front(key);
                    hit->second.second = tier.host_lru.begin();
                    ram_list.push_back({e, hit->second.first});
                    ++tier.hits_host;
                } else {
                    disk_list.push_back(e);
                }
            }
            tier.require_resident(disk_list.size());
            std::sort(disk_list.begin(), disk_list.end(), [&](int a, int b_id) {
                const auto& la = moe.disk[(size_t)a];
                const auto& lb = moe.disk[(size_t)b_id];
                return (la.w1_fidx != lb.w1_fidx) ? (la.w1_fidx < lb.w1_fidx) : (la.w1_off < lb.w1_off);
            });

            void* w1_ptr = tier.w1_slab;
            void* w1s_ptr = tier.w1s_slab;
            void* w2_ptr = tier.w2_slab;
            void* w2s_ptr = tier.w2s_slab;

            struct WideSlice { int sl; int src_base; int count; };
            auto dispatch_wide_slices = [&](const WideSlice* sl_ptr, size_t sl_n, int sub_pairs, int tiles_bank = 0) {
                if (sl_n == 0 || sub_pairs == 0) return;
                std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                int32_t* tiles_p = (tiles_bank && moe_tiles_pinned_b1) ? moe_tiles_pinned_b1 : moe_tiles_pinned;
                int32_t* ptok_p = (tiles_bank && moe_ptok_pinned_b1) ? moe_ptok_pinned_b1 : moe_ptok_pinned;
                int32_t* pmk_p = (tiles_bank && moe_pmk_pinned_b1) ? moe_pmk_pinned_b1 : moe_pmk_pinned;
                const bool use_pinned = (tiles_p != nullptr && sub_pairs <= moe_pinned_cap);
                if (!use_pinned) {
                    tiles_v.resize((size_t)sub_pairs * 3);
                    ptok_v.resize((size_t)sub_pairs);
                    pmk_v.resize((size_t)sub_pairs);
                    tiles_p = tiles_v.data();
                    ptok_p = ptok_v.data();
                    pmk_p = pmk_v.data();
                }
                int out_pos = 0, n_tiles = 0;
                for (size_t k = 0; k < sl_n; ++k) {
                    const int sl = sl_ptr[k].sl;
                    const int c = sl_ptr[k].count;
                    const int src_base = sl_ptr[k].src_base;
                    const int dst_base = out_pos;
                    std::memcpy(ptok_p + dst_base, exp_ptok.data() + src_base, (size_t)c * sizeof(int32_t));
                    std::memcpy(pmk_p + dst_base, exp_pmk.data() + src_base, (size_t)c * sizeof(int32_t));
                    out_pos += c;
                    for (int off = 0; off < c; off += 128) {
                        const int np = std::min(128, c - off);
                        tiles_p[3 * n_tiles + 0] = sl;
                        tiles_p[3 * n_tiles + 1] = dst_base + off;
                        tiles_p[3 * n_tiles + 2] = np;
                        ++n_tiles;
                    }
                }
                if (use_pinned) {
                    rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                    rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                } else {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                    rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                    rt->sync();
                }
                const bool use_i8_wide = (k_moe_w1_grouped_i8 != nullptr) && (L % 32 == 0) && (I % 32 == 0) &&
                                         env_flag_on("XE_NC_MOE_I8_XMX") && !x3;
                if (use_i8_wide) {
                    const int sc_stride = (int)moe_subset_pairs_cap;
                    void* s_u_sc = static_cast<uint8_t*>(s_moe_u_sorted) + (((size_t)moe_subset_pairs_cap * (size_t)L + 255ULL) & ~255ULL);
                    void* s_h_sc = static_cast<uint8_t*>(s_moe_h) + (((size_t)moe_subset_pairs_cap * (size_t)I + 255ULL) & ~255ULL);
                    rt->launch(k_moe_gather_i8_g32, (uint32_t)sub_pairs, 1, 1, 128, 1, 1,
                               s_wide_u, s_moe_ptok, s_moe_tile_cnt, s_moe_u_sorted, s_u_sc, L, sc_stride, 0);
                    rt->launch(k_moe_w1_grouped_i8, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_u_sorted, s_u_sc, s_moe_tiles, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h, s_h_sc,
                               I, L, sc_stride, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale, 0);
                    rt->launch(k_moe_w2_grouped_i8_accum_f32, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_h, s_h_sc, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_wide_w, w2_ptr, w2s_ptr, s_wide_lat_f32,
                               L, I, sc_stride);
                } else if (x3) {
                    // Scatter each expert output directly into its unique (token, rank)
                    // row. Atomic accumulation depended on execution order and residency.
                    x3_run_tiles(tiles_p, n_tiles, sub_pairs, s_moe_pmk, s_wide_y, tiles_bank, moe, s_wide_u, s_moe_ptok);
                    return;
                } else {
                    rt->launch(k_moe_gather_bf16, (uint32_t)sub_pairs, 1, 1, 256, 1, 1,
                               s_wide_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped_accum_f32, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 256, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_wide_w, w2_ptr, w2s_ptr, s_wide_lat_f32, L, I);
                }
            };
            auto dispatch_wide_subset = [&](const std::vector<std::pair<int, int>>& sub, int tiles_bank = 0) {
                if (sub.empty()) return;
                const int pair_cap = (int)moe_subset_pairs_cap;
                // Flatten & slice any expert with c > pair_cap into <= pair_cap chunks -> 100% overflow-proof at 16K/32K+!
                std::vector<WideSlice> slices;
                slices.reserve(sub.size() + 8);
                for (const auto& p : sub) {
                    const int e = p.first;
                    const int sl = p.second;
                    const int c = exp_counts[(size_t)e];
                    const int base = exp_offs[(size_t)e];
                    for (int off = 0; off < c; off += pair_cap) {
                        slices.push_back({sl, base + off, std::min(pair_cap, c - off)});
                    }
                }
                size_t start = 0;
                while (start < slices.size()) {
                    size_t end = start;
                    int acc = 0;
                    while (end < slices.size()) {
                        const int c = slices[end].count;
                        if (end > start && acc + c > pair_cap) break;
                        acc += c;
                        ++end;
                    }
                    dispatch_wide_slices(slices.data() + start, end - start, acc, tiles_bank);
                    if (end < slices.size() && moe_tiles_pinned != nullptr) rt->sync();
                    start = end;
                }
            };

            const int S = tier.stripe_cap;
            const int n_disk = (int)disk_list.size();
            const int n_stripes = (S > 0) ? ((n_disk + S - 1) / S) : 0;
            struct StripeTarget { int e; uint64_t key; int hslot; uint8_t* ptr; ExpertTierPool::PieceHeads heads; };
            std::vector<StripeTarget> stripe_targets[2];
            bool used_prefill_stage[2] = {false, false};
            const bool async_stripe = tier.use_bcs && !wide_prof && !env_flag_on("XE_NC_NO_ASYNC_STRIPE") &&
                                      moe_tiles_pinned_b1 != nullptr;
            ze_event_handle_t ev_bcs[2] = {async_stripe ? rt->copy_event(8) : nullptr, async_stripe ? rt->copy_event(9) : nullptr};
            ze_event_handle_t ev_ccs[2] = {async_stripe ? rt->copy_event(10) : nullptr, async_stripe ? rt->copy_event(11) : nullptr};
            bool bank_ccs_inflight[2] = {false, false};
            auto drain_bank = [&](int b) {
                if (bank_ccs_inflight[b]) {
                    rt->event_host_sync(ev_ccs[b]);
                    rt->event_host_reset(ev_ccs[b]);
                    bank_ccs_inflight[b] = false;
                }
            };

            const int ram_bank_off = (async_stripe && !vram_pairs.empty()) ? 1 : 0;
            const int ram_stripes = (S > 0) ? (int)((ram_list.size() + (size_t)S - 1) / (size_t)S) : 0;
            const int disk_bank_off = async_stripe ? ((ram_stripes + ram_bank_off) & 1) : 0;

            auto submit_disk_stripe = [&](int si) {
                const int i0 = si * S;
                const int i1 = std::min(n_disk, i0 + S);
                const int bank = (si + disk_bank_off) & 1;
                stripe_targets[bank].clear();
                stripe_targets[bank].reserve((size_t)(i1 - i0));
                used_prefill_stage[bank] = false;
                std::vector<ExpertTierPool::ReadJob> jobs;
                std::vector<NemoChonkExpertReadJob> ujobs;
                if (do_uring) ujobs.reserve((size_t)(i1 - i0));
                else jobs.reserve((size_t)(i1 - i0));
                for (int i = i0; i < i1; ++i) {
                    const int e = disk_list[(size_t)i];
                    const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                    int hs = -1;
                    uint8_t* dst = nullptr;
                    if (tier.host_usable_slots > 0 && !tier.host_chunks.empty() &&
                        tier.free_host_slots.size() > 1 &&
                        tier.host_map.count(key) == 0 && tier.vram_map.count(key) == 0) {
                        hs = tier.free_host_slots.back();
                        tier.free_host_slots.pop_back();
                        dst = tier.host_slot_ptr(hs);
                    } else {
                        dst = tier.prefill_stage[bank] + (size_t)(i - i0) * tier.host_slot_bytes;
                        used_prefill_stage[bank] = true;
                    }
                    const auto hd = do_uring ? ExpertTierPool::loc_heads(moe.disk[(size_t)e])
                                             : ExpertTierPool::PieceHeads{{0, 0, 0, 0}};
                    if (hs >= 0) tier.host_slot_heads[(size_t)hs] = hd;
                    stripe_targets[bank].push_back({e, key, hs, dst, hd});
                    if (do_uring) ujobs.push_back(tier.make_uring_job(moe.disk[(size_t)e], dst, tier.host_slot_bytes, true));
                    else jobs.push_back(tier.make_read_job(moe.disk[(size_t)e], dst, true));
                }
                if (do_uring) tier.uring_reader->submit_async(ujobs);
                else if (tier.io_pool) tier.io_pool->submit(std::move(jobs));
            };
            if (n_stripes > 0) submit_disk_stripe(0);

            const auto wp_t0 = wp_now();
            dispatch_wide_subset(vram_pairs, 0);
            bool ccs_busy = !vram_pairs.empty();
            if (async_stripe && ccs_busy) {
                rt->ccs_barrier_signal(ev_ccs[0]);
                bank_ccs_inflight[0] = true;
                ccs_busy = false;
            }
            if (wide_prof && ccs_busy) { rt->sync(); ccs_busy = false; wp_vram_ms += wp_ms(wp_t0, wp_now()); }

            // True 3-way pipeline: Bank 0 CCS XMX compute overlaps 100% with Bank 1 BCS h2d + NVMe io_uring (event-chained when async_stripe)!
            const auto wp_t1 = wp_now();
            int pipe_idx = 0;
            for (size_t ri = 0; ri < ram_list.size(); ri += (size_t)S, ++pipe_idx) {
                const size_t r1 = std::min(ram_list.size(), ri + (size_t)S);
                const int bank = (pipe_idx + ram_bank_off) & 1;
                if (async_stripe) drain_bank(bank);
                std::vector<std::pair<int, int>> sub;
                sub.reserve(r1 - ri);
                for (size_t j = ri; j < r1; ++j) {
                    const int slot = tier.main_slots + bank * S + (int)(j - ri);
                    const int hs = ram_list[j].second;
                    const bool is_last = (j + 1 == r1);
                    tier.h2d_expert_padded(*rt, slot, tier.host_slot_ptr(hs), tier.host_slot_heads[(size_t)hs],
                                           tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                    sub.push_back({ram_list[j].first, slot});
                }
                if (async_stripe) {
                    rt->ccs_wait(ev_bcs[bank]);
                    ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                    rt->barrier();
                    dispatch_wide_subset(sub, bank);
                    rt->ccs_barrier_signal(ev_ccs[bank]);
                    bank_ccs_inflight[bank] = true;
                } else {
                    if (tier.use_bcs) { rt->sync_bcs(); }
                    if (ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (tier.use_bcs) { rt->barrier(); }
                    dispatch_wide_subset(sub, 0);
                    ccs_busy = true;
                }
            }
            if (!async_stripe && ccs_busy) { rt->sync(); ccs_busy = false; }
            if (wide_prof) wp_ram_ms += wp_ms(wp_t1, wp_now());

            const auto wp_t2 = wp_now();
            for (int si = 0; si < n_stripes; ++si) {
                const int bank = (si + disk_bank_off) & 1;
                const auto cur_targets = stripe_targets[bank];
                std::vector<std::pair<int, int>> sub;
                sub.reserve(cur_targets.size());
                if (async_stripe) drain_bank(bank);
                const auto ti0 = std::chrono::steady_clock::now();
                if (do_uring) {
                    size_t done_cnt = 0;
                    tier.uring_reader->wait_async([&](size_t idx) {
                        const int slot = tier.main_slots + bank * S + (int)idx;
                        const bool is_last = (++done_cnt == cur_targets.size());
                        tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads,
                                               tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                    });
                    tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                        const auto& t = cur_targets[idx];
                        if (t.hslot >= 0) {
                            tier.host_lru.push_front(t.key);
                            tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                        }
                        sub.push_back({t.e, tier.main_slots + bank * S + (int)idx});
                        ++tier.hits_disk;
                    }
                    if (!tier.use_bcs && ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (si + 1 < n_stripes) {
                        const int nb = (si + 1 + disk_bank_off) & 1;
                        if (async_stripe && used_prefill_stage[nb]) drain_bank(nb);
                        submit_disk_stripe(si + 1);
                    }
                    if (async_stripe && !sub.empty()) {
                        rt->ccs_wait(ev_bcs[bank]);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                        rt->barrier();
                    } else {
                        const auto tb0 = wp_now();
                        if (tier.use_bcs) { rt->sync_bcs(); }
                        const auto tb1 = wp_now();
                        if (ccs_busy) { rt->sync(); ccs_busy = false; }
                        if (wide_prof) { wp_disk_bcs_ms += wp_ms(tb0, tb1); wp_disk_ccs_ms += wp_ms(tb1, wp_now()); }
                        if (tier.use_bcs) { rt->barrier(); }
                    }
                } else {
                    if (tier.io_pool) tier.io_pool->wait();
                    tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    for (const auto& t : cur_targets) {
                        if (t.hslot >= 0) {
                            tier.host_lru.push_front(t.key);
                            tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                        }
                    }
                    if (!tier.use_bcs && ccs_busy) { rt->sync(); ccs_busy = false; }
                    if (si + 1 < n_stripes) {
                        const int nb = (si + 1 + disk_bank_off) & 1;
                        if (async_stripe && used_prefill_stage[nb]) drain_bank(nb);
                        submit_disk_stripe(si + 1);
                    }
                    for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                        const int slot = tier.main_slots + bank * S + (int)idx;
                        const bool is_last = (idx + 1 == cur_targets.size());
                        tier.h2d_expert_padded(*rt, slot, cur_targets[idx].ptr, cur_targets[idx].heads,
                                               tier.use_bcs, (async_stripe && is_last) ? ev_bcs[bank] : nullptr);
                        sub.push_back({cur_targets[idx].e, slot});
                        ++tier.hits_disk;
                    }
                    if (async_stripe && !sub.empty()) {
                        rt->ccs_wait(ev_bcs[bank]);
                        ze_check(zeCommandListAppendEventReset(rt->active_cl_, ev_bcs[bank]), "EventReset(ccs,ev_bcs)");
                        rt->barrier();
                    } else {
                        if (tier.use_bcs) { rt->sync_bcs(); }
                        if (ccs_busy) { rt->sync(); ccs_busy = false; }
                        if (tier.use_bcs) { rt->barrier(); }
                    }
                }
                if (async_stripe) {
                    if (!sub.empty()) {
                        dispatch_wide_subset(sub, bank);
                        rt->ccs_barrier_signal(ev_ccs[bank]);
                        bank_ccs_inflight[bank] = true;
                    }
                } else {
                    dispatch_wide_subset(sub, 0);
                    ccs_busy = true;
                }
            }
            if (async_stripe) {
                drain_bank(0);
                drain_bank(1);
            } else if (ccs_busy) {
                rt->sync();
                ccs_busy = false;
            }
            if (wide_prof) wp_disk_ms += wp_ms(wp_t2, wp_now());
            tier.prob_map.clear();
            const auto wp_t3 = wp_now();
            if (tp_size() > 1 && opt.ep_peer != nullptr) {
                rt->sync();
                opt.ep_peer->host_barrier(2);
            }
            if (wide_prof) wp_barrier_ms += wp_ms(wp_t3, wp_now());

            // Pass 3: In-place Pass-2 EP2 latent AllReduce + RMSNorm (s_wide_lat_f32 -> s_wide_u BF16: halves PCIe!),
            // then Shared + up_proj + wide_write FUSED with ALL trailing non-MoE blocks (* / -) + next ShortcutMoE Pass 1!
            // Eliminates 14+ full 1.5 GiB h_streams PCIe round-trips across Flash 422B (43 -> 29 passes total!).
            const auto wp_t4 = wp_now();
            size_t next_moe = bi + 1;
            while (next_moe < blocks.size() && blocks[next_moe].spec.ffn != NemoChonkFfnKind::ShortcutMoe) {
                ++next_moe;
            }
            const bool fuse_trailing = (bi + 1 < blocks.size());
            const bool fuse_direct_moe = (next_moe == bi + 1 && next_moe < blocks.size());
            if (x3) {
                // One rank only (nc_wide_sweep_enabled refuses EXL3 on --tp 2 / --ep 2): the same ordered reduction as
                // the chunked prefill. do_norm=1 writes only s_wide_u, never the FP32 scratch.
                if (ep_sz > 1) throw std::logic_error("NemoChonk EXL3: the wide sweep has no reduction across ranks");
                rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M_wide, 1, 1, 256, 1, 1,
                           s_wide_y, s_wide_w, s_wide_ids, moe.latent_norm_w, s_moe_lat_f32,
                           s_wide_u, TK, L, cfg.norm_eps, 0, 1, 1);
            } else if (ep_sz > 1) {
                ep2_allreduce_latent(M_wide, L, s_wide_lat_f32, moe.latent_norm_w, s_wide_u);
            } else {
                rt->launch(k_lat_f32_to_rmsnorm, (uint32_t)M_wide, 1, 1, 256, 1, 1,
                           s_wide_lat_f32, moe.latent_norm_w, s_wide_u, L, cfg.norm_eps);
            }
            if (fuse_trailing) {
                // Evacuate normalized BF16 s_wide_u (100 MiB vs 201 MiB FP32!) into wg.h_u so trailing mixers can use phase_arena!
                rt->d2h(wg.h_u, s_wide_u, h_u_elems * sizeof(uint16_t));
                rt->sync();
            }
            if (!run_striped_streams([&](int t0, int n_s) {
                rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, moe.ffn_read_logit, moe.ffn_norm_w, s_x, D, cfg.norm_eps);
                run_linear(moe.shared_w1, s_x, s_shared_h, n_s, D, I_sh, 0, false);
                const int64_t sh_tot = (int64_t)n_s * I_sh;
                rt->launch(k_clamped_relu2, (uint32_t)((((sh_tot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                           s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(moe.shared_w2, s_shared_h, s_shared_out, n_s, I_sh, D, 0, false);

                void* lat_bf16 = nullptr;
                if (fuse_trailing) {
                    rt->h2d(s_moe_lat_bf16, wg.h_u + (size_t)t0 * (size_t)L, (size_t)n_s * (size_t)L * sizeof(uint16_t));
                    lat_bf16 = s_moe_lat_bf16;
                } else {
                    lat_bf16 = static_cast<uint8_t*>(s_wide_u) + (size_t)t0 * (size_t)L * sizeof(uint16_t);
                }
                if (tp_size() > 1) {
                    void* lat_slice = static_cast<uint8_t*>(lat_bf16) + (size_t)moe.up_proj_col_off * 2;
                    run_linear(moe.up_proj, lat_slice, s_ffn_out, n_s, L, D, 0, false);
                    const int64_t atot = (int64_t)n_s * D;
                    rt->launch(k_add_bf16, (uint32_t)((((atot + 7) / 8) + 255) / 256), 1, 1, 256, 1, 1,
                               s_ffn_out, s_shared_out, s_ffn_out, atot);
                    tp2_allreduce_bf16(n_s, D, s_ffn_out);
                } else {
                    run_linear(moe.up_proj, lat_bf16, s_ffn_out, n_s, L, D, 0, false);
                }
                const int w_has_extra = (tp_size() > 1) ? 0 : 1;
                if (fuse_direct_moe) {
                    auto& nb = blocks[next_moe];
                    auto& nmoe = nb.moe;
                    rt->launch(k_wide_write_read2_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                               s_streams, s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit,
                               nb.attn_read_logit, nb.attn_norm_w, s_x,
                               nmoe.sc_read_logit, nmoe.sc_pre_norm_w, s_sc_x,
                               D, cfg.wide_residual_max_forget, cfg.norm_eps, w_has_extra);
                    run_mixer_strip(nb, n_s, start_pos + t0);
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, s_mixer_out, s_mixer_out, nb.attn_write_logit, nb.attn_ret_logit,
                               n_s, D, cfg.wide_residual_max_forget, 0);
                    run_linear(nmoe.gate, s_sc_x, s_moe_logits, n_s, D, E, 0, true);
                    rt->launch(k_router_topk, (uint32_t)n_s, 1, 1, 64, 1, 1,
                               s_moe_logits, nmoe.router_bias, s_moe_ids, s_moe_w,
                               E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);
                    run_linear(nmoe.down_proj, s_sc_x, s_moe_u, n_s, D, L, 0, false);
                    rt->d2h(wg.h_ids + (size_t)t0 * (size_t)TK, s_moe_ids, (size_t)n_s * (size_t)TK * sizeof(int32_t));
                    rt->d2h(wg.h_w + (size_t)t0 * (size_t)TK, s_moe_w, (size_t)n_s * (size_t)TK * sizeof(float));
                    rt->d2h(wg.h_u + (size_t)t0 * (size_t)L, s_moe_u, (size_t)n_s * (size_t)L * sizeof(uint16_t));
                } else {
                    const uint32_t tot = (uint32_t)(n_s * D);
                    rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                               s_streams, s_ffn_out, s_shared_out, moe.ffn_write_logit, moe.ffn_ret_logit,
                               n_s, D, cfg.wide_residual_max_forget, w_has_extra);
                    for (size_t k = bi + 1; k < next_moe; ++k) run_non_moe_block_strip(k, t0, n_s);
                    if (next_moe < blocks.size()) run_moe_pass1_strip(next_moe, t0, n_s);
                }
            })) return -1;
            if (wide_prof) { rt->sync(); wp_pass3_ms += wp_ms(wp_t4, wp_now()); }
            pass1_done = (next_moe < blocks.size());
            bi = next_moe;
        }

        cur_pos = start_pos + M_wide;
        if (be < cfg.num_blocks()) {
            rt->sync();
            if (wide_prof) {
                std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms\n",
                            tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier_io_wait_ms_total(), wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms);
                std::fflush(stdout);
            }
            return -1;
        }

        // Last stage: optional MTP KV sync (kv_only=true -> 0 MoE reads!) + final lm_head on last token!
        const auto wp_tm0 = wp_now();
        if (mtp.loaded) {
            for (int t0 = 0; t0 < M_wide; t0 += kStrip) {
                const int n_s = std::min(kStrip, M_wide - t0);
                const size_t sb = (size_t)n_s * 3ULL * (size_t)D * sizeof(uint16_t);
                rt->h2d(s_streams, h_streams + (size_t)t0 * 3ULL * (size_t)D, sb);
                rt->launch(k_wide_read_rmsnorm, (uint32_t)n_s, 1, 1, 256, 1, 1,
                           s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
                rt->d2d(mtp.mtp_h_cur_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)(n_s - 1) * (size_t)D * 2,
                        (size_t)D * 2);
                const int pos_s = start_pos + t0;
                if (pos_s == 0 && n_s > 1) {
                    std::vector<int32_t> shifted(tokens.begin() + 1, tokens.begin() + n_s);
                    rt->d2d(s_streams, s_x, (size_t)(n_s - 1) * (size_t)D * 2);
                    run_mtp_forward(shifted, s_streams, 0, /*kv_only=*/true);
                    mtp.synced_pos = n_s - 1;
                } else if (pos_s > 0) {
                    const int prev_idx = (pos_s - 1) - mtp.recent_h_start;
                    if (prev_idx >= 0 && prev_idx < mtp.recent_h_count) {
                        std::vector<int32_t> sl(tokens.begin() + t0, tokens.begin() + t0 + n_s);
                        rt->d2d(s_streams,
                                static_cast<const uint8_t*>(mtp.recent_h_dev) + (size_t)prev_idx * (size_t)D * 2,
                                (size_t)D * 2);
                        if (n_s > 1) {
                            rt->d2d(static_cast<uint8_t*>(s_streams) + (size_t)D * 2, s_x, (size_t)(n_s - 1) * (size_t)D * 2);
                        }
                        run_mtp_forward(sl, s_streams, pos_s - 1, /*kv_only=*/true);
                        mtp.synced_pos = pos_s + n_s - 1;
                    }
                }
                rt->d2d(mtp.recent_h_dev, mtp.mtp_h_cur_dev, (size_t)D * 2);
                mtp.recent_h_start = pos_s + n_s - 1;
                mtp.recent_h_count = 1;
            }
            if (wide_prof) {
                rt->sync();
                wp_mtp_ms = wp_ms(wp_tm0, wp_now());
                std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms mtp=%.1fms\n",
                            tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier_io_wait_ms_total(), wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms, wp_mtp_ms);
                std::fflush(stdout);
            }
            if (skip_logits) { rt->sync(); return -1; }
            rt->d2d(s_x, mtp.mtp_h_cur_dev, (size_t)D * 2);
            return run_lm_head_and_argmax(s_x, 1, logits, false);
        }
        if (wide_prof) {
            rt->sync();
            std::printf("[wide-prof] rank=%d M=%d embed=%.1fms non_moe=%.1fms pass1=%.1fms vram=%.1fms ram=%.1fms disk=%.1fms (io=%.1f bcs=%.1f ccs=%.1f) barrier=%.1fms pass3=%.1fms mtp=0.0ms\n",
                        tp_rank(), M_wide, wp_embed_ms, wp_non_moe_ms, wp_pass1_ms, wp_vram_ms, wp_ram_ms, wp_disk_ms, tier_io_wait_ms_total(), wp_disk_bcs_ms, wp_disk_ccs_ms, wp_barrier_ms, wp_pass3_ms);
            std::fflush(stdout);
        }

        if (skip_logits) { rt->sync(); return -1; }
        rt->h2d(s_streams, h_streams + (size_t)(M_wide - 1) * 3ULL * (size_t)D,
                3ULL * (size_t)D * sizeof(uint16_t));
        rt->launch(k_wide_read_rmsnorm, 1, 1, 1, 256, 1, 1,
                   s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);
        return run_lm_head_and_argmax(s_x, 1, logits, false);
    }
    void init(const std::string& model_dir);
};

// ============================================================================================================
// NemoChonkModel Public Methods
// ============================================================================================================

NemoChonkValidateReport NemoChonkModel::validate(const std::string& model_dir) {
    NemoChonkConfig cfg = NemoChonkConfig::from_dir(model_dir);
    SafetensorsStore st;
    st.open_dir(model_dir);
    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st);
    const bool is_xf = (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
    if (is_xf) {
        if (cfg.exl3_mul1) throw std::runtime_error("NemoChonk: checkpoint cannot mix EXL3 and KroQ");
        cfg.kroq_v1 = true;
        const auto stage_layers = nc_exl3_stage_moe_layers(cfg, 0, cfg.num_blocks(), cfg.has_mtp);
        std::vector<std::string> moe_prefixes;
        for (const auto& sl : stage_layers) {
            if (nc_xefitq_has_linear(st, nc_exl3_expert_base(sl.hf_prefix, 0) + "w1")) {
                moe_prefixes.push_back(sl.hf_prefix);
            }
        }
        if (!moe_prefixes.empty()) {
            (void)nc_xefitq_expert_layouts(st, cfg, moe_prefixes);
        }
    }
    if (cfg.exl3_mul1 && !is_xf) nc_exl3_attach_dense(st, cfg);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    NemoChonkValidateReport rep;
    rep.schema = nemochonk_validate_schema(cfg, infos);
    if (cfg.exl3_mul1) {
        for (const auto& layer : nc_exl3_stage_moe_layers(cfg, 0, cfg.num_blocks(), rep.schema.has_mtp))
            (void)nc_exl3_expert_layout_for_layer(st, cfg, layer.hf_prefix);
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "nemochonk dim=%d blocks=%d (gdp=%d dsa=%d moe=%d dense=%d) E=%d topk=%d text=%.2fGiB mtp=%.2fGiB",
                  cfg.dim, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                  cfg.num_moe_layers, cfg.num_dense_ffn_layers, cfg.num_experts,
                  cfg.num_experts_per_tok, rep.schema.text_bytes / 1073741824.0,
                  rep.schema.mtp_bytes / 1073741824.0);
    rep.summary = buf;
    return rep;
}

namespace {

void load_moe_experts_or_disk(L0Runtime& rt, SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const NemoChonkConfig& cfg, const NemoChonkOptions& opt,
                              const std::string& prefix, MoeLayerWeights& moe, bool resident,
                              uint64_t& weight_vram_bytes) {
    const int E = cfg.num_experts;
    const int I = cfg.expert_hidden_dim;
    const int L = cfg.expert_latent_dim;
    const size_t w1_b = (size_t)I * (size_t)(L / 2);
    const size_t w1s_b = (size_t)I * (size_t)(L / 32);
    const size_t w2_b = (size_t)L * (size_t)(I / 2);
    const size_t w2s_b = (size_t)L * (size_t)(I / 32);
    const int ep_sz = std::max(opt.ep_size, opt.tp_size);
    const int ep_rk = (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank;

    moe.resident = resident;
    moe.local_E = dsv41_ep_local_count(E, ep_rk, ep_sz);
    moe.slot_map_dev = rt.alloc_device((size_t)E * sizeof(int32_t));
    weight_vram_bytes += (size_t)E * sizeof(int32_t);

    if (resident) {
        moe.w1_u8 = rt.alloc_device((size_t)moe.local_E * w1_b);
        moe.w1_sc_u8 = rt.alloc_device((size_t)moe.local_E * w1s_b);
        moe.w2_u8 = rt.alloc_device((size_t)moe.local_E * w2_b);
        moe.w2_sc_u8 = rt.alloc_device((size_t)moe.local_E * w2s_b);
        weight_vram_bytes += (size_t)moe.local_E * (w1_b + w1s_b + w2_b + w2s_b);

        std::vector<int32_t> smap((size_t)E, -1);
        for (int e = 0; e < E; ++e) {
            if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
            const int le = e / ep_sz;
            smap[(size_t)e] = le;
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            stream.upload(st, st.get(ep + "w1.weight"), static_cast<uint8_t*>(moe.w1_u8) + (size_t)le * w1_b);
            stream.upload(st, st.get(ep + "w1.weight_scale"), static_cast<uint8_t*>(moe.w1_sc_u8) + (size_t)le * w1s_b);
            stream.upload(st, st.get(ep + "w2.weight"), static_cast<uint8_t*>(moe.w2_u8) + (size_t)le * w2_b);
            stream.upload(st, st.get(ep + "w2.weight_scale"), static_cast<uint8_t*>(moe.w2_sc_u8) + (size_t)le * w2s_b);
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(moe.slot_map_dev, smap.data(), smap.size() * sizeof(int32_t));
        rt.sync();
    } else {
        moe.disk.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            const auto& tw1 = st.get(ep + "w1.weight");
            const auto& tw1s = st.get(ep + "w1.weight_scale");
            const auto& tw2 = st.get(ep + "w2.weight");
            const auto& tw2s = st.get(ep + "w2.weight_scale");
            moe.disk[(size_t)e] = {tw1.file_idx, tw1s.file_idx, tw2.file_idx, tw2s.file_idx,
                                   tw1.file_off, tw1s.file_off, tw2.file_off, tw2s.file_off};
        }
    }
}

} // namespace

void NemoChonkModel::Impl::x3_load_kernels() {
    ze_module_handle_t m256 = rt->load_module(opt.kernel_dir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    ze_module_handle_t m128 = rt->load_module(opt.kernel_dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    k_x3_rot = rt->get_kernel(m128, "exl3_moe_input_had128_bf16");
    x3_kernels.clear();
    const bool use_nc_small =
        rt->arch_tag_ == "bmg_g31" && cfg.expert_latent_dim == 768 && cfg.expert_hidden_dim == 4096 &&
        !env_flag_on("XE_NC_NO_X3_SMALL");
    for (const auto& kv : x3_layouts) {
        const NcExl3ExpertLayout& y = kv.second;
        X3KernelSet ks;
        ks.lay = y;
        if (y.variable()) {
            if (env_flag_on("XE_NC_NO_X3_SMALL") || env_flag_on("XE_NC_NO_X3_RAW_PRE") || env_flag_on("XE_NC_X3_I8_PRE"))
                nc_exl3_fail("variable expert rates require Nano decode and raw FP16 prefill");
            ks.nc_up = rt->get_kernel(m128, "exl3_mul1_moe_dec_mix_nc_up");
            ks.nc_down = rt->get_kernel(m128, "exl3_mul1_moe_dec_mix_nc_down");
            ks.nc_down_s1 = rt->get_kernel(m128, "exl3_mul1_moe_dec_mix_nc_down_s1");
            ks.nc_down_s4 = rt->get_kernel(m128, "exl3_mul1_moe_dec_mix_nc_down_s4");
            for (int p = 0; p < 2; ++p)
                ks.pre_raw[p] = rt->get_kernel(m256, "exl3_mul1_moe_pre_raw_t256_nc_mix");
            x3_kernels.emplace(kv.first, ks);
            continue;
        }
        const int bits[2] = {y.bits1, y.bits2};
        if (use_nc_small) {
            if (bits[0] == 6) ks.nc_up = decode_variant(m128, "exl3_mul1_moe_dec_b6_nc_up");
            if (bits[1] == 6) {
                ks.nc_down_s1 = decode_variant(m128, "exl3_mul1_moe_dec_b6_nc_down_s1");
                ks.nc_down = decode_variant(m128, "exl3_mul1_moe_dec_b6_nc_down");
                ks.nc_down_s4 = decode_variant(m128, "exl3_mul1_moe_dec_b6_nc_down_s4");
            }
        }
        for (int p = 0; p < 2; ++p) {
            ks.dec[p] = rt->get_kernel(m128, "exl3_mul1_moe_dec_b" + std::to_string(bits[p]));
            ks.pre[p] = rt->get_kernel(m256, "exl3_mul1_moe_pre_f16_b" + std::to_string(bits[p]));
            ks.pre_raw[p] = rt->try_get_kernel(m256, "exl3_mul1_moe_pre_raw_t256_b" + std::to_string(bits[p]));
            ks.pre_i8[p] = rt->try_get_kernel(m256, "exl3_mul1_moe_pre_i8_b" + std::to_string(bits[p]));
        }
        x3_kernels.emplace(kv.first, ks);
    }
    ze_module_handle_t glue = rt->load_module(opt.kernel_dir, "nemochonk_exl3_ops", "-cl-std=CL3.0");
    k_x3_plan_small = rt->try_get_kernel(glue, "nc_exl3_plan_small");
    k_x3_plan_m16 = rt->try_get_kernel(glue, "nc_exl3_plan_m16");
    k_x3_pair_slots = rt->try_get_kernel(glue, "nc_exl3_pair_slots");
    k_x3_expert_rot = rt->try_get_kernel(glue, "nc_exl3_expert_rot_f16");
    k_x3_expert_rot_wg = rt->get_kernel(glue, "nc_exl3_expert_rot_f16_wg");
    k_x3_expert_rot_asum = rt->try_get_kernel(glue, "nc_exl3_expert_rot_f16_asum");
    if (!x3_variable_rates.empty() && (!k_x3_expert_rot || !k_x3_expert_rot_asum))
        nc_exl3_fail("missing expert rotation kernels for variable-rate EXL3");
    k_x3_expert_rot_i8 = rt->try_get_kernel(glue, "nc_exl3_expert_rot_i8_g128");
    x3_wide_verify = !opt.dflash2_dir.empty() && opt.verify_rows > kNemoChonkRowChunk &&
                     cfg.num_experts_per_tok <= 16 && nc_dflash_default_on("XE_NC_DFLASH_WIDE") &&
                     !env_flag_on("XE_NC_NO_M16_KERNELS");
    if (x3_wide_verify || k_x3_plan_m16 != nullptr) {
        const int max_rows = std::max(opt.verify_rows, (k_x3_plan_m16 != nullptr) ? 16 : 0);
        x3_dec_pairs = std::max(kX3DecPairs, (max_rows * cfg.num_experts_per_tok + 15) & ~15);
        if (x3_wide_verify) {
            std::fprintf(stderr, "[nc-dflash2] grouped EXL3 verification up to %d rows (%d pair slots)\n",
                         opt.verify_rows, x3_dec_pairs);
        }
    }
    const size_t dec_b = 2ULL * x3_wave_ints() * 4;
    x3_dec_dev = rt->alloc_device(dec_b);
    x3_dec_pinned = static_cast<int32_t*>(rt->alloc_host_cached(dec_b, 4096));
    x3_dec_a = rt->alloc_device((size_t)x3_dec_pairs * (size_t)cfg.expert_latent_dim * 2);
}

// All local experts in VRAM, one slab per layer, addressed through slot_map_dev like resident MXFP4 experts.
// Double-buffered planar staging overlaps CPU packing of batch N+1 with 6 bulk H2D transfers of batch N.
static inline Exl3PackCacheLoc nc_exl3_open_pack_cache(const std::string& model_dir) {
    const Exl3PackCacheLoc loc = exl3_pack_cache_resolve(model_dir);
    if (loc.purged_legacy_bytes > 0) {
        std::printf("[nemochonk] EXL3 pack cache: removed %.2f GiB of legacy flat records from %s\n",
                    loc.purged_legacy_bytes / 1073741824.0, exl3_pack_cache_legacy_dir().c_str());
        std::fflush(stdout);
    }
    if (loc.persist) {
        std::printf("[nemochonk] EXL3 pack cache: %s (disk, cap %lld GiB)\n", loc.dir.c_str(),
                    env_int("XE_NC_EXL3_PACK_CACHE_GB", 64, 0, 4096));
    } else {
        std::printf("[nemochonk] EXL3 pack cache: persistence off (no disk directory; tmpfs/ramfs refused)\n");
    }
    std::fflush(stdout);
    return loc;
}

void NemoChonkModel::Impl::x3_load_experts_resident(SafetensorsStore& st, bool with_mtp) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int> owned = nc_exl3_owned_experts(cfg.num_experts, eff_ep_rank(), eff_ep_size());
    const int n = (int)owned.size();
    std::vector<int32_t> smap((size_t)cfg.num_experts, -1);
    for (int i = 0; i < n; ++i) smap[(size_t)owned[(size_t)i]] = i;
    constexpr int kBatch = 64;
    size_t max_rec = 1;
    for (const auto& kv : x3_layouts) max_rec = std::max(max_rec, kv.second.total());
    // Double-buffered planar staging: each bank holds kBatch experts in the 6-plane layout the bulk H2D below copies.
    struct Stage {
        L0Runtime* rt;
        uint8_t* p[2];
        ~Stage() {
            for (int b = 0; b < 2; ++b) {
                if (p[b]) rt->free_host(p[b]);
            }
        }
    } stage{rt, {static_cast<uint8_t*>(rt->alloc_host_cached((size_t)kBatch * max_rec, 4096)),
                 static_cast<uint8_t*>(rt->alloc_host_cached((size_t)kBatch * max_rec, 4096))}};
    L0Runtime::DmaUnwindGuard guard(*rt);
    const int n_thr = std::clamp((int)std::thread::hardware_concurrency(), 1, 16);
    const Exl3PackCacheLoc pack_cache = nc_exl3_open_pack_cache(model_dir);
    const std::string pack_cache_dir = pack_cache.dir;
    std::atomic<int> packed_count{0};
    const auto stage_layers = nc_exl3_stage_moe_layers(cfg, bb, be, with_mtp);
    const int total_experts = (int)stage_layers.size() * n;
    int bank = 0;
    bool pending_h2d = false;
    for (const auto& l : stage_layers) {
        const auto lt0 = std::chrono::steady_clock::now();
        const auto& y = x3_layouts.at(x3_layer_key.at(l.layer_tag));
        const size_t rec = y.total();
        const Exl3PackCacheGeom cache_geom = exl3_pack_cache_geom(y.w1, y.w1s, y.w2, y.w2s);
        const size_t w1s_tail = y.w1s - y.w1s_head;
        const size_t w2s_tail = y.w2s - y.w2s_head;
        const size_t off_w1 = 0;
        const size_t off_w1sh = off_w1 + (size_t)kBatch * y.w1;
        const size_t off_w1st = off_w1sh + (size_t)kBatch * y.w1s_head;
        const size_t off_w2 = off_w1st + (size_t)kBatch * w1s_tail;
        const size_t off_w2sh = off_w2 + (size_t)kBatch * y.w2;
        const size_t off_w2st = off_w2sh + (size_t)kBatch * y.w2s_head;
        MoeLayerWeights& m = (l.layer_tag == 9999) ? mtp.moe : blocks.at((size_t)(l.layer_tag - bb)).moe;
        m.resident = true;
        m.local_E = n;
        m.x3_lay = y;
        m.slot_map_dev = rt->alloc_device(smap.size() * sizeof(int32_t));
        m.w1_u8 = rt->alloc_device((size_t)n * y.w1);
        m.w1_sc_u8 = rt->alloc_device((size_t)n * y.w1s);
        m.w2_u8 = rt->alloc_device((size_t)n * y.w2);
        m.w2_sc_u8 = rt->alloc_device((size_t)n * y.w2s);
        weight_vram_bytes += (size_t)n * rec + smap.size() * sizeof(int32_t);
        rt->h2d(m.slot_map_dev, smap.data(), smap.size() * sizeof(int32_t)); // h2d-batch-synced
        auto put = [](void* dst, size_t off) { return static_cast<uint8_t*>(dst) + off; };
        const uint64_t layer_tag = l.layer_tag;
        for (int i0 = 0; i0 < n; i0 += kBatch) {
            const int cnt = std::min(kBatch, n - i0);
            uint8_t* sb = stage.p[bank];
            std::atomic<int> next{0};
            std::exception_ptr err;
            std::mutex mu;
            std::vector<std::thread> th;
            for (int t = 0; t < std::min(n_thr, cnt); ++t) {
                th.emplace_back([&] {
                    try {
                        std::vector<uint8_t> cslot(cache_geom.slot_bytes);
                        for (int k; (k = next.fetch_add(1)) < cnt;) {
                            const int e = owned[(size_t)(i0 + k)];
                            const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                            if (!exl3_pack_cache_load(pack_cache_dir, key, y.bits1, y.bits2, cslot.data(), cache_geom.slot_bytes)) {
                                std::memset(cslot.data(), 0, cache_geom.slot_bytes);
                                nc_exl3_pack_expert(st, cfg, nc_exl3_expert_base(l.hf_prefix, e),
                                                    cslot.data() + cache_geom.off[0], cslot.data() + cache_geom.off[1],
                                                    cslot.data() + cache_geom.off[2], cslot.data() + cache_geom.off[3],
                                                    y.bits1, y.bits2);
                                exl3_pack_cache_save(pack_cache_dir, key, y.bits1, y.bits2, cslot.data(), cache_geom.slot_bytes);
                            }
                            const uint8_t* cs = cslot.data();
                            std::memcpy(sb + off_w1 + (size_t)k * y.w1, cs + cache_geom.off[0], y.w1);
                            std::memcpy(sb + off_w1sh + (size_t)k * y.w1s_head, cs + cache_geom.off[1], y.w1s_head);
                            std::memcpy(sb + off_w1st + (size_t)k * w1s_tail, cs + cache_geom.off[1] + y.w1s_head, w1s_tail);
                            std::memcpy(sb + off_w2 + (size_t)k * y.w2, cs + cache_geom.off[2], y.w2);
                            std::memcpy(sb + off_w2sh + (size_t)k * y.w2s_head, cs + cache_geom.off[3], y.w2s_head);
                            std::memcpy(sb + off_w2st + (size_t)k * w2s_tail, cs + cache_geom.off[3] + y.w2s_head, w2s_tail);
                            packed_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!err) err = std::current_exception();
                    }
                });
            }
            for (auto& x : th) x.join();
            if (err) std::rethrow_exception(err);
            // Drain previous bank's H2D before submitting this bank so the previous bank is free for next iteration.
            if (pending_h2d) rt->sync();
            const size_t s0 = (size_t)i0;
            const size_t sc = (size_t)cnt;
            rt->h2d(put(m.w1_u8, s0 * y.w1), sb + off_w1, sc * y.w1); // h2d-batch-synced
            rt->h2d(put(m.w1_sc_u8, s0 * y.w1s_head), sb + off_w1sh, sc * y.w1s_head); // h2d-batch-synced
            rt->h2d(put(m.w1_sc_u8, (size_t)n * y.w1s_head + s0 * w1s_tail), sb + off_w1st, sc * w1s_tail); // h2d-batch-synced
            rt->h2d(put(m.w2_u8, s0 * y.w2), sb + off_w2, sc * y.w2); // h2d-batch-synced
            rt->h2d(put(m.w2_sc_u8, s0 * y.w2s_head), sb + off_w2sh, sc * y.w2s_head); // h2d-batch-synced
            rt->h2d(put(m.w2_sc_u8, (size_t)n * y.w2s_head + s0 * w2s_tail), sb + off_w2st, sc * w2s_tail); // h2d-batch-synced
            pending_h2d = true;
            bank ^= 1;
        }
        const auto lt1 = std::chrono::steady_clock::now();
        const double layer_s = std::chrono::duration<double>(lt1 - lt0).count();
        std::printf("[nemochonk] EXL3 layer %s packed: %d experts (%d/%d bits), %.1f s (%.1f s/layer est remaining)\n",
                    l.hf_prefix.c_str(), n, y.bits1, y.bits2, layer_s,
                    layer_s * (double)(total_experts / n - 1));
        std::fflush(stdout);
    }
    if (pending_h2d) rt->sync();
    const auto t1 = std::chrono::steady_clock::now();
    const double total_s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[nemochonk] EXL3 experts loaded (gpu%d): all %d per layer resident in VRAM, %.1f s total (%.3f s/expert)\n",
                opt.device, n, total_s, total_s / (double)total_experts);
    std::fflush(stdout);
}

// Fills both tiers: the hottest experts of the profile go to VRAM; without a profile the MTP experts, then the same expert
// ids of every layer, so each layer starts with an equal share.
void NemoChonkModel::Impl::x3_load_experts(SafetensorsStore& st, bool with_mtp) {
    const auto t0 = std::chrono::steady_clock::now();
    const int ep_sz = eff_ep_size();
    const int ep_rk = eff_ep_rank();
    const int local_E = dsv41_ep_local_count(cfg.num_experts, ep_rk, ep_sz);
    struct Src { uint64_t key; std::string base; uint32_t freq; uint32_t start = 0; NcExl3Rate rate{}; };
    std::unordered_map<uint64_t, uint32_t> prof;
    if (!opt.moe_hot_profile.empty()) {
        const std::string sp = nemochonk_hot_profile_stage_path(opt.moe_hot_profile, bb, be, ep_rk, ep_sz);
        for (const auto& en : nemochonk_load_hot_profile(sp, (uint32_t)cfg.dim, (uint32_t)cfg.num_experts, bb, be)) {
            prof[en.key] = en.freq;
        }
    }
    const auto layers = nc_exl3_stage_moe_layers(cfg, bb, be, with_mtp);
    auto prepare = [&](MoeLayerWeights& m, int layer_tag) {
        m.resident = false;
        m.local_E = local_E;
        m.disk.assign((size_t)cfg.num_experts, ExpertDiskLoc{});
        m.slot_map_dev = rt->alloc_device((size_t)cfg.num_experts * sizeof(int32_t));
        auto kit = x3_layer_key.find(layer_tag);
        auto lit = (kit == x3_layer_key.end()) ? x3_layouts.end() : x3_layouts.find(kit->second);
        if (lit == x3_layouts.end()) throw std::runtime_error("NemoChonk EXL3: missing layer layout");
        m.x3_lay = lit->second;
    };
    for (auto& b : blocks) if (b.spec.ffn == NemoChonkFfnKind::ShortcutMoe) prepare(b.moe, b.spec.block_idx);
    if (with_mtp) prepare(mtp.moe, 9999);

    const std::vector<int> owned = nc_exl3_owned_experts(cfg.num_experts, ep_rk, ep_sz);
    std::vector<Src> all;
    all.reserve(layers.size() * owned.size());
    auto add = [&](const NcExl3StageLayer& l, int e) {
        const uint64_t key = ExpertTierPool::make_key(l.layer_tag, e);
        const auto it = prof.find(key);
        all.push_back({key, nc_exl3_expert_base(l.hf_prefix, e), it == prof.end() ? 0u : it->second, 0});
    };
    const size_t first = (with_mtp && !layers.empty() && layers[0].layer_tag == 9999) ? 1 : 0;
    if (first == 1) for (int e : owned) add(layers[0], e);
    for (int e : owned) {
        for (size_t l = first; l < layers.size(); ++l) add(layers[l], e);
    }
    if (!prof.empty()) {
        std::stable_sort(all.begin(), all.end(), [](const Src& a, const Src& b) { return a.freq > b.freq; });
        // The profile starts with the weight of this many decode steps and its real proportions, so that a short excursion
        // to another topic does not push out the experts that matter over time. 0: every count is capped at 12.
        double steps = 2000.0, total = 0.0;
        if (const char* ev = std::getenv("XE_NC_PROFILE_STEPS")) steps = std::max(0, std::atoi(ev));
        for (const Src& s : all) if ((uint32_t)(s.key >> 32) != 9999u) total += s.freq;
        const double scale = total > 0.0
                                 ? steps * (double)(layers.size() - first) * ((double)cfg.num_experts_per_tok / (double)ep_sz) / total
                                 : 0.0;
        for (Src& s : all) {
            if (s.freq == 0) continue;
            s.start = scale > 0.0 ? std::max(1u, (uint32_t)std::min(1e9, s.freq * scale)) : std::min(s.freq, 12u);
            const int ltag = (int)(uint32_t)(s.key >> 32);
            auto kit = x3_layer_key.find(ltag);
            if (kit == x3_layer_key.end()) continue;
            auto pit = x3_tiers.find(kit->second);
            if (pit == x3_tiers.end() || !pit->second) continue;
            ExpertTierPool& pt = *pit->second;
            pt.freq_map[s.key] = s.start;
            pt.profile_counts[s.key] = {s.freq, s.start};
        }
    }
    // Group by native bit-pair. Each group has its own compact slot stride, LRU pool and kernel set.
    std::map<int, std::vector<Src>> groups;
    for (const Src& s : all) {
        const int ltag = (int)(uint32_t)(s.key >> 32);
        auto kit = x3_layer_key.find(ltag);
        if (kit != x3_layer_key.end()) groups[kit->second].push_back(s);
    }

    const int n_thr = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    auto parallel = [&](int n, auto&& fn) {
        std::atomic<int> next{0};
        std::exception_ptr err;
        std::mutex mu;
        std::vector<std::thread> th;
        for (int t = 0; t < std::min(n_thr, n); ++t) {
            th.emplace_back([&] {
                try {
                    for (int i; (i = next.fetch_add(1)) < n;) fn(i);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!err) err = std::current_exception();
                }
            });
        }
        for (auto& x : th) x.join();
        if (err) std::rethrow_exception(err);
    };
    const Exl3PackCacheLoc pack_cache = nc_exl3_open_pack_cache(model_dir);
    const std::string pack_cache_dir = pack_cache.dir;
    int tot_vram = 0, tot_ram = 0, tot_cold = 0;
    bool all_vram_all = true;
    for (auto& kv : groups) {
        auto& vec = kv.second;
        if (vec.empty()) continue;
        auto pit = x3_tiers.find(kv.first);
        auto lit = x3_layouts.find(kv.first);
        if (pit == x3_tiers.end() || !pit->second || lit == x3_layouts.end())
            throw std::runtime_error("NemoChonk EXL3: missing tier pool/layout for native bitrate group");
        ExpertTierPool& tier = *pit->second;
        const NcExl3ExpertLayout& y = lit->second;
        const size_t slot_bytes = tier.host_slot_bytes;
        const Exl3PackCacheGeom cache_geom = exl3_pack_cache_geom(y.w1, y.w1s, y.w2, y.w2s);
        if (cache_geom.slot_bytes != slot_bytes || tier.piece_off[3] + tier.piece_cap[3] != slot_bytes) {
            throw std::runtime_error("NemoChonk EXL3: host slot layout does not match the repacked expert record");
        }
        if (tier.stripe_cap <= 0)
            throw std::runtime_error("NemoChonk EXL3: no prefill stripe staging slots (fail-closed)");
        const int n_total = (int)vec.size();
        const int nv = std::min<int>(n_total, tier.main_slots);
        const int nh_needed = n_total - nv;
        all_vram_all = all_vram_all && (nv == n_total);
        const int keep_free = std::min(kNcExl3SpareHostSlots, std::max(0, tier.host_slots));
        const int nh = std::min(nh_needed, std::max(0, tier.host_slots - keep_free));
        const int n_cold = nh_needed - nh;
        tier.disk_overflow = (n_cold > 0);
        if (tier.variable) {
            if (n_cold) nc_exl3_fail("variable-rate experts cannot use fixed-stride disk slots");
            std::vector<NcExl3Rate> rates;
            for (auto& s : vec) {
                s.rate = nc_exl3_rate(st, cfg, s.base);
                rates.push_back(s.rate);
            }
            const auto order = tier.variable->source_order(rates);
            std::vector<Src> sorted;
            sorted.reserve(vec.size());
            for (const auto i : order) sorted.push_back(std::move(vec[i]));
            vec.swap(sorted);
        }
        std::atomic<int> packed_count{0};
        auto pack = [&](const Src& s, uint8_t* slot) {
            const uint64_t key = s.key;
            if (tier.variable) {
                NcExl3VariablePool::pack(st, cfg, s.base, slot, s.rate);
            } else if (!exl3_pack_cache_load(pack_cache_dir, key, y.bits1, y.bits2, slot, slot_bytes)) {
                std::memset(slot, 0, slot_bytes);
                nc_exl3_pack_expert(st, cfg, s.base, slot + tier.piece_off[0], slot + tier.piece_off[1],
                                    slot + tier.piece_off[2], slot + tier.piece_off[3], y.bits1, y.bits2);
                exl3_pack_cache_save(pack_cache_dir, key, y.bits1, y.bits2, slot, slot_bytes);
            }
            const int done = packed_count.fetch_add(1, std::memory_order_relaxed) + 1;
            if (done % 256 == 0) {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - t0).count();
                const double rate = done / std::max(1e-9, elapsed);
                if (y.variable())
                    std::printf("[nemochonk] EXL3 per-expert load/pack progress: %d/%d experts (%.0f experts/s)\n",
                                done, n_total, rate);
                else
                    std::printf("[nemochonk] EXL3 native b%d/%d load/pack progress: %d/%d experts (%.0f experts/s)\n",
                                y.bits1, y.bits2, done, n_total, rate);
                std::fflush(stdout);
            }
        };
        const int cap = tier.stripe_cap;
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            const bool dbl = (tier.prefill_stage[1] != nullptr);
            int bank = 0;
            bool pending_h2d = false;
            for (int i0 = 0; i0 < nv; i0 += cap) {
                const int n = std::min(cap, nv - i0);
                uint8_t* stage = tier.prefill_stage[bank];
                parallel(n, [&](int k) { pack(vec[(size_t)(i0 + k)], stage + (size_t)k * slot_bytes); });
                if (dbl && pending_h2d) rt->sync();
                for (int k = 0; k < n; ++k) {
                    const uint64_t key = vec[(size_t)(i0 + k)].key;
                    tier.h2d_expert_padded(*rt, i0 + k, stage + (size_t)k * slot_bytes, ExpertTierPool::PieceHeads{{0, 0, 0, 0}}, false);
                    auto& lru = tier.main_lru(i0 + k);
                    lru.push_back(key);
                    tier.vram_map[key] = {i0 + k, std::prev(lru.end())};
                    tier.slot_owner[(size_t)(i0 + k)] = key;
                }
                if (!dbl) {
                    rt->sync();
                } else {
                    pending_h2d = true;
                    bank ^= 1;
                }
            }
            if (pending_h2d) rt->sync();
        }
        std::vector<int> hs((size_t)nh);
        for (int k = 0; k < nh; ++k) {
            hs[(size_t)k] = tier.free_host_slots.back();
            tier.free_host_slots.pop_back();
            tier.host_slot_heads[(size_t)hs[(size_t)k]] = {{0, 0, 0, 0}};
        }
        parallel(nh, [&](int k) { pack(vec[(size_t)(nv + k)], tier.host_slot_ptr(hs[(size_t)k])); });
        for (int k = 0; k < nh; ++k) {
            const uint64_t key = vec[(size_t)(nv + k)].key;
            tier.host_lru.push_back(key);
            tier.host_map[key] = {hs[(size_t)k], std::prev(tier.host_lru.end())};
        }
        if (n_cold > 0 && pack_cache_dir.empty()) {
            throw std::runtime_error(
                "NemoChonk EXL3: NVMe expert overflow needs a disk pack cache; set XE_NC_EXL3_PACK_CACHE_DIR to a non-tmpfs directory");
        }
        if (n_cold > 0) {
            // Ensure every cold expert has a canonical padded repacked record on disk before streaming it.
            parallel(n_cold, [&](int k) {
                thread_local std::vector<uint8_t> scratch;
                if (scratch.size() != slot_bytes) scratch.resize(slot_bytes);
                pack(vec[(size_t)(nv + nh + k)], scratch.data());
            });
        }
        // Register a cache-file fd pair for every expert when this group may evict to NVMe.
        if (n_cold > 0) {
            for (size_t i = 0; i < vec.size(); ++i) {
                const uint64_t key = vec[i].key;
                const int tag = (int)(key >> 32);
                const int e = (int)(uint32_t)key;
                const std::string path = exl3_pack_cache_path(pack_cache_dir, key, y.bits1, y.bits2);
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("NemoChonk EXL3: cannot open NVMe expert cache " + path);
                const int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
                const uint32_t fidx = (uint32_t)tier.shard_fds.size();
                tier.shard_fds.push_back(fd);
                tier.shard_direct_fds.push_back(dfd);
                MoeLayerWeights& m = (tag == 9999) ? mtp.moe : blocks.at((size_t)(tag - bb)).moe;
                m.disk[(size_t)e] = {fidx, fidx, fidx, fidx,
                                     (uint64_t)tier.piece_off[0], (uint64_t)tier.piece_off[1],
                                     (uint64_t)tier.piece_off[2], (uint64_t)tier.piece_off[3]};
            }
        }
        if (y.variable())
            std::printf("[nemochonk] EXL3 per-expert: %d in VRAM, %d in RAM, no disk tier\n", nv, nh);
        else
            std::printf("[nemochonk] EXL3 native b%d/%d: %d in VRAM (%d slots), %d in RAM (%d slots), %d on NVMe, %.2f MiB/expert\n",
                        y.bits1, y.bits2, nv, tier.num_slots, nh, tier.host_slots, n_cold, y.total() / 1048576.0);
        std::fflush(stdout);
        tot_vram += nv; tot_ram += nh; tot_cold += n_cold;
    }
    if (tp_size() == 1 && !env_flag_on("XE_NC_NO_DROP_PAGES") && !env_flag_on("XE_NC_KEEP_PAGES")) st.drop_pages();
    tier_all_vram = all_vram_all && (tot_vram + tot_ram + tot_cold > 0);
    std::printf("[nemochonk] EXL3 experts loaded: %d in VRAM, %d in RAM, %d on NVMe, %s, %.1f s\n", tot_vram, tot_ram, tot_cold,
                prof.empty() ? "no usage profile" : "placed by usage profile",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
}

void NemoChonkModel::Impl::init(const std::string& model_dir) {
    auto& d = *this;
    d.model_dir = model_dir;
    L0Runtime& rt = *d.rt;
    const auto& cfg = d.cfg;
    const auto& opt = d.opt;
    const int tp = d.tp_size();
    const int tr = d.tp_rank();
    if (opt.verify_rows < 1 || opt.verify_rows > kMaxVerify)
        throw std::runtime_error("NemoChonk: verify_rows must be in 1..16");
    const bool valid_ext_tp = (tp == 1 && opt.ep_size <= 1) || (tp == 2 && opt.ep_size == 2);
    if (opt.verify_rows > GdpWeights::kVerifySnapCap &&
        (!opt.rollback || opt.slots != 1 || !valid_ext_tp || d.bb != 0 || d.be != cfg.num_blocks()))
        throw std::runtime_error("NemoChonk: extended verification requires rollback and one sequence on 1x GPU or --tp 2");
    if (tp > 1) {
        if (tp != 2 || (cfg.gdp_n_v_heads % tp) != 0 || (cfg.n_heads % tp) != 0 ||
            (cfg.hidden_dim % tp) != 0 || (cfg.expert_hidden_dim % tp) != 0 ||
            (cfg.expert_latent_dim % tp) != 0 || (cfg.vocab_size % tp) != 0) {
            throw std::runtime_error("NemoChonk: fail-closed --tp " + std::to_string(tp) +
                                     " requires tp==2 and even model dimensions");
        }
    }

    if (opt.slots > 1) {
        NcSlotsConfig sc;
        sc.slots = opt.slots;
        sc.tp_size = d.tp_size();
        sc.ep_size = (opt.tp_size > 1) ? 1 : opt.ep_size;
        sc.block_begin = d.bb;
        sc.block_end = d.be;
        sc.num_blocks = cfg.num_blocks();
        const std::string why = nc_slots_config_error(sc);
        if (!why.empty()) throw std::runtime_error(why);
    }

    // 1. Load 0-spill Xe2 kernel packs (256-GRF for XMX GEMM/Attn, 128-GRF for decode/elementwise/GDP/DSA/MoE/TP2)
    d.mod256 = rt.load_module(opt.kernel_dir, "nemochonk_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.mod128 = rt.load_module(opt.kernel_dir, "nemochonk_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY");
    d.mod_xe2 = rt.load_module(opt.kernel_dir, "xe2_ops",
                               "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.k_topk_s1 = rt.get_kernel(d.mod_xe2, "topk_f32_stage1");
    d.k_topk_s2 = rt.get_kernel(d.mod_xe2, "topk_f32_stage2");
    d.k_mass_s1 = rt.get_kernel(d.mod_xe2, "logit_mass_f32_stage1");
    d.k_mass_s2 = rt.get_kernel(d.mod_xe2, "logit_mass_f32_stage2");

    d.k_wide_init = rt.get_kernel(d.mod128, "nc_wide_init_bf16");
    d.k_wide_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read_rmsnorm_bf16");
    d.k_wide_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read2_rmsnorm_bf16");
    d.k_wide_write = rt.get_kernel(d.mod128, "nc_wide_write_bf16");
    d.k_wide_write_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_write_read_rmsnorm_bf16");
    d.k_wide_write_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_write_read2_rmsnorm_bf16");
    d.k_rmsnorm = rt.get_kernel(d.mod128, "nc_rmsnorm_bf16");
    d.k_layernorm = rt.get_kernel(d.mod128, "nc_layernorm_bf16");
    d.k_mtp_concat_rmsnorm = rt.get_kernel(d.mod128, "nc_mtp_concat_rmsnorm_bf16");
    d.k_bf16_xmx_gemm = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm");
    d.k_bf16_xmx_gemm_nt = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm_nt");
    d.k_bf16_xmx_gemm_nt_f32 = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm_nt_f32");
    d.k_bf16_transpose_t = rt.get_kernel(d.mod256, "nc_bf16_transpose_t");
    d.k_fp8_xmx_gemm = rt.get_kernel(d.mod256, "nc_fp8_xmx_gemm");
    d.k_fp8_dequant_bf16 = rt.get_kernel(d.mod256, "nc_fp8_dequant_bf16");
    d.k_fp8_dequant_bf16_t = rt.get_kernel(d.mod256, "nc_fp8_dequant_bf16_t");
    d.k_act_bf16_to_i8_g128 = rt.try_get_kernel(d.mod256, "nc_act_bf16_to_i8_g128");
    d.k_fp8_dequant_i8_g128_t = rt.try_get_kernel(d.mod256, "nc_fp8_dequant_i8_g128_t");
    d.k_i8_xmx_gemm_nt_g128 = rt.try_get_kernel(d.mod256, "nc_i8_xmx_gemm_nt_g128");
    d.k_moe_gather_bf16 = rt.get_kernel(d.mod256, "nc_moe_gather_bf16");
    d.k_moe_gather_bf16_dyn = rt.get_kernel(d.mod256, "nc_moe_gather_bf16_dyn");
    d.k_bf16_gemv = rt.get_kernel(d.mod128, "nc_bf16_gemv_bf16");
    d.k_bf16_narrow_gemv_f32 = rt.get_kernel(d.mod128, "nc_bf16_narrow_gemv_f32");
    d.k_i8_row_gemv = rt.get_kernel(d.mod128, "nc_i8_row_gemv");
    d.k_q4_0_gemv = rt.get_kernel(d.mod128, "nc_q4_0_gemv_f32");
    d.k_fp8_gemv = rt.get_kernel(d.mod128, "nc_fp8_u8_gemv_bf16");
    if (!env_flag_on("XE_NC_NO_FP8_FULL")) {
        d.k_fp8_full[1] = d.decode_variant(d.mod128, "nc_fp8_u8_gemv_bf16_full_m1");
        d.k_fp8_full[2] = d.decode_variant(d.mod128, "nc_fp8_u8_gemv_bf16_full_m2");
        d.k_fp8_full[3] = d.decode_variant(d.mod128, "nc_fp8_u8_gemv_bf16_full_m3");
        d.k_fp8_full[4] = d.decode_variant(d.mod128, "nc_fp8_u8_gemv_bf16_full_m4");
    }
    d.k_fp8_narrow_gemv = rt.get_kernel(d.mod128, "nc_fp8_narrow_gemv_bf16");
    d.k_fp8_smallk_gemv = rt.get_kernel(d.mod128, "nc_fp8_smallk_gemv_bf16");
    d.k_bf16_gemv_m16 = rt.try_get_kernel(d.mod128, "nc_bf16_gemv_bf16_m16");
    d.k_bf16_narrow_gemv_f32_m16 = rt.try_get_kernel(d.mod128, "nc_bf16_narrow_gemv_f32_m16");
    d.k_i8_row_gemv_m16 = rt.try_get_kernel(d.mod128, "nc_i8_row_gemv_m16");
    d.k_fp8_gemv_m16 = rt.try_get_kernel(d.mod128, "nc_fp8_u8_gemv_bf16_m16");
    if (nc_dflash_default_on("XE_NC_DFLASH_PAIR8") && !env_flag_on("XE_NC_NO_FP8_PAIR8")) {
        d.k_fp8_pair8 = rt.try_get_kernel(d.mod128, "nc_fp8_u8_gemv_bf16_pair8");
        if (!opt.dflash2_dir.empty()) {
            std::fprintf(stderr, "[nc-dflash2] paired FP8 GEMV: %s\n", d.k_fp8_pair8 ? "enabled" : "not in pack");
        }
    }
    d.k_fp8_narrow_gemv_m16 = rt.try_get_kernel(d.mod128, "nc_fp8_narrow_gemv_bf16_m16");
    d.k_fp8_smallk_gemv_m16 = rt.try_get_kernel(d.mod128, "nc_fp8_smallk_gemv_bf16_m16");
    d.k_moe_group_m16 = rt.try_get_kernel(d.mod128, "nc_moe_group_m16");
    d.k_clamped_relu2 = rt.get_kernel(d.mod128, "nc_clamped_relu2_bf16");
    d.k_gdp_conv_silu = rt.get_kernel(d.mod128, "nc_gdp_conv_silu_bf16");
    d.k_gdp_conv_silu_prefill = rt.get_kernel(d.mod128, "nc_gdp_conv_silu_prefill_bf16");
    d.k_gdp_conv_commit_ring = rt.get_kernel(d.mod128, "nc_gdp_conv_commit_ring_bf16");
    d.k_gdp_recur_h3 = rt.get_kernel(d.mod128, "nc_gdp_recur_h3_bf16");
    d.k_gdp_conv_ring_dev = rt.get_kernel(d.mod128, "nc_gdp_conv_ring_dev_bf16");
    d.k_gdp_recur_ring_dev = rt.get_kernel(d.mod128, "nc_gdp_recur_ring_dev_bf16");
    d.k_gdp_wy_prep_c16 = rt.get_kernel(d.mod256, "nc_gdp_wy_prep_c16");
    d.k_gdp_wy_recur_c16 = rt.get_kernel(d.mod256, "nc_gdp_wy_recur_c16");
    d.k_gdp_gated_rmsnorm = rt.get_kernel(d.mod128, "nc_gdp_gated_rmsnorm_bf16");
    d.k_router_topk = rt.get_kernel(d.mod128, "nc_router_sigmoid_topk_f32");
    d.k_moe_w1_relu2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_relu2_bf16");
    d.k_moe_w2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_bf16");
    d.k_moe_group_small_m = rt.get_kernel(d.mod128, "nc_moe_group_small_m");
    d.k_moe_group_prefill_plan = rt.get_kernel(d.mod256, "nc_moe_group_prefill_plan");
    d.k_moe_w1_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_small_grouped");
    d.k_moe_w2_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_small_grouped");
    d.k_moe_w1_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_bf16");
    d.k_moe_w2_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_bf16");
    d.k_moe_w1_grouped_dyn = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_dyn");
    d.k_moe_w2_grouped_dyn = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_dyn");
    d.k_moe_w2_grouped_accum_f32 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_accum_f32");
    d.k_moe_gather_i8_g32 = rt.get_kernel(d.mod256, "nc_moe_gather_i8_g32");
    d.k_moe_w1_grouped_i8 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_i8");
    d.k_moe_w2_grouped_i8 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_i8");
    d.k_moe_w2_grouped_i8_accum_f32 = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_i8_accum_f32");
    d.k_lat_f32_to_rmsnorm = rt.get_kernel(d.mod256, "nc_lat_f32_to_rmsnorm_bf16");
    d.k_moe_reduce_rmsnorm = rt.get_kernel(d.mod128, "nc_moe_latent_reduce_rmsnorm_bf16");
    d.k_ep2_latent_sum_rmsnorm = rt.get_kernel(d.mod128, "nc_ep2_latent_sum_rmsnorm_bf16");
    d.k_dsa_kv_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_fp8");
    d.k_dsa_kv_store_bf16 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_bf16");
    d.k_dsa_idx_k_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_k_store_fp8");
    d.k_dsa_idx_q_quant_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_q_quant_fp8");
    d.k_dsa_idx_score_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_score_fp8");
    d.k_dsa_idx_score_fp8_bm = d.decode_variant(d.mod128, "nc_dsa_idx_score_fp8_bm");
    if (!env_flag_on("XE_NC_NO_IDX_REUSE")) {
        d.k_dsa_idx_score_pair = d.decode_variant(d.mod128, "nc_dsa_idx_score_fp8_rows2");
        d.k_dsa_idx_score_triple = d.decode_variant(d.mod128, "nc_dsa_idx_score_fp8_rows3");
        if (opt.slots > 1) d.k_dsa_idx_score_pair_slots = d.decode_variant(d.mod128, "nc_dsa_idx_score_fp8_rows2_slots");
    }
    d.k_dsa_idx_score_fp8_xmx = rt.get_kernel(d.mod256, "nc_dsa_idx_score_fp8_xmx");
    d.k_dsa_idx_score_fp8_xmx_bm = rt.try_get_kernel(d.mod256, "nc_dsa_idx_score_fp8_xmx_bm");
    d.k_dsa_topk_sorted = rt.get_kernel(d.mod128, "nc_dsa_topk_sorted");
    d.k_dsa_topk_blockmax = rt.try_get_kernel(d.mod256, "nc_dsa_topk_blockmax");
    d.k_dsa_topk_blockmax_dec = rt.try_get_kernel(d.mod128, "nc_dsa_topk_blockmax");
    if (opt.slots > 1) {
        d.k_gdp_conv_silu_slots = rt.try_get_kernel(d.mod128, "nc_gdp_conv_silu_slots_bf16");
        d.k_gdp_recur_h3_slots = rt.try_get_kernel(d.mod128, "nc_gdp_recur_h3_slots_bf16");
        d.k_gdp_conv_pair = d.decode_variant(d.mod128, "nc_gdp_conv_pair_bf16");
        d.k_gdp_recur_pair = d.decode_variant(d.mod128, "nc_gdp_recur_h3_pair_bf16");
        d.k_dsa_kv_store_fp8_slots = rt.try_get_kernel(d.mod128, "nc_dsa_kv_store_fp8_slots");
        d.k_dsa_idx_k_store_fp8_slots = rt.try_get_kernel(d.mod128, "nc_dsa_idx_k_store_fp8_slots");
        d.k_dsa_idx_score_fp8_slots = rt.try_get_kernel(d.mod128, "nc_dsa_idx_score_fp8_slots");
        d.k_dsa_topk_sorted_slots = rt.try_get_kernel(d.mod128, "nc_dsa_topk_sorted_slots");
        d.k_dsa_attn_fp8_splitk_slots = rt.try_get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_splitk_slots");
        if (!d.have_slot_kernels() && !env_flag_on("XE_NC_SLOTS_PER_ROW")) {
            throw std::runtime_error("NemoChonk: several slots need the *_slots kernels of nemochonk_ops_decode128 "
                                     "(install the matching kernel pack, or XE_NC_SLOTS_PER_ROW=1 for the per-slot path)");
        }
        // They read every slot's state through the pointer table: those allocations are not kernel arguments.
        const ze_kernel_indirect_access_flags_t slot_ind = ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
                                                           ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                                                           ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
        for (ze_kernel_handle_t sk : {d.k_gdp_conv_silu_slots, d.k_gdp_recur_h3_slots, d.k_dsa_kv_store_fp8_slots,
                                      d.k_dsa_idx_k_store_fp8_slots, d.k_dsa_idx_score_fp8_slots,
                                      d.k_dsa_idx_score_pair_slots, d.k_dsa_attn_fp8_splitk_slots}) {
            if (sk) ze_check(zeKernelSetIndirectAccess(sk, slot_ind), "zeKernelSetIndirectAccess(nc_slots)");
        }
    }
    d.k_dsa_topk_hist_wg = rt.get_kernel(d.mod128, "nc_dsa_topk_hist_wg");
    d.k_dsa_topk_pick = rt.get_kernel(d.mod128, "nc_dsa_topk_pick");
    d.k_dsa_topk_wg_count = rt.get_kernel(d.mod128, "nc_dsa_topk_wg_count");
    d.k_dsa_topk_wg_scatter = rt.get_kernel(d.mod128, "nc_dsa_topk_wg_scatter");
    d.k_dsa_attn_fp8 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_bf16");
    d.k_dsa_attn_fp8_xmx = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill");
    d.k_dsa_attn_fp8_xmx_v2 = rt.try_get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill_v2");
    d.k_dsa_attn_fp8_xmx_m4 = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill_m4");
    d.k_dsa_kv_dequant_bf16 = rt.get_kernel(d.mod256, "nc_dsa_kv_dequant_fp8_to_bf16");
    d.k_dsa_attn_bf16_xmx_m4 = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_bf16_xmx_prefill_m4");
    d.k_dsa_attn_bf16_xmx = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_bf16_xmx_prefill");
    d.k_dsa_attn_bf16 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_bf16");
    d.k_dsa_attn_fp8_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_splitk");
    d.k_dsa_attn_bf16_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_splitk");
    d.k_dsa_splitk_reduce = rt.get_kernel(d.mod128, "nc_dsa_mqa_splitk_reduce");
    // Every KV kernel takes the 128-row block stride (nc_kv_off) as its last argument. A kernel pack built before it
    // would fail at the first DSA launch: refuse it at load.
    for (const auto& [k, n_args, name] : {std::tuple<ze_kernel_handle_t, uint32_t, const char*>{
                                              d.k_dsa_kv_store_fp8, 10u, "nc_dsa_kv_store_fp8"},
                                          {d.k_dsa_kv_dequant_bf16, 4u, "nc_dsa_kv_dequant_fp8_to_bf16"}}) {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &kp), "zeKernelGetProperties(nc_dsa)");
        if (kp.numKernelArgs != n_args) {
            throw std::runtime_error(std::string("NemoChonk: kernel ") + name + " of an older kernel pack (" +
                                     std::to_string(kp.numKernelArgs) + " arguments, " + std::to_string(n_args) +
                                     " expected): install the matching kernel pack");
        }
    }
    d.k_add_bf16 = rt.get_kernel(d.mod128, "nc_add_bf16");
    d.k_argmax_s1 = rt.get_kernel(d.mod128, "nc_argmax_f32_s1");
    d.k_argmax_s2 = rt.get_kernel(d.mod128, "nc_argmax_f32_s2");
    d.k_argmax_s2_val = rt.get_kernel(d.mod128, "nc_argmax_f32_s2_val");
    d.k_minp_gather = rt.get_kernel(d.mod128, "nc_minp_gather_f32");
    d.k_tp2_ar_bf16 = rt.get_kernel(d.mod128, "nc_tp2_ar_bf16");
    d.k_tp2_ar_add_bf16 = rt.get_kernel(d.mod128, "nc_tp2_ar_add_bf16");
    d.k_tp2_ar_latent_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_latent_rmsnorm");
    d.k_tp2_moe_reduce_ar_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_moe_reduce_ar_rmsnorm");
    d.k_tp2_ar_wide_write_read_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_wide_write_read_rmsnorm_bf16");
    d.k_tp2_ar_wide_write_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_wide_write_read2_rmsnorm_bf16");
    d.k_tp2_ar_mix_moe_wide_read = rt.get_kernel(d.mod128, "nc_tp2_ar_mix_moe_wide_read_bf16");
    d.k_wide_write_ar_i8_read = rt.get_kernel(d.mod256, "nc_wide_write_ar_i8_read_rmsnorm_bf16");
    d.k_wide_write_ar_i8_read2 = rt.get_kernel(d.mod256, "nc_wide_write_ar_i8_read2_rmsnorm_bf16");
    d.k_tp2_ar_pack_i8_p2p = rt.get_kernel(d.mod256, "nc_tp2_ar_pack_i8_p2p");
    d.k_tp2_ar_unpack_add_i8 = rt.get_kernel(d.mod256, "nc_tp2_ar_unpack_add_i8");
    d.k_ep2_ar_pack_i8_p2p = rt.get_kernel(d.mod256, "nc_ep2_ar_pack_i8_p2p");
    d.k_ep2_ar_unpack_rmsnorm_i8 = rt.get_kernel(d.mod256, "nc_ep2_ar_unpack_rmsnorm_i8");
    d.k_tp2_barrier_peer = rt.get_kernel(d.mod128, "nc_tp2_barrier_peer");
    d.k_tp2_reduce_bf16 = rt.get_kernel(d.mod128, "nc_tp2_reduce_bf16");
    const ze_kernel_indirect_access_flags_t ind_flags =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t pk : {d.k_tp2_ar_bf16, d.k_tp2_ar_add_bf16, d.k_tp2_ar_latent_rmsnorm,
                                  d.k_tp2_moe_reduce_ar_rmsnorm, d.k_tp2_ar_wide_write_read_rmsnorm,
                                  d.k_tp2_ar_wide_write_read2_rmsnorm, d.k_tp2_ar_mix_moe_wide_read, d.k_tp2_barrier_peer}) {
        ze_check(zeKernelSetIndirectAccess(pk, ind_flags), "zeKernelSetIndirectAccess(nc_tp2)");
    }

    // 2. Open safetensors & validate schema fail-closed
    SafetensorsStore st;
    st.open_dir(model_dir);
    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st);
    d.xefitq = (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
    if (d.xefitq) {
        if (d.cfg.exl3_mul1) throw std::runtime_error("NemoChonk: checkpoint cannot mix EXL3 and KroQ");
        d.cfg.kroq_v1 = true;
        d.xefitq_state_ = std::make_unique<XeFitqV4EngineState>();
        d.xefitq_state_->info.detect = xf_det;
        d.xefitq_state_->info.num_layers = cfg.num_blocks();
        d.xefitq_state_->info.layer_start = d.bb;
        d.xefitq_state_->info.layer_end = d.be;
        d.xefitq_state_->info.tp_rank = d.tp_rank();
        d.xefitq_state_->info.tp_world = d.tp_size();
        d.xefitq_state_->env = read_xefitq_v4_env_flags();
        d.xefitq_kernels_.try_load(rt, opt.kernel_dir);
        d.xefitq_kernels_.require_loaded("nemochonk");
        const size_t max_k = static_cast<size_t>(std::max({cfg.dim, cfg.hidden_dim, cfg.expert_hidden_dim,
                                                           cfg.n_heads * cfg.head_dim, cfg.gdp_out_dim()}));
        constexpr size_t kXfStripRows = 256u;
        d.xf_h16_bytes_ = kXfStripRows * max_k * sizeof(uint16_t);
        d.xf_a8_bytes_ = kXfStripRows * max_k;
        d.xf_sx_bytes_ = kXfStripRows * std::max<size_t>(1u, max_k / 128u) * sizeof(float);
        d.xf_strip_bytes_ = (12u << 20);
        d.xf_h16_ = rt.alloc_device(d.xf_h16_bytes_, 64);
        d.xf_a8_ = rt.alloc_device(d.xf_a8_bytes_, 64);
        d.xf_sx_ = rt.alloc_device(d.xf_sx_bytes_, 64);
        d.xf_strip_ = rt.alloc_device(d.xf_strip_bytes_, 64);
    }
    if (cfg.exl3_mul1 && !d.xefitq) nc_exl3_attach_dense(st, cfg);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    const NemoChonkSchemaReport rep = nemochonk_validate_schema(cfg, infos);
    SafetensorsStore::H2DStream stream(rt);

    // 3. Resolve FP8 dense mode (XE_NC_FP8_DENSE=0 forces BF16, =1 forces FP8 on qscale_weight layers, unset = auto)
    const char* fp8_env = std::getenv("XE_NC_FP8_DENSE");
    if (fp8_env && *fp8_env) {
        d.using_fp8_dense = (std::string(fp8_env) != "0" && std::string(fp8_env) != "off");
    } else {
        // Consolidated EXL3 lacks checkpoint FP8 scales. Keep expanded BF16 values
        // unless the user explicitly requests an extra FP8 conversion.
        d.using_fp8_dense = opt.use_fp8_dense && !cfg.consolidated_exl3;
    }

    const bool is_first = (d.bb == 0);
    const bool is_last = (d.be == cfg.num_blocks());
    const bool load_mtp = is_last && rep.has_mtp && !opt.mtp_disable;

    // 4. Keep tok_embeddings in shared host RAM across stages (saves 2.75 GiB RAM on Flash 422B --tp 2!)
    if (is_first || load_mtp) {
        d.tok_emb_host_ptr = load_shared_tok_emb_host(model_dir, st, stream, (size_t)cfg.vocab_size * (size_t)cfg.dim);
    }

    // 5. Final norm + lm_head on last stage (vocab-sharded across both GPUs in --tp 2; rank 0 only in --ep 2!)
    // Default W8A16 per-row INT8 lm_head (0.75 GiB total / 0.375 GiB per GPU in --tp 2); set XE_NC_BF16_HEAD=1 for BF16.
    // On resident Nano models (dim <= 4096) with MTP enabled, also build a 226 MiB Q4_0 group-32 MTP-only shadow head
    // (-1.0 ms/round across 3 MTP draft steps with 100% target ndiff=0!).
    if (is_last) {
        d.final_read_logit = d.upload_tensor(st, stream, "wide_residual_readout.read_logit");
        d.final_norm_w = d.upload_tensor(st, stream, "norm.weight");
        if (tp > 1 || opt.ep_size == 1 || opt.ep_rank == 0) {
            const bool bf16_head = env_flag_on("XE_NC_BF16_HEAD");
            const int v0 = d.vocab_off();
            const int vc = d.local_vocab();
            DevLinear* q4_mtp = (!bf16_head && load_mtp && cfg.dim <= 4096 && tp > 1 && !env_flag_on("XE_NC_NO_MTP_Q4_HEAD"))
                                    ? &d.lm_head_mtp_i4 : nullptr;
            const bool exl3_head = cfg.exl3_mul1 && !bf16_head && tp <= 2 && !env_flag_on("XE_NC_HEAD_I8");
            const bool kroq_head = d.xefitq && nc_xefitq_has_linear(st, "output");
            d.lm_head = exl3_head ? d.upload_exl3_head(st, cfg.consolidated_exl3 ? "output" : "lm_head", v0, vc)
                        : (kroq_head || bf16_head) ? d.upload_linear_sharded(st, stream, "output", /*allow_fp8=*/false, v0, vc, 0, cfg.dim)
                                   : d.upload_i8_row_linear_sharded(st, stream, "output", v0, vc, q4_mtp);
        }
    }

    // 6. Upload non-routed block weights (sharded in --tp 2!) + allocate GDP states & DSA KV/indexer caches
    const int Hv_loc = d.local_gdp_hv();
    const int QKV_loc = d.local_gdp_qkv();
    const int GO_loc = d.local_gdp_out();
    const int H_loc = d.local_dsa_heads();
    const int HD_loc = d.local_hd();
    const int I_sh = d.local_shared_i();
    const int L_loc = d.local_lat_k();

    d.kv_pool_init(load_mtp);
    d.blocks.resize((size_t)(d.be - d.bb));
    int stage_moe_layers = 0;
    const char* fp8_all_env = std::getenv("XE_NC_FP8_ALL");
    const bool fp8_all = (fp8_all_env == nullptr || !*fp8_all_env)
                             ? true
                             : (std::string(fp8_all_env) != "0" && std::string(fp8_all_env) != "off");
    const bool fp8_large_dense = d.using_fp8_dense && fp8_all;
    for (int bi = d.bb; bi < d.be; ++bi) {
        const auto& sp = cfg.blocks[(size_t)bi];
        auto& b = d.blocks[(size_t)(bi - d.bb)];
        b.spec = sp;
        const std::string mp = "layers." + std::to_string(sp.mixer_sublayer) + ".";
        b.attn_read_logit = d.upload_tensor(st, stream, mp + "attention_connection.reader.read_logit");
        b.attn_write_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.write_logit");
        b.attn_ret_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.discount.retention_logit");
        b.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");

        if (sp.is_gdp) {
            auto& g = b.gdp;
            g.gdp_idx = sp.gdp_idx;
            const int q_loc = Hv_loc * 128;
            const int k_loc = Hv_loc * 3 * 128;
            const int v_loc = Hv_loc * 3 * 64;
            g.wqkv_gate = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", tr * k_loc, k_loc},
                {mp + "attention.wv", tr * v_loc, v_loc},
                {mp + "attention.wo_gate", tr * GO_loc, GO_loc},
                {mp + "attention.w_decay", tr * Hv_loc, Hv_loc},
                {mp + "attention.w_beta", tr * Hv_loc * 3, Hv_loc * 3}}, fp8_large_dense);
            g.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", fp8_large_dense,
                                           0, cfg.dim, tr * GO_loc, GO_loc);

            // Concat conv1d weights [Q_loc, 4], [K_loc, 4], [V_loc, 4] -> [QKV_loc, 4]
            const size_t conv_bytes = (size_t)QKV_loc * 4 * 2;
            g.qkv_conv_w = rt.alloc_device(conv_bytes);
            if (tp == 1) {
                size_t off = 0;
                for (const char* cname : {"attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"}) {
                    const auto& tv = st.get(mp + cname);
                    stream.upload(st, tv, static_cast<uint8_t*>(g.qkv_conv_w) + off);
                    off += tv.nbytes;
                }
            } else {
                const std::pair<const char*, int> cspecs[3] = {
                    {"attention.q_conv1d.weight", q_loc},
                    {"attention.k_conv1d.weight", k_loc},
                    {"attention.v_conv1d.weight", v_loc}};
                size_t off = 0;
                for (const auto& cs : cspecs) {
                    const auto& tv = st.get(mp + cs.first);
                    std::vector<uint8_t> full(tv.nbytes);
                    stream.read_host(st, tv, full.data());
                    const size_t slice_b = (size_t)cs.second * 4 * 2;
                    L0Runtime::DmaUnwindGuard guard(rt);
                    rt.h2d(static_cast<uint8_t*>(g.qkv_conv_w) + off, full.data() + (size_t)tr * slice_b, slice_b);
                    rt.sync();
                    off += slice_b;
                }
            }
            d.weight_vram_bytes += conv_bytes;
            g.a_log = d.upload_tensor_slice(st, stream, mp + "attention.decay.A_log",
                                            (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.dt_bias = d.upload_tensor_slice(st, stream, mp + "attention.decay.dt_bias",
                                              (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.o_norm_w = d.upload_tensor_slice(st, stream, mp + "attention.o_norm.weight",
                                               (size_t)tr * (size_t)GO_loc * 2, (size_t)GO_loc * 2);

            const size_t s_bytes = (size_t)Hv_loc * 64 * 128 * sizeof(float);
            const size_t c_bytes = 3ULL * (size_t)QKV_loc * sizeof(uint16_t);
            const size_t n_slots = (size_t)d.gdp_slots();
            g.s_state = rt.alloc_device(n_slots * s_bytes);
            g.conv_ring = rt.alloc_device(n_slots * c_bytes);
            rt.memset_zero(g.s_state, s_bytes);
            rt.memset_zero(g.conv_ring, c_bytes);
            d.kv_vram_bytes += n_slots * (s_bytes + c_bytes);
        } else {
            auto& a = b.dsa;
            a.dsa_idx = sp.dsa_idx;
            a.has_indexer = sp.has_indexer;
            const int q_loc = H_loc * cfg.head_dim;
            a.wqkv = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", 0, -1},
                {mp + "attention.wv", 0, -1}}, true);
            a.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                           0, cfg.dim, tr * q_loc, q_loc);
            if (a.has_indexer) {
                a.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
                a.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
                a.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
                a.idx_wk_wproj = d.upload_concat_linears(st, stream,
                    {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
                a.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
                a.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
                a.idx_k_fp8 = d.kv_alloc(128, 0, d.kv_arr(sp.dsa_idx, d.kKvIdxK), &a.idx_blk);
                a.idx_k_sc = d.kv_alloc(sizeof(float), 0, d.kv_arr(sp.dsa_idx, d.kKvIdxSc), &a.sc_blk);
            }
            a.kv_cache = d.kv_alloc(cfg.dsa_fp8_kv_cache ? 528ULL : 1024ULL, 0, d.kv_arr(sp.dsa_idx, d.kKvRows), &a.kv_blk);
        }

        if (sp.ffn == NemoChonkFfnKind::Dense) {
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            b.dense_ffn.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            b.dense_ffn.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            b.dense_ffn.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            b.dense_ffn.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            b.dense_ffn.w1 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w1", true,
                                                     tr * HD_loc, HD_loc, 0, cfg.dim);
            b.dense_ffn.w2 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w2", true,
                                                     0, cfg.dim, tr * HD_loc, HD_loc);
        } else if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
            ++stage_moe_layers;
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            auto& m = b.moe;
            m.moe_idx = sp.moe_idx;
            m.ffn_sublayer = sp.ffn_sublayer;
            m.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            m.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            m.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            m.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            m.sc_read_logit = d.upload_tensor(st, stream, fp + "shortcut_moe_reader.read_logit");
            m.sc_pre_norm_w = d.upload_tensor(st, stream, fp + "shortcut_moe_pre_norm.weight");
            m.gate = d.upload_linear(st, stream, fp + "gate", false);
            m.router_bias = d.upload_tensor(st, stream, fp + "router_biases");
            m.down_proj = d.upload_linear(st, stream, fp + "routed_expert_down_proj", fp8_large_dense);
            m.latent_norm_w = d.upload_tensor(st, stream, fp + "routed_expert_norm.weight");
            const bool up_is_kroq = d.xefitq && nc_xefitq_has_linear(st, fp + "routed_expert_up_proj");
            const NcKroqColSlice up_sl = up_is_kroq ? nc_kroq_tp_col_k_slice(cfg.expert_latent_dim, tr, tp)
                                                    : NcKroqColSlice{tr * L_loc, L_loc};
            m.up_proj_col_off = up_sl.col_begin;
            m.up_proj = d.upload_linear_sharded(st, stream, fp + "routed_expert_up_proj", fp8_large_dense,
                                                0, cfg.dim, up_sl.col_begin, up_sl.col_count);
            m.shared_w1 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w1", true,
                                                  tr * I_sh, I_sh, 0, cfg.dim);
            m.shared_w2 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w2", true,
                                                  0, cfg.dim, tr * I_sh, I_sh);
        }
    }

    // 7. Load MTP non-routed weights on last stage (sharded cleanly in --tp 2!)
    if (load_mtp) {
        d.mtp.loaded = true;
        d.mtp.mtp_linear = d.upload_linear(st, stream, "mtp_linear", true);
        d.mtp.mtp_norm_w = d.upload_tensor(st, stream, "mtp_norm.weight");
        d.mtp.mtp_norm_e_w = d.upload_tensor(st, stream, "mtp_norm_e.weight");
        d.mtp.mtp_norm_h_w = d.upload_tensor(st, stream, "mtp_norm_h.weight");
        const std::string mp = "mtp_layers.0.";
        d.mtp.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");
        d.mtp.ffn_norm_w = d.upload_tensor(st, stream, mp + "ffn_norm.weight");
        if (cfg.mtp_shortcut_moe) d.mtp.sc_pre_norm_w = d.upload_tensor(st, stream, mp + "shortcut_moe_pre_norm.weight");
        d.mtp.dsa.has_indexer = true;
        const int q_loc = H_loc * cfg.head_dim;
        d.mtp.dsa.wqkv = d.upload_concat_linears_sharded(st, stream, {
            {mp + "attention.wq", tr * q_loc, q_loc},
            {mp + "attention.wk", 0, -1},
            {mp + "attention.wv", 0, -1}}, true);
        // Zero-VRAM sub-view of the last 512 rows (K+V) of mtp.dsa.wqkv -> 9x-17x faster kv_only prefill sync!
        if (d.mtp.dsa.wqkv.parts.empty()) {
            const auto& wqkv = d.mtp.dsa.wqkv;
            auto& wkv = d.mtp.dsa.wkv_only;
            wkv.N = 512;
            wkv.K = wqkv.K;
            wkv.is_fp8 = wqkv.is_fp8;
            wkv.is_i8_row = wqkv.is_i8_row;
            if (wqkv.is_fp8) {
                wkv.w_dev = static_cast<uint8_t*>(wqkv.w_dev) + (size_t)q_loc * (size_t)wqkv.K;
                wkv.w_sc_dev = static_cast<uint8_t*>(wqkv.w_sc_dev) + (size_t)q_loc * (size_t)(wqkv.K >> 5);
                wkv.bytes = (size_t)512 * (size_t)wqkv.K + (size_t)512 * (size_t)(wqkv.K >> 5);
            } else {
                wkv.w_dev = static_cast<uint8_t*>(wqkv.w_dev) + (size_t)q_loc * (size_t)wqkv.K * sizeof(uint16_t);
                wkv.bytes = (size_t)512 * (size_t)wqkv.K * sizeof(uint16_t);
            }
        }
        d.mtp.dsa.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                               0, cfg.dim, tr * q_loc, q_loc);
        d.mtp.dsa.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
        d.mtp.dsa.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
        d.mtp.dsa.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
        d.mtp.dsa.idx_wk_wproj = d.upload_concat_linears(st, stream,
            {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
        d.mtp.dsa.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
        d.mtp.dsa.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
        d.mtp.dsa.idx_k_fp8 = d.kv_alloc(128, 0, d.kv_arr_mtp(d.kKvIdxK), &d.mtp.dsa.idx_blk);
        d.mtp.dsa.idx_k_sc = d.kv_alloc(sizeof(float), 0, d.kv_arr_mtp(d.kKvIdxSc), &d.mtp.dsa.sc_blk);
        d.mtp.dsa.kv_cache = d.kv_alloc(cfg.mtp_dsa_fp8_kv_cache ? 528ULL : 1024ULL, 0, d.kv_arr_mtp(d.kKvRows), &d.mtp.dsa.kv_blk);

        d.mtp.moe.gate = d.upload_linear(st, stream, mp + "gate", false);
        d.mtp.moe.router_bias = d.upload_tensor(st, stream, mp + "router_biases");
        d.mtp.moe.down_proj = d.upload_linear(st, stream, mp + "routed_expert_down_proj", false);
        d.mtp.moe.latent_norm_w = d.upload_tensor(st, stream, mp + "routed_expert_norm.weight");
        const bool mtp_up_kroq = d.xefitq && nc_xefitq_has_linear(st, mp + "routed_expert_up_proj");
        const NcKroqColSlice mtp_up_sl = mtp_up_kroq ? nc_kroq_tp_col_k_slice(cfg.expert_latent_dim, tr, tp)
                                                     : NcKroqColSlice{tr * L_loc, L_loc};
        d.mtp.moe.up_proj_col_off = mtp_up_sl.col_begin;
        d.mtp.moe.up_proj = d.upload_linear_sharded(st, stream, mp + "routed_expert_up_proj", false,
                                                    0, cfg.dim, mtp_up_sl.col_begin, mtp_up_sl.col_count);
        d.mtp.moe.shared_w1 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w1", true,
                                                      tr * I_sh, I_sh, 0, cfg.dim);
        d.mtp.moe.shared_w2 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w2", true,
                                                      0, cfg.dim, tr * I_sh, I_sh);
        d.mtp.recent_h_dev = rt.alloc_device((size_t)MtpRuntime::kRecentHCap * (size_t)cfg.dim * 2);
        d.mtp.mtp_h_cur_dev = rt.alloc_device((size_t)cfg.dim * 2);
        ++stage_moe_layers;
    }

    if (opt.slots > 1) {
        d.alloc_slots();
        d.build_slot_tables();
        d.kv_pool_fill();
        if (!cfg.exl3_mul1) {
            // The scratch for the largest forward a request can run (prefill chunk, MTP catch-up, shared step) is taken
            // now, before the experts are sized around it, so no request allocates device memory later (a late
            // allocation that fails on one --tp 2 rank leaves the group unusable). EXL3 does the same after its expert
            // tier (step 10): its scratch layout depends on the tier, and the tier's reserve already budgets it.
            const int rows = nc_slot_scratch_rows(
                nc_prefill_step(nc_env_prefill_chunk(), opt.prefill_chunk, /*is_3tier=*/false, d.tp_size() > 1),
                MtpRuntime::kRecentHCap, NemoChonkModel::kMaxVerify);
            try {
                d.ensure_scratch(rows);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string("NemoChonk: the slots' scratch for ") + std::to_string(rows) +
                                         " rows does not fit (" + e.what() + "): " + kNcSlotsFitHint);
            }
            d.scratch_frozen = true;
        }
    }

    // 8. Decide 100%-resident vs 3-tier VRAM->RAM->NVMe LRU cache for routed MXFP4/EXL3/XeFITQ experts!
    const size_t I = (size_t)cfg.expert_hidden_dim;
    const size_t L = (size_t)cfg.expert_latent_dim;
    if (d.xefitq) {
        const auto stage_layers = nc_exl3_stage_moe_layers(cfg, d.bb, d.be, load_mtp);
        std::vector<std::string> moe_prefixes;
        for (const auto& sl : stage_layers) {
            if (nc_xefitq_has_linear(st, nc_exl3_expert_base(sl.hf_prefix, 0) + "w1")) {
                moe_prefixes.push_back(sl.hf_prefix);
            }
        }
        if (!moe_prefixes.empty()) {
            d.xf_moe_slabs_ = nc_xefitq_expert_layouts(st, cfg, moe_prefixes);
            d.xf_moe_meta_.resize(d.xf_moe_slabs_.size());
            d.xf_moe_prefixes_ = moe_prefixes;
            d.xf_moe_layer_tags_.clear();
            for (const auto& sl : stage_layers) {
                if (nc_xefitq_has_linear(st, nc_exl3_expert_base(sl.hf_prefix, 0) + "w1")) {
                    d.xf_moe_layer_tags_.push_back(sl.layer_tag);
                }
            }
            if (d.xf_moe_layer_tags_.size() != d.xf_moe_slabs_.size()) {
                throw std::runtime_error("Fail-closed: NemoChonk KroQ MoE layer tag/layout count mismatch");
            }
            for (size_t li = 0; li < d.xf_moe_slabs_.size(); ++li) {
                d.xf_moe_meta_[li].init(d.xf_moe_slabs_[li].shape, static_cast<uint32_t>(cfg.num_experts));
            }
            d.load_xefitq_moe_slabs(st);
        }
    }
    const bool x3_cfg = cfg.exl3_mul1 && !d.xefitq;
    if (x3_cfg) {
        if (d.tp_size() <= 1 && d.eff_ep_size() > 1) {
            throw std::runtime_error("NemoChonk EXL3 runs on one GPU, --pp N/auto, or --tp 2 (--ep 1)");
        }
        const auto stage_layers = nc_exl3_stage_moe_layers(cfg, d.bb, d.be, load_mtp);
        if (!stage_layers.empty()) {
            d.x3 = true;
            d.x3_layouts.clear();
            d.x3_layer_key.clear();
            d.x3_variable_rates.clear();
            const auto owned = nc_exl3_owned_experts(cfg.num_experts, d.eff_ep_rank(), d.eff_ep_size());
            for (const auto& sl : stage_layers) {
                std::vector<NcExl3Rate> rates;
                const auto lay = nc_exl3_expert_layout_for_layer(st, cfg, sl.hf_prefix, &rates);
                if (lay.variable()) {
                    for (int e : owned) d.x3_variable_rates.push_back(rates.at(e));
                }
                const int key = NemoChonkModel::Impl::x3_bits_key(lay);
                d.x3_layouts.emplace(key, lay);
                d.x3_layer_key[sl.layer_tag] = key;
            }
            d.x3_load_kernels();
        }
    }
    const bool x3 = d.x3;
    const size_t w1_b = x3 ? 0 : I * (L / 2), w1s_b = x3 ? 0 : I * (L / 32);
    const size_t w2_b = x3 ? 0 : L * (I / 2), w2s_b = x3 ? 0 : L * (I / 32);
    const size_t one_exp_b = w1_b + w1s_b + w2_b + w2s_b;
    const int ep_sz = d.eff_ep_size();
    const int ep_rk = d.eff_ep_rank();
    const int local_E = dsv41_ep_local_count(cfg.num_experts, ep_rk, ep_sz);
    uint64_t all_experts_bytes = 0;
    if (x3) {
        const auto sls = nc_exl3_stage_moe_layers(cfg, d.bb, d.be, load_mtp);
        for (const auto& sl : sls) {
            auto kit = d.x3_layer_key.find(sl.layer_tag);
            if (kit == d.x3_layer_key.end()) continue;
            const auto& y = d.x3_layouts.at(kit->second);
            if (!y.variable()) all_experts_bytes += (uint64_t)local_E * y.total();
        }
        for (auto r : d.x3_variable_rates)
            all_experts_bytes += NcExl3VariablePool::payload(r) + 2 * NcExl3VariablePool::scales;
    } else {
        all_experts_bytes = (uint64_t)stage_moe_layers * (uint64_t)local_E * (uint64_t)one_exp_b;
    }
    // Pure 2048-strip 3-tier scratch (+ extra s_wide_u/lat for 64K); L0Runtime's driver reserve is added
    // once from xe2::vram_reserve_bytes() alongside any caller-supplied extra reserve (e.g. vision).
    const uint64_t tier_scratch = (opt.max_seq_len > 36864) ? (1920ULL << 20) : (1344ULL << 20);
    // XE_NC_X3_SLOT_RESIDENT=1: several EXL3 slots keep every expert resident when they fit, as one slot does. Their
    // scratch is allocated after the experts, so the larger tier share is reserved for it.
    const bool x3_slot_resident = x3 && opt.slots > 1 && env_flag_on("XE_NC_X3_SLOT_RESIDENT");
    const uint64_t dense_scratch = (cfg.dim >= 4096 || x3_slot_resident) ? tier_scratch : (640ULL << 20);
    const uint64_t runtime_reserve = xe2::vram_reserve_bytes();
    uint64_t scratch_reserve = xe2::nemochonk_effective_reserve_bytes(dense_scratch, runtime_reserve, opt.vram_reserve_bytes);
    // With several slots the scratch and the KV memory are already allocated (and in used_now): only the driver margin,
    // the extra reserve and the buffers allocated below remain, checked against the allocator at the end of the load.
    const uint64_t slot_after_experts =
        d.scratch_frozen ? nc_slot_after_experts_bytes(stage_moe_layers, cfg.num_experts, ep_sz > 1 && opt.ep_peer != nullptr,
                                                       cfg.dim, cfg.expert_latent_dim, NemoChonkModel::Impl::kTpArMaxRows)
                         : 0;
    if (d.scratch_frozen) {
        scratch_reserve = nc_slot_vram_reserve(runtime_reserve + opt.vram_reserve_bytes, slot_after_experts);
    }
    // Account for the assistant and its KV before selecting resident experts.
    if (!opt.dflash2_dir.empty()) {
        if (const char* val = std::getenv("XE_NC_DFLASH_MIN_CONF")) {
            char* end = nullptr;
            d.draft_floor = std::strtof(val, &end);
            if (val == end || *end || !(d.draft_floor >= 0.f && d.draft_floor <= 1.f))
                throw std::invalid_argument("XE_NC_DFLASH_MIN_CONF must be in [0,1]");
        } else if (env_flag_on("XE_NC_DFLASH_TREE")) {
            d.draft_floor = .01f;
        } else {
            d.draft_floor = .20f;
        }
        const bool valid_tp = (tp == 1 && opt.ep_size <= 1) || (tp == 2 && opt.ep_size == 2);
        if (opt.slots != 1 || !valid_tp || d.bb != 0 || !is_last ||
            !opt.mtp_disable || !opt.rollback || cfg.dim != 3072 ||
            cfg.num_blocks() != 40 || cfg.vocab_size != 262144)
            throw std::invalid_argument("NemoChonk DFlash2 requires one complete Nano target (1x or --tp 2), one slot and MTP off");
        d.draft_proj_check = env_flag_on("XE_NC_DFLASH_PROJ_CHECK");
        const char* raw_proj = std::getenv("XE_NC_DFLASH_FUSED_PROJ");
        const bool proj_explicit = raw_proj != nullptr && raw_proj[0] != '\0' && env_bool("XE_NC_DFLASH_FUSED_PROJ");
        if (nc_dflash_default_on("XE_NC_DFLASH_FUSED_PROJ")) {
            if (!d.k_x3_proj_dec || !d.k_x3_proj_rot) {
                if (proj_explicit || d.draft_proj_check)
                    throw std::invalid_argument("XE_NC_DFLASH_FUSED_PROJ requires a native 4 bpw EXL3 output head and rebuilt qwen4_exl3_decode128");
            } else {
                std::fprintf(stderr, "[nc-dflash2-head] fused EXL3 projection enabled, rows=1..8, check=%d\n",
                             (int)d.draft_proj_check);
            }
        } else if (d.draft_proj_check) {
            throw std::invalid_argument("XE_NC_DFLASH_PROJ_CHECK requires XE_NC_DFLASH_FUSED_PROJ");
        }
        d.dflash = std::make_unique<NcDFlash>(rt, opt.dflash2_dir, opt.kernel_dir, opt.max_seq_len, d.mod_xe2);
        d.tight_verify_gather = nc_dflash_default_on("XE_NC_DFLASH_TIGHT_GATHER") && !env_flag_on("XE_NC_USE_TOPK_SORT");
        if (d.tight_verify_gather) {
            std::fprintf(stderr, "[nc-dflash2] tight target gather enabled (min margin=%.1f, certified fallback)\n",
                         kNcTightGatherMargin);
        }
        const char* raw_fused = std::getenv("XE_NC_DFLASH_FUSED");
        const bool fused_explicit = raw_fused != nullptr && raw_fused[0] != '\0' && env_bool("XE_NC_DFLASH_FUSED");
        if (nc_dflash_default_on("XE_NC_DFLASH_FUSED")) {
            d.k_tree_conv = rt.try_get_kernel(d.mod128, "nc_gdp_conv_tree_bf16");
            d.k_tree_recur = rt.try_get_kernel(d.mod128, "nc_gdp_recur_tree_bf16");
            if (!d.k_tree_conv || !d.k_tree_recur) {
                d.k_tree_conv = nullptr;
                d.k_tree_recur = nullptr;
                if (fused_explicit)
                    throw std::runtime_error("XE_NC_DFLASH_FUSED requires a rebuilt nemochonk_ops_decode128 module");
            }
        }
        if (env_flag_on("XE_NC_DFLASH_TREE")) {
            for (const auto& b : cfg.blocks) {
                if (!b.is_gdp && !b.has_indexer)
                    throw std::invalid_argument("NemoChonk DFlash2 tree needs indexed DSA blocks");
            }
            const auto mod = rt.load_module(opt.kernel_dir, "qwen3_dflash2",
                "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
            d.k_tree_mask = rt.try_get_kernel(mod, "dflash2_tree_mask_scores");
            d.k_tree_dense = rt.try_get_kernel(mod, "dflash2_tree_dense_indices");
            if (!d.k_tree_mask || !d.k_tree_dense)
                throw std::runtime_error("XE_NC_DFLASH_TREE requires a rebuilt qwen3_dflash2 module");
            d.k_tree_mask_dev = rt.get_kernel(d.mod128, "nc_tree_mask_scores_dev");
            d.k_tree_dense_dev = rt.get_kernel(d.mod128, "nc_tree_dense_indices_dev");
        }
        if (d.k_tree_mask || d.k_tree_conv) {
            constexpr int rows = NcDFlashTree::capacity + 1;
            d.tree_masks = static_cast<uint32_t*>(rt.alloc_host(rows * sizeof(uint32_t), 64));
            for (int i = 0; i < rows; ++i) d.tree_masks[i] = (1u << (i + 1)) - 1u;
            d.fast_verify = nc_dflash_default_on("XE_NC_DFLASH_FAST_VERIFY");
            if (d.fast_verify) {
                if (d.k_tree_mask) d.tree_masks_dev = rt.alloc_device(rows * sizeof(uint32_t), 64);
                std::fprintf(stderr, "[nc-dflash2] fast verify enabled (GDP chain masks bypassed, tree=%s)\n",
                             d.k_tree_mask ? (d.k_tree_mask_dev && d.k_tree_dense_dev
                                                  ? "device masks, shared dense indices, graph replay"
                                                  : "device masks and shared dense indices")
                                           : "off");
            }
        }
    }
    const uint64_t used_now = rt.alloc_device_bytes_.load();
    const uint64_t avail_vram = (rt.total_vram_bytes_ > used_now + scratch_reserve)
                                    ? (rt.total_vram_bytes_ - used_now - scratch_reserve) : 0ULL;
    // EXL3 experts without a RAM tier run like resident MXFP4 ones: GPU-planned groups, recorded decode steps, overlapped
    // TP / PP prefill. XE_NC_X3_TIER=1 keeps the tier. Several slots run on the tier unless XE_NC_X3_SLOT_RESIDENT=1.
    const bool x3_can_reside = x3 && d.x3_variable_rates.empty() && nc_exl3_can_reside(d.x3_has_resident_kernels(), opt.slots, x3_slot_resident,
                                                         env_flag_on("XE_NC_X3_TIER"));
    const bool all_resident = (!x3 || x3_can_reside) && (opt.expert_vram_slots <= 0) && (avail_vram >= all_experts_bytes);

    {
        const std::string why = nc_slots_residency_error(opt.slots, x3_cfg, !all_resident && stage_moe_layers > 0,
                                                         all_experts_bytes / 1073741824.0, avail_vram / 1073741824.0);
        if (!why.empty() && !d.xefitq) throw std::runtime_error(why);
    }
    if (!d.xefitq && !all_resident && stage_moe_layers > 0) {
        const uint64_t tier_reserve = xe2::nemochonk_effective_reserve_bytes(tier_scratch, runtime_reserve, opt.vram_reserve_bytes);
        const uint64_t avail_3tier = (rt.total_vram_bytes_ > used_now + tier_reserve)
                                         ? (rt.total_vram_bytes_ - used_now - tier_reserve) : 0ULL;
        const uint64_t avail_kb_before_pin = xe2::mem_available_bytes() >> 10;
        int io_threads = 8;
        if (const char* ev = std::getenv("XE_NC_IO_THREADS")) {
            int v = std::atoi(ev);
            if (v >= 1 && v <= 16) io_threads = v;
        }
        int dec_promote = -1;
        if (const char* ev = std::getenv("XE_NC_DEC_PROMOTE")) dec_promote = std::atoi(ev);
        auto setup_pool = [&](ExpertTierPool& t, size_t pw1, size_t pw1s, size_t pw2, size_t pw2s,
                              size_t head1, size_t head2, const NcExl3TierPlan& plan, bool x3_pool) {
            t.active = true;
            t.w1_bytes = pw1; t.w1s_bytes = pw1s; t.w2_bytes = pw2; t.w2s_bytes = pw2s;
            t.expert_bytes = pw1 + pw1s + pw2 + pw2s;
            t.init_padded_layout();
            t.num_slots = plan.vram_slots;
            t.prob_slots = plan.prob_slots;
            t.main_slots = plan.main_slots;
            t.stripe_cap = plan.stripe_cap;
            t.exclusive = x3_pool;
            t.dec_promote_override = dec_promote;
            t.small_head[0] = head1;
            t.small_head[1] = head2;
            const size_t hslot_b = t.host_slot_bytes;
            t.w1_slab = rt.alloc_device(t.variable ? t.variable->weights[0] : (size_t)t.num_slots * pw1);
            t.w1s_slab = rt.alloc_device((size_t)t.num_slots * pw1s);
            t.w2_slab = rt.alloc_device(t.variable ? t.variable->weights[1] : (size_t)t.num_slots * pw2);
            t.w2s_slab = rt.alloc_device((size_t)t.num_slots * pw2s);
            t.d_demote_stage = nullptr;
            t.use_bcs = rt.init_copy_engine(12);
            t.slot_owner.assign((size_t)t.num_slots, UINT64_MAX);
            d.weight_vram_bytes += t.variable ? t.variable->device_bytes() : (uint64_t)t.num_slots * t.expert_bytes;
            if (t.stripe_cap > 0) {
                const size_t st_b = (size_t)t.stripe_cap * hslot_b;
                t.prefill_stage[0] = static_cast<uint8_t*>(rt.alloc_host_cached(st_b, 4096));
                t.prefill_stage[1] = static_cast<uint8_t*>(rt.alloc_host_cached(st_b, 4096));
            }
            t.host_slots = plan.host_slots;
            if (t.host_slots > 0) {
                t.host_usable_slots = (t.host_slots >= 4) ? (t.host_slots - 1) : t.host_slots;
                t.host_slot_heads.assign((size_t)t.host_slots, ExpertTierPool::PieceHeads{{0, 0, 0, 0}});
                std::vector<std::pair<uint8_t*, size_t>> touch_ranges;
                if (t.prefill_stage[0] && t.stripe_cap > 0) {
                    const size_t st_b = (size_t)t.stripe_cap * hslot_b;
                    touch_ranges.push_back({t.prefill_stage[0], st_b});
                    touch_ranges.push_back({t.prefill_stage[1], st_b});
                }
                for (int rem = t.host_slots; rem > 0; rem -= ExpertTierPool::kHostChunkSlots) {
                    const int cnt = std::min(rem, ExpertTierPool::kHostChunkSlots);
                    const int start = t.host_slots - rem;
                    size_t cb = 0;
                    for (int j = 0; j < cnt; ++j)
                        cb += t.variable ? NcExl3VariablePool::record(t.variable->host.at(start + j)) : hslot_b;
                    uint8_t* ptr = static_cast<uint8_t*>(rt.alloc_host_cached(cb, 4096));
                    t.host_chunks.push_back(ptr);
                    touch_ranges.push_back({ptr, cb});
                    if (t.variable) {
                        for (int j = 0; j < cnt; ++j) {
                            t.variable->host_ptr.at(start + j) = ptr;
                            ptr += NcExl3VariablePool::record(t.variable->host.at(start + j));
                        }
                    }
                }
                if (!touch_ranges.empty()) {
                    const int n_thr = std::min<int>(8, (int)touch_ranges.size());
                    std::atomic<size_t> next_r{0};
                    std::vector<std::thread> workers;
                    workers.reserve((size_t)n_thr);
                    for (int ti = 0; ti < n_thr; ++ti) {
                        workers.emplace_back([&]() {
                            while (true) {
                                const size_t idx = next_r.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= touch_ranges.size()) break;
                                volatile uint8_t* ptr = touch_ranges[idx].first;
                                const size_t n = touch_ranges[idx].second;
                                for (size_t off = 0; off < n; off += 4096) ptr[off] = 0;
                            }
                        });
                    }
                    for (auto& w : workers) w.join();
                }
                t.free_host_slots.reserve((size_t)t.host_slots);
                for (int hs = t.host_slots - 1; hs >= 0; --hs) t.free_host_slots.push_back(hs);
            }
            if (t.variable) return; // fully backed by the exclusive VRAM/RAM tiers
            t.shard_fds.resize(st.num_files(), -1);
            t.shard_direct_fds.resize(st.num_files(), -1);
            for (uint32_t fi = 0; fi < st.num_files(); ++fi) {
                int fd = ::open(st.file_path(fi).c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("NemoChonk: failed to open shard for 3-tier reads: " + st.file_path(fi));
                t.shard_fds[fi] = fd;
                int dfd = ::open(st.file_path(fi).c_str(), O_RDONLY | O_DIRECT);
                t.shard_direct_fds[fi] = dfd; // -1 on tmpfs/FUSE -> falls back cleanly to buffered + DONTNEED
            }
            t.io_pool = std::make_unique<ExpertTierPool::NvmeReadPool>(io_threads, pw1, pw1s, pw2, pw2s);
            if (!env_flag_on("XE_NC_NO_URING")) {
                t.uring_reader = std::make_unique<NemoChonkIoUringReader>(pw1, pw1s, pw2, pw2s, 256);
                t.use_uring = t.uring_reader->active();
            }
        };
        if (x3) {
            // One pool per uniform (bits1,bits2) group plus one for all variable-rate layers.
            const auto sls = nc_exl3_stage_moe_layers(cfg, d.bb, d.be, load_mtp);
            std::vector<int> keys;
            std::vector<NcExl3BucketSpec> specs;
            const bool variable = !d.x3_variable_rates.empty();
            const int verify = d.x3_wide_verify ? opt.verify_rows : 0;
            uint64_t extra = 0;
            for (const auto& kv : d.x3_layouts) {
                int nl = 0;
                for (const auto& sl : sls) {
                    auto kit = d.x3_layer_key.find(sl.layer_tag);
                    if (kit != d.x3_layer_key.end() && kit->second == kv.first) ++nl;
                }
                if (nl <= 0) continue;
                const auto& y = kv.second;
                const Exl3PackCacheGeom g = exl3_pack_cache_geom(y.w1, y.w1s, y.w2, y.w2s);
                keys.push_back(kv.first);
                const size_t mean = y.variable() ? NcExl3VariablePool::average_bytes(d.x3_variable_rates) : y.total();
                if (y.variable()) {
                    // The mean pays for fixed main slots. Probation must accept the largest pair.
                    const int prob = std::max(kNcExl3ProbSlots, verify * cfg.num_experts_per_tok);
                    extra = (uint64_t)prob * (y.total() - mean);
                }
                specs.push_back({nl, mean, g.slot_bytes});
            }
            if (variable && avail_3tier <= extra) nc_exl3_fail("no room for variable probation slots");
            auto mp = nc_exl3_plan_tiers_mixed(
                specs, cfg.num_experts, ep_rk, ep_sz, avail_3tier - extra, variable ? 0 : opt.expert_host_bytes,
                cfg.num_experts_per_tok, opt.host_tier_disabled, verify);
            if (mp.buckets.size() != keys.size())
                throw std::runtime_error("NemoChonk EXL3: mixed tier planner result mismatch");
            std::unique_ptr<NcExl3VariablePool> variable_pool;
            if (variable) {
                // Compact RAM records and transient DMA stripes have different sizes.
                // Reconcile both budgets before pinning any pages. No fixed-stride disk fallback.
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (!d.x3_layouts.at(keys[i]).variable()) continue;
                    auto& p = mp.buckets.at(i);
                    variable_pool = std::make_unique<NcExl3VariablePool>(d.x3_variable_rates, p);
                    mp.vram_bytes -= (uint64_t)p.vram_slots * specs[i].expert_bytes;
                    mp.vram_bytes += variable_pool->device_bytes();
                    mp.host_bytes -= p.host_bytes;
                    p.host_bytes = variable_pool->host_bytes;
                    mp.host_bytes += p.host_bytes;
                }
                const uint64_t need = mp.host_bytes + mp.stage_bytes;
                if (mp.vram_bytes > avail_3tier) nc_exl3_fail("insufficient VRAM for variable expert slots");
                if ((opt.host_tier_disabled && mp.host_bytes) ||
                    (opt.expert_host_bytes && need > opt.expert_host_bytes) || avail_kb_before_pin * 1024ULL < need + (4ULL << 30))
                    nc_exl3_fail("per-expert EXL3 needs " + std::to_string((need + 1048575) >> 20) +
                                 " MiB pinned RAM plus 4 GiB headroom. Increase --moe-host-gb or reduce the KV pool");
            }
            uint64_t total_slots_vram = 0, total_slots_host = 0;
            int total_experts = 0, total_ram_fill = 0, total_nvme = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
                const auto& y = d.x3_layouts.at(keys[i]);
                auto up = std::make_unique<ExpertTierPool>();
                const NcExl3TierPlan& p = mp.buckets[i];
                if (y.variable()) up->variable = std::move(variable_pool);
                setup_pool(*up, y.w1, y.w1s, y.w2, y.w2s, y.w1s_head, y.w2s_head, p, true);
                const int keep_free = std::min(kNcExl3SpareHostSlots, std::max(0, p.host_slots));
                const int ram_fill = std::min(std::max(0, p.total_experts - p.vram_experts),
                                              std::max(0, p.host_slots - keep_free));
                const int nvme = std::max(0, p.total_experts - p.vram_experts - ram_fill);
                if (y.variable()) {
                    std::printf("[nemochonk] EXL3 per-expert 1.5..4 bpw: %d layers, VRAM %d slots (%.2f GiB), "
                                "RAM %.2f GiB (%d slots, %d experts), no re-quantization\n",
                                specs[i].layers, p.vram_slots, up->variable->device_bytes() / 1073741824.0,
                                p.host_bytes / 1073741824.0, p.host_slots, ram_fill);
                } else {
                    std::printf("[nemochonk] EXL3 native b%d/%d: %d layers, %.2f MiB/expert, VRAM %d slots (%.2f GiB), RAM %.2f GiB (%d slots, %d experts), NVMe %d\n",
                                y.bits1, y.bits2, specs[i].layers, y.total() / 1048576.0, p.vram_slots,
                                (double)p.vram_slots * y.total() / 1073741824.0, p.host_bytes / 1073741824.0,
                                p.host_slots, ram_fill, nvme);
                }
                total_slots_vram += (uint64_t)p.vram_slots;
                total_slots_host += (uint64_t)p.host_slots;
                total_experts += p.total_experts;
                total_ram_fill += ram_fill;
                total_nvme += nvme;
                d.x3_tiers.emplace(keys[i], std::move(up));
            }
            const uint64_t avail_kb = avail_kb_before_pin;
            std::printf("[nemochonk] EXL3 experts (gpu%d blocks=%d..%d ep=%d/%d): %d experts in %zu native bitrate groups; VRAM %llu slots, RAM %.2f GiB pinned (%llu slots, %d experts), NVMe %d (available before pin %.1f GiB)\n",
                        opt.device, d.bb, d.be, ep_rk, ep_sz, total_experts, keys.size(),
                        (unsigned long long)total_slots_vram, mp.host_bytes / 1073741824.0,
                        (unsigned long long)total_slots_host, total_ram_fill, total_nvme, avail_kb / 1048576.0);
            std::fflush(stdout);
            if (mp.host_bytes > 0) {
                const uint64_t pinned = mp.host_bytes + mp.stage_bytes;
                if (opt.host_tier_disabled || avail_kb * 1024ULL < pinned + (4ULL << 30)) {
                    throw std::runtime_error("NemoChonk EXL3: the RAM tier needs " + std::to_string(pinned >> 20) +
                                             " MiB of pinned memory (slots + prefill stage) plus 4 GiB headroom (fail-closed; lower --moe-host-gb or free host RAM)");
                }
            }
        } else {
            ExpertTierPool tmp;
            tmp.w1_bytes = w1_b; tmp.w1s_bytes = w1s_b; tmp.w2_bytes = w2_b; tmp.w2s_bytes = w2s_b;
            tmp.init_padded_layout();
            const size_t hslot_b = tmp.host_slot_bytes;
            int slots = (opt.expert_vram_slots > 0)
                            ? opt.expert_vram_slots
                            : (int)((avail_3tier > one_exp_b ? avail_3tier - one_exp_b : avail_3tier) / one_exp_b);
            slots = std::max(slots, cfg.num_experts_per_tok * 4);
            int def_prob = (slots >= 64) ? 32 : 0;
            if (const char* pe = std::getenv("XE_NC_PROB_SLOTS")) {
                const int pv = std::atoi(pe);
                if (pv >= 32 && pv < slots - 64) def_prob = pv;
            }
            NcExl3TierPlan plan;
            plan.total_experts = stage_moe_layers * local_E;
            plan.vram_slots = slots;
            plan.prob_slots = def_prob;
            plan.main_slots = slots - def_prob;
            plan.stripe_cap = (def_prob >= 32) ? std::min(16, def_prob / 2) : 0;
            if (!opt.host_tier_disabled && opt.expert_host_bytes >= hslot_b) {
                const uint64_t stage_res = (plan.stripe_cap > 0) ? (2ULL * (uint64_t)plan.stripe_cap * hslot_b) : 0ULL;
                const uint64_t eff_host_b = (opt.expert_host_bytes > stage_res + hslot_b)
                                                ? (opt.expert_host_bytes - stage_res) : opt.expert_host_bytes;
                plan.host_slots = (int)(eff_host_b / hslot_b);
            }
            plan.host_bytes = (uint64_t)plan.host_slots * hslot_b;
            setup_pool(d.tier, w1_b, w1s_b, w2_b, w2s_b, 0, 0, plan, false);
        }
        if (any_tier_use_bcs()) {
            rt.event_host_reset(rt.copy_event(2));
            rt.event_host_reset(rt.copy_event(3));
        }
        d.moe_smap_pinned[0] = static_cast<int32_t*>(rt.alloc_host_cached(1024 * sizeof(int32_t), 4096));
        d.moe_smap_pinned[1] = static_cast<int32_t*>(rt.alloc_host_cached(1024 * sizeof(int32_t), 4096));
        d.s_moe_smap_w1 = rt.alloc_device(1024 * sizeof(int32_t));
        d.moe_u_pinned = static_cast<uint16_t*>(rt.alloc_host_cached((size_t)kMaxVerify * (size_t)cfg.expert_latent_dim * sizeof(uint16_t), 4096));
        const size_t y_cpu_b = (size_t)kMaxVerify * (size_t)cfg.num_experts_per_tok * (size_t)cfg.expert_latent_dim * sizeof(uint16_t);
        d.moe_y_cpu_pinned[0] = static_cast<uint16_t*>(rt.alloc_host_cached(y_cpu_b, 4096));
        d.moe_y_cpu_pinned[1] = static_cast<uint16_t*>(rt.alloc_host_cached(y_cpu_b, 4096));
        {
            const char* cc_env = std::getenv("XE_MOE_CPU_COLD");
            bool want_cc = false;
            if (cc_env != nullptr && *cc_env) {
                std::string v(cc_env);
                want_cc = (v != "0" && v != "off" && v != "false");
            }
            if (want_cc && x3) std::fprintf(stderr, "[nemochonk] XE_MOE_CPU_COLD has no EXL3 path yet; ignored\n");
            if (want_cc && !x3 && d.tier.host_usable_slots > 0) {
                int hw = (int)std::thread::hardware_concurrency();
                if (hw < 1) hw = 4;
                // Default to physical cores / tp_size (e.g. 4/rank on 8C/16T) so both TP ranks saturate DDR4 with zero SMT spin stall!
                int n_thr = std::max(1, std::max(1, hw / 2) / std::max(1, opt.tp_size));
                if (const char* te = std::getenv("XE_MOE_CPU_THREADS")) {
                    int tv = std::atoi(te);
                    if (tv >= 1 && tv <= 16) n_thr = tv;
                }
                d.cpu_cold_pool = std::make_unique<NcCpuColdPool>(n_thr);
                d.cpu_cold_enabled = true;
                std::fprintf(stderr, "[nemochonk] CPU-Cold opt-in enabled (%s, threads=%d/rank)\n",
                             NcCpuColdPool::isa_name(), n_thr);
            } else if (!want_cc && d.tier.host_usable_slots > 0 && d.bb == 0 && (opt.tp_rank == 0 && opt.ep_rank == 0)) {
                std::fprintf(stderr,
                             "[nemochonk] 3-tier hardware map: %d VRAM slots + %d RAM slots/GPU (CPU-Cold OFF by default; "
                             "opt-in XE_MOE_CPU_COLD=1 on fast %s CPUs if RAM-bound)\n",
                             d.tier.num_slots, d.tier.host_slots, NcCpuColdPool::isa_name());
            }
        }
    }

    if (x3 && all_resident) d.x3_load_experts_resident(st, load_mtp);
    else if (x3) d.x3_load_experts(st, load_mtp);
    for (auto& b : d.blocks) {
        if (x3 || d.xefitq || b.spec.ffn != NemoChonkFfnKind::ShortcutMoe) continue;
        const std::string fp = "layers." + std::to_string(b.spec.ffn_sublayer) + ".";
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, fp, b.moe, all_resident, d.weight_vram_bytes);
    }
    if (load_mtp && !x3 && !d.xefitq) {
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, "mtp_layers.0.", d.mtp.moe, all_resident, d.weight_vram_bytes);
    }
    if (d.tier.active && !x3 && !opt.moe_hot_profile.empty()) {
        std::unordered_map<int, const std::vector<ExpertDiskLoc>*> layer_disks;
        for (const auto& b : d.blocks) {
            if (b.spec.ffn == NemoChonkFfnKind::ShortcutMoe && !b.moe.resident) {
                layer_disks[b.spec.block_idx] = &b.moe.disk;
            }
        }
        if (load_mtp && !d.mtp.moe.resident) {
            layer_disks[9999] = &d.mtp.moe.disk;
        }
        d.tier.preload_hot_profile(rt, opt.moe_hot_profile, (uint32_t)cfg.dim, (uint32_t)cfg.num_experts,
                                   d.bb, d.be, ep_rk, ep_sz, layer_disks);
    }

    // 9. EP-2 / TP-2 double-buffered zero-CPU-sync peer buffers
    if (ep_sz > 1 && opt.ep_peer != nullptr) {
        if (!rt.has_copy_engine()) rt.init_copy_engine(12);
        const size_t row_b = std::max((size_t)cfg.dim * sizeof(uint16_t),
                                      (size_t)cfg.expert_latent_dim * sizeof(float));
        d.tp_slot_bytes = (size_t)NemoChonkModel::Impl::kTpArMaxRows * row_b;
        d.tp_recv_dev = rt.alloc_device_peer(2 * d.tp_slot_bytes, 4096);
        const size_t pack_b = ((((size_t)NemoChonkModel::Impl::kTpArMaxRows *
                                 (size_t)std::max(cfg.dim, cfg.expert_latent_dim)) + 15ULL) & ~15ULL) +
                              (size_t)NemoChonkModel::Impl::kTpArMaxRows * sizeof(float);
        d.tp_pack_local_dev = rt.alloc_device_peer(pack_b, 4096);
        d.tp_flags_dev = rt.alloc_device_peer(64, 64);
        d.tp_sync_dev = rt.alloc_device_peer(256, 64);
        d.tp_peer_bufs_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        d.tp_peer_flags_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        rt.memset_zero(d.tp_flags_dev, 64);
        rt.memset_zero(d.tp_sync_dev, 256);
        d.tp_epoch = 0;
        if (!opt.ep_peer->p2p) {
            d.tp_host_buf = rt.alloc_host(d.tp_slot_bytes, 4096);
            if (tp > 1) {
                uint64_t tab[2];
                tab[ep_rk] = reinterpret_cast<uint64_t>(d.tp_recv_dev);
                tab[1 - ep_rk] = reinterpret_cast<uint64_t>(d.tp_recv_dev) + d.tp2_relay_outbox_off();
                L0Runtime::DmaUnwindGuard guard(rt);
                rt.h2d(d.tp_peer_bufs_dev, tab, sizeof(tab));
                rt.sync();
            }
        }
        opt.ep_peer->rank_recv[ep_rk] = d.tp_recv_dev;
        opt.ep_peer->rank_flags[ep_rk] = d.tp_flags_dev;
        opt.ep_peer->rank_host[ep_rk] = d.tp_host_buf;
        opt.ep_peer->experts_resident[ep_rk] = all_resident;
    }

    // 10. Allocate baseline decode/verify scratch & pinned embed/pos/readback staging
    d.emb_pinned_host = rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)cfg.dim * sizeof(uint16_t));
    d.pos_pinned_host = static_cast<int32_t*>(rt.alloc_host(8 * sizeof(int32_t), 64));
    d.pos_pinned_host[0] = -1;
    d.pos_pinned_host[1] = -1;
    d.pos_pinned_host[2] = -1;
    d.pos_pinned_host[3] = -1;
    d.pos_pinned_host[4] = 0;
    d.pos_pinned_host[5] = 0;
    d.pos_pinned_host[6] = 0;
    d.pos_pinned_host[7] = 0;
    d.dev_pos_buf = rt.alloc_device(64, 64);
    d.dev_null_pos_buf = static_cast<uint8_t*>(d.dev_pos_buf) + 8;
    rt.h2d(d.dev_pos_buf, d.pos_pinned_host, 5 * sizeof(int32_t));
    if (is_last && (tp > 1 || opt.ep_size == 1 || opt.ep_rank == 0)) {
        d.topk_val_pinned = static_cast<float*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)NemoChonkTopKRow::kShardK * sizeof(float)));
        d.topk_idx_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)NemoChonkTopKRow::kShardK * sizeof(int)));
        d.mass_pinned = static_cast<float*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * 2ULL * sizeof(float)));
        d.minp_cnt_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(int)));
        d.argmax_tok_pinned = static_cast<int*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(int)));
        d.argmax_val_pinned = static_cast<float*>(rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * sizeof(float)));
    }
    if (opt.slots > 1 && d.x3 && !d.scratch_frozen) {
        // EXL3 with several slots (one GPU or --tp 2): the scratch for the largest forward a request can run (a 3-tier
        // prefill chunk, an MTP catch-up, a shared step, a wide-sweep strip where the sweep is enabled) is taken now,
        // out of the scratch share of the 3-tier reserve (tier_scratch above, on top of the driver reserve), so no
        // request allocates device memory later. A rank that cannot hold it fails the load, not a request.
        const bool wide = d.wide_sweep_enabled();
        const int rows = nc_slot_scratch_rows(
            std::min(4096, nc_prefill_step(nc_env_prefill_chunk(), opt.prefill_chunk, /*is_3tier=*/d.any_tier_active(),  // prefill_from's cap
                                           d.tp_size() > 1, /*exl3=*/true)),
            MtpRuntime::kRecentHCap, NemoChonkModel::kMaxVerify, wide);
        try {
            d.ensure_scratch(rows);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("NemoChonk EXL3: the slots' scratch for ") + std::to_string(rows) +
                                     " rows does not fit (" + e.what() + "): " +
                                     (wide ? "the wide prefill needs 2048 rows whatever the prefill chunk; set XE_NC_NO_WIDE_PREFILL=1, or "
                                           : "") + kNcSlotsFitHint);
        }
        d.scratch_frozen = true;
        std::fprintf(stderr, "[nemochonk] slots scratch: %d rows, %.0f MiB, frozen at load\n", rows,
                     d.scratch_bytes() / 1048576.0);
    } else {
        d.ensure_scratch(NemoChonkModel::kMaxVerify);
    }
    // Resident EXL3 slots take their scratch after the experts, out of dense_scratch.
    const uint64_t after_experts = x3_slot_resident ? dense_scratch : slot_after_experts;
    if (d.scratch_frozen && all_resident && rt.alloc_device_bytes_.load() > used_now + all_experts_bytes + after_experts) {
        throw std::logic_error("NemoChonk: the slot-mode load allocated more device memory after the experts than its "
                               "reserve plans for (nc_slot_after_experts_bytes)");
    }
    if (!env_flag_on("XE_NC_KEEP_PAGES")) st.drop_pages();
    rt.sync();
}

NemoChonkModel::NemoChonkModel(const std::string& model_dir, const NemoChonkOptions& opt)
    : owned_rt_(std::make_unique<L0Runtime>(opt.device)),
      cfg_(NemoChonkConfig::from_dir(model_dir)),
      opt_(opt) {
    rt_ = owned_rt_.get();
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::NemoChonkModel(L0Runtime& rt, const std::string& model_dir, const NemoChonkOptions& opt)
    : rt_(&rt),
      cfg_(NemoChonkConfig::from_dir(model_dir)),
      opt_(opt) {
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::~NemoChonkModel() = default;

int NemoChonkModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                            bool all_logits, bool skip_logits) {
    return impl_->forward_stage(tokens, start_pos, nullptr, logits, all_logits, skip_logits, nullptr);
}

int NemoChonkModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                  std::vector<float>* logits, bool all_logits, bool skip_logits,
                                  const std::function<bool()>* abort_fn) {
    return impl_->forward_stage(tokens, start_pos, io, logits, all_logits, skip_logits, abort_fn);
}

int NemoChonkModel::prepare_exl3_wide_rows() {
    impl_->ensure_scratch(kNcWideStrip);
    return impl_->wide_cap_rows;
}

int NemoChonkModel::forward_stage_wide_3tier(const std::vector<int32_t>& tokens, int start_pos, uint16_t* h_streams,
                                             std::vector<float>* logits, bool skip_logits,
                                             const std::function<bool()>* abort_fn) {
    return impl_->forward_stage_wide_3tier(tokens, start_pos, h_streams, logits, skip_logits, abort_fn);
}

bool NemoChonkModel::is_3tier() const {
    return impl_->any_tier_active();
}

bool NemoChonkModel::wide_sweep_enabled() const {
    return impl_->wide_sweep_enabled();
}

void NemoChonkModel::save_hot_profile() const {
    if (impl_->any_tier_active() && !opt_.moe_hot_profile.empty()) {
        if (!impl_->x3_tiers.empty()) {
            std::unordered_map<uint64_t, uint32_t> counts;
            for (const auto& kv : impl_->x3_tiers) if (kv.second) kv.second->append_hot_counts(counts);
            if (!counts.empty()) {
                const std::string spath = nemochonk_hot_profile_stage_path(
                    opt_.moe_hot_profile, bb_, be_, impl_->eff_ep_rank(), impl_->eff_ep_size());
                (void)nemochonk_save_hot_profile(spath, (uint32_t)cfg_.dim, (uint32_t)cfg_.num_experts,
                                                 bb_, be_, counts);
            }
        } else {
            impl_->tier.save_hot_profile(opt_.moe_hot_profile, (uint32_t)cfg_.dim, (uint32_t)cfg_.num_experts,
                                         bb_, be_, impl_->eff_ep_rank(), impl_->eff_ep_size());
        }
    }
}

void NemoChonkModel::forward_argmax_rows(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                         std::vector<int>& out_toks, std::vector<float>* out_vals) {
    (void)impl_->forward_stage(tokens, start_pos, io, nullptr, true, false, nullptr,
                               Impl::OutputMode::ArgmaxRows, &out_toks, out_vals, nullptr);
}

void NemoChonkModel::forward_topk(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                  bool all_rows, std::vector<NemoChonkTopKRow>& out_rows) {
    (void)impl_->forward_stage(tokens, start_pos, io, nullptr, all_rows, false, nullptr,
                               Impl::OutputMode::TopK, nullptr, nullptr, &out_rows);
}

static_assert(kNemoChonkSlotRowsMax == NemoChonkModel::kMaxVerify,
              "shared-step rows reuse the kMaxVerify-sized readbacks and scratch");

void NemoChonkModel::forward_slots_topk(const std::vector<NemoChonkSlotRow>& rows, std::vector<NemoChonkTopKRow>& out_rows) {
    impl_->forward_slots(rows, out_rows);
}

bool NemoChonkModel::regather_topk(int rows, float width, std::vector<NemoChonkTopKRow>& out_rows) {
    return impl_->regather_topk(rows, width, out_rows);
}

void NemoChonkModel::read_last_logits_row(int row, float* dst_shard) {
    impl_->read_last_logits_row(row, dst_shard);
}

void NemoChonkModel::read_top64_and_mass_rows(int rows, const float* temperatures, GpuTop64Mass* out) {
    impl_->read_top64_and_mass_rows(rows, temperatures, out);
}

NemoChonkModel::StagePrefixSnap NemoChonkModel::capture_prefix_snapshot() {
    auto& d = *impl_;
    d.commit_pending_verify_if_needed();
    // All D2H copies below enqueue onto the IN_ORDER immediate list and complete at the single final rt_->sync().
    StagePrefixSnap snap;
    snap.bb = bb_;
    snap.be = be_;
    snap.has_mtp = d.mtp.loaded;
    snap.cur_pos = d.cur_pos;
    const size_t s_bytes = (size_t)d.local_gdp_hv() * 64 * 128 * sizeof(float);
    const size_t c_bytes = 3ULL * (size_t)d.local_gdp_qkv() * sizeof(uint16_t);
    size_t n_gdp = 0;
    for (const auto& b : d.blocks) {
        if (b.spec.is_gdp) ++n_gdp;
    }
    snap.gdp.resize(n_gdp);
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (const auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            auto& gs = snap.gdp[gi++];
            gs.gdp_idx = b.spec.gdp_idx;
            gs.state.resize(s_bytes);
            gs.conv_ring.resize(c_bytes);
            rt_->d2h(gs.state.data(), d.gdp_live_s(b.gdp), s_bytes);
            rt_->d2h(gs.conv_ring.data(), d.gdp_live_c(b.gdp), c_bytes);
        }
        if (d.dflash) d.dflash->capture_prefix(snap.draft, snap.cur_pos);
        if (d.mtp.loaded && d.mtp.recent_h_count > 0) {
            const int last_idx = d.mtp.recent_h_count - 1;
            snap.mtp_last_h.resize((size_t)cfg_.dim * 2);
            snap.mtp_kv_len = d.mtp.synced_pos;
            rt_->d2h(snap.mtp_last_h.data(),
                     static_cast<const uint8_t*>(d.mtp.recent_h_dev) + (size_t)last_idx * (size_t)cfg_.dim * 2,
                     snap.mtp_last_h.size());
        }
        rt_->sync();
    }
    return snap;
}

void NemoChonkModel::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    auto& d = *impl_;
    if (snap.bb != bb_ || snap.be != be_) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage range mismatch");
    }
    if (bool(d.dflash) != (snap.draft.layout.pos >= 0))
        throw std::invalid_argument("NemoChonk: prefix snapshot drafter mismatch");
    d.gdp_cur_slot = 0;
    d.verify_pending_commit = false;
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            const auto& gs = snap.gdp.at(gi++);
            // Safe: `snap` is caller-owned and `rt_->sync()` below completes before returning.
            const uint8_t* sp = gs.state.data();
            const uint8_t* cp = gs.conv_ring.data();
            rt_->h2d(b.gdp.s_state, sp, gs.state.size()); // h2d-batch-synced
            rt_->h2d(b.gdp.conv_ring, cp, gs.conv_ring.size()); // h2d-batch-synced
        }
        if (d.dflash) d.dflash->restore_prefix(snap.draft, snap.cur_pos);
        if (d.mtp.loaded && !snap.mtp_last_h.empty()) {
            const uint8_t* mp = snap.mtp_last_h.data();
            rt_->h2d(d.mtp.recent_h_dev, mp, snap.mtp_last_h.size()); // h2d-batch-synced
            d.mtp.recent_h_start = std::max(0, snap.cur_pos - 1);
            d.mtp.recent_h_count = 1;
            d.mtp.synced_pos = snap.mtp_kv_len;
        }
        rt_->sync();
    }
    d.cur_pos = snap.cur_pos;
    d.bak_valid = false;
    d.imm_dirty = true;
}

void NemoChonkModel::activate_slot(int slot) { impl_->activate_slot(slot); }

void NemoChonkModel::rollback_slot(int slot, int keep_pos) {
    auto& d = *impl_;
    const int was = d.active_seq;
    d.activate_slot(slot);
    rollback(keep_pos);
    // Hidden states of rejected drafts are no basis for the next draft.
    d.mtp.recent_h_count = std::clamp(keep_pos - d.mtp.recent_h_start, 0, d.mtp.recent_h_count);
    d.activate_slot(was);
}

void NemoChonkModel::mtp_propose_slots(const std::vector<NemoChonkSlotDraft>& reqs, std::vector<NemoChonkTopKRow>& out_rows,
                                       std::vector<bool>& ok) {
    auto& d = *impl_;
    out_rows.assign(reqs.size(), {});
    ok.assign(reqs.size(), false);
    if (!d.mtp.loaded || reqs.empty()) return;
    if ((int)reqs.size() > kNemoChonkSlotRowsMax) throw std::runtime_error("NemoChonk: too many slots for one draft pass");
    const int was = d.active_seq;
    std::vector<int32_t> toks;
    std::vector<NemoChonkSlotRow> rows;
    std::vector<std::pair<size_t, const void*>> src;  // request, hidden state of its last position
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = reqs[i];
        d.activate_slot(r.slot);
        d.kv_need(r.slot, r.pos + 1);
        mtp_catchup(*r.hist, r.pos - 1);
        const int idx = r.pos - 1 - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) continue;
        src.push_back({i, static_cast<const uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2});
        toks.push_back(r.hist->at((size_t)r.pos));
        rows.push_back({r.slot, toks.back(), r.pos - 1});
        d.mtp.synced_pos = std::max(d.mtp.synced_pos, r.pos);
    }
    d.activate_slot(was);
    if (rows.empty()) return;
    d.ensure_scratch((int)rows.size());
    for (size_t j = 0; j < src.size(); ++j) {
        rt_->d2d(static_cast<uint8_t*>(d.s_streams) + j * (size_t)cfg_.dim * 2, src[j].second, (size_t)cfg_.dim * 2);
    }
    d.imm_dirty = true;
    d.seq_store(d.seqs[(size_t)was]);
    std::vector<NemoChonkTopKRow> got;
    {
        Impl::SlotStepScope step_scope(d.slot_step);
        d.run_mtp_forward(toks, d.s_streams, 0, /*kv_only=*/false, &rows);
        d.run_lm_head_and_topk(d.s_mtp_x, (int)rows.size(), /*all_rows=*/true, got, /*use_mtp_head=*/true);
    }
    for (size_t j = 0; j < src.size() && j < got.size(); ++j) {
        out_rows[src[j].first] = got[j];
        ok[src[j].first] = true;
    }
    d.mtp.proposed_total += (uint64_t)src.size();
    ++d.mtp.calls_total;
}
bool NemoChonkModel::slot_memory_fits(int slot, int tokens) { return impl_->kv_fits(slot, tokens); }
int NemoChonkModel::scratch_rows_reserved() const { return impl_->scratch_frozen ? impl_->scratch_rows : 0; }
bool NemoChonkModel::reserve_slot_memory(int slot, int tokens) {
    if (slot < 0 || slot >= opt_.slots) throw std::runtime_error("NemoChonk: no such sequence slot");
    return impl_->kv_fits(slot, std::min(opt_.max_seq_len, tokens + 16));  // kv_need's rounding
}
void NemoChonkModel::release_slot_memory(int slot) { impl_->kv_release(slot); }
bool NemoChonkModel::slot_prefix_mapped(int slot, int tokens) const {
    const auto& d = *impl_;
    return slot >= 0 && slot < (int)d.kv_slots.size() && tokens > 0 && tokens <= d.kv_mapped[(size_t)slot];
}
void NemoChonkModel::copy_slot_prefix(int src, int dst, int tokens) {
    auto& d = *impl_;
    if (src == dst || !slot_prefix_mapped(src, tokens) || !slot_prefix_mapped(dst, tokens)) {
        throw std::logic_error("NemoChonk: prefix copy between slots without memory for it");
    }
    // One range per slot in blocks of all arrays, so a prefix is one copy. Rows of the last block behind `tokens` come
    // along unused: the destination writes a position before it reads it.
    rt_->d2d(d.kv_slots[(size_t)dst].va, d.kv_slots[(size_t)src].va, d.kv_lay.bytes_for(tokens));
    d.imm_dirty = true;
    rt_->sync();
}
void NemoChonkModel::set_make_room(std::function<bool()> fn) { impl_->kv_make_room = std::move(fn); }
int NemoChonkModel::slot_memory_tokens() const { return impl_->kv_pool_tokens; }

void NemoChonkModel::rollback(int keep_pos) {
    auto& d = *impl_;
    if (opt_.rollback && d.bak_valid && keep_pos >= d.bak_pos && keep_pos < d.bak_pos + d.verify_len) {
        d.restore_verify_state(keep_pos);
    }
    d.cur_pos = keep_pos;
    if (d.mtp.loaded) {
        if (d.mtp.synced_pos > keep_pos) d.mtp.synced_pos = keep_pos;
        d.mtp.recent_h_count = std::clamp(keep_pos - d.mtp.recent_h_start, 0, d.mtp.recent_h_count);
    }
}

void NemoChonkModel::set_embed_overrides(std::vector<NemoChonkEmbedSpan> spans) {
    std::sort(spans.begin(), spans.end(), [](const NemoChonkEmbedSpan& a, const NemoChonkEmbedSpan& b) { return a.pos < b.pos; });
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].count <= 0 || spans[i].pos < 0 || spans[i].rows_bf16 == nullptr) {
            throw std::runtime_error("NemoChonk: invalid embedding override span");
        }
        if (i > 0 && spans[i - 1].pos + spans[i - 1].count > spans[i].pos) {
            throw std::runtime_error("NemoChonk: overlapping embedding override spans");
        }
    }
    impl_->emb_overrides = std::move(spans);
}

void NemoChonkModel::clear_embed_overrides() { impl_->emb_overrides.clear(); }

bool NemoChonkModel::has_dflash() const { return impl_->dflash != nullptr; }

void NemoChonkModel::dflash_sampling(float temperature, float min_p) {
    impl_->verify_gather_margin = nc_dflash_gather_margin(temperature, min_p);
}

void NemoChonkModel::dflash_commit(int pos, int count) {
    impl_->dflash->ingest(pos, count);
}

int NemoChonkModel::dflash_propose(int anchor, int pos, int k, std::vector<int32_t>& out) {
    const auto plan = dflash_plan(anchor, pos, k, false, 1.f);
    out.assign(plan.tokens.begin(), plan.tokens.begin() + plan.count);
    return plan.count;
}

void NemoChonkModel::dflash_predict_candidates(int anchor, int pos, int k, std::vector<NemoChonkTopKRow>& out_candidates) {
    auto& d = *impl_;
    if (!d.dflash || k >= opt_.verify_rows || k < 1)
        throw std::logic_error("NemoChonk DFlash2: invalid proposal size");
    d.ensure_scratch(k + 1);
    // Exclude the asynchronous context commit in timestamp mode. The normal
    // path has no additional synchronization and may overlap with that work.
    using Clock = std::chrono::steady_clock;
    const bool profile = rt_->ts_enabled_;
    Clock::time_point begin{};
    if (profile) {
        rt_->sync();
        rt_->ts_begin();
        begin = Clock::now();
    }
    // An exception before the head's normal readback must retire predict
    // before another request can reuse the pinned staging buffers.
    L0Runtime::DmaUnwindGuard guard(*rt_);
    void* hidden = d.dflash->predict(pos, anchor, k, d.tok_emb_host_ptr->data());
    // The pair selector needs all 32 candidates, even when Min-P would drop some.
    d.run_lm_head_and_topk(hidden, k, true, out_candidates, false, true);
    d.imm_dirty = false;
    if (profile) {
        char label[80];
        std::snprintf(label, sizeof(label), "nc_dflash K=%d pos=%d", k, pos);
        rt_->ts_dump(label, std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
    }
}

NcDFlashTree NemoChonkModel::dflash_propose_from_candidates(int anchor, int k,
                                                            const std::vector<NemoChonkTopKRow>& candidates,
                                                            bool branch, float temperature, const NcDFlashDraw& draw) {
    auto& d = *impl_;
    if (!d.dflash || k >= opt_.verify_rows || k < 1)
        throw std::logic_error("NemoChonk DFlash2: invalid proposal size");
    using Clock = std::chrono::steady_clock;
    const bool profile = rt_->ts_enabled_;
    const Clock::time_point begin = profile ? Clock::now() : Clock::time_point{};
    auto plan = d.dflash->propose(anchor, k, candidates, branch, d.draft_floor, temperature, draw);
    if (profile) {
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        std::fprintf(stderr, "[nc-dflash2] selector K=%d us=%.2f\n", k, us);
    }
    if (branch && plan.count && plan.probs[0] < d.draft_floor && env_flag_on("XE_NC_DFLASH_SKIP_ROOT"))
        plan.count = 0;
    return plan;
}

NcDFlashTree NemoChonkModel::dflash_plan(int anchor, int pos, int k, bool branch, float temperature,
                                        const NcDFlashDraw& draw) {
    std::vector<NemoChonkTopKRow> candidates;
    dflash_predict_candidates(anchor, pos, k, candidates);
    return dflash_propose_from_candidates(anchor, k, candidates, branch, temperature, draw);
}

void NemoChonkModel::tree_forward(int anchor, int pos, const NcDFlashTree& plan,
                                  std::vector<NemoChonkTopKRow>& rows) {
    auto& d = *impl_;
    if (!d.k_tree_mask || !d.tree_masks || plan.count < 1 || plan.count >= opt_.verify_rows || pos <= 0 || pos != d.cur_pos)
        throw std::logic_error("NemoChonk DFlash2: invalid verification span");
    const auto masks = plan.masks();
    std::copy(masks.begin(), masks.end(), d.tree_masks);
    std::vector<int32_t> ids{anchor};
    ids.insert(ids.end(), plan.tokens.begin(), plan.tokens.begin() + plan.count);
    struct ResetTree {
        Impl& d;
        ~ResetTree() { d.active_tree = nullptr; }
    } reset{d};
    // masks() validated the topology. If the last row sees every row,
    // the entire batch is a chain in physical order. The regular causal
    // DSA path and GDP snapshots then have exactly the desired ancestry.
    const bool chain = nc_verify_is_chain(plan.count + 1, masks[plan.count]);
    d.active_tree = d.fast_verify && chain ? nullptr : &plan;
    forward_topk(ids, pos, nullptr, true, rows);
    if (rows.size() != ids.size()) throw std::logic_error("NemoChonk DFlash2: missing tree rows");
}

void NemoChonkModel::tree_commit(int pos, const NcDFlashTree& plan, int last) {
    auto& d = *impl_;
    if (!d.bak_valid || !d.verify_pending_commit || d.bak_pos != pos || d.verify_len != plan.count + 1 ||
        last < 0 || last > plan.count || !d.kv_slots.empty())
        throw std::logic_error("NemoChonk DFlash2: no matching verification to commit");
    const auto path = d.tree_masks[last];
    int kept = 0;
    bool moved_any = false;
    // Both axes are increasing. A move can only overwrite a discarded row
    // or a source already consumed, even when the path skips several siblings.
    for (int r = 0; r <= last; ++r) {
        if (!(path & (1u << r))) continue;
        if (kept != r) {
            moved_any = true;
            auto move_row = [&](void* base, size_t width) {
                auto* p = static_cast<uint8_t*>(base) + (size_t)pos * width;
                d.rt->d2d(p + kept * width, p + r * width, width);
            };
            for (auto& b : d.blocks) {
                if (b.spec.is_gdp) continue;
                move_row(b.dsa.kv_cache, d.cfg.dsa_fp8_kv_cache ? 528 : 1024);
                move_row(b.dsa.idx_k_fp8, 128);
                move_row(b.dsa.idx_k_sc, sizeof(float));
            }
            d.dflash->move_tap(kept, r);
        }
        ++kept;
    }
    if (moved_any) d.imm_dirty = true;
    // The GDP and convolution states belong to the physical leaf. DSA
    // caches and block readouts, in contrast, are now a contiguous path.
    d.restore_verify_state(pos + last + 1);
    d.cur_pos = pos + kept;
    d.dflash->ingest(pos, kept);
}

void NemoChonkModel::reset() {
    if (impl_->dflash) impl_->dflash->reset();
    impl_->reset_states();
}

bool NemoChonkModel::has_mtp() const {
    return impl_->mtp.loaded;
}

void NemoChonkModel::mtp_begin(int /*n_prompt*/) {
    if (!impl_->mtp.loaded) return;
    impl_->mtp.synced_pos = 0;
    impl_->mtp.recent_h_start = 0;
    impl_->mtp.recent_h_count = 0;
}

void NemoChonkModel::mtp_catchup(const std::vector<int32_t>& hist, int up_to_pos) {
    auto& d = *impl_;
    if (!d.mtp.loaded || up_to_pos <= d.mtp.synced_pos) return;
    // Catch up MTP KV slots [d.mtp.synced_pos .. up_to_pos - 1] using (hist[p+1], target_h[p])
    const int p0 = std::max(d.mtp.synced_pos, d.mtp.recent_h_start);
    const int p1 = std::min(up_to_pos, d.mtp.recent_h_start + d.mtp.recent_h_count);
    if (p1 <= p0) return;
    const int cnt = p1 - p0;
    std::vector<int32_t> toks((size_t)cnt);
    for (int i = 0; i < cnt; ++i) toks[(size_t)i] = hist.at((size_t)(p0 + i + 1));
    void* h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) +
                  (size_t)(p0 - d.mtp.recent_h_start) * (size_t)cfg_.dim * 2;
    // Keep decode reduction order for the other projections as well when
    // proposals resume after several steps, including the chunked fallback.
    Impl::SlotStepScope step_scope(d.slot_step);
    d.run_mtp_forward(toks, h_ptr, p0, /*kv_only=*/true, nullptr, /*catchup=*/true);
    d.mtp.synced_pos = p1;
}

int NemoChonkModel::mtp_step(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, std::vector<float>* logits) {
    auto& d = *impl_;
    void* h_ptr = d.mtp.mtp_h_cur_dev;
    int h_slot = 4;
    if (from_target_h) {
        const int idx = target_h_pos - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) return -1;
        h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2;
        h_slot = idx;
    }
    const bool can_replay = nc_env_default_on("XE_NC_GRAPH_REPLAY") && !d.any_tier_active() &&
                            !(d.xefitq && !d.xf_moe_slabs_.empty() && !d.xf_moe_all_resident()) && opt_.slots <= 1 &&
                            logits == nullptr && kv_pos >= 0 &&
                            (opt_.tp_size > 1 || opt_.ep_size == 1 || opt_.ep_rank == 0) &&
                            (opt_.tp_size == 1 || (opt_.ep_peer != nullptr && opt_.ep_peer->p2p)) &&
                            d.dev_pos_buf != nullptr && d.pos_pinned_host != nullptr &&
                            d.emb_pinned_host != nullptr && d.argmax_tok_pinned != nullptr && d.argmax_val_pinned != nullptr;
    if (can_replay) {
        d.ensure_scratch(1);
        d.stage_embed_tokens_pinned({tok});
        const int seq_len = kv_pos + 1;
        d.pos_pinned_host[0] = kv_pos;
        d.pos_pinned_host[1] = seq_len;
        const bool is_sparse = (seq_len > cfg_.mtp_dsa_topk);
        const bool use_radix = is_sparse && (seq_len >= 24576) && (d.s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
        const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
        const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg_.mtp_dsa_topk : seq_len) + NemoChonkModel::Impl::kSplitKChunk - 1) / NemoChonkModel::Impl::kSplitKChunk);
        const uint64_t rkey = ((uint64_t)h_slot & 7ULL)
                            | ((uint64_t)(is_sparse ? 1ULL : 0ULL) << 3)
                            | ((uint64_t)(use_radix ? 1ULL : 0ULL) << 4)
                            | (0ULL << 5)
                            | ((n_splits & 255ULL) << 8)
                            | ((score_bkt & 65535ULL) << 16);
        auto it = d.mtp_replay_cache.find(rkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != d.mtp_replay_cache.end()) {
            cl = it->second;
        } else {
            if (d.mtp_replay_cache.size() >= 48) {
                rt_->sync_queue();
                for (auto& kv : d.mtp_replay_cache) rt_->destroy_recorded(kv.second);
                d.mtp_replay_cache.clear();
            }
            cl = rt_->begin_record();
            xe2::core::RecordedListGuard<L0Runtime> list_guard(*rt_, cl);
            d.active_pos_dev = d.dev_pos_buf;
            try {
                rt_->h2d(d.dev_pos_buf, d.pos_pinned_host, 2 * sizeof(int32_t));
                d.run_mtp_forward({tok}, h_ptr, kv_pos);
                rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
                d.emit_lm_head_decode_pinned(d.s_mtp_x, 1, false, NemoChonkModel::Impl::OutputMode::Normal, false, true);
                rt_->end_record(cl);
                d.active_pos_dev = nullptr;
            } catch (...) {
                d.active_pos_dev = nullptr;
                throw;
            }
            d.mtp_replay_cache[rkey] = cl;
            list_guard.disarm();
        }
        if (d.imm_dirty) { rt_->sync(); d.imm_dirty = false; }
        rt_->execute_recorded(cl);
        if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
        return d.read_lm_head_decode_pinned(1, false, NemoChonkModel::Impl::OutputMode::Normal, nullptr, nullptr, nullptr, true);
    }
    d.imm_dirty = true;
    d.run_mtp_forward({tok}, h_ptr, kv_pos);
    rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
    if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
    if (opt_.tp_size == 1 && opt_.ep_size > 1 && opt_.ep_rank != 0) {
        rt_->sync();
        return -1;
    }
    return d.run_lm_head_and_argmax(d.s_mtp_x, 1, logits, false, /*use_mtp_head=*/true);
}

bool NemoChonkModel::mtp_step_topk(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, NemoChonkTopKRow& out_row) {
    auto& d = *impl_;
    void* h_ptr = d.mtp.mtp_h_cur_dev;
    int h_slot = 4;
    if (from_target_h) {
        const int idx = target_h_pos - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) return false;
        h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2;
        h_slot = idx;
    }
    const bool can_replay = nc_env_default_on("XE_NC_GRAPH_REPLAY") && !d.any_tier_active() &&
                            !(d.xefitq && !d.xf_moe_slabs_.empty() && !d.xf_moe_all_resident()) && opt_.slots <= 1 &&
                            kv_pos >= 0 &&
                            (opt_.tp_size > 1 || opt_.ep_size == 1 || opt_.ep_rank == 0) &&
                            (opt_.tp_size == 1 || (opt_.ep_peer != nullptr && opt_.ep_peer->p2p)) &&
                            d.dev_pos_buf != nullptr && d.pos_pinned_host != nullptr &&
                            d.emb_pinned_host != nullptr && d.argmax_tok_pinned != nullptr && d.argmax_val_pinned != nullptr &&
                            d.topk_val_pinned != nullptr && d.topk_idx_pinned != nullptr && d.minp_cnt_pinned != nullptr;
    if (can_replay) {
        d.ensure_scratch(1);
        d.stage_embed_tokens_pinned({tok});
        const int seq_len = kv_pos + 1;
        d.pos_pinned_host[0] = kv_pos;
        d.pos_pinned_host[1] = seq_len;
        const bool is_sparse = (seq_len > cfg_.mtp_dsa_topk);
        const bool use_radix = is_sparse && (seq_len >= 24576) && (d.s_idx_hist != nullptr) && !env_flag_on("XE_NC_SINGLE_TOPK");
        const uint64_t score_bkt = is_sparse ? (uint64_t)((seq_len + 1023) / 1024) : 0ULL;
        const uint64_t n_splits = (uint64_t)std::max(1, ((is_sparse ? cfg_.mtp_dsa_topk : seq_len) + NemoChonkModel::Impl::kSplitKChunk - 1) / NemoChonkModel::Impl::kSplitKChunk);
        const uint64_t rkey = ((uint64_t)h_slot & 7ULL)
                            | ((uint64_t)(is_sparse ? 1ULL : 0ULL) << 3)
                            | ((uint64_t)(use_radix ? 1ULL : 0ULL) << 4)
                            | (1ULL << 5)
                            | ((n_splits & 255ULL) << 8)
                            | ((score_bkt & 65535ULL) << 16);
        auto it = d.mtp_replay_cache.find(rkey);
        ze_command_list_handle_t cl = nullptr;
        if (it != d.mtp_replay_cache.end()) {
            cl = it->second;
        } else {
            if (d.mtp_replay_cache.size() >= 48) {
                rt_->sync_queue();
                for (auto& kv : d.mtp_replay_cache) rt_->destroy_recorded(kv.second);
                d.mtp_replay_cache.clear();
            }
            cl = rt_->begin_record();
            xe2::core::RecordedListGuard<L0Runtime> list_guard(*rt_, cl);
            d.active_pos_dev = d.dev_pos_buf;
            try {
                rt_->h2d(d.dev_pos_buf, d.pos_pinned_host, 2 * sizeof(int32_t));
                d.run_mtp_forward({tok}, h_ptr, kv_pos);
                rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
                d.emit_lm_head_decode_pinned(d.s_mtp_x, 1, false, NemoChonkModel::Impl::OutputMode::TopK, false, true);
                rt_->end_record(cl);
                d.active_pos_dev = nullptr;
            } catch (...) {
                d.active_pos_dev = nullptr;
                throw;
            }
            d.mtp_replay_cache[rkey] = cl;
            list_guard.disarm();
        }
        if (d.imm_dirty) { rt_->sync(); d.imm_dirty = false; }
        rt_->execute_recorded(cl);
        if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
        std::vector<NemoChonkTopKRow> rows;
        d.read_lm_head_decode_pinned(1, false, NemoChonkModel::Impl::OutputMode::TopK, nullptr, nullptr, &rows, true);
        if (rows.empty()) return false;
        out_row = rows[0];
        return true;
    }
    d.imm_dirty = true;
    d.run_mtp_forward({tok}, h_ptr, kv_pos);
    rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
    if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
    if (opt_.tp_size == 1 && opt_.ep_size > 1 && opt_.ep_rank != 0) {
        rt_->sync();
        return true;
    }
    std::vector<NemoChonkTopKRow> rows;
    d.run_lm_head_and_topk(d.s_mtp_x, 1, false, rows, /*use_mtp_head=*/true);
    if (rows.empty()) return false;
    out_row = rows[0];
    return true;
}

int NemoChonkModel::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int draft_tok = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
        if (draft_tok < 0) break;
        out_drafts.push_back(draft_tok);
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

int NemoChonkModel::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                        const MtpSampleFn& sample_fn,
                                        std::vector<int32_t>& out_drafts,
                                        std::vector<std::vector<int>>& out_q_ids,
                                        std::vector<std::vector<float>>& out_q_probs) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    std::vector<float> logits;
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int rc = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits);
        if (rc < 0) break;
        std::vector<int> q_ids;
        std::vector<float> q_probs;
        int draft_tok = sample_fn(logits.data(), cfg_.vocab_size, q_ids, q_probs);
        out_drafts.push_back(draft_tok);
        out_q_ids.push_back(std::move(q_ids));
        out_q_probs.push_back(std::move(q_probs));
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

int NemoChonkModel::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                             const MtpTopKSampleFn& sample_fn,
                                             std::vector<int32_t>& out_drafts,
                                             std::vector<std::vector<int>>& out_q_ids,
                                             std::vector<std::vector<float>>& out_q_probs) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    float conf_base = d.any_tier_active() ? 0.50f : 0.0f;
    if (const char* ce = std::getenv("XE_NC_MTP_CONF")) {
        conf_base = std::strtof(ce, nullptr);
    }
    int32_t cur_tok = hist.at((size_t)pos);
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        NemoChonkTopKRow row;
        if (!mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, row)) break;
        std::vector<int> q_ids;
        std::vector<float> q_probs;
        int draft_tok = sample_fn(row, q_ids, q_probs);
        float p_draft = 1.0f;
        if (conf_base > 0.0f && !q_ids.empty()) {
            p_draft = 0.0f;
            for (size_t qi = 0; qi < q_ids.size() && qi < q_probs.size(); ++qi) {
                if (q_ids[qi] == draft_tok) { p_draft = q_probs[qi]; break; }
            }
            const float accept_thr = std::min(0.95f, conf_base + 0.12f * (float)step);
            if (!nc_confident_proposal(q_probs, accept_thr)) break;
        }
        out_drafts.push_back(draft_tok);
        out_q_ids.push_back(std::move(q_ids));
        out_q_probs.push_back(std::move(q_probs));
        cur_tok = draft_tok;
        ++produced;
        if (conf_base > 0.0f && step + 1 < k_clamped) {
            const float cont_thr = std::min(0.95f, conf_base + 0.15f + 0.15f * (float)step);
            if (p_draft < cont_thr) break;
        }
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

std::string NemoChonkModel::mtp_stats() const {
    if (!impl_->mtp.loaded) return "mtp=off";
    char buf[128];
    std::snprintf(buf, sizeof(buf), "mtp=depth%d calls=%llu proposed=%llu",
                  cfg_.mtp_depth, (unsigned long long)impl_->mtp.calls_total,
                  (unsigned long long)impl_->mtp.proposed_total);
    return buf;
}

void NemoChonkModel::link_producer(NemoChonkModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->next_stage = next;
    impl_->out_link_ready = ready;
    impl_->out_link_free = free_ev;
}

void NemoChonkModel::link_consumer(const L0Runtime* /*peer*/, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->in_link_ready = ready;
    impl_->in_link_free = free_ev;
    const size_t inbox_bytes = (size_t)kMaxVerify * 3ULL * (size_t)cfg_.dim * sizeof(uint16_t);
    if (!impl_->link_inbox_dev) {
        impl_->link_inbox_dev = rt_->alloc_device_peer(inbox_bytes);
        impl_->link_inbox_bytes = inbox_bytes;
    }
}

void NemoChonkModel::link_reset() {
    if (impl_->in_link_ready) rt_->event_host_reset(impl_->in_link_ready);
    if (impl_->out_link_ready) rt_->event_host_reset(impl_->out_link_ready);
}

bool NemoChonkModel::link_inbox_ready(size_t bytes) const {
    return impl_->link_inbox_dev != nullptr && bytes <= impl_->link_inbox_bytes;
}

void NemoChonkModel::link_ep_peers() {
    auto& d = *impl_;
    if (d.eff_ep_size() <= 1 || opt_.ep_peer == nullptr) return;
    if (!opt_.ep_peer->p2p) return;
    uint64_t bufs[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[1])
    };
    uint64_t flags[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[1])
    };
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        rt_->h2d(d.tp_peer_bufs_dev, bufs, sizeof(bufs));
        rt_->h2d(d.tp_peer_flags_dev, flags, sizeof(flags));
        rt_->sync();
    }
    for (int r = 0; r < 2; ++r) {
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_recv[r], 2 * d.tp_slot_bytes),
                 "zeContextMakeMemoryResident(nc_tp_recv)");
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_flags[r], 64),
                 "zeContextMakeMemoryResident(nc_tp_flags)");
    }
}

float NemoChonkModel::last_argmax_val() const { return impl_->last_argmax_v; }
int NemoChonkModel::vocab_shard_offset() const { return impl_->vocab_off(); }

std::string NemoChonkModel::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "gpu%d[%s] blocks=%d..%d %s dense=%s weights=%.2fGiB kv=%.2fGiB %s",
                  opt_.device, rt_->device_name_.c_str(), bb_, be_,
                  impl_->any_tier_active() ? "3-tier-lru" : "100%-vram",
                  impl_->xefitq ? "xefitq-v4.1" : (impl_->using_fp8_dense ? "fp8" : "bf16"),
                  impl_->weight_vram_bytes / 1073741824.0,
                  impl_->kv_vram_bytes / 1073741824.0,
                  impl_->mtp.loaded ? "mtp=on" : "mtp=off");
    return buf;
}

std::string NemoChonkModel::tier_stats() const {
    if (!impl_->any_tier_active()) return "resident=100%";
    int nslots = 0, nmain = 0, nprob = 0, nhost = 0;
    uint64_t hv = 0, hh = 0, hc = 0, hd = 0, dem = 0;
    double io_ms = 0.0, bcs_ms = 0.0, cpu_ms = 0.0;
    bool bcs = false, od = false;
    auto add = [&](const ExpertTierPool& t) {
        if (!t.active) return;
        nslots += t.num_slots; nmain += t.main_slots; nprob += t.prob_slots; nhost += t.host_slots;
        hv += t.hits_vram; hh += t.hits_host; hc += t.hits_cpu_cold; hd += t.hits_disk;
        dem += t.demotes_vram_to_ram; io_ms += t.io_wait_ms; bcs_ms += t.bcs_sync_ms; cpu_ms += t.cpu_cold_ms;
        bcs = bcs || t.use_bcs;
        od = od || (!t.shard_direct_fds.empty() && t.shard_direct_fds[0] >= 0);
    };
    add(impl_->tier);
    for (const auto& kv : impl_->x3_tiers) if (kv.second) add(*kv.second);
    const uint64_t tot = hv + hh + hd;
    const double vp = tot ? (100.0 * (double)hv / (double)tot) : 0.0;
    const double tp = tot ? (100.0 * (double)(hv + hh) / (double)tot) : 0.0;
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "vram=%d(main=%d+prob=%d) host=%d hits(vram=%llu/%.1f%% host=%llu cpu=%llu nvme=%llu tot_hit=%.1f%%) "
                  "demotes=%llu io_ms=%.1f bcs_ms=%.1f cpu_ms=%.1f bcs=%s odirect=%s",
                  nslots, nmain, nprob, nhost,
                  (unsigned long long)hv, vp,
                  (unsigned long long)hh,
                  (unsigned long long)hc,
                  (unsigned long long)hd, tp,
                  (unsigned long long)dem,
                  io_ms, bcs_ms, cpu_ms,
                  bcs ? "on" : "off", od ? "on" : "off");
    return buf;
}

// ============================================================================================================
// NemoChonkPipeline
// ============================================================================================================

NemoChonkPipeline::NemoChonkPipeline(const std::string& model_dir, const NemoChonkPipelineOptions& opt)
    : opt_(opt) {
    const NemoChonkConfig cfg = NemoChonkConfig::from_dir(model_dir);
    std::vector<int> devs = opt_.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int i = 0; i < nd; ++i) devs.push_back(i);
        if (devs.empty()) devs = {opt_.model.device};
    }

    if (opt_.tp > 1 || opt_.ep > 1) {
        const bool is_tp = (opt_.tp > 1);
        if ((is_tp && opt_.tp != 2) || (!is_tp && opt_.ep != 2) || devs.size() < 2) {
            throw std::runtime_error(std::string("NemoChonk ") + (is_tp ? "--tp 2" : "--ep 2") +
                                     " requires at least 2 Level Zero GPUs");
        }
        tp_mode_ = is_tp;
        ep_mode_ = !is_tp;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[0]));
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[1], runtimes_[0]->context_));
        if (opt_.force_spirv) {
            runtimes_[0]->force_spirv_ = true;
            runtimes_[1]->force_spirv_ = true;
        }
        const bool no_p2p = env_flag_on("XE_TP_NO_P2P");
        ep_peer_.size = 2;
        ep_peer_.p2p = !no_p2p && L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1]) &&
                       L0Runtime::can_access_peer(*runtimes_[1], *runtimes_[0]);
        ep_workers_ = std::make_unique<StageWorkerPool>(2, &ep_peer_);

        for (int r = 0; r < 2; ++r) {
            NemoChonkOptions mo = opt_.model;
            mo.device = devs[(size_t)r];
            mo.block_begin = 0;
            mo.block_end = cfg.num_blocks();
            mo.ep_size = 2;
            mo.ep_rank = r;
            mo.tp_size = is_tp ? 2 : 1;
            mo.tp_rank = is_tp ? r : 0;
            mo.ep_peer = &ep_peer_;
            mo.host_tier_disabled = opt_.host_tier_disabled;
            if (r == 0) mo.vram_reserve_bytes += opt_.primary_vram_reserve_bytes;
            if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / 2;
            stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)r], model_dir, mo));
        }
        stages_[0]->link_ep_peers();
        stages_[1]->link_ep_peers();
        return;
    }

    // Pipeline-parallel (--pp 1, --pp 2, --pp 4, --pp 8, or --pp auto across ALL available GPUs!)
    int n_stages = opt_.pp;
    std::vector<int> kroq_auto_cuts;
    if (n_stages <= 0) {
        auto probed = L0Runtime::probe_devices();
        bool is_kroq_census = false;
        PPCensus kc;
        try { kc = kroq_pp_census_dir(model_dir, &is_kroq_census); } catch (...) { is_kroq_census = false; }
        if (is_kroq_census && (int)kc.layer_bytes.size() == cfg.num_blocks()) {
            std::vector<PPDevice> cand;
            cand.reserve(devs.size());
            for (int d_id : devs) {
                const uint64_t vb = (d_id >= 0 && d_id < (int)probed.size() && probed[(size_t)d_id].vram_bytes > 0)
                    ? probed[(size_t)d_id].vram_bytes : (24ULL << 30);
                cand.push_back({d_id, vb, 0});
            }
            const PPPlan plan = pp_auto_plan(kc, cand, PPCacheMode::Auto);
            n_stages = plan.pp();
            devs = plan.devices;
            kroq_auto_cuts = plan.bounds;
        } else {
            // Auto: size stage count across 1..N GPUs (2x, 4x, 8x...) to maximize VRAM expert residency!
            const uint64_t one_exp_b = (uint64_t)cfg.expert_hidden_dim * (uint64_t)cfg.expert_latent_dim * 17ULL / 16ULL;
            const uint64_t total_exp_b = (uint64_t)(cfg.num_moe_layers + (cfg.has_mtp && !opt_.model.mtp_disable ? 1 : 0))
                                       * (uint64_t)cfg.num_experts * one_exp_b;
            const uint64_t dense_est_b = (cfg.dim >= 4096) ? (14ULL << 30) : (8ULL << 30);
            uint64_t min_vram = UINT64_MAX;
            for (int d_id : devs) {
                if (d_id >= 0 && d_id < (int)probed.size() && probed[(size_t)d_id].vram_bytes > 0) {
                    min_vram = std::min(min_vram, probed[(size_t)d_id].vram_bytes);
                }
            }
            const uint64_t usable_per_gpu = (min_vram != UINT64_MAX && min_vram > (4ULL << 30))
                                                ? ((min_vram - (3ULL << 30)) * 90ULL / 100ULL) : (24ULL << 30);
            const uint64_t needed = (total_exp_b + dense_est_b + usable_per_gpu - 1ULL) / std::max<uint64_t>(1ULL, usable_per_gpu);
            n_stages = (int)std::min<uint64_t>(std::max<uint64_t>(1ULL, needed),
                                               (uint64_t)std::min((int)devs.size(), cfg.num_blocks()));
        }
    }
    n_stages = std::min(n_stages, (int)devs.size());
    if (n_stages < 1) n_stages = 1;

    // Create shared Level Zero context across pipeline stages so P2P hand-off works!
    for (int s = 0; s < n_stages; ++s) {
        ze_context_handle_t shared_ctx = (s == 0) ? nullptr : runtimes_[0]->context_;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)s], shared_ctx));
        if (opt_.force_spirv) runtimes_.back()->force_spirv_ = true;
    }

    // Balance blocks across stages by MoE layer count (+2 weight penalty on last stage for lm_head + MTP)
    std::vector<int> cuts;
    if ((int)kroq_auto_cuts.size() == n_stages + 1) {
        cuts = std::move(kroq_auto_cuts);
    } else if (n_stages == 1) {
        cuts = {0, cfg.num_blocks()};
    } else {
        cuts.assign(1, 0);
        int total_cost = 0;
        std::vector<int> blk_cost((size_t)cfg.num_blocks(), 1);
        for (int i = 0; i < cfg.num_blocks(); ++i) {
            if (cfg.blocks[(size_t)i].ffn == NemoChonkFfnKind::ShortcutMoe) blk_cost[(size_t)i] = 10;
            total_cost += blk_cost[(size_t)i];
        }
        const int tail_penalty = (cfg.has_mtp && !opt_.model.mtp_disable) ? 10 : 2;
        total_cost += tail_penalty;
        int acc = 0, next_stage = 1;
        for (int i = 0; i < cfg.num_blocks() && next_stage < n_stages; ++i) {
            acc += blk_cost[(size_t)i];
            if (acc >= (total_cost * next_stage) / n_stages) {
                cuts.push_back(i + 1);
                ++next_stage;
            }
        }
        while ((int)cuts.size() < n_stages) cuts.push_back(cfg.num_blocks());
        cuts.push_back(cfg.num_blocks());
    }

    for (int s = 0; s < n_stages; ++s) {
        NemoChonkOptions mo = opt_.model;
        mo.device = devs[(size_t)s];
        mo.block_begin = cuts[(size_t)s];
        mo.block_end = cuts[(size_t)(s + 1)];
        mo.host_tier_disabled = opt_.host_tier_disabled;
        if (s == 0) mo.vram_reserve_bytes += opt_.primary_vram_reserve_bytes;
        if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / (uint64_t)n_stages;
        stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)s], model_dir, mo));
    }

    if (n_stages >= 2) {
        peer_p2p_ = setup_link();
        pp_workers_ = std::make_unique<StageWorkerPool>(n_stages);
    }
}

NemoChonkPipeline::~NemoChonkPipeline() {
    for (auto& st : stages_) {
        if (st) st->save_hot_profile();
    }
    if (env_flag_on("XE_NC_STATS")) {
        for (size_t s = 0; s < stages_.size(); ++s) {
            std::printf("[nc-tier] stage%zu: %s\n", s, stages_[s]->tier_stats().c_str());
        }
        std::fflush(stdout);
    }
    ep_workers_.reset();
    pp_workers_.reset();
    for (auto& r : runtimes_) if (r) r->sync();
    release_pinned();
    for (auto ev : link_ready_evs_) if (ev) zeEventDestroy(ev);
    for (auto ev : link_free_evs_) if (ev) zeEventDestroy(ev);
    for (auto pool : link_pools_) if (pool) zeEventPoolDestroy(pool);
    stages_.clear();
    // Destroy runtimes in REVERSE order: runtimes_[1..N-1] borrow runtimes_[0]->context_, so they must free
    // their command lists / USM / modules BEFORE runtimes_[0] calls zeContextDestroy!
    while (!runtimes_.empty()) runtimes_.pop_back();
}

bool NemoChonkPipeline::setup_link() {
    const size_t n = stages_.size();
    link_p2p_.assign(n > 1 ? n - 1 : 0, 0);
    if (n < 2 || env_flag_on("XE_TP_NO_P2P")) return false;
    bool any_p2p = false;
    for (size_t s = 0; s + 1 < n; ++s) {
        if (!L0Runtime::can_access_peer(*runtimes_[s], *runtimes_[s + 1])) continue;
        ze_event_pool_handle_t pool = nullptr;
        ze_event_handle_t ready = nullptr;
        ze_event_handle_t free_ev = nullptr;
        if (!runtimes_[s]->create_host_event_pair(pool, ready, free_ev)) continue;
        ze_check(zeEventHostSignal(free_ev), "zeEventHostSignal(link_free)");
        stages_[s + 1]->link_consumer(runtimes_[s].get(), ready, free_ev);
        stages_[s]->link_producer(stages_[s + 1].get(), ready, free_ev);
        link_pools_.push_back(pool);
        link_ready_evs_.push_back(ready);
        link_free_evs_.push_back(free_ev);
        link_p2p_[s] = 1;
        any_p2p = true;
    }
    return any_p2p;
}

void NemoChonkPipeline::ensure_decode_pinned(size_t elems, size_t n_bufs) {
    if (decode_pinned_.size() >= n_bufs && decode_pinned_elems_ >= elems) return;
    release_pinned();
    decode_pinned_.resize(n_bufs, nullptr);
    for (size_t i = 0; i < n_bufs; ++i) {
        decode_pinned_[i] = runtimes_[0]->alloc_host(elems * sizeof(uint16_t));
    }
    decode_pinned_elems_ = elems;
}

void NemoChonkPipeline::release_pinned() {
    if (!runtimes_.empty()) {
        for (void* p : decode_pinned_) {
            if (p) runtimes_[0]->free_host(p);
        }
    }
    decode_pinned_.clear();
    decode_pinned_elems_ = 0;
}

void NemoChonkPipeline::ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    ep_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

int NemoChonkPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                               bool all_logits, bool skip_logits) {
    if (tp_mode_) {
        check_scratch_rows((int)tokens.size());
        tp_reserve_slot(active_slot_, pos + (int)tokens.size());
        const int nrows = all_logits ? (int)tokens.size() : 1;
        if (logits != nullptr && !skip_logits) {
            logits->resize((size_t)nrows * (size_t)config().vocab_size);
        }
        int tok0 = -1, tok1 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { tok1 = stages_[1]->forward(tokens, pos, logits, all_logits, skip_logits); });
        if (skip_logits) return -1;
        return (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
    }
    if (ep_mode_) {
        int tok0 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return tok0;
    }
    if (stages_.size() == 1) {
        return stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits);
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    int tok = -1;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const bool last = (s + 1 == stages_.size());
        tok = stages_[s]->forward_stage(tokens, pos, &io, last ? logits : nullptr,
                                        last ? all_logits : false, last ? skip_logits : true, nullptr);
    }
    if (skip_logits && !runtimes_.empty()) runtimes_.back()->sync();
    return tok;
}

void NemoChonkPipeline::forward_argmax_rows(const std::vector<int32_t>& tokens, int pos, std::vector<int>& out_toks) {
    if (tp_mode_) {
        check_scratch_rows((int)tokens.size());
        tp_reserve_slot(active_slot_, pos + (int)tokens.size());
        std::vector<int> t0, t1;
        std::vector<float> v0, v1;
        ep_parallel(
            [&] { stages_[0]->forward_argmax_rows(tokens, pos, nullptr, t0, &v0); },
            [&] { stages_[1]->forward_argmax_rows(tokens, pos, nullptr, t1, &v1); });
        out_toks.resize(t0.size());
        for (size_t i = 0; i < t0.size(); ++i) {
            out_toks[i] = (v1[i] > v0[i]) ? t1[i] : t0[i];
        }
        return;
    }
    if (ep_mode_) {
        ep_parallel(
            [&] { stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_toks, nullptr); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_argmax_rows(tokens, pos, nullptr, out_toks, nullptr);
        return;
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr);
    }
    stages_.back()->forward_argmax_rows(tokens, pos, &io, out_toks, nullptr);
}

static NemoChonkTopKRow merge_tp2_topk_row(const NemoChonkTopKRow& r0, const NemoChonkTopKRow& r1) {
    NemoChonkTopKRow m;
    const int n0 = std::min(r0.count, NemoChonkTopKRow::kShardK);
    const int n1 = std::min(r1.count, NemoChonkTopKRow::kShardK);
    for (int i = 0; i < n0; ++i) { m.val[i] = r0.val[i]; m.idx[i] = r0.idx[i]; }
    for (int i = 0; i < n1; ++i) { m.val[n0 + i] = r1.val[i]; m.idx[n0 + i] = r1.idx[i]; }
    m.count = n0 + n1;
    nc_sort_topk_row(m);
    m.tail_bound = std::max(r0.tail_bound, r1.tail_bound);
    return m;
}

void NemoChonkPipeline::forward_topk(const std::vector<int32_t>& tokens, int pos, bool all_rows,
                                     std::vector<NemoChonkTopKRow>& out_rows) {
    if (tp_mode_) {
        check_scratch_rows((int)tokens.size());
        tp_reserve_slot(active_slot_, pos + (int)tokens.size());
        std::vector<NemoChonkTopKRow> r0, r1;
        ep_parallel(
            [&] { stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, r0); },
            [&] { stages_[1]->forward_topk(tokens, pos, nullptr, all_rows, r1); });
        out_rows.resize(r0.size());
        for (size_t i = 0; i < r0.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (ep_mode_) {
        ep_parallel(
            [&] { stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, out_rows); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return;
    }
    if (stages_.size() == 1) {
        stages_[0]->forward_topk(tokens, pos, nullptr, all_rows, out_rows);
        return;
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    for (size_t s = 0; s + 1 < stages_.size(); ++s) {
        (void)stages_[s]->forward_stage(tokens, pos, &io, nullptr, false, true, nullptr);
    }
    stages_.back()->forward_topk(tokens, pos, &io, all_rows, out_rows);
}

void NemoChonkPipeline::forward_slots_topk(const std::vector<NemoChonkSlotRow>& rows, std::vector<NemoChonkTopKRow>& out_rows) {
    if (tp_mode_) {
        if (rows.empty() || (int)rows.size() > kNemoChonkSlotRowsMax) {
            throw std::runtime_error("NemoChonk: shared step needs 1.." + std::to_string(kNemoChonkSlotRowsMax) + " rows");
        }
        // Refuse a bad row before either rank runs: a throw inside one rank after a collective would poison the group.
        for (const auto& r : rows) {
            if (r.slot < 0 || r.pos < 0 || r.pos >= max_seq_len()) {
                throw std::runtime_error("NemoChonk: shared-step row outside its slot (slot " + std::to_string(r.slot) +
                                         ", position " + std::to_string(r.pos) + ")");
            }
        }
        // Both ranks hold the same slot state, so they take the same decisions; memory is mapped first, in series.
        for (const auto& r : rows) tp_reserve_slot(r.slot, r.pos + 1);
        std::vector<NemoChonkTopKRow> r0, r1;
        ep_parallel([&] { stages_[0]->forward_slots_topk(rows, r0); },
                    [&] { stages_[1]->forward_slots_topk(rows, r1); });
        if (r0.size() != rows.size() || r1.size() != rows.size()) {
            throw std::logic_error("NemoChonk: a rank returned the wrong number of shared-step rows");
        }
        out_rows.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        return;
    }
    if (stages_.size() != 1 || ep_mode_) throw std::runtime_error("NemoChonk: shared steps need one GPU or --tp 2");
    stages_[0]->forward_slots_topk(rows, out_rows);
}

void NemoChonkPipeline::mtp_propose_slots(const std::vector<NemoChonkSlotDraft>& reqs, std::vector<NemoChonkTopKRow>& out_rows,
                                          std::vector<bool>& ok) {
    if (!tp_mode_) {
        stages_[0]->mtp_propose_slots(reqs, out_rows, ok);
        return;
    }
    out_rows.assign(reqs.size(), {});
    ok.assign(reqs.size(), false);
    // Drafts only change how many tokens a step accepts, never which: the shared step verifies them exactly.
    if (reqs.empty() || env_flag_on("XE_NC_TP_NO_SLOT_MTP")) return;
    for (const auto& r : reqs) {
        if (r.slot < 0 || r.pos < 0 || r.pos >= max_seq_len()) return;  // no draft; the shared step refuses the row
    }
    for (const auto& r : reqs) tp_reserve_slot(r.slot, r.pos + 1);
    std::vector<NemoChonkTopKRow> r0, r1;
    std::vector<bool> ok0, ok1;
    ep_parallel([&] { stages_[0]->mtp_propose_slots(reqs, r0, ok0); },
                [&] { stages_[1]->mtp_propose_slots(reqs, r1, ok1); });
    for (size_t i = 0; i < reqs.size() && i < ok0.size() && i < ok1.size(); ++i) {
        if (!ok0[i] || !ok1[i]) continue;
        out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        ok[i] = true;
    }
}

void NemoChonkPipeline::rollback_slot(int slot, int keep_pos) {
    if (tp_mode_) {
        for (int r = 0; r < 2; ++r) stages_[(size_t)r]->rollback_slot(slot, keep_pos);
        return;
    }
    stages_[0]->rollback_slot(slot, keep_pos);
}

bool NemoChonkPipeline::slot_memory_fits(int slot, int tokens) {
    if (!tp_mode_) return stages_[0]->slot_memory_fits(slot, tokens);
    return nc_reserve_all_ranks(2, [&](int r) { return stages_[(size_t)r]->slot_memory_fits(slot, tokens); },
                                [] { return false; });
}

void NemoChonkPipeline::release_slot_memory(int slot) {
    if (tp_mode_) {
        for (int r = 0; r < 2; ++r) stages_[(size_t)r]->release_slot_memory(slot);
        return;
    }
    stages_[0]->release_slot_memory(slot);
}

bool NemoChonkPipeline::slot_prefix_mapped(int slot, int tokens) const {
    return std::all_of(stages_.begin(), stages_.end(), [&](const auto& st) { return st->slot_prefix_mapped(slot, tokens); });
}

void NemoChonkPipeline::copy_slot_prefix(int src, int dst, int tokens) {
    for (auto& st : stages_) st->copy_slot_prefix(src, dst, tokens);
}

void NemoChonkPipeline::set_make_room(std::function<bool()> fn) {
    if (tp_mode_) {
        make_room_ = std::move(fn);
        for (int r = 0; r < 2; ++r) stages_[(size_t)r]->set_make_room({});
        return;
    }
    stages_[0]->set_make_room(std::move(fn));
}

int NemoChonkPipeline::slot_memory_tokens() const {
    if (tp_mode_) return std::min(stages_[0]->slot_memory_tokens(), stages_[1]->slot_memory_tokens());
    return stages_[0]->slot_memory_tokens();
}

void NemoChonkPipeline::check_scratch_rows(int rows) const {
    for (const auto& st : stages_) {
        const int cap = st->scratch_rows_reserved();
        if (cap > 0 && rows > cap) {
            throw std::runtime_error("NemoChonk: a forward of " + std::to_string(rows) + " rows exceeds the " +
                                     std::to_string(cap) + " rows of scratch reserved at load for the slots");
        }
    }
}

void NemoChonkPipeline::tp_reserve_slot(int slot, int tokens) {
    if (!tp_mode_ || opt_.model.slots <= 1) return;
    const bool ok = nc_reserve_all_ranks(
        2, [&](int r) { return stages_[(size_t)r]->reserve_slot_memory(slot, tokens); },
        [&] { return make_room_ ? make_room_() : false; });
    if (!ok) {
        throw std::runtime_error("NemoChonk: the shared KV memory (" + std::to_string(slot_memory_tokens()) +
                                 " tokens for all requests) is used up");
    }
}

void NemoChonkPipeline::regather_topk(int rows, float width, std::vector<NemoChonkTopKRow>& out_rows) {
    bool ok0 = false, ok1 = true;
    if (tp_mode_) {
        std::vector<NemoChonkTopKRow> r0, r1;
        ep_parallel([&] { ok0 = stages_[0]->regather_topk(rows, width, r0); },
                    [&] { ok1 = stages_[1]->regather_topk(rows, width, r1); });
        if (ok0 && ok1) {
            out_rows.resize((size_t)rows);
            for (size_t i = 0; i < out_rows.size(); ++i) out_rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
        }
    } else {
        ok0 = stages_[0]->regather_topk(rows, width, out_rows);
    }
    if (!ok0 || !ok1) out_rows.assign((size_t)rows, {});  // empty rows are never certified
}

void NemoChonkPipeline::read_last_logits_row(int row, std::vector<float>& out_row) {
    const int V = config().vocab_size;
    out_row.resize((size_t)V);
    if (tp_mode_) {
        const int v_off1 = stages_[1]->vocab_shard_offset();
        ep_parallel(
            [&] { stages_[0]->read_last_logits_row(row, out_row.data()); },
            [&] { stages_[1]->read_last_logits_row(row, out_row.data() + v_off1); });
    } else if (ep_mode_) {
        stages_[0]->read_last_logits_row(row, out_row.data());
    } else {
        stages_.back()->read_last_logits_row(row, out_row.data());
    }
}

void NemoChonkPipeline::read_top64_and_mass_rows(int rows, const float* temperatures, NemoChonkTop64MassRow* out) {
    if (rows < 1 || rows > NemoChonkModel::kMaxVerify || !temperatures || !out) {
        throw std::runtime_error("NemoChonk: read_top64_and_mass_rows invalid arguments");
    }
    if (tp_mode_) {
        std::vector<GpuTop64Mass> m0((size_t)rows), m1((size_t)rows);
        ep_parallel(
            [&] { stages_[0]->read_top64_and_mass_rows(rows, temperatures, m0.data()); },
            [&] { stages_[1]->read_top64_and_mass_rows(rows, temperatures, m1.data()); });
        const int v0 = stages_[1]->vocab_shard_offset();
        const int v1 = config().vocab_size - v0;
        for (int r = 0; r < rows; ++r) {
            out[r].s0 = m0[(size_t)r];
            out[r].s1 = m1[(size_t)r];
            out[r].v0 = v0;
            out[r].v1 = v1;
            out[r].is_tp2 = true;
        }
        return;
    }
    const int V = config().vocab_size;
    std::vector<GpuTop64Mass> m((size_t)rows);
    (ep_mode_ ? stages_[0] : stages_.back())->read_top64_and_mass_rows(rows, temperatures, m.data());
    for (int r = 0; r < rows; ++r) {
        out[r].s0 = m[(size_t)r];
        out[r].v0 = V;
        out[r].v1 = 0;
        out[r].is_tp2 = false;
    }
}

int NemoChonkPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                               bool capture_mtp, const std::function<bool()>& abort_fn) {
    reset();
    return prefill_from(prompt, 0, chunk, logits, capture_mtp, abort_fn, false);
}

int NemoChonkPipeline::prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk,
                                    std::vector<float>* logits, bool capture_mtp,
                                    const std::function<bool()>& abort_fn, bool skip_output,
                                    const std::function<bool(int)>& on_progress) {
    const int total = (int)prompt.size();
    if (start_pos >= total) return -1;
    tp_reserve_slot(active_slot_, total);
    if (capture_mtp && start_pos == 0) {
        for (auto& st : stages_) st->mtp_begin(total);
    }
    const bool is_3tier = !stages_.empty() &&
                          std::all_of(stages_.begin(), stages_.end(),
                                      [](const auto& s) { return s && s->is_3tier(); });
    const int env_chunk = nc_env_prefill_chunk();
    const int rem_toks = total - start_pos;
    const bool wide_on = !stages_.empty() &&
                         std::all_of(stages_.begin(), stages_.end(),
                                     [](const auto& s) { return s && s->wide_sweep_enabled(); });
    // 1-Sweep Strip-Layered Wide Prefill for 3-tier Flash 422B (--pp 2 & --tp 2!) / 1x-GPU Nano 95B:
    // Reads all 512 experts per MoE layer ONCE across up to 32,768 tokens (parallel 256+256 on --tp 2 -> 1,000-1,800+ tok/s!).
    // Outside EXL3 it adds the experts of a token with float atomics, so its bits depend on the GPU's scheduling: it runs
    // only with one slot and streamed experts. EXL3 on one GPU reduces in router order and also runs with several slots;
    // EXL3 on --tp 2 has no ordered reduction across ranks and always takes the chunked prefill (nc_wide_sweep_enabled).
    // One decision for every rank: every stage must have it enabled, and the smallest scratch any of them froze at load
    // must hold it.
    int frozen_rows = 0;
    for (const auto& s : stages_) {
        const int r = s ? s->scratch_rows_reserved() : 0;
        if (r > 0 && (frozen_rows == 0 || r < frozen_rows)) frozen_rows = r;
    }
    int wide_max = 0;
    // DFlash2 consumes the five readouts together after each ordinary chunk.
    // A wide sweep would overwrite early rows before all taps are available.
    if (is_3tier && !has_dflash() && nc_use_wide_prefill(wide_on, ep_mode_, rem_toks, frozen_rows)) {
        if (config().exl3_mul1) {
            for (auto& st : stages_) {
                const int r = st->prepare_exl3_wide_rows();
                wide_max = (wide_max == 0) ? r : std::min(wide_max, r);
                if (r == 0) { wide_max = 0; break; }
            }
        } else {
            wide_max = 32768;
            if (const char* ev = std::getenv("XE_NC_WIDE_MAX")) {
                const int v = std::atoi(ev);
                if (v >= kNcWideStrip && v <= 65536) wide_max = v;
            }
        }
    }
    if (wide_max > 0) {
        const int max_block = std::min(rem_toks, wide_max);
        // Single shared pinned USM h_streams in shared Level-Zero context -> -2.21 GiB RAM & 14 GB/s DMA on ALL GPUs!
        struct PinnedStreamsGuard {
            std::vector<std::unique_ptr<L0Runtime>>* rts = nullptr;
            uint16_t* ptr0 = nullptr;
            ~PinnedStreamsGuard() {
                if (rts) {
                    for (auto& r : *rts) if (r) r->sync();
                    if (!rts->empty() && (*rts)[0] && ptr0) (*rts)[0]->free_host(ptr0);
                }
            }
        } psg{&runtimes_, nullptr};
        const size_t hs_bytes = (size_t)max_block * 3ULL * (size_t)config().dim * sizeof(uint16_t);
        psg.ptr0 = static_cast<uint16_t*>(runtimes_[0]->alloc_host_cached(hs_bytes, 4096));
        int tok = -1;
        for (int p = start_pos; p < total; p += wide_max) {
            if (abort_fn && abort_fn()) return -1;
            const int n = std::min(wide_max, total - p);
            const bool is_last_block = (p + n >= total);
            const bool do_skip = skip_output || !is_last_block;
            std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
            if (tp_mode_) {
                if (!do_skip && logits != nullptr) logits->resize((size_t)config().vocab_size);
                NcRankAbort both(abort_fn);
                int tok0 = -1, tok1 = -1;
                ep_parallel(
                    [&] { tok0 = stages_[0]->forward_stage_wide_3tier(slice, p, psg.ptr0, do_skip ? nullptr : logits, do_skip, both.rank(0)); },
                    [&] { tok1 = stages_[1]->forward_stage_wide_3tier(slice, p, psg.ptr0, do_skip ? nullptr : logits, do_skip, both.rank(1)); });
                if (abort_fn && abort_fn()) return -1;
                if (!do_skip) tok = (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
            } else {
                for (size_t s = 0; s < stages_.size(); ++s) {
                    const bool last_s = (s + 1 == stages_.size());
                    tok = stages_[s]->forward_stage_wide_3tier(slice, p, psg.ptr0,
                                                               (last_s && !do_skip) ? logits : nullptr,
                                                               last_s ? do_skip : true, &abort_fn);
                    if (abort_fn && abort_fn()) return -1;
                }
            }
            if (on_progress && !on_progress(p + n)) return -1;
        }
        return tok;
    }
    // Single-slot resident TP2 MXFP4 (<=256K): 6144 rows cuts MoE weight streaming passes by 33%
    // (1.5x more tokens per expert tile) while keeping WY scratch L2-resident (512-row sliced).
    const bool allow_chunk6144 = !is_3tier && tp_mode_ && !has_dflash() && !config().exl3_mul1 &&
                                 frozen_rows == 0 && opt_.model.slots == 1 &&
                                 opt_.model.max_seq_len <= 270336 && !env_flag_on("XE_NC_NO_CHUNK6144");
    const int base_step = nc_prefill_step(env_chunk, chunk, is_3tier, tp_mode_, config().exl3_mul1);
    const int max_step = allow_chunk6144 ? 6144 : 4096;
    const int step = has_dflash() ? dflash_prefill_step(chunk)
                   : (allow_chunk6144 && env_chunk == 0 && chunk == 0) ? 6144
                   : std::min(max_step, base_step);
    check_scratch_rows(std::min(step, total - start_pos));
    int tok = -1;

    // True N-GPU wave-pipelined chunk prefill for PP >= 2 (2x, 4x, 8x... GPUs!):
    // Overlaps ALL S GPUs simultaneously using 2*(S-1) double-buffered pinned host handoff slots -> ~S*0.92x speedup, bit-exact!
    if (!ep_mode_ && !tp_mode_ && stages_.size() >= 2 && pp_workers_ != nullptr && (total - start_pos) > step) {
        std::vector<std::pair<int, int>> chunks;
        for (int p = start_pos; p < total; p += step) {
            chunks.push_back({p, std::min(step, total - p)});
        }
        const int S = (int)stages_.size();
        const int nc = (int)chunks.size();
        ensure_decode_pinned((size_t)step * 3ULL * (size_t)config().dim, (size_t)(2 * (S - 1)));
        const int total_waves = nc + S - 1;
        for (int wave = 0; wave < total_waves; ++wave) {
            if (abort_fn && abort_fn()) return -1;
            std::vector<std::vector<int32_t>> slices((size_t)S);
            std::vector<NemoChonkStageState> ios((size_t)S);
            std::vector<int> pos_s((size_t)S, 0);
            std::vector<bool> run_s((size_t)S, false);
            int last_tok = -1;
            bool got_last = false;
            for (int s = 0; s < S; ++s) {
                const int c = wave - s;
                if (c < 0 || c >= nc) continue;
                run_s[(size_t)s] = true;
                pos_s[(size_t)s] = chunks[(size_t)c].first;
                const int n_c = chunks[(size_t)c].second;
                slices[(size_t)s].assign(prompt.begin() + pos_s[(size_t)s], prompt.begin() + pos_s[(size_t)s] + n_c);
                ios[(size_t)s].start_pos = pos_s[(size_t)s];
                ios[(size_t)s].streams_pinned_elems = decode_pinned_elems_;
                ios[(size_t)s].allow_p2p = false;
                ios[(size_t)s].via_p2p = false;
                if (s > 0) {
                    ios[(size_t)s].streams_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * (s - 1) + (c & 1))]);
                }
                if (s + 1 < S) {
                    ios[(size_t)s].out_streams_pinned = static_cast<uint16_t*>(decode_pinned_[(size_t)(2 * s + (c & 1))]);
                }
            }
            std::vector<std::function<void()>> jobs((size_t)S);
            for (int s = 0; s < S; ++s) {
                if (!run_s[(size_t)s]) continue;
                const bool is_last_stage = (s + 1 == S);
                const bool is_last_chunk = (wave - s == nc - 1);
                const bool do_skip_s = !is_last_stage || skip_output || !is_last_chunk;
                jobs[(size_t)s] = [&, s, is_last_stage, is_last_chunk, do_skip_s] {
                    int t_out = stages_[(size_t)s]->forward_stage(
                        slices[(size_t)s], pos_s[(size_t)s], &ios[(size_t)s],
                        do_skip_s ? nullptr : logits, false, do_skip_s, &abort_fn);
                    if (is_last_stage) {
                        if (do_skip_s) runtimes_[(size_t)s]->sync();
                        if (is_last_chunk) { last_tok = t_out; got_last = true; }
                    }
                };
            }
            pp_workers_->run(jobs);
            if (got_last) tok = last_tok;
            if (on_progress && wave >= S - 1) {
                const int done_c = wave - (S - 1);
                if (done_c >= 0 && done_c < nc && !on_progress(chunks[(size_t)done_c].first + chunks[(size_t)done_c].second))
                    return -1;
            }
        }
        return tok;
    }

    for (int p = start_pos; p < total; p += step) {
        if (abort_fn && abort_fn()) return -1;
        const int n = std::min(step, total - p);
        const bool is_last_chunk = (p + n >= total);
        std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
        const bool do_skip = skip_output || !is_last_chunk;
        if (tp_mode_) {
            if (!do_skip && logits != nullptr) {
                logits->resize((size_t)config().vocab_size);
            }
            NcRankAbort both(abort_fn);
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, both.rank(0)); },
                [&] { tok1 = stages_[1]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, both.rank(1)); });
            if (!do_skip) {
                tok = (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
            }
            if (has_dflash()) {
                if (abort_fn && abort_fn()) return -1;
                dflash_commit(p, n);
            }
        } else if (ep_mode_) {
            NcRankAbort both(abort_fn);
            int tok0 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, both.rank(0)); },
                [&] { (void)stages_[1]->forward_stage(slice, p, nullptr, nullptr, false, true, both.rank(1)); });
            tok = tok0;
        } else if (stages_.size() == 1) {
            tok = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn);
            if (has_dflash()) {
                if (abort_fn && abort_fn()) return -1;
                dflash_commit(p, n);
            }
        } else {
            const size_t elems = slice.size() * 3ULL * (size_t)config().dim;
            ensure_decode_pinned(elems);
            NemoChonkStageState io;
            io.start_pos = p;
            io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
            io.streams_pinned_elems = decode_pinned_elems_;
            for (size_t s = 0; s < stages_.size(); ++s) {
                const bool last_stage = (s + 1 == stages_.size());
                tok = stages_[s]->forward_stage(slice, p, &io, (last_stage && !do_skip) ? logits : nullptr,
                                                false, !last_stage || do_skip, &abort_fn);
                if (abort_fn && abort_fn()) return -1;
            }
        }
        if (on_progress && !on_progress(p + n)) return -1;
    }
    return tok;
}

NemoChonkPipeline::PrefixSnap NemoChonkPipeline::capture_prefix_snapshot() {
    PrefixSnap ps;
    ps.has_mtp = has_mtp();
    ps.stages.reserve(stages_.size());
    for (auto& st : stages_) ps.stages.push_back(st->capture_prefix_snapshot());
    return ps;
}

void NemoChonkPipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage count mismatch");
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        stages_[s]->restore_prefix_snapshot(snap.stages[s]);
    }
}

void NemoChonkPipeline::activate_slot(int slot) {
    if (opt_.model.slots <= 1) return;
    for (auto& st : stages_) st->activate_slot(slot);
    active_slot_ = slot;
}

void NemoChonkPipeline::rollback(int keep_pos) {
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->rollback(keep_pos); }, [&] { stages_[1]->rollback(keep_pos); });
    } else {
        for (auto& st : stages_) st->rollback(keep_pos);
    }
}

void NemoChonkPipeline::set_embed_overrides(const std::vector<NemoChonkEmbedSpan>& spans) {
    for (auto& s : stages_) s->set_embed_overrides(spans);
}

void NemoChonkPipeline::clear_embed_overrides() {
    for (auto& s : stages_) s->clear_embed_overrides();
}

void NemoChonkPipeline::reset() {
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->reset(); }, [&] { stages_[1]->reset(); });
    } else {
        for (auto& st : stages_) st->reset();
    }
}

const NemoChonkConfig& NemoChonkPipeline::config() const { return stages_.front()->config(); }
int NemoChonkPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }
bool NemoChonkPipeline::has_dflash() const { return stages_[0]->has_dflash(); }

int NemoChonkPipeline::dflash_prefill_step(int chunk) const {
    const bool tiered = !stages_.empty() &&
                        std::all_of(stages_.begin(), stages_.end(),
                                    [](const auto& s) { return s && s->is_3tier(); });
    return std::min(2048, nc_prefill_step(nc_env_prefill_chunk(), chunk, tiered, tp_mode_, config().exl3_mul1));
}

void NemoChonkPipeline::dflash_sampling(float temperature, float min_p) {
    if (tp_mode_) {
        for (int r = 0; r < 2; ++r) stages_[(size_t)r]->dflash_sampling(temperature, min_p);
        return;
    }
    stages_[0]->dflash_sampling(temperature, min_p);
}

void NemoChonkPipeline::dflash_commit(int pos, int count) {
    if (tp_mode_) {
        ep_parallel([&] { stages_[0]->dflash_commit(pos, count); },
                    [&] { stages_[1]->dflash_commit(pos, count); });
        return;
    }
    stages_[0]->dflash_commit(pos, count);
}

int NemoChonkPipeline::dflash_propose(int anchor, int pos, int k, std::vector<int32_t>& out) {
    const auto plan = dflash_plan(anchor, pos, k, false, 1.f);
    out.assign(plan.tokens.begin(), plan.tokens.begin() + plan.count);
    return plan.count;
}

NcDFlashTree NemoChonkPipeline::dflash_plan(int anchor, int pos, int k, bool branch, float temperature,
                                            const NcDFlashDraw& draw) {
    if (!tp_mode_) {
        return stages_[0]->dflash_plan(anchor, pos, k, branch, temperature, draw);
    }
    std::vector<NemoChonkTopKRow> c0, c1;
    ep_parallel([&] { stages_[0]->dflash_predict_candidates(anchor, pos, k, c0); },
                [&] { stages_[1]->dflash_predict_candidates(anchor, pos, k, c1); });
    if (c0.size() != c1.size())
        throw std::logic_error("NemoChonk DFlash2: TP-2 candidate row mismatch");
    std::vector<NemoChonkTopKRow> merged(c0.size());
    for (size_t i = 0; i < c0.size(); ++i) {
        merged[i] = merge_tp2_topk_row(c0[i], c1[i]);
        merged[i].count = std::min(merged[i].count, nc_dflash_detail::kTop);
    }
    return stages_[0]->dflash_propose_from_candidates(anchor, k, merged, branch, temperature, draw);
}

void NemoChonkPipeline::tree_forward(int anchor, int pos, const NcDFlashTree& plan, std::vector<NemoChonkTopKRow>& rows) {
    if (!tp_mode_) {
        stages_[0]->tree_forward(anchor, pos, plan, rows);
        return;
    }
    std::vector<NemoChonkTopKRow> r0, r1;
    ep_parallel([&] { stages_[0]->tree_forward(anchor, pos, plan, r0); },
                [&] { stages_[1]->tree_forward(anchor, pos, plan, r1); });
    if (r0.size() != r1.size())
        throw std::logic_error("NemoChonk DFlash2: TP-2 tree verify row mismatch");
    rows.resize(r0.size());
    for (size_t i = 0; i < r0.size(); ++i) rows[i] = merge_tp2_topk_row(r0[i], r1[i]);
}

void NemoChonkPipeline::tree_commit(int pos, const NcDFlashTree& plan, int last) {
    if (tp_mode_) {
        ep_parallel([&] { stages_[0]->tree_commit(pos, plan, last); },
                    [&] { stages_[1]->tree_commit(pos, plan, last); });
        return;
    }
    stages_[0]->tree_commit(pos, plan, last);
}

bool NemoChonkPipeline::has_mtp() const { return (ep_mode_ || tp_mode_) ? stages_[0]->has_mtp() : stages_.back()->has_mtp(); }

int NemoChonkPipeline::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        tp_reserve_slot(active_slot_, pos + k);  // MTP KV of the drafts lives in the slot memory too
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        int32_t cur_tok = hist.at((size_t)pos);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    tok0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    tok1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
                });
            int draft_tok = tp_mode_
                ? ((stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0)
                : tok0;
            if (draft_tok < 0) break;
            out_drafts.push_back(draft_tok);
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose(hist, pos, k, out_drafts);
}

int NemoChonkPipeline::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                           const NemoChonkModel::MtpSampleFn& sample_fn,
                                           std::vector<int32_t>& out_drafts,
                                           std::vector<std::vector<int>>& out_q_ids,
                                           std::vector<std::vector<float>>& out_q_probs) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        tp_reserve_slot(active_slot_, pos + k);  // MTP KV of the drafts lives in the slot memory too
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        int32_t cur_tok = hist.at((size_t)pos);
        std::vector<float> logits;
        if (tp_mode_) logits.resize((size_t)config().vocab_size);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int rc0 = -1, rc1 = -1;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    rc0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    rc1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, tp_mode_ ? &logits : nullptr);
                });
            if (rc0 < 0 || (tp_mode_ && rc1 < 0)) break;
            std::vector<int> q_ids;
            std::vector<float> q_probs;
            int draft_tok = sample_fn(logits.data(), config().vocab_size, q_ids, q_probs);
            out_drafts.push_back(draft_tok);
            out_q_ids.push_back(std::move(q_ids));
            out_q_probs.push_back(std::move(q_probs));
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose_sampled(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

int NemoChonkPipeline::mtp_propose_sampled_topk(const std::vector<int32_t>& hist, int pos, int k,
                                                const NemoChonkModel::MtpTopKSampleFn& sample_fn,
                                                std::vector<int32_t>& out_drafts,
                                                std::vector<std::vector<int>>& out_q_ids,
                                                std::vector<std::vector<float>>& out_q_probs) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        tp_reserve_slot(active_slot_, pos + k);  // MTP KV of the drafts lives in the slot memory too
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        // The peak of q gates the current proposal. After submission, the sampled
        // probability can determine whether to draft another token.
        float conf_base = (!stages_.empty() && stages_[0]->is_3tier()) ? 0.50f : 0.0f;
        if (const char* ce = std::getenv("XE_NC_MTP_CONF")) {
            conf_base = std::strtof(ce, nullptr);
        }
        int32_t cur_tok = hist.at((size_t)pos);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            NemoChonkTopKRow r0, r1;
            bool ok0 = false, ok1 = false;
            ep_parallel(
                [&] {
                    if (step == 0) stages_[0]->mtp_catchup(hist, pos - 1);
                    ok0 = stages_[0]->mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, r0);
                },
                [&] {
                    if (step == 0) stages_[1]->mtp_catchup(hist, pos - 1);
                    ok1 = stages_[1]->mtp_step_topk(cur_tok, step == 0, pos - 1, pos - 1 + step, r1);
                });
            if (!ok0 || (tp_mode_ && !ok1)) break;
            const NemoChonkTopKRow merged = tp_mode_ ? merge_tp2_topk_row(r0, r1) : r0;
            std::vector<int> q_ids;
            std::vector<float> q_probs;
            int draft_tok = sample_fn(merged, q_ids, q_probs);
            float p_draft = 1.0f;
            if (conf_base > 0.0f && !q_ids.empty()) {
                p_draft = 0.0f;
                for (size_t qi = 0; qi < q_ids.size() && qi < q_probs.size(); ++qi) {
                    if (q_ids[qi] == draft_tok) { p_draft = q_probs[qi]; break; }
                }
                const float accept_thr = std::min(0.95f, conf_base + 0.12f * (float)step);
                if (!nc_confident_proposal(q_probs, accept_thr)) break;
            }
            out_drafts.push_back(draft_tok);
            out_q_ids.push_back(std::move(q_ids));
            out_q_probs.push_back(std::move(q_probs));
            cur_tok = draft_tok;
            ++produced;
            if (conf_base > 0.0f && step + 1 < k_clamped) {
                const float cont_thr = std::min(0.95f, conf_base + 0.15f + 0.15f * (float)step);
                if (p_draft < cont_thr) break;
            }
        }
        return produced;
    }
    return stages_.back()->mtp_propose_sampled_topk(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

std::string NemoChonkPipeline::mtp_stats() const {
    return (ep_mode_ || tp_mode_) ? stages_[0]->mtp_stats() : stages_.back()->mtp_stats();
}

std::string NemoChonkPipeline::describe() const {
    std::ostringstream os;
    os << (tp_mode_ ? "tp=2" : (ep_mode_ ? "ep=2" : ("pp=" + std::to_string(stages_.size()))));
    if (ep_mode_ || tp_mode_) os << (ep_peer_.p2p ? "(p2p)" : "(host)");
    else if (stages_.size() > 1) os << (peer_p2p_ ? "(p2p)" : "(host)");
    for (size_t s = 0; s < stages_.size(); ++s) {
        os << " | " << stages_[s]->describe();
    }
    return os.str();
}

std::string NemoChonkPipeline::tier_stats() const {
    std::ostringstream os;
    for (size_t s = 0; s < stages_.size(); ++s) {
        if (s) os << " | ";
        os << "s" << s << ":" << stages_[s]->tier_stats();
    }
    return os.str();
}

} // namespace xe2
