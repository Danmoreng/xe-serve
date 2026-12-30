// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "sampler.hpp"
#include "sampling_params.hpp"
#include "structured_output.hpp"
#include "xe_core/coupled_gumbel.hpp"
#include "xe_core/step_graph_key.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace xe2 {

// A compact, request-local exact form of the sampler's penalty and OpenAI logit-bias state.
// It never folds a finite penalty into the [-100] veto rule: hard vetoes come only from an
// explicit bias <= -100 or the separate suppressed-token marker.
class GpuLogitFilterPlan {
public:
    static constexpr int kMaxSparseItems = 4096;
    struct Item { int32_t id; float rep_penalty = 1.0f; float add_bias = -0.0f; int count = 0; bool biased = false; };
private:
    int vocab_, capacity_, window_, suppressed_;
    float rep_, presence_, frequency_;
    std::vector<int16_t> index_;
    std::vector<Item> items_;
    std::vector<int> recent_;
    size_t oldest_ = 0;
    bool fits_ = true;
    bool counts() const { return presence_ != 0 || frequency_ != 0; }
    Item* ensure(int id) {
        if (id < 0 || id >= vocab_ || !fits_) return nullptr;
        auto& slot = index_[id];
        if (slot >= 0) return &items_[slot];
        if ((int)items_.size() == capacity_) { fits_ = false; return nullptr; }
        slot = static_cast<int16_t>(items_.size());
        items_.push_back({id});
        return &items_.back();
    }
    void evict(int id) {
        if (id < 0 || id >= vocab_ || index_.empty()) return;
        const int pos = index_[id];
        if (pos < 0) return;
        auto& item = items_[pos];
        if (--item.count || item.biased || rep_ != 1.0f) return;
        item = items_.back();
        index_[item.id] = static_cast<int16_t>(pos);
        items_.pop_back();
        index_[id] = -1;
    }
public:
    GpuLogitFilterPlan(const SamplingParams& p, int vocab_size, std::span<const int> prompt = {},
                       int max_sparse_items = kMaxSparseItems)
        : vocab_(vocab_size), capacity_(std::clamp(max_sparse_items, 0, kMaxSparseItems)),
          window_(p.penalty_last_n), suppressed_(p.suppressed_token_id), rep_(p.repetition_penalty),
          presence_(p.presence_penalty), frequency_(p.frequency_penalty) {
        if (vocab_ <= 0 || p.logit_bias.size() > SamplingParams::kMaxLogitBias) { fits_ = false; return; }
        if (!p.has_penalties()) return;
        index_.assign(vocab_, -1);
        items_.reserve(std::min(capacity_, vocab_));
        // Never allocate a client-controlled INT_MAX window. Stay exact until storage runs out, then fall back.
        if (counts() && window_ > 0) recent_.reserve(std::min(window_, 1 << 20));
        for (auto [id, bias] : p.logit_bias) if (auto* it = ensure(id)) {
            it->add_bias = bias;
            it->biased = true;
        }
        if (rep_ != 1.0f) for (int id : prompt) if (auto* it = ensure(id)) it->rep_penalty = rep_;
    }
    bool push_generated(int id) {
        if (!fits_ || (!counts() && rep_ == 1.0f)) return fits_;
        if (counts() && window_ > 0) {
            if (recent_.size() < static_cast<size_t>(window_)) {
                if (recent_.size() == recent_.capacity()) {
                    fits_ = false;
                    return false;
                }
                recent_.push_back(id);
            } else {
                evict(recent_[oldest_]);
                recent_[oldest_] = id;
                if (++oldest_ == recent_.size()) oldest_ = 0;
            }
        }
        if (auto* it = ensure(id)) {
            it->rep_penalty = rep_;
            if (counts() && ++it->count > (1 << 24)) fits_ = false; // exact float wire count
        }
        return fits_;
    }
    bool fits() const { return fits_; }
    int vocab_size() const { return vocab_; }
    int suppressed_token_id() const { return suppressed_; }
    std::span<const Item> items() const { return items_; }
    float presence_penalty() const { return presence_; }
    float frequency_penalty() const { return frequency_; }
    float repetition_penalty() const { return rep_; }
    bool vetoes(int id) const {
        return id == suppressed_ || (id >= 0 && id < vocab_ && !index_.empty() && index_[id] >= 0 &&
                                    items_[index_[id]].add_bias <= -100.0f);
    }
};

// Shape validation is total and happens before any CPU or device write. A false return means the
// caller must use its existing CPU path; distinct suppression IDs are irreconcilable.
inline bool gpu_filter_compatible(const GpuLogitFilterPlan& plan, int V, GrammarGpuMaskView m) {
    using Kind = GrammarGpuMaskView::Kind;
    if (!plan.fits() || plan.vocab_size() != V || (m.vocab_size && m.vocab_size != V)) return false;
    if (m.suppressed_token_id >= 0 && plan.suppressed_token_id() >= 0 &&
        m.suppressed_token_id != plan.suppressed_token_id()) return false;
    if (m.kind == Kind::Passthrough) return true;
    if (m.kind == Kind::ForcedSingle && (m.forced_token_id < 0 || m.forced_token_id >= V ||
        plan.vetoes(m.forced_token_id) || m.forced_token_id == m.suppressed_token_id)) return false;
    return m.bitmask_words && m.num_words == 1 + (V - 1) / 32;
}

// Independent CPU oracle for the device path. The arithmetic deliberately mirrors TokenPenaltyState:
// sign-sensitive repetition and count penalties in double, one clamp-and-narrow, then the OpenAI bias
// in float. The neutral unbiased stamp is negative zero and is not added unless explicitly biased here.
inline bool apply_gpu_filter_plan_cpu_ref(float* logits, int V, const GpuLogitFilterPlan& plan,
                                          GrammarGpuMaskView mask = {}) {
    if (!logits || !gpu_filter_compatible(plan, V, mask)) return false;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    for (const auto& item : plan.items()) {
        float& v = logits[item.id];
        if (item.add_bias <= -100.0f) { v = blocked; continue; }
        if (!std::isfinite(v)) continue;
        double x = v;
        if (item.rep_penalty != 1.0f) x = x > 0.0 ? x / item.rep_penalty : x * item.rep_penalty;
        if (item.count) x -= plan.presence_penalty() + (double)plan.frequency_penalty() * item.count;
        constexpr double limit = std::numeric_limits<float>::max();
        v = static_cast<float>(std::clamp(x, -limit, limit));
        if (item.biased) v += item.add_bias;
    }
    if (mask.kind != GrammarGpuMaskView::Kind::Passthrough)
        for (int i = 0; i < V; ++i) if (!(mask.bitmask_words[i >> 5] & (1u << (i & 31)))) logits[i] = blocked;
    const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
    if (veto >= 0 && veto < V) logits[veto] = blocked;
    return true;
}

// Device-side wrapper. Runtime must outlive the object; the pinned host stamp and device slab are
// persistent runtime allocations rather than per-request temporary DMA buffers.
// Double-buffered (2 slots):
//   - Legacy apply() / after_sync() operate on slot 0 with exact base pointers (100% backwards-compatible).
//   - Zero-wait graph-recordable path: prepare_upload_slot(slot, ...) packs and uploads outside the graph
//     (or on immediate/BCS), then launch_slot(logits, ..., prepared) launches inside recorded or immediate lists.
template<class Runtime, class Module>
class GpuLogitFilterDevice {
    using Kernel = decltype(std::declval<Runtime&>().try_get_kernel(std::declval<Module>(), ""));
    Runtime& rt_;
    int vocab_;
    Kernel sparse_ = nullptr, mask_ = nullptr;
    std::byte* host_ = nullptr;
    std::byte* device_ = nullptr;
    size_t slot_bytes_ = 0;
    size_t alloc_bytes_ = 0;
    std::array<bool, 2> pending_{false, false};
    int next_upload_slot_ = 0;

    std::byte* host_slot(int slot) const noexcept { return host_ + static_cast<size_t>(slot & 1) * slot_bytes_; }
    std::byte* device_slot(int slot) const noexcept { return device_ + static_cast<size_t>(slot & 1) * slot_bytes_; }

public:
    struct PreparedSlot {
        int slot = 0;
        int n = 0;
        size_t mask_offset = 0;
        bool has_bitmask = false;
        int veto = -1;
        size_t upload_bytes = 0;
    };

    GpuLogitFilterDevice(Runtime& rt, Module mod_xe2_256, std::type_identity_t<Module> mod_xe2_128, int vocab_size)
        : rt_(rt), vocab_(vocab_size) {
        for (auto mod_xe2_cand : {mod_xe2_128, mod_xe2_256}) {
            if (!mod_xe2_cand) continue;
            sparse_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_sparse_penalties_f32");
            mask_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_bitmask_f32");
            if (sparse_ && mask_) break;
        }
        if (!sparse_ || !mask_ || vocab_ <= 0) return;
        const size_t raw_slot = 12u * (GpuLogitFilterPlan::kMaxSparseItems + 1) + 4u * (1 + (vocab_ - 1) / 32);
        slot_bytes_ = (raw_slot + 63u) & ~size_t(63u);
        alloc_bytes_ = 2u * slot_bytes_;
        host_ = static_cast<std::byte*>(rt_.alloc_host(alloc_bytes_));
        try {
            device_ = static_cast<std::byte*>(rt_.alloc_device(alloc_bytes_));
        } catch (...) {
            if constexpr (requires { rt_.free_host(host_); }) {
                if (host_) { try { rt_.free_host(host_); } catch (...) {} }
            }
            host_ = nullptr;
            throw;
        }
    }
    ~GpuLogitFilterDevice() {
        try {
            if constexpr (requires { rt_.free_host(host_); rt_.free_device(device_, alloc_bytes_); }) {
                if (pending_[0] || pending_[1]) {
                    if constexpr (requires { rt_.sync(); }) rt_.sync();
                    pending_ = {false, false};
                }
                if (host_) rt_.free_host(host_);
                if (device_) rt_.free_device(device_, alloc_bytes_);
            }
        } catch (...) {
        }
    }
    GpuLogitFilterDevice(const GpuLogitFilterDevice&) = delete;
    GpuLogitFilterDevice& operator=(const GpuLogitFilterDevice&) = delete;
    bool available() const { return device_ != nullptr; }
    size_t slot_stride_bytes() const noexcept { return slot_bytes_; }
    bool slot_pending(int slot) const noexcept { return pending_[static_cast<size_t>(slot & 1)]; }

    // Ping-pong upload slot: returns a non-pending slot and advances the preference, or -1 when both
    // slots still have an in-flight upload.
    int pick_upload_slot() noexcept {
        if (!available()) return -1;
        for (int attempt = 0; attempt < 2; ++attempt) {
            const int s = (next_upload_slot_ + attempt) & 1;
            if (!pending_[static_cast<size_t>(s)]) {
                next_upload_slot_ = s ^ 1;
                return s;
            }
        }
        return -1;
    }

    // Only after the caller's normal immediate-list sync, e.g. for top-k readback.
    void after_sync() { pending_[0] = false; }
    void after_sync_slot(int slot) { pending_[static_cast<size_t>(slot & 1)] = false; }
    void after_sync_all() { pending_ = {false, false}; }

    // Packs host buffer and uploads to device slot. Safe to call on immediate or BCS before graph replay.
    bool prepare_upload_slot(int slot, const GpuLogitFilterPlan& plan, GrammarGpuMaskView mask,
                             PreparedSlot& out) {
        const int s = slot & 1;
        if (!available() || pending_[s] || !gpu_filter_compatible(plan, vocab_, mask)) return false;
        const bool bits = mask.kind != GrammarGpuMaskView::Kind::Passthrough;
        const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
        const int n = static_cast<int>(plan.items().size());
        std::byte* hbase = host_slot(s);
        std::byte* dbase = device_slot(s);
        auto* ids = reinterpret_cast<int32_t*>(hbase);
        auto* adds = reinterpret_cast<float*>(hbase + 4 * n);
        auto* reps = reinterpret_cast<float*>(hbase + 8 * n);
        bool counted = false;
        for (int i = 0; i < n; ++i) {
            const auto& t = plan.items()[i];
            ids[i] = t.id;
            adds[i] = t.add_bias;
            reps[i] = t.count ? -static_cast<float>(t.count) : t.rep_penalty;
            counted |= t.count != 0;
        }
        if (counted) {
            // Negative rep lanes carry -count; only counted rows need the three shared scalars.
            reps[n] = plan.repetition_penalty();
            reps[n + 1] = plan.presence_penalty();
            reps[n + 2] = plan.frequency_penalty();
        }
        const size_t offset = 12u * (n + counted);
        const size_t mask_bytes = bits ? 4u * mask.num_words : 0;
        if (bits) std::memcpy(hbase + offset, mask.bitmask_words, mask_bytes);
        if (offset + mask_bytes) {
            rt_.h2d(dbase, hbase, offset + mask_bytes);
            pending_[s] = true;
        }
        out = PreparedSlot{s, n, offset, bits, veto, offset + mask_bytes};
        return true;
    }

    // Launches filter kernels onto rt_.active_cl_ (works in BOTH immediate and recorded command lists!).
    bool launch_slot(void* logits, int row_stride, int row, const PreparedSlot& ps) {
        if (!available() || !logits || row < 0 || row_stride < vocab_) return false;
        std::byte* dbase = device_slot(ps.slot);
        if (ps.n) {
            rt_.launch(sparse_, static_cast<uint32_t>((ps.n + 127) / 128), 1, 1, 128, 1, 1,
                       logits, dbase, dbase + 8 * ps.n, dbase + 4 * ps.n, ps.n, vocab_, row_stride, row);
        }
        if (ps.has_bitmask || (ps.veto >= 0 && ps.veto < vocab_)) {
            rt_.launch(mask_, ps.has_bitmask ? (static_cast<uint32_t>(vocab_) + 127u) / 128u : 1u, 1, 1, 128, 1, 1,
                       logits, ps.has_bitmask ? (dbase + ps.mask_offset) : dbase, vocab_, ps.veto,
                       static_cast<int>(ps.has_bitmask), row_stride, row);
        }
        return true;
    }

    // Legacy immediate-list single-slot path (slot 0, exact base pointers).
    bool apply(void* logits, int row_stride, int row, const GpuLogitFilterPlan& plan, GrammarGpuMaskView mask = {}) {
        if (!available() || pending_[0] || !logits || row < 0 || row_stride < vocab_ ||
            rt_.active_cl_ != rt_.cmdlist_ || !gpu_filter_compatible(plan, vocab_, mask)) return false;
        PreparedSlot ps{};
        if (!prepare_upload_slot(0, plan, mask, ps)) return false;
        return launch_slot(logits, row_stride, row, ps);
    }
};

// CPU reference oracle matching OpenCL kernel `xe2_sample_top64_draw` bit-for-bit.
inline core::XeSamplerOutDev top64_draw_cpu_ref(const float* top_val, const int32_t* top_idx,
                                                int K, int top_k_limit, bool use_mass,
                                                float mass_val, float nan_flag,
                                                float temperature, float top_p, float min_p,
                                                uint64_t key, uint64_t pos) noexcept {
    core::XeSamplerOutDev out{};
    int k_eff = std::min(K, 64);
    if (top_k_limit > 0 && top_k_limit < k_eff) k_eff = top_k_limit;
    if (k_eff <= 0 || !top_val || !top_idx || (use_mass && nan_flag != 0.0f) || !std::isfinite(top_val[0])) {
        out.token_id = (k_eff > 0 && top_idx) ? top_idx[0] : 0;
        out.token_logit = (k_eff > 0 && top_val) ? top_val[0] : -std::numeric_limits<float>::infinity();
        out.row_max = -std::numeric_limits<float>::infinity();
        out.flags = core::kXeSampleOutFlagFallbackCpu | core::kXeSampleOutFlagNonFinite;
        return out;
    }
    const float mx = top_val[0];
    if (temperature <= 0.0f || k_eff == 1) {
        out.token_id = top_idx[0];
        out.token_logit = mx;
        out.row_max = mx;
        out.total_mass = 1.0f;
        out.accepted_prob = 1.0f;
        out.flags = 0u;
        return out;
    }
    const float inv_t = 1.0f / temperature;
    std::array<float, 64> w{};
    float sum_k = 0.0f;
    int finite_k = 0;
    for (int i = 0; i < k_eff; ++i) {
        const float v = top_val[i];
        if (!std::isfinite(v)) break;
        w[i] = std::exp((v - mx) * inv_t);
        sum_k += w[i];
        finite_k = i + 1;
    }
    if (finite_k <= 0 || !(sum_k > 0.0f)) {
        out.token_id = top_idx[0];
        out.token_logit = mx;
        out.row_max = mx;
        out.flags = core::kXeSampleOutFlagFallbackCpu | core::kXeSampleOutFlagNonFinite;
        return out;
    }
    const float full_mass = use_mass ? mass_val : sum_k;
    const float norm_mass = (full_mass > sum_k) ? full_mass : sum_k;
    const float min_w = (min_p > 0.0f) ? (min_p * w[0]) : 0.0f;

    int kept = 0;
    float kept_sum = 0.0f;
    float cdf = 0.0f;
    const bool apply_top_p = (top_p > 0.0f && top_p < 1.0f);
    for (int i = 0; i < finite_k; ++i) {
        if (i > 0 && min_w > 0.0f && w[i] < min_w) break;
        kept = i + 1;
        kept_sum += w[i];
        cdf += w[i] / norm_mass;
        if (apply_top_p && cdf >= top_p) break;
    }
    if (use_mass && apply_top_p && cdf < top_p && kept == finite_k) {
        out.token_id = top_idx[0];
        out.token_logit = mx;
        out.row_max = mx;
        out.total_mass = norm_mass;
        out.flags = core::kXeSampleOutFlagFallbackCpu;
        return out;
    }
    const float u = core::sample_step_uniform01(key, pos);
    const float target = u * kept_sum;
    float acc = 0.0f;
    int chosen = kept - 1;
    for (int i = 0; i < kept; ++i) {
        acc += w[i];
        if (acc >= target) { chosen = i; break; }
    }
    out.token_id = top_idx[chosen];
    out.token_logit = top_val[chosen];
    out.row_max = mx;
    out.total_mass = norm_mass;
    out.accepted_prob = w[chosen] / kept_sum;
    out.flags = 0u;
    return out;
}

// Zero-wait in-graph GPU sampler device wrapper: binds the 5 zero-spill `xe2_sample_*` kernels
// so engines can run multi-row softmax mass, Coupled Gumbel-Max argmax, or GPU top-64 nucleus/min-p
// draws inside a recorded command list and read back only 64 B/row (`XeSamplerOutDev`).
// Rollback switch: XE_GPU_SAMPLE_DRAW=0 disables the device draw path.
template<class Runtime, class Module>
class GpuZeroWaitSamplerDevice {
    using Kernel = decltype(std::declval<Runtime&>().try_get_kernel(std::declval<Module>(), ""));
    Runtime& rt_;
    int max_rows_ = 0;
    int num_wg_ = 0;
    bool enabled_ = true;
    Kernel k_mass_s1_ = nullptr;
    Kernel k_mass_s2_ = nullptr;
    Kernel k_gumbel_s1_ = nullptr;
    Kernel k_gumbel_s2_ = nullptr;
    Kernel k_top64_draw_ = nullptr;

    void* d_mass_part_ = nullptr;   // [max_rows, 2 * num_wg] float
    void* d_mass_out_ = nullptr;    // [max_rows, 2] float
    void* d_gumbel_val_ = nullptr;  // [max_rows, num_wg] float
    void* d_gumbel_idx_ = nullptr;  // [max_rows, num_wg] int32
    void* d_packets_ = nullptr;     // [max_rows] XeSamplerOutDev (64 B/row)
    core::XeSamplerOutDev* h_packets_ = nullptr;
    size_t mass_part_bytes_ = 0;
    size_t mass_out_bytes_ = 0;
    size_t gumbel_val_bytes_ = 0;
    size_t gumbel_idx_bytes_ = 0;
    size_t packets_bytes_ = 0;

public:
    GpuZeroWaitSamplerDevice(Runtime& rt, Module mod_xe2_256, std::type_identity_t<Module> mod_xe2_128,
                             int max_rows = 32, int num_wg = 64)
        : rt_(rt), max_rows_(std::max(1, max_rows)), num_wg_(std::clamp(num_wg, 1, 256)) {
        const char* env = std::getenv("XE_GPU_SAMPLE_DRAW");
        if (env && env[0] == '0' && env[1] == '\0') {
            enabled_ = false;
            return;
        }
        for (auto cand : {mod_xe2_128, mod_xe2_256}) {
            if (!cand) continue;
            k_mass_s1_ = rt_.try_get_kernel(cand, "xe2_sample_mass_rows_s1");
            k_mass_s2_ = rt_.try_get_kernel(cand, "xe2_sample_mass_rows_s2");
            k_gumbel_s1_ = rt_.try_get_kernel(cand, "xe2_sample_gumbel_argmax_s1");
            k_gumbel_s2_ = rt_.try_get_kernel(cand, "xe2_sample_gumbel_argmax_s2");
            k_top64_draw_ = rt_.try_get_kernel(cand, "xe2_sample_top64_draw");
            if (k_mass_s1_ && k_mass_s2_ && k_gumbel_s1_ && k_gumbel_s2_ && k_top64_draw_) break;
        }
        if (!k_mass_s1_ || !k_mass_s2_ || !k_gumbel_s1_ || !k_gumbel_s2_ || !k_top64_draw_) return;
        mass_part_bytes_ = static_cast<size_t>(max_rows_) * static_cast<size_t>(2 * num_wg_) * sizeof(float);
        mass_out_bytes_ = static_cast<size_t>(max_rows_) * 2u * sizeof(float);
        gumbel_val_bytes_ = static_cast<size_t>(max_rows_) * static_cast<size_t>(num_wg_) * sizeof(float);
        gumbel_idx_bytes_ = static_cast<size_t>(max_rows_) * static_cast<size_t>(num_wg_) * sizeof(int32_t);
        packets_bytes_ = static_cast<size_t>(max_rows_) * sizeof(core::XeSamplerOutDev);
        try {
            d_mass_part_ = rt_.alloc_device(mass_part_bytes_);
            d_mass_out_ = rt_.alloc_device(mass_out_bytes_);
            d_gumbel_val_ = rt_.alloc_device(gumbel_val_bytes_);
            d_gumbel_idx_ = rt_.alloc_device(gumbel_idx_bytes_);
            d_packets_ = rt_.alloc_device(packets_bytes_);
            h_packets_ = static_cast<core::XeSamplerOutDev*>(rt_.alloc_host(packets_bytes_));
        } catch (...) {
            release_allocs();
            throw;
        }
    }

    ~GpuZeroWaitSamplerDevice() { release_allocs(); }

private:
    void release_allocs() noexcept {
        try {
            if constexpr (requires { rt_.free_host(h_packets_); rt_.free_device(d_packets_, packets_bytes_); }) {
                if (h_packets_) { rt_.free_host(h_packets_); h_packets_ = nullptr; }
                if (d_packets_) { rt_.free_device(d_packets_, packets_bytes_); d_packets_ = nullptr; }
                if (d_gumbel_idx_) { rt_.free_device(d_gumbel_idx_, gumbel_idx_bytes_); d_gumbel_idx_ = nullptr; }
                if (d_gumbel_val_) { rt_.free_device(d_gumbel_val_, gumbel_val_bytes_); d_gumbel_val_ = nullptr; }
                if (d_mass_out_) { rt_.free_device(d_mass_out_, mass_out_bytes_); d_mass_out_ = nullptr; }
                if (d_mass_part_) { rt_.free_device(d_mass_part_, mass_part_bytes_); d_mass_part_ = nullptr; }
            }
        } catch (...) {
        }
    }

public:

    GpuZeroWaitSamplerDevice(const GpuZeroWaitSamplerDevice&) = delete;
    GpuZeroWaitSamplerDevice& operator=(const GpuZeroWaitSamplerDevice&) = delete;

    bool available() const noexcept { return enabled_ && d_packets_ != nullptr && h_packets_ != nullptr; }
    int max_rows() const noexcept { return max_rows_; }
    void* dev_mass_out() const noexcept { return d_mass_out_; }
    void* dev_packets() const noexcept { return d_packets_; }
    const core::XeSamplerOutDev* host_packets() const noexcept { return h_packets_; }

    bool enqueue_mass_rows(const void* d_logits, const void* d_top_val,
                           int rows, int vocab, int row_stride, int topk_stride, float temperature) {
        if (!available() || !d_logits || !d_top_val || rows <= 0 || rows > max_rows_ ||
            vocab <= 0 || row_stride < vocab || !(temperature > 0.0f)) return false;
        rt_.launch(k_mass_s1_, static_cast<uint32_t>(num_wg_), static_cast<uint32_t>(rows), 1,
                   256, 1, 1, d_logits, d_top_val, d_mass_part_, vocab, row_stride, topk_stride, temperature);
        rt_.launch(k_mass_s2_, 1, static_cast<uint32_t>(rows), 1,
                   256, 1, 1, d_mass_part_, d_mass_out_, num_wg_);
        return true;
    }

    bool enqueue_coupled_gumbel_rows(const void* d_logits, int rows, int vocab, int row_stride,
                                     float temperature, uint64_t key, uint64_t base_pos) {
        if (!available() || !d_logits || rows <= 0 || rows > max_rows_ ||
            vocab <= 0 || row_stride < vocab || !(temperature > 0.0f)) return false;
        const float inv_temp = 1.0f / temperature;
        rt_.launch(k_gumbel_s1_, static_cast<uint32_t>(num_wg_), static_cast<uint32_t>(rows), 1,
                   256, 1, 1, d_logits, d_gumbel_val_, d_gumbel_idx_, vocab, row_stride, inv_temp, key, base_pos);
        rt_.launch(k_gumbel_s2_, 1, static_cast<uint32_t>(rows), 1,
                   256, 1, 1, d_gumbel_val_, d_gumbel_idx_, d_logits, d_packets_, num_wg_, row_stride);
        return true;
    }

    bool enqueue_top64_draw_rows(const void* d_top_val, const void* d_top_idx,
                                 int rows, int K, int topk_stride, int top_k_limit, bool use_mass,
                                 float temperature, float top_p, float min_p,
                                 uint64_t key, uint64_t base_pos) {
        if (!available() || !d_top_val || !d_top_idx || rows <= 0 || rows > max_rows_ || K <= 0) return false;
        rt_.launch(k_top64_draw_, 1, static_cast<uint32_t>(rows), 1,
                   16, 1, 1, d_top_val, d_top_idx, d_mass_out_, d_packets_,
                   K, topk_stride, top_k_limit, static_cast<int>(use_mass),
                   temperature, top_p, min_p, key, base_pos);
        return true;
    }

    void enqueue_readback_packets(int rows) {
        if (!available() || rows <= 0 || rows > max_rows_) return;
        rt_.d2h(h_packets_, d_packets_, static_cast<size_t>(rows) * sizeof(core::XeSamplerOutDev));
    }
};

inline SamplingParams sampling_without_penalties(const SamplingParams& p) noexcept {
    SamplingParams clean;
    clean.temperature = p.temperature;
    clean.top_k = p.top_k;
    clean.top_p = p.top_p;
    clean.min_p = p.min_p;
    return clean;
}

template <class Engine>
bool engine_can_gpu_filter_logits(const Engine& engine, const SamplingParams& sp, bool filter_enabled) noexcept {
    if (!filter_enabled || sp.reports_logprobs()) return false;
    if constexpr (requires { engine.d_logits_; engine.l0_; }) {
        if (!engine.d_logits_) return false;
        if constexpr (requires { engine.tp_size_; }) {
            if (engine.tp_size_ != 1) {
                // Rank 0 owns the full-vocab logits when vocab_local_ matches the model vocabulary;
                // sharded ranks and engines that cannot prove the full vocabulary fail closed.
                if constexpr (requires { engine.tp_rank_; engine.vocab_local_; engine.cfg_.vocab_size; }) {
                    if (engine.tp_rank_ != 0) return false;
                    if (engine.vocab_local_ != engine.cfg_.vocab_size) return false;
                } else {
                    return false;
                }
            }
        }
        if constexpr (requires { engine.shard_.size; }) {
            if (engine.shard_.size != 1) return false;
        }
        if constexpr (requires { engine.peers_; }) {
            if (!engine.peers_.empty()) return false;
        }
        if constexpr (requires { engine.exl3_deferred_softcap(); }) {
            if (engine.exl3_deferred_softcap()) return false;
        }
        const SamplingParams clean = sampling_without_penalties(sp);
        if (clean.temperature <= 0.0f) return true;
        if (clean.top_k >= 1 && clean.top_k <= 64) return true;
        if constexpr (requires(Engine& e, GpuTop64Mass& g) { e.read_top64_and_mass(1.0f, g); }) {
            return Sampler::nucleus_from_topk_ok(clean);
        }
    }
    return false;
}

template <class Engine, class FilterDev, class SamplerT, class FallbacksT>
bool try_sample_gpu_filtered_row(Engine& engine, FilterDev* filter, GpuLogitFilterPlan& plan,
                                 int vocab_size, const SamplingParams& sp, SamplerT& sampler,
                                 StructuredOutput* so, const std::set<int>& eos_ids,
                                 std::vector<float>& logits_host, FallbacksT& nucleus_fallbacks,
                                 int& out_tok) {
    if (!filter || !filter->available() || !plan.fits() || sp.reports_logprobs() ||
        !engine_can_gpu_filter_logits(engine, sp, true)) return false;
    if constexpr (!requires { engine.d_logits_; }) {
        (void)engine; (void)vocab_size; (void)sampler; (void)so; (void)eos_ids;
        (void)logits_host; (void)nucleus_fallbacks; (void)out_tok;
        return false;
    } else {
    GrammarGpuMaskView mask{};
    if (so != nullptr) mask = so->prepare_gpu_bitmask(eos_ids, sp.suppressed_token_id, vocab_size);
    if (!gpu_filter_compatible(plan, vocab_size, mask)) return false;
    // Host staging slots are uploaded through the active immediate command list and released after
    // the readback sync. Recording a graph command list must use the legacy immediate path instead.
    if constexpr (requires { engine.l0_.active_cl_; engine.l0_.cmdlist_; }) {
        if (engine.l0_.active_cl_ != engine.l0_.cmdlist_) return false;
    } else {
        return false;
    }

    if (mask.kind == GrammarGpuMaskView::Kind::ForcedSingle) {
        const int forced = mask.forced_token_id;
        sampler.advance_forced_draws(std::span<const int>(&forced, 1), sp);
        plan.push_generated(forced);
        if (so && !eos_ids.count(forced)) so->accept(forced);
        out_tok = forced;
        return true;
    }

    const SamplingParams clean = sampling_without_penalties(sp);
    const bool use_tk = (clean.temperature <= 0.0f) || (clean.top_k >= 1 && clean.top_k <= 64);
    bool use_nuc = false;
    if constexpr (requires(GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
        use_nuc = !use_tk && Sampler::nucleus_from_topk_ok(clean);
    }
    if (!use_tk && !use_nuc) return false;

    // Defense-in-depth invariant: never mutate d_logits_ in place (grammar mask, penalties, logit_bias)
    // while it holds a certified sparse row.  Restore the exact full BF16 row first so the mask is
    // applied to complete logits and a later read_topk_logits cannot wipe an applied mask.
    if constexpr (requires { engine.ensure_full_logits_if_certified_m1(); }) {
        engine.ensure_full_logits_if_certified_m1();
    }
    if constexpr (requires { engine.topk_ready_; }) engine.topk_ready_ = false;
    if constexpr (requires { engine.m1_topk_ready_; }) {
        engine.m1_topk_ready_ = false;
        engine.m1_mass_ready_ = false;
    }
    // The double-buffered prepare/launch path alternates slots across decode steps. Fall back to
    // legacy apply() for mocks.
    int slot_used = 0;
    bool slot_prepared = false;
    auto release_filter_slot = [&]() {
        if (!slot_prepared) return;
        slot_prepared = false;
        if constexpr (requires { filter->after_sync_slot(0); }) {
            filter->after_sync_slot(slot_used);
        } else {
            filter->after_sync();
        }
    };
    struct FilterSlotGuard {
        decltype(release_filter_slot)& release;
        ~FilterSlotGuard() noexcept {
            try { release(); } catch (...) {}
        }
    } slot_guard{release_filter_slot};
    if constexpr (requires { typename FilterDev::PreparedSlot; }) {
        const int slot = filter->pick_upload_slot();
        if (slot < 0) return false;
        typename FilterDev::PreparedSlot ps{};
        if (!filter->prepare_upload_slot(slot, plan, mask, ps)) return false;
        slot_used = slot;
        slot_prepared = true;
        if (!filter->launch_slot(engine.d_logits_, vocab_size, 0, ps)) return false;
    } else {
        if (!filter->apply(engine.d_logits_, vocab_size, 0, plan, mask)) return false;
        slot_prepared = true;
    }

    auto check_logit_bias_finite = [&](const float* row) {
        if (!sp.logit_bias.empty() &&
            std::none_of(row, row + vocab_size, [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("no finite token remains after logit_bias");
        }
    };

    int picked = 0;
    if (use_tk) {
        float tk_v[64];
        int tk_i[64];
        engine.read_topk_logits(1, 64, tk_v, tk_i);
        release_filter_slot();
        if (!std::isfinite(tk_v[0])) {
            if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
            engine.read_all_logits(logits_host.data(), 1);
            check_logit_bias_finite(logits_host.data());
            picked = sampler.sample_one(logits_host.data(), vocab_size, clean);
        } else if (clean.temperature <= 0.0f) {
            picked = tk_i[0];
        } else {
            picked = sampler.sample_from_topk(tk_v, tk_i, 64, clean);
        }
        sampler.record_penalties(picked, sp);
    } else {
        if constexpr (requires(GpuTop64Mass& g) { engine.read_top64_and_mass(1.0f, g); }) {
            GpuTop64Mass g{};
            engine.read_top64_and_mass(clean.temperature, g);
            release_filter_slot();
            if (!sampler.sample_nucleus_from_topk(g, vocab_size, clean, picked)) {
                if ((int)logits_host.size() < vocab_size) logits_host.resize((size_t)vocab_size);
                engine.read_all_logits(logits_host.data(), 1);
                check_logit_bias_finite(logits_host.data());
                picked = sampler.sample_one(logits_host.data(), vocab_size, clean);
                nucleus_fallbacks += 1;
            }
            sampler.record_penalties(picked, sp);
        }
    }
    plan.push_generated(picked);
    if (so && !eos_ids.count(picked)) so->accept(picked);
    out_tok = picked;
    return true;
    }
}

} // namespace xe2
