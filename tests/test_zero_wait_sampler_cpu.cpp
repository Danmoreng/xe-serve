// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for Moonshot M1/M2 (Zero-Wait L0 Policy + Zero-Wait GPU Sampler):
//   1. xe_core/zero_wait_policy.hpp: immediate-append routing, drain/replay-sync predicates,
//      device-only event registry, pinned argument ring sync math, verify top-K cache & hint FSM.
//   2. gpu_zero_wait_sampling.hpp: eligibility guards, rollback switches (XE_ZERO_WAIT_SAMPLER=0 and
//      XE_DISABLE_ZERO_WAIT_SAMPLER=1), engine shape checks, 64 B packet validation, single-row and
//      multi-row mock GPU execution vs CPU host oracle parity, non-finite fallback & D2H accounting.
//   3. Exact sampling equivalence vs CPU Sampler: greedy tie-breaking (lowest id wins), temperature,
//      top-k, top-p, min-p, and repetition/frequency/presence penalties (GPU reference oracle vs CPU).
//   4. L0Runtime-equivalent sync/batching/device-only fail-closed bookkeeping without touching GPUs.

#include "../src/gpu_zero_wait_sampling.hpp"
#include "../src/sampler.hpp"
#include "../src/xe_core/spec_verify.hpp"
#include "../src/xe_core/zero_wait_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (cond) {                                                                                \
            ++g_passed;                                                                            \
        } else {                                                                                   \
            ++g_failed;                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
        }                                                                                          \
    } while (0)

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

// -----------------------------------------------------------------------------
// 1. zero_wait_policy.hpp tests
// -----------------------------------------------------------------------------
void test_imm_append_policy() {
    using namespace xe2::core;
    for (int ext = 0; ext < 2; ++ext) {
        for (int fn = 0; fn < 2; ++fn) {
            const ImmAppendCaps c{ext != 0, fn != 0};
            const bool usable = (ext != 0) && (fn != 0);
            CHECK(imm_append_usable(c) == usable);
            CHECK(imm_append_route_enabled(c, false) == false);
            CHECK(imm_append_route_enabled(c, true) == usable);
        }
    }

    // Drain predicate: only needed when deferred_seq > synced_seq on the immediate list AND replays
    // are on the separate replay queue (!recorded_on_imm).
    CHECK(needs_imm_drain(5, 4, true, false) == true);
    CHECK(needs_imm_drain(5, 5, true, false) == false);
    CHECK(needs_imm_drain(5, 4, false, false) == false); // recording onto a replay CL
    CHECK(needs_imm_drain(5, 4, true, true) == false);   // unified immediate stream: zero drain!
    CHECK(needs_imm_drain(0, 0, true, false) == false);

    // Replay host sync predicate: skipped when recorded graphs share the in-order immediate list.
    CHECK(needs_replay_host_sync(true, false) == true);
    CHECK(needs_replay_host_sync(false, false) == false);
    CHECK(needs_replay_host_sync(true, true) == false);
    CHECK(needs_replay_host_sync(false, true) == false);
}

void test_device_only_event_set() {
    using namespace xe2::core;
    DeviceOnlyEventSet<uintptr_t> set;
    CHECK(set.empty());
    CHECK(set.size() == 0);
    CHECK(!set.contains(0x1000u));

    // Insert out of order + duplicates.
    std::array<uintptr_t, 8> handles{0x5000u, 0x1000u, 0x3000u, 0x1000u, 0x7000u, 0x2000u, 0x3000u, 0x4000u};
    set.add_range(handles.begin(), handles.end());
    CHECK(!set.empty());
    CHECK(set.size() == 6);
    for (uintptr_t h : handles) CHECK(set.contains(h));
    CHECK(!set.contains(0x0500u));
    CHECK(!set.contains(0x2500u));
    CHECK(!set.contains(0x9000u));

    // Index bounds for device-only hand-off bank.
    CHECK(device_only_index_ok(0, 16) == true);
    CHECK(device_only_index_ok(15, 16) == true);
    CHECK(device_only_index_ok(16, 16) == false);
    CHECK(device_only_index_ok(0, 0) == false);

    set.clear();
    CHECK(set.empty());
    CHECK(!set.contains(0x1000u));
}

void test_pinned_arg_ring() {
    using namespace xe2::core;
    constexpr PinnedArgRing ring{64};
    CHECK(ring.slot_of(0) == 0);
    CHECK(ring.slot_of(63) == 63);
    CHECK(ring.slot_of(64) == 0);
    CHECK(ring.slot_of(65) == 1);
    CHECK(!ring.sync_before(0));
    CHECK(!ring.sync_before(1));
    CHECK(!ring.sync_before(63));
    CHECK(ring.sync_before(64));
    CHECK(!ring.sync_before(65));
    CHECK(ring.sync_before(128));

    // Degenerate/zero edge cases.
    CHECK(ingest_host_syncs_legacy(0, 256, true) == 0);
    CHECK(ingest_host_syncs_ring(0, 256, 64, true) == 0);
    CHECK(ingest_host_syncs_legacy(100, 0, true) == 0);
    CHECK(ingest_host_syncs_ring(100, 0, 64, true) == 0);

    // 2048-row prefill batch (8 x 256-row chunks):
    //   without pinned args: 7 -> 0 host syncs
    //   with pinned args:    8 -> 1 host sync
    CHECK(ingest_host_syncs_legacy(2048, 256, false) == 7);
    CHECK(ingest_host_syncs_ring(2048, 256, 64, false) == 0);
    CHECK(ingest_host_syncs_legacy(2048, 256, true) == 8);
    CHECK(ingest_host_syncs_ring(2048, 256, 64, true) == 1);

    // 256K prompt in one span (1024 x 256-row chunks):
    //   without pinned args: 1023 -> 0 host syncs
    //   with pinned args:    1024 -> 16 host syncs (15 ring wraps + 1 final)
    CHECK(ingest_host_syncs_legacy(262144, 256, false) == 1023);
    CHECK(ingest_host_syncs_ring(262144, 256, 64, false) == 0);
    CHECK(ingest_host_syncs_legacy(262144, 256, true) == 1024);
    CHECK(ingest_host_syncs_ring(262144, 256, 64, true) == 16);

    // Exact ring wrap boundary (64 chunks -> 1 final sync; 65 chunks -> 1 wrap + 1 final = 2).
    CHECK(ingest_host_syncs_ring(64 * 256, 256, 64, true) == 1);
    CHECK(ingest_host_syncs_ring(65 * 256, 256, 64, true) == 2);
}

void test_verify_topk_cache_and_hint() {
    using namespace xe2::core;
    VerifyTopkCache cache{};
    CHECK(!cache.can_serve(1, 1));
    CHECK(!cache.can_serve(4, 32));

    cache.arm(5, 64);
    CHECK(cache.can_serve(5, 64));
    CHECK(cache.can_serve(5, 40));
    CHECK(cache.can_serve(3, 16));
    CHECK(cache.can_serve(1, 1));
    CHECK(!cache.can_serve(6, 40));  // more rows than armed
    CHECK(!cache.can_serve(5, 65));  // K > k_ready
    CHECK(!cache.can_serve(0, 16));
    CHECK(!cache.can_serve(2, 0));

    // Prefix copy layout verification: [rows, 64] -> [rows, K]
    constexpr int rows = 4;
    constexpr int k_stride = 64;
    constexpr int K = 12;
    std::vector<float> src_v(rows * k_stride);
    std::vector<int> src_i(rows * k_stride);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_stride; ++k) {
            src_v[size_t(r) * k_stride + k] = 100.0f - float(k) + 0.01f * float(r);
            src_i[size_t(r) * k_stride + k] = r * 1000 + k;
        }
    }
    std::vector<float> dst_v(rows * K, -1.0f);
    std::vector<int> dst_i(rows * K, -1);
    verify_topk_copy_prefix(src_v.data(), src_i.data(), rows, k_stride, K, dst_v.data(), dst_i.data());
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            CHECK(dst_v[size_t(r) * K + k] == src_v[size_t(r) * k_stride + k]);
            CHECK(dst_i[size_t(r) * K + k] == src_i[size_t(r) * k_stride + k]);
        }
    }

    cache.invalidate();
    CHECK(!cache.can_serve(1, 1));

    // Hint state machine: cold -> immediate multi-row read arms -> folded replay -> served stays armed ->
    // next unread invalidation disarms.
    VerifyTopkHint hint{};
    CHECK(!hint.want);
    hint.on_immediate_read(1, true); // single row does not arm verify hint
    CHECK(!hint.want);
    hint.on_immediate_read(4, false); // graph replay off does not arm
    CHECK(!hint.want);
    hint.on_immediate_read(4, true); // multi-row verify read arms folding
    CHECK(hint.want);
    hint.on_folded_replay();
    CHECK(hint.armed_unread);
    hint.on_served();
    CHECK(!hint.armed_unread);
    hint.on_invalidate(); // was served -> stays armed for next round!
    CHECK(hint.want);
    hint.on_folded_replay();
    hint.on_invalidate(); // folded result went unread -> automatically disarms!
    CHECK(!hint.want);
    CHECK(!hint.armed_unread);

    // Explicit clear() resets both flags between sessions (MEDIUM-4).
    hint.on_immediate_read(4, true);
    hint.on_folded_replay();
    CHECK(hint.want && hint.armed_unread);
    hint.clear();
    CHECK(!hint.want && !hint.armed_unread);

    CHECK(gemma4_verify_round_syncs(false) == 2);
    CHECK(gemma4_verify_round_syncs(true) == 1);
}

// -----------------------------------------------------------------------------
// 2. Fake L0Runtime batching / sync bookkeeping & fail-closed device-only events
// -----------------------------------------------------------------------------
struct MockZeroWaitL0Bookkeeping {
    core::ImmAppendCaps caps{};
    bool recorded_on_imm = false;
    bool active_is_imm = true;
    uint64_t submit_seq = 0;
    uint64_t deferred_seq = 0;
    uint64_t synced_seq = 0;
    uint64_t host_syncs = 0;
    uint64_t implicit_drains = 0;
    uint64_t imm_appends = 0;
    uint64_t queue_submits = 0;
    uint64_t gpu_event_resets = 0;
    std::vector<uintptr_t> copy_events;
    std::vector<uintptr_t> copy_gpu_events;
    std::vector<bool> copy_gpu_signaled;
    core::DeviceOnlyEventSet<uintptr_t> device_only_events;

    void configure(core::ImmAppendCaps c, bool opt_in) {
        caps = c;
        recorded_on_imm = core::imm_append_route_enabled(c, opt_in);
    }

    // Mirrors init_copy_gpu_events() scope guard (MEDIUM-2): only DeviceOnly pools register in device_only_events.
    void init_copy_banks(uint32_t host_n, uint32_t gpu_n, bool device_only_scope = true) {
        for (uint32_t i = 0; i < host_n; ++i) copy_events.push_back(0x10000u + i);
        for (uint32_t i = 0; i < gpu_n; ++i) {
            const uintptr_t h = 0x20000u + i;
            copy_gpu_events.push_back(h);
            copy_gpu_signaled.push_back(false);
            if (device_only_scope) device_only_events.add(h);
        }
    }

    // Mirrors fail-closed L0Runtime::copy_handoff_event() (MEDIUM-5): throws out_of_range on OOB.
    uintptr_t copy_handoff_event(uint32_t i) const {
        if (!core::device_only_index_ok(i, copy_gpu_events.size())) {
            throw std::out_of_range("copy_handoff_event index out of range");
        }
        return copy_gpu_events[i];
    }

    void gpu_signal_copy_handoff(uint32_t i) {
        (void)copy_handoff_event(i);
        copy_gpu_signaled[i] = true;
    }

    void gpu_reset_copy_handoff(uint32_t i) {
        (void)copy_handoff_event(i);
        copy_gpu_signaled[i] = false;
        ++gpu_event_resets;
    }

    void event_host_sync(uintptr_t ev) {
        if (device_only_events.contains(ev)) {
            throw std::logic_error("event_host_sync: device-only event");
        }
        ++host_syncs;
    }

    void event_host_reset(uintptr_t ev) {
        if (device_only_events.contains(ev)) {
            throw std::logic_error("event_host_reset: device-only event");
        }
    }

    void sync_imm() {
        ++host_syncs;
        if (recorded_on_imm) synced_seq = submit_seq;
    }

    void sync_queue() {
        if (synced_seq >= submit_seq) return;
        ++host_syncs;
        synced_seq = submit_seq;
    }

    void drain_before_imm_append() {
        if (core::needs_imm_drain(deferred_seq, synced_seq, active_is_imm, recorded_on_imm)) {
            ++implicit_drains;
            sync_queue();
        }
    }

    void sync_before_recorded_replay(bool& imm_dirty) {
        if (core::needs_replay_host_sync(imm_dirty, recorded_on_imm)) sync_imm();
        imm_dirty = false;
    }

    uint64_t submit_recorded_batch(uint32_t count) {
        if (count == 0) return submit_seq;
        if (recorded_on_imm) {
            ++imm_appends;
            return ++submit_seq;
        }
        ++queue_submits;
        return ++submit_seq;
    }

    uint64_t defer_last_submission() {
        deferred_seq = submit_seq;
        return submit_seq;
    }
};

void test_l0_runtime_bookkeeping() {
    // Separate replay queue (legacy): immediate work -> replay needs host sync; deferred replay ->
    // immediate append triggers implicit drain + host sync.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, true}, false);
        CHECK(!rt.recorded_on_imm);
        bool imm_dirty = true;
        rt.sync_before_recorded_replay(imm_dirty);
        CHECK(!imm_dirty);
        CHECK(rt.host_syncs == 1);
        rt.submit_recorded_batch(4);
        CHECK(rt.queue_submits == 1 && rt.imm_appends == 0);
        rt.defer_last_submission();
        rt.drain_before_imm_append();
        CHECK(rt.implicit_drains == 1);
        CHECK(rt.host_syncs == 2);
        CHECK(rt.synced_seq == rt.submit_seq);
    }

    // Unified immediate-append stream (XE_L0_IMM_APPEND=1 with extension present):
    // 0 replay-entry syncs AND 0 implicit drains across batched submissions!
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, true}, true);
        CHECK(rt.recorded_on_imm);
        bool imm_dirty = true;
        rt.sync_before_recorded_replay(imm_dirty);
        CHECK(!imm_dirty);
        CHECK(rt.host_syncs == 0);
        rt.submit_recorded_batch(4);
        CHECK(rt.imm_appends == 1 && rt.queue_submits == 0);
        rt.defer_last_submission();
        rt.drain_before_imm_append();
        CHECK(rt.implicit_drains == 0);
        CHECK(rt.host_syncs == 0);
        rt.sync_imm();
        CHECK(rt.host_syncs == 1);
        CHECK(rt.synced_seq == rt.submit_seq);
    }

    // Deterministic fallback when driver lacks extension even if opt-in is true.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.configure({true, false}, true);
        CHECK(!rt.recorded_on_imm);
        rt.submit_recorded_batch(2);
        CHECK(rt.queue_submits == 1 && rt.imm_appends == 0);
    }

    // Fail-closed device-only copy event bank + OOB throw + GPU-side reset/reuse.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.init_copy_banks(8, 4, /*device_only_scope=*/true);
        CHECK(rt.copy_handoff_event(0) == 0x20000u);
        CHECK(rt.copy_handoff_event(3) == 0x20003u);
        bool threw_oob = false;
        try {
            (void)rt.copy_handoff_event(4);
        } catch (const std::out_of_range&) {
            threw_oob = true;
        }
        CHECK(threw_oob);
        bool threw_sync = false;
        try {
            rt.event_host_sync(rt.copy_handoff_event(0));
        } catch (const std::logic_error&) {
            threw_sync = true;
        }
        CHECK(threw_sync);
        bool threw_reset = false;
        try {
            rt.event_host_reset(rt.copy_handoff_event(3));
        } catch (const std::logic_error&) {
            threw_reset = true;
        }
        CHECK(threw_reset);
        // Multi-round GPU-side signal -> reset -> reuse without host sync/reset.
        for (int round = 0; round < 4; ++round) {
            rt.gpu_signal_copy_handoff(0);
            CHECK(rt.copy_gpu_signaled[0]);
            rt.gpu_reset_copy_handoff(0);
            CHECK(!rt.copy_gpu_signaled[0]);
        }
        CHECK(rt.gpu_event_resets == 4);
        CHECK(rt.host_syncs == 0);
        // Host-visible copy_events bank remains host-waitable.
        rt.event_host_sync(rt.copy_events[4]);
        rt.event_host_reset(rt.copy_events[4]);
        CHECK(rt.host_syncs == 1);
    }

    // XE_L0_HOST_VISIBLE_EVENTS=1 rollback (MEDIUM-2): host-visible scope does NOT register
    // copy_gpu_events in device_only_events so host waits/resets succeed.
    {
        MockZeroWaitL0Bookkeeping rt;
        rt.init_copy_banks(4, 4, /*device_only_scope=*/false);
        CHECK(rt.device_only_events.empty());
        rt.event_host_sync(rt.copy_handoff_event(0));
        rt.event_host_reset(rt.copy_handoff_event(0));
        CHECK(rt.host_syncs == 1);
    }
}

// -----------------------------------------------------------------------------
// 3. gpu_zero_wait_sampling.hpp eligibility, rollback, engine checks & mock GPU
// -----------------------------------------------------------------------------
struct MockZeroWaitSamplerRuntime {
    using Kernel = const char*;
    int supported_mod = 2;
    int gumbel_s1_launches = 0;
    int gumbel_s2_launches = 0;
    int d2h_calls = 0;
    size_t d2h_bytes = 0;
    bool inject_nan_flag = false;

    struct alignas(64) Aligned64 { std::byte b[64]; };
    static size_t blocks64(size_t n) { return (n + 63u) / 64u; }

    std::vector<Aligned64> dev_mass_part;
    std::vector<Aligned64> dev_mass_out;
    std::vector<Aligned64> dev_gumbel_val;
    std::vector<Aligned64> dev_gumbel_idx;
    std::vector<Aligned64> dev_packets;
    std::vector<Aligned64> host_packets;

    int alloc_idx = 0;

    Kernel try_get_kernel(int mod, Kernel name) const { return mod == supported_mod ? name : nullptr; }

    void* alloc_device(size_t n) {
        const size_t nb = blocks64(n);
        switch (alloc_idx++) {
            case 0: dev_mass_part.assign(nb, Aligned64{}); return dev_mass_part.data();
            case 1: dev_mass_out.assign(nb, Aligned64{}); return dev_mass_out.data();
            case 2: dev_gumbel_val.assign(nb, Aligned64{}); return dev_gumbel_val.data();
            case 3: dev_gumbel_idx.assign(nb, Aligned64{}); return dev_gumbel_idx.data();
            default: dev_packets.assign(nb, Aligned64{}); return dev_packets.data();
        }
    }
    void* alloc_host(size_t n) {
        host_packets.assign(blocks64(n), Aligned64{});
        return host_packets.data();
    }
    void free_host(void*) {}
    void free_device(void*, size_t) {}

    // Mirror xe2_sample_gumbel_argmax_s1 (partial per-WG reduction using core::coupled_gumbel_argmax law).
    void launch(Kernel k, uint32_t gx, uint32_t gy, uint32_t, uint32_t, uint32_t, uint32_t,
                const void* d_logits, void* d_gval, void* d_gidx,
                int vocab, int row_stride, float inv_temp, uint64_t key, uint64_t base_pos) {
        CHECK(std::string_view(k) == "xe2_sample_gumbel_argmax_s1");
        ++gumbel_s1_launches;
        const auto* logits = static_cast<const float*>(d_logits);
        auto* gval = static_cast<float*>(d_gval);
        auto* gidx = static_cast<int32_t*>(d_gidx);
        const int num_wg = static_cast<int>(gx);
        const int rows = static_cast<int>(gy);
        for (int r = 0; r < rows; ++r) {
            const float* row = logits + size_t(r) * size_t(row_stride);
            const uint64_t pos = base_pos + static_cast<uint64_t>(r);
            for (int wg = 0; wg < num_wg; ++wg) {
                float best_s = -std::numeric_limits<float>::infinity();
                int best_id = -1;
                for (int id = wg; id < vocab; id += num_wg) {
                    const float v = row[id];
                    if (!std::isfinite(v)) continue;
                    const float s = core::gumbel_perturbed_score(v, inv_temp, key, pos, static_cast<uint32_t>(id));
                    if (s > best_s || (s == best_s && (best_id < 0 || id < best_id))) {
                        best_s = s;
                        best_id = id;
                    }
                }
                gval[size_t(r) * size_t(num_wg) + size_t(wg)] = best_s;
                gidx[size_t(r) * size_t(num_wg) + size_t(wg)] = best_id;
            }
        }
    }

    // Mirror xe2_sample_gumbel_argmax_s2 (final reduction -> 64 B XeSamplerOutDev packet per row).
    void launch(Kernel k, uint32_t, uint32_t gy, uint32_t, uint32_t, uint32_t, uint32_t,
                void* d_gval, void* d_gidx, const void* d_logits, void* d_out,
                int num_wg, int row_stride) {
        CHECK(std::string_view(k) == "xe2_sample_gumbel_argmax_s2");
        ++gumbel_s2_launches;
        const auto* gval = static_cast<const float*>(d_gval);
        const auto* gidx = static_cast<const int32_t*>(d_gidx);
        const auto* logits = static_cast<const float*>(d_logits);
        auto* out = static_cast<core::XeSamplerOutDev*>(d_out);
        const int rows = static_cast<int>(gy);
        for (int r = 0; r < rows; ++r) {
            float best_s = -std::numeric_limits<float>::infinity();
            int best_id = -1;
            for (int wg = 0; wg < num_wg; ++wg) {
                const float s = gval[size_t(r) * size_t(num_wg) + size_t(wg)];
                const int id = gidx[size_t(r) * size_t(num_wg) + size_t(wg)];
                if (id < 0) continue;
                if (s > best_s || (s == best_s && (best_id < 0 || id < best_id))) {
                    best_s = s;
                    best_id = id;
                }
            }
            core::XeSamplerOutDev pkt{};
            if (inject_nan_flag || best_id < 0 || !std::isfinite(best_s)) {
                pkt.token_id = 0;
                pkt.row_max = std::numeric_limits<float>::quiet_NaN();
                pkt.flags = core::kXeSampleOutFlagNonFinite;
            } else {
                pkt.token_id = best_id;
                pkt.token_logit = logits[size_t(r) * size_t(row_stride) + size_t(best_id)];
                pkt.row_max = best_s;
                pkt.flags = 0u;
            }
            out[r] = pkt;
        }
    }

    void d2h(void* dst, const void* src, size_t n) {
        ++d2h_calls;
        d2h_bytes += n;
        std::memcpy(dst, src, n);
    }
};

void test_zero_wait_eligibility_and_rollback() {
    // Default ON, both rollback flags turn it OFF.
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", nullptr);
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", nullptr);
        CHECK(zero_wait_sampler_enabled() == true);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", "0");
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", nullptr);
        CHECK(zero_wait_sampler_enabled() == false);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", nullptr);
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", "1");
        CHECK(zero_wait_sampler_enabled() == false);
    }
    {
        ScopedEnv e1("XE_ZERO_WAIT_SAMPLER", "1");
        ScopedEnv e2("XE_DISABLE_ZERO_WAIT_SAMPLER", "0");
        CHECK(zero_wait_sampler_enabled() == true);
    }

    // Eligibility matrix.
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    CHECK(zero_wait_unfiltered_eligible(sp, false) == true);
    CHECK(zero_wait_unfiltered_eligible(sp, true) == false); // structured output excluded

    // Greedy (T=0) and denormal T must never enter zero-wait unfiltered path.
    {
        SamplingParams g = sp;
        g.temperature = 0.0f;
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        g.temperature = -0.5f;
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        g.temperature = std::numeric_limits<float>::denorm_min();
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
    }
    // Truncation / penalties / logprobs / suppression disqualify unfiltered path.
    {
        SamplingParams a = sp; a.top_k = 40;
        CHECK(zero_wait_unfiltered_eligible(a, false) == false);
        SamplingParams b = sp; b.top_p = 0.95f;
        CHECK(zero_wait_unfiltered_eligible(b, false) == false);
        SamplingParams c = sp; c.min_p = 0.05f;
        CHECK(zero_wait_unfiltered_eligible(c, false) == false);
        SamplingParams d = sp; d.repetition_penalty = 1.1f;
        CHECK(zero_wait_unfiltered_eligible(d, false) == false);
        SamplingParams e = sp; e.presence_penalty = 0.5f;
        CHECK(zero_wait_unfiltered_eligible(e, false) == false);
        SamplingParams f = sp; f.frequency_penalty = 0.2f;
        CHECK(zero_wait_unfiltered_eligible(f, false) == false);
        SamplingParams g = sp; g.logit_bias.push_back({42, -10.0f});
        CHECK(zero_wait_unfiltered_eligible(g, false) == false);
        SamplingParams h = sp; h.logprob_top = 5;
        CHECK(zero_wait_unfiltered_eligible(h, false) == false);
        SamplingParams i = sp; i.suppressed_token_id = 7;
        CHECK(zero_wait_unfiltered_eligible(i, false) == false);
    }

    // Engine shape guard matrix.
    struct FakeEngine {
        void* d_logits_ = reinterpret_cast<void*>(0x1000);
        int l0_ = 0;
        int tp_size_ = 1;
        struct { int size = 1; } shard_;
        std::vector<int> peers_;
        int vocab_local_ = 151936;
        struct { int vocab_size = 151936; } cfg_;
        bool softcap_ = false;
        bool exl3_deferred_softcap() const noexcept { return softcap_; }
    };
    FakeEngine eng;
    CHECK(engine_zero_wait_logits_ok(eng) == true);
    { auto e = eng; e.d_logits_ = nullptr; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.tp_size_ = 2; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.shard_.size = 2; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.peers_.push_back(1); CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.vocab_local_ = 75968; CHECK(!engine_zero_wait_logits_ok(e)); }
    { auto e = eng; e.softcap_ = true; CHECK(!engine_zero_wait_logits_ok(e)); }
}

void test_zero_wait_gpu_vs_host_parity_and_fallback() {
    constexpr int V = 4096;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    MockZeroWaitSamplerRuntime rt;
    GpuZeroWaitSamplerDevice<MockZeroWaitSamplerRuntime, int> dev(rt, 1, 2, /*max_rows=*/8, /*num_wg=*/32);
    CHECK(dev.available());
    CHECK(sizeof(core::XeSamplerOutDev) == 64);

    std::vector<float> logits(V);
    std::vector<float> host_row;
    ZeroWaitSamplerStats stats{};

    const uint64_t key = zero_wait_gumbel_key(123456789ULL);
    int sync_count = 0;
    int full_read_count = 0;
    auto do_sync = [&] { ++sync_count; };
    auto read_full = [&](std::vector<float>& dst) {
        ++full_read_count;
        dst = logits;
    };

    // Single-row exact parity across 32 positions and 4 temperatures.
    const std::array<float, 4> temps{0.2f, 0.7f, 1.0f, 1.5f};
    for (int step = 0; step < 32; ++step) {
        for (int i = 0; i < V; ++i) logits[i] = dist(rng);
        // Inject exact duplicate max logits to stress lowest-id tie breaking.
        logits[17] = 12.5f;
        logits[1029] = 12.5f;
        const float T = temps[size_t(step) % temps.size()];
        const uint64_t pos = static_cast<uint64_t>(step * 13 + 5);
        const int gpu_tok = zero_wait_sample_unfiltered_row(
            &dev, logits.data(), V, V, T, key, pos, do_sync, read_full, host_row, &stats);
        const int host_tok = zero_wait_gumbel_host(logits.data(), V, T, key, pos);
        CHECK(gpu_tok == host_tok);
    }
    CHECK(stats.device_rows == 32);
    CHECK(stats.host_fallbacks == 0);
    CHECK(full_read_count == 0);
    CHECK(sync_count == 32);
    CHECK(stats.d2h_bytes == 32u * 64u); // 64 B/token instead of V*4!

    // Multi-row parity (rows = 6).
    constexpr int R = 6;
    std::vector<float> multi_logits(size_t(R) * V);
    for (float& v : multi_logits) v = dist(rng);
    std::vector<float> multi_host;
    std::array<int, R> gpu_toks{};
    int multi_reads = 0;
    zero_wait_sample_unfiltered_rows(
        &dev, multi_logits.data(), R, V, V, 0.8f, key, 1000u, do_sync,
        [&](std::vector<float>& dst, int rows) {
            ++multi_reads;
            dst.assign(multi_logits.begin(), multi_logits.begin() + size_t(rows) * V);
        },
        multi_host, gpu_toks.data(), &stats);
    CHECK(multi_reads == 0);
    for (int r = 0; r < R; ++r) {
        const int ref = zero_wait_gumbel_host(multi_logits.data() + size_t(r) * V, V, 0.8f, key, 1000u + uint64_t(r));
        CHECK(gpu_toks[size_t(r)] == ref);
    }
    CHECK(stats.device_rows == 38);

    // Non-finite flag triggers clean host fallback with exact same output and stats accounting.
    rt.inject_nan_flag = true;
    const int fb_tok = zero_wait_sample_unfiltered_row(
        &dev, logits.data(), V, V, 0.7f, key, 500u, do_sync, read_full, host_row, &stats);
    const int fb_ref = zero_wait_gumbel_host(logits.data(), V, 0.7f, key, 500u);
    CHECK(fb_tok == fb_ref);
    CHECK(full_read_count == 1);
    CHECK(stats.host_fallbacks == 1);

    // All-NaN logits -> deterministic token 0 (matches CPU Sampler::build_dist).
    std::vector<float> all_nan(64, std::numeric_limits<float>::quiet_NaN());
    CHECK(zero_wait_gumbel_host(all_nan.data(), 64, 0.8f, key, 0u) == 0);
}

// -----------------------------------------------------------------------------
// 4. Sampling equivalence: greedy ties, temperature, top-k, top-p, min-p, penalties
// -----------------------------------------------------------------------------
void test_sampling_equivalence_comprehensive() {
    // 4a. Greedy tie-breaking (lowest token ID wins, ignores NaN/+Inf).
    {
        std::vector<float> logits(128, -5.0f);
        logits[10] = std::numeric_limits<float>::quiet_NaN();
        logits[20] = std::numeric_limits<float>::infinity();
        logits[55] = 3.25f;
        logits[33] = 3.25f;
        logits[99] = 3.25f;
        SamplingParams sp;
        sp.temperature = 0.0f;
        Sampler s(42);
        CHECK(s.sample_one(logits.data(), static_cast<int>(logits.size()), sp) == 33);
    }

    // 4b. GPU top-64 draw oracle (`sample_top64_draw_ref`) vs independent CPU filtered CDF across
    //     temperature, top-k, top-p, and min-p.
    {
        constexpr int K = 64;
        std::mt19937 rng(987654u);
        std::normal_distribution<float> dist(0.0f, 2.5f);
        std::vector<std::pair<float, int>> items(K);
        for (int i = 0; i < K; ++i) items[size_t(i)] = {dist(rng), i * 17 + 3};
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::array<float, K> top_v{};
        std::array<int32_t, K> top_i{};
        for (int i = 0; i < K; ++i) {
            top_v[size_t(i)] = items[size_t(i)].first;
            top_i[size_t(i)] = items[size_t(i)].second;
        }

        const uint64_t key = zero_wait_gumbel_key(777u);
        struct Case { int top_k; float temp; float top_p; float min_p; };
        const std::array<Case, 5> cases{{
            {20, 0.7f, 1.0f, 0.0f},
            {40, 0.8f, 0.9f, 0.0f},
            {64, 1.0f, 0.95f, 0.05f},
            {1,  0.9f, 0.5f, 0.2f},
            {32, 0.6f, 0.8f, 0.1f},
        }};
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            const uint64_t pos = 100u + ci;
            const auto pkt = top64_draw_cpu_ref(
                top_v.data(), top_i.data(), K, c.top_k, /*use_mass=*/false, 0.0f, /*nan_flag=*/0.0f,
                c.temp, c.top_p, c.min_p, key, pos);
            CHECK(pkt.flags == 0u);
            // Recompute exact reference draw independently.
            const int lim = std::min(K, c.top_k);
            const float mx = top_v[0];
            const float inv_t = 1.0f / c.temp;
            std::vector<float> w(size_t(lim), 0.0f);
            float sum = 0.0f;
            for (int i = 0; i < lim; ++i) {
                w[size_t(i)] = std::exp((top_v[size_t(i)] - mx) * inv_t);
                sum += w[size_t(i)];
            }
            const float min_w = c.min_p > 0.0f ? c.min_p * w[0] : 0.0f;
            int kept = 0;
            float cum = 0.0f;
            for (int i = 0; i < lim; ++i) {
                const float p = w[size_t(i)] / sum;
                if (i > 0 && min_w > 0.0f && w[size_t(i)] < min_w) break;
                ++kept;
                cum += p;
                if (c.top_p < 1.0f && cum >= c.top_p) break;
            }
            float kept_sum = 0.0f;
            for (int i = 0; i < kept; ++i) kept_sum += w[size_t(i)];
            const float target = core::sample_step_uniform01(key, pos) * kept_sum;
            float acc = 0.0f;
            int chosen = kept - 1;
            for (int i = 0; i < kept; ++i) {
                acc += w[size_t(i)];
                if (acc >= target) { chosen = i; break; }
            }
            CHECK(pkt.token_id == top_i[size_t(chosen)]);
            if (c.top_k == 1) CHECK(pkt.token_id == top_i[0]);
        }
    }

    // 4c. Repetition / frequency / presence penalties match GpuLogitFilterPlan vs CPU Sampler.
    {
        constexpr int V = 256;
        std::vector<float> base_logits(V);
        for (int i = 0; i < V; ++i) base_logits[size_t(i)] = -2.0f + 0.01f * float(i);
        base_logits[100] = 6.0f; // repeated token
        base_logits[101] = 5.5f; // non-repeated runner-up

        SamplingParams sp;
        sp.seed = 123;
        sp.temperature = 0.0f;
        sp.repetition_penalty = 1.5f;
        sp.frequency_penalty = 0.6f;
        sp.presence_penalty = 0.4f;
        sp.penalty_last_n = 16;

        std::vector<int> prompt{100, 100, 100, 50};
        Sampler cpu_sampler(sp, prompt);
        const int cpu_tok = cpu_sampler.sample_one(base_logits.data(), V, sp);

        // Apply GpuLogitFilterPlan sparse penalty upload identically to GPU kernel.
        GpuLogitFilterPlan plan(sp, V, prompt);
        std::vector<float> gpu_logits = base_logits;
        CHECK(apply_gpu_filter_plan_cpu_ref(gpu_logits.data(), V, plan));
        SamplingParams clean;
        clean.seed = 123;
        clean.temperature = 0.0f;
        Sampler gpu_ref_sampler(123);
        const int gpu_tok = gpu_ref_sampler.sample_one(gpu_logits.data(), V, clean);
        CHECK(cpu_tok == gpu_tok);
        CHECK(cpu_tok == 101); // token 100 penalized from 6.0 -> 6.0/1.5 - 3*0.6 - 0.4 = 1.8 < 5.5
    }
}

// -----------------------------------------------------------------------------
// 5. HIGH-2: Multi-GPU group (TP/PP/EP) 64 B device zero-wait packet path
// -----------------------------------------------------------------------------
struct MockSyncableRuntime : MockZeroWaitSamplerRuntime {
    int sync_calls = 0;
    void sync() { ++sync_calls; }
};

struct MockMultiGpuGroupSyncable {
    MockSyncableRuntime rt;
    int mod_256 = 1;
    int mod_128 = 2;
    int vocab = 1024;
    bool ready = true;
    bool device_logits_available = true;
    std::vector<float> d_full_logits;
    int host_read_calls = 0;

    bool zero_wait_device_ready() const noexcept { return ready; }
    MockSyncableRuntime& zero_wait_l0() noexcept { return rt; }
    int zero_wait_mod_ops() const noexcept { return mod_256; }
    int zero_wait_mod_ops_128() const noexcept { return mod_128; }
    void* zero_wait_device_logits(int /*rows*/) {
        return device_logits_available ? static_cast<void*>(d_full_logits.data()) : nullptr;
    }
    void read_all_logits(float* dst, int rows) {
        ++host_read_calls;
        std::memcpy(dst, d_full_logits.data(), static_cast<size_t>(rows) * static_cast<size_t>(vocab) * sizeof(float));
    }
};

void test_multi_gpu_group_zero_wait_path() {
    MockMultiGpuGroupSyncable grp;
    constexpr int V = 1024;
    constexpr int R = 5;
    grp.vocab = V;
    grp.d_full_logits.resize(static_cast<size_t>(R) * V);
    std::mt19937 rng(20260404u);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    for (float& v : grp.d_full_logits) v = dist(rng);

    CHECK(engine_zero_wait_logits_ok(grp) == true);
    auto dev = make_engine_zero_wait_sampler<MockSyncableRuntime, int>(grp, R);
    CHECK(dev != nullptr && dev->available());

    const uint64_t key = zero_wait_gumbel_key(999u);
    std::vector<float> scratch;
    ZeroWaitSamplerStats stats{};

    // Single-row 64 B path on multi-GPU group: zero full-vocab host gathers.
    const int tok0 = engine_zero_wait_sample_last_row(
        grp, dev.get(), V, 0.8f, key, zero_wait_gen_pos_from_input(12), scratch, &stats);
    CHECK(tok0 == zero_wait_gumbel_host(grp.d_full_logits.data(), V, 0.8f, key, zero_wait_gen_pos_from_input(12)));
    CHECK(grp.host_read_calls == 0);
    CHECK(stats.device_rows == 1);
    CHECK(stats.d2h_bytes == 64u);

    // Multi-row verify 64 B path on multi-GPU group: zero full-vocab host gathers.
    std::array<int, R> row_toks{};
    engine_zero_wait_sample_rows(
        grp, dev.get(), R, V, 0.8f, key, zero_wait_gen_pos_from_input(20), scratch, row_toks.data(), &stats);
    CHECK(grp.host_read_calls == 0);
    CHECK(stats.device_rows == 1u + R);
    CHECK(stats.d2h_bytes == (1u + R) * 64u);
    for (int r = 0; r < R; ++r) {
        const int ref = zero_wait_gumbel_host(
            grp.d_full_logits.data() + static_cast<size_t>(r) * V, V, 0.8f, key,
            zero_wait_gen_pos_from_input(20) + static_cast<uint64_t>(r));
        CHECK(row_toks[static_cast<size_t>(r)] == ref);
    }

    // Non-P2P fallback (zero_wait_device_logits returns nullptr) falls back cleanly to host Coupled Gumbel-Max
    // with bit-identical tokens!
    grp.device_logits_available = false;
    std::array<int, R> fb_toks{};
    engine_zero_wait_sample_rows(
        grp, dev.get(), R, V, 0.8f, key, zero_wait_gen_pos_from_input(20), scratch, fb_toks.data(), &stats);
    CHECK(grp.host_read_calls == 1);
    CHECK(stats.host_fallbacks == static_cast<uint64_t>(R));
    CHECK(fb_toks == row_toks);

    // Not-ready multi-GPU group reports engine_zero_wait_logits_ok == false.
    grp.ready = false;
    CHECK(engine_zero_wait_logits_ok(grp) == false);
    auto dev_unready = make_engine_zero_wait_sampler<MockSyncableRuntime, int>(grp, R);
    CHECK(dev_unready == nullptr);
}

// -----------------------------------------------------------------------------
// 6. BLOCKER-2 + HIGH-1: Single Unified T>0 Sampling Law Regression Test
//    Proves that `first-token + serial decode` and `first-token + speculative
//    verify/bonus` (including partial/full/0 accepts, k=0 serial tail, EOS stop,
//    64 B device path, and host fallback) produce bit-for-bit identical token
//    streams (ndiff == 0) at T > 0!
// -----------------------------------------------------------------------------
void test_unified_law_serial_vs_spec_parity() {
    constexpr int V = 256;
    constexpr int kPromptLen = 19;
    constexpr int kMaxTokens = 32;

    // Canonical position-key alignment check:
    //   first_tok after n_prompt tokens -> gen_pos = n_prompt
    //   decode step at input pos = n_prompt -> gen_pos = n_prompt + 1 (no collision!)
    CHECK(zero_wait_first_token_pos(kPromptLen) == static_cast<uint64_t>(kPromptLen));
    CHECK(zero_wait_gen_pos_from_input(kPromptLen) == static_cast<uint64_t>(kPromptLen + 1));
    CHECK(zero_wait_first_token_pos(kPromptLen) != zero_wait_gen_pos_from_input(kPromptLen));

    // Deterministic history-dependent logit oracle: logits at step t depend strictly on the
    // exact token prefix [0..t-1] (mirrors an exact M-invariant autoregressive Transformer).
    auto eval_logits = [&](const std::vector<int>& prefix, float* out_row) {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(prefix.size());
        for (int tok : prefix) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        for (int v = 0; v < V; ++v) {
            uint64_t z = h + static_cast<uint64_t>(v) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            const float u = static_cast<float>(z & 0xFFFFFFu) / static_cast<float>(0x1000000u);
            out_row[v] = (u - 0.5f) * 6.0f;
        }
        // Create 3 close competing top candidates so T>0 genuinely mixes across draws.
        const int c0 = static_cast<int>(h % V);
        const int c1 = static_cast<int>((h / 7u + 13u) % V);
        const int c2 = static_cast<int>((h / 29u + 71u) % V);
        out_row[c0] = 6.2f;
        out_row[c1] = 6.0f;
        out_row[c2] = 5.9f;
    };

    const std::vector<int> prompt = {11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 112, 123, 134, 145, 156, 167, 178, 189, 200};
    CHECK(static_cast<int>(prompt.size()) == kPromptLen);

    struct SimEngine {
        MockSyncableRuntime l0_;
        int mod_ops_ = 1;
        int mod_ops_128_ = 2;
        int vocab_ = V;
        std::vector<float> d_logits_buf_;
        void* d_logits_ = nullptr;
        int read_all_calls = 0;

        SimEngine() {
            d_logits_buf_.resize(static_cast<size_t>(16) * V, 0.0f);
            d_logits_ = d_logits_buf_.data();
        }
        void read_all_logits(float* dst, int rows) {
            ++read_all_calls;
            std::memcpy(dst, d_logits_buf_.data(), static_cast<size_t>(rows) * V * sizeof(float));
        }
    };

    const std::array<uint64_t, 3> seeds{42ULL, 1337ULL, 0xDEADBEEFULL};
    const std::array<float, 3> temps{0.5f, 0.8f, 1.3f};

    for (uint64_t seed : seeds) {
        for (float temp : temps) {
            const uint64_t zw_key = zero_wait_gumbel_key(seed);
            const std::set<int> eos_ids = {250};

            // --- Path A: First-token + Serial Decode (64 B device path) ---
            SimEngine eng_ser;
            auto dev_ser = make_engine_zero_wait_sampler<MockSyncableRuntime, int>(eng_ser, 1);
            CHECK(dev_ser != nullptr && dev_ser->available());
            std::vector<float> scratch_ser(V);
            ZeroWaitSamplerStats stats_ser{};

            std::vector<int> prefix_ser = prompt;
            eval_logits(prefix_ser, scratch_ser.data());
            const int first_ser = zero_wait_gumbel_host(
                scratch_ser.data(), V, temp, zw_key, zero_wait_first_token_pos(kPromptLen));
            std::vector<int> gen_ser{first_ser};
            int pos = kPromptLen;
            int cur_tok = first_ser;
            while (static_cast<int>(gen_ser.size()) < kMaxTokens && !eos_ids.count(cur_tok)) {
                prefix_ser.push_back(cur_tok);
                eval_logits(prefix_ser, eng_ser.d_logits_buf_.data());
                const int next_tok = engine_zero_wait_sample_last_row(
                    eng_ser, dev_ser.get(), V, temp, zw_key, zero_wait_gen_pos_from_input(pos),
                    scratch_ser, &stats_ser);
                ++pos;
                gen_ser.push_back(next_tok);
                cur_tok = next_tok;
            }
            CHECK(eng_ser.read_all_calls == 0);
            CHECK(stats_ser.host_fallbacks == 0);

            // --- Path B: First-token + Speculative Verify/Bonus (mixed 0/partial/full accept + k=0 tail) ---
            // Run twice: once on the 64 B device path and once with forced host fallback (inject_nan_flag=true).
            for (int force_fb = 0; force_fb < 2; ++force_fb) {
                SimEngine eng_spec;
                eng_spec.l0_.inject_nan_flag = (force_fb != 0);
                auto dev_spec = make_engine_zero_wait_sampler<MockSyncableRuntime, int>(eng_spec, 8);
                CHECK(dev_spec != nullptr && dev_spec->available());
                std::vector<float> scratch_spec(static_cast<size_t>(8) * V);
                ZeroWaitSamplerStats stats_spec{};

                std::vector<int> prefix_spec = prompt;
                eval_logits(prefix_spec, scratch_spec.data());
                const int first_spec = zero_wait_gumbel_host(
                    scratch_spec.data(), V, temp, zw_key, zero_wait_first_token_pos(kPromptLen));
                CHECK(first_spec == first_ser);
                std::vector<int> gen_spec{first_spec};
                int spos = kPromptLen;
                int scur = first_spec;
                int round_idx = 0;

                while (static_cast<int>(gen_spec.size()) < kMaxTokens && !eos_ids.count(scur)) {
                    const int remaining = kMaxTokens - static_cast<int>(gen_spec.size());
                    // Cycle through k=0 (serial fallback), k=1, k=4, k=7 to stress every spec batch shape.
                    static constexpr std::array<int, 4> kPattern{4, 7, 1, 0};
                    const int k = std::min(kPattern[static_cast<size_t>(round_idx) % kPattern.size()], remaining - 1);

                    if (k <= 0) {
                        prefix_spec.push_back(scur);
                        eval_logits(prefix_spec, eng_spec.d_logits_buf_.data());
                        const int next_tok = engine_zero_wait_sample_last_row(
                            eng_spec, dev_spec.get(), V, temp, zw_key, zero_wait_gen_pos_from_input(spos),
                            scratch_spec, &stats_spec);
                        ++spos;
                        gen_spec.push_back(next_tok);
                        scur = next_tok;
                        ++round_idx;
                        continue;
                    }

                    // Construct drafts that intentionally produce 0-accept, partial-accept, and full-accept rounds!
                    std::vector<int> drafts(static_cast<size_t>(k));
                    const int match_target = (round_idx % 3 == 0) ? 0
                                           : (round_idx % 3 == 1) ? std::min(k, 2)
                                                                  : k;
                    for (int d = 0; d < k; ++d) {
                        const size_t ser_idx = gen_spec.size() + static_cast<size_t>(d);
                        if (d < match_target && ser_idx < gen_ser.size()) {
                            drafts[static_cast<size_t>(d)] = gen_ser[ser_idx];
                        } else {
                            // Deliberate mismatch token.
                            const int avoid = (ser_idx < gen_ser.size()) ? gen_ser[ser_idx] : 0;
                            drafts[static_cast<size_t>(d)] = (avoid + 1 + d) % V;
                        }
                    }

                    // Populate M_ver = 1 + k target verify rows from exact prefix [prefix_spec, scur, drafts[0..r-1]].
                    const int m_ver = 1 + k;
                    std::vector<int> work_prefix = prefix_spec;
                    work_prefix.push_back(scur);
                    eval_logits(work_prefix, eng_spec.d_logits_buf_.data());
                    for (int d = 0; d < k; ++d) {
                        work_prefix.push_back(drafts[static_cast<size_t>(d)]);
                        eval_logits(work_prefix, eng_spec.d_logits_buf_.data() + static_cast<size_t>(1 + d) * V);
                    }

                    std::array<int, 8> zw_toks{};
                    engine_zero_wait_sample_rows(
                        eng_spec, dev_spec.get(), m_ver, V, temp, zw_key,
                        zero_wait_gen_pos_from_input(spos), scratch_spec, zw_toks.data(), &stats_spec);
                    const auto vr = core::xe_verify_coupled_gumbel_rows(zw_toks.data(), drafts.data(), k);

                    // Commit accepted prefix [scur, drafts[0..n_acc-1]] + emit accepted + bonus (clamping at EOS/max_tokens).
                    prefix_spec.push_back(scur);
                    int committed = 1;
                    bool stopped = false;
                    for (int d = 0; d < vr.accepted && static_cast<int>(gen_spec.size()) < kMaxTokens; ++d) {
                        const int tok = drafts[static_cast<size_t>(d)];
                        gen_spec.push_back(tok);
                        if (eos_ids.count(tok)) {
                            scur = tok;
                            stopped = true;
                            break;
                        }
                        prefix_spec.push_back(tok);
                        ++committed;
                    }
                    if (!stopped && static_cast<int>(gen_spec.size()) < kMaxTokens) {
                        gen_spec.push_back(vr.bonus);
                        scur = vr.bonus;
                    }
                    spos += committed;
                    ++round_idx;
                }

                // Exact bit-for-bit parity (ndiff == 0) between serial and speculative verify/bonus!
                CHECK(gen_spec.size() == gen_ser.size());
                int ndiff = 0;
                for (size_t i = 0; i < std::min(gen_ser.size(), gen_spec.size()); ++i) {
                    if (gen_spec[i] != gen_ser[i]) ++ndiff;
                }
                CHECK(ndiff == 0);
                if (force_fb == 0) {
                    CHECK(eng_spec.read_all_calls == 0);
                    CHECK(stats_spec.host_fallbacks == 0);
                } else {
                    CHECK(stats_spec.host_fallbacks > 0);
                }
            }
        }
    }

    // Rollback check: when XE_ZERO_WAIT_SAMPLER=0 or XE_DISABLE_ZERO_WAIT_SAMPLER=1, zero_wait_sampler_enabled()
    // is false across the whole request so first-token + serial + spec all use the legacy Sampler law consistently.
    {
        ScopedEnv e("XE_ZERO_WAIT_SAMPLER", "0");
        CHECK(!zero_wait_sampler_enabled());
    }
    {
        ScopedEnv e("XE_DISABLE_ZERO_WAIT_SAMPLER", "1");
        CHECK(!zero_wait_sampler_enabled());
    }
}

} // namespace

int main() {
    test_imm_append_policy();
    test_device_only_event_set();
    test_pinned_arg_ring();
    test_verify_topk_cache_and_hint();
    test_l0_runtime_bookkeeping();
    test_zero_wait_eligibility_and_rollback();
    test_zero_wait_gpu_vs_host_parity_and_fallback();
    test_sampling_equivalence_comprehensive();
    test_multi_gpu_group_zero_wait_path();
    test_unified_law_serial_vs_spec_parity();

    std::printf("test_zero_wait_sampler_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
