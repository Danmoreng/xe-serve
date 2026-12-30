// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU-testable contract for Hybrid Spine-Recorded Replay under MoE Offload
// (experimental opt-in: XE_MOE_OFFLOAD_REPLAY=1; default =0 immediate command list).
//
// Measured on 1x Arc Pro B70 (VRAM-cap sim 11.2 GiB, EXL3 4.17bpw, T=1.0 P=0.95 K=20):
//   - Bit-exact (ndiff=0 plain, MTP-K2, XE_GDN_SSTATE=bf16; identical hit/tier3/accept on n=3 AB/BA).
//   - Submitting 2L+1 recorded command lists/token on non-in-order regular queue adds +66..99 us/sync
//     of route-wait vs immediate ring-buffer streaming (cmdlist_), so default stays =0 until a
//     device-side slot map / single-CL replay removes the cross-CL submit overhead.
//   - >4 GiB tensor slabs are excluded fail-closed (observed corruption/timeout under 18.0 GiB cap).
//
// When MoE offload (--moe-cache-slots) is active, routed experts live in a VRAM slab indexed by
// dynamic host-planned d_slot_ids_. Instead of disabling replay entirely and issuing ~960+ eager
// launches per token, each layer records:
//   - spine_cl[l]: static pre-MoE spine ([PLE] + attn_hc + GDN/QSA + mlp_hc + router + D2H ids
//                  + mid-list ev_route signal + shared expert + ev_sh[l&1] signal)
//   - routed_cl[l]: ev_sh[l&1] & ev_load waits + group + routed MoE kernels reading fixed
//                   slab base pointers and dynamic d_slot_ids_ + weighted reduce + ev_done[l&1]
//   - tail_cl:      ev_done[(L-1)&1] wait + final hc combine + mtp_h_save + final mixer
//                   + lm_head + in-graph top-K + compact D2H
// Ping-ponging ev_sh[2] and ev_done[2] keeps every reset strictly ordered after its consumer
// without extra host syncs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

inline constexpr size_t kQ4OffloadReplayCacheSize = 16;

// Strict parser for XE_MOE_OFFLOAD_REPLAY (unset/empty/"0" -> false opt-in default, "1" -> true).
inline bool parse_moe_offload_replay_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    throw std::runtime_error("Fail-closed: XE_MOE_OFFLOAD_REPLAY must be 0 or 1 (got '" + std::string(raw) + "')");
}

enum Q4OffloadReplayFlags : uint8_t {
    kOffloadReplayFlagVerify      = 1u << 0,
    kOffloadReplayFlagTopK        = 1u << 1,
    kOffloadReplayFlagTreeVerify  = 1u << 2,
    kOffloadReplayFlagDflashTaps  = 1u << 3,
    kOffloadReplayFlagUeBitmap    = 1u << 4,
    kOffloadReplayFlagHasLora     = 1u << 5,
    kOffloadReplayFlagMtpSave     = 1u << 6,
};

inline uint8_t make_offload_replay_flags(bool is_verify, bool compute_topk, bool tree_verify,
                                         bool has_dflash_taps, bool ue_bitmap, bool has_lora,
                                         bool mtp_save) noexcept {
    uint8_t f = 0;
    if (is_verify)       f |= kOffloadReplayFlagVerify;
    if (compute_topk)    f |= kOffloadReplayFlagTopK;
    if (tree_verify)     f |= kOffloadReplayFlagTreeVerify;
    if (has_dflash_taps) f |= kOffloadReplayFlagDflashTaps;
    if (ue_bitmap)       f |= kOffloadReplayFlagUeBitmap;
    if (has_lora)        f |= kOffloadReplayFlagHasLora;
    if (mtp_save)        f |= kOffloadReplayFlagMtpSave;
    return f;
}

struct Q4OffloadReplayKey {
    int M = 0;
    int slot = 0;
    int bucket = 0;
    uint8_t flags = 0;
    uint8_t gdn_state_dtype = 0; // GdnStateDtype (0 = F32, 1 = BF16)
    uint8_t cert_tau_k = 0;      // certified lm_head K threshold (0 = full BF16 / not certified)

    bool operator==(const Q4OffloadReplayKey& o) const noexcept = default;
};

struct Q4OffloadReplayKeyHash {
    size_t operator()(const Q4OffloadReplayKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const int fields[] = {k.M, k.slot, k.bucket, static_cast<int>(k.flags),
                              static_cast<int>(k.gdn_state_dtype), static_cast<int>(k.cert_tau_k)};
        for (int v : fields) {
            h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(v))) * 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct Q4OffloadReplayEligibilityInput {
    bool enabled = false;
    int moe_slots = 0;
    int tp_size = 1;
    bool pp_stage = false;
    bool loop_enabled = false;
    bool mrope_active = false;
    bool ts_enabled = false;
    bool profile_enabled = false;
    bool ue_print = false;
    bool cpu_cold_on = false;
    bool has_copy_engine = false;
    bool route_overlap_ok = false;
    bool compute_lm_head = false;
    bool has_dump_logits = false;
    int M = 0;
    int max_verify_m = 8;
    int slot = 0;
};

inline bool q4_offload_replay_eligible(const Q4OffloadReplayEligibilityInput& in) noexcept {
    return in.enabled &&
           in.moe_slots > 0 &&
           in.tp_size == 1 &&
           !in.pp_stage &&
           !in.loop_enabled &&
           !in.mrope_active &&
           !in.ts_enabled &&
           !in.profile_enabled &&
           !in.ue_print &&
           !in.cpu_cold_on &&
           in.has_copy_engine &&
           in.route_overlap_ok &&
           in.compute_lm_head &&
           !in.has_dump_logits &&
           in.M >= 1 && in.M <= in.max_verify_m &&
           in.slot >= 0;
}

// Pure LRU eviction helper matching Qwen4Engine::make_room_for_graph invariants.
// Returns the evicted entry (if capacity was reached) so the caller can wait for
// its last_submission before destroying every recorded command list inside it.
template <typename Entry, typename RetireFn>
inline bool q4_offload_replay_make_room(
    std::unordered_map<Q4OffloadReplayKey, Entry, Q4OffloadReplayKeyHash>& cache,
    size_t capacity,
    RetireFn&& retire) {
    if (capacity == 0 || cache.size() < capacity) return false;
    auto oldest = std::min_element(cache.begin(), cache.end(), [](const auto& a, const auto& b) {
        return a.second.last_submission < b.second.last_submission;
    });
    retire(oldest->second);
    cache.erase(oldest);
    return true;
}

// Verifies the 2-slot ping-pong event state machine for an L-layer step:
//   - At layer l (p = l & 1), ev_sh[p] and ev_done[p] must not be pending from layer l-1.
//   - ev_route is waited on before ev_load / ev_done[p] are reset.
// Returns false if any layer violates the ordering contract.
inline bool q4_offload_replay_verify_event_schedule(int num_layers) noexcept {
    if (num_layers <= 0) return false;
    bool sh_busy[2] = {false, false};
    bool done_busy[2] = {false, false};
    bool route_busy = false;
    bool load_busy = false;
    int last_done_owner = -1;
    int last_sh_owner[2] = {-1, -1};
    for (int l = 0; l < num_layers; ++l) {
        const int p = l & 1;
        // 1. Reset ev_route & ev_sh[p] before submitting spine[l].
        if (route_busy) return false;
        if (sh_busy[p]) return false;
        route_busy = true;
        // 2. spine[l] waits on ev_done[1-p] (if l > 0), signals ev_route, runs shared expert, signals ev_sh[p].
        if (l > 0) {
            if (!done_busy[1 - p] || last_done_owner != l - 1) return false;
            done_busy[1 - p] = false;
            load_busy = false; // routed[l-1] waited on ev_load before signalling ev_done[1-p]
        }
        // Host syncs on ev_route.
        route_busy = false;
        sh_busy[p] = true;
        last_sh_owner[p] = l;
        // 3. Reset ev_done[p] & ev_load after ev_route returns.
        if (done_busy[p]) return false;
        if (load_busy) return false;
        // 4. BCS issues miss copies + h2d_bcs(d_slot_ids_, ev_load).
        load_busy = true;
        // 5. routed[l] waits on ev_sh[p] and ev_load, signals ev_done[p].
        if (!sh_busy[p] || last_sh_owner[p] != l || !load_busy) return false;
        sh_busy[p] = false;
        done_busy[p] = true;
        last_done_owner = l;
    }
    // tail_cl waits on ev_done[(num_layers - 1) & 1], then sync_queue() drains everything.
    const int last_p = (num_layers - 1) & 1;
    return done_busy[last_p] && last_done_owner == num_layers - 1 && !sh_busy[0] && !sh_busy[1];
}

} // namespace xe2
