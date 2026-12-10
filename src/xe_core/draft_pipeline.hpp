// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: IDraftPipeline, the one cold seam in xe-core with a vtable.
//
// The drafter tier is picked at runtime from CLI flags (suffix, DFlash-2, MTP, DSpark, future
// DSpine / XeDraft). Templating the speculative loop over every engine x drafter pair would
// multiply instantiations, so the drafter is bound once per session behind this interface.
//
// Budget (hard): at most 5 virtual calls per speculative step, 0 per layer / row / launch / token.
// The canonical step, xe_draft_step() below, makes 3 (accept path) or 4 (reject path):
//   propose_async -> finish_proposals -> [target verify, not virtual] -> ingest_accepted [-> rollback]
// capabilities() is read once when the session binds, not per step.
//
// Compared with IDrafter (src/drafter.hpp) this carries what a GPU drafter needs and IDrafter
// cannot express: target hidden-state taps, device-resident proposal buffers (no host copy before
// verify), an async submit/finish split, rollback of drafter state on rejection, and an explicit
// exactness flag the server uses for X-Xe-Exact.

#include <algorithm>
#include <cstdint>

namespace xe2::core {

// Drafter tiers, numbered as DraftTree::tier_id (src/drafter.hpp) where they overlap.
enum class XeDraftTier : uint8_t { Suffix = 0, DFlash = 1, Mtp = 2, DSpark = 3, XeDraft = 4 };

struct XeDraftCapabilities {
    XeDraftTier tier = XeDraftTier::Suffix;
    int max_draft = 0;              // largest k this drafter proposes (block_size - 1, or suffix cap)
    bool needs_target_taps = false; // the target must publish hidden-state taps (enable_dflash_taps())
    bool device_proposals = false;  // proposals live in device memory (XeDraftProposal::d_*)
    bool greedy_exact = true;       // greedy verify of this drafter's chain is ndiff = 0 vs serial
    bool supports_tree = false;     // proposals may branch (parent[i] != i - 1)
};

// Device-side target state the drafter reads. Pointers are device addresses owned by the target.
struct XeTargetTaps {
    const void* d_hidden = nullptr;  // [rows, taps, hidden] target hidden states
    int taps = 0;
    int hidden = 0;
    int rows = 0;
};

// One speculative step's proposals. Device buffers are owned by the drafter and stay valid until
// the next propose_async(). Host mirrors are filled only when the drafter is host-side (suffix).
struct XeDraftProposal {
    int k = 0;                          // proposed draft tokens (excluding the anchor)
    const int* d_tokens = nullptr;      // [k] device token ids
    const int* d_parent = nullptr;      // [k] parent index, -1 = anchor; null = linear chain
    const float* d_conf = nullptr;      // [k] T=1 confidence (adaptive-K input), may be null
    const int* d_q_ids = nullptr;       // [k, q_top_k] proposal ids for exact rejection sampling
    const float* d_q_probs = nullptr;   // [k, q_top_k]
    int q_top_k = 0;
    const int* h_tokens = nullptr;      // host mirror, host-side drafters only
    bool exact = true;                  // proposal path keeps greedy verify bit-exact
};

struct XeDraftRequest {
    int anchor_token = 0;
    int anchor_pos = 0;
    int k_cap = 0;   // already clamped by xe_clamp_draft_k()
    XeTargetTaps taps{};
};

struct XeVerifyOutcome {
    int accepted = 0;     // accepted draft tokens, 0..k
    int bonus_token = 0;  // target token after the accepted prefix
    int commit_pos = 0;   // first position after the committed tokens
};

class IDraftPipeline {
public:
    virtual ~IDraftPipeline() = default;
    virtual XeDraftCapabilities capabilities() const = 0;
    // Enqueue proposal work; returns false when there is nothing to propose this step.
    virtual bool propose_async(const XeDraftRequest& req) = 0;
    // Wait for propose_async() work and expose its buffers.
    virtual XeDraftProposal finish_proposals() = 0;
    // Advance drafter state by the committed tokens (accepted drafts + bonus).
    virtual void ingest_accepted(const XeVerifyOutcome& out) = 0;
    // Undo drafter state written for rejected proposals (ReplaySSM / drafter KV rewind).
    virtual void rollback(int keep_pos) = 0;
};

// The M = 1 + k fail-closed clamp (the forward_batch verify bound). Without it a drafter with
// max_draft = 15 on a target with max_decode_batch = 8 would reach verify with M = 16 and throw.
constexpr int xe_clamp_draft_k(int max_draft, int max_decode_batch, int remaining_tokens) {
    return std::max(0, std::min({max_draft, max_decode_batch - 1, remaining_tokens - 1}));
}

struct XeDraftStepResult {
    bool proposed = false;
    XeDraftProposal proposal{};
    XeVerifyOutcome outcome{};
};

// One speculative step through the seam. `verify(const XeDraftProposal&) -> XeVerifyOutcome` is the
// target's verify, called directly (templated, never virtual). k == 0 still runs verify so the
// caller gets the target's next token on the same path.
template <class Verify>
XeDraftStepResult xe_draft_step(IDraftPipeline& drafter, const XeDraftRequest& req, Verify&& verify) {
    XeDraftStepResult r;
    r.proposed = req.k_cap > 0 && drafter.propose_async(req);
    if (r.proposed) r.proposal = drafter.finish_proposals();
    r.outcome = verify(static_cast<const XeDraftProposal&>(r.proposal));
    drafter.ingest_accepted(r.outcome);
    if (r.proposed && r.outcome.accepted < r.proposal.k) drafter.rollback(r.outcome.commit_pos);
    return r;
}

// Exactness of a served step: true only if both the drafter's proposal path and the session's
// sampling are exact. Feeds GenerateStats -> X-Xe-Exact.
constexpr bool xe_step_exact(const XeDraftCapabilities& caps, const XeDraftProposal& p, bool greedy) {
    return greedy && caps.greedy_exact && p.exact;
}

}  // namespace xe2::core
