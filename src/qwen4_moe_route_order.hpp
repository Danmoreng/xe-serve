// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free ordering logic for the cached-MoE decode router readback (--moe-cache-slots).
//
// Blocking order (default): router -> D2H ids -> full-device sync -> plan + copies -> shared expert -> routed kernels.
// Overlapped order (XE_MOE_ROUTE_OVERLAP=1): router -> D2H ids + barrier event -> shared expert -> host waits for the
// event only -> plan + copies -> routed kernels. The shared expert reads x and writes its own scratch, never the routed
// slots or the slot ids, so both orders run the same kernels on the same inputs: output is bit-identical.
// Tested in tests/test_moe_route_order_cpu.cpp.
#pragma once

#include <stdexcept>
#include <string>

namespace xe2 {

// Fail-closed 0/1 parse for the toggle: nullptr -> dflt, "0" / "1" -> that value, anything else throws.
inline bool q4_moe_route_parse_switch(const char* name, const char* value, bool dflt) {
    if (value == nullptr) return dflt;
    const std::string v(value);
    if (v != "0" && v != "1") throw std::runtime_error(std::string(name) + " must be 0 or 1 (got '" + v + "')");
    return v == "1";
}

struct Q4MoeRouteOrderIn {
    bool toggle = false;           // XE_MOE_ROUTE_OVERLAP
    bool cached = false;           // layer has a MoE cache class (--moe-cache-slots)
    int  M = 0;                    // rows in this step
    int  max_decode_batch = 0;     // M above this takes the prefill path
    bool fold_shared = false;      // shared expert is folded into the routed kernels: nothing independent to queue first
    bool copy_engine = false;      // the readback event lives in the copy-engine event pool
};

// True when the router readback may wait on its own event while the shared expert is already queued.
inline bool q4_moe_route_overlapped(const Q4MoeRouteOrderIn& in) {
    return in.toggle && in.cached && in.M >= 1 && in.M <= in.max_decode_batch && !in.fold_shared && in.copy_engine;
}

// begin() queues the readback and arms the phase; finish() consumes it. Out-of-order use is a logic error, so a
// routed kernel can never read slot ids from a step whose readback was never waited on.
class Q4MoeRoutePhase {
public:
    void begin() {
        if (pending_) throw std::logic_error("moe route: readback already pending");
        pending_ = true;
    }
    void finish() {
        if (!pending_) throw std::logic_error("moe route: finish without a pending readback");
        pending_ = false;
    }
    void reset() noexcept { pending_ = false; }
    bool pending() const noexcept { return pending_; }
private:
    bool pending_ = false;
};

}  // namespace xe2
