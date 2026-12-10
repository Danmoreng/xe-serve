// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the cached-MoE decode router readback ordering (src/qwen4_moe_route_order.hpp).
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_moe_route_order_cpu.cpp -o test_moe_route_order_cpu
#include "../src/qwen4_moe_route_order.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace xe2;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

template <class F> static bool throws_runtime(F&& f) { try { f(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; } return false; }
template <class F> static bool throws_logic(F&& f) { try { f(); } catch (const std::logic_error&) { return true; } catch (...) { return false; } return false; }

int main() {
    // Strict 0/1 parsing: unset -> default, "0"/"1" -> value, everything else fails closed.
    CHECK(q4_moe_route_parse_switch("X", nullptr, false) == false);
    CHECK(q4_moe_route_parse_switch("X", nullptr, true) == true);
    CHECK(q4_moe_route_parse_switch("X", "0", true) == false);
    CHECK(q4_moe_route_parse_switch("X", "1", false) == true);
    for (const char* bad : {"", "2", "true", "on", " 1", "1 ", "01", "-1", "yes"}) {
        CHECK(throws_runtime([&] { (void)q4_moe_route_parse_switch("XE_MOE_ROUTE_OVERLAP", bad, false); }));
    }
    try { (void)q4_moe_route_parse_switch("XE_MOE_ROUTE_OVERLAP", "maybe", false); CHECK(false); }
    catch (const std::runtime_error& e) { CHECK(std::string(e.what()).find("XE_MOE_ROUTE_OVERLAP must be 0 or 1") == 0); }

    // Order decision: overlapped only when every precondition holds.
    Q4MoeRouteOrderIn in;
    in.toggle = true; in.cached = true; in.M = 1; in.max_decode_batch = 8; in.fold_shared = false; in.copy_engine = true;
    CHECK(q4_moe_route_overlapped(in));
    for (int M = 1; M <= 8; ++M) { in.M = M; CHECK(q4_moe_route_overlapped(in)); }
    in.M = 9;  CHECK(!q4_moe_route_overlapped(in));   // prefill path keeps its own order
    in.M = 0;  CHECK(!q4_moe_route_overlapped(in));
    in.M = 1;
    { auto x = in; x.toggle = false;      CHECK(!q4_moe_route_overlapped(x)); }   // default: blocking order
    { auto x = in; x.cached = false;      CHECK(!q4_moe_route_overlapped(x)); }   // every expert resident: no routing at all
    { auto x = in; x.fold_shared = true;  CHECK(!q4_moe_route_overlapped(x)); }   // nothing independent to queue first
    { auto x = in; x.copy_engine = false; CHECK(!q4_moe_route_overlapped(x)); }   // no event pool for the readback
    in.max_decode_batch = 16; in.M = 16; CHECK(q4_moe_route_overlapped(in));

    // Phase: begin -> finish, strictly alternating.
    Q4MoeRoutePhase ph;
    CHECK(!ph.pending());
    CHECK(throws_logic([&] { ph.finish(); }));       // routed kernels may never read slot ids that were not waited on
    ph.begin(); CHECK(ph.pending());
    CHECK(throws_logic([&] { ph.begin(); }));        // one readback in flight per step
    CHECK(ph.pending());
    ph.finish(); CHECK(!ph.pending());
    CHECK(throws_logic([&] { ph.finish(); }));
    ph.begin(); ph.reset(); CHECK(!ph.pending());   // error rollback clears an armed readback
    ph.begin(); ph.finish();                         // usable again after a rollback

    std::puts("test_moe_route_order_cpu: all checks passed");
    return 0;
}
