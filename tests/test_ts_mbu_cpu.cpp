// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/adaptive_wait.hpp"
#include "../src/host_profile.hpp"
#include "../src/qwen4_exl3.hpp"
#include "../src/ts_mbu.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <string>

using namespace xe2;

static std::string report(const TsMbuRange& row, double ceiling) {
    const std::array us{21.0, 0.25, 1.75, 0.0};
    FILE* f = std::tmpfile();
    assert(f);
    row.print(f, us, ceiling);
    std::rewind(f);
    char line[256]{};
    if (!std::fgets(line, sizeof(line), f)) line[0] = '\0';
    std::fclose(f);
    return line;
}

static std::string report_runtime(const TsStepRuntimeSummary& s, const char* tag) {
    FILE* f = std::tmpfile();
    assert(f);
    s.print(f, tag);
    std::rewind(f);
    char line[512]{};
    if (!std::fgets(line, sizeof(line), f)) line[0] = '\0';
    std::fclose(f);
    return line;
}

int main() {
    assert(ts_projection_name(0, "router") == "L0.router");
    assert(ts_projection_name(-1, "lm_head") == "lm_head");
    Q4Exl3Part gate{7, 2048, 512}, up{8, 2048, 512};
    struct Wrapped { Q4Exl3Part base; };
    const std::array fused{gate, up};
    const std::array wrapped{Wrapped{gate}, Wrapped{up}};
    assert(exl3_parts_bytes(fused) == 463872 + 529408);
    assert(exl3_parts_bytes(wrapped) == exl3_parts_bytes(fused));
    struct Packed {
        int K, N, bits;
        bool u_pack, d_row, bias_corr;
        std::vector<Q4Exl3Part> exl3_parts;
    };
    assert(packed_linear_bytes(Packed{128, 16, 4, true, true, true, {}}) == 1216);
    assert(packed_linear_bytes(Packed{128, 16, 8, false, true, false, {}}) == 2112);
    assert(packed_linear_bytes(Packed{2048, 1024, 0, false, false, false, {gate, up}}) == 993280);
    static_assert(exl3_weight_bytes(2048, 512, 7) == 463872);
    static_assert(16 * exl3_weight_bytes(2048, 512, 8) == 8470528);
    const TsMbuRange r{1, 3, "L2.shared.down", 850000};
    const auto line = report(r, 500);
    assert(line.find("L2.shared.down launches=2 weight_B=850000 us=2.000 GB/s=425.00 MBU=85.00%") != std::string::npos);
    assert(line.find("<85%") == std::string::npos);
    assert(report(r, 608).find("<85%") != std::string::npos);
    assert(report(r, 224).find("189.73%") != std::string::npos);
    assert(report({2, 4, "zero", 100}, 608).find("incomplete") != std::string::npos);
    assert(report({4, 5, "missing", 100}, 608).find("incomplete") != std::string::npos);

    // TsStepRuntimeSummary formatting
    TsStepRuntimeSummary rts{};
    rts.syncs = 2;
    rts.implicit_drains = 1;
    rts.launches = 200;
    rts.barriers = 40;
    rts.arg_hits = 900;
    rts.arg_misses = 100;
    rts.fast_cache_hits = 190;
    rts.h2d_bytes = 256;
    rts.d2h_bytes = 64;
    const auto rt_line = report_runtime(rts, "decode");
    assert(rt_line.find("[TS-RUNTIME decode] syncs=2 implicit_drains=1 launches=200 barriers=40") != std::string::npos);
    assert(rt_line.find("arg_hit=90.0% fast_hit=95.0% h2d_B=256 d2h_B=64") != std::string::npos);

    // HostProfile runtime counters summary + reset
    HostProfile hp;
    const auto t0 = HostProfile::Clock::now();
    hp.reset(t0);
    assert(!hp.counters().any());
    assert(hp.summary(t0).find("sync(ccs/q/b0/b1/ev)") == std::string::npos);
    hp.counters().sync_ccs = 1;
    hp.counters().sync_queue = 2;
    hp.counters().sync_bcs0 = 3;
    hp.counters().sync_bcs1 = 4;
    hp.counters().sync_event = 5;
    hp.counters().wait_spin_hits = 3;
    hp.counters().wait_os_blocks = 1;
    hp.counters().implicit_drain_stalls = 2;
    hp.counters().launches = 100;
    hp.counters().barriers = 12;
    hp.counters().records = 1;
    hp.counters().arg_hits = 80;
    hp.counters().arg_misses = 20;
    hp.counters().h2d_bytes = 128;
    hp.counters().d2h_bytes = 64;
    assert(hp.counters().any() && hp.counters().total_syncs() == 15);
    const auto sum = hp.summary(t0 + std::chrono::milliseconds(5));
    assert(sum.find("sync(ccs/q/b0/b1/ev)=1/2/3/4/5 spin=75% block=1 drain=2") != std::string::npos);
    assert(sum.find("launch=100 bar=12 rec=1 arg_hit=80% h2d=128B d2h=64B") != std::string::npos);
    hp.reset(t0 + std::chrono::milliseconds(6));
    assert(!hp.counters().any());

    // spin_then_block_batched_status: spin hit vs OS block vs 0-budget direct block
    {
        int polls = 0;
        bool blocked = true;
        int res = spin_then_block_batched_status<std::chrono::steady_clock, 4>(
            0, std::chrono::microseconds(5000), std::chrono::microseconds(5000),
            [&] { return (++polls >= 3) ? 7 : 0; },
            [&] { return 99; }, &blocked);
        assert(res == 7 && !blocked && polls == 3);
    }
    {
        struct FakeClock {
            using duration = std::chrono::nanoseconds;
            using time_point = std::chrono::time_point<FakeClock>;
            static time_point now() {
                static int64_t ns = 0;
                ns += 50000;
                return time_point(duration(ns));
            }
        };
        bool blocked = false;
        int res = spin_then_block_batched_status<FakeClock, 2>(
            0, std::chrono::microseconds(10), std::chrono::microseconds(20),
            [] { return 0; },
            [] { return 42; }, &blocked);
        assert(res == 42 && blocked);
    }
    {
        bool blocked = false;
        int res = spin_then_block_batched_status(
            0, std::chrono::microseconds(0), std::chrono::microseconds(0),
            [] { return 7; },
            [] { return 55; }, &blocked);
        assert(res == 55 && blocked);
    }

    std::puts("TS-MBU: PASS");
}
