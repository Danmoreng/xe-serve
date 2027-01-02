// SPDX-License-Identifier: Apache-2.0
// Copyright 2027 xe-serve contributors

#include "../src/nemochonk_expert_frequency.hpp"
#include "../src/nemochonk_tier_io.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>

using namespace xe2;
using Counts = std::unordered_map<uint64_t, uint32_t>;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    const char* name = "XE_NC_FREQ_DECAY";
    unsetenv(name);
    CHECK(NcExpertFrequency::interval_from_env() == 65536);
    for (auto v : {"", "-1", " 1", "1 ", "123x", "0x10", "4294967296", "999999999999999999999"}) {
        setenv(name, v, 1);
        bool rejected = false;
        try {
            (void)NcExpertFrequency::interval_from_env();
        } catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find(name) != std::string::npos;
        }
        CHECK(rejected);
    }
    setenv(name, "4294967295", 1);
    CHECK(NcExpertFrequency::interval_from_env() == UINT32_MAX);
    setenv(name, "0", 1);
    CHECK(NcExpertFrequency::interval_from_env() == 0);
    NcExpertFrequency off(NcExpertFrequency::interval_from_env(), true);
    unsetenv(name);
    off.note_use(1, 65537);
    CHECK(off.score(1) == 65537);
    off.seed(2, UINT32_MAX - 1, UINT32_MAX - 1);
    off.note_use(2, 3);
    Counts saved;
    off.append_hot_counts(saved);
    CHECK(off.score(2) == UINT32_MAX && saved.at(2) == UINT32_MAX);

    NcExpertFrequency live;
    live.note_use(7, 0);
    CHECK(live.score(7) == 0 && live.empty());
    live.note_use(7, 65535);
    CHECK(live.score(7) == 65535);
    live.note_use(8, 1);
    CHECK(live.score(7) == 32767 && live.score(8) == 0);
    live.seed(9, 10, 500);
    live.note_use(9, 5);
    CHECK(live.score(9) == 15);
    Counts disabled;
    live.append_hot_counts(disabled);
    CHECK(disabled.empty());

    // A cold expert eventually overtakes a previously dominant one.
    NcExpertFrequency shift(8);
    for (int i = 0; i < 80; ++i) shift.note_use(1, 1);
    for (int i = 0; i < 8; ++i) shift.note_use(2, 1);
    CHECK(shift.score(2) > shift.score(1));

    // Weighted MTP hits may straddle a boundary or span several of them.
    for (uint32_t interval : {1u, 2u, 4u, 7u, UINT32_MAX}) {
        NcExpertFrequency weighted(interval, true), singles(interval, true);
        for (int i = 0; i < 40; ++i) {
            weighted.note_use(i % 3, 3);
            for (int j = 0; j < 3; ++j) singles.note_use(i % 3, 1);
            for (int k = 0; k < 3; ++k) CHECK(weighted.score(k) == singles.score(k));
        }
        Counts totals;
        weighted.append_hot_counts(totals);
        CHECK(totals.at(0) == 42 && totals.at(1) == 39 && totals.at(2) == 39);
    }

    // Real profile round trip, including untouched and fully decayed entries.
    NcExpertFrequency mx(4, true), x3(4, true);
    const uint64_t mtp = uint64_t(9999) << 32;
    CHECK(mx.seed_mxfp4(42, 1000, false) == 1000 && mx.score(42) == 12);
    CHECK(mx.seed_mxfp4(mtp, UINT32_MAX, true) == uint64_t(UINT32_MAX) * 8 && mx.score(mtp) == 48);
    mx.note_use(42, 4);
    CHECK(mx.score(42) == 8);
    x3.seed(43, 2, 900);
    x3.seed(44, 1, 0); // Wide prefill hint only.
    x3.note_use(45, 16);
    CHECK(x3.score(43) == 0 && mx.score(42) == 8);
    Counts counts;
    mx.append_hot_counts(counts);
    x3.append_hot_counts(counts);
    CHECK(counts.size() == 4 && !counts.count(44));
    const auto path = std::filesystem::temp_directory_path() / ("xe_nc_freq_" + std::to_string(getpid()));
    CHECK(nemochonk_save_hot_profile(path.string(), 2048, 512, 0, 40, counts));
    const auto entries = nemochonk_load_hot_profile(path.string(), 2048, 512, 0, 40);
    std::filesystem::remove(path);
    Counts restored;
    for (auto& e : entries) restored[e.key] = e.freq;
    CHECK(restored.size() == 4 && restored.at(42) == 1004 && restored.at(mtp) == UINT32_MAX);
    CHECK(restored.at(43) == 900 && restored.at(45) == 16);
    return 0;
}
