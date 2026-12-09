// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Qwen4 DFlash compact-head vocab map
// (src/qwen4_dflash2.hpp: load, plan, ring seed, LRU eviction, remap, sidecar resolve).
//
//   CPATH=/tmp/l0-inc g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc tests/test_dflash_vocab_map_cpu.cpp -o /tmp/test_dflash_vocab_map_cpu && /tmp/test_dflash_vocab_map_cpu
#include "qwen4_dflash2.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_failed = 0;

static void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failed;
}

static void write_bytes(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

static void write_ids(const fs::path& path, const std::vector<int>& ids) {
    std::string bytes;
    bytes.resize(ids.size() * 4);
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(ids[i]));
        bytes[i * 4] = static_cast<char>(u & 0xffu);
        bytes[i * 4 + 1] = static_cast<char>((u >> 8) & 0xffu);
        bytes[i * 4 + 2] = static_cast<char>((u >> 16) & 0xffu);
        bytes[i * 4 + 3] = static_cast<char>((u >> 24) & 0xffu);
    }
    write_bytes(path, bytes);
}

static bool throws_with(const char* needle, const auto& fn) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        return msg.find("fail-closed") != std::string::npos && msg.find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
    return false;
}

static bool consistent(const xe2::DflashCompactState& st) {
    if (static_cast<int>(st.slot_id.size()) != st.static_n + st.ring_n) return false;
    if (static_cast<int>(st.id_slot.size()) != st.vocab) return false;
    if (static_cast<int>(st.ring_init.size()) != st.ring_n) return false;
    std::set<int> rows;
    for (int id = 0; id < st.vocab; ++id) {
        const int slot = st.id_slot[static_cast<size_t>(id)];
        if (slot == -1) continue;
        if (slot < 0 || slot >= static_cast<int>(st.slot_id.size())) return false;
        if (st.slot_id[static_cast<size_t>(slot)] != id) return false;
        if (!rows.insert(slot).second) return false;
    }
    if (static_cast<int>(rows.size()) != static_cast<int>(st.slot_id.size())) return false;
    for (int s = 0; s < static_cast<int>(st.slot_id.size()); ++s) {
        if (xe2::dflash_remap_row(st, s) != st.slot_id[static_cast<size_t>(s)]) return false;
    }
    return true;
}

static std::vector<int> range_ids(int begin, int n) {
    std::vector<int> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = begin + i;
    return ids;
}

int main() {
    const fs::path root = fs::temp_directory_path() /
                          ("xe_dflash_vocab_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);

    {
        const auto ids = range_ids(0, 16);
        const auto st = xe2::make_dflash_compact_state(ids, 16, 4, 64);
        bool ring_ok = st.ring_init.size() == 4;
        for (int i = 0; i < 4; ++i) ring_ok = ring_ok && st.ring_init[static_cast<size_t>(i)] == 16 + i;
        bool remap_ok = true;
        for (int row = 0; row < 20; ++row) remap_ok = remap_ok && xe2::dflash_remap_row(st, row) == row;
        check("identity prefix keeps rows 0..N-1 and seeds the ring with the next ids", ring_ok && remap_ok && consistent(st));
    }
    {
        std::vector<int> mapped;
        for (int id = 100; id < 120; ++id) mapped.push_back(id);
        auto st = xe2::make_dflash_compact_state(mapped, 16, 4, 200);
        bool tail = true;
        for (int r = 0; r < 4; ++r) tail = tail && st.ring_init[static_cast<size_t>(r)] == 116 + r;
        tail = tail && st.id_slot[0] == -1 && xe2::dflash_remap_row(st, 0) == 100 && xe2::dflash_remap_row(st, 16) == 116;
        const int unseen[] = {0, 1};
        const auto dirty1 = xe2::dflash_compact_observe(st, unseen, 1);
        const bool evict_oldest = dirty1.size() == 1 && dirty1[0] == 19 && xe2::dflash_remap_row(st, 19) == 0 &&
                                  xe2::dflash_remap_row(st, 16) == 116 && st.id_slot[119] == -1;
        const auto dirty2 = xe2::dflash_compact_observe(st, unseen + 1, 1);
        const bool evict_next = dirty2.size() == 1 && dirty2[0] == 18 && xe2::dflash_remap_row(st, 18) == 1 &&
                                xe2::dflash_remap_row(st, 19) == 0;
        const int fixed_id = 100;
        const auto dirty_fixed = xe2::dflash_compact_observe(st, &fixed_id, 1);
        const auto restored = xe2::dflash_compact_reset(st);
        bool back = restored.size() == 2;
        for (int r = 0; r < 4; ++r) back = back && xe2::dflash_remap_row(st, 16 + r) == 116 + r;
        back = back && st.id_slot[0] == -1 && st.id_slot[1] == -1 && dirty_fixed.empty() && consistent(st);
        check("map tail seeds the ring; the oldest ring row is evicted; reset restores it",
              tail && evict_oldest && evict_next && back);
    }
    {
        const auto mapped = range_ids(50, 16);
        const auto st = xe2::make_dflash_compact_state(mapped, 0, 4, 80);
        bool ok = xe2::dflash_remap_row(st, 0) == 50 && st.ring_init[0] == 0 && st.ring_init[1] == 1 &&
                  st.ring_init[2] == 2 && st.ring_init[3] == 3 && consistent(st);
        check("a prefix of 0 keeps the whole file and fills the ring with the lowest missing ids", ok);
    }
    {
        auto st = xe2::make_dflash_compact_state(range_ids(0, 16), 16, 1, 32);
        const int ids[] = {20, 21};
        const auto before = st.slot_id;
        const auto dirty = xe2::dflash_compact_observe(st, ids, 2);
        const bool ok = dirty.size() == 1 && dirty[0] == 16 && xe2::dflash_remap_row(st, 16) == 21 &&
                        st.slot_id[0] == before[0] && consistent(st);
        check("one ring row keeps the last unseen id when two arrive together", ok);
    }
    {
        auto st = xe2::make_dflash_compact_state(range_ids(0, 16), 16, 4, 64);
        const auto snapshot = st.slot_id;
        const bool rejected = throws_with("out of vocab", [&] { const int bad[] = {1, 99}; xe2::dflash_compact_observe(st, bad, 2); });
        check("an out-of-range observed id is rejected before the ring changes", rejected && st.slot_id == snapshot);
        check("a compact row outside the head is rejected",
              throws_with("outside the head", [&] { xe2::dflash_remap_row(st, -1); }) &&
                  throws_with("outside the head", [&] { xe2::dflash_remap_row(st, 20); }));
        check("a null observe list is rejected", throws_with("null", [&] { xe2::dflash_compact_observe(st, nullptr, 1); }));
    }
    {
        std::vector<int> dup = range_ids(0, 16);
        dup.push_back(0);
        check("a duplicate past the kept prefix is rejected",
              throws_with("repeats", [&] { xe2::make_dflash_compact_state(dup, 16, 0, 32); }));
        check("fewer than 16 fixed ids is rejected",
              throws_with("at least 16", [&] { xe2::make_dflash_compact_state(range_ids(0, 10), 0, 0, 32); }));
        check("a prefix longer than the file is rejected",
              throws_with("exceeds", [&] { xe2::make_dflash_compact_state(range_ids(0, 16), 17, 0, 64); }));
        check("fixed rows plus the ring must fit in the vocab",
              throws_with("exceed the vocabulary", [&] { xe2::make_dflash_compact_state(range_ids(0, 16), 16, 4, 18); }));
    }
    {
        const fs::path path = root / "map.i32";
        std::vector<int> ids = {1, 0};
        for (int id = 2; id < 16; ++id) ids.push_back(id);
        write_ids(path, ids);
        const auto loaded = xe2::load_dflash_vocab_map(path.string(), 32);
        const auto st = xe2::make_dflash_compact_state(loaded, 0, 0, 32);
        check("little-endian bytes 01 00 00 00 are id 1, not a swapped word",
              loaded.size() == 16 && loaded[0] == 1 && loaded[1] == 0 && xe2::dflash_remap_row(st, 0) == 1);

        std::string swapped(16 * 4, '\0');
        for (int i = 0; i < 15; ++i) swapped[static_cast<size_t>(i) * 4] = static_cast<char>(i);
        swapped[15 * 4 + 3] = 1; // big-endian 1, little-endian 16777216
        write_bytes(root / "swapped.i32", swapped);
        check("a big-endian word is rejected as out of range",
              throws_with("16777216", [&] { xe2::load_dflash_vocab_map((root / "swapped.i32").string(), 32); }));

        write_bytes(root / "trunc.i32", std::string(16 * 4 + 2, '\0'));
        check("a truncated int32 tail is rejected",
              throws_with("bytes", [&] { xe2::load_dflash_vocab_map((root / "trunc.i32").string(), 64); }));
        write_bytes(root / "empty.i32", "");
        check("an empty map is rejected",
              throws_with("bytes", [&] { xe2::load_dflash_vocab_map((root / "empty.i32").string(), 32); }));

        write_ids(root / "oor.i32", [&] {
            auto v = range_ids(0, 16);
            v[15] = 32;
            return v;
        }());
        check("an id equal to V is rejected",
              throws_with("outside", [&] { xe2::load_dflash_vocab_map((root / "oor.i32").string(), 32); }));

        auto neg = range_ids(0, 16);
        neg[3] = -5;
        write_ids(root / "neg.i32", neg);
        check("a negative id is rejected",
              throws_with("outside", [&] { xe2::load_dflash_vocab_map((root / "neg.i32").string(), 32); }));

        auto again = range_ids(0, 16);
        again.push_back(7);
        write_ids(root / "dup.i32", again);
        check("a duplicate id in the file is rejected",
              throws_with("repeats", [&] { xe2::load_dflash_vocab_map((root / "dup.i32").string(), 64); }));

        write_ids(root / "long.i32", range_ids(0, 17));
        check("more ids than the vocabulary is rejected",
              throws_with("bytes", [&] { xe2::load_dflash_vocab_map((root / "long.i32").string(), 16); }));
        check("a missing map path is rejected",
              throws_with("cannot open", [&] { xe2::load_dflash_vocab_map((root / "missing.i32").string(), 32); }));
    }
    {
        const fs::path draft = root / "draft";
        const fs::path model = root / "model";
        fs::create_directories(draft);
        fs::create_directories(model);
        const auto ids = range_ids(0, 16);
        write_ids(draft / xe2::kDflashVocabMapFile, ids);
        check("an explicit path is not rewritten",
              xe2::resolve_dflash_vocab_map("/tmp/explicit.i32", draft.string(), model.string(), true) == "/tmp/explicit.i32");
        check("auto uses the drafter sidecar",
              xe2::resolve_dflash_vocab_map("auto", draft.string(), model.string(), false) ==
                  (draft / xe2::kDflashVocabMapFile).string());
        check("an omitted flag uses the same sidecar",
              xe2::resolve_dflash_vocab_map("", draft.string(), model.string(), true) ==
                  (draft / xe2::kDflashVocabMapFile).string());
        check("XE_DFLASH_COMPACT_V=0 does not pick up a sidecar",
              xe2::resolve_dflash_vocab_map("", draft.string(), model.string(), false).empty());
        fs::remove(draft / xe2::kDflashVocabMapFile);
        write_ids(model / xe2::kDflashVocabMapFile, ids);
        check("auto falls through to the model sidecar",
              xe2::resolve_dflash_vocab_map("auto", draft.string(), model.string(), true) ==
                  (model / xe2::kDflashVocabMapFile).string());
        write_ids(draft / xe2::kDflashVocabMapFile, ids);
        check("identical sidecars resolve to the drafter copy",
              xe2::resolve_dflash_vocab_map("auto", draft.string(), model.string(), true) ==
                  (draft / xe2::kDflashVocabMapFile).string());
        auto other = range_ids(16, 16);
        write_ids(model / xe2::kDflashVocabMapFile, other);
        check("different sidecars are rejected",
              throws_with("differ", [&] {
                  xe2::resolve_dflash_vocab_map("auto", draft.string(), model.string(), true);
              }));
        fs::remove(draft / xe2::kDflashVocabMapFile);
        fs::remove(model / xe2::kDflashVocabMapFile);
        check("auto with no sidecar is rejected",
              throws_with("auto found no", [&] {
                  xe2::resolve_dflash_vocab_map("auto", draft.string(), model.string(), true);
              }));
        check("an omitted flag with no sidecar stays empty",
              xe2::resolve_dflash_vocab_map("", draft.string(), model.string(), true).empty());
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    if (g_failed) {
        std::fprintf(stderr, "%d dflash vocab-map checks failed\n", g_failed);
        return 1;
    }
    std::printf("all dflash vocab-map cpu checks passed\n");
    return 0;
}
