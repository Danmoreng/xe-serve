// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure-CPU tests for Muse Glimmer Tier-3 NVMe prefix cache persistence (XEB1 family 4):
//   - Round-trip serialization/deserialization of multi-rank COW global blocks, ring tails, and vision image tags
//   - Fail-closed integrity rejection on block checksum corruption, ring checksum corruption, and identity mismatch
//   - HostNvmeIdlePersister write-behind -> cold restart promotion into a fresh MuseRamPrefixCache
#include "host_prefix_nvme.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace xe2;

static std::shared_ptr<MuseSlotSnapshot> make_test_snapshot(const std::vector<int32_t>& tokens,
                                                            bool with_image = false) {
    auto snap = std::make_shared<MuseSlotSnapshot>();
    snap->tokens = tokens;
    snap->has_dflash = true;
    snap->swa_window = 2048;
    snap->df_window = 2048;
    if (with_image) {
        MuseImageTag tag;
        tag.prompt_pos = 4;
        tag.num_tokens = 3;
        for (size_t i = 0; i < tag.digest.size(); ++i) tag.digest[i] = static_cast<uint8_t>(0xA0u + i);
        snap->image_tags.push_back(tag);
    }
    snap->ranks.resize(2);
    for (int r = 0; r < 2; ++r) {
        auto& rk = snap->ranks[(size_t)r];
        rk.lb = 0;
        rk.le = 52;
        rk.tp_rank = r;
        rk.tp_size = 2;
        rk.has_dflash = true;

        auto blk = std::make_shared<MuseGlobalBlock>();
        blk->row0 = 0;
        blk->rows = (int)tokens.size();
        blk->data = Q4PageBytes(256);
        for (size_t i = 0; i < blk->data.size(); ++i) {
            blk->data.data()[i] = static_cast<uint8_t>((i * 7 + r * 31) & 0xFFu);
        }
        blk->checksum = muse_ram_checksum(blk->data.data(), blk->data.size());
        rk.blocks.push_back(std::move(blk));

        rk.rings.cur_pos = (int)tokens.size();
        rk.rings.swa_lo = 0;
        rk.rings.swa_valid = (int)tokens.size();
        rk.rings.df_lo = 0;
        rk.rings.df_valid = (int)tokens.size();
        rk.rings.data = Q4PageBytes(128);
        for (size_t i = 0; i < rk.rings.data.size(); ++i) {
            rk.rings.data.data()[i] = static_cast<uint8_t>((i * 13 + r * 17) & 0xFFu);
        }
        rk.rings.checksum = muse_ram_checksum(rk.rings.data.data(), rk.rings.data.size());
    }
    return snap;
}

static void test_serialize_roundtrip_and_corruption() {
    std::vector<int32_t> toks;
    for (int i = 0; i < 32; ++i) toks.push_back(1000 + i);
    auto orig = make_test_snapshot(toks, /*with_image=*/true);
    auto blob = serialize_muse_entry(*orig);
    assert(!blob.empty());

    auto back = deserialize_muse_entry(toks, blob);
    assert(back != nullptr);
    assert(back->tokens == orig->tokens);
    assert(back->has_dflash == orig->has_dflash);
    assert(back->swa_window == orig->swa_window);
    assert(back->df_window == orig->df_window);
    assert(back->image_tags == orig->image_tags);
    assert(back->ranks.size() == 2);
    for (size_t r = 0; r < 2; ++r) {
        assert(back->ranks[r].tp_rank == (int)r);
        assert(back->ranks[r].blocks.size() == 1);
        assert(back->ranks[r].blocks[0]->checksum == orig->ranks[r].blocks[0]->checksum);
        assert(back->ranks[r].blocks[0]->data.size() == orig->ranks[r].blocks[0]->data.size());
        assert(std::memcmp(back->ranks[r].blocks[0]->data.data(),
                           orig->ranks[r].blocks[0]->data.data(),
                           orig->ranks[r].blocks[0]->data.size()) == 0);
        assert(back->ranks[r].rings.checksum == orig->ranks[r].rings.checksum);
        assert(std::memcmp(back->ranks[r].rings.data.data(),
                           orig->ranks[r].rings.data.data(),
                           orig->ranks[r].rings.data.size()) == 0);
    }

    // Corrupt a byte inside rank 0 block payload -> must fail checksum closed!
    auto bad_blk = blob;
    bad_blk[bad_blk.size() / 2] ^= 0x55u;
    assert(deserialize_muse_entry(toks, bad_blk) == nullptr);

    // Corrupt a byte near the end (ring payload) -> must fail checksum closed!
    auto bad_ring = blob;
    bad_ring[bad_ring.size() - 4] ^= 0xAAu;
    assert(deserialize_muse_entry(toks, bad_ring) == nullptr);

    // Truncated payload -> fail closed!
    auto trunc = blob;
    trunc.resize(trunc.size() / 3);
    assert(deserialize_muse_entry(toks, trunc) == nullptr);
}

static void test_nvme_idle_persist_and_restart_promote() {
    const fs::path tmp = fs::temp_directory_path() / ("xe_muse_nvme_test_" + std::to_string((long)::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    const uint64_t id_hash = muse_nvme_identity_hash("/models/muse-exl3", 2u, 1u, 2, 65536, true);
    const uint64_t id_other = muse_nvme_identity_hash("/models/muse-exl3", 2u, 0u, 2, 65536, true);
    assert(id_hash != id_other);

    std::vector<int32_t> prefix;
    for (int i = 0; i < 64; ++i) prefix.push_back(500 + i);
    std::vector<int32_t> query = prefix;
    query.push_back(9999);
    query.push_back(9998);

    // Session 1: populate RAM cache and persist via HostNvmeIdlePersister.
    {
        MuseRamPrefixCache cache(16ULL << 20);
        auto snap = make_test_snapshot(prefix, /*with_image=*/true);
        assert(cache.insert(snap));
        assert(cache.num_entries() == 1);

        NvmeHostBlobConfig cfg;
        cfg.dir = tmp.string();
        cfg.max_bytes = 64ULL << 20;
        cfg.family = kXeb1FamilyMuse;
        cfg.identity_hash = id_hash;
        NvmeHostBlobStore store(cfg);

        NvmeIdlePersistOptions iopt;
        iopt.enabled = true;
        iopt.idle_ms = 100;
        HostNvmeIdlePersister persister(store, iopt, muse_collect_fn(cache));
        persister.persist_now_for_test(/*require_idle=*/false);
        const auto pst = persister.stats();
        assert(pst.idle_persisted == 1);
        assert(store.stats().entry_count == 1);
    }

    // Session 2 (cold restart): empty RAM cache promotes exact snapshot from NVMe on find_best!
    {
        MuseRamPrefixCache fresh_cache(16ULL << 20);
        NvmeHostBlobConfig cfg;
        cfg.dir = tmp.string();
        cfg.max_bytes = 64ULL << 20;
        cfg.family = kXeb1FamilyMuse;
        cfg.identity_hash = id_hash;
        auto store = std::make_shared<NvmeHostBlobStore>(cfg);
        assert(store->stats().entry_count == 1);

        fresh_cache.set_nvme_promote([&fresh_cache, store](const std::vector<int32_t>& p) {
            (void)muse_promote_from_nvme(fresh_cache, *store, p);
        });

        // Matching image tag restores full 64-token prefix.
        MuseImageTag good_tag;
        good_tag.prompt_pos = 4;
        good_tag.num_tokens = 3;
        for (size_t i = 0; i < good_tag.digest.size(); ++i) good_tag.digest[i] = static_cast<uint8_t>(0xA0u + i);
        auto [hit, hit_len] = fresh_cache.find_best(query, {good_tag}, /*require_dflash=*/true);
        assert(hit != nullptr);
        assert(hit_len == 64);
        assert(fresh_cache.num_entries() == 1);

        // Different image SHA-256 must NOT falsely match past prompt_pos=4!
        MuseImageTag diff_tag = good_tag;
        diff_tag.digest[0] ^= 0xFFu;
        auto [hit2, hit_len2] = fresh_cache.find_best(query, {diff_tag}, /*require_dflash=*/true);
        assert(hit_len2 <= 4);
        (void)hit2;
    }

    // Session 3 (wrong KV quant / identity mismatch): fails closed cleanly with 0 hits!
    {
        MuseRamPrefixCache other_cache(16ULL << 20);
        NvmeHostBlobConfig cfg;
        cfg.dir = tmp.string();
        cfg.max_bytes = 64ULL << 20;
        cfg.family = kXeb1FamilyMuse;
        cfg.identity_hash = id_other;
        auto store = std::make_shared<NvmeHostBlobStore>(cfg);
        other_cache.set_nvme_promote([&other_cache, store](const std::vector<int32_t>& p) {
            (void)muse_promote_from_nvme(other_cache, *store, p);
        });
        auto [hit, hit_len] = other_cache.find_best(query, {}, /*require_dflash=*/true);
        assert(hit == nullptr && hit_len == 0);
    }

    fs::remove_all(tmp, ec);
}

int main() {
    test_serialize_roundtrip_and_corruption();
    test_nvme_idle_persist_and_restart_promote();
    std::printf("[PASS] test_muse_nvme_prefix_cpu (2/2)\n");
    return 0;
}
