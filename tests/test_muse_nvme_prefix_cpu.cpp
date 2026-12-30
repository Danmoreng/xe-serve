// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure-CPU tests for Muse Glimmer Tier-3 NVMe prefix cache persistence (XEB1 family 4):
//   - Round-trip serialization/deserialization of multi-rank COW global blocks, ring tails, and vision image tags
//   - Fail-closed integrity rejection on block checksum corruption, ring checksum corruption, and identity mismatch
//   - HostNvmeIdlePersister write-behind -> cold restart promotion into a fresh MuseRamPrefixCache
#include "host_prefix_nvme.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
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

static void test_large_block_count_exact_size_no_realloc() {
    std::vector<int32_t> toks(128);
    for (int i = 0; i < 128; ++i) toks[(size_t)i] = 2000 + i;
    auto snap = std::make_shared<MuseSlotSnapshot>();
    snap->tokens = toks;
    snap->has_dflash = true;
    snap->swa_window = 2048;
    snap->df_window = 2048;
    for (int t = 0; t < 8; ++t) {
        MuseImageTag tag;
        tag.prompt_pos = t * 10;
        tag.num_tokens = 4;
        for (size_t i = 0; i < tag.digest.size(); ++i) tag.digest[i] = static_cast<uint8_t>((t * 17 + i) & 0xFFu);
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
        // 64 blocks per rank (128 total) + 8 image tags pushes metadata well past 1024 bytes.
        for (int b = 0; b < 64; ++b) {
            auto blk = std::make_shared<MuseGlobalBlock>();
            blk->row0 = b * 2;
            blk->rows = 2;
            blk->data = Q4PageBytes(64);
            for (size_t i = 0; i < blk->data.size(); ++i) {
                blk->data.data()[i] = static_cast<uint8_t>((r * 53 + b * 11 + i) & 0xFFu);
            }
            blk->checksum = muse_ram_checksum(blk->data.data(), blk->data.size());
            rk.blocks.push_back(std::move(blk));
        }
        rk.rings.cur_pos = 128;
        rk.rings.swa_lo = 0;
        rk.rings.swa_valid = 128;
        rk.rings.df_lo = 0;
        rk.rings.df_valid = 128;
        rk.rings.data = Q4PageBytes(256);
        for (size_t i = 0; i < rk.rings.data.size(); ++i) {
            rk.rings.data.data()[i] = static_cast<uint8_t>((r * 29 + i * 3) & 0xFFu);
        }
        rk.rings.checksum = muse_ram_checksum(rk.rings.data.data(), rk.rings.data.size());
    }

    const size_t expected = muse_serialized_bytes(*snap);
    assert(expected > snap->unshared_bytes() + 1024);
    auto blob = serialize_muse_entry(*snap);
    assert(blob.size() == expected);
    assert(blob.capacity() == expected);

    auto back = deserialize_muse_entry(toks, blob);
    assert(back != nullptr);
    assert(back->image_tags == snap->image_tags);
    assert(back->ranks.size() == 2);
    for (size_t r = 0; r < 2; ++r) {
        assert(back->ranks[r].blocks.size() == 64);
        assert(back->ranks[r].blocks[63]->checksum == snap->ranks[r].blocks[63]->checksum);
        assert(back->ranks[r].rings.checksum == snap->ranks[r].rings.checksum);
    }
}

static uint64_t fake_low_mem_bytes() { return 256ULL << 20; }
static uint64_t fake_high_mem_bytes() { return 64ULL << 30; }

static void test_cow_lazy_persister_no_spin_and_mem_guard() {
    const fs::path tmp = fs::temp_directory_path() / ("xe_muse_nvme_nospin_" + std::to_string((long)::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    const uint64_t id_hash = muse_nvme_identity_hash("/models/muse-exl3", 2u, 1u, 2, 65536, true);
    MuseRamPrefixCache cache(64ULL << 20);

    // Build 6 overlapping COW-shared snapshots where prefixes share identical block pointers.
    std::vector<std::shared_ptr<MuseGlobalBlock>> shared_r0, shared_r1;
    for (int b = 0; b < 6; ++b) {
        auto make_blk = [&](int r) {
            auto blk = std::make_shared<MuseGlobalBlock>();
            blk->row0 = b * 10;
            blk->rows = 10;
            blk->data = Q4PageBytes(8192);
            std::memset(blk->data.data(), static_cast<int>(0x20 + r * 16 + b), blk->data.size());
            blk->checksum = muse_ram_checksum(blk->data.data(), blk->data.size());
            return blk;
        };
        shared_r0.push_back(make_blk(0));
        shared_r1.push_back(make_blk(1));
    }

    auto make_cow_snap = [&](int n_blocks) {
        auto s = std::make_shared<MuseSlotSnapshot>();
        s->tokens.resize((size_t)n_blocks * 10);
        for (size_t i = 0; i < s->tokens.size(); ++i) s->tokens[i] = 3000 + (int32_t)i;
        s->has_dflash = true;
        s->swa_window = 2048;
        s->df_window = 2048;
        s->ranks.resize(2);
        for (int r = 0; r < 2; ++r) {
            auto& rk = s->ranks[(size_t)r];
            rk.lb = 0;
            rk.le = 52;
            rk.tp_rank = r;
            rk.tp_size = 2;
            rk.has_dflash = true;
            for (int b = 0; b < n_blocks; ++b) {
                rk.blocks.push_back(r == 0 ? shared_r0[(size_t)b] : shared_r1[(size_t)b]);
            }
            rk.rings.cur_pos = n_blocks * 10;
            rk.rings.swa_valid = n_blocks * 10;
            rk.rings.df_valid = n_blocks * 10;
            rk.rings.data = Q4PageBytes(1024);
            std::memset(rk.rings.data.data(), 0x5A + r, rk.rings.data.size());
            rk.rings.checksum = muse_ram_checksum(rk.rings.data.data(), rk.rings.data.size());
        }
        return s;
    };

    std::shared_ptr<MuseSlotSnapshot> longest;
    for (int nb = 1; nb <= 6; ++nb) {
        auto s = make_cow_snap(nb);
        if (nb == 6) longest = s;
        assert(cache.insert(s));
    }
    assert(cache.num_entries() == 6);

    // Set NVMe cap to fit only the single longest snapshot (6 blocks * 2 ranks * 8 KiB + overhead).
    const uint64_t longest_disk = nvme_io::align_up(
        4096ULL + 8ULL + longest->tokens.size() * sizeof(int32_t) + muse_serialized_bytes(*longest));
    NvmeHostBlobConfig cfg;
    cfg.dir = tmp.string();
    cfg.max_bytes = longest_disk + 4096ULL;
    cfg.family = kXeb1FamilyMuse;
    cfg.identity_hash = id_hash;
    NvmeHostBlobStore store(cfg);

    std::atomic<int> write_calls{0};
    auto base_collect = muse_collect_fn(cache);
    auto counted_collect = [base_collect, &write_calls] {
        auto items = base_collect();
        for (auto& item : items) {
            auto inner = std::move(item.write_payload);
            item.write_payload = [inner = std::move(inner), &write_calls](uint8_t* dst, size_t cap) {
                write_calls.fetch_add(1, std::memory_order_relaxed);
                return inner(dst, cap);
            };
        }
        return items;
    };

    NvmeIdlePersistOptions iopt;
    iopt.enabled = true;
    iopt.idle_ms = 25;
    HostNvmeIdlePersister persister(store, iopt, counted_collect);

    // 1) Low memory headroom must skip BEFORE invoking write_payload.
    persister.set_memory_guard(1ULL << 30, &fake_low_mem_bytes);
    persister.persist_now_for_test(/*require_idle=*/false);
    assert(write_calls.load() == 0);
    assert(store.stats().spills == 0);

    // 2) Restore headroom, start background worker, verify single longest persists and worker sleeps (no spin).
    persister.set_memory_guard(1ULL << 30, &fake_high_mem_bytes);
    persister.start();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (store.stats().spills < 1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    assert(store.stats().spills == 1);
    assert(store.has_persisted_key(store.make_key(longest->tokens)));
    // Wait briefly for the pass to complete its loop across the 5 quota-rejected shorter items.
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    // Quota-rejected shorter entries must NOT have triggered write_payload!
    assert(write_calls.load() == 1);
    const uint64_t passes_after_idle = persister.pass_count();
    const uint64_t dedup_after_idle = persister.stats().idle_skipped_dedup;

    // Sleep 250ms while completely idle: pass_count, write_calls, and dedup must NOT spin up.
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    assert(persister.pass_count() == passes_after_idle);
    assert(write_calls.load() == 1);
    assert(persister.stats().idle_skipped_dedup == dedup_after_idle);

    // 3) Preemption during busy request + pickup of a new longer entry once idle resumes.
    auto act = persister.activity();
    act->begin();
    auto longer = make_cow_snap(6);
    longer->tokens.push_back(9001);
    longer->tokens.push_back(9002);
    assert(cache.insert(longer));
    const std::string longer_key = store.make_key(longer->tokens);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    assert(!store.has_persisted_key(longer_key));
    act->end();

    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!store.has_persisted_key(longer_key) && std::chrono::steady_clock::now() < deadline2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    assert(store.has_persisted_key(longer_key));
    assert(write_calls.load() == 2);
    persister.stop();

    fs::remove_all(tmp, ec);
}

static void test_in_pass_linear_ancestor_skip_and_branch_keep() {
    const fs::path tmp = fs::temp_directory_path() / ("xe_muse_nvme_anc_" + std::to_string((long)::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    const uint64_t id_hash = muse_nvme_identity_hash("/models/muse-exl3", 2u, 1u, 2, 65536, true);
    MuseRamPrefixCache cache(64ULL << 20);
    auto make_seq = [](int n, int diverge_at = -1, int diverge_val = 0) {
        std::vector<int32_t> t((size_t)n);
        for (int i = 0; i < n; ++i) t[(size_t)i] = 4000 + i;
        if (diverge_at >= 0 && diverge_at < n) t[(size_t)diverge_at] = diverge_val;
        return t;
    };

    // Short shared system prompt (20 tok) + linear chain (80, 98, 100, 120 tok) + divergent branch (110 tok).
    auto s_sys = make_test_snapshot(make_seq(20));
    auto s_80 = make_test_snapshot(make_seq(80));
    auto s_98 = make_test_snapshot(make_seq(98));
    auto s_100 = make_test_snapshot(make_seq(100));
    auto s_120 = make_test_snapshot(make_seq(120));
    auto s_branch = make_test_snapshot(make_seq(110, /*diverge_at=*/90, /*diverge_val=*/99999));
    assert(cache.insert(s_sys));
    assert(cache.insert(s_80));
    assert(cache.insert(s_98));
    assert(cache.insert(s_100));
    assert(cache.insert(s_120));
    assert(cache.insert(s_branch));

    NvmeHostBlobConfig cfg;
    cfg.dir = tmp.string();
    cfg.max_bytes = 64ULL << 20;
    cfg.family = kXeb1FamilyMuse;
    cfg.identity_hash = id_hash;
    NvmeHostBlobStore store(cfg);

    std::atomic<int> write_calls{0};
    auto base_collect = muse_collect_fn(cache);
    auto counted_collect = [base_collect, &write_calls] {
        auto items = base_collect();
        for (auto& item : items) {
            auto inner = std::move(item.write_payload);
            item.write_payload = [inner = std::move(inner), &write_calls](uint8_t* dst, size_t cap) {
                write_calls.fetch_add(1, std::memory_order_relaxed);
                return inner(dst, cap);
            };
        }
        return items;
    };

    HostNvmeIdlePersister persister(store, NvmeIdlePersistOptions{true, 50}, counted_collect);
    persister.persist_now_for_test(/*require_idle=*/false);

    // Must persist: s_120 (leaf A), s_branch (leaf B), s_sys (short shared base prompt < 110/2).
    // Must SKIP (never materialize): s_100, s_98, and shared pre-fork s_80 (len*2 >= 120) so
    // persisted leaves never ping-pong with on-disk prune_superseded_ancestors().
    assert(store.has_persisted_key(store.make_key(s_120->tokens)));
    assert(store.has_persisted_key(store.make_key(s_branch->tokens)));
    assert(store.has_persisted_key(store.make_key(s_sys->tokens)));
    assert(!store.has_persisted_key(store.make_key(s_100->tokens)));
    assert(!store.has_persisted_key(store.make_key(s_98->tokens)));
    assert(!store.has_persisted_key(store.make_key(s_80->tokens)));
    assert(write_calls.load() == 3);

    // Multi-pass stability: extending leaf A (s_120 -> s_124) must write ONLY s_124, prune s_120,
    // keep s_branch and s_sys, and perform ZERO ping-pong writes on a subsequent pass.
    auto s_124 = make_test_snapshot(make_seq(124));
    assert(cache.insert(s_124));
    persister.persist_now_for_test(/*require_idle=*/false);
    assert(write_calls.load() == 4);
    assert(store.has_persisted_key(store.make_key(s_124->tokens)));
    assert(!store.has_persisted_key(store.make_key(s_120->tokens)));
    assert(store.has_persisted_key(store.make_key(s_branch->tokens)));
    assert(store.has_persisted_key(store.make_key(s_sys->tokens)));
    assert(store.stats().entry_count == 3);

    // Third pass with unchanged two-branch cache must do 0 writes (no ping-pong).
    persister.persist_now_for_test(/*require_idle=*/false);
    assert(write_calls.load() == 4);
    assert(store.stats().entry_count == 3);

    fs::remove_all(tmp, ec);
}

int main() {
    test_serialize_roundtrip_and_corruption();
    test_nvme_idle_persist_and_restart_promote();
    test_large_block_count_exact_size_no_realloc();
    test_cow_lazy_persister_no_spin_and_mem_guard();
    test_in_pass_linear_ancestor_skip_and_branch_keep();
    std::printf("[PASS] test_muse_nvme_prefix_cpu (5/5)\n");
    return 0;
}
