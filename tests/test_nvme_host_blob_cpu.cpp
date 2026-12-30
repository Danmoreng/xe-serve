// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for host-snapshot NVMe checkpointing (Gemma-4 / Llama / Inkling-2) and the
// restart bench. No GPU. Default working set is CI-sized; set XE_NVME_RESTART_BENCH_MB
// (e.g. 2048) and XE_NVME_BENCH_DIR to a real NVMe path for the fleet receipt.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -pthread tests/test_nvme_host_blob_cpu.cpp -o /tmp/t
#include "../src/host_prefix_nvme.hpp"
#include "../src/qwen4_nvme_idle_persist.hpp"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) ++g_pass;                                               \
        else {                                                            \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

static double nvme_scan_budget_s() {
#if defined(__SANITIZE_ADDRESS__)
    double limit_s = 0.500;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    double limit_s = 0.500;
#else
    double limit_s = 0.050;
#endif
#else
    double limit_s = 0.050;
#endif
    const char* ci = std::getenv("CI");
    const char* gha = std::getenv("GITHUB_ACTIONS");
    if ((ci && ci[0] != '\0') || (gha && gha[0] != '\0')) limit_s = 0.500;
    return limit_s;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const char* env = std::getenv("XE_NVME_BENCH_DIR");
        fs::path base = (env && env[0]) ? fs::path(env) : fs::temp_directory_path();
        path = base / ("xe_host_nvme_" + std::string(tag) + "_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

static Gemma4T2Identity make_g4_id() {
    Gemma4T2Identity id;
    id.kv_dtype = 0;
    id.max_batch = 8;
    id.model_fingerprint = 0x1111;
    Gemma4T2OwnerLayout o;
    o.layer = 0;
    o.cap = 4096;
    o.row_bytes = {16, 16, 0, 0};
    id.owners.push_back(o);
    return id;
}

static std::shared_ptr<Gemma4T2Entry> make_g4_entry(const Gemma4T2Identity& id, int ntok, uint8_t seed) {
    auto e = std::make_shared<Gemma4T2Entry>();
    e->id = id;
    e->tokens.resize(static_cast<size_t>(ntok));
    for (int i = 0; i < ntok; ++i) e->tokens[static_cast<size_t>(i)] = 100 + i;
    e->owners.resize(1);
    e->owners[0].lo = 0;
    auto blk = std::make_shared<Gemma4T2Block>();
    blk->row0 = 0;
    blk->rows = ntok;
    blk->bytes.resize(static_cast<size_t>(ntok) * id.owners[0].position_bytes());
    for (size_t i = 0; i < blk->bytes.size(); ++i) blk->bytes[i] = static_cast<uint8_t>(seed + i);
    blk->checksum = gemma4_t2_checksum(blk->bytes.data(), blk->bytes.size());
    e->owners[0].blocks.push_back(blk);
    return e;
}

static void test_gemma4_roundtrip() {
    TempDir td("g4");
    auto id = make_g4_id();
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 64ULL << 20;
    cfg.family = kXeb1FamilyGemma4;
    cfg.identity_hash = gemma4_nvme_identity_hash(id);
    auto entry = make_g4_entry(id, 32, 7);
    std::vector<int32_t> tok(entry->tokens.begin(), entry->tokens.end());
    {
        NvmeHostBlobStore store(cfg);
        CHECK(store.persist(tok, serialize_gemma4_entry(*entry)));
        CHECK(store.stats().spills == 1);
        CHECK(store.persist(tok, serialize_gemma4_entry(*entry)));
        CHECK(store.stats().skipped_dedup >= 1);
        CHECK(store.stats().spills == 1);
    }
    NvmeHostBlobStore reopened(cfg);
    CHECK(reopened.stats().entry_count == 1);
    CHECK(reopened.stats().startup_scan_ns < static_cast<uint64_t>(nvme_scan_budget_s() * 1e9));
    Gemma4PrefixCache cache(id, 8ULL << 20, 1);
    std::vector<int> prompt = entry->tokens;
    prompt.push_back(9);
    CHECK(gemma4_promote_from_nvme(cache, reopened, prompt));
    auto hit = cache.find_best(prompt);
    CHECK(hit.first != nullptr);
    CHECK(hit.second == 32);
}

static void test_llama_roundtrip() {
    TempDir td("llama");
    LlamaT2Identity id;
    id.kv_int8 = 0;
    id.num_layers = 1;
    id.num_kv_heads = 1;
    id.head_dim = 4;
    id.max_seq = 4096;
    id.model_fingerprint = 0x2222;
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 64ULL << 20;
    cfg.family = kXeb1FamilyLlama;
    cfg.identity_hash = llama_nvme_identity_hash(id);
    auto e = std::make_shared<LlamaT2Entry>();
    e->id = id;
    e->tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto blk = std::make_shared<LlamaT2Block>();
    blk->row0 = 0;
    blk->rows = 8;
    blk->bytes.resize(8 * LlamaPrefixCache(id, 1 << 20).bytes_per_position());
    for (size_t i = 0; i < blk->bytes.size(); ++i) blk->bytes[i] = static_cast<uint8_t>(i * 3);
    blk->checksum = llama_t2_checksum(blk->bytes.data(), blk->bytes.size());
    e->blocks.push_back(blk);
    std::vector<int32_t> tok(e->tokens.begin(), e->tokens.end());
    {
        NvmeHostBlobStore store(cfg);
        CHECK(store.persist(tok, serialize_llama_entry(*e)));
    }
    NvmeHostBlobStore reopened(cfg);
    LlamaPrefixCache cache(id, 8ULL << 20, 1);
    std::vector<int> prompt = e->tokens;
    prompt.push_back(99);
    CHECK(llama_promote_from_nvme(cache, reopened, prompt));
    auto hit = cache.find_best(prompt);
    CHECK(hit.second == 8);
}

static void test_inkling2_roundtrip() {
    TempDir td("ink");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 16ULL << 20;
    cfg.family = kXeb1FamilyInkling2;
    cfg.identity_hash = 0x3333;
    Ink2SlotPrefix snap;
    snap.n_tokens = 4;
    snap.visits.resize(1);
    snap.visits[0].is_local = false;
    snap.visits[0].rows = 4;
    snap.visits[0].k = {1, 2, 3, 4};
    snap.visits[0].v = {5, 6, 7, 8};
    snap.rings.resize(1);
    snap.rings[0].k_ring = {9};
    std::vector<int32_t> tok{11, 12, 13, 14};
    {
        NvmeHostBlobStore store(cfg);
        CHECK(store.persist(tok, serialize_inkling2_snap(snap)));
    }
    NvmeHostBlobStore reopened(cfg);
    auto blob = reopened.find_best(std::vector<int32_t>{11, 12, 13, 14, 15});
    CHECK(blob != nullptr);
    Ink2SlotPrefix out;
    CHECK(blob && deserialize_inkling2_snap(blob->payload, out));
    CHECK(out.n_tokens == 4);
    CHECK(out.visits.size() == 1 && out.visits[0].k == snap.visits[0].k);
}

static void test_quota_keeps_longer_prefix() {
    TempDir td("quota");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.family = kXeb1FamilyLlama;
    cfg.identity_hash = 0x4444;
    std::vector<int32_t> long_tok(64, 1);
    std::vector<uint8_t> long_pay(64 * 1024, 7);
    std::vector<int32_t> short_tok(8, 2);
    std::vector<uint8_t> short_pay(64 * 1024, 8);
    {
        NvmeHostBlobStore probe(cfg);
        CHECK(probe.persist(long_tok, long_pay));
        cfg.max_bytes = probe.stats().cur_disk_bytes + 4096;
    }
    TempDir td2("quota2");
    cfg.dir = td2.str();
    NvmeHostBlobStore store(cfg);
    CHECK(store.persist(long_tok, long_pay));
    const bool short_ok = store.persist(short_tok, short_pay);
    CHECK(!short_ok);
    CHECK(store.has_persisted_key(store.make_key(long_tok)));
    CHECK(!store.has_persisted_key(store.make_key(short_tok)));
}

static void test_persist_stream_lazy_dedup_and_quota() {
    TempDir td("lazy_stream");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.family = kXeb1FamilyLlama;
    cfg.identity_hash = 0x4545;
    std::vector<int32_t> long_tok(64, 1);
    std::vector<uint8_t> long_pay(64 * 1024, 7);
    std::vector<int32_t> short_tok(8, 2);
    {
        NvmeHostBlobStore probe(cfg);
        CHECK(probe.persist(long_tok, long_pay));
        cfg.max_bytes = probe.stats().cur_disk_bytes + 4096;
    }
    TempDir td2("lazy_stream2");
    cfg.dir = td2.str();
    NvmeHostBlobStore store(cfg);

    int write_calls = 0;
    auto make_writer = [&](uint8_t fill) {
        return [&, fill](uint8_t* dst, size_t cap) {
            ++write_calls;
            std::memset(dst, fill, cap);
            return true;
        };
    };

    // First persist invokes writer once.
    CHECK(store.persist_stream(long_tok, long_pay.size(), make_writer(7)));
    CHECK(write_calls == 1);
    const uint64_t disk_after_long = store.stats().cur_disk_bytes;

    // Duplicate key skips before invoking writer.
    CHECK(store.persist_stream(long_tok, long_pay.size(), make_writer(9)));
    CHECK(write_calls == 1);
    CHECK(store.stats().skipped_dedup >= 1);

    // Quota-rejected shorter entry must NOT invoke writer.
    CHECK(!store.persist_stream(short_tok, long_pay.size(), make_writer(8)));
    CHECK(write_calls == 1);

    // Oversized entry (> max_bytes) must NOT invoke writer.
    CHECK(!store.persist_stream(short_tok, cfg.max_bytes + 8192, make_writer(8)));
    CHECK(write_calls == 1);

    // Simulated writer failure on a longer candidate must release reservation and clean tmp.
    std::vector<int32_t> longer_tok(128, 3);
    int fail_calls = 0;
    CHECK(!store.persist_stream(longer_tok, 8192, [&](uint8_t*, size_t) {
        ++fail_calls;
        return false;
    }));
    CHECK(fail_calls == 1);
    CHECK(store.stats().cur_disk_bytes <= disk_after_long);
    CHECK(!store.has_persisted_key(store.make_key(longer_tok)));
}

static void test_ancestor_prune_and_short_root_preserved() {
    TempDir td("anc_prune");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 64ULL << 20;
    cfg.family = kXeb1FamilyMuse;
    cfg.identity_hash = 0x4646;
    NvmeHostBlobStore store(cfg);

    auto make_seq = [](size_t n, int tail_base = 0) {
        std::vector<int32_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = 1000 + static_cast<int32_t>(i);
        if (tail_base != 0 && n > 0) t.back() = tail_base;
        return t;
    };

    const auto root_short = make_seq(32);      // shared short system prompt (< 110 / 2)
    const auto turn1 = make_seq(100);          // linear turn 1
    const auto turn1_bp = make_seq(98);        // 2-token boundary sibling of turn 1
    const auto turn2 = make_seq(110);          // linear turn 2 extending turn 1
    auto branch_b = make_seq(105);
    branch_b[95] = 99999;                      // divergent branch at pos 95 (not a prefix of turn2)
    std::vector<uint8_t> pay(16 * 1024, 5);

    CHECK(store.persist(root_short, pay));
    CHECK(store.persist(turn1_bp, pay));
    CHECK(store.persist(turn1, pay));
    // turn1 (100) supersedes turn1_bp (98) since 98*2 >= 100; root_short (32) stays (32*2 < 100).
    CHECK(!store.has_persisted_key(store.make_key(turn1_bp)));
    CHECK(store.has_persisted_key(store.make_key(turn1)));
    CHECK(store.has_persisted_key(store.make_key(root_short)));
    CHECK(store.stats().pruned_ancestors == 1);

    CHECK(store.persist(branch_b, pay));
    CHECK(store.persist(turn2, pay));
    // turn2 (110) prunes turn1 (100), but preserves root_short (32) and divergent branch_b (105).
    CHECK(!store.has_persisted_key(store.make_key(turn1)));
    CHECK(store.has_persisted_key(store.make_key(turn2)));
    CHECK(store.has_persisted_key(store.make_key(root_short)));
    CHECK(store.has_persisted_key(store.make_key(branch_b)));
    CHECK(store.stats().entry_count == 3);
    CHECK(store.stats().pruned_ancestors == 2);
}

static void test_sigkill_tmp_ignored() {
    TempDir td("kill");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 32ULL << 20;
    cfg.family = kXeb1FamilyLlama;
    cfg.identity_hash = 0x5555;
    std::vector<int32_t> tok(16, 3);
    std::vector<uint8_t> pay(256 * 1024, 4);
    pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        NvmeHostBlobStore store(cfg);
        store.persist(tok, pay);
        for (;;) pause();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ::kill(pid, SIGKILL);
    int status = 0;
    ::waitpid(pid, &status, 0);
    // Leave a truncated temp as a crash mid-write would.
    const std::string managed = cfg.dir + "/xe-serve-xeb1-v1";
    const std::string tmp = managed + "/.tmp.crash.1.1";
    {
        FILE* f = std::fopen(tmp.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            std::fwrite("xx", 1, 2, f);
            std::fclose(f);
        }
    }
    NvmeHostBlobStore reopened(cfg);
    CHECK(reopened.startup_tmp_cleaned() >= 1);
    CHECK(!fs::exists(tmp));
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void test_restart_bench() {
    const char* mb_env = std::getenv("XE_NVME_RESTART_BENCH_MB");
    const int total_mb = mb_env && mb_env[0] ? std::atoi(mb_env) : 64;
    const int convos = 8;
    const size_t per = static_cast<size_t>(std::max(total_mb, 8)) * 1024ULL * 1024ULL / static_cast<size_t>(convos);
    TempDir td("bench");
    NvmeHostBlobConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = 32ULL << 30;
    cfg.family = kXeb1FamilyLlama;
    cfg.identity_hash = 0x6666;

    struct Item {
        std::vector<int32_t> tok;
        std::vector<uint8_t> pay;
    };
    std::vector<Item> items(static_cast<size_t>(convos));
    for (int c = 0; c < convos; ++c) {
        items[static_cast<size_t>(c)].tok.resize(256 + c * 32);
        for (size_t i = 0; i < items[static_cast<size_t>(c)].tok.size(); ++i)
            items[static_cast<size_t>(c)].tok[i] = 1000 * (c + 1) + static_cast<int>(i);
        items[static_cast<size_t>(c)].pay.assign(per, static_cast<uint8_t>(c + 1));
    }

    double persist_s = 0;
    {
        NvmeHostBlobStore store(cfg);
        auto activity = std::make_shared<NvmeIdleActivity>();
        HostNvmeIdlePersister persister(
            store, NvmeIdlePersistOptions{true, 10},
            [&] {
                std::vector<HostNvmePersistItem> out;
                out.reserve(items.size());
                for (auto& it : items) {
                    HostNvmePersistItem item;
                    item.tokens = it.tok;
                    item.payload_bytes = it.pay.size();
                    const auto* pay_ptr = &it.pay;
                    item.write_payload = [pay_ptr](uint8_t* dst, size_t cap) {
                        if (cap != pay_ptr->size()) return false;
                        if (!pay_ptr->empty()) std::memcpy(dst, pay_ptr->data(), cap);
                        return true;
                    };
                    out.push_back(std::move(item));
                }
                return out;
            },
            activity);
        activity->begin();
        persister.persist_now_for_test(true);
        CHECK(store.stats().spills == 0);
        activity->end();
        const double t0 = now_s();
        persister.persist_now_for_test(false);
        persist_s = now_s() - t0;
        CHECK(store.stats().spills == static_cast<uint64_t>(convos));
        const uint64_t spills = store.stats().spills;
        persister.persist_now_for_test(false);
        CHECK(store.stats().spills == spills);
        CHECK(persister.stats().idle_skipped_dedup >= static_cast<uint64_t>(convos));
    }

    const double t_scan0 = now_s();
    NvmeHostBlobStore reopened(cfg);
    const double scan_s = now_s() - t_scan0;
    CHECK(reopened.stats().entry_count == static_cast<uint64_t>(convos));

    const double t_r0 = now_s();
    auto loaded = reopened.load_all_parallel();
    const double restore_s = now_s() - t_r0;
    CHECK(loaded.size() == static_cast<size_t>(convos));

    const double t_p0 = now_s();
    uint64_t mix = 0;
    for (auto& it : items) {
        for (size_t i = 0; i < it.pay.size(); i += 64) mix += it.pay[i];
        for (int32_t t : it.tok) mix += static_cast<uint32_t>(t);
    }
    const double rebuild_s = now_s() - t_p0;
    (void)mix;

    const double bytes = static_cast<double>(per) * convos;
    const double restore_gbs = restore_s > 0 ? (bytes / restore_s) / (1024.0 * 1024.0 * 1024.0) : 0;
    const double persist_gbs = persist_s > 0 ? (bytes / persist_s) / (1024.0 * 1024.0 * 1024.0) : 0;
    // User-reported B65 cold restart reprocess is 17-55 s. 5x vs the 17 s floor is 3.4 s.
    const double vs_reprocess = restore_s > 0 ? 17.0 / restore_s : 0;
    std::printf("[nvme-restart-bench] convos=%d bytes=%.2f MiB persist=%.3fs (%.2f GB/s) "
                "scan=%.3f ms restore=%.3fs (%.2f GB/s) rebuild=%.3fs vs_17s=%.2fx live_busy_spills=0\n",
                convos, bytes / (1024.0 * 1024.0), persist_s, persist_gbs, scan_s * 1000.0, restore_s,
                restore_gbs, rebuild_s, vs_reprocess);
    CHECK(scan_s < nvme_scan_budget_s());
    if (total_mb >= 2048) {
        CHECK(restore_s * 5.0 <= 17.0);
        CHECK(vs_reprocess >= 5.0);
        CHECK(scan_s < 0.005);
    }
}

int main() {
    test_gemma4_roundtrip();
    test_llama_roundtrip();
    test_inkling2_roundtrip();
    test_quota_keeps_longer_prefix();
    test_persist_stream_lazy_dedup_and_quota();
    test_ancestor_prune_and_short_root_preserved();
    test_sigkill_tmp_ignored();
    test_restart_bench();
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
