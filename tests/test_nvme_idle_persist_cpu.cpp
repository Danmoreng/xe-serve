// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit & stress test for idle Tier-3 NVMe prefix checkpointing
// (src/qwen4_nvme_idle_persist.hpp). No GPU, no Level Zero.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -pthread tests/test_nvme_idle_persist_cpu.cpp -o /tmp/test_nvme_idle_persist_cpu
//   /tmp/test_nvme_idle_persist_cpu
#include "../src/cli_config.hpp"
#include "../src/qwen4_nvme_idle_persist.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0, g_section = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            ++g_pass;                                                     \
        } else {                                                          \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define SECTION(name, fn)                                                  \
    do {                                                                   \
        const int p0 = g_pass, f0 = g_fail;                                \
        ++g_section;                                                       \
        fn();                                                              \
        std::printf("PASS %d: %s (%d checks%s)\n", g_section, name, g_pass - p0, \
                    g_fail == f0 ? "" : ", WITH FAILURES");                \
    } while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        static int seq = 0;
        const char* env = std::getenv("XE_NVME_BENCH_DIR");
        fs::path base = (env && env[0]) ? fs::path(env) : fs::temp_directory_path();
        path = base /
               ("xe_idle_nvme_test_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" + std::to_string(++seq));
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

static std::vector<uint8_t> pattern_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed ^ 0x9E3779B9u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return out;
}

static std::vector<int32_t> make_tokens(int base, int n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + i * 13 + (i % 7);
    return v;
}

static std::shared_ptr<Q4PrefixEntry> make_entry(const std::vector<int32_t>& tokens, uint32_t seed,
                                                 size_t kv_bytes = 64 * 1024) {
    auto e = std::make_shared<Q4PrefixEntry>();
    e->tokens = tokens;
    e->gdn_state_dtype = GdnStateDtype::F32;
    e->ranks.resize(1);
    auto& rk = e->ranks[0];
    rk.len = static_cast<int>(tokens.size());
    rk.gdn_state_dtype = GdnStateDtype::F32;
    rk.ple_conv_ring = pattern_bytes(256, seed + 1);
    rk.S_state = {pattern_bytes(1024, seed + 2)};
    rk.conv_ring = {pattern_bytes(512, seed + 3)};
    rk.k_cache.resize(1);
    rk.v_cache.resize(1);
    const auto kraw = pattern_bytes(kv_bytes, seed + 10);
    const auto vraw = pattern_bytes(kv_bytes, seed + 11);
    rk.k_cache[0].assign_flat(kraw.data(), kraw.size(), 4096);
    rk.v_cache[0].assign_flat(vraw.data(), vraw.size(), 4096);
    e->recompute_bytes();
    return e;
}

static bool entry_payload_equal(const Q4PrefixEntry& a, const Q4PrefixEntry& b) {
    if (a.tokens != b.tokens || a.ranks.size() != b.ranks.size()) return false;
    if (a.ranks.empty()) return true;
    const auto& ra = a.ranks[0];
    const auto& rb = b.ranks[0];
    if (ra.ple_conv_ring != rb.ple_conv_ring || ra.S_state != rb.S_state || ra.conv_ring != rb.conv_ring) return false;
    auto cow_eq = [](const Q4CowBuf& x, const Q4CowBuf& y) {
        if (x.total_bytes != y.total_bytes || x.block_bytes != y.block_bytes || x.blocks.size() != y.blocks.size())
            return false;
        for (size_t i = 0; i < x.blocks.size(); ++i) {
            if (!x.blocks[i] || !y.blocks[i] || x.blocks[i]->size() != y.blocks[i]->size()) return false;
            if (std::memcmp(x.blocks[i]->data(), y.blocks[i]->data(), x.blocks[i]->size()) != 0) return false;
        }
        return true;
    };
    return cow_eq(ra.k_cache[0], rb.k_cache[0]) && cow_eq(ra.v_cache[0], rb.v_cache[0]);
}

static bool wait_until(const std::function<bool()>& pred, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

static NvmePrefixConfig make_cfg(const TempDir& td, uint64_t max_bytes, const char* tag) {
    NvmePrefixConfig cfg;
    cfg.dir = td.str();
    cfg.max_bytes = max_bytes;
    cfg.kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
    cfg.model_identity_hash = compute_q4_model_identity_hash(
        "/models/qwen4-idle", 40, 2048, 2, 256, 248320, 1, 1, 1, tag);
    return cfg;
}

static void test_cli_and_env() {
    CHECK(cli_value("kv-cache-idle-persist-ms") == CliValue::Integer);
    CHECK(cli_value("no-kv-cache-idle-persist") == CliValue::Flag);

    const auto def = resolve_nvme_idle_persist_cli(true, false, false, "", nullptr);
    CHECK(def.enabled && def.idle_ms == kNvmeIdlePersistDefaultMs);

    const auto off_env = resolve_nvme_idle_persist_cli(true, false, false, "", "0");
    CHECK(!off_env.enabled && off_env.idle_ms == 0);

    const auto custom = resolve_nvme_idle_persist_cli(true, false, true, "1500", "9000");
    CHECK(custom.enabled && custom.idle_ms == 1500);

    const auto disabled = resolve_nvme_idle_persist_cli(true, true, false, "", "3000");
    CHECK(!disabled.enabled);

    const auto no_nvme = resolve_nvme_idle_persist_cli(false, false, false, "", nullptr);
    CHECK(!no_nvme.enabled);

    CHECK(throws_with([&] { (void)resolve_nvme_idle_persist_cli(false, true, false, "", nullptr); },
                      "require --prefix-cache-nvme-dir"));
    CHECK(throws_with([&] { (void)resolve_nvme_idle_persist_cli(true, true, true, "1000", nullptr); },
                      "cannot be combined"));
    CHECK(throws_with([&] { (void)parse_nvme_idle_persist_ms_str("nope", "XE_KV_NVME_IDLE_PERSIST_MS"); },
                      "Fail-closed"));
    CHECK(throws_with([&] { (void)parse_nvme_idle_persist_ms_str("600001", "--kv-cache-idle-persist-ms"); },
                      "Fail-closed"));
}

static void test_idle_checkpoint_keeps_ram_and_restarts() {
    TempDir td("keep_ram");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 64ULL << 20, "keep_ram");
    const auto tokens = make_tokens(1000, 256);
    auto orig = make_entry(tokens, 11);
    std::vector<int> followup(tokens.begin(), tokens.end());
    followup.push_back(4242);

    {
        auto store = std::make_shared<NvmePrefixStore>(cfg);
        Q4PrefixCache cache(true, 64, kHostRam);
        cache.attach_tier3(store);
        CHECK(cache.put(orig));
        CHECK(cache.size() == 1);
        CHECK(store->stats().tier3_spills == 0);

        NvmeIdlePersistOptions opt;
        opt.enabled = true;
        opt.idle_ms = 20;
        NvmeIdlePersister persister(cache, *store, opt);
        persister.persist_now_for_test(/*require_idle=*/false);

        CHECK(cache.size() == 1);
        CHECK(cache.contains(tokens, 256, false, false));
        CHECK(store->stats().entry_count == 1);
        CHECK(store->stats().tier3_spills == 1);
        CHECK(persister.stats().idle_persisted == 1);
        CHECK(persister.stats().idle_write_bytes > 0);
        auto ram_hit = cache.find_best(followup, false, false);
        CHECK(ram_hit != nullptr);
        CHECK(store->stats().tier3_hits == 0);
    }

    {
        NvmePrefixStore reopened(cfg);
        CHECK(reopened.stats().entry_count == 1);
        auto loaded = reopened.find_and_load(followup, false, false, 0, {}, GdnStateDtype::F32, 0);
        CHECK(loaded != nullptr);
        if (loaded) CHECK(entry_payload_equal(*orig, *loaded));
    }
}

static void test_dedup_idle_and_eviction() {
    TempDir td("dedup");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 64ULL << 20, "dedup");
    auto store = std::make_shared<NvmePrefixStore>(cfg);
    Q4PrefixCache cache(true, 1, kHostRam); // ~1 MiB: one snapshot fits
    cache.attach_tier3(store);

    auto a = make_entry(make_tokens(2000, 256), 21, 320 * 1024);
    auto b = make_entry(make_tokens(8000, 256), 22, 320 * 1024);
    CHECK(a->total_bytes <= cache.max_bytes());
    CHECK(a->total_bytes + b->total_bytes > cache.max_bytes());
    CHECK(cache.put(a));

    NvmeIdlePersistOptions opt;
    opt.enabled = true;
    opt.idle_ms = 20;
    NvmeIdlePersister persister(cache, *store, opt);
    persister.persist_now_for_test(false);
    persister.persist_now_for_test(false);
    persister.persist_now_for_test(false);
    CHECK(store->stats().tier3_spills == 1);
    CHECK(persister.stats().idle_persisted == 1);
    CHECK(persister.stats().idle_skipped_dedup >= 2);

    const uint64_t spills_before_evict = store->stats().tier3_spills;
    const uint64_t bytes_before_evict = store->stats().tier3_bytes_written;
    CHECK(cache.put(b)); // evicts A from RAM; A is already on disk
    cache.flush_tier3();
    CHECK(!cache.contains(a->tokens, 256, false, false));
    CHECK(store->stats().tier3_spills == spills_before_evict);
    CHECK(store->stats().tier3_bytes_written == bytes_before_evict);
}

static void test_budget_enforcement() {
    TempDir td("budget");
    constexpr size_t kHostRam = 64ULL << 30;
    auto probe = make_entry(make_tokens(3000, 128), 31, 48 * 1024);
    const uint64_t one = nvme_prefix_detail::estimate_entry_disk_bytes(*probe);
    auto cfg = make_cfg(td, one + kXep3Align, "budget");
    auto store = std::make_shared<NvmePrefixStore>(cfg);
    Q4PrefixCache cache(true, 64, kHostRam);
    cache.attach_tier3(store);

    CHECK(cache.put(make_entry(make_tokens(3000, 128), 31, 48 * 1024)));
    CHECK(cache.put(make_entry(make_tokens(4000, 128), 32, 48 * 1024)));
    CHECK(cache.put(make_entry(make_tokens(5000, 128), 33, 48 * 1024)));
    CHECK(cache.size() == 3);

    NvmeIdlePersistOptions opt;
    opt.enabled = true;
    NvmeIdlePersister persister(cache, *store, opt);
    persister.persist_now_for_test(false);
    const auto st = store->stats();
    CHECK(st.cur_disk_bytes <= cfg.max_bytes);
    CHECK(st.entry_count >= 1);
    CHECK(st.tier3_evictions >= 1);
    CHECK(cache.size() == 3);
}

static void test_preemption_and_idle_resume() {
    TempDir td("preempt");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 64ULL << 20, "preempt");
    auto store = std::make_shared<NvmePrefixStore>(cfg);
    Q4PrefixCache cache(true, 64, kHostRam);
    cache.attach_tier3(store);
    CHECK(cache.put(make_entry(make_tokens(6000, 192), 41)));

    NvmeIdlePersistOptions opt;
    opt.enabled = true;
    opt.idle_ms = 40;
    NvmeIdlePersister persister(cache, *store, opt);
    auto act = persister.activity();
    act->begin();
    persister.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(store->stats().tier3_spills == 0);
    CHECK(persister.stats().idle_persisted == 0);

    act->end();
    CHECK(wait_until([&] { return persister.stats().idle_persisted >= 1; }, 2000));
    CHECK(store->stats().tier3_spills >= 1);
    CHECK(cache.size() == 1);

    act->begin();
    CHECK(cache.put(make_entry(make_tokens(7000, 192), 42)));
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(store->stats().entry_count == 1);
    act->end();
    CHECK(wait_until([&] { return store->stats().entry_count >= 2; }, 2000));
    persister.stop();
}

static void test_idle_worker_does_not_spin() {
    TempDir td("nospin");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 64ULL << 20, "nospin");
    auto store = std::make_shared<NvmePrefixStore>(cfg);
    Q4PrefixCache cache(true, 64, kHostRam);
    cache.attach_tier3(store);
    CHECK(cache.put(make_entry(make_tokens(7500, 128), 45)));
    CHECK(cache.put(make_entry(make_tokens(7800, 128), 46)));

    NvmeIdlePersistOptions opt;
    opt.enabled = true;
    opt.idle_ms = 25;
    NvmeIdlePersister persister(cache, *store, opt);
    persister.start();
    CHECK(wait_until([&] { return persister.stats().idle_persisted == 2; }, 2000));
    // Give the worker one short beat to finish updating last_clean_keys_ and enter idle sleep.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const uint64_t passes_1 = persister.pass_count();
    const uint64_t dedup_1 = persister.stats().idle_skipped_dedup;
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    CHECK(persister.pass_count() == passes_1);
    CHECK(persister.stats().idle_skipped_dedup == dedup_1);

    // A new entry inserted while idle is still discovered by the bounded periodic recheck.
    CHECK(cache.put(make_entry(make_tokens(7950, 128), 47)));
    CHECK(wait_until([&] { return persister.stats().idle_persisted == 3; }, 2000));
    persister.stop();
}

static void test_crash_truncated_tmp_ignored() {
    TempDir td("crash");
    auto cfg = make_cfg(td, 64ULL << 20, "crash");
    const auto tokens = make_tokens(9000, 160);
    auto orig = make_entry(tokens, 51);
    std::string managed;
    std::string key;
    {
        NvmePrefixStore store(cfg);
        managed = store.config().dir;
        key = store.make_entry_key(*orig);
        CHECK(store.spill_sync(orig));
        CHECK(store.stats().entry_count == 1);
    }
    const std::string tmp = managed + "/.tmp." + key + ".1.1";
    {
        std::ofstream out(tmp, std::ios::binary);
        const std::string junk(100, 'x');
        out.write(junk.data(), static_cast<std::streamsize>(junk.size()));
    }
    CHECK(fs::exists(tmp));
    NvmePrefixStore reopened(cfg);
    CHECK(reopened.startup_tmp_cleaned() >= 1);
    CHECK(!fs::exists(tmp));
    CHECK(reopened.stats().entry_count == 1);
    std::vector<int> followup(tokens.begin(), tokens.end());
    followup.push_back(7);
    auto loaded = reopened.find_and_load(followup, false, false, 0, {}, GdnStateDtype::F32, 0);
    CHECK(loaded != nullptr);
    if (loaded) CHECK(entry_payload_equal(*orig, *loaded));
}

static void test_concurrency_and_shutdown() {
    TempDir td("race");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 8ULL << 20, "race");
    auto store = std::make_shared<NvmePrefixStore>(cfg);
    Q4PrefixCache cache(true, 2, kHostRam);
    cache.attach_tier3(store);

    NvmeIdlePersistOptions opt;
    opt.enabled = true;
    opt.idle_ms = 15;
    NvmeIdlePersister persister(cache, *store, opt);
    persister.start();

    std::atomic<bool> stop{false};
    std::thread producer([&] {
        for (int i = 0; i < 24 && !stop.load(); ++i) {
            cache.put(make_entry(make_tokens(10000 + i * 17, 96), 60u + static_cast<uint32_t>(i), 24 * 1024));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    std::thread reader([&] {
        for (int i = 0; i < 40 && !stop.load(); ++i) {
            auto tokens = make_tokens(10000, 96);
            std::vector<int> prompt(tokens.begin(), tokens.end());
            prompt.push_back(1);
            (void)cache.find_best(prompt, false, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
    });
    producer.join();
    reader.join();
    CHECK(wait_until([&] { return store->stats().entry_count >= 1; }, 3000));
    persister.stop();
    CHECK(store->stats().cur_disk_bytes <= cfg.max_bytes);
    CHECK(cache.size() >= 1);
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void test_qwen4_restart_bench() {
    const char* mb_env = std::getenv("XE_NVME_RESTART_BENCH_MB");
    const int total_mb = mb_env && mb_env[0] ? std::atoi(mb_env) : 64;
    const int convos = 8;
    const size_t kv_each = static_cast<size_t>(std::max(total_mb, 8)) * 1024ULL * 1024ULL /
                           static_cast<size_t>(convos) / 2;
    TempDir td("q4bench");
    constexpr size_t kHostRam = 64ULL << 30;
    auto cfg = make_cfg(td, 32ULL << 30, "q4bench");
    std::vector<std::shared_ptr<Q4PrefixEntry>> entries;
    entries.reserve(static_cast<size_t>(convos));
    uint64_t bytes = 0;
    for (int c = 0; c < convos; ++c) {
        auto e = make_entry(make_tokens(20000 + c * 97, 512 + c * 64), 70u + static_cast<uint32_t>(c), kv_each);
        bytes += e->total_bytes;
        entries.push_back(std::move(e));
    }

    double persist_s = 0;
    {
        auto store = std::make_shared<NvmePrefixStore>(cfg);
        Q4PrefixCache cache(true, 4096, kHostRam);
        cache.attach_tier3(store);
        for (auto& e : entries) CHECK(cache.put(e));
        NvmeIdlePersister persister(cache, *store, NvmeIdlePersistOptions{true, 10});
        persister.activity()->begin();
        persister.persist_now_for_test(true);
        CHECK(store->stats().tier3_spills == 0);
        persister.activity()->end();
        const double t0 = now_s();
        persister.persist_now_for_test(false);
        persist_s = now_s() - t0;
        CHECK(store->stats().entry_count == static_cast<uint64_t>(convos));
        const uint64_t spills = store->stats().tier3_spills;
        persister.persist_now_for_test(false);
        CHECK(store->stats().tier3_spills == spills);
        CHECK(cache.size() == static_cast<size_t>(convos));
    }

    const double t_scan0 = now_s();
    NvmePrefixStore reopened(cfg);
    const double scan_s = now_s() - t_scan0;
    CHECK(reopened.stats().entry_count == static_cast<uint64_t>(convos));

    const double t_r0 = now_s();
    int restored = 0;
    for (auto& e : entries) {
        std::vector<int> followup(e->tokens.begin(), e->tokens.end());
        followup.push_back(1);
        auto loaded = reopened.find_and_load(followup, false, false, 0, {}, GdnStateDtype::F32, 0);
        if (loaded && entry_payload_equal(*e, *loaded)) ++restored;
    }
    const double restore_s = now_s() - t_r0;
    CHECK(restored == convos);

    const double persist_gbs = persist_s > 0 ? (static_cast<double>(bytes) / persist_s) / (1024.0 * 1024.0 * 1024.0) : 0;
    const double restore_gbs = restore_s > 0 ? (static_cast<double>(bytes) / restore_s) / (1024.0 * 1024.0 * 1024.0) : 0;
    const double vs_reprocess = restore_s > 0 ? 17.0 / restore_s : 0;
    std::printf("[qwen4-nvme-restart-bench] convos=%d bytes=%.2f MiB persist=%.3fs (%.2f GB/s) "
                "scan=%.3f ms restore=%.3fs (%.2f GB/s) vs_17s=%.2fx\n",
                convos, static_cast<double>(bytes) / (1024.0 * 1024.0), persist_s, persist_gbs,
                scan_s * 1000.0, restore_s, restore_gbs, vs_reprocess);
#if defined(__SANITIZE_ADDRESS__)
    double scan_limit_s = 0.500;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    double scan_limit_s = 0.500;
#else
    double scan_limit_s = 0.050;
#endif
#else
    double scan_limit_s = 0.050;
#endif
    if (const char* ci = std::getenv("CI"); ci && ci[0] != '\0') scan_limit_s = 0.500;
    if (const char* gha = std::getenv("GITHUB_ACTIONS"); gha && gha[0] != '\0') scan_limit_s = 0.500;
    CHECK(scan_s < scan_limit_s);
    if (total_mb >= 2048) {
        CHECK(restore_s * 5.0 <= 17.0);
        CHECK(vs_reprocess >= 5.0);
        CHECK(scan_s < 0.005);
    }
}

int main() {
    SECTION("CLI & env rollback for idle persist", test_cli_and_env);
    SECTION("Idle checkpoint keeps RAM hot and survives restart", test_idle_checkpoint_keeps_ram_and_restarts);
    SECTION("Dedup across idle cycles and later RAM eviction", test_dedup_idle_and_eviction);
    SECTION("Idle persist reuses the NVMe byte cap", test_budget_enforcement);
    SECTION("Active request pauses idle writes; idle resumes after", test_preemption_and_idle_resume);
    SECTION("Idle worker sleeps without spinning once clean", test_idle_worker_does_not_spin);
    SECTION("Truncated temp file is cleaned without harming valid entries", test_crash_truncated_tmp_ignored);
    SECTION("Concurrent capture/lookup/shutdown stays consistent", test_concurrency_and_shutdown);
    SECTION("Qwen4 idle persist restart bench", test_qwen4_restart_bench);
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
