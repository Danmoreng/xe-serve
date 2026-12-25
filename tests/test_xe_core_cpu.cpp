// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for the xe-core v2 foundation headers (src/xe_core/*.hpp). No GPU, no Level Zero.
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_xe_core_cpu.cpp -o /tmp/test_xe_core_cpu
// When Level-Zero headers are on the include path, the test also proves xe2::L0Runtime satisfies the
// CommandPipeline runtime concept and that the forward-declared handle types match ze_api.h.
#include "xe_core/command_pipeline.hpp"
#include "xe_core/coupled_gumbel.hpp"
#include "xe_core/draft_pipeline.hpp"
#include "xe_core/engram_bridge.hpp"
#include "xe_core/engine_concepts.hpp"
#include "xe_core/event_ring.hpp"
#include "xe_core/host_staging_ring.hpp"
#include "xe_core/linear_desc.hpp"
#include "xe_core/manifest_v2.hpp"
#include "xe_core/paged_kv_table.hpp"
#include "xe_core/step_graph_cache.hpp"
#include "xe_core/step_graph_key.hpp"
#include "xe_core/vmem_pool.hpp"

#if __has_include(<level_zero/ze_api.h>)
#include "l0_runtime.hpp"
#define XE_CORE_TEST_HAS_L0 1
#endif

#include <cstdio>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

using namespace xe2::core;

namespace {
int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what);
    }
}

// ---------------------------------------------------------------- zero virtual dispatch (compile time)
struct Key {
    int32_t m = 0, bucket = 0, slot = 0, variant = 0;
    bool operator==(const Key&) const = default;
};
struct PaddedKey {
    int32_t m = 0;
    int64_t bucket = 0;
    bool operator==(const PaddedKey&) const = default;
};
using Graph = uintptr_t;
using Cache4 = StepGraphCache<Key, XeGraphKeyHash<Key>, 4, Graph>;

struct FakeRuntime {
    struct Launch {
        XeKernelHandle k;
        uint32_t gx, gy, gz, lx, ly, lz;
        int a0;
        float a1;
    };
    std::vector<Launch> launches;
    uint64_t submit_seq_ = 0, synced_seq_ = 0;
    int records = 0, ends = 0, executes = 0, destroys = 0, syncs = 0, queue_syncs = 0;
    XeListHandle begin_record() { ++records; return reinterpret_cast<XeListHandle>(uintptr_t(0x1000 + records)); }
    void end_record(XeListHandle) { ++ends; }
    void submit_recorded(XeListHandle) { ++submit_seq_; }
    void execute_recorded(XeListHandle) { ++executes; }
    void destroy_recorded(XeListHandle) { ++destroys; }
    void sync() { ++syncs; }
    void sync_queue() { ++queue_syncs; synced_seq_ = submit_seq_; }
    void wait_submission(uint64_t seq) { if (seq > synced_seq_) sync_queue(); }
    void launch(XeKernelHandle k, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz,
                int a0, float a1) {
        launches.push_back({k, gx, gy, gz, lx, ly, lz, a0, a1});
    }
};

static_assert(XeGraphKeyContract<Key>);
static_assert(!XeGraphKeyContract<std::vector<int>>);
static_assert(!std::has_unique_object_representations_v<PaddedKey>, "padded keys must be rejected by XeGraphKeyHash");
static_assert(!std::is_polymorphic_v<Cache4>);
static_assert(!std::is_polymorphic_v<StepGraphCache<Key>>);
static_assert(!std::is_polymorphic_v<CommandPipeline<FakeRuntime>>);
static_assert(sizeof(CommandPipeline<FakeRuntime>) == sizeof(void*), "the view must hold exactly one pointer");
static_assert(std::is_trivially_copyable_v<CommandPipeline<FakeRuntime>>);
static_assert(!std::is_polymorphic_v<XePagePool>);
static_assert(!std::is_polymorphic_v<XePageTable>);
struct NoopKvBackend {
    void* alloc_block(size_t) { return nullptr; }
    void free_block(void*, size_t) noexcept {}
    void d2d(void*, const void*, size_t) {}
    void sync() {}
};
static_assert(PagedKvBackend<NoopKvBackend>);
static_assert(!std::is_polymorphic_v<PagedKvTable<NoopKvBackend>>);
static_assert(!std::is_polymorphic_v<XeBitManifest>);
static_assert(!std::is_polymorphic_v<DonorByteTrie>);
static_assert(!std::is_polymorphic_v<Utf8SuffixBridge>);
static_assert(std::is_trivially_copyable_v<EngramSuffixState>);
static_assert(std::is_trivially_copyable_v<XeDraftProposal>);
static_assert(std::is_trivially_copyable_v<XeDraftCapabilities>);
static_assert(std::is_trivially_copyable_v<XeVerifyOutcome>);
static_assert(std::is_polymorphic_v<IDraftPipeline>, "IDraftPipeline is the one allowed vtable");
static_assert(XeGraphKeyContract<XeStepGraphKey>);
static_assert(!std::is_polymorphic_v<GpuEventRing<2>>);
static_assert(!std::is_polymorphic_v<HostStagingRing<XeSamplerParamsDev, 2>>);
static_assert(XeRuntimeLike<FakeRuntime>);
static_assert(XeSeqRuntimeLike<FakeRuntime>);
#ifdef XE_CORE_TEST_HAS_L0
static_assert(XeRuntimeLike<xe2::L0Runtime>, "CommandPipeline must compile against the real runtime");
static_assert(XeCopyRuntimeLike<xe2::L0Runtime>, "L0Runtime must satisfy XeCopyRuntimeLike");
static_assert(XeEventHostRuntimeLike<xe2::L0Runtime>, "L0Runtime must satisfy XeEventHostRuntimeLike");
static_assert(XeEventGpuRuntimeLike<xe2::L0Runtime>, "L0Runtime must satisfy XeEventGpuRuntimeLike");
static_assert(XeSeqRuntimeLike<xe2::L0Runtime>, "L0Runtime must satisfy XeSeqRuntimeLike");
static_assert(std::is_same_v<XeGraphHandle, ze_command_list_handle_t>);
static_assert(std::is_same_v<XeListHandle, ze_command_list_handle_t>);
static_assert(std::is_same_v<XeKernelHandle, ze_kernel_handle_t>);
static_assert(std::is_same_v<XeEventHandle, ze_event_handle_t>);
#endif

// ---------------------------------------------------------------- StepGraphCache
void test_step_graph_cache() {
    Cache4 c;
    int recorded = 0;
    std::vector<Graph> released;
    auto rec = [&](const Key& k) { ++recorded; return Graph(0x100 + k.m); };
    auto rel = [&](Graph g) { released.push_back(g); };

    for (int m = 1; m <= 4; ++m) check(c.get_or_record(Key{m}, rec, rel).status == XeGraphCacheStatus::Recorded, "cache: miss records");
    check(c.size() == 4 && recorded == 4, "cache: 4 entries recorded");
    auto hit = c.get_or_record(Key{2}, rec, rel);
    check(hit.status == XeGraphCacheStatus::Hit && hit.graph == 0x102 && recorded == 4, "cache: hit returns graph without recording");
    check(c.get_or_record(Key{2, 1}, rec, rel).status == XeGraphCacheStatus::Recorded, "cache: one flipped key field is a different entry");
    check(released.size() == 1 && released[0] == 0x101, "cache: full + idle evicts LRU (m=1, never re-used)");

    // Submission tracking: every entry in flight => refuse, never evict a live graph.
    for (int m : {2, 3, 4}) check(c.note_submission(Key{m}, uint64_t(m)), "cache: note_submission");
    check(c.note_submission(Key{2, 1}, 5), "cache: note_submission newest");
    check(!c.note_submission(Key{3}, 4), "cache: submission sequence regression refused");
    check(!c.note_submission(Key{99}, 6), "cache: unknown key refused");
    const int before = recorded;
    auto full = c.get_or_record(Key{50}, rec, rel);
    check(full.status == XeGraphCacheStatus::Full && !full.ok() && recorded == before, "cache: all in flight => Full, nothing recorded");
    check(c.stats().refusals == 1, "cache: refusal counted");
    check(!c.clear(rel), "cache: clear refused while graphs are in flight");

    // Retire through 3: entries m=2 (seq 2) and m=3 (seq 3) become evictable; LRU of them is m=3.
    c.retire_through(3);
    c.get_or_record(Key{2}, rec, rel);  // touch m=2
    released.clear();
    check(c.get_or_record(Key{60}, rec, rel).status == XeGraphCacheStatus::Recorded, "cache: retired entry evictable");
    check(released.size() == 1 && released[0] == 0x103, "cache: evicts LRU among retired, skips in-flight m=4");

    auto failed = c.get_or_record(Key{70}, [](const Key&) { return Graph(0); }, rel);
    check(failed.status == XeGraphCacheStatus::RecordFailed && c.size() == 4, "cache: failed recording is not cached");

    c.retire_through(5);
    released.clear();
    check(c.clear(rel) && c.size() == 0 && released.size() == 4, "cache: clear releases every graph once drained");
    check(c.stats().evictions == 2, "cache: eviction count");
}

// ---------------------------------------------------------------- CommandPipeline
void test_command_pipeline() {
    FakeRuntime rt;
    CommandPipeline<FakeRuntime> p(rt);
    auto k = reinterpret_cast<XeKernelHandle>(uintptr_t(0xabc));
    p.launch(k, XeGrid{7, 3, 1}, XeLocal{128, 1, 1}, 42, 1.5f);
    check(rt.launches.size() == 1, "pipeline: launch forwarded once");
    const auto& L = rt.launches[0];
    check(L.k == k && L.gx == 7 && L.gy == 3 && L.gz == 1 && L.lx == 128 && L.ly == 1 && L.lz == 1,
          "pipeline: grid and local sizes land in the runtime's positional order");
    check(L.a0 == 42 && L.a1 == 1.5f, "pipeline: kernel args forwarded in order");

    Cache4 cache;
    auto cl = p.begin_record();
    p.end_record(cl);
    auto r = cache.get_or_record(Key{1}, [&](const Key&) { return reinterpret_cast<Graph>(cl); }, [](Graph) {});
    const XeSubmission s1 = p.submit(reinterpret_cast<XeListHandle>(r.graph));
    const XeSubmission s2 = p.submit(reinterpret_cast<XeListHandle>(r.graph));
    check(s1.seq == 1 && s2.seq == 2, "pipeline: submit returns the runtime's monotone sequence");
    check(cache.note_submission(Key{1}, s2.seq), "pipeline -> cache: submission noted");
    check(!cache.clear([](Graph) {}), "pipeline -> cache: in-flight graph cannot be cleared");
    p.wait(s1);
    check(p.retired_seq() == 2 && rt.queue_syncs == 1, "pipeline: wait drains the replay queue once");
    p.wait(s2);
    check(rt.queue_syncs == 1, "pipeline: wait on a covered submission is a no-op");
    cache.retire_through(p.retired_seq());
    check(cache.clear([&](Graph g) { p.destroy(reinterpret_cast<XeListHandle>(g)); }) && rt.destroys == 1,
          "pipeline -> cache: clear destroys the recorded list after retire");
    p.execute(cl);
    p.sync();
    p.sync_queue();
    check(rt.executes == 1 && rt.syncs == 1 && rt.queue_syncs == 2, "pipeline: execute/sync forwarded");

    // submit_batch fallback path on FakeRuntime (submits sequentially)
    XeListHandle batch_cls[2] = {cl, cl};
    const XeSubmission sb_fallback = p.submit_batch(batch_cls, 2);
    check(sb_fallback.seq == 4, "pipeline: submit_batch fallback increments seq per list");

    // submit_batch native path when runtime exposes submit_recorded_batch(cls, n)
    struct BatchFakeRuntime : FakeRuntime {
        uint32_t last_batch_n = 0;
        uint64_t submit_recorded_batch(const XeListHandle*, uint32_t count) {
            last_batch_n = count;
            return ++submit_seq_;
        }
    } brt;
    CommandPipeline<BatchFakeRuntime> bp(brt);
    const XeSubmission sb_native = bp.submit_batch(batch_cls, 2);
    check(sb_native.seq == 1 && brt.last_batch_n == 2, "pipeline: submit_batch forwards natively when available");
}

// ---------------------------------------------------------------- IDraftPipeline
struct CountingDrafter final : IDraftPipeline {
    mutable int calls = 0;
    int max_k = 7;
    int ingested = 0, rollbacks = 0;
    int tokens[16]{};
    XeDraftCapabilities capabilities() const override {
        ++calls;
        return {XeDraftTier::DFlash, max_k, true, true, true, false};
    }
    bool propose_async(const XeDraftRequest& req) override {
        ++calls;
        last_k = req.k_cap;
        return req.k_cap > 0;
    }
    XeDraftProposal finish_proposals() override {
        ++calls;
        XeDraftProposal p;
        p.k = last_k;
        p.d_tokens = tokens;
        return p;
    }
    void ingest_accepted(const XeVerifyOutcome& o) override { ++calls; ingested += o.accepted + 1; }
    void rollback(int) override { ++calls; ++rollbacks; }
    int last_k = 0;
};

void test_draft_pipeline() {
    check(xe_clamp_draft_k(15, 8, 1000) == 7, "draft: max_draft 15 on max_decode_batch 8 clamps to 7 (M=8)");
    check(xe_clamp_draft_k(15, 16, 1000) == 15, "draft: max_decode_batch 16 allows k=15 (M=16)");
    check(xe_clamp_draft_k(15, 16, 4) == 3, "draft: never verify past the remaining budget");
    check(xe_clamp_draft_k(7, 1, 100) == 0 && xe_clamp_draft_k(7, 8, 0) == 0, "draft: clamp never negative");
    for (int mdb = 1; mdb <= 32; ++mdb)
        for (int md = 0; md <= 31; ++md)
            check(1 + xe_clamp_draft_k(md, mdb, 1 << 20) <= mdb, "draft: verify M = 1 + k never exceeds max_decode_batch");

    CountingDrafter d;
    const XeDraftCapabilities caps = d.capabilities();  // bound once per session
    check(d.calls == 1 && caps.max_draft == 7, "draft: capabilities read once at bind");
    std::mt19937 rng(7);
    int worst = 0;
    for (int i = 0; i < 2000; ++i) {
        XeDraftRequest req;
        req.k_cap = xe_clamp_draft_k(caps.max_draft, 8, int(rng() % 12));
        const int accept = req.k_cap ? int(rng() % (req.k_cap + 1)) : 0;
        d.calls = 0;
        auto r = xe_draft_step(d, req, [&](const XeDraftProposal& p) {
            return XeVerifyOutcome{std::min(accept, p.k), 1, 0};
        });
        worst = std::max(worst, d.calls);
        check(r.proposed == (req.k_cap > 0), "draft: k_cap 0 skips the proposal calls");
    }
    check(worst <= 5, "draft: <= 5 virtual calls per speculative step");
    check(worst == 4, "draft: reject path uses exactly 4 calls (propose, finish, ingest, rollback)");

    d.calls = 0;
    d.rollbacks = 0;
    XeDraftRequest full{0, 0, 7, {}};
    xe_draft_step(d, full, [](const XeDraftProposal& p) { return XeVerifyOutcome{p.k, 1, 8}; });
    check(d.calls == 3 && d.rollbacks == 0, "draft: full accept => 3 calls, no rollback");

    XeDraftProposal p;
    check(xe_step_exact(caps, p, true), "draft: greedy + exact drafter => exact");
    check(!xe_step_exact(caps, p, false), "draft: sampling => not exact");
    p.exact = false;
    check(!xe_step_exact(caps, p, true), "draft: inexact proposal path => not exact");
}

// ---------------------------------------------------------------- VMEM page pool
void test_vmem_pool() {
    check(kXePageBytes == 65536, "vmem: DEC-029 64 KiB page");
    check(xe_pages_for_bytes(0) == 0 && xe_pages_for_bytes(1) == 1 && xe_pages_for_bytes(65536) == 1 &&
              xe_pages_for_bytes(65537) == 2 && xe_pages_for_bytes(kXeLegacyChunkBytes) == 32,
          "vmem: page rounding");

    XePagePool pool(4);
    XePageTable t;
    for (int i = 0; i < 4; ++i) check(t.grow(pool, XePageOwner::Kv), "vmem: grow within pool");
    check(!t.grow(pool, XePageOwner::Kv) && t.size() == 4, "vmem: exhaustion fails closed, table unchanged");
    check(pool.stats().refused == 1, "vmem: refusal counted");
    check(pool.acquire(XePageOwner::Free) == kXeNoPage, "vmem: Free is not an owner");

    check(pool.mark_mapped(t.at(0)), "vmem: first VA mapping accepted");
    check(!pool.mark_mapped(t.at(0)), "vmem: second VA mapping of one physical page refused (DEC-029)");

    XePageTable child = t.fork(pool);
    check(child.entries() == t.entries(), "vmem: fork shares page ids");
    check(pool.page(t.at(1)).refcount == 2 && pool.stats().shared == 4, "vmem: fork bumps refcounts, maps nothing");
    check(child.prepare_write(pool, 0, [](XePageId, XePageId) {}) == XeCowStatus::OutOfPages,
          "vmem: COW with an exhausted pool fails closed");
    check(child.at(0) == t.at(0), "vmem: failed COW leaves the entry untouched");

    XePagePool pool2(8);
    XePageTable a;
    for (int i = 0; i < 3; ++i) a.grow(pool2, XePageOwner::Kv);
    XePageTable b = a.fork(pool2);
    int copies = 0;
    XePageId src = kXeNoPage, dst = kXeNoPage;
    auto cp = [&](XePageId s, XePageId d) { ++copies; src = s; dst = d; };
    check(b.prepare_write(pool2, 1, cp) == XeCowStatus::Copied && copies == 1, "vmem: write to shared page copies");
    check(src == a.at(1) && dst == b.at(1) && a.at(1) != b.at(1), "vmem: copy goes old -> fresh, parent keeps old");
    check(pool2.page(a.at(1)).refcount == 1 && pool2.page(b.at(1)).refcount == 1, "vmem: both sides exclusive after COW");
    check(b.prepare_write(pool2, 1, cp) == XeCowStatus::Exclusive && copies == 1, "vmem: exclusive write copies nothing");
    check(b.prepare_write(pool2, 9, cp) == XeCowStatus::BadIndex, "vmem: out-of-range index refused");
    check(pool2.page(b.at(1)).owner == XePageOwner::Kv, "vmem: COW copy keeps the owner class");
    {
        // Regression: throwing copy callback must release the freshly acquired page (zero leak).
        const size_t free_before = pool2.free_count();
        const XePageId old0 = b.at(0);
        bool caught = false;
        try {
            (void)b.prepare_write(pool2, 0, [](XePageId, XePageId) { throw std::runtime_error("copy boom"); });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught && pool2.free_count() == free_before && b.at(0) == old0 && pool2.page(old0).refcount == 2,
              "vmem: throwing copy callback releases fresh page and preserves old mapping");
    }
    b.release_all(pool2);
    b.release_all(pool2);
    check(pool2.free_count() == 5, "vmem: release_all idempotent, shared pages survive in parent");
    check(!pool2.release(XePageId(7)), "vmem: releasing a free page is refused");

    // Property test: random grow/fork/write/release over several tables keeps the books balanced.
    std::mt19937 rng(42);
    for (int trial = 0; trial < 200; ++trial) {
        XePagePool P(64);
        std::vector<XePageTable> tables(1);
        for (int op = 0; op < 200; ++op) {
            const int which = int(rng() % tables.size());
            switch (rng() % 5) {
                case 0: tables[which].grow(P, XePageOwner::Kv); break;
                case 1: if (tables.size() < 8) tables.push_back(tables[which].fork(P)); break;
                case 2: if (tables[which].size()) tables[which].prepare_write(P, rng() % tables[which].size(), [](XePageId, XePageId) {}); break;
                case 3: tables[which].release_all(P); break;
                default: break;
            }
            size_t refs = 0;
            std::set<XePageId> distinct;
            for (const auto& tb : tables) {
                refs += tb.size();
                for (XePageId id : tb.entries()) distinct.insert(id);
            }
            size_t rc_sum = 0;
            for (XePageId id = 0; id < P.page_count(); ++id) rc_sum += P.page(id).refcount;
            if (rc_sum != refs || P.free_count() + distinct.size() != P.page_count()) {
                check(false, "vmem: property test refcount/free-list balance");
                return;
            }
        }
        for (auto& tb : tables) tb.release_all(P);
        if (P.free_count() != P.page_count()) {
            check(false, "vmem: property test leaks a page");
            return;
        }
    }
    check(true, "vmem: 200 x 200 random ops keep refcounts and free list balanced");
}

// ---------------------------------------------------------------- XeBit manifest v2
XeManifestCheck check_json(const std::string& s, XeBitManifest* out = nullptr) {
    return xebit_manifest_check(JsonParser::parse(s), out);
}

void test_manifest() {
    XeBitManifest m;
    m.quant_method = "hf_int4_g16";
    m.format_version = "xebit_qwen4/1";
    m.tier = "XeBit4.3";
    m.group_size = 16;
    m.had_block = 128;
    m.had_seed = 101;
    m.rotation = "Had128NoPerm";

    const std::string id = xebit_recipe_id(m);
    check(id.rfind("xebit4.3/", 0) == 0 && id.size() == 9 + 16, "manifest: recipe_id is <tier>/<16 hex>");
    check(xebit_recipe_id(m) == id, "manifest: recipe_id deterministic");

    XeBitManifest back;
    const auto rt = check_json(xebit_manifest_to_json(m), &back);
    check(rt.code == XeManifestCode::Ok, "manifest: writer output validates");
    check(back.manifest_schema == kXeBitManifestSchema && back.recipe_id == id && back.tier == m.tier &&
              back.group_size == 16 && back.had_block == 128 && back.had_seed == 101 && back.algorithm == "rtn",
          "manifest: round trip keeps every field");

    // Every physical field changes the id.
    auto differs = [&](auto mutate) { XeBitManifest x = m; mutate(x); return xebit_recipe_id(x) != id; };
    check(differs([](XeBitManifest& x) { x.group_size = 32; }), "manifest: group_size in recipe");
    check(differs([](XeBitManifest& x) { x.had_block = 64; }), "manifest: had_block in recipe");
    check(differs([](XeBitManifest& x) { x.had_seed = 7; }), "manifest: had_seed in recipe");
    check(differs([](XeBitManifest& x) { x.rotation = "None"; }), "manifest: rotation in recipe");
    check(differs([](XeBitManifest& x) { x.algorithm = "gptq_full_h_uncentered"; }), "manifest: algorithm in recipe");
    check(differs([](XeBitManifest& x) { x.format_version = "xebit_qwen4/2"; }), "manifest: format_version in recipe");
    check(differs([](XeBitManifest& x) { x.quant_method = "xebit"; }), "manifest: quant_method in recipe");
    check(differs([](XeBitManifest& x) { x.layout = "xe2_dpas_native_v1"; }), "manifest: layout in recipe");
    check(!differs([](XeBitManifest& x) { x.has_quality = true; x.nc2_rejected = true; }), "manifest: quality block not in recipe");

    // The v0.12.x writer's quantization_config (tools/quantize_qwen4_xebit.py) is a legacy, loadable artifact.
    const auto legacy = check_json(R"({"quant_method":"hf_int4_g16","format_version":"xebit_qwen4/1","tier":"XeBit4",)"
                                   R"("group_size":16,"had_block":128,"had_seed":101,"mtp_moe_bits":4})");
    check(legacy.code == XeManifestCode::LegacyNoSchema && legacy.loadable(), "manifest: v0.12.x artifact loads with warning");

    check(check_json(R"({"manifest_schema":2,"format_version":"x/1"})").code == XeManifestCode::UnsupportedSchema,
          "manifest: newer schema fails closed");
    check(check_json(R"({"manifest_schema":0,"format_version":"x/1"})").code == XeManifestCode::Malformed,
          "manifest: schema 0 malformed");
    const auto nofv = check_json(R"({"manifest_schema":1,"quant_method":"hf_int4_g16","tier":"XeBit4"})");
    check(nofv.code == XeManifestCode::MissingFormatVersion && !nofv.loadable() &&
              nofv.message.find("v0.12.x") != std::string::npos,
          "manifest: missing format_version fails closed with a migration message");
    check(check_json(R"({"format_version":"x/1","tier":"XeBit4","xebit_tier":"XeBit4.3"})").code == XeManifestCode::TierMismatch,
          "manifest: tier != xebit_tier fails closed");
    check(check_json(R"({"format_version":"x/1","tier":"XeBit4","xebit_tier":"XeBit4"})").code == XeManifestCode::LegacyNoSchema,
          "manifest: equal tier + xebit_tier accepted");
    check(check_json(R"({"format_version":"x/1","algorithm":"awq"})").code == XeManifestCode::UnknownAlgorithm,
          "manifest: unknown algorithm fails closed");
    check(check_json(R"({"format_version":"x/1","quality":{"nc2_rejected":false}})").code == XeManifestCode::Nc2NotRejected,
          "manifest: quality without NC2 rejection refused");
    check(check_json(R"({"format_version":"x/1","quality":{"nc2_rejected":true}})").loadable(),
          "manifest: quality with NC2 rejection accepted");
    check(check_json(R"({"format_version":"x/1","group_size":"16"})").code == XeManifestCode::Malformed,
          "manifest: wrong JSON type fails closed");
    check(check_json(R"([1,2])").code == XeManifestCode::Malformed, "manifest: non-object fails closed");

    std::string tampered = xebit_manifest_to_json(m);
    tampered.replace(tampered.find("\"group_size\":16"), 15, "\"group_size\":32");
    check(check_json(tampered).code == XeManifestCode::RecipeMismatch, "manifest: edited field no longer matches recipe_id");
}

// ---------------------------------------------------------------- GpuEventRing
struct FakeEventRuntime {
    std::vector<XeEventHandle> host_syncs, host_resets;
    std::vector<XeEventHandle> ccs_waits, ccs_signals, ccs_resets, bcs_waits, bcs_resets;
    void event_host_sync(XeEventHandle ev) { host_syncs.push_back(ev); }
    void event_host_reset(XeEventHandle ev) { host_resets.push_back(ev); }
    void ccs_wait(XeEventHandle ev) { ccs_waits.push_back(ev); }
    void ccs_signal_event(XeEventHandle ev) { ccs_signals.push_back(ev); }
    void ccs_reset_event(XeEventHandle ev) { ccs_resets.push_back(ev); }
    void bcs_wait(XeEventHandle ev) { bcs_waits.push_back(ev); }
    void bcs_reset_event(XeEventHandle ev) { bcs_resets.push_back(ev); }
};
static_assert(XeEventHostRuntimeLike<FakeEventRuntime>);
static_assert(XeEventGpuRuntimeLike<FakeEventRuntime>);

void test_event_ring() {
    auto e0 = reinterpret_cast<XeEventHandle>(uintptr_t(0x7001));
    auto e1 = reinterpret_cast<XeEventHandle>(uintptr_t(0x7002));
    FakeEventRuntime rt;

    // 1. Device-only self-resetting chain performs zero host syncs.
    GpuEventRing<2> dev_ring;
    check(!dev_ring.bound(), "event_ring: unbound initially");
    dev_ring.bind({e0, e1});
    check(dev_ring.bound() && dev_ring.event(0) == e0 && dev_ring.event(1) == e1, "event_ring: bind sets handles");
    const size_t s0 = dev_ring.advance_device_only();
    dev_ring.ccs_wait_and_reset(rt, s0);
    const size_t s1 = dev_ring.advance_device_only();
    dev_ring.bcs_wait_and_reset(rt, s1);
    check(s0 == 0 && s1 == 1 && dev_ring.current_slot() == 0 && dev_ring.prev_slot() == 1,
          "event_ring: device-only cursor wraps");
    check(rt.host_syncs.empty() && rt.host_resets.empty(), "event_ring: device-only chain does zero host waits");
    check(rt.ccs_waits.size() == 1 && rt.ccs_waits[0] == e0 && rt.ccs_resets.size() == 1 && rt.ccs_resets[0] == e0,
          "event_ring: ccs_wait_and_reset pairs wait + GPU reset");
    check(rt.bcs_waits.size() == 1 && rt.bcs_waits[0] == e1 && rt.bcs_resets.size() == 1 && rt.bcs_resets[0] == e1,
          "event_ring: bcs_wait_and_reset pairs wait + GPU reset");

    // 2. Host-visible depth-2 pipelined ring: first two acquisitions never block; 3rd waits slot 0 only.
    GpuEventRing<2> host_ring;
    host_ring.bind({e0, e1});
    const size_t a0 = host_ring.acquire_host_slot(rt);
    const uint64_t g1 = host_ring.mark_signaled(a0);
    const size_t a1 = host_ring.acquire_host_slot(rt);
    const uint64_t g2 = host_ring.mark_signaled(a1);
    check(a0 == 0 && a1 == 1 && g1 == 1 && g2 == 2 && rt.host_syncs.empty(),
          "event_ring: first Depth acquisitions do not block");
    const size_t a2 = host_ring.acquire_host_slot(rt);
    check(a2 == 0 && rt.host_syncs.size() == 1 && rt.host_syncs[0] == e0 && rt.host_resets[0] == e0 &&
              host_ring.retired_gen() == 1,
          "event_ring: reusing in-flight slot 0 syncs + resets only slot 0");
    const uint64_t g3 = host_ring.mark_signaled(a2);
    check(g3 == 3, "event_ring: monotone generation");
    host_ring.drain_host_all(rt);
    check(rt.host_syncs.size() == 3 && rt.host_syncs[1] == e1 && rt.host_syncs[2] == e0 &&
              host_ring.retired_gen() == 3,
          "event_ring: drain_host_all retires remaining slots in chronological order");
    host_ring.drain_host_all(rt);
    check(rt.host_syncs.size() == 3, "event_ring: second drain is a no-op");
}

// ---------------------------------------------------------------- HostStagingRing
void test_host_staging_ring() {
    std::array<XeSamplerParamsDev, 2> host_buf{};
    std::array<XeSamplerParamsDev, 2> dev_buf{};
    HostStagingRing<XeSamplerParamsDev, 2> ring;
    check(!ring.bound(), "staging_ring: unbound initially");
    ring.bind(host_buf.data(), dev_buf.data());
    check(ring.bound() && ring.host_ptr(0) == &host_buf[0] && ring.dev_ptr(1) == &dev_buf[1] &&
              HostStagingRing<XeSamplerParamsDev, 2>::byte_offset(1) == sizeof(XeSamplerParamsDev),
          "staging_ring: slot pointers and offsets match");

    FakeRuntime rt;
    const size_t s0 = ring.acquire(rt);
    ring.host(s0).step_pos = 10;
    ring.mark_submitted(s0, ++rt.submit_seq_);
    const size_t s1 = ring.acquire(rt);
    ring.host(s1).step_pos = 11;
    ring.mark_submitted(s1, ++rt.submit_seq_);
    check(rt.queue_syncs == 0 && ring.wait_needed(0, rt.synced_seq_) && ring.wait_needed(1, rt.synced_seq_),
          "staging_ring: depth-2 allows two in-flight slots with zero waits");

    // Acquiring slot 0 while seq 1 is still in flight triggers exactly one wait_submission(1).
    const size_t s2 = ring.acquire(rt);
    check(s2 == 0 && rt.queue_syncs == 1 && rt.synced_seq_ == 2,
          "staging_ring: reusing in-flight slot triggers wait_submission");
    ring.mark_submitted(s2, ++rt.submit_seq_);
    // Slot 1 (seq 2) is already covered by synced_seq_ == 2, so acquiring slot 1 does NOT wait.
    const size_t s3 = ring.acquire(rt);
    check(s3 == 1 && rt.queue_syncs == 1, "staging_ring: already-retired slot incurs zero wait");
}

// ---------------------------------------------------------------- XeStepGraphKey + CommandPipeline extensions
struct AbortableRuntime : FakeRuntime {
    int aborts = 0;
    bool has_copy_engine() const noexcept { return true; }
    bool has_dual_copy_engine() const noexcept { return true; }
    void sync_bcs() {}
    void abort_record(XeListHandle) noexcept { ++aborts; }
};
static_assert(XeCopyRuntimeLike<AbortableRuntime>);

void test_step_graph_key_and_pipeline() {
    using KeyCache = StepGraphCache<XeStepGraphKey, XeStepGraphKeyHash, 4, Graph>;
    KeyCache cache;
    XeStepGraphKey k1{};
    k1.kv_epoch = 42;
    k1.rows = 1;
    k1.decode_len_bucket = 1024;
    k1.sample_mode = static_cast<uint8_t>(XeSampleMode::TopKTopP);
    k1.staging_slot = 0;

    XeStepGraphKey k2 = k1;
    k2.staging_slot = 1;
    check(k1 != k2 && k1.hash() != k2.hash(), "step_graph_key: staging_slot distinguishes entries");

    AbortableRuntime rt;
    CommandPipeline<AbortableRuntime> p(rt);
    auto cl = p.begin_record();
    p.abort_record(cl);
    check(rt.aborts == 1 && rt.destroys == 0, "pipeline: abort_record forwards to runtime abort_record");

    auto cl_ok = p.begin_record();
    p.end_record(cl_ok);
    auto r = cache.get_or_record(k1, [&](const XeStepGraphKey&) { return reinterpret_cast<Graph>(cl_ok); }, [](Graph) {});
    check(r.status == XeGraphCacheStatus::Recorded, "step_graph_key: recorded in StepGraphCache");
    const XeSubmission sub = p.submit_and_note(reinterpret_cast<XeListHandle>(r.graph), cache, k1);
    check(sub.seq == 1 && !cache.clear([](Graph) {}), "pipeline: submit_and_note pins graph in cache while in flight");
    p.wait(sub);
    cache.retire_through(p.retired_seq());
    check(cache.clear([&](Graph g) { p.destroy(reinterpret_cast<XeListHandle>(g)); }) && rt.destroys == 1,
          "pipeline: retired graph releases cleanly");
}

// ---------------------------------------------------------------- Coupled Gumbel-Max
void test_coupled_gumbel() {
    // 1. Top 24-bit code k = (1 << 24) - 1 must NEVER produce u == 1.0f or +inf Gumbel noise.
    const float u_max = gumbel_uniform_open01(UINT64_MAX);
    const float u_min = gumbel_uniform_open01(0ULL);
    check(u_max == kGumbelUniformMaxOpen1 && u_max < 1.0f && u_min > 0.0f && u_min < 1e-6f,
          "gumbel: open (0, 1) clamp prevents u == 0 and u == 1");
    const float g_max = -std::log(-std::log(u_max));
    const float g_min = -std::log(-std::log(u_min));
    check(std::isfinite(g_max) && std::isfinite(g_min) && g_max > 15.0f && g_min < -2.0f,
          "gumbel: extremal codes produce finite Gumbel noise");

    // 2. Deterministic repeatability and position/key independence.
    const std::array<float, 6> logits{-INFINITY, -1.5f, 0.25f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 1.9f};
    const auto p1 = coupled_gumbel_argmax(logits.data(), 6, 1.0f / 0.8f, 0x123456789abcdef0ULL, 17);
    const auto p2 = coupled_gumbel_argmax(logits.data(), 6, 1.0f / 0.8f, 0x123456789abcdef0ULL, 17);
    check(p1.token_id == p2.token_id && p1.score == p2.score && p1.token_id != 0 && p1.token_id != 4,
          "gumbel: deterministic argmax skips -inf and NaN");

    int distinct_picks = 0;
    std::set<int> seen;
    for (uint64_t pos = 0; pos < 64; ++pos) {
        const auto pk = coupled_gumbel_argmax(logits.data(), 6, 1.0f, 0xfeedfaceULL, pos);
        if (pk.token_id >= 1 && pk.token_id != 4) seen.insert(pk.token_id);
        const float u = sample_step_uniform01(0xfeedfaceULL, pos);
        if (!(u > 0.0f && u < 1.0f)) check(false, "gumbel: sample_step_uniform01 in (0, 1)");
    }
    distinct_picks = static_cast<int>(seen.size());
    check(distinct_picks >= 2, "gumbel: draws vary across positions");
}
}  // namespace

int main() {
    test_step_graph_cache();
    test_command_pipeline();
    test_draft_pipeline();
    test_vmem_pool();
    test_manifest();
    test_event_ring();
    test_host_staging_ring();
    test_step_graph_key_and_pipeline();
    test_coupled_gumbel();
    std::printf("test_xe_core_cpu: %d passed, %d failed%s\n", g_pass, g_fail,
#ifdef XE_CORE_TEST_HAS_L0
                " (L0Runtime concept checked)"
#else
                " (Level-Zero headers absent: L0Runtime concept not checked)"
#endif
    );
    return g_fail == 0 ? 0 : 1;
}
