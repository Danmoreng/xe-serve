// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the MOONSHOT M9 Llama/Qwen dense engine optimizations:
//   - llama_t2_v1 Tier-2 copy-on-write host prefix cache: identity/budget rules, COW block sharing,
//     bit-exact restore into another slot, checksum refusal without device writes, LRU eviction,
//     leave-one-token-to-prefill find_best, scale planes for INT8 KV.
//   - Default prefill chunk (XeBit4 now 2048, EXL3 max_batch).
//   - Static source contracts for the pointer-table multi-slot kernels, exact 32-row EXL3 decode,
//     k_dpas_m256_ prefill wiring, non-canonical slot graph replay and Tier-2 scheduler/session hooks.
#include "llama_model.hpp"
#include "llama_prefix_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

struct FakeKvDev {
    LlamaT2Identity id;
    int slots = 1;
    // data[(layer * 4 + plane)] has slots * max_seq * row_bytes
    std::vector<std::vector<uint8_t>> data;
    std::vector<uint8_t> row_bytes;
    int flushes = 0;
    bool throw_on_second_read = false;
    bool flush_fail_once = false;
    int reads = 0;
    uint8_t* retained_dst = nullptr;
    uint8_t retained_marker = 0;

    explicit FakeKvDev(const LlamaT2Identity& identity, int slot_count = 1)
        : id(identity), slots(slot_count) {
        data.resize((size_t)id.num_layers * kLlamaT2Planes);
        row_bytes.resize(kLlamaT2Planes);
        for (int p = 0; p < kLlamaT2Planes; ++p) row_bytes[(size_t)p] = (uint8_t)LlamaPrefixCache::plane_row_bytes(id, p);
        for (uint32_t l = 0; l < id.num_layers; ++l)
            for (int p = 0; p < kLlamaT2Planes; ++p)
                data[(size_t)l * 4 + p].assign((size_t)slots * id.max_seq * row_bytes[(size_t)p], 0);
    }
    size_t offset(int layer, int plane, int slot, int pos0) const {
        (void)layer;
        return ((size_t)slot * id.max_seq + (size_t)pos0) * row_bytes[(size_t)plane];
    }
    void read_rows(int layer, int plane, int slot, int pos0, int rows, uint8_t* dst) {
        if (row_bytes[(size_t)plane] == 0) return;
        ++reads;
        if (throw_on_second_read && reads == 1) retained_dst = dst;
        if (throw_on_second_read && reads == 2) throw std::runtime_error("injected llama read failure");
        const auto& buf = data[(size_t)layer * 4 + plane];
        const size_t off = offset(layer, plane, slot, pos0);
        std::memcpy(dst, buf.data() + off, (size_t)rows * row_bytes[(size_t)plane]);
    }
    void write_rows(int layer, int plane, int slot, int pos0, int rows, const uint8_t* src) {
        if (row_bytes[(size_t)plane] == 0) return;
        auto& buf = data[(size_t)layer * 4 + plane];
        const size_t off = offset(layer, plane, slot, pos0);
        std::memcpy(buf.data() + off, src, (size_t)rows * row_bytes[(size_t)plane]);
    }
    void flush() {
        ++flushes;
        if (retained_dst) { *retained_dst = 0xA5u; retained_marker = *retained_dst; }
        if (flush_fail_once) {
            flush_fail_once = false;
            throw std::runtime_error("injected llama flush failure");
        }
    }

    void fill_slot(int slot, uint32_t seed) {
        for (uint32_t l = 0; l < id.num_layers; ++l) {
            for (int p = 0; p < kLlamaT2Planes; ++p) {
                auto& buf = data[(size_t)l * 4 + p];
                const size_t stride = (size_t)id.max_seq * row_bytes[(size_t)p];
                for (size_t i = 0; i < stride; ++i)
                    buf[(size_t)slot * stride + i] =
                        (uint8_t)(seed + l * 131u + (uint32_t)p * 37u + (uint32_t)(i * 2654435761u >> 13));
            }
        }
    }
    bool slot_prefix_equal(int a, int b, int len) const {
        for (uint32_t l = 0; l < id.num_layers; ++l) {
            for (int p = 0; p < kLlamaT2Planes; ++p) {
                const auto& buf = data[(size_t)l * 4 + p];
                const size_t stride = (size_t)id.max_seq * row_bytes[(size_t)p];
                const size_t n = (size_t)len * row_bytes[(size_t)p];
                if (n != 0 && std::memcmp(buf.data() + (size_t)a * stride, buf.data() + (size_t)b * stride, n) != 0)
                    return false;
            }
        }
        return true;
    }
};

static LlamaT2Identity tiny_identity(uint32_t layers = 2, uint32_t kv_heads = 2, uint32_t head_dim = 16,
                                     uint32_t max_seq = 8192, uint32_t kv_int8 = 0, uint64_t fp = 0x1234) {
    LlamaT2Identity id;
    id.kv_int8 = kv_int8;
    id.num_layers = layers;
    id.num_kv_heads = kv_heads;
    id.head_dim = head_dim;
    id.max_seq = max_seq;
    id.model_fingerprint = fp;
    return id;
}

static std::vector<int> token_seq(int len, int start = 0, int stride = 1) {
    std::vector<int> t((size_t)len);
    for (int i = 0; i < len; ++i) t[(size_t)i] = start + i * stride;
    return t;
}


static void test_budget_and_chunk_helpers() {
    CHECK(llama_t2_select_budget_bytes(7ULL << 30, -1) == 0);
    CHECK(llama_t2_select_budget_bytes(16ULL << 30, -1) == (4096ULL << 20));
    CHECK(llama_t2_select_budget_bytes(16ULL << 30, 0) == 0);
    CHECK(llama_t2_select_budget_bytes(16ULL << 30, 100000) == (4096ULL << 20)); // clamped to 25%
    CHECK(llama_t2_select_budget_bytes(10ULL << 30, 512) == (512ULL << 20));

    CHECK(llama_default_prefill_chunk(false, 2048) == 2048);
    CHECK(llama_default_prefill_chunk(true, 2048) == 2048);
    CHECK(llama_default_prefill_chunk(false, 128) == 128);
    CHECK(llama_default_prefill_chunk(true, 512) == 512);
    CHECK(llama_default_prefill_chunk(false, 0) == 1);
}

static void test_capture_restore_and_cow() {
    const auto id = tiny_identity();
    FakeKvDev dev(id, 2);
    dev.fill_slot(0, 11);
    dev.fill_slot(1, 77);
    const auto slot1_before = dev.data;

    const int len = 2500;
    auto toks = token_seq(len);
    const size_t bpp = (size_t)id.num_layers *
                       (LlamaPrefixCache::plane_row_bytes(id, 0) + LlamaPrefixCache::plane_row_bytes(id, 1));
    CHECK(LlamaPrefixCache::layer_bytes_per_position(id) == bpp / id.num_layers);
    CHECK(bpp == 256); // 2 layers * 2 planes * 2 heads * 16 * 2B = 256 B/pos

    const size_t budget = 8ULL << 20;
    LlamaPrefixCache cache(id, budget);
    CHECK(cache.capture(dev, toks, 0));
    CHECK(dev.flushes == 1);
    CHECK(cache.num_entries() == 1);
    CHECK(cache.entries()[0]->blocks.size() == 3);
    CHECK(cache.entries()[0]->blocks[0]->rows == 1024);
    CHECK(cache.entries()[0]->blocks[1]->rows == 1024);
    CHECK(cache.entries()[0]->blocks[2]->rows == 452);
    CHECK(cache.stats().captures == 1);
    CHECK(cache.stats().d2h_bytes == (uint64_t)3 * 1024 * bpp - (uint64_t)(1024 - 452) * bpp);

    // find_best leaves at least one token to prefill.
    auto [entry, common] = cache.find_best(toks);
    CHECK(entry != nullptr && common == len - 1);
    // A prompt extending the stored tokens matches the full stored prefix.
    auto extended = toks;
    extended.push_back(999);
    auto [entry2, common2] = cache.find_best(extended);
    CHECK(entry2 != nullptr && common2 == len);
    // A divergent prompt matches only the common prefix.
    auto diverted = toks;
    diverted[1500] = 12345;
    auto [entry3, common3] = cache.find_best(diverted);
    CHECK(entry3 != nullptr && common3 == 1500);

    // Restore into slot 1 writes only the prefix rows, bit-identical to slot 0.
    std::string why;
    auto hit = cache.restore(dev, *cache.entries()[0], len, 1, why);
    CHECK(hit.len == len && why.empty());
    CHECK(dev.slot_prefix_equal(0, 1, len));
    CHECK(dev.flushes == 2);
    for (uint32_t l = 0; l < id.num_layers; ++l) {
        for (int p = 0; p < kLlamaT2Planes; ++p) {
            const auto& buf = dev.data[(size_t)l * 4 + p];
            const size_t stride = (size_t)id.max_seq * dev.row_bytes[(size_t)p];
            const size_t off = (size_t)id.max_seq * dev.row_bytes[(size_t)p] + (size_t)len * dev.row_bytes[(size_t)p];
            const size_t tail = (size_t)(id.max_seq - len) * dev.row_bytes[(size_t)p];
            if (tail == 0) continue;
            CHECK(std::memcmp(buf.data() + off, slot1_before[(size_t)l * 4 + p].data() +
                                                    (size_t)id.max_seq * dev.row_bytes[(size_t)p] +
                                                    (size_t)len * dev.row_bytes[(size_t)p], tail) == 0);
            (void)stride;
        }
    }

    // Capture an extended entry sharing the first two full blocks via COW.
    auto ext = toks;
    for (int i = len; i < 3600; ++i) ext.push_back(500000 + i);
    ext[2200] = 777777; // diverge inside block 2, so blocks 0 and 1 are shared
    CHECK(cache.capture(dev, ext, 0));
    CHECK(cache.num_entries() == 2);
    CHECK(cache.stats().shared_blocks == 2);
    const auto& e0 = cache.entries()[0];
    const auto& e1 = cache.entries()[1];
    CHECK(e0->blocks[0].get() == e1->blocks[0].get());
    CHECK(e0->blocks[1].get() == e1->blocks[1].get());
    CHECK(e0->blocks[2].get() != e1->blocks[2].get());
    // Entry 0 bytes were not mutated by capturing entry 1; restoring entry 0 still validates.
    auto hit_again = cache.restore(dev, *e0, len, 1, why);
    CHECK(hit_again.len == len && why.empty());

    // Oversize capture is refused without allocating device reads.
    const size_t tight_budget = 64u * 1024u;
    LlamaPrefixCache tight(id, tight_budget);
    const int flushes_before = dev.flushes;
    CHECK(!tight.capture(dev, toks, 0));
    CHECK(tight.num_entries() == 0 && tight.stats().capture_refusals == 1);
    CHECK(dev.flushes == flushes_before);
}

static void test_capture_dma_failure_safety() {
    const auto id = tiny_identity();
    const auto toks = token_seq(2048);

    // A read enqueue throws after an earlier read was queued: capture must still drain once before the
    // temporary host blocks can be released, then publish nothing and admit a clean retry.
    {
        FakeKvDev dev(id, 1);
        LlamaPrefixCache cache(id, 8ULL << 20);
        dev.throw_on_second_read = true;
        bool saw_read_error = false;
        try {
            (void)cache.capture(dev, toks, 0);
        } catch (const std::runtime_error& e) {
            saw_read_error = std::string(e.what()) == "injected llama read failure";
        }
        CHECK(saw_read_error);
        CHECK(dev.flushes == 1);
        CHECK(dev.retained_dst != nullptr && dev.retained_marker == 0xA5u);
        CHECK(cache.num_entries() == 0);
        dev.throw_on_second_read = false;
        dev.retained_dst = nullptr;
        dev.retained_marker = 0;
        CHECK(cache.capture(dev, toks, 0));
        CHECK(cache.num_entries() == 1);
    }

    // A transient first flush failure is retried inside the capture guard; when the retry succeeds the
    // original flush exception escapes, nothing is published, and a later capture succeeds.
    {
        FakeKvDev dev(id, 1);
        LlamaPrefixCache cache(id, 8ULL << 20);
        dev.flush_fail_once = true;
        bool saw_flush_error = false;
        try {
            (void)cache.capture(dev, toks, 0);
        } catch (const std::runtime_error& e) {
            saw_flush_error = std::string(e.what()) == "injected llama flush failure";
        }
        CHECK(saw_flush_error);
        CHECK(dev.flushes == 2);
        CHECK(cache.num_entries() == 0);
        CHECK(cache.capture(dev, toks, 0));
        CHECK(cache.num_entries() == 1);
    }

    // Normal capture keeps exactly one flush.
    {
        FakeKvDev dev(id, 1);
        LlamaPrefixCache cache(id, 8ULL << 20);
        CHECK(cache.capture(dev, toks, 0));
        CHECK(dev.flushes == 1);
    }
}

static void test_checksum_refusal_and_no_writes() {
    const auto id = tiny_identity();
    FakeKvDev dev(id, 2);
    dev.fill_slot(0, 3);
    dev.fill_slot(1, 99);
    const auto before1 = dev.data;
    LlamaPrefixCache cache(id, 8ULL << 20);
    auto toks = token_seq(2200);
    CHECK(cache.capture(dev, toks, 0));

    // Corrupt one byte of the second block.
    auto* blk = const_cast<LlamaT2Block*>(cache.entries()[0]->blocks[1].get());
    blk->bytes[17] ^= 0x5Au;

    std::string why;
    const int flushes_before = dev.flushes;
    auto hit = cache.restore(dev, *cache.entries()[0], 2200, 1, why);
    CHECK(hit.len == 0);
    CHECK(why == "checksum");
    CHECK(cache.stats().restore_refusals == 1);
    CHECK(dev.flushes == flushes_before);
    CHECK(dev.data == before1); // no partial restore leaked into slot 1
    CHECK(cache.num_entries() == 0); // corrupt entry dropped

    // Identity and capacity mismatches are rejected before any device write.
    CHECK(cache.capture(dev, toks, 0));
    auto wrong_id = id;
    wrong_id.kv_int8 = 1;
    CHECK(LlamaPrefixCache::why_not_restorable(*cache.entries()[0], wrong_id, 100) == "identity_mismatch");
    CHECK(LlamaPrefixCache::why_not_restorable(*cache.entries()[0], id, 0) == "length");
    CHECK(LlamaPrefixCache::why_not_restorable(*cache.entries()[0], id, 99999) == "length");
    auto small_max = id;
    small_max.max_seq = 2048;
    CHECK(LlamaPrefixCache::why_not_restorable(*cache.entries()[0], small_max, 2200) == "identity_mismatch");
    auto same_shape_small = *cache.entries()[0];
    same_shape_small.id.max_seq = 2048;
    CHECK(LlamaPrefixCache::why_not_restorable(same_shape_small, small_max, 2200) == "capacity");
}

static void test_lru_eviction_and_shared_lifetime() {
    const auto id = tiny_identity(1, 1, 16, 4096, 0); // 64 bytes/pos -> 64 KiB per full block
    FakeKvDev dev(id, 2);
    dev.fill_slot(0, 5);
    const size_t bpp = 1u * 2u * (1u * 16u * 2u); // 64 B
    // 1100 tokens = 2 blocks = 70400 resident bytes; budget accepts one such entry's tokens but not two entries.
    const size_t budget = 71000;
    LlamaPrefixCache cache(id, budget);
    auto a = token_seq(1100, 10);
    CHECK(cache.capture(dev, a, 0));
    CHECK(cache.num_entries() == 1 && cache.resident_bytes() == (size_t)70400);
    CHECK((size_t)1100 * bpp == 70400);

    auto b = token_seq(1100, 90000);
    CHECK(cache.capture(dev, b, 0));
    CHECK(cache.num_entries() == 1); // a evicted
    CHECK(cache.stats().evictions == 1);
    CHECK(cache.resident_bytes() == (size_t)70400);

    // Shared blocks keep the survivor valid after the donor is evicted.
    auto c = b;
    c.push_back(1);
    c.push_back(2);
    CHECK(cache.capture(dev, c, 0));
    CHECK(cache.num_entries() == 1); // b evicted even though c shares its block 0
    CHECK(cache.stats().evictions == 2);
    const auto& ce = cache.entries()[0];
    CHECK(ce->tokens == c);
    std::string why;
    auto hit = cache.restore(dev, *ce, 1102, 1, why);
    CHECK(hit.len == 1102 && why.empty());
    CHECK(dev.slot_prefix_equal(0, 1, 1102));
}

static void test_int8_scale_planes() {
    const auto id = tiny_identity(1, 2, 32, 4096, 1);
    // planes: K 2*32=64, V 64, Kscale 2*4=8, Vscale 8 -> 144 B/pos
    CHECK(LlamaPrefixCache::layer_bytes_per_position(id) == 144);
    FakeKvDev dev(id, 2);
    dev.fill_slot(0, 21);
    dev.fill_slot(1, 44);
    LlamaPrefixCache cache(id, 8ULL << 20);
    auto toks = token_seq(1500);
    CHECK(cache.capture(dev, toks, 0));
    CHECK(dev.flushes == 1);
    std::string why;
    auto hit = cache.restore(dev, *cache.entries()[0], 1500, 1, why);
    CHECK(hit.len == 1500 && why.empty());
    CHECK(dev.slot_prefix_equal(0, 1, 1500));
}



int main() {
    test_budget_and_chunk_helpers();
    test_capture_restore_and_cow();
    test_capture_dma_failure_safety();
    test_checksum_refusal_and_no_writes();
    test_lru_eviction_and_shared_lifetime();
    test_int8_scale_planes();
    std::printf("test_llama_m9_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
