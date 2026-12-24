// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_swa_dma.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// Copies are deferred until drain (sync), so ASan proves every destination buffer stays alive
// for the whole capture, including the exception path where the guard drains during unwinding.
struct FakeRuntime {
    struct PendingCopy {
        void* dst;
        const void* src;
        size_t bytes;
    };

    bool throw_on_v = false;
    int queued = 0;
    int syncs = 0;
    int drained_copies = 0;
    std::vector<PendingCopy> pending;

    void d2h(void* dst, const void* src, size_t bytes) {
        ++queued;
        if (throw_on_v && queued == 2) throw std::runtime_error("injected V queue failure");
        pending.push_back({dst, src, bytes});
    }
    void sync() {
        ++syncs;
        for (const auto& pc : pending) {
            std::memcpy(pc.dst, pc.src, pc.bytes);
            ++drained_copies;
        }
        pending.clear();
    }

    class DmaUnwindGuard {
    public:
        explicit DmaUnwindGuard(FakeRuntime& rt) noexcept : rt_(rt), uncaught_(std::uncaught_exceptions()) {}
        DmaUnwindGuard(const DmaUnwindGuard&) = delete;
        DmaUnwindGuard& operator=(const DmaUnwindGuard&) = delete;
        ~DmaUnwindGuard() {
            if (std::uncaught_exceptions() <= uncaught_) return;
            try {
                rt_.sync();
            } catch (...) {
            }
        }

    private:
        FakeRuntime& rt_;
        const int uncaught_;
    };
};

struct Layer {
    bool is_global = false;
    int ring_cap = 8;
    size_t kv_slot_elems = 0;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
};

struct Out {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
};

} // namespace

int main() {
    constexpr size_t row_bytes = 4;
    constexpr int ring_cap = 8;
    std::vector<uint16_t> k_ring(static_cast<size_t>(ring_cap) * 2);
    std::vector<uint16_t> v_ring(static_cast<size_t>(ring_cap) * 2);
    for (int row = 0; row < ring_cap; ++row) {
        k_ring[(size_t)row * 2] = static_cast<uint16_t>(100 + row);
        k_ring[(size_t)row * 2 + 1] = static_cast<uint16_t>(200 + row);
        v_ring[(size_t)row * 2] = static_cast<uint16_t>(300 + row);
        v_ring[(size_t)row * 2 + 1] = static_cast<uint16_t>(400 + row);
    }

    std::vector<Layer> layers(2);
    layers[0].k_cache = k_ring.data();
    layers[0].v_cache = v_ring.data();
    layers[0].kv_slot_elems = static_cast<size_t>(ring_cap) * 2;
    layers[1].is_global = true; // never captured

    // 1. V queueing throws after K is queued: the guard inside muse_capture_swa drains during
    //    unwinding, so the K copy still lands in the (still alive) destination.
    std::vector<Out> buffers;
    FakeRuntime rt;
    rt.throw_on_v = true;
    bool threw = false;
    const int syncs_before = rt.syncs;
    try {
        xe2::muse_capture_swa(rt, layers, buffers, 0, 6, 5, row_bytes);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    assert(rt.syncs == syncs_before + 1); // exactly the guard drain, no explicit sync reached
    assert(buffers.size() == 1);          // only the non-global layer
    assert(buffers[0].k.size() == 5 * row_bytes && buffers[0].v.size() == 5 * row_bytes);
    const auto* kk = reinterpret_cast<const uint16_t*>(buffers[0].k.data());
    assert(kk[0] == 106 && kk[1] == 206); // first ring row (slot 6) survived the fault

    // 2. Clean capture: every row lands in ring order, global layer skipped.
    rt.throw_on_v = false;
    rt.queued = 0;
    buffers.clear();
    xe2::muse_capture_swa(rt, layers, buffers, 0, 6, 5, row_bytes);
    assert(buffers.size() == 1);
    const auto* k = reinterpret_cast<const uint16_t*>(buffers[0].k.data());
    const auto* v = reinterpret_cast<const uint16_t*>(buffers[0].v.data());
    for (int i = 0; i < 5; ++i) {
        const int row = (6 + i) % ring_cap;
        assert(k[(size_t)i * 2] == 100 + row && k[(size_t)i * 2 + 1] == 200 + row);
        assert(v[(size_t)i * 2] == 300 + row && v[(size_t)i * 2 + 1] == 400 + row);
    }
    std::printf("[ALL PASS] test_muse_swa_dma_cpu\n");
    return 0;
}
