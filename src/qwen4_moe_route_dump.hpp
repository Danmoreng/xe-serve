// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Opt-in router-id dump for the Qwen4 routed-expert cache (--moe-cache-slots).
//
// XE_MOE_ROUTE_DUMP=<path> writes the expert ids the router selected for every decode / verify step and layer, so cache
// policies can be replayed offline (tools/moe_cache_sim.py). The ids come from the router, never from the cache, so the
// file is identical for every --moe-cache-slots / --moe-cache-policy value. Unset: the engine tests one bool per layer.
//
// File layout (little endian, packed):
//   header : "XEMRD001", u32 layers, u32 experts, u32 top_k, u32 reserved                       (24 bytes)
//   record : u32 tok0, u8 layer, u8 rows, u16 pad, i16 ids[rows * top_k]                         (8 bytes + 2 * rows * top_k)
//   tok0   : engine token clock at the start of the forward call; row r is token tok0 + r. Layer 0 opens a call.
//   rows   : 1 for plain decode, 2..max_decode_batch for a speculative verify step. Prefill is not recorded.
// One record per (forward call, layer), in execution order.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

#pragma pack(push, 1)
struct MoeRouteDumpHeader {
    char magic[8];
    uint32_t layers, experts, top_k, reserved;
};
struct MoeRouteDumpRecord {
    uint32_t tok0;
    uint8_t layer, rows;
    uint16_t pad;
};
#pragma pack(pop)
static_assert(sizeof(MoeRouteDumpHeader) == 24 && sizeof(MoeRouteDumpRecord) == 8, "route dump layout is part of the file format");

class MoeRouteDump {
public:
    MoeRouteDump() = default;
    MoeRouteDump(const MoeRouteDump&) = delete;
    MoeRouteDump& operator=(const MoeRouteDump&) = delete;
    ~MoeRouteDump() { if (f_) std::fclose(f_); }

    bool on() const { return f_ != nullptr; }

    void open(const std::string& path, uint32_t layers, uint32_t experts, uint32_t top_k) {
        if (f_) throw std::logic_error("MoeRouteDump: already open");
        if (path.empty()) throw std::runtime_error("Fail-closed: XE_MOE_ROUTE_DUMP is set but empty");
        if (layers < 1 || layers > 255 || experts < 1 || experts > 32767 || top_k < 1 || top_k > 16)
            throw std::runtime_error("Fail-closed: route dump format holds 1..255 layers, 1..32767 experts, top_k 1..16");
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw std::runtime_error("Fail-closed: cannot open XE_MOE_ROUTE_DUMP '" + path + "' for writing");
        layers_ = layers; experts_ = experts; top_k_ = top_k;
        MoeRouteDumpHeader h{};
        std::memcpy(h.magic, "XEMRD001", 8);
        h.layers = layers; h.experts = experts; h.top_k = top_k;
        write(&h, sizeof(h));
    }

    // ids: rows * top_k router ids, row-major, router order.
    void record(uint32_t tok0, int layer, int rows, const int32_t* ids) {
        if (!f_) return;
        if (rows < 1 || rows > 255 || layer < 0 || (uint32_t)layer >= layers_) throw std::logic_error("MoeRouteDump::record: bad rows/layer");
        const size_t n = (size_t)rows * top_k_;
        buf_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || (uint32_t)ids[i] >= experts_) throw std::runtime_error("Fail-closed: router produced expert id outside [0, E) while dumping routes");
            buf_[i] = (int16_t)ids[i];
        }
        const MoeRouteDumpRecord r{tok0, (uint8_t)layer, (uint8_t)rows, 0};
        write(&r, sizeof(r));
        write(buf_.data(), n * sizeof(int16_t));
        if ((uint32_t)layer + 1 == layers_) std::fflush(f_);   // a killed server keeps every finished forward call
    }

private:
    void write(const void* p, size_t n) {
        if (std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("Fail-closed: short write to XE_MOE_ROUTE_DUMP (disk full?)");
    }
    FILE* f_ = nullptr;
    uint32_t layers_ = 0, experts_ = 0, top_k_ = 0;
    std::vector<int16_t> buf_;
};

} // namespace xe2
