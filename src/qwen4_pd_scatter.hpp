// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Scatter/gather logical views for P4DX v1 snapshots. The wire format remains the
// contiguous canonical P4DX v1 byte stream; these views only let the sender iterate
// existing copy-on-write blocks without first flattening them into one allocation.

#include "qwen4_pd_protocol.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <memory>
#include <tuple>
#include <vector>

namespace xe2 {

struct PdByteSegments {
    std::vector<std::span<const uint8_t>> segments;
    uint64_t total_bytes = 0;
};

inline void pd_segments_append(PdByteSegments& dst, std::span<const uint8_t> bytes) {
    if (!bytes.empty()) dst.segments.push_back(bytes);
    dst.total_bytes += bytes.size();
}

inline void pd_segments_append(PdByteSegments& dst, const PdByteSegments& src) {
    dst.segments.insert(dst.segments.end(), src.segments.begin(), src.segments.end());
    dst.total_bytes += src.total_bytes;
}

inline PdByteSegments pd_single_segment(std::span<const uint8_t> bytes) {
    PdByteSegments out;
    pd_segments_append(out, bytes);
    return out;
}

inline bool pd_segments_valid(const PdByteSegments& src) noexcept {
    uint64_t sum = 0;
    for (const auto& seg : src.segments) {
        if ((seg.data() == nullptr && seg.size() != 0) || seg.size() > UINT64_MAX - sum) return false;
        sum += seg.size();
    }
    return sum == src.total_bytes;
}

inline void pd_segments_append_range(const PdByteSegments& src, uint64_t offset, uint64_t len,
                                     std::vector<std::span<const uint8_t>>& out) {
    if (offset > src.total_bytes || len > src.total_bytes - offset) {
        throw std::invalid_argument("Fail-closed: P4DX scatter range out of bounds");
    }
    out.clear();
    if (len == 0) return;
    const uint64_t end = offset + len;
    uint64_t pos = 0;
    for (const auto& seg : src.segments) {
        const uint64_t seg_end = pos + seg.size();
        if (seg_end > offset && pos < end) {
            const uint64_t begin = std::max(pos, offset);
            const uint64_t stop = std::min(seg_end, end);
            out.emplace_back(seg.data() + (begin - pos), stop - begin);
        }
        pos = seg_end;
        if (pos >= end) break;
    }
}

struct PdKvTensorView {
    uint32_t layer_id = 0;
    uint32_t kind = 0;
    uint32_t token_count = 0;
    uint32_t bytes_per_token = 0;
    uint32_t fmt = 0;
    PdByteSegments data;
};

struct PdStateTensorView {
    uint32_t kind = 0;
    uint32_t layer_id = 0xFFFFFFFFu;
    uint32_t state_dtype = 0;
    PdByteSegments data;
};

struct PdSnapshotView {
    PdPrefillStart meta{};
    uint32_t first_token_id = 0xFFFFFFFFu;
    std::vector<PdKvTensorView> kv_tensors;
    std::vector<PdStateTensorView> state_tensors;
    std::vector<std::shared_ptr<const void>> keep_alive;
};

inline PdSnapshotView pd_snapshot_view_from(const PdSnapshot& snap, const PdPrefillStart& meta) {
    PdSnapshotView out;
    out.meta = meta;
    out.first_token_id = snap.first_token_id;
    out.kv_tensors.reserve(snap.kv_tensors.size());
    for (const auto& t : snap.kv_tensors) {
        out.kv_tensors.push_back(PdKvTensorView{t.layer_id, t.kind, t.token_count, t.bytes_per_token, t.fmt,
                                                pd_single_segment(t.data)});
    }
    out.state_tensors.reserve(snap.state_tensors.size());
    for (const auto& t : snap.state_tensors) {
        out.state_tensors.push_back(PdStateTensorView{t.kind, t.layer_id, t.state_dtype, pd_single_segment(t.data)});
    }
    return out;
}

inline void pd_digest_update_segments(PdSha256& h, const PdByteSegments& bytes) {
    for (const auto& seg : bytes.segments) h.update(seg.data(), seg.size());
}

inline std::array<uint8_t, 32> pd_snapshot_view_digest(const PdSnapshotView& snap) {
    PdSha256 h;
    h.update_u32_le(snap.meta.model_hash32);
    h.update_u32_le(snap.meta.n_layers);
    h.update_u32_le(snap.meta.n_gdn_layers);
    h.update_u32_le(snap.meta.n_qsa_layers);
    h.update_u32_le(snap.meta.prompt_tokens);
    h.update_u32_le(snap.meta.first_decode_pos);
    h.update_u32_le(snap.meta.kv_dtype);
    h.update_u32_le(snap.meta.rope_dim);
    h.update_u32_le(snap.meta.hidden);
    h.update_u32_le(snap.meta.hc_dim);
    h.update_u64_le(snap.meta.total_kv_bytes);
    h.update_u64_le(snap.meta.total_state_bytes);
    h.update_u32_le(snap.first_token_id);

    std::vector<size_t> kv_ord(snap.kv_tensors.size());
    for (size_t i = 0; i < kv_ord.size(); ++i) kv_ord[i] = i;
    std::sort(kv_ord.begin(), kv_ord.end(), [&](size_t a, size_t b) {
        return std::tie(snap.kv_tensors[a].layer_id, snap.kv_tensors[a].kind) <
               std::tie(snap.kv_tensors[b].layer_id, snap.kv_tensors[b].kind);
    });
    h.update_u32_le((uint32_t)kv_ord.size());
    for (size_t idx : kv_ord) {
        const auto& t = snap.kv_tensors[idx];
        h.update_u32_le(t.layer_id);
        h.update_u32_le(t.kind);
        h.update_u32_le(t.token_count);
        h.update_u32_le(t.bytes_per_token);
        h.update_u32_le(t.fmt);
        pd_digest_update_segments(h, t.data);
    }

    std::vector<size_t> st_ord(snap.state_tensors.size());
    for (size_t i = 0; i < st_ord.size(); ++i) st_ord[i] = i;
    std::sort(st_ord.begin(), st_ord.end(), [&](size_t a, size_t b) {
        return std::tie(snap.state_tensors[a].kind, snap.state_tensors[a].layer_id) <
               std::tie(snap.state_tensors[b].kind, snap.state_tensors[b].layer_id);
    });
    h.update_u32_le((uint32_t)st_ord.size());
    for (size_t idx : st_ord) {
        const auto& t = snap.state_tensors[idx];
        h.update_u32_le(t.kind);
        h.update_u32_le(t.layer_id);
        h.update_u32_le(t.state_dtype);
        h.update_u64_le(t.data.total_bytes);
        pd_digest_update_segments(h, t.data);
    }
    return h.final();
}

namespace detail {

inline void pd_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline void pd_store_u32(uint8_t* p, uint32_t v) noexcept {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline void pd_store_u64(uint8_t* p, uint64_t v) noexcept {
    pd_store_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    pd_store_u32(p + 4, (uint32_t)(v >> 32));
}

} // namespace detail

inline std::array<uint8_t, sizeof(PdHeader)> pd_header_bytes(const PdHeader& h) noexcept {
    std::array<uint8_t, sizeof(PdHeader)> out{};
    detail::pd_store_u32(out.data() + 0, h.magic);
    detail::pd_store_u16(out.data() + 4, h.version);
    detail::pd_store_u16(out.data() + 6, h.type);
    detail::pd_store_u64(out.data() + 8, h.request_id);
    detail::pd_store_u32(out.data() + 16, h.slot_epoch);
    detail::pd_store_u32(out.data() + 20, h.payload_bytes);
    detail::pd_store_u32(out.data() + 24, h.crc32c);
    detail::pd_store_u32(out.data() + 28, h.flags);
    return out;
}

inline std::array<uint8_t, sizeof(PdKvChunk)> pd_kv_chunk_header_bytes(const PdKvChunk& h) noexcept {
    std::array<uint8_t, sizeof(PdKvChunk)> out{};
    detail::pd_store_u32(out.data() + 0, h.layer_id);
    detail::pd_store_u32(out.data() + 4, h.kind);
    detail::pd_store_u32(out.data() + 8, h.token_off);
    detail::pd_store_u32(out.data() + 12, h.token_count);
    detail::pd_store_u32(out.data() + 16, h.bytes_per_token);
    detail::pd_store_u32(out.data() + 20, h.fmt);
    return out;
}

inline std::array<uint8_t, sizeof(PdStateChunk)> pd_state_chunk_header_bytes(const PdStateChunk& h) noexcept {
    std::array<uint8_t, sizeof(PdStateChunk)> out{};
    detail::pd_store_u32(out.data() + 0, h.kind);
    detail::pd_store_u32(out.data() + 4, h.layer_id);
    detail::pd_store_u32(out.data() + 8, h.byte_offset);
    detail::pd_store_u32(out.data() + 12, h.byte_count);
    detail::pd_store_u32(out.data() + 16, h.total_bytes);
    detail::pd_store_u32(out.data() + 20, h.state_dtype);
    return out;
}

} // namespace xe2
