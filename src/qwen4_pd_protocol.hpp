// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Disaggregated Prefill/Decode binary wire protocol ("P4DX v1") for Qwen4 engines
// (header-only, no Level Zero, CPU-testable: tests/test_qwen4_pd_protocol_cpu.cpp).
//
// Wire contract:
//   - All integer fields are little-endian; float/BF16 payloads are raw IEEE bytes.
//   - Every frame begins with a fixed 32-byte PdHeader (magic 'P4DX', version 1, type,
//     request_id, slot_epoch, payload_bytes, CRC32C of payload, flags).
//   - PrefillStart declares model fingerprint, layer geometry, KV dtype, and exact byte totals.
//   - KvChunk / StateChunk stream quantized KV rows and recurrent/draft state in bounded chunks.
//   - PrefillDone seals the handoff with exact chunk/byte counts and a full SHA-256 digest over
//     the canonical logical snapshot (independent of transport chunking granularity).
//   - Fail-closed: any magic, version, CRC32C, model hash, geometry, KV dtype, epoch, overlap,
//     truncation, or SHA-256 mismatch aborts the import and refuses decode start.
#include "crc32c.hpp"
#include "pd_interval_set.hpp"
#include "qwen4_kv_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace xe2 {

static_assert(std::endian::native == std::endian::little,
              "P4DX v1 wire helpers assume little-endian host byte order or explicit LE encoding");

// ---------------------------------------------------------------------------
// 1. Versioned wire constants & message types (P4DX v1)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kPdMagic = 0x50344458u; // 'P4DX'
inline constexpr uint16_t kPdVersion = 1;
inline constexpr uint32_t kPdMaxPayloadBytes = 64u * 1024u * 1024u; // 64 MiB frame cap

// PdHeader::flags bit definitions
inline constexpr uint32_t kPdFlagLastChunk = 1u << 0;
inline constexpr uint32_t kPdFlagKv        = 1u << 1;
inline constexpr uint32_t kPdFlagGdnState  = 1u << 2;
inline constexpr uint32_t kPdFlagDFlash    = 1u << 3;
inline constexpr uint32_t kPdFlagMtp       = 1u << 4;

enum class PdMsgType : uint16_t {
    Hello        = 1,
    PrefillStart = 2,
    KvChunk      = 3,
    StateChunk   = 4,
    PrefillDone  = 5,
    DecodeReady  = 6,
    DecodeToken  = 7,
    Cancel       = 8,
    Error        = 9,
};

constexpr bool pd_msg_type_valid(uint16_t t) {
    return t >= static_cast<uint16_t>(PdMsgType::Hello) &&
           t <= static_cast<uint16_t>(PdMsgType::Error);
}

enum class PdKvKind : uint32_t {
    K        = 0,
    V        = 1,
    IndexerK = 2,
    IndexerV = 3,
    KSink    = 4,
    VSink    = 5,
};

constexpr bool pd_kv_kind_valid(uint32_t k) {
    return k <= static_cast<uint32_t>(PdKvKind::VSink);
}

enum class PdStateKind : uint32_t {
    GdnSState   = 0,
    GdnConvRing = 1,
    PleConvRing = 2,
    LastHcRow   = 3,
    DFlashTaps  = 4,
    DFlashKv    = 5,
    MtpHidden   = 6,
    SamplerMeta = 7,
    PrefixMeta  = 8,
};

constexpr bool pd_state_kind_valid(uint32_t k) {
    return k <= static_cast<uint32_t>(PdStateKind::PrefixMeta);
}

enum class PdStateDtype : uint32_t {
    Fp32     = 0,
    Bf16     = 1,
    RawBytes = 2,
};

constexpr bool pd_state_dtype_valid(uint32_t d) {
    return d <= static_cast<uint32_t>(PdStateDtype::RawBytes);
}

enum class PdErrorCode : uint32_t {
    Ok                 = 0,
    BadMagic           = 1,
    UnsupportedVersion = 2,
    UnknownMsgType     = 3,
    TruncatedFrame     = 4,
    PayloadTooLarge    = 5,
    CrcMismatch        = 6,
    CrcMissing         = 7,
    ModelHashMismatch  = 8,
    GeometryMismatch   = 9,
    KvDtypeMismatch    = 10,
    UnexpectedSequence = 11,
    RequestIdMismatch  = 12,
    SlotEpochMismatch  = 13,
    OutOfBoundsChunk   = 14,
    DuplicateOrOverlap = 15,
    DigestMismatch     = 16,
    IncompleteSnapshot = 17,
    InvalidField       = 18,
};

constexpr const char* pd_error_name(PdErrorCode e) {
    switch (e) {
        case PdErrorCode::Ok:                 return "ok";
        case PdErrorCode::BadMagic:           return "bad_magic";
        case PdErrorCode::UnsupportedVersion: return "unsupported_version";
        case PdErrorCode::UnknownMsgType:     return "unknown_msg_type";
        case PdErrorCode::TruncatedFrame:     return "truncated_frame";
        case PdErrorCode::PayloadTooLarge:    return "payload_too_large";
        case PdErrorCode::CrcMismatch:        return "crc32c_mismatch";
        case PdErrorCode::CrcMissing:         return "crc32c_missing";
        case PdErrorCode::ModelHashMismatch:  return "model_hash_mismatch";
        case PdErrorCode::GeometryMismatch:   return "geometry_mismatch";
        case PdErrorCode::KvDtypeMismatch:    return "kv_dtype_mismatch";
        case PdErrorCode::UnexpectedSequence: return "unexpected_sequence";
        case PdErrorCode::RequestIdMismatch:  return "request_id_mismatch";
        case PdErrorCode::SlotEpochMismatch:  return "slot_epoch_mismatch";
        case PdErrorCode::OutOfBoundsChunk:   return "out_of_bounds_chunk";
        case PdErrorCode::DuplicateOrOverlap: return "duplicate_or_overlap";
        case PdErrorCode::DigestMismatch:     return "digest_mismatch";
        case PdErrorCode::IncompleteSnapshot: return "incomplete_snapshot";
        case PdErrorCode::InvalidField:       return "invalid_field";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// 2. Fixed-layout binary wire structs + ABI static_asserts
// ---------------------------------------------------------------------------
struct PdHeader {
    uint32_t magic;          // kPdMagic ('P4DX')
    uint16_t version;        // kPdVersion (1)
    uint16_t type;           // PdMsgType
    uint64_t request_id;
    uint32_t slot_epoch;
    uint32_t payload_bytes;
    uint32_t crc32c;         // Castagnoli CRC32C of payload; 0 allowed only in trusted-local debug
    uint32_t flags;          // bit0=last_chunk bit1=kv bit2=gdn_state bit3=dflash bit4=mtp
};

static_assert(std::is_standard_layout_v<PdHeader>);
static_assert(std::is_trivially_copyable_v<PdHeader>);
static_assert(sizeof(PdHeader) == 32);
static_assert(alignof(PdHeader) == 8);
static_assert(offsetof(PdHeader, magic) == 0);
static_assert(offsetof(PdHeader, version) == 4);
static_assert(offsetof(PdHeader, type) == 6);
static_assert(offsetof(PdHeader, request_id) == 8);
static_assert(offsetof(PdHeader, slot_epoch) == 16);
static_assert(offsetof(PdHeader, payload_bytes) == 20);
static_assert(offsetof(PdHeader, crc32c) == 24);
static_assert(offsetof(PdHeader, flags) == 28);

struct PdPrefillStart {
    uint32_t model_hash32;
    uint32_t n_layers;
    uint32_t n_gdn_layers;
    uint32_t n_qsa_layers;
    uint32_t prompt_tokens;
    uint32_t first_decode_pos;
    uint32_t kv_dtype;       // q4_kv_quant_wire(Q4KvQuant)
    uint32_t rope_dim;
    uint32_t hidden;
    uint32_t hc_dim;
    uint64_t total_kv_bytes;
    uint64_t total_state_bytes;
};

static_assert(std::is_standard_layout_v<PdPrefillStart>);
static_assert(std::is_trivially_copyable_v<PdPrefillStart>);
static_assert(sizeof(PdPrefillStart) == 56);
static_assert(alignof(PdPrefillStart) == 8);
static_assert(offsetof(PdPrefillStart, model_hash32) == 0);
static_assert(offsetof(PdPrefillStart, n_layers) == 4);
static_assert(offsetof(PdPrefillStart, n_gdn_layers) == 8);
static_assert(offsetof(PdPrefillStart, n_qsa_layers) == 12);
static_assert(offsetof(PdPrefillStart, prompt_tokens) == 16);
static_assert(offsetof(PdPrefillStart, first_decode_pos) == 20);
static_assert(offsetof(PdPrefillStart, kv_dtype) == 24);
static_assert(offsetof(PdPrefillStart, rope_dim) == 28);
static_assert(offsetof(PdPrefillStart, hidden) == 32);
static_assert(offsetof(PdPrefillStart, hc_dim) == 36);
static_assert(offsetof(PdPrefillStart, total_kv_bytes) == 40);
static_assert(offsetof(PdPrefillStart, total_state_bytes) == 48);

struct PdKvChunk {
    uint32_t layer_id;
    uint32_t kind;           // PdKvKind: 0=K 1=V 2=indexer_k 3=indexer_v 4=k_sink 5=v_sink
    uint32_t token_off;
    uint32_t token_count;
    uint32_t bytes_per_token;
    uint32_t fmt;            // q4_kv_quant_wire(Q4KvQuant)
    // followed on the wire by raw bytes [token_count * bytes_per_token]
};

static_assert(std::is_standard_layout_v<PdKvChunk>);
static_assert(std::is_trivially_copyable_v<PdKvChunk>);
static_assert(sizeof(PdKvChunk) == 24);
static_assert(alignof(PdKvChunk) == 4);
static_assert(offsetof(PdKvChunk, layer_id) == 0);
static_assert(offsetof(PdKvChunk, kind) == 4);
static_assert(offsetof(PdKvChunk, token_off) == 8);
static_assert(offsetof(PdKvChunk, token_count) == 12);
static_assert(offsetof(PdKvChunk, bytes_per_token) == 16);
static_assert(offsetof(PdKvChunk, fmt) == 20);

struct PdStateChunk {
    uint32_t kind;           // PdStateKind
    uint32_t layer_id;       // layer index, or 0xFFFFFFFFu for slot-global state
    uint32_t byte_offset;    // offset into logical state tensor
    uint32_t byte_count;     // raw payload bytes following this header
    uint32_t total_bytes;    // total byte size of logical state tensor
    uint32_t state_dtype;    // PdStateDtype: 0=fp32 1=bf16 2=raw_bytes
    // followed on the wire by raw bytes [byte_count]
};

static_assert(std::is_standard_layout_v<PdStateChunk>);
static_assert(std::is_trivially_copyable_v<PdStateChunk>);
static_assert(sizeof(PdStateChunk) == 24);
static_assert(alignof(PdStateChunk) == 4);
static_assert(offsetof(PdStateChunk, kind) == 0);
static_assert(offsetof(PdStateChunk, layer_id) == 4);
static_assert(offsetof(PdStateChunk, byte_offset) == 8);
static_assert(offsetof(PdStateChunk, byte_count) == 12);
static_assert(offsetof(PdStateChunk, total_bytes) == 16);
static_assert(offsetof(PdStateChunk, state_dtype) == 20);

struct PdPrefillDone {
    uint64_t total_kv_bytes;
    uint64_t total_state_bytes;
    uint32_t kv_chunks_sent;
    uint32_t state_chunks_sent;
    uint32_t first_token_id;     // 0xFFFFFFFFu if Decode generates the first token
    uint32_t reserved;           // must be 0 in v1
    uint8_t  snapshot_sha256[32];
};

static_assert(std::is_standard_layout_v<PdPrefillDone>);
static_assert(std::is_trivially_copyable_v<PdPrefillDone>);
static_assert(sizeof(PdPrefillDone) == 64);
static_assert(alignof(PdPrefillDone) == 8);
static_assert(offsetof(PdPrefillDone, total_kv_bytes) == 0);
static_assert(offsetof(PdPrefillDone, total_state_bytes) == 8);
static_assert(offsetof(PdPrefillDone, kv_chunks_sent) == 16);
static_assert(offsetof(PdPrefillDone, state_chunks_sent) == 20);
static_assert(offsetof(PdPrefillDone, first_token_id) == 24);
static_assert(offsetof(PdPrefillDone, reserved) == 28);
static_assert(offsetof(PdPrefillDone, snapshot_sha256) == 32);

struct PdDecodeReady {
    uint32_t slot_id;
    uint32_t max_seq;
    uint32_t kv_dtype;
    uint32_t flags;
};

static_assert(std::is_standard_layout_v<PdDecodeReady>);
static_assert(std::is_trivially_copyable_v<PdDecodeReady>);
static_assert(sizeof(PdDecodeReady) == 16);

struct PdError {
    uint32_t code;           // PdErrorCode
    uint32_t detail;
    uint32_t expected;
    uint32_t observed;
};

static_assert(std::is_standard_layout_v<PdError>);
static_assert(std::is_trivially_copyable_v<PdError>);
static_assert(sizeof(PdError) == 16);

// ---------------------------------------------------------------------------
// 3. FIPS 180-4 SHA-256 (zero deps); CRC32C is xe_crc32c (src/crc32c.hpp)
// ---------------------------------------------------------------------------
class PdSha256 {
public:
    PdSha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bytes_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        if (len == 0) return;
        total_bytes_ += len;
        size_t off = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_.data(), data + off, buf_len_);
        }
    }

    void update_u32_le(uint32_t v) {
        const uint8_t b[4] = {
            (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
            (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu)
        };
        update(b, 4);
    }

    void update_u64_le(uint64_t v) {
        update_u32_le((uint32_t)(v & 0xFFFFFFFFu));
        update_u32_le((uint32_t)(v >> 32));
    }

    std::array<uint8_t, 32> final() {
        const uint64_t bits = total_bytes_ * 8ULL;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t)((bits >> ((7 - i) * 8)) & 0xFFu);
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t)((h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = (uint8_t)((h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = (uint8_t)((h_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = (uint8_t)(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i * 4 + 0] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8)  | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// 4. Little-endian frame encode / decode (strict fail-closed)
// ---------------------------------------------------------------------------
inline void pd_put_u16(std::vector<uint8_t>& dst, uint16_t v) {
    dst.push_back((uint8_t)(v & 0xFFu));
    dst.push_back((uint8_t)((v >> 8) & 0xFFu));
}
inline void pd_put_u32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back((uint8_t)(v & 0xFFu));
    dst.push_back((uint8_t)((v >> 8) & 0xFFu));
    dst.push_back((uint8_t)((v >> 16) & 0xFFu));
    dst.push_back((uint8_t)((v >> 24) & 0xFFu));
}
inline void pd_put_u64(std::vector<uint8_t>& dst, uint64_t v) {
    pd_put_u32(dst, (uint32_t)(v & 0xFFFFFFFFu));
    pd_put_u32(dst, (uint32_t)(v >> 32));
}
inline uint16_t pd_get_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline uint32_t pd_get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline uint64_t pd_get_u64(const uint8_t* p) {
    return (uint64_t)pd_get_u32(p) | ((uint64_t)pd_get_u32(p + 4) << 32);
}

inline void pd_encode_header(std::vector<uint8_t>& dst, const PdHeader& h) {
    pd_put_u32(dst, h.magic);
    pd_put_u16(dst, h.version);
    pd_put_u16(dst, h.type);
    pd_put_u64(dst, h.request_id);
    pd_put_u32(dst, h.slot_epoch);
    pd_put_u32(dst, h.payload_bytes);
    pd_put_u32(dst, h.crc32c);
    pd_put_u32(dst, h.flags);
}

inline PdHeader pd_decode_header_raw(const uint8_t* p) {
    PdHeader h{};
    h.magic         = pd_get_u32(p + 0);
    h.version       = pd_get_u16(p + 4);
    h.type          = pd_get_u16(p + 6);
    h.request_id    = pd_get_u64(p + 8);
    h.slot_epoch    = pd_get_u32(p + 16);
    h.payload_bytes = pd_get_u32(p + 20);
    h.crc32c        = pd_get_u32(p + 24);
    h.flags         = pd_get_u32(p + 28);
    return h;
}

inline void pd_encode_frame(std::vector<uint8_t>& dst, PdMsgType type, uint64_t request_id,
                            uint32_t slot_epoch, uint32_t flags, std::span<const uint8_t> payload,
                            bool compute_crc = true) {
    if (payload.size() > kPdMaxPayloadBytes) {
        throw std::invalid_argument("Fail-closed: P4DX frame payload exceeds kPdMaxPayloadBytes");
    }
    PdHeader h{};
    h.magic = kPdMagic;
    h.version = kPdVersion;
    h.type = static_cast<uint16_t>(type);
    h.request_id = request_id;
    h.slot_epoch = slot_epoch;
    h.payload_bytes = (uint32_t)payload.size();
    h.crc32c = (compute_crc && !payload.empty()) ? xe_crc32c(payload) : 0u;
    h.flags = flags;
    dst.reserve(dst.size() + sizeof(PdHeader) + payload.size());
    pd_encode_header(dst, h);
    if (!payload.empty()) dst.insert(dst.end(), payload.begin(), payload.end());
}

inline PdErrorCode pd_decode_frame(std::span<const uint8_t> wire, PdHeader& out_hdr,
                                   std::span<const uint8_t>& out_payload, size_t& bytes_consumed,
                                   bool allow_zero_crc_debug = false) {
    bytes_consumed = 0;
    out_payload = {};
    if (wire.size() < sizeof(PdHeader)) return PdErrorCode::TruncatedFrame;
    out_hdr = pd_decode_header_raw(wire.data());
    if (out_hdr.magic != kPdMagic) return PdErrorCode::BadMagic;
    if (out_hdr.version != kPdVersion) return PdErrorCode::UnsupportedVersion;
    if (!pd_msg_type_valid(out_hdr.type)) return PdErrorCode::UnknownMsgType;
    if (out_hdr.payload_bytes > kPdMaxPayloadBytes) return PdErrorCode::PayloadTooLarge;
    const size_t total = sizeof(PdHeader) + (size_t)out_hdr.payload_bytes;
    if (wire.size() < total) return PdErrorCode::TruncatedFrame;
    out_payload = wire.subspan(sizeof(PdHeader), out_hdr.payload_bytes);
    if (out_hdr.payload_bytes == 0) {
        if (out_hdr.crc32c != 0u) return PdErrorCode::CrcMismatch;
    } else {
        if (out_hdr.crc32c == 0u) {
            if (!allow_zero_crc_debug) return PdErrorCode::CrcMissing;
        } else if (out_hdr.crc32c != xe_crc32c(out_payload)) {
            return PdErrorCode::CrcMismatch;
        }
    }
    bytes_consumed = total;
    return PdErrorCode::Ok;
}

inline std::vector<uint8_t> pd_serialize_prefill_start(const PdPrefillStart& s) {
    std::vector<uint8_t> out;
    out.reserve(sizeof(PdPrefillStart));
    pd_put_u32(out, s.model_hash32);
    pd_put_u32(out, s.n_layers);
    pd_put_u32(out, s.n_gdn_layers);
    pd_put_u32(out, s.n_qsa_layers);
    pd_put_u32(out, s.prompt_tokens);
    pd_put_u32(out, s.first_decode_pos);
    pd_put_u32(out, s.kv_dtype);
    pd_put_u32(out, s.rope_dim);
    pd_put_u32(out, s.hidden);
    pd_put_u32(out, s.hc_dim);
    pd_put_u64(out, s.total_kv_bytes);
    pd_put_u64(out, s.total_state_bytes);
    return out;
}

inline PdErrorCode pd_deserialize_prefill_start(std::span<const uint8_t> payload, PdPrefillStart& out) {
    if (payload.size() != sizeof(PdPrefillStart)) return PdErrorCode::TruncatedFrame;
    const uint8_t* p = payload.data();
    out.model_hash32      = pd_get_u32(p + 0);
    out.n_layers          = pd_get_u32(p + 4);
    out.n_gdn_layers      = pd_get_u32(p + 8);
    out.n_qsa_layers      = pd_get_u32(p + 12);
    out.prompt_tokens     = pd_get_u32(p + 16);
    out.first_decode_pos  = pd_get_u32(p + 20);
    out.kv_dtype          = pd_get_u32(p + 24);
    out.rope_dim          = pd_get_u32(p + 28);
    out.hidden            = pd_get_u32(p + 32);
    out.hc_dim            = pd_get_u32(p + 36);
    out.total_kv_bytes    = pd_get_u64(p + 40);
    out.total_state_bytes = pd_get_u64(p + 48);
    if (out.n_layers == 0 || out.n_gdn_layers + out.n_qsa_layers != out.n_layers ||
        out.kv_dtype > 255u || !q4_kv_quant_from_wire((uint8_t)out.kv_dtype).has_value() ||
        out.hidden == 0 || out.hc_dim == 0) {
        return PdErrorCode::InvalidField;
    }
    return PdErrorCode::Ok;
}

inline std::vector<uint8_t> pd_serialize_kv_chunk(const PdKvChunk& hdr, std::span<const uint8_t> raw) {
    const uint64_t expected = (uint64_t)hdr.token_count * (uint64_t)hdr.bytes_per_token;
    if (raw.size() != expected) {
        throw std::invalid_argument("Fail-closed: PdKvChunk raw payload size mismatch");
    }
    std::vector<uint8_t> out;
    out.reserve(sizeof(PdKvChunk) + raw.size());
    pd_put_u32(out, hdr.layer_id);
    pd_put_u32(out, hdr.kind);
    pd_put_u32(out, hdr.token_off);
    pd_put_u32(out, hdr.token_count);
    pd_put_u32(out, hdr.bytes_per_token);
    pd_put_u32(out, hdr.fmt);
    out.insert(out.end(), raw.begin(), raw.end());
    return out;
}

inline PdErrorCode pd_deserialize_kv_chunk(std::span<const uint8_t> payload, PdKvChunk& out_hdr,
                                           std::span<const uint8_t>& out_raw) {
    out_raw = {};
    if (payload.size() < sizeof(PdKvChunk)) return PdErrorCode::TruncatedFrame;
    const uint8_t* p = payload.data();
    out_hdr.layer_id        = pd_get_u32(p + 0);
    out_hdr.kind            = pd_get_u32(p + 4);
    out_hdr.token_off       = pd_get_u32(p + 8);
    out_hdr.token_count     = pd_get_u32(p + 12);
    out_hdr.bytes_per_token = pd_get_u32(p + 16);
    out_hdr.fmt             = pd_get_u32(p + 20);
    if (!pd_kv_kind_valid(out_hdr.kind) || out_hdr.token_count == 0 || out_hdr.bytes_per_token == 0 ||
        out_hdr.fmt > 255u || !q4_kv_quant_from_wire((uint8_t)out_hdr.fmt).has_value()) {
        return PdErrorCode::InvalidField;
    }
    const uint64_t need = (uint64_t)out_hdr.token_count * (uint64_t)out_hdr.bytes_per_token;
    if (payload.size() - sizeof(PdKvChunk) != need) return PdErrorCode::TruncatedFrame;
    out_raw = payload.subspan(sizeof(PdKvChunk));
    return PdErrorCode::Ok;
}

inline std::vector<uint8_t> pd_serialize_state_chunk(const PdStateChunk& hdr, std::span<const uint8_t> raw) {
    if (raw.size() != hdr.byte_count) {
        throw std::invalid_argument("Fail-closed: PdStateChunk raw payload size mismatch");
    }
    std::vector<uint8_t> out;
    out.reserve(sizeof(PdStateChunk) + raw.size());
    pd_put_u32(out, hdr.kind);
    pd_put_u32(out, hdr.layer_id);
    pd_put_u32(out, hdr.byte_offset);
    pd_put_u32(out, hdr.byte_count);
    pd_put_u32(out, hdr.total_bytes);
    pd_put_u32(out, hdr.state_dtype);
    out.insert(out.end(), raw.begin(), raw.end());
    return out;
}

inline PdErrorCode pd_deserialize_state_chunk(std::span<const uint8_t> payload, PdStateChunk& out_hdr,
                                              std::span<const uint8_t>& out_raw) {
    out_raw = {};
    if (payload.size() < sizeof(PdStateChunk)) return PdErrorCode::TruncatedFrame;
    const uint8_t* p = payload.data();
    out_hdr.kind        = pd_get_u32(p + 0);
    out_hdr.layer_id    = pd_get_u32(p + 4);
    out_hdr.byte_offset = pd_get_u32(p + 8);
    out_hdr.byte_count  = pd_get_u32(p + 12);
    out_hdr.total_bytes = pd_get_u32(p + 16);
    out_hdr.state_dtype = pd_get_u32(p + 20);
    if (!pd_state_kind_valid(out_hdr.kind) || !pd_state_dtype_valid(out_hdr.state_dtype) ||
        out_hdr.byte_count == 0 || out_hdr.total_bytes == 0 ||
        (uint64_t)out_hdr.byte_offset + (uint64_t)out_hdr.byte_count > (uint64_t)out_hdr.total_bytes) {
        return PdErrorCode::OutOfBoundsChunk;
    }
    if (payload.size() - sizeof(PdStateChunk) != out_hdr.byte_count) return PdErrorCode::TruncatedFrame;
    out_raw = payload.subspan(sizeof(PdStateChunk));
    return PdErrorCode::Ok;
}

inline std::vector<uint8_t> pd_serialize_prefill_done(const PdPrefillDone& d) {
    std::vector<uint8_t> out;
    out.reserve(sizeof(PdPrefillDone));
    pd_put_u64(out, d.total_kv_bytes);
    pd_put_u64(out, d.total_state_bytes);
    pd_put_u32(out, d.kv_chunks_sent);
    pd_put_u32(out, d.state_chunks_sent);
    pd_put_u32(out, d.first_token_id);
    pd_put_u32(out, d.reserved);
    out.insert(out.end(), d.snapshot_sha256, d.snapshot_sha256 + 32);
    return out;
}

inline PdErrorCode pd_deserialize_prefill_done(std::span<const uint8_t> payload, PdPrefillDone& out) {
    if (payload.size() != sizeof(PdPrefillDone)) return PdErrorCode::TruncatedFrame;
    const uint8_t* p = payload.data();
    out.total_kv_bytes    = pd_get_u64(p + 0);
    out.total_state_bytes = pd_get_u64(p + 8);
    out.kv_chunks_sent    = pd_get_u32(p + 16);
    out.state_chunks_sent = pd_get_u32(p + 20);
    out.first_token_id    = pd_get_u32(p + 24);
    out.reserved          = pd_get_u32(p + 28);
    std::memcpy(out.snapshot_sha256, p + 32, 32);
    if (out.reserved != 0u) return PdErrorCode::InvalidField;
    return PdErrorCode::Ok;
}

// ---------------------------------------------------------------------------
// 5. Exact P/D transfer byte-budget calculator
// ---------------------------------------------------------------------------
// Computes exact QSA KV bytes both per-layer (matches the single-layer 8K figures:
// BF16 = 16.00 MiB, INT8 = 8.125 MiB [~8.13 MiB], Manifold4b = 4.125 MiB [~4.13 MiB],
// Manifold2b = 2.125 MiB [~2.13 MiB]) AND across all QSA layers (10x on Qwen4-35B-A3B),
// plus QSA indexer, Manifold sinks, GDN S_state/conv_ring, PLE ring, MTP seed, and DFlash taps.
struct PdTransferBudget {
    uint64_t kv_bytes_per_tok_per_layer = 0; // n_kv_heads * (K_row + V_row)
    uint64_t kv_bytes_per_layer = 0;         // prompt_tokens * kv_bytes_per_tok_per_layer
    uint64_t kv_bytes_all_layers = 0;        // n_qsa_layers * kv_bytes_per_layer
    uint64_t indexer_bytes = 0;              // n_qsa_layers * ceil(T/ratio) * idx_head_dim * 2
    uint64_t sink_bytes = 0;                 // 4 rotated BF16 rows per Manifold side per QSA layer
    uint64_t gdn_sstate_bytes = 0;           // n_gdn_layers * Hv * Dk * Dv * (2 or 4)
    uint64_t gdn_conv_ring_bytes = 0;        // n_gdn_layers * 16 * c_qkv * 2
    uint64_t ple_conv_ring_bytes = 0;        // 32 * hc_dim * 2
    uint64_t last_hc_row_bytes = 0;          // 1 * hc_dim * 2 (16 KiB for H=2048)
    uint64_t dflash_taps_bytes = 0;          // n_dflash_taps * H * 2 (28 KiB @ 7 taps)
    uint64_t control_overhead_bytes = 0;     // P4DX headers for start + chunks + done

    uint64_t total_state_payload_bytes() const {
        return gdn_sstate_bytes + gdn_conv_ring_bytes + ple_conv_ring_bytes + last_hc_row_bytes + dflash_taps_bytes;
    }

    // Wire transfer time in milliseconds at a given SI GB/s (1e9 B/s) bandwidth.
    static constexpr double wire_ms_si_gbps(uint64_t bytes, double gbps) {
        return (gbps > 0.0) ? ((double)bytes / (gbps * 1e6)) : 0.0;
    }
    // Wire transfer time in milliseconds treating bandwidth as MiB/ms (11.5 -> 4.125 MiB / 11.5 = 0.3587 ms).
    static constexpr double wire_ms_mib_per_ms(uint64_t bytes, double mib_per_ms) {
        return (mib_per_ms > 0.0) ? (((double)bytes / 1048576.0) / mib_per_ms) : 0.0;
    }
};

struct PdBudgetSpec {
    uint32_t prompt_tokens = 8192;
    uint32_t n_qsa_layers = 10;
    uint32_t n_gdn_layers = 30;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t idx_head_dim = 128;
    uint32_t idx_compress_ratio = 4;
    uint32_t gdn_num_k_heads = 16;
    uint32_t gdn_num_v_heads = 32;
    uint32_t gdn_k_head_dim = 128;
    uint32_t gdn_v_head_dim = 128;
    uint32_t hidden_size = 2048;
    uint32_t hc_count = 4;
    uint32_t n_dflash_taps = 7;
    uint32_t kv_chunk_tokens = 1024;
    uint32_t state_chunk_bytes = 1024u * 1024u;
    bool gdn_sstate_bf16 = false;
    Q4KvLayout kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Manifold4b);
};

inline PdTransferBudget q4_pd_compute_budget(const PdBudgetSpec& s) {
    q4_kv_layout_check(s.kv_layout);
    const Q4KvRow kr = q4_kv_row(s.kv_layout.k_quant, (int)s.head_dim);
    const Q4KvRow vr = q4_kv_row(s.kv_layout.v_quant, (int)s.head_dim);

    PdTransferBudget b;
    b.kv_bytes_per_tok_per_layer = (uint64_t)s.n_kv_heads * (kr.data + kr.scale + vr.data + vr.scale);
    b.kv_bytes_per_layer = (uint64_t)s.prompt_tokens * b.kv_bytes_per_tok_per_layer;
    b.kv_bytes_all_layers = (uint64_t)s.n_qsa_layers * b.kv_bytes_per_layer;

    const uint64_t pool_rows = (s.idx_compress_ratio > 0)
        ? (((uint64_t)s.prompt_tokens + s.idx_compress_ratio - 1u) / s.idx_compress_ratio) : 0u;
    b.indexer_bytes = (uint64_t)s.n_qsa_layers * pool_rows * (uint64_t)s.idx_head_dim * sizeof(uint16_t);

    const uint64_t sink_sides = (s.kv_layout.has_k_sink() ? 1u : 0u) + (s.kv_layout.has_v_sink() ? 1u : 0u);
    b.sink_bytes = (uint64_t)s.n_qsa_layers * sink_sides * 4ULL * s.n_kv_heads * s.head_dim * sizeof(uint16_t);

    const uint64_t sstate_elem = s.gdn_sstate_bf16 ? 2ULL : 4ULL;
    b.gdn_sstate_bytes = (uint64_t)s.n_gdn_layers * s.gdn_num_v_heads * s.gdn_k_head_dim * s.gdn_v_head_dim * sstate_elem;
    const uint64_t c_qkv = 2ULL * s.gdn_num_k_heads * s.gdn_k_head_dim + (uint64_t)s.gdn_num_v_heads * s.gdn_v_head_dim;
    b.gdn_conv_ring_bytes = (uint64_t)s.n_gdn_layers * 16ULL * c_qkv * sizeof(uint16_t);
    const uint64_t hc_dim = (uint64_t)s.hc_count * s.hidden_size;
    b.ple_conv_ring_bytes = 32ULL * hc_dim * sizeof(uint16_t);
    b.last_hc_row_bytes = hc_dim * sizeof(uint16_t);
    b.dflash_taps_bytes = (uint64_t)s.n_dflash_taps * s.hidden_size * sizeof(uint16_t);

    const uint64_t kv_chunks_per_side = (s.kv_chunk_tokens > 0 && s.prompt_tokens > 0)
        ? (((uint64_t)s.prompt_tokens + s.kv_chunk_tokens - 1u) / s.kv_chunk_tokens) : 1u;
    const uint64_t total_kv_chunks = (uint64_t)s.n_qsa_layers * 2ULL * kv_chunks_per_side;
    const uint64_t state_chunks = (s.state_chunk_bytes > 0)
        ? ((b.total_state_payload_bytes() + s.state_chunk_bytes - 1u) / s.state_chunk_bytes) : 1u;
    b.control_overhead_bytes =
        (sizeof(PdHeader) + sizeof(PdPrefillStart)) +
        total_kv_chunks * (sizeof(PdHeader) + sizeof(PdKvChunk)) +
        state_chunks * (sizeof(PdHeader) + sizeof(PdStateChunk)) +
        (sizeof(PdHeader) + sizeof(PdPrefillDone));
    return b;
}

// ---------------------------------------------------------------------------
// 6. Canonical logical snapshot & in-memory loopback handoff verifier
// ---------------------------------------------------------------------------
struct PdKvTensor {
    uint32_t layer_id = 0;
    uint32_t kind = 0;            // PdKvKind
    uint32_t token_count = 0;
    uint32_t bytes_per_token = 0;
    uint32_t fmt = 0;             // q4_kv_quant_wire(Q4KvQuant)
    std::vector<uint8_t> data;
};

struct PdStateTensor {
    uint32_t kind = 0;            // PdStateKind
    uint32_t layer_id = 0xFFFFFFFFu;
    uint32_t state_dtype = 0;     // PdStateDtype
    std::vector<uint8_t> data;
};

struct PdSnapshot {
    PdPrefillStart meta{};
    uint32_t first_token_id = 0xFFFFFFFFu;
    std::vector<PdKvTensor> kv_tensors;
    std::vector<PdStateTensor> state_tensors;
};

// Canonical SHA-256 over a logical snapshot, independent of chunk sizes and wire framing order.
inline std::array<uint8_t, 32> pd_snapshot_digest(const PdSnapshot& snap) {
    PdSha256 h;
    // Hash fixed metadata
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

    // Canonical order over KV tensors by (layer_id, kind)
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
        h.update(t.data.data(), t.data.size());
    }

    // Canonical order over state tensors by (kind, layer_id)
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
        h.update_u64_le((uint64_t)t.data.size());
        h.update(t.data.data(), t.data.size());
    }
    return h.final();
}

struct PdExpectedModel {
    uint32_t model_hash32 = 0;
    uint32_t n_layers = 40;
    uint32_t n_gdn_layers = 30;
    uint32_t n_qsa_layers = 10;
    uint32_t kv_dtype = q4_kv_quant_wire(Q4KvQuant::Manifold4b);
    uint32_t rope_dim = 256;
    uint32_t hidden = 2048;
    uint32_t hc_dim = 8192;
    uint32_t max_seq = 131072;
    uint32_t expected_gdn_state_dtype = 0xFFFFFFFFu; // 0xFFFFFFFFu = any valid PdStateDtype
    uint32_t expected_v_dtype = 0xFFFFFFFFu;         // 0xFFFFFFFFu = same as kv_dtype
    uint32_t indexer_compress_ratio = 0;             // 0 = IndexerK uses prompt_tokens (legacy geometry)
};

// Prefill producer: emits a complete P4DX v1 chunked byte stream for a logical PdSnapshot.
class PdPrefillProducer {
public:
    static std::vector<uint8_t> emit_stream(const PdSnapshot& snap_in, uint64_t request_id,
                                            uint32_t slot_epoch, uint32_t max_kv_chunk_tokens,
                                            uint32_t max_state_chunk_bytes, bool compute_crc = true) {
        if (max_kv_chunk_tokens == 0 || max_state_chunk_bytes == 0) {
            throw std::invalid_argument("Fail-closed: chunk limits must be > 0");
        }
        PdSnapshot snap = snap_in;
        uint64_t kv_total = 0;
        for (const auto& t : snap.kv_tensors) {
            if (t.data.size() != (uint64_t)t.token_count * (uint64_t)t.bytes_per_token) {
                throw std::invalid_argument("Fail-closed: PdKvTensor data length mismatch");
            }
            kv_total += t.data.size();
        }
        uint64_t st_total = 0;
        for (const auto& t : snap.state_tensors) st_total += t.data.size();
        snap.meta.total_kv_bytes = kv_total;
        snap.meta.total_state_bytes = st_total;

        std::vector<uint8_t> wire;
        const uint32_t base_flags =
            (kv_total > 0 ? kPdFlagKv : 0u) | (st_total > 0 ? kPdFlagGdnState : 0u);

        // 1. PrefillStart
        const auto start_pay = pd_serialize_prefill_start(snap.meta);
        pd_encode_frame(wire, PdMsgType::PrefillStart, request_id, slot_epoch, base_flags, start_pay, compute_crc);

        // 2. Chunked KvChunk frames (oldest -> newest)
        uint32_t kv_chunks_sent = 0;
        for (const auto& t : snap.kv_tensors) {
            for (uint64_t off64 = 0; off64 < t.token_count;) {
                const uint32_t off = static_cast<uint32_t>(off64);
                const uint32_t cnt = std::min(max_kv_chunk_tokens, t.token_count - off);
                PdKvChunk hdr{t.layer_id, t.kind, off, cnt, t.bytes_per_token, t.fmt};
                const size_t byte_off = (size_t)off * (size_t)t.bytes_per_token;
                const size_t byte_len = (size_t)cnt * (size_t)t.bytes_per_token;
                const auto pay = pd_serialize_kv_chunk(
                    hdr, std::span<const uint8_t>(t.data.data() + byte_off, byte_len));
                pd_encode_frame(wire, PdMsgType::KvChunk, request_id, slot_epoch, kPdFlagKv, pay, compute_crc);
                ++kv_chunks_sent;
                off64 += cnt;
            }
        }

        // 3. Chunked StateChunk frames
        uint32_t state_chunks_sent = 0;
        for (const auto& t : snap.state_tensors) {
            if (t.data.size() > UINT32_MAX) throw std::invalid_argument("Fail-closed: PdStateTensor exceeds 4 GiB");
            const uint32_t total = static_cast<uint32_t>(t.data.size());
            for (uint64_t off64 = 0; off64 < total;) {
                const uint32_t off = static_cast<uint32_t>(off64);
                const uint32_t cnt = std::min(max_state_chunk_bytes, total - off);
                PdStateChunk hdr{t.kind, t.layer_id, off, cnt, total, t.state_dtype};
                const auto pay = pd_serialize_state_chunk(
                    hdr, std::span<const uint8_t>(t.data.data() + off, cnt));
                pd_encode_frame(wire, PdMsgType::StateChunk, request_id, slot_epoch, kPdFlagGdnState, pay, compute_crc);
                ++state_chunks_sent;
                off64 += cnt;
            }
        }

        // 4. PrefillDone with canonical SHA-256 digest
        PdPrefillDone done{};
        done.total_kv_bytes = kv_total;
        done.total_state_bytes = st_total;
        done.kv_chunks_sent = kv_chunks_sent;
        done.state_chunks_sent = state_chunks_sent;
        done.first_token_id = snap.first_token_id;
        done.reserved = 0;
        const auto sha = pd_snapshot_digest(snap);
        std::memcpy(done.snapshot_sha256, sha.data(), 32);
        const auto done_pay = pd_serialize_prefill_done(done);
        pd_encode_frame(wire, PdMsgType::PrefillDone, request_id, slot_epoch,
                        base_flags | kPdFlagLastChunk, done_pay, compute_crc);
        return wire;
    }
};

// Decode consumer: reassembles and verifies a P4DX v1 stream fail-closed.
// On any error, discards partial buffers and keeps ready() == false.
class PdDecodeConsumer {
public:
    explicit PdDecodeConsumer(const PdExpectedModel& expected) : expected_(expected) {}

    bool ready() const { return ready_; }
    PdErrorCode last_error() const { return last_error_; }
    const PdSnapshot& snapshot() const { return reassembled_; }
    uint64_t request_id() const { return request_id_; }
    uint32_t slot_epoch() const { return slot_epoch_; }
    const std::array<uint8_t, 32>& last_digest() const { return last_digest_; }

    // Streaming frame-by-frame API (shares all validation and fail-closed cleanup with ingest_stream).
    void stream_begin() { reset(); }
    PdErrorCode stream_push_frame(const PdHeader& hdr, std::span<const uint8_t> payload) {
        if (ready_) return fail(PdErrorCode::UnexpectedSequence);
        const PdErrorCode frc = apply_frame(hdr, payload);
        return (frc == PdErrorCode::Ok) ? PdErrorCode::Ok : fail(frc);
    }
    PdErrorCode stream_finish() {
        return ready_ ? PdErrorCode::Ok : fail(PdErrorCode::IncompleteSnapshot);
    }
    void stream_abort(PdErrorCode err = PdErrorCode::TruncatedFrame) { (void)fail(err); }

    PdErrorCode ingest_stream(std::span<const uint8_t> wire, bool allow_zero_crc_debug = false) {
        reset();
        size_t pos = 0;
        while (pos < wire.size()) {
            PdHeader hdr{};
            std::span<const uint8_t> payload;
            size_t consumed = 0;
            const PdErrorCode rc = pd_decode_frame(wire.subspan(pos), hdr, payload, consumed, allow_zero_crc_debug);
            if (rc != PdErrorCode::Ok) return fail(rc);
            pos += consumed;
            const PdErrorCode frc = apply_frame(hdr, payload);
            if (frc != PdErrorCode::Ok) return fail(frc);
            if (ready_) {
                // Reject trailing garbage after PrefillDone
                if (pos != wire.size()) return fail(PdErrorCode::UnexpectedSequence);
                return PdErrorCode::Ok;
            }
        }
        return fail(PdErrorCode::IncompleteSnapshot);
    }

private:
    struct KvAccum {
        PdKvTensor tensor;
        std::vector<uint8_t> seen_tok; // 1 byte per token to catch overlap/holes
        uint32_t received_tokens = 0;
    };
    struct StateAccum {
        PdStateTensor tensor;
        PdByteIntervalSet seen_bytes;
        uint32_t received_bytes = 0;
    };

    void reset() {
        started_ = false;
        ready_ = false;
        last_error_ = PdErrorCode::Ok;
        request_id_ = 0;
        slot_epoch_ = 0;
        kv_chunks_rx_ = 0;
        state_chunks_rx_ = 0;
        kv_bytes_rx_ = 0;
        state_bytes_rx_ = 0;
        kv_acc_.clear();
        state_acc_.clear();
        reassembled_ = {};
        last_digest_.fill(0);
    }

    PdErrorCode fail(PdErrorCode e) {
        kv_acc_.clear();
        state_acc_.clear();
        reassembled_ = {};
        last_digest_.fill(0);
        started_ = false;
        ready_ = false;
        last_error_ = e;
        return e;
    }

    PdErrorCode apply_frame(const PdHeader& hdr, std::span<const uint8_t> payload) {
        const auto type = static_cast<PdMsgType>(hdr.type);
        if (type == PdMsgType::PrefillStart) {
            if (started_) return PdErrorCode::UnexpectedSequence;
            PdPrefillStart st{};
            const PdErrorCode rc = pd_deserialize_prefill_start(payload, st);
            if (rc != PdErrorCode::Ok) return rc;
            if (st.model_hash32 != expected_.model_hash32) return PdErrorCode::ModelHashMismatch;
            if (st.n_layers != expected_.n_layers || st.n_gdn_layers != expected_.n_gdn_layers ||
                st.n_qsa_layers != expected_.n_qsa_layers || st.rope_dim != expected_.rope_dim ||
                st.hidden != expected_.hidden || st.hc_dim != expected_.hc_dim ||
                st.prompt_tokens == 0 || st.prompt_tokens > expected_.max_seq) {
                return PdErrorCode::GeometryMismatch;
            }
            if (st.kv_dtype != expected_.kv_dtype) return PdErrorCode::KvDtypeMismatch;
            started_ = true;
            request_id_ = hdr.request_id;
            slot_epoch_ = hdr.slot_epoch;
            reassembled_.meta = st;
            return PdErrorCode::Ok;
        }
        if (!started_) return PdErrorCode::UnexpectedSequence;
        if (hdr.request_id != request_id_) return PdErrorCode::RequestIdMismatch;
        if (hdr.slot_epoch != slot_epoch_) return PdErrorCode::SlotEpochMismatch;

        if (type == PdMsgType::KvChunk) {
            PdKvChunk ch{};
            std::span<const uint8_t> raw;
            const PdErrorCode rc = pd_deserialize_kv_chunk(payload, ch, raw);
            if (rc != PdErrorCode::Ok) return rc;
            if (ch.layer_id >= expected_.n_layers) return PdErrorCode::OutOfBoundsChunk;
            const uint32_t want_fmt = (ch.kind == static_cast<uint32_t>(PdKvKind::V) && expected_.expected_v_dtype != 0xFFFFFFFFu)
                                          ? expected_.expected_v_dtype : expected_.kv_dtype;
            if (ch.fmt != want_fmt) return PdErrorCode::KvDtypeMismatch;
            uint32_t limit_toks = reassembled_.meta.prompt_tokens;
            if (ch.kind == static_cast<uint32_t>(PdKvKind::IndexerK) && expected_.indexer_compress_ratio != 0) {
                limit_toks = (uint32_t)(((uint64_t)limit_toks + expected_.indexer_compress_ratio - 1u) / expected_.indexer_compress_ratio);
            }
            if ((uint64_t)ch.token_off + (uint64_t)ch.token_count > (uint64_t)limit_toks) {
                return PdErrorCode::OutOfBoundsChunk;
            }
            const auto key = std::make_pair(ch.layer_id, ch.kind);
            auto it = kv_acc_.find(key);
            if (it == kv_acc_.end()) {
                KvAccum acc;
                acc.tensor.layer_id = ch.layer_id;
                acc.tensor.kind = ch.kind;
                acc.tensor.token_count = limit_toks;
                acc.tensor.bytes_per_token = ch.bytes_per_token;
                acc.tensor.fmt = ch.fmt;
                acc.tensor.data.resize((size_t)limit_toks * (size_t)ch.bytes_per_token);
                acc.seen_tok.assign(limit_toks, 0);
                it = kv_acc_.emplace(key, std::move(acc)).first;
            } else {
                if (it->second.tensor.bytes_per_token != ch.bytes_per_token ||
                    it->second.tensor.fmt != ch.fmt) {
                    return PdErrorCode::InvalidField;
                }
            }
            auto& acc = it->second;
            for (uint32_t t = 0; t < ch.token_count; ++t) {
                if (acc.seen_tok[ch.token_off + t] != 0) return PdErrorCode::DuplicateOrOverlap;
                acc.seen_tok[ch.token_off + t] = 1;
            }
            std::memcpy(acc.tensor.data.data() + (size_t)ch.token_off * (size_t)ch.bytes_per_token,
                        raw.data(), raw.size());
            acc.received_tokens += ch.token_count;
            kv_bytes_rx_ += raw.size();
            ++kv_chunks_rx_;
            return PdErrorCode::Ok;
        }

        if (type == PdMsgType::StateChunk) {
            PdStateChunk ch{};
            std::span<const uint8_t> raw;
            const PdErrorCode rc = pd_deserialize_state_chunk(payload, ch, raw);
            if (rc != PdErrorCode::Ok) return rc;
            if (ch.layer_id != 0xFFFFFFFFu && ch.layer_id >= expected_.n_layers) {
                return PdErrorCode::OutOfBoundsChunk;
            }
            if (ch.kind == static_cast<uint32_t>(PdStateKind::GdnSState) &&
                expected_.expected_gdn_state_dtype != 0xFFFFFFFFu &&
                ch.state_dtype != expected_.expected_gdn_state_dtype) {
                return PdErrorCode::InvalidField;
            }
            const auto key = std::make_pair(ch.kind, ch.layer_id);
            auto it = state_acc_.find(key);
            if (it == state_acc_.end()) {
                StateAccum acc;
                acc.tensor.kind = ch.kind;
                acc.tensor.layer_id = ch.layer_id;
                acc.tensor.state_dtype = ch.state_dtype;
                acc.tensor.data.resize(ch.total_bytes);
                acc.seen_bytes.reset(ch.total_bytes);
                it = state_acc_.emplace(key, std::move(acc)).first;
            } else {
                if (it->second.tensor.data.size() != ch.total_bytes ||
                    it->second.tensor.state_dtype != ch.state_dtype) {
                    return PdErrorCode::InvalidField;
                }
            }
            auto& acc = it->second;
            if (!acc.seen_bytes.insert(ch.byte_offset, ch.byte_offset + ch.byte_count)) {
                return PdErrorCode::DuplicateOrOverlap;
            }
            std::memcpy(acc.tensor.data.data() + ch.byte_offset, raw.data(), raw.size());
            acc.received_bytes += ch.byte_count;
            state_bytes_rx_ += raw.size();
            ++state_chunks_rx_;
            return PdErrorCode::Ok;
        }

        if (type == PdMsgType::PrefillDone) {
            PdPrefillDone done{};
            const PdErrorCode rc = pd_deserialize_prefill_done(payload, done);
            if (rc != PdErrorCode::Ok) return rc;
            if (done.kv_chunks_sent != kv_chunks_rx_ || done.state_chunks_sent != state_chunks_rx_ ||
                done.total_kv_bytes != kv_bytes_rx_ || done.total_state_bytes != state_bytes_rx_ ||
                done.total_kv_bytes != reassembled_.meta.total_kv_bytes ||
                done.total_state_bytes != reassembled_.meta.total_state_bytes) {
                return PdErrorCode::IncompleteSnapshot;
            }
            reassembled_.first_token_id = done.first_token_id;
            reassembled_.kv_tensors.reserve(kv_acc_.size());
            for (auto& [k, acc] : kv_acc_) {
                if (acc.received_tokens != acc.tensor.token_count) return PdErrorCode::IncompleteSnapshot;
                reassembled_.kv_tensors.push_back(std::move(acc.tensor));
            }
            reassembled_.state_tensors.reserve(state_acc_.size());
            for (auto& [k, acc] : state_acc_) {
                if (acc.received_bytes != acc.tensor.data.size() || !acc.seen_bytes.complete()) return PdErrorCode::IncompleteSnapshot;
                reassembled_.state_tensors.push_back(std::move(acc.tensor));
            }
            kv_acc_.clear();
            state_acc_.clear();

            const auto got_sha = pd_snapshot_digest(reassembled_);
            if (std::memcmp(got_sha.data(), done.snapshot_sha256, 32) != 0) {
                return PdErrorCode::DigestMismatch;
            }
            last_digest_ = got_sha;
            ready_ = true;
            return PdErrorCode::Ok;
        }

        return PdErrorCode::UnexpectedSequence;
    }

    PdExpectedModel expected_;
    bool started_ = false;
    bool ready_ = false;
    PdErrorCode last_error_ = PdErrorCode::Ok;
    uint64_t request_id_ = 0;
    uint32_t slot_epoch_ = 0;
    uint32_t kv_chunks_rx_ = 0;
    uint32_t state_chunks_rx_ = 0;
    uint64_t kv_bytes_rx_ = 0;
    uint64_t state_bytes_rx_ = 0;
    std::map<std::pair<uint32_t, uint32_t>, KvAccum> kv_acc_;
    std::map<std::pair<uint32_t, uint32_t>, StateAccum> state_acc_;
    PdSnapshot reassembled_;
    std::array<uint8_t, 32> last_digest_{};
};

} // namespace xe2
