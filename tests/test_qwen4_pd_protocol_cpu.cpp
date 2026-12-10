// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for the disaggregated P/D P4DX v1 wire protocol (src/qwen4_pd_protocol.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_pd_protocol_cpu.cpp -o /tmp/test_pd && /tmp/test_pd
#include "qwen4_pd_protocol.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

static std::string hex32(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0x0Fu]);
    }
    return s;
}

static xe2::PdSnapshot make_sample_snapshot(uint32_t model_hash32, uint32_t prompt_tokens, uint32_t kv_fmt) {
    xe2::PdSnapshot snap;
    snap.meta.model_hash32 = model_hash32;
    snap.meta.n_layers = 40;
    snap.meta.n_gdn_layers = 30;
    snap.meta.n_qsa_layers = 10;
    snap.meta.prompt_tokens = prompt_tokens;
    snap.meta.first_decode_pos = prompt_tokens;
    snap.meta.kv_dtype = kv_fmt;
    snap.meta.rope_dim = 256;
    snap.meta.hidden = 2048;
    snap.meta.hc_dim = 8192;
    snap.first_token_id = 151645;

    std::mt19937 rng(0x50344458u);
    auto fill_bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)(rng() & 0xFFu);
        return v;
    };

    // 2 QSA layers x (K, V)
    const uint32_t bpt = 264; // e.g., 2 heads * 132 B (Manifold4b)
    for (uint32_t layer : {3u, 7u}) {
        for (uint32_t kind : {static_cast<uint32_t>(xe2::PdKvKind::K), static_cast<uint32_t>(xe2::PdKvKind::V)}) {
            xe2::PdKvTensor t;
            t.layer_id = layer;
            t.kind = kind;
            t.token_count = prompt_tokens;
            t.bytes_per_token = bpt;
            t.fmt = kv_fmt;
            t.data = fill_bytes((size_t)prompt_tokens * bpt);
            snap.kv_tensors.push_back(std::move(t));
        }
    }

    // Mutable state: GDN S_state, GDN conv_ring, PLE ring, last HC row, DFlash taps
    auto add_state = [&](xe2::PdStateKind kind, uint32_t layer, xe2::PdStateDtype dtype, size_t nbytes) {
        xe2::PdStateTensor st;
        st.kind = static_cast<uint32_t>(kind);
        st.layer_id = layer;
        st.state_dtype = static_cast<uint32_t>(dtype);
        st.data = fill_bytes(nbytes);
        snap.state_tensors.push_back(std::move(st));
    };
    add_state(xe2::PdStateKind::GdnSState, 0u, xe2::PdStateDtype::Fp32, 4096);
    add_state(xe2::PdStateKind::GdnConvRing, 0u, xe2::PdStateDtype::Bf16, 1024);
    add_state(xe2::PdStateKind::PleConvRing, 1u, xe2::PdStateDtype::Bf16, 512);
    add_state(xe2::PdStateKind::LastHcRow, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 16384);
    add_state(xe2::PdStateKind::DFlashTaps, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 28672);

    uint64_t kv_bytes = 0;
    for (const auto& t : snap.kv_tensors) kv_bytes += t.data.size();
    uint64_t st_bytes = 0;
    for (const auto& t : snap.state_tensors) st_bytes += t.data.size();
    snap.meta.total_kv_bytes = kv_bytes;
    snap.meta.total_state_bytes = st_bytes;
    return snap;
}

static xe2::PdExpectedModel expected_for(const xe2::PdSnapshot& snap) {
    xe2::PdExpectedModel e;
    e.model_hash32 = snap.meta.model_hash32;
    e.n_layers = snap.meta.n_layers;
    e.n_gdn_layers = snap.meta.n_gdn_layers;
    e.n_qsa_layers = snap.meta.n_qsa_layers;
    e.kv_dtype = snap.meta.kv_dtype;
    e.rope_dim = snap.meta.rope_dim;
    e.hidden = snap.meta.hidden;
    e.hc_dim = snap.meta.hc_dim;
    e.max_seq = 131072;
    return e;
}

int main() {
    // 1. Known-answer vectors for CRC32C and SHA-256
    {
        const char* check_str = "123456789";
        const uint32_t crc = xe2::xe_crc32c(reinterpret_cast<const uint8_t*>(check_str), 9);
        check("CRC32C standard check vector ('123456789' == 0xE3069283)", crc == 0xE3069283u);

        xe2::PdSha256 h_empty;
        check("SHA-256 empty string NIST vector",
              hex32(h_empty.final()) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

        xe2::PdSha256 h_abc;
        const char* abc = "abc";
        h_abc.update(reinterpret_cast<const uint8_t*>(abc), 3);
        check("SHA-256 'abc' NIST vector",
              hex32(h_abc.final()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    // 2. Frame header encode/decode + single-bit corruption rejection across every payload byte
    {
        std::vector<uint8_t> payload(64);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t)(i * 7 + 3);
        std::vector<uint8_t> frame;
        xe2::pd_encode_frame(frame, xe2::PdMsgType::KvChunk, 0x1122334455667788ULL, 9u,
                             xe2::kPdFlagKv | xe2::kPdFlagLastChunk, payload);

        xe2::PdHeader hdr{};
        std::span<const uint8_t> out_pay;
        size_t consumed = 0;
        const auto rc = xe2::pd_decode_frame(frame, hdr, out_pay, consumed);
        check("header encode/decode round-trip succeeds",
              rc == xe2::PdErrorCode::Ok && consumed == frame.size() &&
              hdr.magic == xe2::kPdMagic && hdr.version == xe2::kPdVersion &&
              hdr.type == static_cast<uint16_t>(xe2::PdMsgType::KvChunk) &&
              hdr.request_id == 0x1122334455667788ULL && hdr.slot_epoch == 9u &&
              hdr.payload_bytes == 64u && hdr.flags == (xe2::kPdFlagKv | xe2::kPdFlagLastChunk) &&
              out_pay.size() == 64u && std::memcmp(out_pay.data(), payload.data(), 64) == 0);

        bool all_bits_caught = true;
        for (size_t byte_i = 0; byte_i < payload.size(); ++byte_i) {
            for (int bit = 0; bit < 8; ++bit) {
                auto corrupted = frame;
                corrupted[sizeof(xe2::PdHeader) + byte_i] ^= (uint8_t)(1u << bit);
                xe2::PdHeader h2{};
                std::span<const uint8_t> p2;
                size_t c2 = 0;
                if (xe2::pd_decode_frame(corrupted, h2, p2, c2) != xe2::PdErrorCode::CrcMismatch) {
                    all_bits_caught = false;
                }
            }
        }
        check("CRC32C rejects every single-bit flip in 64-byte payload (512/512)", all_bits_caught);

        // Magic / version / type / truncation / zero-CRC checks
        {
            auto f = frame; f[0] ^= 0x01u;
            check("bad magic fails closed", xe2::pd_decode_frame(f, hdr, out_pay, consumed) == xe2::PdErrorCode::BadMagic);
        }
        {
            auto f = frame; f[4] = 2; // version = 2
            check("unsupported version=2 fails closed",
                  xe2::pd_decode_frame(f, hdr, out_pay, consumed) == xe2::PdErrorCode::UnsupportedVersion);
        }
        {
            auto f = frame; f[6] = 99; // unknown type
            check("unknown message type fails closed",
                  xe2::pd_decode_frame(f, hdr, out_pay, consumed) == xe2::PdErrorCode::UnknownMsgType);
        }
        {
            std::vector<uint8_t> trunc(frame.begin(), frame.end() - 1);
            check("truncated payload fails closed",
                  xe2::pd_decode_frame(trunc, hdr, out_pay, consumed) == xe2::PdErrorCode::TruncatedFrame);
        }
        {
            std::vector<uint8_t> no_crc;
            xe2::pd_encode_frame(no_crc, xe2::PdMsgType::KvChunk, 1u, 1u, xe2::kPdFlagKv, payload, /*compute_crc=*/false);
            check("zero CRC rejected by default (CrcMissing)",
                  xe2::pd_decode_frame(no_crc, hdr, out_pay, consumed, false) == xe2::PdErrorCode::CrcMissing);
            check("zero CRC allowed only with explicit trusted-local debug flag",
                  xe2::pd_decode_frame(no_crc, hdr, out_pay, consumed, true) == xe2::PdErrorCode::Ok);
        }
    }

    // 3. Full loopback producer -> chunked stream -> consumer reassembly & bit-exactness
    const uint32_t m4_wire = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Manifold4b);
    const auto orig = make_sample_snapshot(0xA1B2C3D4u, 257, m4_wire);
    const auto exp = expected_for(orig);
    const auto stream_small = xe2::PdPrefillProducer::emit_stream(orig, 42u, 7u, /*kv_chunk_tokens=*/17, /*state_chunk_bytes=*/313);
    const auto stream_large = xe2::PdPrefillProducer::emit_stream(orig, 42u, 7u, /*kv_chunk_tokens=*/128, /*state_chunk_bytes=*/8192);
    {
        xe2::PdDecodeConsumer c1(exp), c2(exp);
        const auto rc1 = c1.ingest_stream(stream_small);
        const auto rc2 = c2.ingest_stream(stream_large);
        check("loopback handoff (fine chunks 17 tok / 313 B) succeeds", rc1 == xe2::PdErrorCode::Ok && c1.ready());
        check("loopback handoff (coarse chunks 128 tok / 8192 B) succeeds", rc2 == xe2::PdErrorCode::Ok && c2.ready());

        const auto sha_orig = xe2::pd_snapshot_digest(orig);
        const auto sha_c1 = xe2::pd_snapshot_digest(c1.snapshot());
        const auto sha_c2 = xe2::pd_snapshot_digest(c2.snapshot());
        check("reassembled snapshot SHA-256 is chunking-invariant and bit-exact",
              sha_c1 == sha_orig && sha_c2 == sha_orig);

        bool kv_exact = (c1.snapshot().kv_tensors.size() == orig.kv_tensors.size());
        for (size_t i = 0; kv_exact && i < orig.kv_tensors.size(); ++i) {
            kv_exact = (c1.snapshot().kv_tensors[i].data == orig.kv_tensors[i].data);
        }
        bool st_exact = (c1.snapshot().state_tensors.size() == orig.state_tensors.size());
        for (size_t i = 0; st_exact && i < orig.state_tensors.size(); ++i) {
            st_exact = (c1.snapshot().state_tensors[i].data == orig.state_tensors[i].data);
        }
        check("all reassembled KV and state tensor bytes match producer bit-for-bit", kv_exact && st_exact);
    }

    // 4. Fail-closed consumer rejections (model hash, geometry, dtype, epoch, overlap, digest, truncation)
    {
        auto bad_hash = exp;
        bad_hash.model_hash32 ^= 1u;
        xe2::PdDecodeConsumer c(bad_hash);
        check("model_hash32 mismatch rejected fail-closed",
              c.ingest_stream(stream_large) == xe2::PdErrorCode::ModelHashMismatch && !c.ready());
    }
    {
        auto bad_dtype = exp;
        bad_dtype.kv_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
        xe2::PdDecodeConsumer c(bad_dtype);
        check("KV dtype mismatch rejected fail-closed (no silent downgrade)",
              c.ingest_stream(stream_large) == xe2::PdErrorCode::KvDtypeMismatch && !c.ready());
    }
    {
        auto bad_geom = exp;
        bad_geom.n_qsa_layers = 8;
        xe2::PdDecodeConsumer c(bad_geom);
        check("layer geometry mismatch rejected fail-closed",
              c.ingest_stream(stream_large) == xe2::PdErrorCode::GeometryMismatch && !c.ready());
    }
    {
        // Truncate stream before PrefillDone
        std::vector<uint8_t> partial(stream_large.begin(), stream_large.end() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone)));
        xe2::PdDecodeConsumer c(exp);
        check("stream missing PrefillDone rejected (IncompleteSnapshot)",
              c.ingest_stream(partial) == xe2::PdErrorCode::IncompleteSnapshot && !c.ready());
    }
    {
        // Tamper 1 bit of snapshot_sha256 in PrefillDone AND recompute valid frame CRC32C:
        // proves end-to-end logical SHA-256 catches corruption beyond transport CRC.
        auto tampered = stream_large;
        const size_t done_frame_off = tampered.size() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone));
        tampered[tampered.size() - 1] ^= 0x01u; // flip last byte of SHA-256
        const uint32_t new_crc = xe2::xe_crc32c(
            tampered.data() + done_frame_off + sizeof(xe2::PdHeader), sizeof(xe2::PdPrefillDone));
        tampered[done_frame_off + 24] = (uint8_t)(new_crc & 0xFFu);
        tampered[done_frame_off + 25] = (uint8_t)((new_crc >> 8) & 0xFFu);
        tampered[done_frame_off + 26] = (uint8_t)((new_crc >> 16) & 0xFFu);
        tampered[done_frame_off + 27] = (uint8_t)((new_crc >> 24) & 0xFFu);
        xe2::PdDecodeConsumer c(exp);
        check("SHA-256 digest mismatch rejected even with valid frame CRC32C",
              c.ingest_stream(tampered) == xe2::PdErrorCode::DigestMismatch && !c.ready());
    }
    {
        // Slot epoch skew on second frame (first KvChunk)
        auto skewed = stream_large;
        const size_t second_off = sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillStart);
        skewed[second_off + 16] ^= 0x01u; // flip slot_epoch bit 0
        xe2::PdDecodeConsumer c(exp);
        check("slot_epoch mismatch mid-stream rejected fail-closed",
              c.ingest_stream(skewed) == xe2::PdErrorCode::SlotEpochMismatch && !c.ready());
    }
    {
        // Duplicate/overlapping KV chunk rejected
        std::vector<uint8_t> dup;
        const auto spay = xe2::pd_serialize_prefill_start(orig.meta);
        xe2::pd_encode_frame(dup, xe2::PdMsgType::PrefillStart, 99u, 1u, xe2::kPdFlagKv, spay);
        xe2::PdKvChunk ch{3u, 0u, 0u, 16u, 264u, m4_wire};
        std::vector<uint8_t> zeros(16u * 264u, 0u);
        const auto cpay = xe2::pd_serialize_kv_chunk(ch, zeros);
        xe2::pd_encode_frame(dup, xe2::PdMsgType::KvChunk, 99u, 1u, xe2::kPdFlagKv, cpay);
        xe2::pd_encode_frame(dup, xe2::PdMsgType::KvChunk, 99u, 1u, xe2::kPdFlagKv, cpay); // duplicate!
        xe2::PdDecodeConsumer c(exp);
        check("duplicate/overlapping KV chunk rejected fail-closed",
              c.ingest_stream(dup) == xe2::PdErrorCode::DuplicateOrOverlap && !c.ready());
    }

    // 5. Exact 8K Qwen4 byte-budget assertions (per-layer spec anchors + 10-layer totals)
    {
        auto budget_for = [](xe2::Q4KvQuant q, bool gdn_bf16 = false) {
            xe2::PdBudgetSpec spec;
            spec.prompt_tokens = 8192;
            spec.n_qsa_layers = 10;
            spec.n_gdn_layers = 30;
            spec.n_kv_heads = 2;
            spec.head_dim = 256;
            spec.kv_layout = xe2::Q4KvLayout::symmetric(q);
            spec.gdn_sstate_bf16 = gdn_bf16;
            return xe2::q4_pd_compute_budget(spec);
        };

        const auto b_m4   = budget_for(xe2::Q4KvQuant::Manifold4b);
        const auto b_i8   = budget_for(xe2::Q4KvQuant::Int8);
        const auto b_bf16 = budget_for(xe2::Q4KvQuant::Bf16);
        const auto b_m2   = budget_for(xe2::Q4KvQuant::Manifold2b);
        const auto b_m4_bf16s = budget_for(xe2::Q4KvQuant::Manifold4b, true);

        // Per-layer exact bytes (8192 tokens * 2 kv heads * (K+V))
        check("8K Manifold4b per-layer KV == 4,325,376 B (4.125 MiB ~ 4.13 MiB)",
              b_m4.kv_bytes_per_layer == 4325376ULL);
        check("8K INT8 per-layer KV == 8,519,680 B (8.125 MiB ~ 8.13 MiB)",
              b_i8.kv_bytes_per_layer == 8519680ULL);
        check("8K BF16 per-layer KV == 16,777,216 B (16.00 MiB)",
              b_bf16.kv_bytes_per_layer == 16777216ULL);
        check("8K Manifold2b per-layer KV == 2,228,224 B (2.125 MiB ~ 2.13 MiB)",
              b_m2.kv_bytes_per_layer == 2228224ULL);

        // Wire latency at 11.5 MiB/ms (~0.359 ms) and SI 11.5 GB/s (~0.376 ms)
        const double ms_mib = xe2::PdTransferBudget::wire_ms_mib_per_ms(b_m4.kv_bytes_per_layer, 11.5);
        const double ms_si  = xe2::PdTransferBudget::wire_ms_si_gbps(b_m4.kv_bytes_per_layer, 11.5);
        check("8K Manifold4b per-layer wire time @ 11.5 MiB/ms == 0.359 ms (+/- 0.001)",
              std::fabs(ms_mib - 0.3587) < 0.001);
        check("8K Manifold4b per-layer wire time @ 11.5 GB/s SI == 0.376 ms (+/- 0.001)",
              std::fabs(ms_si - 0.3761) < 0.001);

        // All 10 QSA layers exact totals
        check("8K 10-layer QSA totals match exact 10x per-layer (41.25 / 81.25 / 160.00 MiB)",
              b_m4.kv_bytes_all_layers == 43253760ULL &&
              b_i8.kv_bytes_all_layers == 85196800ULL &&
              b_bf16.kv_bytes_all_layers == 167772160ULL);

        // State matrix & control overhead checks
        check("GDN S_state FP32 == 60 MiB, BF16 == 30 MiB",
              b_m4.gdn_sstate_bytes == 60ULL * 1024 * 1024 &&
              b_m4_bf16s.gdn_sstate_bytes == 30ULL * 1024 * 1024);
        check("Last HC row == 16 KiB, DFlash 7-tap == 28 KiB, control overhead < 64 KiB",
              b_m4.last_hc_row_bytes == 16384ULL &&
              b_m4.dflash_taps_bytes == 28672ULL &&
              b_m4.control_overhead_bytes < 65536ULL);
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL P4DX v1 PROTOCOL CHECKS PASSED!\n");
    return 0;
}
