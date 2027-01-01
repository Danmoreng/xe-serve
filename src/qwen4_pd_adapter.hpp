// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Lossless Qwen4Engine <-> P4DX v1 disaggregated Prefill -> Decode snapshot adapter.
// Converts single-rank Q4RankSnapshot (all 8 Q4KvQuant layouts + GDN F32/BF16 + PLE conv ring)
// to/from PdSnapshot frames for PdPrefillWorkerServer / PdPrefillClient without including qwen4_model.hpp.

#include "pd_http_bridge.hpp"
#include "qwen4_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2::pd {

inline uint32_t q4_pd_state_dtype(GdnStateDtype d) noexcept {
    return static_cast<uint32_t>(d == GdnStateDtype::BF16 ? PdStateDtype::Bf16 : PdStateDtype::Fp32);
}

inline GdnStateDtype q4_gdn_dtype_from_pd(uint32_t d) {
    if (d == static_cast<uint32_t>(PdStateDtype::Bf16)) return GdnStateDtype::BF16;
    if (d == static_cast<uint32_t>(PdStateDtype::Fp32)) return GdnStateDtype::F32;
    throw std::runtime_error("Fail-closed: unsupported P4DX GDN state dtype " + std::to_string(d));
}

inline bool parse_pd_bind_host_port(const std::string& spec, std::string& out_host, uint16_t& out_port) {
    std::string port_str;
    if (!detail::parse_peer_host_port(spec, out_host, port_str)) return false;
    uint32_t p = 0;
    if (!detail::parse_int_strict(port_str, 10, p) || p > 65535u) return false;
    out_port = static_cast<uint16_t>(p);
    return true;
}

template <class Engine>
PdExpectedModel q4_make_pd_expected_model(const Engine& engine, uint32_t model_hash32) {
    PdExpectedModel exp{};
    exp.model_hash32 = model_hash32;
    exp.n_layers = static_cast<uint32_t>(engine.cfg_.num_layers);
    uint32_t n_gdn = 0, n_qsa = 0;
    for (bool lin : engine.cfg_.is_linear) {
        if (lin) ++n_gdn;
        else ++n_qsa;
    }
    exp.n_gdn_layers = n_gdn;
    exp.n_qsa_layers = n_qsa;
    exp.kv_dtype = q4_kv_quant_wire(engine.kv_layout_.k_quant);
    exp.rope_dim = static_cast<uint32_t>(engine.cfg_.head_dim);
    exp.hidden = static_cast<uint32_t>(engine.cfg_.hidden_size);
    exp.hc_dim = static_cast<uint32_t>(engine.cfg_.hc_dim());
    exp.max_seq = static_cast<uint32_t>(engine.max_seq_);
    exp.expected_gdn_state_dtype = q4_pd_state_dtype(engine.gdn_state_dtype());
    exp.expected_v_dtype = q4_kv_quant_wire(engine.kv_layout_.v_quant);
    exp.indexer_compress_ratio = static_cast<uint32_t>(std::max(1, engine.cfg_.indexer_compress_ratio));
    return exp;
}

inline PdByteSegments q4_pd_cow_segments(
    const Q4CowBuf& cow, std::vector<std::shared_ptr<const void>>* keep_alive = nullptr) {
    PdByteSegments out;
    uint64_t sum = 0;
    for (const auto& blk : cow.blocks) {
        if (!blk || blk->empty()) continue;
        pd_segments_append(out, {blk->data(), blk->size()});
        if (keep_alive) keep_alive->push_back(blk);
        sum += blk->size();
    }
    if (sum != cow.total_bytes || out.total_bytes != cow.total_bytes) {
        throw std::runtime_error("Fail-closed: Q4CowBuf total_bytes mismatch during P4DX view construction");
    }
    return out;
}

template <class Engine>
PdSnapshotView q4_rank_snapshot_to_pd_view(const Engine& engine, uint32_t model_hash32,
                                           const Q4RankSnapshot& rs, uint32_t first_token_id) {
    if (rs.len <= 0) throw std::runtime_error("Fail-closed: P4DX snapshot requires len > 0");
    const PdExpectedModel exp = q4_make_pd_expected_model(engine, model_hash32);
    PdSnapshotView out{};
    out.meta.model_hash32 = exp.model_hash32;
    out.meta.n_layers = exp.n_layers;
    out.meta.n_gdn_layers = exp.n_gdn_layers;
    out.meta.n_qsa_layers = exp.n_qsa_layers;
    out.meta.prompt_tokens = static_cast<uint32_t>(rs.len);
    out.meta.first_decode_pos = static_cast<uint32_t>(rs.len);
    out.meta.kv_dtype = exp.kv_dtype;
    out.meta.rope_dim = exp.rope_dim;
    out.meta.hidden = exp.hidden;
    out.meta.hc_dim = exp.hc_dim;
    out.first_token_id = first_token_id;

    const uint32_t len_u = static_cast<uint32_t>(rs.len);
    const uint32_t ratio = static_cast<uint32_t>(std::max(1, engine.cfg_.indexer_compress_ratio));
    const uint32_t pool_toks = (len_u + ratio - 1u) / ratio;
    const uint32_t gdn_dt = q4_pd_state_dtype(rs.gdn_state_dtype);

    if (!rs.ple_conv_ring.empty()) {
        out.state_tensors.push_back(PdStateTensorView{
            static_cast<uint32_t>(PdStateKind::PleConvRing), 0xFFFFFFFFu,
            static_cast<uint32_t>(PdStateDtype::Bf16), pd_single_segment(rs.ple_conv_ring)});
    }

    for (uint32_t l = 0; l < exp.n_layers; ++l) {
        if (engine.cfg_.is_linear[l]) {
            if (l < rs.S_state.size() && !rs.S_state[l].empty()) {
                out.state_tensors.push_back(PdStateTensorView{
                    static_cast<uint32_t>(PdStateKind::GdnSState), l, gdn_dt, pd_single_segment(rs.S_state[l])});
            }
            if (l < rs.conv_ring.size() && !rs.conv_ring[l].empty()) {
                out.state_tensors.push_back(PdStateTensorView{
                    static_cast<uint32_t>(PdStateKind::GdnConvRing), l,
                    static_cast<uint32_t>(PdStateDtype::Bf16), pd_single_segment(rs.conv_ring[l])});
            }
        } else {
            auto push_kv = [&](PdKvKind kind, const Q4CowBuf& cow, uint32_t toks) {
                if (cow.empty() || toks == 0) return;
                auto bytes = q4_pd_cow_segments(cow, &out.keep_alive);
                if (bytes.total_bytes % toks != 0 || bytes.total_bytes / toks > UINT32_MAX) {
                    throw std::runtime_error("Fail-closed: P4DX KV plane bytes not divisible by token count");
                }
                const uint32_t fmt = (kind == PdKvKind::V) ? exp.expected_v_dtype : exp.kv_dtype;
                out.kv_tensors.push_back(PdKvTensorView{
                    l, static_cast<uint32_t>(kind), toks,
                    static_cast<uint32_t>(bytes.total_bytes / toks), fmt, std::move(bytes)});
            };
            if (l < rs.k_cache.size()) push_kv(PdKvKind::K, rs.k_cache[l], len_u);
            if (l < rs.v_cache.size()) push_kv(PdKvKind::V, rs.v_cache[l], len_u);
            if (l < rs.idx_k_pool.size()) push_kv(PdKvKind::IndexerK, rs.idx_k_pool[l], pool_toks);

            const auto ks = (l < rs.k_scale.size()) ? q4_pd_cow_segments(rs.k_scale[l], &out.keep_alive) : PdByteSegments{};
            const auto vs = (l < rs.v_scale.size()) ? q4_pd_cow_segments(rs.v_scale[l], &out.keep_alive) : PdByteSegments{};
            static const std::vector<uint8_t> kEmptyVec;
            const auto& ksink = (l < rs.k_sink.size()) ? rs.k_sink[l] : kEmptyVec;
            const auto& vsink = (l < rs.v_sink.size()) ? rs.v_sink[l] : kEmptyVec;
            const auto& rring = (l < rs.idx_raw_k_ring.size()) ? rs.idx_raw_k_ring[l] : kEmptyVec;

            const uint32_t lens[5] = {
                static_cast<uint32_t>(ks.total_bytes), static_cast<uint32_t>(vs.total_bytes),
                static_cast<uint32_t>(ksink.size()), static_cast<uint32_t>(vsink.size()),
                static_cast<uint32_t>(rring.size())};
            auto head_owner = std::make_shared<std::array<uint8_t, 20>>();
            auto& head = *head_owner;
            out.keep_alive.push_back(std::move(head_owner));
            for (size_t i = 0; i < 5; ++i) {
                head[i * 4 + 0] = (uint8_t)(lens[i] & 0xFFu);
                head[i * 4 + 1] = (uint8_t)((lens[i] >> 8) & 0xFFu);
                head[i * 4 + 2] = (uint8_t)((lens[i] >> 16) & 0xFFu);
                head[i * 4 + 3] = (uint8_t)((lens[i] >> 24) & 0xFFu);
            }
            PdByteSegments aux;
            pd_segments_append(aux, {head.data(), head.size()});
            pd_segments_append(aux, ks);
            pd_segments_append(aux, vs);
            auto append_vec = [&aux](const std::vector<uint8_t>& v) {
                if (!v.empty()) pd_segments_append(aux, std::span<const uint8_t>(v.data(), v.size()));
            };
            append_vec(ksink);
            append_vec(vsink);
            append_vec(rring);
            out.state_tensors.push_back(PdStateTensorView{
                static_cast<uint32_t>(PdStateKind::PrefixMeta), l,
                static_cast<uint32_t>(PdStateDtype::RawBytes), std::move(aux)});
        }
    }
    return out;
}


template <class Engine>
Q4RankSnapshot q4_pd_to_rank_snapshot(const Engine& engine, const PdSnapshot& pd) {
    const uint32_t n_layers = static_cast<uint32_t>(engine.cfg_.num_layers);
    if (pd.meta.n_layers != n_layers || pd.meta.prompt_tokens == 0 ||
        pd.meta.prompt_tokens > static_cast<uint32_t>(engine.max_seq_)) {
        throw std::runtime_error("Fail-closed: P4DX snapshot geometry mismatch on restore");
    }
    Q4RankSnapshot rs{};
    rs.len = static_cast<int>(pd.meta.prompt_tokens);
    rs.has_mtp = false;
    rs.gdn_state_dtype = engine.gdn_state_dtype();
    rs.S_state.resize(n_layers);
    rs.conv_ring.resize(n_layers);
    rs.k_cache.resize(n_layers);
    rs.v_cache.resize(n_layers);
    rs.k_scale.resize(n_layers);
    rs.v_scale.resize(n_layers);
    rs.k_sink.resize(n_layers);
    rs.v_sink.resize(n_layers);
    rs.idx_raw_k_ring.resize(n_layers);
    rs.idx_k_pool.resize(n_layers);

    for (const auto& kv : pd.kv_tensors) {
        if (kv.layer_id >= n_layers || engine.cfg_.is_linear[kv.layer_id]) {
            throw std::runtime_error("Fail-closed: P4DX KV tensor targets invalid QSA layer");
        }
        if (kv.kind == static_cast<uint32_t>(PdKvKind::K)) rs.k_cache[kv.layer_id] = kv.data;
        else if (kv.kind == static_cast<uint32_t>(PdKvKind::V)) rs.v_cache[kv.layer_id] = kv.data;
        else if (kv.kind == static_cast<uint32_t>(PdKvKind::IndexerK)) rs.idx_k_pool[kv.layer_id] = kv.data;
    }

    for (const auto& st : pd.state_tensors) {
        if (st.kind == static_cast<uint32_t>(PdStateKind::PleConvRing)) {
            rs.ple_conv_ring = st.data;
            continue;
        }
        if (st.layer_id >= n_layers) {
            throw std::runtime_error("Fail-closed: P4DX state tensor layer_id out of bounds");
        }
        if (st.kind == static_cast<uint32_t>(PdStateKind::GdnSState)) {
            rs.gdn_state_dtype = q4_gdn_dtype_from_pd(st.state_dtype);
            rs.S_state[st.layer_id] = st.data;
        } else if (st.kind == static_cast<uint32_t>(PdStateKind::GdnConvRing)) {
            rs.conv_ring[st.layer_id] = st.data;
        } else if (st.kind == static_cast<uint32_t>(PdStateKind::PrefixMeta)) {
            if (st.data.size() < 20u) throw std::runtime_error("Fail-closed: truncated P4DX PrefixMeta");
            uint32_t lens[5]{};
            std::memcpy(lens, st.data.data(), 20u);
            const uint64_t need = 20ull + lens[0] + lens[1] + lens[2] + lens[3] + lens[4];
            if (need != st.data.size()) throw std::runtime_error("Fail-closed: corrupt P4DX PrefixMeta lengths");
            size_t off = 20u;
            auto take = [&](uint32_t n) {
                std::vector<uint8_t> v(st.data.begin() + (ptrdiff_t)off, st.data.begin() + (ptrdiff_t)(off + n));
                off += n;
                return v;
            };
            rs.k_scale[st.layer_id] = take(lens[0]);
            rs.v_scale[st.layer_id] = take(lens[1]);
            rs.k_sink[st.layer_id] = take(lens[2]);
            rs.v_sink[st.layer_id] = take(lens[3]);
            rs.idx_raw_k_ring[st.layer_id] = take(lens[4]);
        }
    }
    return rs;
}

} // namespace xe2::pd
