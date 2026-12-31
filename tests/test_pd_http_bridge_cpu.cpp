// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free loopback TCP/HTTP integration tests for src/pd_http_bridge.hpp (P4DX v1).
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Werror -Isrc tests/test_pd_http_bridge_cpu.cpp -pthread -o /tmp/test_pd_http && /tmp/test_pd_http
#include "pd_http_bridge.hpp"
#include "qwen4_pd_adapter.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <netinet/in.h>
#include <future>
#include <latch>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

static xe2::PdSnapshot make_snapshot(uint32_t model_hash32, uint32_t prompt_tokens, uint32_t kv_fmt,
                                     xe2::PdStateDtype gdn_dtype = xe2::PdStateDtype::Fp32) {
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

    std::mt19937 rng(0x50445831u);
    auto fill = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)(rng() & 0xFFu);
        return v;
    };
    const uint32_t bpt = 264;
    for (uint32_t layer : {3u, 7u}) {
        for (uint32_t kind : {static_cast<uint32_t>(xe2::PdKvKind::K), static_cast<uint32_t>(xe2::PdKvKind::V)}) {
            xe2::PdKvTensor t{layer, kind, prompt_tokens, bpt, kv_fmt, fill((size_t)prompt_tokens * bpt)};
            snap.kv_tensors.push_back(std::move(t));
        }
    }
    auto add_st = [&](xe2::PdStateKind k, uint32_t layer, xe2::PdStateDtype dt, size_t n) {
        snap.state_tensors.push_back({static_cast<uint32_t>(k), layer, static_cast<uint32_t>(dt), fill(n)});
    };
    add_st(xe2::PdStateKind::GdnSState, 0u, gdn_dtype, 4096);
    add_st(xe2::PdStateKind::GdnConvRing, 0u, xe2::PdStateDtype::Bf16, 1024);
    add_st(xe2::PdStateKind::PleConvRing, 1u, xe2::PdStateDtype::Bf16, 512);
    add_st(xe2::PdStateKind::LastHcRow, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 4096);
    add_st(xe2::PdStateKind::DFlashTaps, 0xFFFFFFFFu, xe2::PdStateDtype::Bf16, 2048);
    uint64_t kv_b = 0, st_b = 0;
    for (const auto& t : snap.kv_tensors) kv_b += t.data.size();
    for (const auto& t : snap.state_tensors) st_b += t.data.size();
    snap.meta.total_kv_bytes = kv_b;
    snap.meta.total_state_bytes = st_b;
    return snap;
}

static xe2::PdExpectedModel expected_for(const xe2::PdSnapshot& snap,
                                         xe2::PdStateDtype gdn_dt = xe2::PdStateDtype::Fp32) {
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
    e.expected_gdn_state_dtype = static_cast<uint32_t>(gdn_dt);
    return e;
}

static xe2::pd::PdPrefillRequest make_req(uint64_t rid, uint32_t epoch, uint32_t hash32,
                                          uint32_t kv_fmt, const std::string& layout,
                                          xe2::PdStateDtype gdn_dt = xe2::PdStateDtype::Fp32,
                                          uint32_t n_toks = 640) {
    xe2::pd::PdPrefillRequest req;
    req.request_id = rid;
    req.slot_epoch = epoch;
    req.model_hash32 = hash32;
    req.kv_dtype = kv_fmt;
    req.gdn_state_dtype = static_cast<uint32_t>(gdn_dt);
    req.kv_layout = layout;
    req.prompt_ids.resize(n_toks);
    for (uint32_t i = 0; i < n_toks; ++i) req.prompt_ids[i] = (int32_t)(100 + i);
    return req;
}

static std::string peer_of(uint16_t port) { return "127.0.0.1:" + std::to_string(port); }

static std::vector<uint8_t> pattern_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (uint8_t)((i * 33u + seed) & 0xFFu);
    return out;
}

struct PdAdapterMockCfg {
    int num_layers = 2;
    std::vector<bool> is_linear{true, false};
    int indexer_compress_ratio = 4;
    int head_dim = 256;
    int hidden_size = 2048;
    int hc_dim() const { return 8192; }
};

struct PdAdapterMockKvLayout {
    xe2::Q4KvQuant k_quant = xe2::Q4KvQuant::Int8;
    xe2::Q4KvQuant v_quant = xe2::Q4KvQuant::Int8;
};

struct PdAdapterMockEngine {
    PdAdapterMockCfg cfg_;
    PdAdapterMockKvLayout kv_layout_;
    int max_seq_ = 4096;
    xe2::GdnStateDtype gdn_state_dtype() const { return xe2::GdnStateDtype::F32; }
};

static bool tensors_equal(const xe2::PdSnapshot& a, const xe2::PdSnapshot& b) {
    if (a.first_token_id != b.first_token_id || a.kv_tensors.size() != b.kv_tensors.size() ||
        a.state_tensors.size() != b.state_tensors.size()) return false;
    std::map<std::pair<uint32_t, uint32_t>, const xe2::PdKvTensor*> km;
    for (const auto& t : b.kv_tensors) km[{t.layer_id, t.kind}] = &t;
    for (const auto& t : a.kv_tensors) {
        auto it = km.find({t.layer_id, t.kind});
        if (it == km.end() || it->second->data != t.data || it->second->fmt != t.fmt) return false;
    }
    std::map<std::pair<uint32_t, uint32_t>, const xe2::PdStateTensor*> sm;
    for (const auto& t : b.state_tensors) sm[{t.kind, t.layer_id}] = &t;
    for (const auto& t : a.state_tensors) {
        auto it = sm.find({t.kind, t.layer_id});
        if (it == sm.end() || it->second->data != t.data || it->second->state_dtype != t.state_dtype) return false;
    }
    return true;
}

int main() {
    const uint32_t m4 = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Manifold4b);
    const uint32_t i8 = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
    const uint32_t model_hash = 0xCAFEBABEu;
    const auto orig = make_snapshot(model_hash, 129, m4, xe2::PdStateDtype::Fp32);
    const auto exp = expected_for(orig, xe2::PdStateDtype::Fp32);
    const auto orig_sha = xe2::pd_snapshot_digest(orig);

    // 1. Local bypass threshold (< pd_min_tokens)
    {
        xe2::pd::PdDisaggConfig dc;
        dc.role = xe2::pd::PdRole::Decode;
        dc.prefill_peer = "127.0.0.1:9000";
        dc.min_tokens = 512;
        check("should_delegate bypasses prompt < pd_min_tokens",
              !dc.should_delegate(0) && !dc.should_delegate(511) && dc.should_delegate(512) && dc.should_delegate(4096));
        dc.role = xe2::pd::PdRole::Prefill;
        check("should_delegate false for Prefill role", !dc.should_delegate(4096));
        dc.role = xe2::pd::PdRole::Decode;
        dc.prefill_peer.clear();
        check("should_delegate false without peer", !dc.should_delegate(4096));
    }

    // 1b. Fail closed at the server boundary: unauthenticated non-loopback or wildcard binds are rejected
    // even when a caller constructs PdPrefillWorkerServer directly instead of going through main().
    {
        auto probe = [&](const std::string& host, const std::string& key, bool want_ok, const char* name) {
            xe2::pd::PdDisaggConfig cfg;
            cfg.role = xe2::pd::PdRole::Prefill;
            cfg.bind_host = host;
            cfg.bind_port = 0;
            cfg.shared_key = key;
            xe2::pd::PdPrefillWorkerServer srv(
                cfg, exp,
                [](const xe2::pd::PdPrefillRequest&, xe2::pd::PdFrameWriter&, std::string&) { return false; });
            std::string err;
            const bool ok = srv.start(err);
            if (ok) srv.stop();
            check(name, ok == want_ok && (want_ok || !err.empty()));
        };
        probe("0.0.0.0", "", false, "empty key refuses wildcard 0.0.0.0 PD bind");
        probe("", "", false, "empty key refuses empty (wildcard) PD bind host");
        probe("0.0.0.0", "pd-key", true, "non-loopback PD bind with shared key starts");
        probe("127.0.0.1", "", true, "empty key still allowed on loopback PD bind");
    }

    // 2. Full loopback transfer + bit-exact sink & snapshot + SHA-256 + auth success
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.shared_key = "top-secret-pd-key";
        scfg.kv_layout = "manifold_4b";
        std::atomic<uint32_t> seen_prompt_len{0};
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                seen_prompt_len.store((uint32_t)req.prompt_ids.size());
                return w.send_snapshot(orig, req.request_id, req.slot_epoch, /*max_kv_toks=*/31, /*max_st_bytes=*/777);
            });
        std::string err;
        check("loopback server starts on ephemeral port", srv.start(err) && srv.bound_port() > 0);

        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        ccfg.shared_key = "top-secret-pd-key";
        ccfg.kv_layout = "manifold_4b";
        xe2::pd::PdPrefillClient cli(ccfg, exp);

        int starts = 0, commits = 0, aborts = 0, kv_cb = 0, st_cb = 0;
        size_t kv_bytes_cb = 0, st_bytes_cb = 0;
        bool commit_after_data = false;
        xe2::pd::PdPrefillSink sink;
        sink.on_start = [&](const xe2::PdPrefillStart& s, uint64_t rid, uint32_t ep) {
            ++starts; return rid == 77u && ep == 5u && s.prompt_tokens == 129u;
        };
        sink.on_kv_chunk = [&](const xe2::PdKvChunk&, std::span<const uint8_t> raw) {
            ++kv_cb; kv_bytes_cb += raw.size(); return true;
        };
        sink.on_state_chunk = [&](const xe2::PdStateChunk&, std::span<const uint8_t> raw) {
            ++st_cb; st_bytes_cb += raw.size(); return true;
        };
        sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t tok) {
            ++commits;
            commit_after_data = (starts == 1 && kv_bytes_cb == orig.meta.total_kv_bytes &&
                                 st_bytes_cb == orig.meta.total_state_bytes && tok == orig.first_token_id);
        };
        sink.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++aborts; };

        const auto req = make_req(77u, 5u, model_hash, m4, "manifold_4b");
        const auto res = cli.request_prefill(req, sink);
        check("full loopback P4DX transfer succeeds with bit-exact snapshot & SHA-256",
              res.ok && res.http_status == 200 && res.pd_error == xe2::PdErrorCode::Ok &&
              res.snapshot_sha256 == orig_sha && tensors_equal(res.snapshot, orig) &&
              seen_prompt_len.load() == req.prompt_ids.size() && res.kv_chunks == (uint32_t)kv_cb &&
              res.state_chunks == (uint32_t)st_cb && commits == 1 && aborts == 0 && commit_after_data);

        // 3. Auth-key mismatch / missing key -> HTTP 401
        {
            auto bad_auth = ccfg; bad_auth.shared_key = "wrong-key";
            int c2 = 0, a2 = 0;
            xe2::pd::PdPrefillSink s2;
            s2.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { ++c2; };
            s2.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++a2; };
            const auto r2 = xe2::pd::PdPrefillClient(bad_auth, exp).request_prefill(req, s2);
            check("auth-key mismatch rejected with HTTP 401", !r2.ok && r2.http_status == 401 && c2 == 0 && a2 == 1);

            auto no_auth = ccfg; no_auth.shared_key.clear();
            const auto r3 = xe2::pd::PdPrefillClient(no_auth, exp).request_prefill(req);
            check("missing X-Xe-PD-Key rejected fail-closed with HTTP 401", !r3.ok && r3.http_status == 401);
        }

        // 4. Server-side fail-closed metadata mismatches (409)
        {
            const auto bad_hash = make_req(78u, 1u, model_hash ^ 1u, m4, "manifold_4b");
            const auto r_h = cli.request_prefill(bad_hash);
            check("server rejects model_identity_hash mismatch (HTTP 409)", !r_h.ok && r_h.http_status == 409);

            const auto bad_lay = make_req(79u, 1u, model_hash, m4, "int8");
            const auto r_l = cli.request_prefill(bad_lay);
            check("server rejects kv_layout mismatch (HTTP 409)", !r_l.ok && r_l.http_status == 409);

            const auto bad_fmt = make_req(80u, 1u, model_hash, i8, "manifold_4b");
            const auto r_f = cli.request_prefill(bad_fmt);
            check("server rejects kv_dtype mismatch (HTTP 409)", !r_f.ok && r_f.http_status == 409);

            const auto bad_gdn = make_req(81u, 1u, model_hash, m4, "manifold_4b", xe2::PdStateDtype::Bf16);
            const auto r_g = cli.request_prefill(bad_gdn);
            check("server rejects gdn_state_dtype mismatch (HTTP 409)", !r_g.ok && r_g.http_status == 409);
        }
        srv.stop();
    }

    // 4b. Persistent HTTP keep-alive pooling and scatter/gather zero-copy snapshot send.
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                return w.send_snapshot(orig, req.request_id, req.slot_epoch, /*max_kv_toks=*/31, /*max_st_bytes=*/777);
            });
        std::string err;
        check("keep-alive server starts", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        xe2::pd::PdPrefillClient cli(ccfg, exp);
        const auto r1 = cli.request_prefill(make_req(501u, 1u, model_hash, m4, ""));
        const auto r2 = cli.request_prefill(make_req(502u, 1u, model_hash, m4, ""));
        const auto r3 = cli.request_prefill(make_req(503u, 1u, model_hash, m4, ""));
        check("three P4DX handoffs reuse one persistent HTTP connection",
              r1.ok && r2.ok && r3.ok && srv.accepted_connections() == 1 &&
              tensors_equal(r1.snapshot, orig) && tensors_equal(r2.snapshot, orig) && tensors_equal(r3.snapshot, orig));
        srv.stop();
    }
    {
        xe2::PdSnapshotView view;
        view.meta = orig.meta;
        view.first_token_id = orig.first_token_id;
        for (const auto& t : orig.kv_tensors) {
            xe2::PdByteSegments scattered;
            const size_t a = t.data.size() / 3, b = (t.data.size() * 2) / 3;
            xe2::pd_segments_append(scattered, {t.data.data(), a});
            xe2::pd_segments_append(scattered, {t.data.data() + a, b - a});
            xe2::pd_segments_append(scattered, {t.data.data() + b, t.data.size() - b});
            view.kv_tensors.push_back(xe2::PdKvTensorView{t.layer_id, t.kind, t.token_count, t.bytes_per_token, t.fmt,
                                                          std::move(scattered)});
        }
        for (const auto& t : orig.state_tensors) {
            xe2::PdByteSegments scattered;
            const size_t a = t.data.size() / 2;
            xe2::pd_segments_append(scattered, {t.data.data(), a});
            xe2::pd_segments_append(scattered, {t.data.data() + a, t.data.size() - a});
            view.state_tensors.push_back(xe2::PdStateTensorView{t.kind, t.layer_id, t.state_dtype, std::move(scattered)});
        }
        check("scatter view preserves canonical P4DX SHA-256", xe2::pd_snapshot_view_digest(view) == orig_sha);

        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                return w.send_snapshot_view(view, req.request_id, req.slot_epoch, /*max_kv_toks=*/17, /*max_st_bytes=*/253);
            });
        std::string err;
        check("scatter/gather server starts", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        const auto res = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(make_req(504u, 1u, model_hash, m4, ""));
        srv.stop();
        check("scatter/gather P4DX stream reassembles bit-exactly with canonical digest",
              res.ok && res.snapshot_sha256 == orig_sha && tensors_equal(res.snapshot, orig));
    }

    // 4c. A legacy peer that ignores X-Xe-PD-Chunked still returns the original close-delimited stream.
    {
        const auto legacy_wire = xe2::PdPrefillProducer::emit_stream(orig, 505u, 1u, 31u, 777u);
        std::atomic<uint16_t> legacy_port{0};
        std::atomic<bool> legacy_ready{false};
        std::thread legacy_server([&] {
            const int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (lfd < 0) return;
            const int one = 1;
            (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = 0;
            if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 1) != 0) {
                ::close(lfd);
                return;
            }
            socklen_t alen = sizeof(addr);
            if (::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&addr), &alen) != 0) {
                ::close(lfd);
                return;
            }
            legacy_port.store(ntohs(addr.sin_port));
            legacy_ready.store(true);
            const int cfd = ::accept(lfd, nullptr, nullptr);
            ::close(lfd);
            if (cfd < 0) return;
            xe2::pd::detail::SockReader reader(cfd, nullptr);
            std::string head, line, err;
            std::unordered_map<std::string, std::string> hdrs;
            uint64_t body_len = 0;
            if (reader.read_http_head(head, err) && xe2::pd::detail::parse_http_headers(head, line, hdrs, err) &&
                hdrs.count("content-length") && xe2::pd::detail::parse_int_strict(hdrs["content-length"], 10, body_len)) {
                std::vector<uint8_t> body(body_len);
                if (body.empty() || reader.read_exact(body.data(), body.size(), false, err) == 1) {
                    const std::string rsp = "HTTP/1.1 200 OK\r\nContent-Type: application/x-xe-p4dx\r\nConnection: close\r\n\r\n";
                    (void)xe2::pd::detail::send_str(cfd, rsp);
                    (void)xe2::pd::detail::send_all(cfd, legacy_wire.data(), legacy_wire.size());
                }
            }
            ::shutdown(cfd, SHUT_RDWR);
            ::close(cfd);
        });
        while (!legacy_ready.load()) std::this_thread::yield();
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(legacy_port.load());
        const auto res = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(make_req(505u, 1u, model_hash, m4, ""));
        legacy_server.join();
        check("legacy close-delimited P4DX peer remains wire-compatible",
              res.ok && res.snapshot_sha256 == orig_sha && tensors_equal(res.snapshot, orig));
    }

    // 4d. A legacy close-delimited client still receives the raw, non-chunked P4DX stream.
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                return w.send_snapshot(orig, req.request_id, req.slot_epoch, /*max_kv_toks=*/31, /*max_st_bytes=*/777);
            });
        std::string err;
        check("legacy-mode server starts", srv.start(err));
        bool legacy_ok = false;
        try {
            std::string host, port;
            xe2::pd::detail::UniqueFd fd;
            const auto req = make_req(507u, 1u, model_hash, m4, "");
            const auto body = xe2::pd::detail::encode_pd_request(req);
            if (xe2::pd::detail::parse_peer_host_port(peer_of(srv.bound_port()), host, port) &&
                xe2::pd::detail::connect_with_timeout(host, port, 2000, 5000, fd, err)) {
                std::string hreq = "POST /v1/internal/pd_prefill HTTP/1.1\r\nHost: " + peer_of(srv.bound_port()) +
                    "\r\nContent-Type: application/x-xe-p4dx-request\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n";
                if (xe2::pd::detail::send_str(fd.get(), hreq) &&
                    xe2::pd::detail::send_all(fd.get(), body.data(), body.size())) {
                    std::vector<uint8_t> rsp;
                    uint8_t buf[4096];
                    for (;;) {
                        const ssize_t n = ::recv(fd.get(), buf, sizeof(buf), 0);
                        if (n > 0) rsp.insert(rsp.end(), buf, buf + n);
                        else break;
                    }
                    const std::string rsp_s(reinterpret_cast<const char*>(rsp.data()), rsp.size());
                    const size_t split = rsp_s.find("\r\n\r\n");
                    if (split != std::string::npos) {
                        const std::string head = rsp_s.substr(0, split);
                        const uint8_t* wire = rsp.data() + split + 4;
                        const size_t wire_len = rsp.size() - split - 4;
                        xe2::PdDecodeConsumer consumer(exp);
                        legacy_ok = head.find("200 OK") != std::string::npos &&
                                    head.find("Transfer-Encoding:") == std::string::npos &&
                                    consumer.ingest_stream({wire, wire_len}) == xe2::PdErrorCode::Ok &&
                                    tensors_equal(consumer.snapshot(), orig);
                    }
                }
            }
        } catch (...) {
            legacy_ok = false;
        }
        srv.stop();
        check("new server preserves legacy close-delimited client wire compatibility", legacy_ok);
    }

    // 4e. Production Qwen4 adapter path: copy-on-write blocks stream without a flattening copy.
    {
        PdAdapterMockEngine mock;
        const uint32_t adapter_hash = 0xADA97E01u;
        xe2::Q4RankSnapshot rs;
        rs.len = 17;
        rs.gdn_state_dtype = xe2::GdnStateDtype::F32;
        rs.ple_conv_ring = pattern_bytes(12, 1);
        rs.S_state.resize(2);
        rs.conv_ring.resize(2);
        rs.k_cache.resize(2);
        rs.v_cache.resize(2);
        rs.k_scale.resize(2);
        rs.v_scale.resize(2);
        rs.k_sink.resize(2);
        rs.v_sink.resize(2);
        rs.idx_raw_k_ring.resize(2);
        rs.idx_k_pool.resize(2);
        rs.S_state[0] = pattern_bytes(100, 2);
        rs.conv_ring[0] = pattern_bytes(40, 3);
        const auto kflat = pattern_bytes(102, 4);
        const auto vflat = pattern_bytes(102, 5);
        const auto poolflat = pattern_bytes(40, 6);
        const auto ksflat = pattern_bytes(34, 7);
        const auto vsflat = pattern_bytes(34, 8);
        rs.k_cache[1].assign_flat(kflat.data(), kflat.size(), 24);
        rs.v_cache[1].assign_flat(vflat.data(), vflat.size(), 24);
        rs.idx_k_pool[1].assign_flat(poolflat.data(), poolflat.size(), 16);
        rs.k_scale[1].assign_flat(ksflat.data(), ksflat.size(), 8);
        rs.v_scale[1].assign_flat(vsflat.data(), vsflat.size(), 8);
        rs.k_sink[1] = pattern_bytes(8, 9);
        rs.v_sink[1] = pattern_bytes(8, 10);
        rs.idx_raw_k_ring[1] = pattern_bytes(14, 11);

        const auto adapter_exp = xe2::pd::q4_make_pd_expected_model(mock, adapter_hash);
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, adapter_exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string& herr) {
                try {
                    const auto view = xe2::pd::q4_rank_snapshot_to_pd_view(mock, adapter_hash, rs, 321u);
                    if (!w.send_snapshot_view(view, req.request_id, req.slot_epoch,
                                              /*max_kv_toks=*/5, /*max_st_bytes=*/37)) {
                        herr = "P4DX scatter snapshot send failed";
                        return false;
                    }
                    return true;
                } catch (const std::exception& e) {
                    herr = e.what();
                    return false;
                }
            });
        std::string err;
        check("zero-copy adapter server starts", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        const auto res = xe2::pd::PdPrefillClient(ccfg, adapter_exp).request_prefill(
            make_req(506u, 1u, adapter_hash, xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8), ""));
        srv.stop();
        bool restored_ok = res.ok;
        if (restored_ok) {
            try {
                const auto restored = xe2::pd::q4_pd_to_rank_snapshot(mock, res.snapshot);
                restored_ok = restored.len == rs.len && restored.ple_conv_ring == rs.ple_conv_ring &&
                              restored.S_state[0] == rs.S_state[0] && restored.conv_ring[0] == rs.conv_ring[0] &&
                              restored.k_cache[1] == kflat && restored.v_cache[1] == vflat &&
                              restored.idx_k_pool[1] == poolflat && restored.k_scale[1] == ksflat &&
                              restored.v_scale[1] == vsflat && restored.k_sink[1] == rs.k_sink[1] &&
                              restored.v_sink[1] == rs.v_sink[1] && restored.idx_raw_k_ring[1] == rs.idx_raw_k_ring[1];
            } catch (...) {
                restored_ok = false;
            }
        }
        check("copy-on-write adapter scatter stream restores bit-exact rank snapshot", restored_ok);
    }

    // 5. Client-side fault injection: corrupt CRC32C, corrupt SHA-256, truncations, trailing byte, rogue hash/epoch
    auto run_fault_test = [&](const std::string& label, const std::vector<uint8_t>& raw_stream,
                              xe2::PdErrorCode want_err, uint64_t req_id = 42u, uint32_t epoch = 9u) {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest&, xe2::pd::PdFrameWriter& w, std::string&) {
                return w.send_raw_bytes(raw_stream);
            });
        std::string err;
        if (!srv.start(err)) { check(label + " (server start)", false); return; }
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        int commits = 0, aborts = 0;
        xe2::pd::PdPrefillSink sink;
        sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { ++commits; };
        sink.on_abort = [&](xe2::PdErrorCode, const std::string&) { ++aborts; };
        const auto res = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(make_req(req_id, epoch, model_hash, m4, ""), sink);
        srv.stop();
        check(label, !res.ok && res.pd_error == want_err && commits == 0 && aborts == 1);
    };

    const auto good_wire = xe2::PdPrefillProducer::emit_stream(orig, 42u, 9u, 64u, 2048u);
    {
        auto bad_crc = good_wire;
        bad_crc[sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillStart) + sizeof(xe2::PdHeader) + 28] ^= 0x40u;
        run_fault_test("mid-stream corrupted byte rejected by CRC32C before commit", bad_crc, xe2::PdErrorCode::CrcMismatch);
    }
    {
        auto bad_sha = good_wire;
        const size_t done_off = bad_sha.size() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone));
        bad_sha[bad_sha.size() - 1] ^= 0x01u;
        const uint32_t crc = xe2::xe_crc32c(bad_sha.data() + done_off + sizeof(xe2::PdHeader), sizeof(xe2::PdPrefillDone));
        for (int b = 0; b < 4; ++b) bad_sha[done_off + 24 + b] = (uint8_t)((crc >> (8 * b)) & 0xFFu);
        run_fault_test("tampered canonical SHA-256 rejected even with valid CRC32C", bad_sha, xe2::PdErrorCode::DigestMismatch);
    }
    {
        const std::vector<uint8_t> no_done(good_wire.begin(), good_wire.end() - (sizeof(xe2::PdHeader) + sizeof(xe2::PdPrefillDone)));
        run_fault_test("EOF before PrefillDone rejected (IncompleteSnapshot)", no_done, xe2::PdErrorCode::IncompleteSnapshot);
    }
    {
        const std::vector<uint8_t> mid_trunc(good_wire.begin(), good_wire.begin() + 200);
        run_fault_test("mid-frame truncated socket EOF rejected (TruncatedFrame)", mid_trunc, xe2::PdErrorCode::TruncatedFrame);
    }
    {
        auto trail = good_wire;
        trail.push_back(0xAAu);
        run_fault_test("trailing garbage after PrefillDone rejected", trail, xe2::PdErrorCode::UnexpectedSequence);
    }
    {
        auto wrong_ep = xe2::PdPrefillProducer::emit_stream(orig, 42u, 10u, 64u, 2048u);
        run_fault_test("slot_epoch mismatch from peer rejected", wrong_ep, xe2::PdErrorCode::RequestIdMismatch);
    }
    {
        auto bad_snap = orig;
        bad_snap.meta.model_hash32 ^= 0xFFu;
        run_fault_test("model_hash32 mismatch in PrefillStart rejected by client",
                       xe2::PdPrefillProducer::emit_stream(bad_snap, 42u, 9u, 64u, 2048u), xe2::PdErrorCode::ModelHashMismatch);
    }
    {
        auto bad_gdn_snap = make_snapshot(model_hash, 129, m4, xe2::PdStateDtype::Bf16);
        run_fault_test("gdn_state_dtype mismatch in StateChunk rejected by client",
                       xe2::PdPrefillProducer::emit_stream(bad_gdn_snap, 42u, 9u, 64u, 2048u), xe2::PdErrorCode::InvalidField);
    }

    // 6. Clean stop() teardown under concurrent in-flight requests
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.max_concurrent_workers = 8;
        std::atomic<int> in_handler{0};
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                in_handler.fetch_add(1);
                const auto start_pay = xe2::pd_serialize_prefill_start(orig.meta);
                if (!w.send_frame(xe2::PdMsgType::PrefillStart, req.request_id, req.slot_epoch, xe2::kPdFlagKv, start_pay))
                    return false;
                while (!w.cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                return false;
            });
        std::string err;
        check("concurrent teardown server started", srv.start(err));
        std::vector<std::thread> clients;
        std::atomic<int> commits{0}, failed{0};
        for (int i = 0; i < 4; ++i) {
            clients.emplace_back([&, i] {
                xe2::pd::PdDisaggConfig ccfg;
                ccfg.role = xe2::pd::PdRole::Decode;
                ccfg.prefill_peer = peer_of(srv.bound_port());
                ccfg.io_timeout_ms = 5000;
                xe2::pd::PdPrefillSink sink;
                sink.on_commit = [&](const xe2::PdSnapshot&, uint32_t) { commits.fetch_add(1); };
                const auto r = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(
                    make_req(1000u + (uint64_t)i, 1u, model_hash, m4, ""), sink);
                if (!r.ok) failed.fetch_add(1);
            });
        }
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (in_handler.load() < 4 && std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto t_stop = std::chrono::steady_clock::now();
        srv.stop();
        const double stop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop).count();
        for (auto& t : clients) t.join();
        check("clean stop() teardown under 4 concurrent streams (< 2000 ms, 0 commits)",
              in_handler.load() == 4 && !srv.running() && stop_ms < 2000.0 && commits.load() == 0 && failed.load() == 4);
    }

    // 7. Worker completion racing server stop: the worker itself uses the production
    // request_stop seam, finishes, and the accept loop must never admit another client.
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.io_timeout_ms = 1000;
        // The second client connects into the listen backlog while the first handler is
        // still parked. The handler then requests stop and completes, so the accept loop
        // picks the queued connection up exactly while shutdown is in flight: the admission
        // gate must close it without ever spawning a second worker.
        xe2::pd::PdPrefillWorkerServer* srv_ptr = nullptr;
        std::atomic<int> handler_calls{0};
        std::latch handler_parked(1), release_handler(1);
        xe2::pd::PdPrefillWorkerServer srv(scfg, exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) {
                handler_calls.fetch_add(1, std::memory_order_relaxed);
                handler_parked.count_down();
                release_handler.wait();
                srv_ptr->request_stop();
                return w.send_snapshot(orig, req.request_id, req.slot_epoch);
            });
        srv_ptr = &srv;
        std::string err;
        check("overlap stop server started", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());
        ccfg.io_timeout_ms = 1000;
        auto first_future = std::async(std::launch::async, [&] {
            return xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(
                make_req(3001u, 1u, model_hash, m4, ""));
        });
        handler_parked.wait();
        // Queue the second connection in the accept backlog before the stop race begins.
        const int raw = ::socket(AF_INET, SOCK_STREAM, 0);
        check("raw overlap socket created", raw >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)srv.bound_port());
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const bool connected = ::connect(raw, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
        check("second connection queued in accept backlog before stop", connected);
        release_handler.count_down();
        const auto first = first_future.get();
        (void)first;
        srv.stop();
        const auto stopped_at = std::chrono::steady_clock::now();
        if (raw >= 0) ::close(raw);
        const auto second = xe2::pd::PdPrefillClient(ccfg, exp).request_prefill(
            make_req(3002u, 1u, model_hash, m4, ""));
        const double retry_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stopped_at).count();
        check("worker completion overlapping request_stop joins and admits no second request",
              handler_calls.load(std::memory_order_relaxed) == 1 && !srv.running() &&
              !second.ok && retry_ms < 2000.0);
    }

    // 10. Pre-200 vocab bounds check (HTTP 400) + asymmetric k8v4 expected_v_dtype check
    {
        xe2::pd::PdDisaggConfig scfg;
        scfg.role = xe2::pd::PdRole::Prefill;
        scfg.bind_host = "127.0.0.1";
        scfg.bind_port = 0;
        scfg.vocab_size = 1024;
        auto asym_exp = exp;
        asym_exp.kv_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int8);
        asym_exp.expected_v_dtype = xe2::q4_kv_quant_wire(xe2::Q4KvQuant::Int4);
        std::atomic<int> handler_calls{0};
        xe2::pd::PdPrefillWorkerServer srv(
            scfg, asym_exp,
            [&](const xe2::pd::PdPrefillRequest& req, xe2::pd::PdFrameWriter& w, std::string&) -> bool {
                handler_calls.fetch_add(1);
                auto snap = orig;
                snap.meta.kv_dtype = asym_exp.kv_dtype;
                for (auto& t : snap.kv_tensors) {
                    t.fmt = (t.kind == static_cast<uint32_t>(xe2::PdKvKind::V))
                                ? asym_exp.expected_v_dtype : asym_exp.kv_dtype;
                }
                return w.send_snapshot(snap, req.request_id, req.slot_epoch);
            });
        std::string err;
        check("vocab-bounded asymmetric server started", srv.start(err));
        xe2::pd::PdDisaggConfig ccfg;
        ccfg.role = xe2::pd::PdRole::Decode;
        ccfg.prefill_peer = peer_of(srv.bound_port());

        auto bad_req = make_req(2001u, 1u, model_hash, asym_exp.kv_dtype, "");
        bad_req.prompt_ids = {1, 1024}; // >= vocab_size (1024)
        const auto bad_r = xe2::pd::PdPrefillClient(ccfg, asym_exp).request_prefill(bad_req);
        check("out-of-range prompt token rejected with HTTP 400 before handler",
              !bad_r.ok && bad_r.http_status == 400 && handler_calls.load() == 0);

        auto ok_req = make_req(2002u, 1u, model_hash, asym_exp.kv_dtype, "");
        ok_req.prompt_ids = {1, 1023};
        const auto ok_r = xe2::pd::PdPrefillClient(ccfg, asym_exp).request_prefill(ok_req);
        check("asymmetric k8v4 (K=Int8, V=Int4) snapshot verified end-to-end",
              ok_r.ok && ok_r.http_status == 200 && handler_calls.load() == 1);
    }

    if (g_failed) {
        std::printf("\n%d CHECK(S) FAILED\n", g_failed);
        return 1;
    }
    std::printf("\nALL P4DX HTTP BRIDGE CHECKS PASSED!\n");
    return 0;
}
