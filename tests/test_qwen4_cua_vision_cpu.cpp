// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for FlashCUA / computer-use optimizations:
//   1. Sparse M-RoPE planning (compute_mrope_positions_sparse) parity & fail-closed bounds
//   2. SpatialPatchCache pure helpers (dirty extraction, halo expansion, drift-guard policy)
//   3. Binary XEF1 frame wire validation, FrameIngestStore async/sync + AF_UNIX round-trip
//   4. FlashCUA RIL structured-output DFA grammar (guillemet & ascii, GPU bitmask, jump-forward)

#include "frame_ingest.hpp"
#include "json_mini.hpp"
#include "qwen4_spatial_patch_cache.hpp"
#include "qwen4_vision.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void test_sparse_mrope() {
    constexpr int32_t kImgTok = 248056;
    // Dense 8x12 patch grid -> 4x6 = 24 merged tiles.
    std::vector<int32_t> dense_prompt = {10, 11};
    dense_prompt.insert(dense_prompt.end(), 24, kImgTok);
    dense_prompt.push_back(12);
    dense_prompt.push_back(13);

    xe2::Qwen4MRoPEPlan dense_plan, sparse_all_plan;
    std::string err;
    check(xe2::vision::compute_mrope_positions(dense_prompt, {{8, 12}}, dense_plan, err, kImgTok, 2),
          "dense compute_mrope_positions succeeds");

    std::vector<int32_t> all_tiles(24);
    std::iota(all_tiles.begin(), all_tiles.end(), 0);
    check(xe2::vision::compute_mrope_positions_sparse(dense_prompt, {{8, 12}}, {all_tiles},
                                                      sparse_all_plan, err, kImgTok, 2),
          "sparse compute_mrope_positions with all 24 tiles succeeds");
    check(dense_plan.pos_t == sparse_all_plan.pos_t &&
          dense_plan.pos_h == sparse_all_plan.pos_h &&
          dense_plan.pos_w == sparse_all_plan.pos_w &&
          dense_plan.mrope_delta == sparse_all_plan.mrope_delta,
          "sparse all-tiles M-RoPE matches dense bit-for-bit");

    // Sparse 3-tile subset: tiles {0 (r=0,c=0), 7 (r=1,c=1), 23 (r=3,c=5)}
    std::vector<int32_t> sparse_prompt = {10, 11, kImgTok, kImgTok, kImgTok, 12, 13};
    xe2::Qwen4MRoPEPlan sp;
    check(xe2::vision::compute_mrope_positions_sparse(sparse_prompt, {{8, 12}}, {{0, 7, 23}}, sp, err, kImgTok, 2),
          "sparse 3-tile M-RoPE succeeds");
    // Text prefix occupies pos 0, 1; image starts at current_pos = 2; max(llm_h=4, llm_w=6) = 6 -> next text at 8, 9
    check(sp.pos_t[2] == 2 && sp.pos_h[2] == 2 && sp.pos_w[2] == 2, "tile 0 -> (2,2,2)");
    check(sp.pos_t[3] == 2 && sp.pos_h[3] == 3 && sp.pos_w[3] == 3, "tile 7 -> (2,3,3)");
    check(sp.pos_t[4] == 2 && sp.pos_h[4] == 5 && sp.pos_w[4] == 7, "tile 23 -> (2,5,7)");
    check(sp.pos_t[5] == 8 && sp.pos_h[5] == 8 && sp.pos_w[5] == 8, "post-image text preserves full-frame stride (8)");
    check(sp.pos_t[6] == 9 && sp.mrope_delta == (9 + 1 - 7), "mrope_delta matches post-image max_pos");

    // Fail-closed: out-of-range tile ID
    check(!xe2::vision::compute_mrope_positions_sparse(sparse_prompt, {{8, 12}}, {{0, 7, 24}}, sp, err, kImgTok, 2),
          "sparse M-RoPE rejects out-of-range tile ID");
    // Fail-closed: mismatched pad count
    check(!xe2::vision::compute_mrope_positions_sparse(sparse_prompt, {{8, 12}}, {{0, 7}}, sp, err, kImgTok, 2),
          "sparse M-RoPE rejects pad count mismatch");
}

void test_spatial_patch_helpers() {
    std::vector<uint8_t> mask(6 * 4, 0); // 4 rows x 6 cols = 24 tiles
    mask[0] = 1;  // corner (0,0)
    mask[14] = 1; // interior (2,2)
    auto dirty = xe2::spatial::extract_dirty_tile_ids(mask);
    check(dirty.size() == 2 && dirty[0] == 0 && dirty[1] == 14, "extract_dirty_tile_ids exact");

    auto halo0 = xe2::spatial::expand_tile_halo(dirty, 4, 6, 0);
    check(halo0 == dirty, "halo radius 0 returns exact dirty IDs");

    auto halo1 = xe2::spatial::expand_tile_halo(dirty, 4, 6, 1);
    // (0,0) covers 2x2 = 4 tiles: 0,1,6,7; (2,2) covers 3x3 = 9 tiles: 7,8,9,13,14,15,19,20,21.
    // Overlap at tile 7 -> 4 + 9 - 1 = 12 unique sorted tiles!
    check(halo1.size() == 12 && std::is_sorted(halo1.begin(), halo1.end()),
          "halo radius 1 deduplicates overlap and preserves sorted order");

    xe2::SpatialPatchPolicy pol;
    pol.sparse_vit_max_ratio = 0.25;
    pol.max_turns_before_refresh = 16;
    check(xe2::spatial::decide_refresh_mode(2040, 0, 0, 0, false, false, pol) == xe2::SpatialRefreshMode::FullRefresh,
          "no prior frame -> FullRefresh");
    check(xe2::spatial::decide_refresh_mode(2040, 0, 0, 3, true, false, pol) == xe2::SpatialRefreshMode::StaticAnchor,
          "0 dirty tiles -> StaticAnchor");
    check(xe2::spatial::decide_refresh_mode(2040, 40, 120, 3, true, false, pol) == xe2::SpatialRefreshMode::SparseVit,
          "localized motion (120/2040 <= 25%) -> SparseVit");
    check(xe2::spatial::decide_refresh_mode(2040, 400, 600, 3, true, false, pol) == xe2::SpatialRefreshMode::FullRefresh,
          "large motion (600/2040 > 25%) -> FullRefresh");
    check(xe2::spatial::decide_refresh_mode(2040, 1, 9, 16, true, false, pol) == xe2::SpatialRefreshMode::FullRefresh,
          "drift guard (turns >= max_turns_before_refresh) -> FullRefresh");
    check(xe2::spatial::decide_refresh_mode(2040, 1, 9, 1, true, true, pol) == xe2::SpatialRefreshMode::FullRefresh,
          "force_full_refresh -> FullRefresh");

    // Raw-frame validation: the HTTP ingest path passes header width/height/stride with an arbitrary body,
    // so a short payload must fail before any encoder/cache copy reads height * stride bytes.
    int eff = 0;
    std::string rerr;
    check(xe2::spatial::validate_raw_frame_payload(64, 32, 64 * 4, xe2::RawPixelFormat::Bgrx32, 64 * 32 * 4, eff, rerr) &&
              eff == 64 * 4,
          "raw frame payload validation accepts exact pixel bytes");
    check(xe2::spatial::validate_raw_frame_payload(64, 32, 0, xe2::RawPixelFormat::Rgb24, 64 * 32 * 3, eff, rerr) &&
              eff == 64 * 3,
          "raw frame payload validation derives tightly packed stride from width and format");
    check(!xe2::spatial::validate_raw_frame_payload(64, 32, 64 * 4, xe2::RawPixelFormat::Bgrx32, 64 * 32 * 4 - 1, eff, rerr),
          "raw frame payload validation rejects a truncated payload");
    check(!xe2::spatial::validate_raw_frame_payload(64, 32, 64 * 4, xe2::RawPixelFormat::Bgrx32, 0, eff, rerr),
          "raw frame payload validation rejects an empty payload");
    check(!xe2::spatial::validate_raw_frame_payload(64, 32, 128, xe2::RawPixelFormat::Bgrx32, 64 * 32 * 4, eff, rerr),
          "raw frame payload validation rejects a stride smaller than one row");
    check(!xe2::spatial::validate_raw_frame_payload(0, 32, 0, xe2::RawPixelFormat::Rgb24, 64 * 32 * 3, eff, rerr),
          "raw frame payload validation rejects zero width");
    check(!xe2::spatial::validate_raw_frame_payload(64, 32, std::numeric_limits<int>::max(),
                                                    xe2::RawPixelFormat::Bgrx32, 64 * 32 * 4, eff, rerr),
          "raw frame payload validation rejects an oversized stride without multiplication overflow");
}

void test_frame_ingest_and_unix_socket() {
    std::string fid;
    check(xe2::frame_wire::parse_frame_uri("xe-frame://f_42", fid) && fid == "f_42", "parse_frame_uri valid");
    check(!xe2::frame_wire::parse_frame_uri("data:image/png;base64,abc", fid), "parse_frame_uri ignores data URI");
    check(!xe2::frame_wire::parse_frame_uri("xe-frame://", fid), "parse_frame_uri rejects empty id");

    xe2::FrameWireHeader hdr{};
    std::memcpy(hdr.magic, "XEF1", 4);
    hdr.op = xe2::frame_wire::kOpIngestRaw;
    hdr.flags = xe2::frame_wire::kFlagSparseDelta;
    hdr.width = 64;
    hdr.height = 32;
    hdr.stride_bytes = 64 * 4;
    hdr.pixel_fmt = 2; // BGRX32
    hdr.session_len = 4;
    hdr.payload_bytes = 64 * 32 * 4;
    std::string err;
    check(xe2::frame_wire::validate_header(hdr, err), "validate_header accepts valid XEF1 raw frame");

    xe2::FrameWireHeader bad = hdr;
    bad.magic[0] = 'Z';
    check(!xe2::frame_wire::validate_header(bad, err), "validate_header rejects bad magic");
    bad = hdr;
    bad.payload_bytes -= 1;
    check(!xe2::frame_wire::validate_header(bad, err), "validate_header rejects truncated payload");

    int dropped_count = 0;
    xe2::FrameIngestStore store(
        [](const xe2::FrameIngestJobSpec& spec, xe2::SpatialIngestResult& out, std::string&) -> bool {
            out.grid_h = spec.height / 16;
            out.grid_w = spec.width / 16;
            out.full_tokens = (out.grid_h / 2) * (out.grid_w / 2);
            out.sparse = spec.sparse_delta && out.full_tokens > 1;
            out.sparse_tile_ids = out.sparse ? std::vector<int32_t>{0} : std::vector<int32_t>{};
            out.num_tokens = out.sparse ? 1 : out.full_tokens;
            out.embeds_bf16 = std::make_shared<std::vector<uint16_t>>((size_t)out.num_tokens * 2048u, 0x3C00);
            out.digest = xe2::sha256_bytes(spec.payload);
            return true;
        },
        [&](const std::string&) { ++dropped_count; },
        /*max_frames=*/4);

    // Async submit + resolve
    xe2::FrameIngestJobSpec job;
    job.is_raw = true;
    job.session_id = "s1";
    job.width = 64;
    job.height = 32;
    job.stride_bytes = 64 * 4;
    job.fmt = xe2::RawPixelFormat::Bgrx32;
    job.sparse_delta = true;
    job.payload.assign(64 * 32 * 4, 42);
    const std::string f_async = store.submit(job, /*async=*/true);
    xe2::IngestedFrame resolved;
    check(store.resolve(f_async, resolved, err) && resolved.ok && resolved.sparse && resolved.num_tokens == 1,
          "FrameIngestStore async submit + resolve succeeds");

#ifndef _WIN32
    const std::string sock_path = "/tmp/xe_serve_test_xef1_" + std::to_string((long)::getpid()) + ".sock";
    xe2::FrameUnixSocketServer srv(sock_path, store);
    check(srv.start(err), "FrameUnixSocketServer starts on AF_UNIX");

    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    check(fd >= 0 && ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "AF_UNIX client connects to FrameUnixSocketServer");
    if (fd >= 0) {
        const std::string sid = "desk";
        std::vector<uint8_t> pix(64 * 32 * 4, 7);
        bool sent = ::send(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr) &&
                    ::send(fd, sid.data(), sid.size(), 0) == (ssize_t)sid.size() &&
                    ::send(fd, pix.data(), pix.size(), 0) == (ssize_t)pix.size();
        uint32_t rlen = 0;
        bool got_len = sent && (::recv(fd, &rlen, sizeof(rlen), MSG_WAITALL) == (ssize_t)sizeof(rlen));
        std::string rjson(rlen, '\0');
        bool got_body = got_len && rlen > 0 && rlen < 4096 &&
                        (::recv(fd, rjson.data(), rlen, MSG_WAITALL) == (ssize_t)rlen);
        check(got_body && rjson.find("\"ok\":true") != std::string::npos &&
              rjson.find("\"uri\":\"xe-frame://f_") != std::string::npos,
              "XEF1 INGEST_RAW returns valid JSON with xe-frame:// URI");

        // OP_DROP_SESSION on same persistent socket
        xe2::FrameWireHeader dhdr{};
        std::memcpy(dhdr.magic, "XEF1", 4);
        dhdr.op = xe2::frame_wire::kOpDropSession;
        dhdr.session_len = 4;
        dhdr.payload_bytes = 0;
        bool dsent = ::send(fd, &dhdr, sizeof(dhdr), 0) == (ssize_t)sizeof(dhdr) &&
                     ::send(fd, sid.data(), sid.size(), 0) == (ssize_t)sid.size();
        uint32_t dlen = 0;
        bool dgot = dsent && (::recv(fd, &dlen, sizeof(dlen), MSG_WAITALL) == (ssize_t)sizeof(dlen));
        std::string djson(dlen, '\0');
        dgot = dgot && dlen > 0 && (::recv(fd, djson.data(), dlen, MSG_WAITALL) == (ssize_t)dlen);
        check(dgot && djson.find("\"dropped\":true") != std::string::npos && dropped_count == 1,
              "XEF1 OP_DROP_SESSION pipelined on same socket works");
        ::close(fd);
    }
    srv.stop();
#endif
}

std::filesystem::path write_min_ril_tokenizer_dir() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe_serve_test_ril_tok_" + std::to_string((long)::getpid()));
    std::filesystem::create_directories(dir);
    // Include full printable ASCII + GPT-2 byte-level BPE pieces for guillemets « » and RIL verbs.
    std::vector<std::string> toks = {
        "\xc3\x82\xc2\xab", "\xc3\x82\xc2\xbb",
        "\xc3\x82", "\xc2\xab", "\xc2\xbb",
        "click", "double_click", "right_click", "drag", "scroll",
        "type", "key", "wait", "done", "fail",
        "\xc4\xa0", "\xc4\x8a"
    };
    for (int c = 33; c <= 126; ++c) {
        toks.emplace_back(1, static_cast<char>(c));
    }
    std::string vocab = "{";
    int id = 0;
    auto add_tok = [&](const std::string& t) {
        if (id > 0) vocab += ",";
        std::string esc;
        for (unsigned char c : t) {
            if (c == '"') esc += "\\\"";
            else if (c == '\\') esc += "\\\\";
            else esc.push_back((char)c);
        }
        vocab += "\"" + esc + "\":" + std::to_string(id++);
    };
    for (const auto& t : toks) add_tok(t);
    const int eos_id = id;
    vocab += "}";
    std::string json = "{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab +
                       ",\"merges\":[\"\xc3\x82 \xc2\xab\",\"\xc3\x82 \xc2\xbb\"]},"
                       "\"added_tokens\":[{\"id\":" + std::to_string(eos_id) +
                       ",\"content\":\"<|endoftext|>\",\"special\":true}]}";
    std::ofstream out(dir / "tokenizer.json");
    out << json;
    return dir;
}

void test_ril_grammar() {
    const auto tok_dir = write_min_ril_tokenizer_dir();
    Tokenizer tok;
    const bool loaded = tok.load(tok_dir.string());
    std::filesystem::remove_all(tok_dir);
    check(loaded, "load synthetic RIL BPE tokenizer");

    auto vocab = xe2::build_structured_vocabulary(tok);
    const std::set<int> eos = {static_cast<int>(tok.vocab_size() - 1)};

    // 1. Default guillemet RIL
    JsonVal body = JsonParser::parse("{\"response_format\":{\"type\":\"ril\"}}");
    auto spec = xe2::parse_response_format(body);
    check(spec.mode == xe2::StructuredConstraintSpec::Mode::Ril && spec.grammar != nullptr,
          "parse_response_format parses type=ril");

    auto accepts_whole = [&](const xe2::StructuredConstraintSpec& sp, const std::string& text) -> bool {
        xe2::StructuredOutput so(sp, tok, vocab, false);
        if (!so.prefix_is_valid(text)) return false;
        // Feed token-by-token via mask check
        auto ids = tok.encode(text, false);
        std::vector<float> logits(tok.vocab_size(), 0.0f);
        for (int id : ids) {
            std::fill(logits.begin(), logits.end(), 1.0f);
            so.mask(logits.data(), (int)logits.size(), eos);
            if (!std::isfinite(logits[(size_t)id])) return false;
            so.accept(id);
        }
        return so.complete();
    };

    check(accepts_whole(spec, "\xc2\xab" "click!511,413" "\xc2\xbb"), "RIL accepts «click!511,413»");
    check(accepts_whole(spec, "\xc2\xab" "double_click!0,999" "\xc2\xbb"), "RIL accepts «double_click!0,999»");
    check(accepts_whole(spec, "\xc2\xab" "drag!10,20,300,400" "\xc2\xbb"), "RIL accepts «drag!10,20,300,400»");
    check(accepts_whole(spec, "\xc2\xab" "scroll!511,413,-3" "\xc2\xbb"), "RIL accepts «scroll!511,413,-3»");
    check(accepts_whole(spec, "\xc2\xab" "type!\"Hello\"" "\xc2\xbb"), "RIL accepts «type!\"Hello\"»");
    check(accepts_whole(spec, "\xc2\xab" "wait!500" "\xc2\xbb"), "RIL accepts «wait!500»");
    check(accepts_whole(spec, "\xc2\xab" "noop!" "\xc2\xbb"), "RIL accepts «noop!»");
    check(accepts_whole(spec, "\xc2\xab" "done!" "\xc2\xbb"), "RIL accepts «done!»");
    check(accepts_whole(spec, "\xc2\xab" "done!\"ok\"" "\xc2\xbb"), "RIL accepts «done!\"ok\"»");

    // Inline '>' chaining for multi-action guillemet RIL
    JsonVal body_chain = JsonParser::parse("{\"response_format\":{\"type\":\"ril\",\"max_actions\":4}}");
    auto spec_chain = xe2::parse_response_format(body_chain);
    check(accepts_whole(spec_chain, "\xc2\xab" "click!10,20>type!\"Hi\">key!\"Return\"" "\xc2\xbb"),
          "RIL accepts inline '>' chained multi-action");
    check(accepts_whole(spec_chain, "\xc2\xab" "click!10,20" "\xc2\xbb" "\xc2\xab" "type!\"Hi\"" "\xc2\xbb"),
          "RIL accepts adjacent multi-action blocks");

    // Reject invalid strings
    check(!accepts_whole(spec, "\xc2\xab" "click!01,2" "\xc2\xbb"), "RIL rejects leading zero coordinate");
    check(!accepts_whole(spec, "\xc2\xab" "click!511" "\xc2\xbb"), "RIL rejects missing y coordinate");
    check(!accepts_whole(spec, "\xc2\xab" "bogus!1,2" "\xc2\xbb"), "RIL rejects unknown action verb");
    check(!accepts_whole(spec, "{\"a\":\"click\"}"), "RIL rejects JSON object");

    // Check Zero-D2H GPU bitmask & Agentic Turbo forced-run jump-forward
    {
        xe2::StructuredOutput so(spec, tok, vocab, false);
        auto view = so.prepare_gpu_bitmask(eos, -1, (int)tok.vocab_size());
        check(view.kind == xe2::GrammarGpuMaskView::Kind::ForcedSingle ||
              view.kind == xe2::GrammarGpuMaskView::Kind::Bitmask,
              "RIL initial GPU mask is ForcedSingle or Bitmask");
        // After «click, the '!' delimiter is uniquely forced -> Agentic Turbo jump-forward!
        for (int id : tok.encode("\xc2\xab" "click", false)) so.accept(id);
        auto forced = so.probe_forced_run(4, eos);
        check(forced.size() == 1 && tok.decode_token_raw(forced[0]) == "!",
              "RIL Agentic Turbo forces '!' delimiter after «click");
    }

    // 2. ASCII delimiter + multi-action
    JsonVal body_ascii = JsonParser::parse("{\"response_format\":{\"type\":\"ril\",\"delimiter\":\"ascii\",\"max_actions\":2}}");
    auto spec_ascii = xe2::parse_response_format(body_ascii);
    {
        xe2::StructuredOutput so(spec_ascii, tok, vocab, false);
        auto forced = so.probe_forced_run(4, eos);
        check(forced.size() == 1 && tok.decode_token_raw(forced[0]) == "<",
              "ASCII RIL Agentic Turbo forces opening '<' on step 0");
    }
    check(accepts_whole(spec_ascii, "<click!10,20> <type!\"Hi\">"), "ASCII RIL multi-action accepted");
    check(!accepts_whole(spec_ascii, "<click!10,20> <wait!5> <done!>"), "ASCII RIL enforces max_actions=2");

    // 3. Fail-closed invalid RIL options
    bool threw = false;
    try { (void)xe2::parse_response_format(JsonParser::parse("{\"response_format\":{\"type\":\"ril\",\"max_actions\":0}}")); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "RIL rejects max_actions=0 fail-closed");

    threw = false;
    try { (void)xe2::parse_response_format(JsonParser::parse("{\"response_format\":{\"type\":\"ril\",\"delimiter\":\"weird\"}}")); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "RIL rejects unknown delimiter fail-closed");
}

} // namespace

int main() {
    test_sparse_mrope();
    test_spatial_patch_helpers();
    test_frame_ingest_and_unix_socket();
    test_ril_grammar();
    std::printf("[test_qwen4_cua_vision_cpu] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
