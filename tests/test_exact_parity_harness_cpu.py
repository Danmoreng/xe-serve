#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free unit tests for tests/xe_exact_parity_harness.py."""

from __future__ import annotations

import http.server
import io
import json
import sys
import tempfile
import threading
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import xe_exact_parity_harness as harness  # noqa: E402


def _make_record(
    *,
    reasoning: str = "step 1",
    content: str = "final answer",
    completion_tokens: int = 128,
    finish_reason: str = "stop",
    cached_tokens: int = 0,
    prompt_tokens: int = 65,
    http_status: int = 200,
    error: str | None = None,
) -> harness.CompletionRecord:
    return harness.CompletionRecord(
        reasoning_content=reasoning,
        content=content,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        cached_tokens=cached_tokens,
        prompt_tokens=prompt_tokens,
        elapsed_ms=12.5,
        http_status=http_status,
        error=error,
    )


def test_all_11_family_presets() -> None:
    expected = (
        "muse",
        "qwen4",
        "nemochonk",
        "lfm3",
        "gemma4",
        "qwen38",
        "dsv41",
        "glm53",
        "nemotronh",
        "llama",
        "hy41",
    )
    assert len(harness.FAMILY_PRESETS) == 11
    assert set(harness.FAMILY_PRESETS.keys()) == set(expected)

    for name in expected:
        p = harness.FAMILY_PRESETS[name]
        assert p.name == name
        assert p.display_name
        assert p.sampling.temperature > 0.0, f"{name} must have real T > 0 sampling preset"
        assert 0.0 < p.sampling.top_p <= 1.0, f"{name} invalid top_p"
        assert p.sampling.top_k >= 0, f"{name} invalid top_k"
        assert 0.0 <= p.sampling.min_p < 1.0, f"{name} invalid min_p"
        assert "--no-graph" in p.no_graph_flags
        assert p.no_graph_env.get("XE_NO_GRAPH") == "1"

    # Exact model-card & rollback spot checks
    muse = harness.FAMILY_PRESETS["muse"]
    assert (muse.sampling.temperature, muse.sampling.top_p, muse.sampling.top_k) == (1.0, 0.95, 64)
    assert muse.serial_rollback_env.get("XE_MUSE_DFLASH_SERIAL") == "1"
    assert muse.keep_drafter_in_serial is True
    assert muse.no_graph_env.get("XE_MUSE_NO_GRAPH") == "1"
    assert muse.supports_thinking is True
    assert muse.supports_tp2 is True

    qwen4 = harness.FAMILY_PRESETS["qwen4"]
    assert (qwen4.sampling.temperature, qwen4.sampling.top_p, qwen4.sampling.top_k) == (1.0, 0.95, 20)
    assert "--mtp-k" in qwen4.serial_rollback_flags and "0" in qwen4.serial_rollback_flags

    nc = harness.FAMILY_PRESETS["nemochonk"]
    assert (nc.sampling.temperature, nc.sampling.top_p, nc.sampling.top_k, nc.sampling.min_p) == (1.0, 1.0, 0, 0.005)

    lfm3 = harness.FAMILY_PRESETS["lfm3"]
    assert lfm3.supports_thinking is False
    assert (lfm3.sampling.temperature, lfm3.sampling.top_p, lfm3.sampling.top_k) == (0.1, 0.95, 50)

    llama = harness.FAMILY_PRESETS["llama"]
    assert llama.supports_thinking is False
    assert (llama.sampling.temperature, llama.sampling.top_p) == (0.6, 0.9)

    hy41 = harness.FAMILY_PRESETS["hy41"]
    assert hy41.serial_rollback_env.get("XE_HY41_NO_DFLY") == "1"
    assert hy41.keep_drafter_in_serial is True


def test_20_case_adversarial_prompt_bank() -> None:
    bank = harness.ADVERSARIAL_PROMPT_BANK
    assert len(bank) >= 20
    assert len({c.case_id for c in bank}) == len(bank)

    greedy = [c for c in bank if c.mode == "greedy"]
    sampled = [c for c in bank if c.mode == "sampled"]
    assert len(greedy) >= 9
    assert len(sampled) >= 11

    sampled_seeds = {c.seed for c in sampled}
    assert len(sampled_seeds) >= 4
    assert {42, 43, 137, 2026}.issubset(sampled_seeds)

    for c in bank:
        assert 96 <= c.max_tokens <= 256, f"{c.case_id}: max_tokens={c.max_tokens} outside 96..256"
        assert len(c.prompt.strip()) >= 80, f"{c.case_id}: prompt too short"

    tile_targets = {c.tile_offset_target for c in bank if c.tile_offset_target is not None}
    assert {0, 1, 7, 15}.issubset(tile_targets), f"missing tile offsets: {tile_targets}"

    # Verify Danmoreng long-horizon domains are covered
    joined = "\n".join(c.prompt.lower() for c in bank)
    for kw in ("mpmc", "lru", "csv", "typescript", "b-tree", "sql", "bash", "prime", "garbage collection"):
        assert kw in joined, f"missing adversarial domain keyword: {kw}"

    # Quick vs full selection
    quick = harness.select_cases(quick=True)
    full = harness.select_cases(quick=False)
    assert len(quick) == 8
    assert len(full) == len(bank)
    assert len([c for c in quick if c.mode == "greedy"]) == 4
    assert len([c for c in quick if c.mode == "sampled"]) == 4
    assert {c.tile_offset_target for c in quick if c.tile_offset_target is not None} == {0, 1, 7, 15}

    overridden = harness.select_cases(quick=True, max_tokens_override=128)
    assert all(c.max_tokens == 128 for c in overridden)


def test_strict_5_field_comparison_and_anti_vacuous() -> None:
    case = harness.ADVERSARIAL_PROMPT_BANK[0]

    # 1. Exact 5-field match passes
    r_ok = harness.compare_completions(case, "spec_vs_serial", True, _make_record(), _make_record())
    assert r_ok.passed is True
    assert r_ok.failure_reasons == []
    assert r_ok.reasoning_diff is None
    assert r_ok.content_diff is None

    # 2. Separate reasoning_content divergence detection (content identical!)
    r_reas = harness.compare_completions(
        case,
        "spec_vs_serial",
        True,
        _make_record(reasoning="alpha beta gamma delta", content="same"),
        _make_record(reasoning="alpha beta GAMMA delta", content="same"),
    )
    assert r_reas.passed is False
    assert r_reas.reasoning_diff is not None
    assert r_reas.reasoning_diff["index"] == 11
    assert "GAMMA" in r_reas.reasoning_diff["cand_snippet"]
    assert r_reas.content_diff is None
    assert any("reasoning_content_diff@char_11" in x for x in r_reas.failure_reasons)

    # 3. Separate content divergence detection at char 414 (Danmoreng PR #462 shape!)
    prefix = "x" * 414
    r_cont = harness.compare_completions(
        case,
        "spec_vs_serial",
        False,
        _make_record(reasoning="", content=prefix + "const a = 1;"),
        _make_record(reasoning="", content=prefix + "let a = 1;"),
    )
    assert r_cont.passed is False
    assert r_cont.reasoning_diff is None
    assert r_cont.content_diff is not None
    assert r_cont.content_diff["index"] == 414
    assert len(r_cont.content_diff["ref_snippet"]) <= 40
    assert "const" in r_cont.content_diff["ref_snippet"]
    assert "let" in r_cont.content_diff["cand_snippet"]

    # 4. Anti-concatenation check: same reasoning+content string, shifted boundary -> MUST FAIL!
    r_split = harness.compare_completions(
        case,
        "spec_vs_serial",
        True,
        _make_record(reasoning="hello ", content="world"),
        _make_record(reasoning="hello", content=" world"),
    )
    assert r_split.passed is False
    assert r_split.reasoning_diff is not None and r_split.content_diff is not None

    # 5. Vacuous empty output rejection (even when both arms are empty!)
    r_empty = harness.compare_completions(
        case,
        "spec_vs_serial",
        False,
        _make_record(reasoning="", content="", completion_tokens=10),
        _make_record(reasoning="", content="", completion_tokens=10),
    )
    assert r_empty.passed is False
    assert "ref_vacuous_empty_output" in r_empty.failure_reasons
    assert "cand_vacuous_empty_output" in r_empty.failure_reasons

    # 6. Zero completion_tokens rejection
    r_zero = harness.compare_completions(
        case,
        "spec_vs_serial",
        False,
        _make_record(completion_tokens=0),
        _make_record(completion_tokens=0),
    )
    assert r_zero.passed is False
    assert any("vacuous_completion_tokens" in x for x in r_zero.failure_reasons)

    # 7. completion_tokens mismatch
    r_tok = harness.compare_completions(
        case,
        "spec_vs_serial",
        False,
        _make_record(completion_tokens=128),
        _make_record(completion_tokens=127),
    )
    assert r_tok.passed is False
    assert any("completion_tokens_mismatch" in x for x in r_tok.failure_reasons)

    # 8. finish_reason mismatch
    r_fin = harness.compare_completions(
        case,
        "spec_vs_serial",
        False,
        _make_record(finish_reason="stop"),
        _make_record(finish_reason="length"),
    )
    assert r_fin.passed is False
    assert any("finish_reason_mismatch" in x for x in r_fin.failure_reasons)

    # 9. Cold cached_tokens > 0 leak detection (both JSON usage and X-Xe-Cache-Matched header)
    parsed_json_leak = harness.parse_chat_completion(
        200,
        {
            "choices": [{"message": {"reasoning_content": "", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 32},
            },
        },
    )
    assert parsed_json_leak.cached_tokens == 32
    r_cache = harness.compare_completions(case, "spec_vs_serial", False, _make_record(), parsed_json_leak)
    assert r_cache.passed is False
    assert any("cand_cold_cache_leak" in x for x in r_cache.failure_reasons)

    parsed_hdr_leak = harness.parse_chat_completion(
        200,
        {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        },
        headers={"X-Xe-Cache-Matched": "16"},
    )
    assert parsed_hdr_leak.cached_tokens == 16
    r_hdr = harness.compare_completions(case, "spec_vs_serial", False, parsed_hdr_leak, _make_record())
    assert r_hdr.passed is False
    assert any("ref_cold_cache_leak" in x for x in r_hdr.failure_reasons)


def test_thinking_modes_and_payload_builder() -> None:
    muse = harness.FAMILY_PRESETS["muse"]
    lfm3 = harness.FAMILY_PRESETS["lfm3"]
    nc = harness.FAMILY_PRESETS["nemochonk"]

    assert harness.resolve_thinking_modes(muse, "both") == [False, True]
    assert harness.resolve_thinking_modes(muse, "off") == [False]
    assert harness.resolve_thinking_modes(muse, "on") == [True]
    assert harness.resolve_thinking_modes(lfm3, "both") == [False]
    try:
        harness.resolve_thinking_modes(lfm3, "on")
        raise AssertionError("expected ValueError for --thinking on on non-thinking family")
    except ValueError:
        pass

    greedy_case = harness.ADVERSARIAL_PROMPT_BANK[0]
    sampled_case = harness.ADVERSARIAL_PROMPT_BANK[9]
    assert greedy_case.mode == "greedy" and sampled_case.mode == "sampled"

    p_g_off = harness.build_chat_payload(greedy_case, muse, thinking=False)
    assert p_g_off["temperature"] == 0.0 and p_g_off["top_p"] == 1.0 and p_g_off["top_k"] == 0
    assert p_g_off["enable_thinking"] is False
    assert p_g_off["chat_template_kwargs"] == {"enable_thinking": False}
    assert p_g_off["reasoning_effort"] == "off"

    p_s_on = harness.build_chat_payload(sampled_case, muse, thinking=True)
    assert p_s_on["temperature"] == 1.0 and p_s_on["top_p"] == 0.95 and p_s_on["top_k"] == 64
    assert "min_p" not in p_s_on
    assert p_s_on["enable_thinking"] is True
    assert p_s_on["chat_template_kwargs"] == {"enable_thinking": True}
    assert "reasoning_effort" not in p_s_on

    p_nc = harness.build_chat_payload(sampled_case, nc, thinking=True)
    assert p_nc["min_p"] == 0.005 and p_nc["top_k"] == 0 and p_nc["top_p"] == 1.0

    p_lfm = harness.build_chat_payload(sampled_case, lfm3, thinking=False)
    assert "enable_thinking" not in p_lfm
    assert p_lfm["temperature"] == 0.1 and p_lfm["top_k"] == 50


def test_server_command_generation_all_4_axes_and_tp() -> None:
    # 1. spec_vs_serial on Muse (keeps --dflash loaded with XE_MUSE_DFLASH_SERIAL=1!)
    cfg_muse = harness.HarnessConfig(
        family="muse",
        model="/models/muse",
        dflash="/models/muse-assistant",
        dflash_k=15,
        kv_quant="int4",
        tp=2,
        devices="0,1",
    )
    ref_s, cand_s = harness.build_axis_server_specs("spec_vs_serial", cfg_muse, 18001, 18002)
    assert "--tp" in ref_s.cmd and "2" in ref_s.cmd and "--devices" in ref_s.cmd
    assert "--dflash" in ref_s.cmd and "/models/muse-assistant" in ref_s.cmd
    assert "--no-prefix-cache" in ref_s.cmd
    assert ref_s.env_set.get("XE_MUSE_DFLASH_SERIAL") == "1"
    assert "--dflash" in cand_s.cmd and "XE_MUSE_DFLASH_SERIAL" in cand_s.env_unset

    # 2. graph_vs_eager on Muse (--no-graph + XE_MUSE_NO_GRAPH=1 vs unsetting graph-disable env)
    ref_g, cand_g = harness.build_axis_server_specs("graph_vs_eager", cfg_muse, 18001, 18002)
    assert "--no-graph" in ref_g.cmd
    assert ref_g.env_set.get("XE_MUSE_NO_GRAPH") == "1"
    assert ref_g.env_set.get("XE_NO_GRAPH") == "1"
    assert "--no-graph" not in cand_g.cmd
    assert "XE_MUSE_NO_GRAPH" in cand_g.env_unset and "XE_NO_GRAPH" in cand_g.env_unset

    # 3. batch_vs_solo on Qwen4 (C=1 vs C=4)
    cfg_q4 = harness.HarnessConfig(family="qwen4", model="/models/qwen4", batch_size=4, tp=1, device=1)
    ref_b, cand_b = harness.build_axis_server_specs("batch_vs_solo", cfg_q4, 18001, 18002)
    assert ref_b.concurrency == 1 and cand_b.concurrency == 4
    assert ref_b.cmd[ref_b.cmd.index("--max-concurrent") + 1] == "1"
    assert cand_b.cmd[cand_b.cmd.index("--max-concurrent") + 1] == "4"
    assert ref_b.cmd[ref_b.cmd.index("--device") + 1] == "1"
    assert "--mtp-k" in ref_b.cmd and "0" in ref_b.cmd

    # 4. base_vs_candidate (requires --base-binary or --base-kernels; runs identical serial ref)
    try:
        harness.build_axis_server_specs("base_vs_candidate", cfg_q4, 18001, 18002)
        raise AssertionError("expected ValueError when neither base_binary nor base_kernels is provided")
    except ValueError:
        pass

    cfg_bc = harness.HarnessConfig(
        family="qwen4",
        model="/models/qwen4",
        binary="/cand/xe-serve",
        kernels="/cand/kernels",
        base_binary="/base/xe-serve",
        base_kernels="/base/kernels",
    )
    ref_bc, cand_bc = harness.build_axis_server_specs("base_vs_candidate", cfg_bc, 18001, 18002)
    assert ref_bc.cmd[0] == "/base/xe-serve" and cand_bc.cmd[0] == "/cand/xe-serve"
    assert ref_bc.cmd[ref_bc.cmd.index("--kernels") + 1] == "/base/kernels"
    assert cand_bc.cmd[cand_bc.cmd.index("--kernels") + 1] == "/cand/kernels"
    assert "--no-mtp" in ref_bc.cmd and "--no-mtp" in cand_bc.cmd

    # 5. All 11 families produce clean valid commands without invalid --dflash-k 0
    for fam in harness.EXPECTED_FAMILIES:
        cfg_f = harness.HarnessConfig(
            family=fam,
            model=f"/models/{fam}",
            base_kernels="/base/kernels",
        )
        for ax in harness.VALID_AXES:
            r_sp, c_sp = harness.build_axis_server_specs(ax, cfg_f, 19001, 19002)
            for sp in (r_sp, c_sp):
                if "--dflash-k" in sp.cmd:
                    k_idx = sp.cmd.index("--dflash-k")
                    assert int(sp.cmd[k_idx + 1]) >= 1, f"{fam}/{ax}: invalid --dflash-k 0"
                    assert "--dflash" in sp.cmd, f"{fam}/{ax}: bare --dflash-k without --dflash"


def test_cli_dry_run_and_summary_receipts() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = harness.main([
            "--family", "muse",
            "--model", "/models/muse",
            "--dflash", "/models/muse-asst",
            "--axes", "spec_vs_serial,graph_vs_eager,batch_vs_solo",
            "--thinking", "both",
            "--dry-run",
        ])
    assert rc == 0
    plan = json.loads(buf.getvalue())
    assert plan["family"] == "muse"
    assert plan["suite_mode"] == "full"
    assert plan["cases"] == 20
    assert plan["thinking_modes"] == [False, True]
    assert set(plan["axes"].keys()) == {"spec_vs_serial", "graph_vs_eager", "batch_vs_solo"}

    # Summary & Markdown receipt check
    c_greedy = harness.ADVERSARIAL_PROMPT_BANK[0]
    c_sampled = harness.ADVERSARIAL_PROMPT_BANK[9]
    results = [
        harness.compare_completions(c_greedy, "spec_vs_serial", False, _make_record(), _make_record()),
        harness.compare_completions(
            c_sampled,
            "spec_vs_serial",
            True,
            _make_record(reasoning="think A", content="ans A"),
            _make_record(reasoning="think B", content="ans A"),
        ),
    ]
    summary = harness.summarize_results(results)
    assert summary["all_passed"] is False
    assert summary["total"] == {"passed": 1, "failed": 1, "total": 2}
    assert summary["greedy"] == {"passed": 1, "failed": 0, "total": 1}
    assert summary["sampled"] == {"passed": 0, "failed": 1, "total": 1}
    assert summary["thinking_off"] == {"passed": 1, "failed": 0, "total": 1}
    assert summary["thinking_on"] == {"passed": 0, "failed": 1, "total": 1}

    with tempfile.TemporaryDirectory() as td:
        meta = {
            "family": "muse",
            "display_name": "Meta Muse Glimmer 1.5",
            "suite_mode": "quick",
            "case_count": 2,
            "axes": ["spec_vs_serial"],
            "tp": 1,
            "thinking_modes": [False, True],
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0},
            "timestamp_utc": "2026-12-25T00:00:00Z",
        }
        jpath, mpath = harness.write_receipts(Path(td), meta, summary, results)
        jdata = json.loads(jpath.read_text(encoding="utf-8"))
        mtxt = mpath.read_text(encoding="utf-8")
        assert jdata["summary"]["total"]["failed"] == 1
        assert "reasoning@6" in mtxt
        assert "Thinking OFF" in mtxt and "Thinking ON" in mtxt


def test_end_to_end_mock_http_pass_and_fail() -> None:
    def make_handler(corrupt_case_substr: str = ""):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                prompt = req["messages"][0]["content"]
                think = bool(req.get("enable_thinking", False))
                seed = req.get("seed", 0)
                temp = req.get("temperature", 0.0)
                base_content = f"resp(T={temp},seed={seed},len={len(prompt)}):" + ("a" * 420)
                if corrupt_case_substr and corrupt_case_substr in prompt:
                    base_content = base_content[:414] + "DIFF" + base_content[418:]
                resp = {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": f"plan(seed={seed})" if think else "",
                                "content": base_content,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 64,
                        "completion_tokens": 128,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return Handler

    s_ref = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    s_ok = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    s_bad = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler("TypeScript Pratt parser"))
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (s_ref, s_ok, s_bad)]
    for t in threads:
        t.start()
    try:
        ref_url = f"http://127.0.0.1:{s_ref.server_address[1]}"
        ok_url = f"http://127.0.0.1:{s_ok.server_address[1]}"
        bad_url = f"http://127.0.0.1:{s_bad.server_address[1]}"
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_pass = harness.main([
                    "--family", "muse",
                    "--ref-url", ref_url,
                    "--cand-url", ok_url,
                    "--axes", "spec_vs_serial",
                    "--thinking", "both",
                    "--quick",
                    "--out", str(Path(td) / "pass"),
                ])
            assert rc_pass == 0
            pass_json = json.loads((Path(td) / "pass" / "parity_receipt.json").read_text(encoding="utf-8"))
            assert pass_json["summary"]["total"] == {"passed": 16, "failed": 0, "total": 16}
            assert pass_json["summary"]["thinking_off"]["passed"] == 8
            assert pass_json["summary"]["thinking_on"]["passed"] == 8

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_fail = harness.main([
                    "--family", "muse",
                    "--ref-url", ref_url,
                    "--cand-url", bad_url,
                    "--axes", "spec_vs_serial",
                    "--thinking", "both",
                    "--quick",
                    "--out", str(Path(td) / "fail"),
                ])
            assert rc_fail == 1
            fail_json = json.loads((Path(td) / "fail" / "parity_receipt.json").read_text(encoding="utf-8"))
            assert fail_json["summary"]["total"]["failed"] == 2  # thinking OFF + ON on s01_ts_parser_seed42
            assert fail_json["summary"]["greedy"]["failed"] == 0
            assert fail_json["summary"]["sampled"]["failed"] == 2
    finally:
        for s in (s_ref, s_ok, s_bad):
            s.shutdown()
            s.server_close()


def test_long_context_depth_ladder_and_anti_vacuous() -> None:
    depths = harness.parse_context_depths("32768, 8192, 8192")
    assert depths == [8192, 32768]

    for bad in ("", "0", "512", "abc"):
        try:
            harness.parse_context_depths(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for bad depth arg {bad!r}")

    cases = harness.select_cases(long_context=True, context_depths=[8192, 16384], max_tokens_override=128)
    assert len(cases) == 4  # 1 greedy + 1 sampled per depth
    assert {c.target_context_tokens for c in cases} == {8192, 16384}
    assert len([c for c in cases if c.mode == "greedy"]) == 2
    assert len([c for c in cases if c.mode == "sampled"]) == 2
    for c in cases:
        assert c.max_tokens == 128
        assert "audit_key=PK_" in c.prompt
        assert len(c.prompt) >= int(c.target_context_tokens * 3.0)

    # Anti-vacuous depth gate: truncated prompt_tokens must fail even if text matches.
    c8 = [c for c in cases if c.target_context_tokens == 8192][0]
    shallow = _make_record(prompt_tokens=1024)
    res_shallow = harness.compare_completions(c8, "spec_vs_serial", False, shallow, shallow)
    assert not res_shallow.passed
    assert any("vacuous_shallow_context" in r for r in res_shallow.failure_reasons)

    # Mismatched prompt_tokens must fail.
    deep_a = _make_record(prompt_tokens=8100)
    deep_b = _make_record(prompt_tokens=8101)
    res_mm = harness.compare_completions(c8, "spec_vs_serial", False, deep_a, deep_b)
    assert not res_mm.passed
    assert any("prompt_tokens_mismatch" in r for r in res_mm.failure_reasons)

    # Valid deep match passes and appears in summary/markdown per_depth.
    res_ok = harness.compare_completions(c8, "spec_vs_serial", False, deep_a, deep_a)
    assert res_ok.passed
    summary = harness.summarize_results([res_ok])
    assert summary["per_depth"]["8192"] == {"passed": 1, "failed": 0, "total": 1}
    meta = {
        "family": "qwen4",
        "display_name": "Qwen4",
        "suite_mode": "long_context",
        "case_count": 1,
        "axes": ["spec_vs_serial"],
        "tp": 1,
        "thinking_modes": [False],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "timestamp_utc": "2026-12-28T00:00:00Z",
    }
    md = harness.render_markdown_receipt(meta, summary, [res_ok])
    assert "Depth `8192` tok" in md

    # --dry-run raises max_seq above the requested depth.
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = harness.main([
            "--family", "qwen4",
            "--model", "/models/fake",
            "--long-context",
            "--context-depths", "8192,32768",
            "--dry-run",
        ])
    assert rc == 0
    plan = json.loads(buf.getvalue())
    assert plan["suite_mode"] == "long_context"
    assert plan["context_depths"] == [8192, 32768]
    assert plan["max_seq"] >= 32768 + 512


def main() -> int:
    tests = [
        test_all_11_family_presets,
        test_20_case_adversarial_prompt_bank,
        test_strict_5_field_comparison_and_anti_vacuous,
        test_thinking_modes_and_payload_builder,
        test_server_command_generation_all_4_axes_and_tp,
        test_cli_dry_run_and_summary_receipts,
        test_end_to_end_mock_http_pass_and_fail,
        test_long_context_depth_ladder_and_anti_vacuous,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"test_exact_parity_harness_cpu: {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
