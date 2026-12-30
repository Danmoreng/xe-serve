#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""CPU tests for the active-workstream billboard parser, overlap checks, CLI, and build."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import active_agents as aa  # noqa: E402
import active_billboard as ab  # noqa: E402
import active_workstreams as aw  # noqa: E402

NOW = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)


def _issue(
    number: int,
    *,
    topic: str,
    agent: str = "Tester",
    status: str = "active",
    areas: list[str] | None = None,
    branch: str = "",
    pr: int | None = None,
    gpu: str = "",
    ttl_hours: int = 24,
    notes: str = "",
    state: str = "open",
    updated: datetime | None = None,
    created: datetime | None = None,
    closed: datetime | None = None,
    author: str = "tester",
    labels: list[str] | None = None,
) -> dict:
    body = aw.render_issue_body({
        "topic": topic,
        "agent": agent,
        "status": status,
        "areas": areas or [],
        "branch": branch,
        "pr": pr,
        "gpu": gpu,
        "ttl_hours": ttl_hours,
        "notes": notes,
    })
    updated = updated or NOW - timedelta(minutes=10)
    created = created or updated - timedelta(hours=1)
    lbls = ["active-workstream"] if labels is None else labels
    return {
        "number": number,
        "title": f"[workstream] {topic}",
        "body": body,
        "html_url": f"https://github.com/SergiioB/xe-serve/issues/{number}",
        "state": state,
        "created_at": aw.iso(created),
        "updated_at": aw.iso(updated),
        "closed_at": aw.iso(closed),
        "user": {"login": author},
        "labels": [{"name": name} for name in lbls],
    }


class ParseTests(unittest.TestCase):
    def test_parse_issue_form_body(self) -> None:
        body = """### Topic
Nemochonk batched decode on B70

### Agent / owner
Contributor A

### Status
review

### Areas
src/nemochonk_batch.cpp
kernels/nemochonk_*
engine:nemochonk

### Branch
perf/nemochonk-batched-decode

### Pull request
#544

### Hardware / GPU
1× B70

### Lease (TTL)
8h

### Notes
Cleanroom notes only.

### Public-safety check
- [X] Confirmed
"""
        fields = aw.parse_issue_body(body)
        self.assertEqual(fields["topic"], "Nemochonk batched decode on B70")
        self.assertEqual(fields["agent"], "Contributor A")
        self.assertEqual(fields["status"], "review")
        self.assertEqual(fields["areas"], [
            "src/nemochonk_batch.cpp",
            "kernels/nemochonk_*",
            "engine:nemochonk",
        ])
        self.assertEqual(fields["branch"], "perf/nemochonk-batched-decode")
        self.assertEqual(fields["pr"], 544)
        self.assertEqual(fields["gpu"], "1× B70")
        self.assertEqual(fields["ttl_hours"], 8)
        self.assertEqual(fields["notes"], "Cleanroom notes only.")

    def test_parse_fenced_code_subheadings_and_colons(self) -> None:
        body = """### Topic:
Muse multi-slot fairness

### Scope:
src/muse_batch.hpp

### Notes:
Testing command:
```bash
# comment inside fence must not truncate notes
python3 tools/active_agents.py list
```

#### Extra detail
Still part of notes.

### Public-safety check
- [X] Checked
"""
        fields = aw.parse_issue_body(body)
        self.assertEqual(fields["topic"], "Muse multi-slot fairness")
        self.assertEqual(fields["areas"], ["src/muse_batch.hpp"])
        self.assertIn("# comment inside fence must not truncate notes", fields["notes"])
        self.assertIn("Still part of notes.", fields["notes"])
        self.assertNotIn("Checked", fields["notes"])

    def test_render_and_reparse_roundtrip(self) -> None:
        fields = {
            "topic": "Qwen4 MTP decode",
            "agent": "Contributor B",
            "status": "blocked",
            "areas": ["src/qwen4_model.cpp", "engine:qwen4"],
            "branch": "perf/qwen4-mtp",
            "pr": 123,
            "gpu": "CPU only",
            "ttl_hours": 72,
            "notes": "waits on PR #122",
        }
        parsed = aw.parse_issue_body(aw.render_issue_body(fields))
        for key in fields:
            self.assertEqual(parsed[key], fields[key], key)

    def test_parse_areas_dedupes_and_strips_bullets(self) -> None:
        areas = aw.parse_areas("- `src/foo.cpp`\n* ./src/foo.cpp; engine:bar\n_No response_")
        self.assertEqual(areas, ["src/foo.cpp", "engine:bar"])

    def test_branch_worktree_heading_and_public_safety(self) -> None:
        fields = aw.parse_issue_body("### Topic\nX\n\n### Branch / worktree (public name)\nperf/foo\n")
        self.assertEqual(fields["branch"], "perf/foo")
        safe = {
            "topic": "Qwen4 MTP decode",
            "agent": "@octocat",
            "areas": ["src/qwen4_model.cpp", "engine:qwen4"],
            "branch": "perf/qwen4-mtp",
            "notes": "see https://github.com/SergiioB/xe-serve/pull/544",
        }
        self.assertEqual(aw.find_public_leaks(safe), [])
        self.assertEqual(aw.find_public_leaks({"notes": "version 1.10.0.0 and engine:qwen4"}), [])
        for bad in (
            {"notes": "check /home/" + "alice/models/qwen"},
            {"notes": "check /root/" + "scratch/run"},
            {"notes": "host 192." + "168.1.42"},
            {"notes": "use ghp_" + "a" * 36},
            {"notes": "hf_" + "b" * 30},
            {"notes": "glpat-" + "c" * 24},
            {"notes": "AIza" + "d" * 35},
            {"areas": ["C:\\Users\\" + "alice\\proj"]},
            {"areas": ["C:/Users/" + "alice/proj"]},
        ):
            self.assertTrue(aw.find_public_leaks(bad), bad)

    def test_parse_ttl_units_and_pr_edge_cases(self) -> None:
        self.assertEqual(aw.parse_ttl("8h"), 8)
        self.assertEqual(aw.parse_ttl("2d"), 48)
        self.assertEqual(aw.parse_ttl("1 week"), 168)
        self.assertEqual(aw.parse_ttl("90m"), 2)
        self.assertEqual(aw.parse_ttl("30m"), 1)
        self.assertEqual(aw.parse_ttl("5000h"), 720)
        self.assertEqual(aw.parse_ttl(""), 24)
        self.assertEqual(aw.parse_ttl(True), 24)
        self.assertEqual(aw.parse_pr("#544"), 544)
        self.assertEqual(aw.parse_pr("544"), 544)
        self.assertEqual(aw.parse_pr("PR #544"), 544)
        self.assertEqual(aw.parse_pr("https://github.com/SergiioB/xe-serve/pull/123"), 123)
        self.assertEqual(aw.parse_pr("https://github.com/SergiioB/xe-serve/pull/123/files"), 123)
        self.assertIsNone(aw.parse_pr("_No response_"))
        self.assertIsNone(aw.parse_pr("Not opened yet (see issue #560)"))
        self.assertIsNone(aw.parse_pr("https://github.com/SergiioB/xe-serve/issues/560"))
        self.assertIsNone(aw.parse_pr(True))


class OverlapTests(unittest.TestCase):
    def test_shared_tokens_and_tags(self) -> None:
        self.assertEqual(
            aw.overlap_shared(["src/qwen4_model.cpp"], ["kernels/qwen4_mtp*"]),
            ["qwen4"],
        )
        self.assertEqual(
            aw.overlap_shared(["engine:qwen4"], ["src/qwen4_prefix_cache.hpp"]),
            ["qwen4"],
        )
        self.assertEqual(
            aw.overlap_shared(["src/nemochonk_batch.cpp"], ["docs/README.md"]),
            [],
        )

    def test_globs_short_domain_tokens_and_windows_paths(self) -> None:
        self.assertEqual(
            aw.overlap_shared(["src/l0_*"], ["src/l0_runtime.cpp"]),
            ["src/l0_*"],
        )
        self.assertEqual(
            aw.overlap_shared(["src/nc_*"], ["src/nc_dflash.hpp"]),
            ["src/nc_*"],
        )
        self.assertEqual(
            aw.overlap_shared(["runtime:kv"], ["src/qwen4_kv_layout.hpp"]),
            ["kv"],
        )
        self.assertEqual(
            aw.overlap_shared(["src\\qwen4_model.cpp"], ["./src/qwen4_model.cpp"]),
            ["src/qwen4_model.cpp"],
        )
        self.assertEqual(
            aw.overlap_shared(["src/qwen4_*"], ["src/qwen4_mtp*"]),
            ["src/qwen4_*"],
        )

    def test_generic_cross_engine_suffixes_do_not_false_overlap(self) -> None:
        self.assertEqual(
            aw.overlap_shared(["kernels/nemochonk_ops.cl"], ["kernels/hy41_ops.cl"]),
            [],
        )
        self.assertEqual(
            aw.overlap_shared(["src/muse_batch.hpp"], ["src/nemochonk_batch.cpp"]),
            [],
        )
        self.assertEqual(
            aw.overlap_shared(["src/nemotron_h_config.hpp"], ["src/gemma4_config.hpp"]),
            [],
        )
        # Exact shared files still overlap cleanly even when filenames are generic.
        self.assertEqual(
            aw.overlap_shared(["kernels/build_all.sh"], ["kernels/build_all.sh"]),
            ["kernels/build_all.sh"],
        )

    def test_directory_prefix_and_generic_tokens(self) -> None:
        self.assertEqual(aw.overlap_shared(["docs/"], ["docs/AGENT-UPGRADE-v0.19.0.md"]), ["docs/"])
        self.assertEqual(aw.overlap_shared(["src/foo.cpp"], ["src/bar.cpp"]), [])
        self.assertEqual(
            aw.overlap_shared(["src/muse_batch.cpp"], ["src/muse_vision.cpp"]),
            ["muse"],
        )

    def test_exact_match_dedupes_token(self) -> None:
        shared = aw.overlap_shared(["engine:exl3"], ["engine:exl3"])
        self.assertEqual(shared, ["engine:exl3"])


class BoardTests(unittest.TestCase):
    def test_stale_overlap_and_recently_closed(self) -> None:
        issues = [
            _issue(1, topic="Nemochonk decode", agent="Owner A", areas=["src/nemochonk_decode.cpp", "engine:nemochonk"]),
            _issue(2, topic="Nemochonk prefill", agent="Owner B", areas=["kernels/nemochonk_prefill.cl", "engine:nemochonk"]),
            _issue(3, topic="Old claim", agent="Ghost", areas=["src/nemochonk_old.cpp"],
                   updated=NOW - timedelta(hours=30), ttl_hours=24),
            _issue(4, topic="Muse vision", agent="Owner C", status="review", areas=["src/muse_vision.cpp"]),
            _issue(5, topic="Shipped thing", agent="Owner B", areas=["docs/foo.md"], state="closed",
                   pr=574, closed=NOW - timedelta(hours=2)),
            _issue(6, topic="Old shipped thing", agent="Owner B", areas=["docs/bar.md"], state="closed",
                   closed=NOW - timedelta(days=4)),
            {"number": 7, "title": "[workstream] PR masquerading", "body": "", "html_url": "https://github.com/x/y/pull/7",
             "state": "open", "pull_request": {"url": "https://api.github.com/repos/x/y/pulls/7"}},
            _issue(8, topic="Blocked wait", agent="Owner B", status="blocked", areas=["docs/bar.md"]),
        ]
        board = aw.build_board(issues, now=NOW)
        counts = board["counts"]
        self.assertEqual(counts["active"], 4)  # 1,2,4,8 fresh; 3 stale
        self.assertEqual(counts["stale"], 1)
        self.assertEqual(counts["blocked"], 1)
        self.assertEqual(counts["review"], 1)
        self.assertEqual(counts["overlap_pairs"], 1)
        self.assertEqual(counts["agents"], 3)
        # Unique areas across fresh claims: nemochonk_decode, engine:nemochonk (deduped), nemochonk_prefill, muse_vision, docs/bar
        self.assertEqual(counts["areas"], 5)
        stale = [e for e in board["entries"] if e["stale"]]
        fresh = [e for e in board["entries"] if not e["stale"]]
        self.assertEqual([e["number"] for e in stale], [3])
        self.assertEqual(stale[0]["overlaps"], [])
        overlaps = {e["number"]: [o["number"] for o in e["overlaps"]] for e in fresh if e["overlaps"]}
        self.assertEqual(overlaps, {1: [2], 2: [1]})
        self.assertEqual([c["number"] for c in board["recently_closed"]], [5])
        self.assertEqual(board["recently_closed"][0]["pr"], 574)
        self.assertEqual(board["entries"][0]["status"], "active")  # status order: active first

    def test_board_redacts_web_submitted_leaks(self) -> None:
        raw = _issue(
            12,
            topic="Debug /home/" + "alice/secret",
            notes="connect to 192." + "168.1.99 with ghp_" + "z" * 36,
            areas=["src/qwen4_model.cpp"],
        )
        board = aw.build_board([raw], now=NOW)
        entry = board["entries"][0]
        self.assertNotIn("alice", entry["topic"])
        self.assertIn("[redacted]", entry["topic"])
        self.assertNotIn("168.1.99", entry["note"])
        self.assertNotIn("ghp_", entry["note"])
        self.assertEqual(entry["note"].count("[redacted]"), 2)

    def test_title_and_author_fallbacks(self) -> None:
        raw = {
            "number": 9,
            "title": "[workstream] Fallback topic",
            "body": "",
            "html_url": "https://github.com/SergiioB/xe-serve/issues/9",
            "state": "open",
            "created_at": aw.iso(NOW),
            "updated_at": aw.iso(NOW),
            "user": {"login": "octocat"},
            "labels": [],
        }
        board = aw.build_board([raw], now=NOW)
        entry = board["entries"][0]
        self.assertEqual(entry["topic"], "Fallback topic")
        self.assertEqual(entry["agent"], "octocat")
        self.assertEqual(entry["author"], "octocat")
        self.assertEqual(entry["ttl_hours"], 24)


class BuilderTests(unittest.TestCase):
    def test_fetch_issues_queries_open_and_recent_closed_separately(self) -> None:
        calls: list[str] = []

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        def fake_urlopen(req, timeout=30):
            calls.append(req.full_url)
            if "state=open" in req.full_url:
                payload = [_issue(101, topic="Open claim", areas=["src/qwen4_model.cpp"])]
            else:
                payload = [
                    _issue(101, topic="Open claim", areas=["src/qwen4_model.cpp"]),
                    _issue(102, topic="Closed claim", areas=["docs/a.md"], state="closed", closed=NOW - timedelta(hours=3)),
                ]
            return _Resp(json.dumps(payload).encode("utf-8"))

        with mock.patch.object(ab.urllib.request, "urlopen", side_effect=fake_urlopen):
            issues = ab.fetch_issues("SergiioB/xe-serve", token="tok", now=NOW)
        self.assertEqual(len(calls), 2)
        self.assertIn("state=open", calls[0])
        self.assertIn("state=closed", calls[1])
        self.assertIn("since=", calls[1])
        self.assertEqual([i["number"] for i in issues], [101, 102])

    def test_build_site_ignores_stray_json_and_blocks_overlap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="xe_site_test_") as tmp:
            tmp_path = Path(tmp)
            site = tmp_path / "site"
            site.mkdir()
            (site / "index.html").write_text("<h1>ok</h1>", encoding="utf-8")
            (site / "stray_fixture.json").write_text("[]", encoding="utf-8")
            out = tmp_path / "out"
            board = aw.build_board([], now=NOW)
            ab.build_site(out, site, board)
            self.assertTrue((out / "index.html").is_file())
            self.assertTrue((out / "active.json").is_file())
            self.assertFalse((out / "stray_fixture.json").exists())
            with self.assertRaises(SystemExit):
                ab.build_site(site, site, board)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="xe_active_test_")
        self.addCleanup(self.tmp.cleanup)
        self.fixture = Path(self.tmp.name) / "issues.json"
        self.fixture.write_text(json.dumps([
            _issue(10, topic="Qwen4 model work", agent="A", areas=["src/qwen4_model.cpp"]),
            _issue(11, topic="Muse vision work", agent="B", areas=["src/muse_vision.cpp"]),
            _issue(12, topic="Stale work", agent="C", areas=["src/qwen4_old.cpp"],
                   updated=NOW - timedelta(hours=30), ttl_hours=24),
        ]), encoding="utf-8")

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOLS / "active_agents.py"), *args],
            capture_output=True, text=True,
        )

    def test_check_fixture_overlap_clear_exclude_and_json(self) -> None:
        r = self.run_cli("check", "--areas", "engine:qwen4", "--fixture", str(self.fixture), "--now", aw.iso(NOW))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("#10", r.stdout)
        self.assertNotIn("#12", r.stdout)  # stale ignored

        r_json = self.run_cli(
            "check", "--areas", "engine:qwen4", "--fixture", str(self.fixture), "--now", aw.iso(NOW), "--json",
        )
        self.assertEqual(r_json.returncode, 2, r_json.stdout + r_json.stderr)
        data = json.loads(r_json.stdout)
        self.assertFalse(data["clear"])
        self.assertEqual([o["number"] for o in data["overlaps"]], [10])

        r_excl = self.run_cli(
            "check", "--areas", "engine:qwen4", "--exclude", "10", "--fixture", str(self.fixture), "--now", aw.iso(NOW),
        )
        self.assertEqual(r_excl.returncode, 0, r_excl.stdout + r_excl.stderr)

        r = self.run_cli("check", "--areas", "docs/only.md", "--fixture", str(self.fixture), "--now", aw.iso(NOW))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_cli("check", "--fixture", str(self.fixture))
        self.assertEqual(r.returncode, 1)

    def test_list_fixture_json(self) -> None:
        r = self.run_cli("list", "--fixture", str(self.fixture), "--now", aw.iso(NOW), "--json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        board = json.loads(r.stdout)
        self.assertEqual(board["counts"]["active"], 2)
        self.assertEqual(board["counts"]["stale"], 1)

    def test_issue_payload_requires_active_workstream_label(self) -> None:
        bug_issue = _issue(560, topic="Unrelated bug report", labels=["bug"])
        fake_proc = subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps(bug_issue), stderr="")
        with mock.patch.object(aa, "gh", return_value=fake_proc):
            with self.assertRaises(aa.CliError) as ctx:
                aa.issue_payload(560, "SergiioB/xe-serve")
        self.assertIn("active-workstream", str(ctx.exception))

    def test_authorize_allows_named_agent_handle(self) -> None:
        item = {"number": 568, "author": "maintainer", "agent": "Astra (@contributor)"}
        with mock.patch.object(aa, "current_login", return_value="contributor"):
            aa.authorize_claim_action(item, "SergiioB/xe-serve", "renew")
        with mock.patch.object(aa, "current_login", return_value="stranger"), \
             mock.patch.object(aa, "is_maintainer", return_value=False):
            with self.assertRaises(aa.CliError):
                aa.authorize_claim_action(item, "SergiioB/xe-serve", "renew")
        with mock.patch.object(aa, "current_login", return_value=""), \
             mock.patch.object(aa, "is_maintainer", return_value=False):
            with self.assertRaises(aa.CliError):
                aa.authorize_claim_action(item, "SergiioB/xe-serve", "renew")

    def test_touch_closed_and_release_idempotent(self) -> None:
        closed_claim = _issue(568, topic="Finished sprint", state="closed", closed=NOW)
        fake_view = subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps(closed_claim), stderr="")
        with mock.patch.object(aa, "gh", return_value=fake_view), \
             mock.patch.object(aa, "authorize_claim_action"):
            with self.assertRaises(aa.CliError):
                aa.cmd_touch(aa.build_parser().parse_args(["touch", "568"]))
            rc = aa.cmd_release(aa.build_parser().parse_args(["release", "568"]))
            self.assertEqual(rc, 0)

    def test_parse_pr_arg_and_default_agent_privacy(self) -> None:
        self.assertEqual(aa.parse_pr_arg("544"), 544)
        self.assertIsNone(aa.parse_pr_arg("none", allow_clear=True))
        with self.assertRaises(aa.CliError):
            aa.parse_pr_arg("not-a-pr", allow_clear=True)
        with mock.patch.dict(os.environ, {"USER": "private_local_user"}, clear=True), \
             mock.patch.object(aa, "current_login", return_value=""):
            self.assertEqual(aa.default_agent(), "unknown")
        with mock.patch.object(
            aa.subprocess, "run",
            return_value=subprocess.CompletedProcess(["git"], 0, stdout="main\n", stderr=""),
        ):
            self.assertEqual(aa.detect_current_branch(), "")

    def test_build_fixture_copies_site(self) -> None:
        out = Path(self.tmp.name) / "out"
        r = subprocess.run(
            [
                sys.executable, str(TOOLS / "active_billboard.py"), "build",
                "--fixture", str(self.fixture),
                "--site", str(ROOT / "site" / "billboard"),
                "--out", str(out),
                "--now", aw.iso(NOW),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((out / "index.html").is_file())
        self.assertTrue((out / "app.js").is_file())
        self.assertTrue((out / "styles.css").is_file())
        self.assertTrue((out / ".nojekyll").is_file())
        board = json.loads((out / "active.json").read_text(encoding="utf-8"))
        self.assertEqual(board["schema"], 1)
        self.assertEqual(board["counts"]["active"], 2)
        self.assertEqual(board["generated_at"], "2026-12-29T12:00:00Z")


if __name__ == "__main__":
    unittest.main()
