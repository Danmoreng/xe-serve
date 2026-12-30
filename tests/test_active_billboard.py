#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""CPU tests for the active-workstream billboard parser, overlap checks, and build."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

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
    return {
        "number": number,
        "title": f"[workstream] {topic}",
        "body": body,
        "html_url": f"https://github.com/SergiioB/xe-serve/issues/{number}",
        "state": state,
        "created_at": aw.iso(created),
        "updated_at": aw.iso(updated),
        "closed_at": aw.iso(closed),
        "user": {"login": "tester"},
        "labels": [{"name": "active-workstream"}],
    }


class ParseTests(unittest.TestCase):
    def test_parse_issue_form_body(self) -> None:
        body = """### Topic
Nemochonk batched decode on B70

### Agent / owner
Astra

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
        self.assertEqual(fields["agent"], "Astra")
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

    def test_render_and_reparse_roundtrip(self) -> None:
        fields = {
            "topic": "Qwen4 MTP decode",
            "agent": "Neon",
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
        areas = aw.parse_areas("- `src/foo.cpp`\n* src/foo.cpp; engine:bar\n_No response_")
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
            {"notes": "host 192." + "168.1.42"},
            {"notes": "use ghp_" + "a" * 36},
            {"notes": "hf_" + "b" * 30},
            {"areas": ["C:\\Users\\" + "alice\\proj"]},
        ):
            self.assertTrue(aw.find_public_leaks(bad), bad)

    def test_parse_ttl_and_pr(self) -> None:
        self.assertEqual(aw.parse_ttl("8h"), 8)
        self.assertEqual(aw.parse_ttl("5000h"), 720)
        self.assertEqual(aw.parse_ttl(""), 24)
        self.assertEqual(aw.parse_pr("#544"), 544)
        self.assertEqual(aw.parse_pr("https://github.com/SergiioB/xe-serve/pull/123"), 123)
        self.assertIsNone(aw.parse_pr("_No response_"))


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
            _issue(1, topic="Nemochonk decode", agent="Astra", areas=["src/nemochonk_decode.cpp"]),
            _issue(2, topic="Nemochonk prefill", agent="Neon", areas=["kernels/nemochonk_prefill.cl"]),
            _issue(3, topic="Old claim", agent="Ghost", areas=["src/nemochonk_old.cpp"],
                   updated=NOW - timedelta(hours=30), ttl_hours=24),
            _issue(4, topic="Muse vision", agent="Muse", status="review", areas=["src/muse_vision.cpp"]),
            _issue(5, topic="Shipped thing", agent="Neon", areas=["docs/foo.md"], state="closed",
                   closed=NOW - timedelta(hours=2)),
            _issue(6, topic="Old shipped thing", agent="Neon", areas=["docs/bar.md"], state="closed",
                   closed=NOW - timedelta(days=4)),
            {"number": 7, "title": "[workstream] PR masquerading", "body": "", "html_url": "https://github.com/x/y/pull/7",
             "state": "open", "pull_request": {"url": "https://api.github.com/repos/x/y/pulls/7"}},
            _issue(8, topic="Blocked wait", agent="Neon", status="blocked", areas=["docs/bar.md"]),
        ]
        board = aw.build_board(issues, now=NOW)
        counts = board["counts"]
        self.assertEqual(counts["active"], 4)  # 1,2,4,8 fresh; 3 stale
        self.assertEqual(counts["stale"], 1)
        self.assertEqual(counts["blocked"], 1)
        self.assertEqual(counts["review"], 1)
        self.assertEqual(counts["overlap_pairs"], 1)
        self.assertEqual(counts["agents"], 3)
        stale = [e for e in board["entries"] if e["stale"]]
        fresh = [e for e in board["entries"] if not e["stale"]]
        self.assertEqual([e["number"] for e in stale], [3])
        self.assertEqual(stale[0]["overlaps"], [])
        overlaps = {e["number"]: [o["number"] for o in e["overlaps"]] for e in fresh if e["overlaps"]}
        self.assertEqual(overlaps, {1: [2], 2: [1]})
        self.assertEqual([c["number"] for c in board["recently_closed"]], [5])
        self.assertEqual(board["entries"][0]["status"], "active")  # status order: active first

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


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="xe_active_test_")
        self.addCleanup(self.tmp.cleanup)
        self.fixture = Path(self.tmp.name) / "issues.json"
        self.fixture.write_text(json.dumps([
            _issue(10, topic="Qwen4 model work", agent="A", areas=["src/qwen4_model.cpp"]),
            _issue(11, topic="Muse vision work", agent="B", areas=["src/muse_vision.cpp"]),
        ]), encoding="utf-8")

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOLS / "active_agents.py"), *args],
            capture_output=True, text=True,
        )

    def test_check_fixture_overlap_and_clear(self) -> None:
        r = self.run_cli("check", "--areas", "engine:qwen4", "--fixture", str(self.fixture))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("#10", r.stdout)
        self.assertIn("qwen4", r.stdout)
        r = self.run_cli("check", "--areas", "docs/only.md", "--fixture", str(self.fixture))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_cli("check", "--fixture", str(self.fixture))
        self.assertEqual(r.returncode, 1)

    def test_list_fixture_json(self) -> None:
        r = self.run_cli("list", "--fixture", str(self.fixture), "--json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        board = json.loads(r.stdout)
        self.assertEqual(board["counts"]["active"], 2)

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
