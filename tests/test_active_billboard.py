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


class ActivityTests(unittest.TestCase):
    def test_areas_from_files_filters_plumbing_and_caps(self) -> None:
        self.assertEqual(
            ab.areas_from_files(["CHANGELOG.md", "CMakeLists.txt", "src/qwen4_model.cpp", "docs/CLI-REFERENCE.md"]),
            ["src/qwen4_model.cpp"],
        )
        many = [f"src/mod{i}.cpp" for i in range(15)]
        self.assertEqual(len(ab.areas_from_files(many)), 12)

    def test_push_event_pulse(self) -> None:
        payload = {
            "ref": "refs/heads/feat/foo",
            "after": "a" * 40,
            "sender": {"login": "alice"},
            "commits": [{"message": "fix: thing\n\nbody", "modified": ["src/qwen4_model.cpp", "CHANGELOG.md"]}],
        }
        pulses = ab.extract_event_pulses("push", payload, "SergiioB/xe-serve", NOW, ttl_seconds=120)
        self.assertEqual(len(pulses), 1)
        p = pulses[0]
        self.assertEqual(p["key"], "branch:feat/foo")
        self.assertEqual(p["source"], "commit")
        self.assertEqual(p["agent"], "@alice")
        self.assertEqual(p["branch"], "feat/foo")
        self.assertEqual(p["topic"], "fix: thing")
        self.assertEqual(p["areas"], ["src/qwen4_model.cpp"])
        self.assertEqual(p["expires_at"], aw.iso(NOW + timedelta(seconds=120)))
        self.assertIn("/commit/" + "a" * 40, p["url"])
        self.assertEqual(ab.extract_event_pulses("push", {**payload, "deleted": True}, "r/r", NOW), [])
        self.assertEqual(ab.extract_event_pulses("push", {**payload, "ref": "refs/tags/v1"}, "r/r", NOW), [])

    def test_pr_event_pulse_with_files(self) -> None:
        payload = {
            "action": "synchronize",
            "number": 544,
            "pull_request": {
                "number": 544,
                "title": "perf(nemochonk): batched decode",
                "html_url": "https://github.com/SergiioB/xe-serve/pull/544",
                "user": {"login": "bob"},
                "head": {"ref": "perf/nemochonk", "sha": "b" * 40},
            },
        }
        seen = []

        def api_get(path: str):
            seen.append(path)
            return [{"filename": "src/nemochonk_model.cpp"}, {"filename": "src/nemochonk_model.hpp"}, {"filename": "CHANGELOG.md"}]

        pulses = ab.extract_event_pulses(
            "pull_request_target", payload, "SergiioB/xe-serve", NOW, ttl_seconds=120, api_get=api_get,
        )
        self.assertEqual(len(pulses), 1)
        p = pulses[0]
        self.assertEqual(p["key"], "pr:544")
        self.assertEqual(p["source"], "pr")
        self.assertEqual(p["agent"], "@bob")
        self.assertEqual(p["areas"], ["src/nemochonk_model.cpp", "src/nemochonk_model.hpp"])
        self.assertTrue(any("pulls/544/files" in path for path in seen))
        self.assertEqual(
            ab.extract_event_pulses("pull_request_target", {**payload, "action": "labeled"}, "r/r", NOW, api_get=api_get),
            [],
        )

    def test_dispatch_heartbeat_pulse(self) -> None:
        payload = {
            "action": "billboard-pulse",
            "sender": {"login": "alice"},
            "client_payload": {
                "topic": "Local Qwen4 refactor",
                "agent": "Neon",
                "areas": ["src/qwen4_model.cpp"],
                "branch": "feat/foo",
                "ttl_seconds": 90,
            },
        }
        pulses = ab.extract_event_pulses("repository_dispatch", payload, "SergiioB/xe-serve", NOW)
        self.assertEqual(len(pulses), 1)
        p = pulses[0]
        self.assertEqual(p["key"], "heartbeat:alice:feat/foo")
        self.assertEqual(p["source"], "heartbeat")
        self.assertEqual(p["agent"], "Neon")
        self.assertEqual(p["ttl_seconds"], 90)
        self.assertEqual(p["expires_at"], aw.iso(NOW + timedelta(seconds=90)))

    def test_merge_pulses_prunes_and_dedupes(self) -> None:
        expired = ab._make_pulse(
            key="pr:1", source="pr", agent="@a", author="a", topic="old", branch="old",
            pr=1, url="https://github.com/r/r/pull/1", sha="1" * 40, areas=["src/a.cpp"],
            now=NOW - timedelta(seconds=200), ttl_seconds=120,
        )
        commit = ab._make_pulse(
            key="branch:feat/foo", source="commit", agent="@bob", author="bob", topic="push",
            branch="feat/foo", pr=None, url="https://github.com/r/r/commit/" + "2" * 40,
            sha="2" * 40, areas=["src/nemochonk_model.cpp"], now=NOW - timedelta(seconds=30), ttl_seconds=120,
        )
        pr = ab._make_pulse(
            key="pr:544", source="pr", agent="@bob", author="bob", topic="PR", branch="feat/foo",
            pr=544, url="https://github.com/r/r/pull/544", sha="2" * 40,
            areas=["src/nemochonk_model.hpp"], now=NOW, ttl_seconds=120,
        )
        merged = ab.merge_pulses([expired, commit], [pr], NOW)
        self.assertEqual([p["key"] for p in merged], ["pr:544"])
        self.assertEqual(set(merged[0]["areas"]), {"src/nemochonk_model.cpp", "src/nemochonk_model.hpp"})
        # A push on the same branch renews the existing PR pulse instead of duplicating it.
        commit2 = ab._make_pulse(
            key="branch:feat/foo", source="commit", agent="@bob", author="bob", topic="push2",
            branch="feat/foo", pr=None, url="https://github.com/r/r/commit/" + "3" * 40,
            sha="3" * 40, areas=["src/nemochonk_model.cpp"], now=NOW + timedelta(seconds=60), ttl_seconds=120,
        )
        merged = ab.merge_pulses(merged, [commit2], NOW + timedelta(seconds=60))
        self.assertEqual([p["key"] for p in merged], ["pr:544"])
        self.assertEqual(merged[0]["expires_at"], commit2["expires_at"])

    def test_build_board_with_live_activity_and_claim(self) -> None:
        claim = _issue(700, topic="Qwen4 claim", agent="Owner A", areas=["src/qwen4_model.cpp"], updated=NOW - timedelta(minutes=5))
        pulse = ab._make_pulse(
            key="pr:544", source="pr", agent="@Bob", author="Bob", topic="Nemochonk PR",
            branch="feat/nemochonk", pr=544, url="https://github.com/SergiioB/xe-serve/pull/544",
            sha="c" * 40, areas=["src/qwen4_model.cpp"], now=NOW, ttl_seconds=120,
        )
        board = aw.build_board([claim], now=NOW, repo="SergiioB/xe-serve", activity=[pulse])
        counts = board["counts"]
        self.assertEqual(counts["active"], 2)
        self.assertEqual(counts["activity"], 1)
        self.assertEqual(counts["claims"], 1)
        self.assertEqual(counts["overlap_pairs"], 1)
        self.assertEqual(board["activities"] if "activities" in board else board["entries"][0]["kind"], "activity")
        activity_entry = board["entries"][0]
        self.assertEqual(activity_entry["key"], "pr:544")
        self.assertEqual(activity_entry["lease_seconds"], 120)
        self.assertEqual(activity_entry["expires_in_seconds"], 120)
        self.assertEqual(activity_entry["overlaps"][0]["key"], "claim:700")
        claim_entry = next(e for e in board["entries"] if e.get("kind") == "claim")
        self.assertEqual(claim_entry["key"], "claim:700")
        self.assertEqual(claim_entry["overlaps"][0]["key"], "pr:544")
        self.assertEqual(claim_entry["overlaps"][0]["url"], "https://github.com/SergiioB/xe-serve/pull/544")
        # Expired pulses are dropped by build_board.
        later = aw.build_board([], now=NOW + timedelta(seconds=121), activity=[pulse])
        self.assertEqual(later["counts"]["activity"], 0)
        self.assertEqual(later["entries"], [])

    def test_state_roundtrip_and_conflict_retry(self) -> None:
        import urllib.error
        store = {"data": None, "sha": None, "puts": 0, "conflicts": 1}

        def fake_api(repo, path, token=None, method="GET", data=None):
            self.assertTrue(path.startswith("contents/pulses.json"))
            if method == "GET":
                if store["data"] is None:
                    raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
                return {"content": store["data"], "sha": store["sha"]}
            if store["conflicts"] > 0:
                store["conflicts"] -= 1
                raise urllib.error.HTTPError(path, 409, "Conflict", {}, None)
            store["data"] = data["content"]
            store["sha"] = "sha" + str(store["puts"])
            store["puts"] += 1
            return {"content": data["content"], "sha": store["sha"]}

        pulse = ab._make_pulse(
            key="branch:feat/foo", source="commit", agent="@alice", author="alice", topic="push",
            branch="feat/foo", pr=None, url="https://github.com/r/r/commit/" + "a" * 40,
            sha="a" * 40, areas=["src/qwen4_model.cpp"], now=NOW, ttl_seconds=120,
        )
        merged = ab.update_state_pulses(
            "SergiioB/xe-serve", "tok", [pulse], NOW, 120, api_call_fn=fake_api, max_attempts=4,
        )
        self.assertEqual([p["key"] for p in merged], ["branch:feat/foo"])
        loaded, sha = ab.load_state_pulses("SergiioB/xe-serve", "tok", api_call_fn=fake_api)
        self.assertEqual([p["key"] for p in loaded], ["branch:feat/foo"])
        self.assertEqual(sha, "sha0")

    def test_cli_pulse_payload_and_dispatch(self) -> None:
        args = aa.build_parser().parse_args([
            "pulse", "--topic", "Local work", "--areas", "src/qwen4_model.cpp",
            "--agent", "Neon", "--branch", "feat/x", "--ttl", "90",
        ])
        payload = aa.build_pulse_payload(args)
        self.assertEqual(payload["event_type"], "billboard-pulse")
        cp = payload["client_payload"]
        self.assertEqual(cp["topic"], "Local work")
        self.assertEqual(cp["agent"], "Neon")
        self.assertEqual(cp["areas"], ["src/qwen4_model.cpp"])
        self.assertEqual(cp["branch"], "feat/x")
        self.assertEqual(cp["ttl_seconds"], 90)
        fake = subprocess.CompletedProcess(["gh"], 0, stdout="", stderr="")
        with mock.patch.object(aa, "gh_stdin", return_value=fake) as m:
            self.assertEqual(aa.cmd_pulse(args), 0)
        self.assertEqual(m.call_count, 1)
        self.assertIn("dispatches", " ".join(m.call_args.args[0]))
        bad = aa.build_parser().parse_args([
            "pulse", "--topic", "Bad", "--areas", "src/qwen4_model.cpp",
            "--agent", "Neon", "--branch", "feat/x", "--notes", "/home/" + "alice/secret",
        ])
        with self.assertRaises(aa.CliError):
            aa.build_pulse_payload(bad)

    def test_cli_check_includes_live_pulses(self) -> None:
        fake_pulse = ab._make_pulse(
            key="pr:544", source="pr", agent="@bob", author="bob", topic="Nemochonk PR",
            branch="feat/nemochonk", pr=544, url="https://github.com/SergiioB/xe-serve/pull/544",
            sha="b" * 40, areas=["src/nemochonk_model.cpp"], now=aw.utcnow(), ttl_seconds=120,
        )
        with mock.patch.object(aa, "fetch_issues", return_value=[]), \
             mock.patch.object(aa, "fetch_live_pulses", return_value=[fake_pulse]):
            args = aa.build_parser().parse_args([
                "check", "--areas", "engine:nemochonk", "--json",
            ])
            self.assertEqual(aa.cmd_check(args), 2)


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
