#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build the static active-workstream billboard for GitHub Pages.

Two presence layers feed the board:

1. **Automatic activity** (default, short-lived): pushes to branches and
   ``pull_request_target`` open/synchronize/reopen events create 2-minute
   pulses. Pulses are merged in the ``billboard-state`` branch so concurrent
   agents stay visible; each new signal renews the presence.
2. **Pinned claims** (optional): GitHub Issues labeled ``active-workstream``
   for long local work with no commits yet.

    # Used by .github/workflows/active-billboard.yml
    GITHUB_TOKEN=... python3 tools/active_billboard.py build \
        --repo SergiioB/xe-serve --site site/billboard --out _site

    # Offline preview / tests
    python3 tools/active_billboard.py build --fixture issues.json \
        --pulses-fixture pulses.json \
        --site site/billboard --out _site --now 2026-12-29T12:00:00Z
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from active_workstreams import (  # noqa: E402
    DEFAULT_ACTIVITY_TTL_SECONDS,
    DEFAULT_REPO,
    LABEL,
    build_board,
    iso,
    parse_areas,
    parse_pr,
    parse_ts,
    redact_public_text,
    utcnow,
)

STATE_BRANCH = "billboard-state"
STATE_PATH = "pulses.json"
ACTIVITY_TTL_SECONDS = DEFAULT_ACTIVITY_TTL_SECONDS

# Shared plumbing files do not make two workstreams collide in practice.
IGNORED_ACTIVITY_FILES = frozenset({
    "CHANGELOG.md",
    "CMakeLists.txt",
    "README.md",
    "README.zh-CN.md",
    "README.ja.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "docs/CLI-REFERENCE.md",
    "docs/UPGRADING.md",
    "docs/RELEASE-CONDITIONS.md",
    "tests/cpu_suites.py",
    "tests/audit_static.py",
    "tests/test_install_pack_pin.py",
    "install.sh",
    "Dockerfile",
    ".dockerignore",
    "src/main.cpp",
})


class StateConflict(RuntimeError):
    pass


def _api_headers(token: str | None, *, content_type: bool = False) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "xe-serve-active-billboard",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if content_type:
        headers["Content-Type"] = "application/json"
    return headers


def api_call(
    repo: str,
    path: str,
    token: str | None = None,
    *,
    method: str = "GET",
    data: dict | None = None,
    timeout: int = 30,
):
    """Call the GitHub REST API for ``repo`` and return decoded JSON."""
    rel = path.lstrip("/")
    if rel.startswith("http://") or rel.startswith("https://"):
        url = rel
    elif rel.startswith("repos/"):
        url = f"https://api.github.com/{rel}"
    else:
        url = f"https://api.github.com/repos/{repo}/{rel}"
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        headers=_api_headers(token, content_type=body is not None),
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw.strip() else None


def _fetch_issue_pages(
    repo: str,
    *,
    state: str,
    token: str | None = None,
    max_pages: int = 5,
    since: str | None = None,
) -> list[dict]:
    issues: list[dict] = []
    for page in range(1, max_pages + 1):
        query: dict[str, str | int] = {
            "labels": LABEL,
            "state": state,
            "per_page": 100,
            "page": page,
            "sort": "updated",
            "direction": "desc",
        }
        if since:
            query["since"] = since
        params = urllib.parse.urlencode(query)
        path = f"issues?{params}"
        try:
            batch = api_call(repo, path, token)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:400]
            raise SystemExit(f"GitHub API error {exc.code} fetching {path}: {body}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"GitHub API unreachable ({path}): {exc.reason}") from exc
        if not isinstance(batch, list):
            raise SystemExit(f"Unexpected GitHub API response from {path}: expected a list")
        issues.extend(batch)
        if len(batch) < 100:
            break
    return issues


def fetch_issues(
    repo: str,
    token: str | None = None,
    max_pages: int = 5,
    now: datetime | None = None,
) -> list[dict]:
    """Fetch all open workstream issues plus closed ones updated in the last 48h."""
    ref_now = now or utcnow()
    recent_since = iso(ref_now - timedelta(hours=49))
    open_issues = _fetch_issue_pages(repo, state="open", token=token, max_pages=max_pages)
    closed_issues = _fetch_issue_pages(
        repo,
        state="closed",
        token=token,
        max_pages=min(2, max_pages),
        since=recent_since,
    )
    merged: list[dict] = []
    seen: set[int] = set()
    for raw in (*open_issues, *closed_issues):
        num = raw.get("number") if isinstance(raw, dict) else None
        if isinstance(num, int):
            if num in seen:
                continue
            seen.add(num)
        merged.append(raw)
    return merged


def load_fixture(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("issues"), list):
        return data["issues"]
    if isinstance(data, list):
        return data
    raise SystemExit(f"{path}: expected a JSON list of issues or {{\"issues\": [...]}}")


def load_pulses_fixture(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("pulses"), list):
        return data["pulses"]
    if isinstance(data, list):
        return data
    raise SystemExit(f"{path}: expected a JSON list of pulses or {{\"pulses\": [...]}}")


def areas_from_files(files: list[str]) -> list[str]:
    """Turn changed file paths into concise overlap areas, skipping shared plumbing."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in files:
        if not isinstance(raw, str):
            continue
        path = raw.strip().replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if not path or path in IGNORED_ACTIVITY_FILES:
            continue
        key = path.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(path)
    if not cleaned:
        return []
    # De-prioritise generic docs/config when there are plenty of code paths.
    def rank(path: str) -> tuple[int, str]:
        if path.startswith(("src/", "kernels/")):
            return (0, path)
        if path.startswith("tests/"):
            return (1, path)
        if path.startswith("docs/"):
            return (2, path)
        return (3, path)
    cleaned.sort(key=rank)
    return cleaned[:12]


def _clean_pulse_text(value, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return redact_public_text(text)[:limit]


def _make_pulse(
    *,
    key: str,
    source: str,
    agent: str,
    author: str,
    topic: str,
    branch: str,
    pr: int | None,
    url: str,
    sha: str,
    areas: list[str],
    now: datetime,
    ttl_seconds: int,
    commits: int = 0,
    note: str = "",
) -> dict:
    ttl = max(30, min(900, int(ttl_seconds or ACTIVITY_TTL_SECONDS)))
    expires = now + timedelta(seconds=ttl)
    return {
        "key": key,
        "source": source,
        "agent": _clean_pulse_text(agent, 80) or "unknown",
        "author": _clean_pulse_text(author, 80),
        "topic": _clean_pulse_text(topic, 160) or "Live activity",
        "branch": _clean_pulse_text(branch, 120),
        "pr": pr,
        "url": url,
        "sha": (sha or "")[:40],
        "areas": [redact_public_text(a)[:120] for a in parse_areas(areas)][:12],
        "commits": int(commits or 0),
        "note": _clean_pulse_text(note, 180),
        "ttl_seconds": ttl,
        "updated_at": iso(now),
        "expires_at": iso(expires),
    }


def _fetch_pr_files(repo: str, number: int, api_get) -> list[str]:
    files: list[str] = []
    for page in range(1, 4):
        try:
            batch = api_get(f"pulls/{number}/files?per_page=100&page={page}")
        except Exception:
            return files
        if not isinstance(batch, list) or not batch:
            break
        for item in batch:
            if isinstance(item, dict) and item.get("filename"):
                files.append(str(item["filename"]))
        if len(batch) < 100:
            break
    return files


def _fetch_commit_files(repo: str, sha: str, api_get) -> list[str]:
    try:
        data = api_get(f"commits/{sha}")
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    return [str(f.get("filename")) for f in data.get("files") or [] if isinstance(f, dict) and f.get("filename")]


def extract_event_pulses(
    event_name: str,
    payload: dict,
    repo: str,
    now: datetime,
    *,
    ttl_seconds: int = ACTIVITY_TTL_SECONDS,
    api_get=None,
) -> list[dict]:
    """Extract zero or one automatic activity pulse from a GitHub Actions event."""
    if not isinstance(payload, dict):
        return []
    if event_name == "push":
        ref = str(payload.get("ref") or "")
        if not ref.startswith("refs/heads/"):
            return []
        branch = ref[len("refs/heads/"):]
        if not branch or branch == STATE_BRANCH:
            return []
        after = str(payload.get("after") or "")
        head = str(payload.get("head_commit", {}).get("id") or after)
        if not head or set(head) <= {"0"} or payload.get("deleted"):
            return []
        commits = [c for c in payload.get("commits") or [] if isinstance(c, dict)]
        actor = ""
        sender = payload.get("sender")
        if isinstance(sender, dict):
            actor = str(sender.get("login") or "")
        if not actor:
            actor = str(payload.get("pusher", {}).get("name") or "unknown")
        head_commit = payload.get("head_commit") if isinstance(payload.get("head_commit"), dict) else {}
        latest = head_commit or (commits[-1] if commits else {})
        message = str(latest.get("message") or f"Push to {branch}")
        topic = message.splitlines()[0].strip() or f"Push to {branch}"
        files: list[str] = []
        for commit in commits:
            for key in ("added", "modified", "removed"):
                files.extend(str(x) for x in commit.get(key) or [] if isinstance(x, str))
        if not files and api_get is not None:
            files = _fetch_commit_files(repo, head, api_get)
        areas = areas_from_files(files)
        note = f"Pushed {len(commits)} commit(s) to {branch}" if commits else f"Pushed to {branch}"
        return [_make_pulse(
            key=f"branch:{branch}",
            source="commit",
            agent=f"@{actor}",
            author=actor,
            topic=topic,
            branch=branch,
            pr=None,
            url=f"https://github.com/{repo}/commit/{head}",
            sha=head,
            areas=areas,
            now=now,
            ttl_seconds=ttl_seconds,
            commits=len(commits),
            note=note,
        )]
    if event_name in ("pull_request", "pull_request_target"):
        action = str(payload.get("action") or "")
        if action not in ("opened", "reopened", "synchronize", "ready_for_review"):
            return []
        pr = payload.get("pull_request") if isinstance(payload.get("pull_request"), dict) else {}
        try:
            number = int(payload.get("number") or pr.get("number") or 0)
        except (TypeError, ValueError):
            number = 0
        if number <= 0:
            return []
        head = pr.get("head") if isinstance(pr.get("head"), dict) else {}
        author = str((pr.get("user") or {}).get("login") or (payload.get("sender") or {}).get("login") or "unknown")
        branch = str(head.get("ref") or "")
        sha = str(head.get("sha") or "")
        title = str(pr.get("title") or f"PR #{number}")
        url = str(pr.get("html_url") or f"https://github.com/{repo}/pull/{number}")
        if not re.match(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+", url):
            url = f"https://github.com/{repo}/pull/{number}"
        files = _fetch_pr_files(repo, number, api_get) if api_get is not None else []
        areas = areas_from_files(files)
        return [_make_pulse(
            key=f"pr:{number}",
            source="pr",
            agent=f"@{author}",
            author=author,
            topic=title,
            branch=branch,
            pr=number,
            url=url,
            sha=sha,
            areas=areas,
            now=now,
            ttl_seconds=ttl_seconds,
            commits=0,
            note=f"PR #{number} {action}",
        )]
    if event_name == "repository_dispatch":
        action = str(payload.get("action") or payload.get("event_type") or "")
        if action != "billboard-pulse":
            return []
        cp = payload.get("client_payload") if isinstance(payload.get("client_payload"), dict) else {}
        sender = payload.get("sender") if isinstance(payload.get("sender"), dict) else {}
        login = str(sender.get("login") or "unknown")
        topic = str(cp.get("topic") or "Live agent activity")
        areas = parse_areas(cp.get("areas"))
        agent = str(cp.get("agent") or f"@{login}")
        author = login
        branch = str(cp.get("branch") or "")
        raw_ttl = cp.get("ttl_seconds") or cp.get("ttl") or ttl_seconds
        try:
            ttl = int(raw_ttl)
        except (TypeError, ValueError):
            ttl = ttl_seconds
        branch_slug = re.sub(r"[^A-Za-z0-9._/-]+", "-", branch)[:80] or re.sub(r"[^A-Za-z0-9]+", "-", topic.lower())[:40]
        url = f"https://github.com/{repo}"
        if branch:
            url = f"https://github.com/{repo}/tree/{urllib.parse.quote(branch, safe='/')}"
        return [_make_pulse(
            key=f"heartbeat:{login.lower()}:{branch_slug}",
            source="heartbeat",
            agent=agent,
            author=author,
            topic=topic,
            branch=branch,
            pr=None,
            url=url,
            sha="",
            areas=areas,
            now=now,
            ttl_seconds=ttl,
            commits=0,
            note="Agent heartbeat",
        )]
    return []


def _merge_area_lists(a, b) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for area in parse_areas(a) + parse_areas(b):
        key = area.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(area)
    return out[:12]


def merge_pulses(
    existing: list[dict],
    incoming: list[dict],
    now: datetime,
    ttl_seconds: int = ACTIVITY_TTL_SECONDS,
) -> list[dict]:
    """Prune expired pulses and merge new signals without duplicate presence."""
    result: list[dict] = []
    for pulse in existing:
        if not isinstance(pulse, dict) or not pulse.get("key"):
            continue
        expires = parse_ts(pulse.get("expires_at"))
        if expires is None or expires <= now:
            continue
        result.append(dict(pulse))
    for raw in incoming:
        if not isinstance(raw, dict) or not raw.get("key"):
            continue
        pulse = dict(raw)
        if not pulse.get("ttl_seconds"):
            pulse["ttl_seconds"] = ttl_seconds
        if not pulse.get("updated_at"):
            pulse["updated_at"] = iso(now)
        if not pulse.get("expires_at"):
            pulse["expires_at"] = iso(now + timedelta(seconds=int(pulse["ttl_seconds"])))
        # A same-repo PR emits both push and pull_request_target: keep the PR pulse.
        if pulse.get("source") == "commit":
            existing_pr = next((
                e for e in result
                if e.get("source") == "pr" and (
                    (pulse.get("sha") and e.get("sha") == pulse.get("sha")) or
                    (pulse.get("branch") and e.get("branch") == pulse.get("branch"))
                )
            ), None)
            if existing_pr is not None:
                existing_pr["updated_at"] = pulse["updated_at"]
                existing_pr["expires_at"] = pulse["expires_at"]
                existing_pr["ttl_seconds"] = pulse["ttl_seconds"]
                existing_pr["areas"] = _merge_area_lists(existing_pr.get("areas"), pulse.get("areas"))
                continue
        # A PR event can arrive after the branch push: preserve its file areas.
        if pulse.get("source") == "pr":
            for old in result:
                if old.get("source") != "commit":
                    continue
                if (pulse.get("sha") and old.get("sha") == pulse.get("sha")) or (
                    pulse.get("branch") and old.get("branch") == pulse.get("branch")
                ):
                    pulse["areas"] = _merge_area_lists(pulse.get("areas"), old.get("areas"))
        kept: list[dict] = []
        for old in result:
            if old.get("key") == pulse.get("key"):
                continue
            if pulse.get("sha") and old.get("sha") == pulse.get("sha"):
                continue
            if (
                pulse.get("source") == "pr" and
                pulse.get("branch") and
                old.get("branch") == pulse.get("branch") and
                old.get("source") == "commit"
            ):
                continue
            kept.append(old)
        kept.append(pulse)
        result = kept
    result.sort(key=lambda p: (
        -int(parse_ts(p.get("updated_at")).timestamp()) if parse_ts(p.get("updated_at")) else 0,
        str(p.get("key")),
    ))
    return result[:100]


def load_state_pulses(
    repo: str,
    token: str | None,
    *,
    branch: str = STATE_BRANCH,
    api_call_fn=None,
) -> tuple[list[dict], str | None]:
    call = api_call_fn or api_call
    path = f"contents/{STATE_PATH}?ref={urllib.parse.quote(branch, safe='')}"
    try:
        data = call(repo, path, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return [], None
        raise StateConflict(f"GET {branch}/{STATE_PATH} failed: HTTP {exc.code}") from exc
    if not isinstance(data, dict):
        return [], None
    try:
        content = base64.b64decode(data.get("content") or "").decode("utf-8")
        parsed = json.loads(content or "[]")
    except (ValueError, json.JSONDecodeError):
        return [], data.get("sha")
    pulses = parsed.get("pulses") if isinstance(parsed, dict) else parsed
    clean = [p for p in (pulses or []) if isinstance(p, dict) and p.get("key")]
    return clean, data.get("sha")


def save_state_pulses(
    repo: str,
    token: str | None,
    pulses: list[dict],
    sha: str | None,
    *,
    branch: str = STATE_BRANCH,
    api_call_fn=None,
) -> dict | None:
    call = api_call_fn or api_call
    payload = {"schema": 1, "pulses": pulses}
    content = base64.b64encode((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")).decode("ascii")
    body = {
        "message": "chore(billboard): update activity pulses",
        "content": content,
        "branch": branch,
    }
    if sha:
        body["sha"] = sha
    try:
        return call(repo, f"contents/{STATE_PATH}", token, method="PUT", data=body)
    except urllib.error.HTTPError as exc:
        if exc.code in (409, 422):
            raise StateConflict(f"PUT {branch}/{STATE_PATH} conflict: HTTP {exc.code}") from exc
        detail = exc.read().decode("utf-8", "replace")[:300] if exc.fp else ""
        raise StateConflict(f"PUT {branch}/{STATE_PATH} failed: HTTP {exc.code} {detail}") from exc


def update_state_pulses(
    repo: str,
    token: str | None,
    incoming: list[dict],
    now: datetime,
    ttl_seconds: int = ACTIVITY_TTL_SECONDS,
    *,
    branch: str = STATE_BRANCH,
    max_attempts: int = 6,
    api_call_fn=None,
) -> list[dict]:
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            existing, sha = load_state_pulses(repo, token, branch=branch, api_call_fn=api_call_fn)
            merged = merge_pulses(existing, incoming, now, ttl_seconds)
            if merged == existing:
                return merged
            save_state_pulses(repo, token, merged, sha, branch=branch, api_call_fn=api_call_fn)
            return merged
        except StateConflict as exc:
            last_error = exc
            time.sleep(0.35 + attempt * 0.55)
    raise SystemExit(f"could not update {branch}/{STATE_PATH}: {last_error}")


def build_site(out_dir: Path, site_dir: Path, board: dict) -> None:
    if not site_dir.is_dir():
        raise SystemExit(f"site directory not found: {site_dir}")
    resolved_site = site_dir.resolve()
    resolved_out = out_dir.resolve()
    if resolved_out == resolved_site or resolved_site in resolved_out.parents or resolved_out in resolved_site.parents:
        raise SystemExit(f"refusing to overwrite overlapping site/output path: out={out_dir}, site={site_dir}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        site_dir,
        out_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("*.json", ".DS_Store", "*.map"),
    )
    (out_dir / "active.json").write_text(
        json.dumps(board, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")


def _event_api_getter(repo: str, token: str | None):
    def getter(path: str):
        try:
            return api_call(repo, path, token)
        except Exception:
            return None
    return getter


def cmd_build(args: argparse.Namespace) -> int:
    now = parse_ts(args.now) if args.now else utcnow()
    if now is None:
        raise SystemExit(f"invalid --now timestamp: {args.now}")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if args.fixture:
        issues = load_fixture(args.fixture)
        pulses = load_pulses_fixture(args.pulses_fixture) if args.pulses_fixture else []
    else:
        event_name = os.environ.get("GITHUB_EVENT_NAME", "")
        payload: dict = {}
        event_path = os.environ.get("GITHUB_EVENT_PATH")
        if event_path and Path(event_path).is_file():
            try:
                loaded = json.loads(Path(event_path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, json.JSONDecodeError):
                payload = {}
        incoming = extract_event_pulses(
            event_name,
            payload,
            args.repo,
            now,
            ttl_seconds=args.activity_ttl,
            api_get=_event_api_getter(args.repo, token),
        )
        pulses = update_state_pulses(
            args.repo,
            token,
            incoming,
            now,
            args.activity_ttl,
            branch=args.state_branch,
        )
        issues = fetch_issues(args.repo, token=token, now=now)
    board = build_board(
        issues,
        now=now,
        repo=args.repo,
        activity=pulses,
        activity_ttl_seconds=args.activity_ttl,
    )
    out_dir = Path(args.out)
    build_site(out_dir, Path(args.site), board)
    counts = board["counts"]
    print(
        f"built {out_dir}/active.json: {counts['active']} active "
        f"({counts['activity']} live, {counts['claims']} pinned), "
        f"{counts['stale']} stale, {counts['overlap_pairs']} overlap pair(s), "
        f"{len(board['recently_closed'])} recently closed"
    )
    print(f"generated_at {iso(now)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="fetch issues/activity and write the static billboard bundle")
    build.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/name (default: {DEFAULT_REPO})")
    build.add_argument("--site", default="site/billboard", help="source static site directory")
    build.add_argument("--out", default="_site", help="output directory for GitHub Pages")
    build.add_argument("--fixture", help="local JSON fixture instead of the GitHub API")
    build.add_argument("--pulses-fixture", help="local JSON list of activity pulses (preview/tests)")
    build.add_argument("--activity-ttl", type=int, default=ACTIVITY_TTL_SECONDS,
                       help=f"automatic activity TTL in seconds (default: {ACTIVITY_TTL_SECONDS})")
    build.add_argument("--state-branch", default=STATE_BRANCH, help=f"pulse state branch (default: {STATE_BRANCH})")
    build.add_argument("--now", help="override current time (ISO-8601, for tests/preview)")
    build.set_defaults(func=cmd_build)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
