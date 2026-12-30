#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build the static active-workstream billboard for GitHub Pages.

The registry lives in GitHub Issues labeled ``active-workstream`` (one issue per
short-lived claim). This script fetches those issues, computes overlap/staleness
state, copies the static site from ``site/billboard/``, and writes
``active.json`` next to it.

    # Used by .github/workflows/active-billboard.yml
    GITHUB_TOKEN=... python3 tools/active_billboard.py build \
        --repo SergiioB/xe-serve --site site/billboard --out _site

    # Offline preview / tests
    python3 tools/active_billboard.py build --fixture issues.json \
        --site site/billboard --out _site --now 2026-12-29T12:00:00Z
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from active_workstreams import (  # noqa: E402
    DEFAULT_REPO,
    LABEL,
    build_board,
    iso,
    parse_ts,
    utcnow,
)


def _api_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "xe-serve-active-billboard",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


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
        url = f"https://api.github.com/repos/{repo}/issues?{params}"
        req = urllib.request.Request(url, headers=_api_headers(token))
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:400]
            raise SystemExit(f"GitHub API error {exc.code} fetching {url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"GitHub API unreachable ({url}): {exc.reason}") from exc
        if not isinstance(batch, list):
            raise SystemExit(f"Unexpected GitHub API response from {url}: expected a list")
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
    """Fetch all open workstream issues plus closed ones updated in the last 48h.

    Querying open and recently-closed issues separately ensures long-lived open
    claims are never pushed past the pagination window by historical closed
    issues.
    """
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
    # Drop dev-only fixture files or stray JSON from the source tree.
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
    # Pages serves /robots.txt at the origin root only; keep deployment self-contained.
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")


def cmd_build(args: argparse.Namespace) -> int:
    now = parse_ts(args.now) if args.now else utcnow()
    if now is None:
        raise SystemExit(f"invalid --now timestamp: {args.now}")
    if args.fixture:
        issues = load_fixture(args.fixture)
    else:
        issues = fetch_issues(
            args.repo,
            token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
            now=now,
        )
    # The fixture may contain pull requests (GitHub's issues API does); build_board filters them.
    board = build_board(issues, now=now, repo=args.repo)
    out_dir = Path(args.out)
    build_site(out_dir, Path(args.site), board)
    counts = board["counts"]
    print(
        f"built {out_dir}/active.json: {counts['active']} active, "
        f"{counts['stale']} stale, {counts['overlap_pairs']} overlap pair(s), "
        f"{len(board['recently_closed'])} recently closed"
    )
    print(f"generated_at {iso(now)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="fetch issues and write the static billboard bundle")
    build.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/name (default: {DEFAULT_REPO})")
    build.add_argument("--site", default="site/billboard", help="source static site directory")
    build.add_argument("--out", default="_site", help="output directory for GitHub Pages")
    build.add_argument("--fixture", help="local JSON fixture instead of the GitHub API")
    build.add_argument("--now", help="override current time (ISO-8601, for tests/preview)")
    build.set_defaults(func=cmd_build)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
