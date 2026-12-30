#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Agent CLI for the xe-serve active-workstream billboard.

The billboard is automatic by default: pushes/commits and PR opens/updates
appear live for 2 minutes and each new signal renews presence. Use ``pulse``
for long uncommitted local work when you have repo write access, and the
optional ``claim`` issue for pinned/long-running work visible to everyone.

    python3 tools/active_agents.py check --area src/qwen4_model.cpp --area engine:qwen4
    python3 tools/active_agents.py claim --topic "Qwen4 MTP decode experiment" \
        --areas "src/qwen4_model.cpp,kernels/qwen4_mtp*" --branch perf/qwen4-mtp --ttl 24
    python3 tools/active_agents.py pulse --topic "Local Qwen4 refactor" \
        --areas "src/qwen4_model.cpp" --ttl 120

While working:

    python3 tools/active_agents.py list
    python3 tools/active_agents.py touch 123
    python3 tools/active_agents.py update 123 --status review --pr 544

When done or parked:

    python3 tools/active_agents.py release 123

Claims are public GitHub Issues labeled ``active-workstream``. They are
advisory: check overlapping claims and coordinate before touching the same
area. Use ``--fixture FILE`` on ``list``/``check`` for offline tests.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from active_workstreams import (  # noqa: E402
    BILLBOARD_URL,
    DEFAULT_REPO,
    DEFAULT_TTL_HOURS,
    LABEL,
    VALID_STATUSES,
    build_board,
    find_public_leaks,
    normalize_issue,
    overlap_shared,
    parse_areas,
    parse_pr,
    parse_ts,
    parse_ttl,
    render_issue_body,
    short_age,
    utcnow,
)

GH_FIELDS = (
    "number,title,body,url,state,createdAt,updatedAt,closedAt,author,labels"
)

_DEFAULT_BRANCHES = frozenset({"main", "master", "HEAD"})


class CliError(RuntimeError):
    pass


def gh(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        r = subprocess.run(["gh", *args], capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise CliError("the GitHub CLI (`gh`) is not installed or not on PATH") from exc
    if check and r.returncode != 0:
        detail = (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
        raise CliError(f"gh {' '.join(args[:2])} failed: {detail}")
    return r


def gh_stdin(args: list[str], input_text: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        r = subprocess.run(["gh", *args], input=input_text, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise CliError("the GitHub CLI (`gh`) is not installed or not on PATH") from exc
    if check and r.returncode != 0:
        detail = (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
        raise CliError(f"gh {' '.join(args[:2])} failed: {detail}")
    return r


def current_login() -> str:
    r = gh(["api", "user", "--jq", ".login"], check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def default_agent() -> str:
    if os.environ.get("XE_AGENT_NAME"):
        return os.environ["XE_AGENT_NAME"].strip()
    return current_login() or "unknown"


def is_maintainer(repo: str) -> bool:
    r = gh(["api", f"repos/{repo}", "--jq", ".permissions.push or .permissions.maintain or .permissions.admin"], check=False)
    return r.returncode == 0 and r.stdout.strip().lower() == "true"


def _agent_handles(agent: str) -> set[str]:
    """Extract explicit @handles (or a bare handle) from an Agent / owner field."""
    text = str(agent or "").strip()
    handles = {match.lower() for match in re.findall(r"@([A-Za-z0-9-]{1,39})", text)}
    bare = text.lstrip("@")
    if re.fullmatch(r"[A-Za-z0-9-]{1,39}", bare):
        handles.add(bare.lower())
    return handles


def authorize_claim_action(item: dict, repo: str, action: str) -> None:
    """Issue author, named agent/owner handle, or maintainer may mutate a claim."""
    login = current_login().lower()
    author = str(item.get("author") or "").lower()
    if login and author and login == author:
        return
    if login and login in _agent_handles(item.get("agent", "")):
        return
    if is_maintainer(repo):
        return
    who = f"@{author}" if author else "its author"
    raise CliError(
        f"only {who}, the agent/owner handle named in the claim, or a repo maintainer can {action} "
        f"claim #{item['number']} (you are @{login or 'unknown'})"
    )


def detect_current_branch() -> str:
    """Fill the public branch/worktree name from the current checkout, never a local path."""
    try:
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
    except OSError:
        return ""
    branch = (r.stdout or "").strip()
    if r.returncode != 0 or not branch or branch in _DEFAULT_BRANCHES:
        return ""
    return branch[:120]


def enforce_public_safety(fields: dict) -> None:
    findings = find_public_leaks(fields)
    if findings:
        raise CliError(
            "refusing to publish unsafe public claim content (" + "; ".join(findings) + "). "
            "Remove private paths, IPs, credentials, or prompts and retry."
        )


def parse_pr_arg(raw: str | None, *, allow_clear: bool = False) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if allow_clear and stripped.lower() in ("", "none", "null", "-"):
        return None
    pr = parse_pr(stripped)
    if pr is None:
        raise CliError(f"invalid --pr value {raw!r} (expected a PR number like 544 or a GitHub PR URL)")
    return pr


def resolve_now(raw: str | None):
    if not raw:
        return utcnow()
    dt = parse_ts(raw)
    if dt is None:
        raise CliError(f"invalid --now timestamp: {raw!r}")
    return dt


def fetch_issues(repo: str, state: str = "all", limit: int = 300) -> list[dict]:
    r = gh([
        "issue", "list", "--repo", repo, "--label", LABEL,
        "--state", state, "--limit", str(limit), "--json", GH_FIELDS,
    ])
    try:
        data = json.loads(r.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise CliError(f"gh returned invalid JSON: {exc}") from exc
    return data if isinstance(data, list) else []


def load_fixture(path: str) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(f"cannot read fixture {path}: {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("issues"), list):
        return data["issues"]
    if isinstance(data, list):
        return data
    raise CliError(f"{path}: expected a JSON list of issues or {{\"issues\": [...]}}")


def ensure_label(repo: str) -> None:
    """Create the active-workstream label if missing without clobbering existing styling."""
    gh([
        "label", "create", LABEL, "--repo", repo,
        "--color", "111111",
        "--description", "Active workstream claim for the public coordination billboard",
    ], check=False)


def issue_payload(number: int, repo: str) -> dict:
    r = gh(["issue", "view", str(number), "--repo", repo, "--json", GH_FIELDS])
    try:
        raw = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        raise CliError(f"gh returned invalid JSON: {exc}") from exc
    item = normalize_issue(raw, repo=repo)
    if item is None:
        raise CliError(f"issue #{number} is not a workstream claim")
    labels = {lbl.strip().lower() for lbl in item.get("labels") or []}
    if LABEL not in labels:
        raise CliError(
            f"issue #{number} does not carry the '{LABEL}' label; refusing to modify a non-workstream issue"
        )
    return item


def collect_areas(values: list[str] | None) -> list[str]:
    if not values:
        return []
    return parse_areas(values)


def print_board(board: dict) -> None:
    entries = board["entries"]
    fresh = [e for e in entries if not e["stale"]]
    stale = [e for e in entries if e["stale"]]
    print(f"xe-serve active workstreams · {BILLBOARD_URL}")
    if not entries:
        print("No open workstream claims.")
    for entry in fresh:
        areas = ", ".join(entry["areas"]) or "—"
        overlap = ""
        if entry["overlaps"]:
            overlap = " | OVERLAP " + ", ".join(
                f"#{o['number']} ({'/'.join(o['shared'])})" for o in entry["overlaps"]
            )
        branch = f" branch={entry['branch']}" if entry["branch"] else ""
        pr = f" PR=#{entry['pr']}" if entry["pr"] else ""
        expires = short_age(max(0, entry["expires_in_seconds"])) if entry["expires_in_seconds"] >= 0 else "expired"
        print(
            f"#{entry['number']} [{entry['status']}] {entry['agent']} · {entry['topic']}\n"
            f"    areas: {areas}{branch}{pr}\n"
            f"    updated {short_age(entry['idle_seconds'])} ago · lease {expires} left{overlap}"
        )
    if stale:
        print(f"\nStale ({len(stale)}) — not counted as active:")
        for entry in stale:
            print(f"#{entry['number']} {entry['agent']} · {entry['topic']} (last update {short_age(entry['idle_seconds'])} ago)")
    counts = board["counts"]
    if counts["overlap_pairs"]:
        print(f"\n⚠ {counts['overlap_pairs']} overlapping pair(s) — coordinate before branching.")


def fetch_live_pulses(repo: str) -> list[dict]:
    """Read current automatic activity pulses from the public state branch via gh."""
    r = gh(
        ["api", "-H", "Accept: application/vnd.github.raw",
         f"repos/{repo}/contents/pulses.json?ref=billboard-state"],
        check=False,
    )
    if r.returncode != 0 or not (r.stdout or "").strip():
        return []
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return []
    pulses = data.get("pulses") if isinstance(data, dict) else data
    return [p for p in (pulses or []) if isinstance(p, dict)]


def cmd_check(args: argparse.Namespace) -> int:
    areas = collect_areas(args.areas)
    if not areas:
        raise CliError("provide at least one --areas/--area pattern (e.g. src/qwen4_model.cpp or engine:qwen4)")
    now = resolve_now(getattr(args, "now", None))
    exclude = getattr(args, "exclude", None)
    issues = load_fixture(args.fixture) if args.fixture else fetch_issues(args.repo, state="open")
    activity = [] if args.fixture else fetch_live_pulses(args.repo)
    board = build_board(issues, now=now, repo=args.repo, activity=activity)
    fresh = [e for e in board["entries"] if not e["stale"]]
    hits = []
    for entry in fresh:
        if exclude is not None and entry["number"] == exclude:
            continue
        shared = overlap_shared(areas, entry["areas"])
        if shared:
            hits.append((entry, shared))

    if getattr(args, "json", False):
        payload = {
            "repo": args.repo,
            "areas": areas,
            "clear": not hits,
            "overlaps": [
                {
                    "key": entry.get("key"),
                    "kind": entry.get("kind", "claim"),
                    "number": entry.get("number"),
                    "status": entry["status"],
                    "agent": entry["agent"],
                    "topic": entry["topic"],
                    "branch": entry["branch"],
                    "pr": entry["pr"],
                    "url": entry["url"],
                    "shared": shared,
                }
                for entry, shared in hits
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 2 if hits else 0

    if not hits:
        print(f"✓ No active workstream overlaps {', '.join(areas)}.")
        return 0
    print(f"⚠ {len(hits)} active workstream(s) overlap {', '.join(areas)}:")
    for entry, shared in hits:
        if entry.get("kind") == "activity":
            ident = f"PR #{entry['pr']}" if entry.get("pr") else "live"
            label = f"[live/{entry.get('source', 'activity')}]"
        else:
            ident = f"#{entry['number']}"
            label = f"[{entry['status']}]"
        pr = f" · PR #{entry['pr']}" if entry.get("pr") else ""
        print(
            f"  {ident} {label} {entry['agent']} · {entry['topic']}\n"
            f"      shared: {', '.join(shared)} · branch: {entry['branch'] or '—'}{pr}\n"
            f"      {entry['url']}"
        )
    print("Coordinate on the issue/PR (or pick a non-overlapping scope) before starting.")
    return 2


def _create_claim_issue(repo: str, title: str, body: str) -> subprocess.CompletedProcess[str]:
    cmd = [
        "issue", "create", "--repo", repo,
        "--title", title, "--label", LABEL, "--body", body,
    ]
    r = gh(cmd, check=False)
    if r.returncode == 0:
        return r
    detail = (r.stderr or r.stdout).strip()
    lower = detail.lower()
    if "not found" in lower or "does not exist" in lower:
        ensure_label(repo)
        r = gh(cmd, check=False)
        if r.returncode == 0:
            return r
        detail = (r.stderr or r.stdout).strip()
        lower = detail.lower()
    if "label" in lower and ("permission" in lower or "403" in lower or "forbidden" in lower or "could not add label" in lower):
        form_url = f"https://github.com/{repo}/issues/new?template=active-workstream.yml"
        raise CliError(
            f"GitHub rejected `--label {LABEL}` via CLI ({detail}). "
            f"Without repo triage/write access, open the claim via the web form instead (GitHub applies the label automatically): {form_url}"
        )
    raise CliError(f"gh issue create failed: {detail or f'exit {r.returncode}'}")


def cmd_claim(args: argparse.Namespace) -> int:
    areas = collect_areas(args.areas)
    if not args.topic.strip():
        raise CliError("--topic is required")
    if not areas:
        raise CliError("provide at least one --areas/--area pattern (e.g. src/qwen4_model.cpp or engine:qwen4)")
    pr = parse_pr_arg(args.pr, allow_clear=False)
    ttl = parse_ttl(args.ttl)
    branch = args.branch.strip() if args.branch is not None else detect_current_branch()
    fields = {
        "topic": args.topic.strip(),
        "agent": (args.agent or default_agent()).strip(),
        "status": args.status,
        "areas": areas,
        "branch": branch,
        "pr": pr,
        "gpu": (args.gpu or "").strip(),
        "ttl_hours": ttl,
        "notes": (args.notes or "").strip(),
    }
    enforce_public_safety(fields)
    if args.branch is None and branch:
        print(f"branch auto-filled from current worktree: {branch}")
    body = render_issue_body(fields)
    # First show any existing overlaps so the claimant can coordinate immediately.
    check_ns = argparse.Namespace(repo=args.repo, areas=areas, fixture=None, json=False, exclude=None, now=None)
    try:
        rc = cmd_check(check_ns)
    except CliError as exc:
        print(f"note: overlap check skipped ({exc})", file=sys.stderr)
        rc = 0
    if rc == 2 and not args.allow_overlap:
        print("Aborting claim because of an overlap; re-run with --allow-overlap after coordinating.", file=sys.stderr)
        return 2
    title = f"[workstream] {fields['topic']}"
    r = _create_claim_issue(args.repo, title, body)
    url = (r.stdout or "").strip().splitlines()[-1] if (r.stdout or "").strip() else ""
    number = url.rstrip("/").rsplit("/", 1)[-1] if url else "?"
    print(f"Claimed workstream #{number}: {url}")
    print(f"Board: {BILLBOARD_URL} (updates on issue/comment events and every 15 min)")
    print(f"Renew: python3 tools/active_agents.py touch {number} · Release: python3 tools/active_agents.py release {number}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    item = issue_payload(args.number, args.repo)
    authorize_claim_action(item, args.repo, "update")
    fields = {
        "topic": item["topic"],
        "agent": item["agent"],
        "status": item["status"],
        "areas": item["areas"],
        "branch": item["branch"],
        "pr": item["pr"],
        "gpu": item["gpu"],
        "ttl_hours": item["ttl_hours"],
        "notes": item["notes"],
    }
    if args.topic is not None:
        topic = args.topic.strip()
        if not topic:
            raise CliError("--topic cannot be empty")
        fields["topic"] = topic
    if args.agent is not None:
        agent = args.agent.strip()
        if not agent:
            raise CliError("--agent cannot be empty")
        fields["agent"] = agent
    if args.status is not None:
        fields["status"] = args.status
    if args.areas is not None:
        fields["areas"] = collect_areas(args.areas)
        if not fields["areas"]:
            raise CliError("--areas cannot be empty")
    if args.branch is not None:
        fields["branch"] = args.branch.strip()
    if args.pr is not None:
        fields["pr"] = parse_pr_arg(args.pr, allow_clear=True)
    if args.gpu is not None:
        fields["gpu"] = args.gpu.strip()
    if args.ttl is not None:
        fields["ttl_hours"] = parse_ttl(args.ttl)
    if args.notes is not None:
        fields["notes"] = args.notes.strip()
    enforce_public_safety(fields)
    body = render_issue_body(fields)
    title = f"[workstream] {fields['topic']}"
    gh([
        "issue", "edit", str(args.number), "--repo", args.repo,
        "--title", title, "--body", body,
    ])
    print(f"Updated workstream #{args.number}: {item['url']}")
    if args.areas is not None and item.get("state") == "open":
        try:
            check_ns = argparse.Namespace(
                repo=args.repo, areas=fields["areas"], fixture=None, json=False, exclude=args.number, now=None,
            )
            cmd_check(check_ns)
        except CliError:
            pass
    return 0


def cmd_touch(args: argparse.Namespace) -> int:
    item = issue_payload(args.number, args.repo)
    if item.get("state") == "closed":
        raise CliError(f"workstream #{args.number} is closed; reopen it or open a new claim instead of renewing")
    authorize_claim_action(item, args.repo, "renew")
    stamp = utcnow().replace(microsecond=0).isoformat().replace("+00:00", "Z")
    gh([
        "issue", "comment", str(args.number), "--repo", args.repo,
        "--body", f"<!-- workstream-lease --> Lease renewed {stamp}.",
    ])
    print(f"Renewed lease for workstream #{args.number} (TTL resets from issue update time).")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    item = issue_payload(args.number, args.repo)
    authorize_claim_action(item, args.repo, "release")
    if item.get("state") == "closed":
        print(f"Workstream #{args.number} is already closed.")
        return 0
    gh([
        "issue", "close", str(args.number), "--repo", args.repo,
        "--comment", "Released from the active workstream billboard.",
    ])
    print(f"Released workstream #{args.number}.")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    now = resolve_now(getattr(args, "now", None))
    issues = load_fixture(args.fixture) if args.fixture else fetch_issues(args.repo, state="open")
    board = build_board(issues, now=now, repo=args.repo)
    if args.json:
        print(json.dumps(board, indent=2, ensure_ascii=False))
    else:
        print_board(board)
    return 0


def cmd_board(_args: argparse.Namespace) -> int:
    print(BILLBOARD_URL)
    return 0


def parse_pulse_ttl(raw: str | int | None) -> int:
    if raw is None:
        return 120
    m = re.search(r"(\d+)", str(raw))
    if not m:
        return 120
    return max(30, min(900, int(m.group(1))))


def build_pulse_payload(args: argparse.Namespace) -> dict:
    topic = args.topic.strip()
    if not topic:
        raise CliError("--topic is required")
    areas = collect_areas(args.areas)
    if not areas:
        raise CliError("provide at least one --areas/--area pattern (e.g. src/qwen4_model.cpp or engine:qwen4)")
    login = current_login()
    agent = (args.agent or os.environ.get("XE_AGENT_NAME") or (f"@{login}" if login else "")).strip()
    if not agent:
        raise CliError("could not determine agent; pass --agent or authenticate gh")
    branch = args.branch.strip() if args.branch is not None else detect_current_branch()
    ttl = parse_pulse_ttl(args.ttl)
    fields = {
        "topic": topic,
        "agent": agent,
        "areas": areas,
        "branch": branch,
        "notes": (args.notes or "").strip(),
    }
    enforce_public_safety(fields)
    client_payload = {
        "topic": topic,
        "agent": agent,
        "areas": areas,
        "branch": branch,
        "ttl_seconds": ttl,
    }
    if fields["notes"]:
        client_payload["notes"] = fields["notes"]
    return {"event_type": "billboard-pulse", "client_payload": client_payload}


def cmd_pulse(args: argparse.Namespace) -> int:
    payload = build_pulse_payload(args)
    r = gh_stdin(
        ["api", "-X", "POST", f"repos/{args.repo}/dispatches", "--input", "-"],
        json.dumps(payload),
        check=False,
    )
    if r.returncode != 0:
        detail = (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
        lower = detail.lower()
        if any(tok in lower for tok in ("403", "404", "not found", "permission", "forbidden", "resource not accessible")):
            raise CliError(
                "sending a live pulse needs write access to the repository (repository_dispatch). "
                "From a fork or without write access, open an optional pinned claim via the web form: "
                f"https://github.com/{args.repo}/issues/new?template=active-workstream.yml "
                f"(detail: {detail})"
            )
        raise CliError(f"gh api dispatches failed: {detail}")
    ttl = payload["client_payload"]["ttl_seconds"]
    print(f"Pulse sent; live on the board for ~{ttl}s (renew by pushing a commit or pulsing again).")
    print(f"Board: {BILLBOARD_URL}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check, claim, renew, and release xe-serve active workstreams on the public billboard.",
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo (default: {DEFAULT_REPO})")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="check an area against active claims (exit 2 on overlap)")
    p_check.add_argument("--areas", "--area", dest="areas", action="append", default=[],
                         help="path/glob or tag (repeatable, comma-separated allowed)")
    p_check.add_argument("--exclude", type=int, default=None,
                         help="ignore this claim issue number when checking overlaps")
    p_check.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_check.add_argument("--fixture", help="local JSON fixture instead of GitHub")
    p_check.add_argument("--now", help="override current time (ISO-8601, for offline fixture tests)")
    p_check.set_defaults(func=cmd_check)

    p_claim = sub.add_parser("claim", help="open an active-workstream claim issue")
    p_claim.add_argument("--topic", required=True)
    p_claim.add_argument("--areas", "--area", dest="areas", action="append", default=[],
                         help="path/glob or tag (repeatable, comma-separated allowed)")
    p_claim.add_argument("--agent", default=None, help="display name/owner (default: XE_AGENT_NAME or gh login)")
    p_claim.add_argument("--status", choices=VALID_STATUSES, default="active")
    p_claim.add_argument("--branch", default=None,
                         help="public branch/worktree name (default: auto-detected from current checkout; pass '' to omit)")
    p_claim.add_argument("--pr", default=None)
    p_claim.add_argument("--gpu", default="")
    p_claim.add_argument("--ttl", default=f"{DEFAULT_TTL_HOURS}h")
    p_claim.add_argument("--notes", default="")
    p_claim.add_argument("--allow-overlap", action="store_true",
                         help="claim anyway after coordinating an overlapping area")
    p_claim.set_defaults(func=cmd_claim)

    p_update = sub.add_parser("update", help="edit a claim's fields")
    p_update.add_argument("number", type=int)
    p_update.add_argument("--topic")
    p_update.add_argument("--agent")
    p_update.add_argument("--status", choices=VALID_STATUSES)
    p_update.add_argument("--areas", "--area", dest="areas", action="append", default=None)
    p_update.add_argument("--branch")
    p_update.add_argument("--pr")
    p_update.add_argument("--gpu")
    p_update.add_argument("--ttl")
    p_update.add_argument("--notes")
    p_update.set_defaults(func=cmd_update)

    p_touch = sub.add_parser("touch", help="renew a claim's lease")
    p_touch.add_argument("number", type=int)
    p_touch.set_defaults(func=cmd_touch)

    p_release = sub.add_parser("release", help="close/release a claim")
    p_release.add_argument("number", type=int)
    p_release.set_defaults(func=cmd_release)

    p_list = sub.add_parser("list", help="list active claims and overlaps")
    p_list.add_argument("--fixture", help="local JSON fixture instead of GitHub")
    p_list.add_argument("--now", help="override current time (ISO-8601, for offline fixture tests)")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_board = sub.add_parser("board", help="print the billboard URL")
    p_board.set_defaults(func=cmd_board)

    p_pulse = sub.add_parser("pulse", help="send a short live heartbeat for local uncommitted work (needs repo write)")
    p_pulse.add_argument("--topic", required=True)
    p_pulse.add_argument("--areas", "--area", dest="areas", action="append", default=[],
                         help="path/glob or tag (repeatable, comma-separated allowed)")
    p_pulse.add_argument("--agent", default=None, help="display name/owner (default: XE_AGENT_NAME or @gh login)")
    p_pulse.add_argument("--branch", default=None,
                         help="public branch/worktree name (default: auto-detected; pass '' to omit)")
    p_pulse.add_argument("--ttl", default="120", help="presence TTL in seconds (30-900, default: 120)")
    p_pulse.add_argument("--notes", default="")
    p_pulse.set_defaults(func=cmd_pulse)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
