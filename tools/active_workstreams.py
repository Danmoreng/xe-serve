#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Shared model, parser, and overlap checks for xe-serve active workstreams.

Used by:
  - tools/active_agents.py    (agent CLI: check / claim / update / touch / release / list)
  - tools/active_billboard.py (GitHub Pages build: issues -> active.json + site)
  - tests/test_active_billboard.py

Source of truth is GitHub Issues labeled ``active-workstream``. Each issue is
one short-lived claim. This module has no network or third-party dependencies.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

DEFAULT_REPO = "SergiioB/xe-serve"
BILLBOARD_URL = "https://sergiiob.github.io/xe-serve/"
LABEL = "active-workstream"
DEFAULT_TTL_HOURS = 24
VALID_STATUSES = ("active", "review", "blocked")
ALLOWED_STATUS_TEXT = {
    "active": "active",
    "in progress": "active",
    "wip": "active",
    "review": "review",
    "in review": "review",
    "blocked": "blocked",
}

# Issue-form headings (normalized: lowercase, collapsed whitespace).
HEADING_MAP = {
    "topic": "topic",
    "agent / owner": "agent",
    "agent/owner": "agent",
    "agent": "agent",
    "owner": "agent",
    "status": "status",
    "areas": "areas",
    "areas (paths or tags)": "areas",
    "branch": "branch",
    "branch / worktree": "branch",
    "worktree / branch": "branch",
    "worktree": "branch",
    "pull request": "pr",
    "pr": "pr",
    "hardware / gpu": "gpu",
    "hardware/gpu": "gpu",
    "hardware": "gpu",
    "gpu": "gpu",
    "lease (ttl)": "ttl",
    "lease": "ttl",
    "ttl": "ttl",
    "notes": "notes",
    "note": "notes",
    "public-safety check": "ack",
    "public safety check": "ack",
}

AREA_STOPWORDS = {
    "src", "include", "tests", "test", "tools", "docs", "kernels", "kernel",
    "scripts", "site", "billboard", "engine", "model", "models", "runtime",
    "core", "common", "shared", "support", "python", "json", "yaml", "yml",
    "cpp", "hpp", "cl", "txt", "md", "sh", "py", "the", "and", "for", "with",
    "from", "into", "new", "add", "fix", "perf", "feat", "docs", "agent",
    "agents", "workstream", "active", "public", "data", "code", "file", "files",
    "xe2", "b70", "b60", "b580", "b570", "b50", "b65", "x", "xx",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
_TTL_RE = re.compile(r"(\d+)\s*h?", re.I)
_PR_RE = re.compile(r"(?:/pull/|#)?(\d+)")
_DIR_GLOB_SUFFIX_RE = re.compile(r"(?:/\*\*|/\*)$")

_PRIVATE_LEAK_PATTERNS = (
    ("local home path", re.compile(r"(?<![\w/])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("local Windows path", re.compile(r"\b[A-Za-z]:\\Users\\[^\s\\]+")),
    ("private IP address", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?![\d.])"
    )),
    ("credential/token", re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})\b"
    )),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_ts(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp from GitHub REST or ``gh`` JSON output."""
    if not value:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_text(value: Any, limit: int) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text in ("_No response_", "No response", "None", "-"):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def normalize_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def heading_key(text: str) -> str | None:
    norm = normalize_heading(text)
    if norm in HEADING_MAP:
        return HEADING_MAP[norm]
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", norm)
    return HEADING_MAP.get(stripped)


def parse_areas(value: Any) -> list[str]:
    """Split one or more area fields into unique, cleaned path/tag patterns."""
    if value is None:
        return []
    raw_items: Iterable[Any]
    if isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = [value]
    areas: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for chunk in re.split(r"[\n,;]+", str(item)):
            area = re.sub(r"^\s*[-*]\s+", "", chunk.strip())
            area = area.strip().strip("`\"'").strip()
            area = re.sub(r"\s+", " ", area)
            if not area or area in ("_No response_", "No response", "None", "-"):
                continue
            if len(area) > 120:
                area = area[:120].rstrip()
            key = area.lower()
            if key in seen:
                continue
            seen.add(key)
            areas.append(area)
            if len(areas) >= 24:
                return areas
    return areas


def parse_ttl(value: Any) -> int:
    if value is None:
        return DEFAULT_TTL_HOURS
    if isinstance(value, (int, float)):
        hours = int(value)
    else:
        m = _TTL_RE.search(str(value).strip())
        if not m:
            return DEFAULT_TTL_HOURS
        hours = int(m.group(1))
    return max(1, min(720, hours))


def parse_pr(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    m = _PR_RE.search(str(value).strip())
    if not m:
        return None
    number = int(m.group(1))
    return number if number > 0 else None


def normalize_status(value: Any) -> str:
    if not value:
        return "active"
    norm = re.sub(r"\s+", " ", str(value).strip().lower())
    return ALLOWED_STATUS_TEXT.get(norm, "active")


def parse_issue_body(body: str | None) -> dict[str, Any]:
    """Extract the structured fields from an issue-form or CLI-generated body."""
    fields: dict[str, Any] = {
        "topic": "",
        "agent": "",
        "status": "active",
        "areas": [],
        "branch": "",
        "pr": None,
        "gpu": "",
        "ttl_hours": DEFAULT_TTL_HOURS,
        "notes": "",
    }
    sections: dict[str, list[str]] = {}
    current: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current is not None and current in ("topic", "agent", "status", "areas", "branch", "pr", "gpu", "ttl", "notes"):
            sections[current] = buffer.copy()

    for line in (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = _HEADING_RE.match(line)
        if m:
            flush()
            current = heading_key(m.group(1))
            buffer = []
        elif current is not None:
            buffer.append(line)
    flush()

    def joined(key: str) -> str:
        return "\n".join(sections.get(key, [])).strip()

    fields["topic"] = _clean_text(joined("topic"), 160)
    fields["agent"] = _clean_text(joined("agent"), 80)
    fields["status"] = normalize_status(joined("status"))
    fields["areas"] = parse_areas(joined("areas"))
    fields["branch"] = _clean_text(joined("branch"), 120).strip("`")
    fields["pr"] = parse_pr(joined("pr"))
    fields["gpu"] = _clean_text(joined("gpu"), 80)
    fields["ttl_hours"] = parse_ttl(joined("ttl"))
    fields["notes"] = _clean_text(joined("notes"), 1000)
    return fields


def render_issue_body(fields: dict[str, Any]) -> str:
    """Render a canonical issue body (same headings as the issue form)."""
    areas = parse_areas(fields.get("areas"))
    pr = parse_pr(fields.get("pr"))
    ttl = parse_ttl(fields.get("ttl_hours", fields.get("ttl")))

    def value_or_none(value: Any) -> str:
        text = _clean_text(value, 1000)
        return text if text else "_No response_"

    lines = [
        "### Topic",
        value_or_none(fields.get("topic")),
        "",
        "### Agent / owner",
        value_or_none(fields.get("agent")),
        "",
        "### Status",
        normalize_status(fields.get("status")),
        "",
        "### Areas",
        "\n".join(areas) if areas else "_No response_",
        "",
        "### Branch",
        value_or_none(fields.get("branch")),
        "",
        "### Pull request",
        str(pr) if pr else "_No response_",
        "",
        "### Hardware / GPU",
        value_or_none(fields.get("gpu")),
        "",
        "### Lease (TTL)",
        f"{ttl}h",
        "",
        "### Notes",
        value_or_none(fields.get("notes")),
        "",
    ]
    return "\n".join(lines)


def find_public_leaks(fields: dict[str, Any]) -> list[str]:
    """Return public-safety findings for claim fields (empty list = safe)."""
    findings: list[str] = []
    for key, value in fields.items():
        if key in ("ttl_hours", "pr", "status"):
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            text = str(item or "")
            if not text:
                continue
            for label, rx in _PRIVATE_LEAK_PATTERNS:
                if rx.search(text):
                    findings.append(f"{key}: contains a {label}")
    return sorted(set(findings))


def _issue_labels(raw: dict[str, Any]) -> list[str]:
    labels = raw.get("labels") or []
    names: list[str] = []
    for label in labels:
        if isinstance(label, str):
            names.append(label)
        elif isinstance(label, dict) and label.get("name"):
            names.append(str(label["name"]))
    return names


def _issue_author(raw: dict[str, Any]) -> str:
    author = raw.get("author") or raw.get("user") or {}
    if isinstance(author, dict):
        return str(author.get("login") or author.get("name") or "")
    return str(author or "")


def normalize_issue(raw: dict[str, Any], repo: str = DEFAULT_REPO) -> dict[str, Any] | None:
    """Normalize REST or ``gh`` CLI issue JSON into one common shape."""
    if not isinstance(raw, dict):
        return None
    if raw.get("pull_request") is not None:
        return None
    try:
        number = int(raw.get("number"))
    except (TypeError, ValueError):
        return None
    url = str(raw.get("html_url") or raw.get("url") or f"https://github.com/{repo}/issues/{number}")
    state = str(raw.get("state") or "open").strip().lower()
    body = raw.get("body")
    fields = parse_issue_body(body if isinstance(body, str) else "")
    title = str(raw.get("title") or "").strip()
    topic = fields["topic"]
    if not topic:
        topic = re.sub(r"^\s*\[[^\]]+\]\s*", "", title).strip() or title or f"Workstream #{number}"
        fields["topic"] = _clean_text(topic, 160)
    author = _issue_author(raw)
    if not fields["agent"]:
        fields["agent"] = _clean_text(author, 80)
    created_dt = parse_ts(raw.get("created_at") or raw.get("createdAt"))
    updated_dt = parse_ts(raw.get("updated_at") or raw.get("updatedAt"))
    closed_dt = parse_ts(raw.get("closed_at") or raw.get("closedAt"))
    if created_dt is None:
        created_dt = updated_dt or utcnow()
    if updated_dt is None:
        updated_dt = created_dt
    if not fields["agent"]:
        fields["agent"] = "unknown"
    return {
        "number": number,
        "url": url,
        "title": title,
        "state": state,
        "labels": _issue_labels(raw),
        "author": author,
        "body": body if isinstance(body, str) else "",
        "topic": fields["topic"],
        "agent": fields["agent"],
        "status": fields["status"],
        "areas": fields["areas"],
        "branch": fields["branch"],
        "pr": fields["pr"],
        "gpu": fields["gpu"],
        "ttl_hours": fields["ttl_hours"],
        "notes": fields["notes"],
        "created_dt": created_dt,
        "updated_dt": updated_dt,
        "closed_dt": closed_dt,
    }


def _norm_area(area: str) -> str:
    return re.sub(r"\s+", " ", area.strip().lower().strip("`\"'"))


def _area_base(area: str) -> str:
    return _DIR_GLOB_SUFFIX_RE.sub("", area).rstrip("/")


def _is_directory_claim(area: str) -> bool:
    return area.endswith("/") or area.endswith("/**") or area.endswith("/*")


def _area_tokens(area: str) -> set[str]:
    tokens = _TOKEN_RE.findall(area.lower())
    return {tok for tok in tokens if len(tok) >= 3 and tok not in AREA_STOPWORDS}


def overlap_shared(areas_a: Iterable[str], areas_b: Iterable[str]) -> list[str]:
    """Return human-readable shared areas/keywords between two claims."""
    a_list = [a for a in (_norm_area(x) for x in areas_a) if a]
    b_list = [b for b in (_norm_area(x) for x in areas_b) if b]
    badges: set[str] = set()
    tokens: set[str] = set()
    for a in a_list:
        base_a = _area_base(a)
        toks_a = _area_tokens(a)
        for b in b_list:
            if a == b:
                badges.add(a)
                continue
            base_b = _area_base(b)
            if _is_directory_claim(a) and base_a and (b == base_a or b.startswith(base_a + "/")):
                badges.add(a)
                continue
            if _is_directory_claim(b) and base_b and (a == base_b or a.startswith(base_b + "/")):
                badges.add(b)
                continue
            shared = toks_a & _area_tokens(b)
            tokens.update(shared)
    # Avoid a redundant token badge when an exact/path badge already names it.
    filtered_tokens = {tok for tok in tokens if not any(tok in badge for badge in badges)}
    return sorted(badges | filtered_tokens)


def build_board(issues: Iterable[dict[str, Any]], now: datetime | None = None, repo: str = DEFAULT_REPO) -> dict[str, Any]:
    """Turn raw GitHub issues into the public ``active.json`` board document."""
    now = now or utcnow()
    parsed: list[dict[str, Any]] = []
    for raw in issues:
        item = normalize_issue(raw, repo=repo)
        if item is not None:
            parsed.append(item)

    open_entries: list[dict[str, Any]] = []
    closed_items: list[dict[str, Any]] = []

    for item in parsed:
        created_dt = item["created_dt"]
        updated_dt = item["updated_dt"]
        closed_dt = item["closed_dt"]
        ttl_hours = item["ttl_hours"]
        expires_dt = updated_dt + timedelta(hours=ttl_hours)
        stale = now > expires_dt
        pr = item["pr"]
        pr_url = f"https://github.com/{repo}/pull/{pr}" if pr else None
        public = {
            "number": item["number"],
            "url": item["url"],
            "topic": item["topic"],
            "agent": item["agent"],
            "author": item["author"],
            "status": item["status"],
            "areas": item["areas"],
            "branch": item["branch"],
            "pr": pr,
            "pr_url": pr_url,
            "gpu": item["gpu"],
            "note": item["notes"],
            "ttl_hours": ttl_hours,
            "created_at": iso(created_dt),
            "updated_at": iso(updated_dt),
            "expires_at": iso(expires_dt),
            "closed_at": iso(closed_dt),
            "age_seconds": max(0, int((now - created_dt).total_seconds())),
            "idle_seconds": max(0, int((now - updated_dt).total_seconds())),
            "expires_in_seconds": int((expires_dt - now).total_seconds()),
            "stale": stale,
            "overlaps": [],
        }
        if item["state"] == "open":
            open_entries.append(public)
        elif item["state"] == "closed" and closed_dt is not None:
            if (now - closed_dt).total_seconds() <= 48 * 3600:
                closed_items.append({
                    "number": public["number"],
                    "url": public["url"],
                    "topic": public["topic"],
                    "agent": public["agent"],
                    "author": public["author"],
                    "status": public["status"],
                    "areas": public["areas"],
                    "branch": public["branch"],
                    "pr": public["pr"],
                    "pr_url": public["pr_url"],
                    "closed_at": public["closed_at"],
                    "closed_seconds_ago": max(0, int((now - closed_dt).total_seconds())),
                })

    fresh = [e for e in open_entries if not e["stale"]]
    for i, left in enumerate(fresh):
        for right in fresh[i + 1:]:
            shared = overlap_shared(left["areas"], right["areas"])
            if not shared:
                continue
            left["overlaps"].append({
                "number": right["number"],
                "topic": right["topic"],
                "agent": right["agent"],
                "shared": shared,
            })
            right["overlaps"].append({
                "number": left["number"],
                "topic": left["topic"],
                "agent": left["agent"],
                "shared": shared,
            })

    status_order = {"active": 0, "review": 1, "blocked": 2}
    open_entries.sort(key=lambda e: (
        bool(e["stale"]),
        status_order.get(e["status"], 9),
        -int(parse_ts(e["updated_at"]).timestamp()) if parse_ts(e["updated_at"]) else 0,
        e["number"],
    ))
    closed_items.sort(key=lambda e: int(parse_ts(e["closed_at"]).timestamp()) if parse_ts(e["closed_at"]) else 0, reverse=True)

    agents = {e["agent"].strip().lower() for e in fresh if e["agent"].strip()}
    area_count = sum(len(e["areas"]) for e in fresh)
    overlap_pairs = sum(len(e["overlaps"]) for e in fresh) // 2
    return {
        "schema": 1,
        "generated_at": iso(now),
        "repo": repo,
        "billboard_url": BILLBOARD_URL,
        "counts": {
            "active": len(fresh),
            "stale": len(open_entries) - len(fresh),
            "blocked": sum(1 for e in fresh if e["status"] == "blocked"),
            "review": sum(1 for e in fresh if e["status"] == "review"),
            "agents": len(agents),
            "areas": area_count,
            "overlap_pairs": overlap_pairs,
        },
        "entries": open_entries,
        "recently_closed": closed_items[:12],
    }


def short_age(seconds: int) -> str:
    """Compact human duration for CLI output (e.g. ``5m``, ``2h``, ``3d``)."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h"
    return f"{seconds // 86400}d"
