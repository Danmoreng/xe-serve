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

import fnmatch
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

DEFAULT_REPO = "SergiioB/xe-serve"
BILLBOARD_URL = "https://sergiiob.github.io/xe-serve/"
LABEL = "active-workstream"
DEFAULT_TTL_HOURS = 24
DEFAULT_ACTIVITY_TTL_SECONDS = 120
VALID_STATUSES = ("active", "review", "blocked")
ALLOWED_STATUS_TEXT = {
    "active": "active",
    "in progress": "active",
    "wip": "active",
    "review": "review",
    "in review": "review",
    "blocked": "blocked",
}

# Issue-form headings (normalized: lowercase, collapsed whitespace, trailing colon stripped).
HEADING_MAP = {
    "topic": "topic",
    "agent / owner": "agent",
    "agent/owner": "agent",
    "agent": "agent",
    "owner": "agent",
    "status": "status",
    "areas": "areas",
    "areas (paths or tags)": "areas",
    "areas (paths, globs or tags)": "areas",
    "areas / scope": "areas",
    "scope": "areas",
    "branch": "branch",
    "branch / worktree": "branch",
    "branch/worktree": "branch",
    "worktree / branch": "branch",
    "worktree": "branch",
    "pull request": "pr",
    "pr": "pr",
    "hardware / gpu": "gpu",
    "hardware/gpu": "gpu",
    "gpu / hardware": "gpu",
    "hardware / target": "gpu",
    "hardware": "gpu",
    "gpu": "gpu",
    "lease (ttl)": "ttl",
    "lease ttl": "ttl",
    "lease": "ttl",
    "ttl": "ttl",
    "notes": "notes",
    "note": "notes",
    "public-safety check": "ack",
    "public safety check": "ack",
}

AREA_STOPWORDS = {
    "src", "include", "tests", "test", "tools", "docs", "doc", "kernels", "kernel",
    "scripts", "site", "billboard", "engine", "model", "models", "runtime",
    "core", "common", "shared", "support", "python", "json", "yaml", "yml",
    "cpp", "hpp", "cl", "txt", "md", "sh", "py", "the", "and", "for", "with",
    "from", "into", "new", "add", "fix", "perf", "feat", "agent", "agents",
    "workstream", "active", "public", "data", "code", "file", "files",
    "ops", "config", "layout", "loader", "cpu", "gpu", "util", "utils",
    "bench", "benchmark", "benchmarks", "ref", "state", "policy", "plan",
    "decode", "prefill", "verify", "batch", "build", "all", "readme", "changelog",
    "unit", "xe2", "b70", "b60", "b580", "b570", "b50", "b65", "x", "xx",
}

# Short (2-char) subsystem tokens that are meaningful overlap keys in xe-serve.
SHORT_DOMAIN_TOKENS = frozenset({
    "kv", "l0", "tp", "pp", "ep", "nc", "hc", "pd", "q4", "i8",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_TTL_RE = re.compile(
    r"(?<!\w)(\d+)\s*(w|wk|wks|week|weeks|d|day|days|h|hr|hrs|hour|hours|m|min|mins|minute|minutes)?\b",
    re.I,
)
_PR_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/(\d+)(?:[/?#]|$)", re.I)
_PR_ISSUE_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/\d+", re.I)
_PR_ISSUE_WORD_RE = re.compile(r"\bissues?\s*#?\s*\d+", re.I)
_PR_EXPLICIT_RE = re.compile(r"(?:^|\s)(?:pr\s*#?|#)(\d+)\b", re.I)
_PR_BARE_RE = re.compile(r"^\s*(\d+)\s*$")
_DIR_GLOB_SUFFIX_RE = re.compile(r"(?:/\*\*|/\*)$")
_GLOB_CHARS_RE = re.compile(r"[*?\[\]]")

_PRIVATE_LEAK_PATTERNS = (
    ("local home path", re.compile(r"(?<![\w/])/(?:home|Users)/[A-Za-z0-9._-]+(?:/[^\s`'\"<>)]*)?")),
    ("local root path", re.compile(r"(?<![\w/])/root/[A-Za-z0-9._-]+(?:/[^\s`'\"<>)]*)?")),
    ("local Windows path", re.compile(r"\b[A-Za-z]:[\\/]Users[\\/][^\s\\/'\"`<>)]+(?:[\\/][^\s`'\"<>)]*)?")),
    ("private IP address", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?![\d.])"
    )),
    ("credential/token", re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}"
        r"|glpat-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{16,}|AIza[0-9A-Za-z_-]{30,})\b"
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
    cleaned = re.sub(r"\s+", " ", text.strip().lower()).rstrip(":").strip()
    return cleaned


def heading_key(text: str) -> str | None:
    norm = normalize_heading(text)
    if norm in HEADING_MAP:
        return HEADING_MAP[norm]
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", norm).rstrip(":").strip()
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
            key = _norm_area(area)
            if not key or key in seen:
                continue
            seen.add(key)
            areas.append(area)
            if len(areas) >= 24:
                return areas
    return areas


def parse_ttl(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return DEFAULT_TTL_HOURS
    if isinstance(value, (int, float)):
        hours = int(value)
    else:
        text = str(value).strip()
        if not text or text in ("_No response_", "No response", "None", "-"):
            return DEFAULT_TTL_HOURS
        m = _TTL_RE.search(text)
        if not m:
            return DEFAULT_TTL_HOURS
        amount = int(m.group(1))
        unit = (m.group(2) or "h").lower()
        if unit.startswith("w"):
            hours = amount * 168
        elif unit.startswith("d"):
            hours = amount * 24
        elif unit.startswith("m"):
            hours = max(1, math.ceil(amount / 60)) if amount > 0 else 1
        else:
            hours = amount
    return max(1, min(720, hours))


def parse_pr(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = str(value).strip().strip("`\"'")
    if not text or text in ("_No response_", "No response", "None", "none", "null", "-"):
        return None
    m = _PR_URL_RE.search(text)
    if m:
        number = int(m.group(1))
        return number if number > 0 else None
    if _PR_ISSUE_URL_RE.search(text) or _PR_ISSUE_WORD_RE.search(text):
        return None
    m = _PR_BARE_RE.match(text)
    if m:
        number = int(m.group(1))
        return number if number > 0 else None
    m = _PR_EXPLICIT_RE.search(text)
    if m:
        number = int(m.group(1))
        return number if number > 0 else None
    return None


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
    fence_marker: str | None = None

    def flush() -> None:
        if current is not None and current in ("topic", "agent", "status", "areas", "branch", "pr", "gpu", "ttl", "notes"):
            sections[current] = buffer.copy()

    for line in (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        fence_m = _FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            if fence_marker is None:
                fence_marker = marker
            elif marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                fence_marker = None
            if current is not None:
                buffer.append(line)
            continue

        if fence_marker is None:
            m = _HEADING_RE.match(line)
            if m:
                hashes, raw_heading = m.group(1), m.group(2)
                key = heading_key(raw_heading)
                # Keep deeper unrecognized subheadings (e.g. #### Details) inside Notes.
                if key is None and current == "notes" and len(hashes) >= 4:
                    buffer.append(line)
                    continue
                flush()
                current = key
                buffer = []
                continue

        if current is not None:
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


def redact_public_text(text: str) -> str:
    """Defense-in-depth redaction for public board JSON built from web-submitted issues."""
    if not text:
        return text
    redacted = text
    for _label, rx in _PRIVATE_LEAK_PATTERNS:
        redacted = rx.sub("[redacted]", redacted)
    return redacted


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
    if number <= 0:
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
    norm = re.sub(r"\s+", " ", area.strip().lower().strip("`\"'"))
    norm = norm.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _area_base(area: str) -> str:
    return _DIR_GLOB_SUFFIX_RE.sub("", area).rstrip("/")


def _is_directory_claim(area: str) -> bool:
    return area.endswith("/") or area.endswith("/**") or area.endswith("/*")


def _is_glob(area: str) -> bool:
    return bool(_GLOB_CHARS_RE.search(area))


def _glob_matches(pattern: str, candidate: str) -> bool:
    if not _is_glob(pattern):
        return False
    norm_pat = pattern.replace("**", "*")
    if fnmatch.fnmatchcase(candidate, norm_pat):
        return True
    # Also allow prefix-glob vs prefix-glob (e.g. src/qwen4_* vs src/qwen4_mtp*).
    if _is_glob(candidate):
        cand_prefix = re.split(r"[*?\[\]]", candidate, maxsplit=1)[0]
        pat_prefix = re.split(r"[*?\[\]]", pattern, maxsplit=1)[0]
        if cand_prefix and pat_prefix and ("/" in pat_prefix or ":" in pat_prefix):
            if cand_prefix.startswith(pat_prefix) and len(pat_prefix) >= 5:
                return True
    return False


def _area_tokens(area: str) -> set[str]:
    tokens = _TOKEN_RE.findall(area.lower())
    return {
        tok for tok in tokens
        if (len(tok) >= 3 or tok in SHORT_DOMAIN_TOKENS) and tok not in AREA_STOPWORDS
    }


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
            if _glob_matches(a, b):
                badges.add(a)
                continue
            if _glob_matches(b, a):
                badges.add(b)
                continue
            shared = toks_a & _area_tokens(b)
            tokens.update(shared)
    # Avoid a redundant token badge when an exact/path/glob badge already covers that token.
    badge_tokens: set[str] = set()
    for badge in badges:
        badge_tokens.update(_area_tokens(badge))
    filtered_tokens = {tok for tok in tokens if tok not in badge_tokens}
    return sorted(badges | filtered_tokens)


def _activity_entry(pulse: dict[str, Any], now: datetime, repo: str) -> dict[str, Any] | None:
    if not isinstance(pulse, dict):
        return None
    key = str(pulse.get("key") or "").strip()
    expires_dt = parse_ts(pulse.get("expires_at"))
    if not key or expires_dt is None or expires_dt <= now:
        return None
    updated_dt = parse_ts(pulse.get("updated_at")) or now
    ttl_seconds = max(1, int(pulse.get("ttl_seconds") or DEFAULT_ACTIVITY_TTL_SECONDS))
    areas = [redact_public_text(a) for a in parse_areas(pulse.get("areas")) if a]
    pr = parse_pr(pulse.get("pr"))
    url = str(pulse.get("url") or "").strip()
    if not re.match(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/", url):
        url = f"https://github.com/{repo}" + (f"/pull/{pr}" if pr else "")
    source = str(pulse.get("source") or "commit").strip().lower()
    if source not in ("commit", "pr", "heartbeat"):
        source = "commit"
    commits = int(pulse.get("commits") or 0)
    default_note = {
        "commit": f"Pushed {commits} {plural(commits, 'commit', 'commits')}" if commits else "Branch pushed",
        "pr": "Pull request updated",
        "heartbeat": "Live agent heartbeat",
    }[source]
    return {
        "kind": "activity",
        "key": key,
        "number": None,
        "url": url,
        "topic": redact_public_text(str(pulse.get("topic") or "Live activity")),
        "agent": redact_public_text(str(pulse.get("agent") or "unknown")),
        "author": redact_public_text(str(pulse.get("author") or "")),
        "status": "active",
        "source": source,
        "areas": areas,
        "branch": redact_public_text(str(pulse.get("branch") or "")),
        "pr": pr,
        "pr_url": f"https://github.com/{repo}/pull/{pr}" if pr else None,
        "gpu": "",
        "note": redact_public_text(str(pulse.get("note") or default_note)),
        "ttl_hours": None,
        "lease_seconds": ttl_seconds,
        "created_at": iso(updated_dt),
        "updated_at": iso(updated_dt),
        "expires_at": iso(expires_dt),
        "closed_at": None,
        "age_seconds": max(0, int((now - updated_dt).total_seconds())),
        "idle_seconds": max(0, int((now - updated_dt).total_seconds())),
        "expires_in_seconds": int((expires_dt - now).total_seconds()),
        "stale": False,
        "overlaps": [],
    }


def build_board(
    issues: Iterable[dict[str, Any]],
    now: datetime | None = None,
    repo: str = DEFAULT_REPO,
    activity: Iterable[dict[str, Any]] | None = None,
    activity_ttl_seconds: int = DEFAULT_ACTIVITY_TTL_SECONDS,
) -> dict[str, Any]:
    """Turn raw GitHub issues + automatic activity pulses into ``active.json``."""
    now = now or utcnow()
    parsed: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()
    for raw in issues:
        item = normalize_issue(raw, repo=repo)
        if item is not None and item["number"] not in seen_numbers:
            seen_numbers.add(item["number"])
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
        safe_areas = [a for a in (redact_public_text(x) for x in item["areas"]) if a]
        public = {
            "kind": "claim",
            "key": f"claim:{item['number']}",
            "number": item["number"],
            "url": item["url"],
            "topic": redact_public_text(item["topic"]),
            "agent": redact_public_text(item["agent"]),
            "author": item["author"],
            "status": item["status"],
            "areas": safe_areas,
            "branch": redact_public_text(item["branch"]),
            "pr": pr,
            "pr_url": pr_url,
            "gpu": redact_public_text(item["gpu"]),
            "note": redact_public_text(item["notes"]),
            "ttl_hours": ttl_hours,
            "lease_seconds": ttl_hours * 3600,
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
    activity_entries: list[dict[str, Any]] = []
    for pulse in activity or []:
        entry = _activity_entry(pulse, now, repo)
        if entry is not None:
            activity_entries.append(entry)
    activity_entries.sort(key=lambda e: (
        -int(parse_ts(e["updated_at"]).timestamp()) if parse_ts(e["updated_at"]) else 0,
        e["key"],
    ))
    active_entries = activity_entries + fresh
    for i, left in enumerate(active_entries):
        for right in active_entries[i + 1:]:
            shared = overlap_shared(left["areas"], right["areas"])
            if not shared:
                continue
            left["overlaps"].append({
                "key": right["key"],
                "number": right["number"],
                "topic": right["topic"],
                "agent": right["agent"],
                "url": right["url"],
                "shared": shared,
            })
            right["overlaps"].append({
                "key": left["key"],
                "number": left["number"],
                "topic": left["topic"],
                "agent": left["agent"],
                "url": left["url"],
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

    agents = {e["agent"].strip().lower() for e in active_entries if e["agent"].strip()}
    unique_areas = {_norm_area(a) for e in active_entries for a in e["areas"] if _norm_area(a)}
    overlap_pairs = sum(len(e["overlaps"]) for e in active_entries) // 2
    return {
        "schema": 1,
        "generated_at": iso(now),
        "repo": repo,
        "billboard_url": BILLBOARD_URL,
        "activity_ttl_seconds": max(1, int(activity_ttl_seconds)),
        "counts": {
            "active": len(active_entries),
            "activity": len(activity_entries),
            "claims": len(fresh),
            "stale": len(open_entries) - len(fresh),
            "blocked": sum(1 for e in fresh if e["status"] == "blocked"),
            "review": sum(1 for e in fresh if e["status"] == "review"),
            "agents": len(agents),
            "areas": len(unique_areas),
            "overlap_pairs": overlap_pairs,
        },
        "entries": activity_entries + open_entries,
        "recently_closed": closed_items[:12],
    }


def plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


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
