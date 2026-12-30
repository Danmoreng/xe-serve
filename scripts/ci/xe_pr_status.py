#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Network-free decision logic shared by the pull request status bot.

`pr_triage.py` (pull_request_target), `ci_watchdog.py` (schedule + workflow_run) and
`classify_changes.py` (the `changes` job of ci.yml) call into this module. Everything here is a
pure function over GitHub JSON, so the decision table is unit-tested on the CPU
(`tests/test_ci_pr_status.py`) and `github_api.py` stays a thin transport. Nothing in this
directory ever executes or checks out pull request code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CI_WORKFLOW_NAME = "Static & CPU Regression Gates"
COMMENT_MARKER = "<!-- xe-serve: ci-status -->"

# Conventional Commits, matching the commit history (`fix(vram): ...`, `docs(skills): ...`).
CONVENTIONAL_TITLE = re.compile(
    r"^(feat|fix|perf|docs|test|tests|refactor|revert|ci|build|chore|style|release)"
    r"(\([A-Za-z0-9._+/\- ]+\))?!?: \S.{0,200}$"
)
DOCS_ONLY_PATH = re.compile(
    r"^(?:"
    r"docs/.*"
    r"|skills/.*\.md"
    r"|\.github/(?:ISSUE_TEMPLATE/.*|pull_request_template\.md|RELEASE_TEMPLATE\.md|FUNDING\.yml)"
    r"|[^/]*\.md"
    r"|LICENSE|NOTICE|CITATION\.cff"
    r")$"
)
# Paths whose change means "the AOT kernel pack must be rebuilt and re-gated in CI".
PACK_PATHS = ("Dockerfile", "install.sh", ".github/workflows/ci.yml")


@dataclass(frozen=True)
class Label:
    name: str
    color: str
    description: str


LABELS = (
    Label("ci: approval needed", "FBCA04", "CI is waiting for a maintainer to approve the workflow run"),
    Label("ci: running", "1D76DB", "CI gates are queued or running on the latest head"),
    Label("ci: passing", "0E8A16", "Every CI gate passed on the latest head"),
    Label("ci: failing", "D93F0B", "At least one CI gate failed on the latest head"),
    Label("needs rebase", "C5DEF5", "Conflicts with the base branch; CI cannot run until it is resolved"),
    Label("kernels", "5319E7", "Touches AOT kernel sources; CI rebuilds the pack behind the 0-spill gate"),
    Label("docs-only", "BFDBC7", "Documentation only; the heavy CI jobs are skipped"),
    Label("first-time contributor", "F9A8C4", "First pull request from this author; CI needs maintainer approval"),
    Label("size/S", "EDEDED", "Under 300 changed lines"),
    Label("size/M", "BFD4F2", "300 to 999 changed lines"),
    Label("size/L", "D4C5F9", "1,000 to 2,999 changed lines"),
    Label("size/XL", "F9D0C4", "3,000 or more changed lines"),
)
LABEL_BY_NAME = {label.name: label for label in LABELS}
MANAGED_LABELS = frozenset(LABEL_BY_NAME)

STATE_LABEL = {
    "approval": "ci: approval needed",
    "running": "ci: running",
    "failing": "ci: failing",
    "passing": "ci: passing",
}
# Precedence: a held run hides everything else, an in-flight run outranks an old result.
STATES = ("none", "passing", "failing", "running", "approval")
STATE_TITLE = {
    "none": "No CI run on this head yet",
    "passing": "All CI gates passed",
    "failing": "CI is failing",
    "running": "CI is running",
    "approval": "Waiting for maintainer approval",
}
STATE_ICON = {"none": "⚪", "passing": "🟢", "failing": "🔴", "running": "🟡", "approval": "⏳"}
STATE_NOTE = {
    "none": "GitHub has not started a run for the latest commit. A pull request that conflicts with "
            "the base branch gets no run until the conflict is resolved.",
    "passing": "Every gate passed on the latest commit. This says the GPU-free gates pass; it is not a "
               "hardware parity receipt.",
    "failing": "Open the failing job below and fix the cause. The single `CI Verdict` check is what a "
               "required status check would gate on.",
    "running": "Gates are in flight. The label flips to `ci: passing` or `ci: failing` when they finish.",
    "approval": "GitHub holds workflow runs from first-time contributors until a maintainer approves "
                "them, so no gate has started. A maintainer approves the run under the PR's "
                "**Checks** tab (or sets the `CI_APPROVER_TOKEN` repository secret so the bot "
                "approves it automatically).",
}


@dataclass(frozen=True)
class Run:
    """One workflow run for the PR head, restricted to the CI workflow."""

    id: int
    status: str       # queued | in_progress | completed | action_required | ...
    conclusion: str   # success | failure | cancelled | timed_out | ... (empty until completed)


@dataclass(frozen=True)
class Hint:
    level: str  # "warn" | "info"
    text: str


def ci_runs(workflow_runs):
    """Keep only runs of the CI workflow and map them to `Run`."""
    return [
        Run(int(r["id"]), r.get("status") or "", r.get("conclusion") or "")
        for r in workflow_runs
        if r.get("name") == CI_WORKFLOW_NAME
    ]


def classify_ci(runs):
    """Map the CI runs of one head SHA to one of `STATES`."""
    if not runs:
        return "none"
    if any(r.status == "action_required" for r in runs):
        return "approval"
    if any(r.status != "completed" for r in runs):
        return "running"
    done = [r for r in runs if r.conclusion != "cancelled"]
    if not done:
        return "none"
    if any(r.conclusion != "success" for r in done):
        return "failing"
    return "passing"


def is_docs_only(paths):
    paths = list(paths)
    return bool(paths) and all(DOCS_ONLY_PATH.match(p) for p in paths)


def touches_pack(paths):
    """True when the AOT pack (or its build/gate definition) changed."""
    return any(p.startswith("kernels/") or p in PACK_PATHS for p in paths)


def touches_tests(paths):
    return any(p.startswith("tests/") for p in paths)


def touches_engine(paths):
    return any(p.startswith(("src/", "kernels/")) for p in paths)


def is_ci_only(paths):
    paths = list(paths)
    return bool(paths) and all(p.startswith((".github/", "scripts/")) for p in paths)


def size_label(changed_lines):
    if changed_lines >= 3000:
        return "size/XL"
    if changed_lines >= 1000:
        return "size/L"
    if changed_lines >= 300:
        return "size/M"
    return "size/S"


def wanted_labels(state, mergeable_state, changed_lines, first_time, paths, files_complete=True):
    """The full set of bot-managed labels the PR should carry. `needs rebase` is skipped while
    GitHub has not computed mergeability yet (`unknown`), so the caller leaves it untouched.
    A truncated file list cannot prove "no kernel change", so it keeps the `kernels` label."""
    want = set()
    if state in STATE_LABEL:
        want.add(STATE_LABEL[state])
    if mergeable_state == "dirty":
        want.add("needs rebase")
    if first_time:
        want.add("first-time contributor")
    want.add(size_label(changed_lines))
    if not files_complete or touches_pack(paths):
        want.add("kernels")
    if files_complete and is_docs_only(paths):
        want.add("docs-only")
    return want


def label_plan(current, want, mergeable_state):
    """Split into (add, remove). Only bot-managed labels are ever removed."""
    current = set(current) & MANAGED_LABELS
    want = set(want)
    if mergeable_state == "unknown":
        current.discard("needs rebase")
        want.discard("needs rebase")
    return sorted(want - current), sorted(current - want)


def authored_text(body):
    """What the author actually wrote: the template's HTML comments, headings and checkbox
    lines removed. An untouched template therefore reads as empty."""
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    kept = [ln for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith(("#", "- [", "```"))]
    return " ".join(kept).strip()


def has_ndiff_receipt(body):
    """True when the PR body documents long-context ndiff parity or gives an explicit N/A reason.

    Looks inside the `## Long-Context Lossless Parity` section (stripping HTML comments and
    boilerplate headings/checkboxes). Accepts either an explicit `N/A:` reason for non-inference
    PRs, or content that records `ndiff = 0` / `parity_receipt` / `PASS` together with a
    long-context depth marker (`8K`/`32K`/`64K`/`128K`/`256K`/`8192`/`32768`/`--long-context`).
    """
    raw = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    m = re.search(
        r"^##\s+Long-Context\s+Lossless\s+Parity[^\n]*\n(.*?)(?=^##\s|\Z)",
        raw,
        flags=re.M | re.S | re.I,
    )
    if not m:
        return False
    section = "\n".join(
        ln for ln in m.group(1).splitlines()
        if ln.strip() and not ln.lstrip().startswith(("```", "python3 tests/xe_exact_parity_harness.py", "--"))
    )
    if re.search(r"\bN/A\s*:\s*\S.{3,}", section, re.I):
        return True
    has_parity = bool(re.search(r"\bndiff\s*=\s*0\b|\bparity_receipt\b|\bPASS\b|\bbit-exact\b", section, re.I))
    has_depth = bool(
        re.search(
            r"\b(?:8k|16k|32k|64k|128k|256k|512k|1m|8192|16384|32768|65536|131072|262144)\b|--long-context",
            section,
            re.I,
        )
    )
    return has_parity and has_depth


def has_revert_plan(body):
    """True when the PR body has a non-empty `## How to revert` section."""
    raw = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    m = re.search(r"^##\s+How\s+to\s+revert[^\n]*\n(.*?)(?=^##\s|\Z)", raw, flags=re.M | re.S | re.I)
    if not m:
        return False
    return bool(authored_text(m.group(1)))


def pr_hints(title, body, paths, first_time, changed_lines, files_complete=True):
    """Metadata-only PR checklist: title, template, changelog, tests, long-context ndiff, revert, kernels, size."""
    hints = []
    paths = list(paths)
    docs_only = files_complete and is_docs_only(paths)
    if not CONVENTIONAL_TITLE.match(title or ""):
        hints.append(Hint("warn", "Title does not follow Conventional Commits "
                                  "(`feat(scope): summary`, `fix(...)`, `perf(...)`, `docs(...)`)."))
    if len(authored_text(body)) < 10:
        hints.append(Hint("warn", "The description is empty. Please fill in the pull request template."))
    if "- [ ]" in (body or ""):
        hints.append(Hint("warn", "The pull request template checklist still has unchecked boxes."))
    if not files_complete:
        hints.append(Hint("info", f"The file list is truncated at {len(paths)} files; the checklist below only "
                                  f"saw those."))
    if not docs_only and not is_ci_only(paths) and "CHANGELOG.md" not in paths:
        hints.append(Hint("warn", "No `CHANGELOG.md` entry. Every user-visible change needs a line under "
                                  "`## [Unreleased]`."))
    if touches_engine(paths) and not touches_tests(paths):
        hints.append(Hint("warn", "No change under `tests/`. Add a GPU-free test and register it in "
                                  "`tests/cpu_suites.py` (CI fails on unregistered suites)."))
    if touches_engine(paths) and not has_ndiff_receipt(body):
        hints.append(Hint("warn", "Missing `## Long-Context Lossless Parity (ndiff = 0)` proof for `src/` or "
                                  "`kernels/` changes. Paste a `--long-context` receipt (`8K -> 128K+`) from "
                                  "`tests/xe_exact_parity_harness.py`, or write `N/A: <reason>` if logits cannot change."))
    if not docs_only and not is_ci_only(paths) and not has_revert_plan(body):
        hints.append(Hint("warn", "Missing `## How to revert` line (e.g. `git revert <sha>` or rollback env)."))
    if touches_pack(paths):
        hints.append(Hint("info", "Kernel pack touched: CI rebuilds the full AOT pack with the pinned "
                                  "ocloc toolchain and enforces the hard 0-spill, kernel-count and "
                                  "zero-FP64 gates. A release needs a new pack and a `KERNELS_SHA256` bump."))
    if docs_only:
        hints.append(Hint("info", "Documentation only: the compile and sanitizer jobs are skipped."))
    if changed_lines >= 3000:
        hints.append(Hint("warn", f"Large diff ({changed_lines:,} changed lines). Consider splitting it."))
    if first_time:
        hints.append(Hint("info", "First pull request from this author. GitHub holds the CI run until a "
                                  "maintainer approves it; nothing is wrong with the PR."))
    return hints


def _run_cell(run):
    if run.status != "completed":
        return run.status.replace("_", " ")
    if run.conclusion == "success":
        return "passed"
    return run.conclusion.replace("_", " ")


def render_comment(state, hints, runs, repo, head_sha):
    """The one sticky comment per PR. Only bot-authored text, run IDs and SHAs go in: never a PR
    title or body (both are attacker-controlled on a public repository)."""
    lines = [COMMENT_MARKER, f"## CI status {STATE_ICON[state]} {STATE_TITLE[state]}", ""]
    lines += [STATE_NOTE[state], ""]
    if runs:
        lines += ["| Run | State |", "|---|---|"]
        for run in runs:
            url = f"https://github.com/{repo}/actions/runs/{run.id}"
            lines.append(f"| [{run.id}]({url}) | {_run_cell(run)} |")
        lines.append("")
    lines += [f"Head `{head_sha[:12]}`. Labels `ci: *`, `needs rebase`, `kernels`, `docs-only` and "
              f"`size/*` are maintained by the bot; do not edit them by hand.", ""]
    warns = [h.text for h in hints if h.level == "warn"]
    infos = [h.text for h in hints if h.level == "info"]
    if warns:
        lines += ["### Please address", ""] + [f"- ⚠️ {text}" for text in warns] + [""]
    if infos:
        lines += ["### Notes", ""] + [f"- ℹ️ {text}" for text in infos] + [""]
    if not warns:
        lines += ["No checklist warnings.", ""]
    return "\n".join(lines)


def find_sticky_comment(comments, bot_login):
    """The existing bot comment carrying our marker, or None. `comments` are REST issue comments.
    Matches the marker on any bot account when the bot login could not be resolved."""
    for c in comments:
        user = c.get("user") or {}
        login = (user.get("login") or "").lower()
        ours = (bot_login and login == bot_login.lower()) or user.get("type") == "Bot"
        if ours and COMMENT_MARKER in (c.get("body") or ""):
            return c
    return None


def classify_changes(paths):
    """Outputs for the `changes` job: which jobs the PR needs."""
    paths = list(paths)
    return {"kernels": "true" if touches_pack(paths) else "false",
            "docs_only": "true" if is_docs_only(paths) else "false"}
