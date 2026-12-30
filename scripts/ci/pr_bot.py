#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""One pull request, one pass: read it, decide its labels, upsert its sticky CI comment.

Runs only from a base-repository context (pull_request_target, schedule, workflow_run), never
from a workflow that checked out the pull request. Reads: the PR, its file list, the workflow runs
of its head SHA. Writes: bot-managed labels, one sticky comment, and (only when the optional
`CI_APPROVER_TOKEN` secret is set) approval of workflow runs GitHub holds for first-time
contributors.
"""
from __future__ import annotations

import dataclasses
import urllib.parse

from github_api import GitHub, GitHubError
from xe_pr_status import (
    LABELS,
    ci_runs,
    classify_ci,
    find_sticky_comment,
    label_plan,
    pr_hints,
    render_comment,
    wanted_labels,
)

# `author_association` values GitHub reports for an author with no merged contribution here.
FIRST_TIME = {"FIRST_TIME_CONTRIBUTOR", "FIRST_PR_CONTRIBUTOR", "NONE"}


@dataclasses.dataclass
class PullRequest:
    number: int
    title: str
    body: str
    head_sha: str
    labels: set
    mergeable_state: str
    first_time: bool
    changed_lines: int
    paths: list
    files_complete: bool
    runs: list
    url: str


@dataclasses.dataclass
class Result:
    state: str
    wrote: bool
    needs_rebase: bool
    number: int = 0
    url: str = ""


def fetch(gh, number):
    pr = gh.get(f"pulls/{number}")
    if not pr:
        return None
    paths = [f["filename"] for f in gh.get_all(f"pulls/{number}/files")]
    # The files endpoint stops at 3,000 entries; a truncated list cannot prove a negative.
    complete = len(paths) >= int(pr.get("changed_files") or len(paths))
    runs = ci_runs((gh.get("actions/runs", head_sha=pr["head"]["sha"], per_page=100) or {}).get("workflow_runs", []))
    return PullRequest(
        number=number,
        title=pr.get("title") or "",
        body=pr.get("body") or "",
        head_sha=pr["head"]["sha"],
        labels={label["name"] for label in pr.get("labels", [])},
        mergeable_state=pr.get("mergeable_state") or "unknown",
        first_time=pr.get("author_association") in FIRST_TIME,
        changed_lines=int(pr.get("additions") or 0) + int(pr.get("deletions") or 0),
        paths=paths,
        files_complete=complete,
        runs=runs,
        url=pr.get("html_url") or "",
    )


def ensure_labels(gh):
    """Create missing bot labels; fix a color someone changed. Never renames or deletes."""
    existing = {label["name"]: label for label in gh.get_all("labels")}
    for label in LABELS:
        current = existing.get(label.name)
        if current is None:
            gh.post("labels", {"name": label.name, "color": label.color, "description": label.description})
        elif (current.get("color") or "").upper() != label.color:
            gh.patch(f"labels/{urllib.parse.quote(label.name, safe='')}", {"new_name": label.name, "color": label.color})


def apply_labels(gh, pr, add, remove):
    """Replace the label set with (current - removed) + added. A 409 means someone else edited
    the labels in between: re-read once and retry."""
    final = sorted((pr.labels - set(remove)) | set(add))
    try:
        gh.request("PUT", gh.repo_url(f"issues/{pr.number}/labels"), body={"labels": final})
    except GitHubError as e:
        if e.status != 409:
            raise
        fresh = gh.get(f"pulls/{pr.number}") or {}
        current = {label["name"] for label in fresh.get("labels", [])}
        final = sorted((current - set(remove)) | set(add))
        gh.request("PUT", gh.repo_url(f"issues/{pr.number}/labels"), body={"labels": final})


def upsert_comment(gh, pr, body, bot_login):
    comments = list(gh.get_all(f"issues/{pr.number}/comments", max_pages=10))
    sticky = find_sticky_comment(comments, bot_login)
    if sticky is None:
        gh.post(f"issues/{pr.number}/comments", {"body": body})
        return True
    if sticky.get("body") == body:
        return False
    gh.patch(f"issues/comments/{int(sticky['id'])}", {"body": body})
    return True


def approve_held_runs(gh, runs, token):
    """Approve every held run with the PAT; returns how many were approved."""
    approver = GitHub(gh.repo, token, sleep=gh._sleep)
    approved = 0
    for run in runs:
        if run.status != "action_required":
            continue
        try:
            approver.approve_run(run.id)
            approved += 1
        except GitHubError as e:
            print(f"warning: could not approve run {run.id}: {e}")
    return approved


def update(gh, number, *, bot_login, approve_token=None):
    pr = fetch(gh, number)
    if pr is None:
        return None
    state = classify_ci(pr.runs)
    wrote = False
    if state == "approval" and approve_token:
        if approve_held_runs(gh, pr.runs, approve_token):
            state = "running"
            wrote = True
    want = wanted_labels(state, pr.mergeable_state, pr.changed_lines, pr.first_time, pr.paths,
                         files_complete=pr.files_complete)
    add, remove = label_plan(pr.labels, want, pr.mergeable_state)
    if add or remove:
        apply_labels(gh, pr, add, remove)
        wrote = True
    hints = pr_hints(pr.title, pr.body, pr.paths, pr.first_time, pr.changed_lines, files_complete=pr.files_complete)
    body = render_comment(state, hints, pr.runs, gh.repo, pr.head_sha)
    if upsert_comment(gh, pr, body, bot_login):
        wrote = True
    needs_rebase = "needs rebase" in want or ("needs rebase" in pr.labels and pr.mergeable_state == "unknown")
    return Result(state, wrote, needs_rebase, pr.number, pr.url)
