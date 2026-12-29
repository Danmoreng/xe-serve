#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CI watchdog: keep the `ci: *` labels and sticky comments on every open PR truthful.

Three triggers (see .github/workflows/ci-watchdog.yml), all in the base-repository context:
  * `workflow_run` after each CI run: refreshes only the PR that run belongs to (fast path);
  * `schedule` every 30 minutes and `workflow_dispatch`: refreshes every open PR.
That schedule is the safety net for the case nobody sees in the PR list: GitHub holds the workflow
runs of first-time contributors in `action_required` until a maintainer approves them. The bot
labels such PRs `ci: approval needed`, and approves them itself when the optional
`CI_APPROVER_TOKEN` secret is set (a PAT with `actions: write`; the workflow token is refused).
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from github_api import GitHub, GitHubError  # noqa: E402
from pr_bot import ensure_labels, update  # noqa: E402
from xe_pr_status import STATE_ICON, STATE_TITLE  # noqa: E402

NEEDS_ATTENTION = ("approval", "failing")


def load_event():
    path = os.environ.get("GITHUB_EVENT_PATH")
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def prs_to_refresh(gh, trigger, event):
    if trigger == "workflow_run":
        numbers = [int(p["number"]) for p in event.get("workflow_run", {}).get("pull_requests", [])
                   if p.get("number")]
        return numbers, "CI run was not attached to a pull request; nothing to refresh."
    return [int(pr["number"]) for pr in gh.get_all("pulls", state="open")], ""


def write_summary(rows, note):
    table = ["| Pull request | CI state | Needs rebase |", "|---|---|---|"]
    for r in rows:
        if r.state is None:
            table.append(f"| #{r.number} | gone | |")
            continue
        table.append(f"| #{r.number} | {STATE_ICON[r.state]} {STATE_TITLE[r.state]} | "
                     f"{'yes' if r.needs_rebase else ''} |")
    text = "\n".join(table)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"CI watchdog {stamp}\n{text}" + (f"\n{note}" if note else ""))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"## CI watchdog {stamp}\n{text}\n")


def notify(webhook, repo, rows):
    """Optional Discord digest: only PR numbers, URLs and state words (never PR titles or bodies)."""
    lines = [f"xe-serve CI watchdog: {len(rows)} pull request(s) need attention"]
    for r in rows:
        what = "waiting for CI approval" if r.state == "approval" else "CI failing"
        if r.needs_rebase:
            what += ", conflicts with main"
        lines.append(f"- #{r.number} {what}: https://github.com/{repo}/pull/{r.number}")
    req = urllib.request.Request(webhook, data=json.dumps({"content": "\n".join(lines)}).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "User-Agent": "xe-serve-ci-bot"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def main():
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("ci_watchdog: GH_TOKEN is not set")
    event = load_event()
    repo = event.get("repository", {}).get("full_name") or os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        sys.exit("ci_watchdog: cannot determine the repository")
    trigger = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    gh = GitHub(repo, token)
    numbers, note = prs_to_refresh(gh, trigger, event)
    if not numbers:
        print(note)
        return
    try:
        bot_login = gh.whoami()
    except GitHubError as e:
        print(f"warning: could not resolve the bot login ({e}); matching sticky comment by marker")
        bot_login = ""
    ensure_labels(gh)
    approve_token = os.environ.get("CI_APPROVER_TOKEN") or None
    results, failures = [], []
    for number in numbers:
        try:
            results.append(update(gh, number, bot_login=bot_login, approve_token=approve_token))
        except GitHubError as e:
            failures.append((number, str(e)))
    write_summary(results, note)
    for number, message in failures:
        print(f"warning: PR #{number}: {message}")
    attention = [r for r in results if r.state in NEEDS_ATTENTION or r.needs_rebase]
    webhook = os.environ.get("DISCORD_CI_WEBHOOK")
    if webhook and attention:
        notify(webhook, repo, attention)


if __name__ == "__main__":
    main()
