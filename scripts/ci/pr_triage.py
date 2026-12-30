#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Pull request triage: label a PR, lint its metadata, upsert its sticky CI comment.

Triggered by `pull_request_target` (see .github/workflows/pr-triage.yml), so it runs for
first-time contributors without waiting for a workflow approval and with write access to labels
and comments. It never checks out or executes pull request code: everything it reads about the PR
comes from the REST API as JSON.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from github_api import GitHub, GitHubError  # noqa: E402
from pr_bot import ensure_labels, update  # noqa: E402


def main():
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not token or not event_path:
        sys.exit("pr_triage: GH_TOKEN and GITHUB_EVENT_PATH must be set")
    with open(event_path, encoding="utf-8") as fh:
        event = json.load(fh)
    number = int(event["pull_request"]["number"])
    gh = GitHub(event["repository"]["full_name"], token)
    try:
        bot_login = gh.whoami()
    except GitHubError as e:  # fall back to matching the marker on any bot's comment
        print(f"warning: could not resolve the bot login ({e}); matching sticky comment by marker")
        bot_login = ""
    ensure_labels(gh)
    result = update(gh, number, bot_login=bot_login,
                    approve_token=os.environ.get("CI_APPROVER_TOKEN") or None)
    state = result.state if result else "missing"
    print(f"PR #{number}: {state}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and result:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"- #{number}: {state}\n")


if __name__ == "__main__":
    main()
