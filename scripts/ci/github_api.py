#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Minimal GitHub REST transport for the pull request status bot (stdlib only).

Only JSON goes over the wire. Every untrusted value (PR title, body, file name) is serialised
with `json.dumps`; nothing from a pull request is ever interpolated into a URL or a shell.
Retries cover the two failure modes a label-writing bot meets in practice: rate limits (403/429
with `Retry-After`) and transient network errors. A 403 without a rate-limit signal is a
permission problem and fails immediately.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
USER_AGENT = "xe-serve-ci-bot"


class GitHubError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status


def is_rate_limited(error):
    return bool(error.headers.get("Retry-After")) or error.headers.get("X-RateLimit-Remaining") == "0"


class GitHub:
    """`GitHub(repo, token)`. Paths are relative to `/repos/{repo}`."""

    def __init__(self, repo, token, *, api=API, attempts=5, sleep=time.sleep):
        self.repo = repo
        self.token = token
        self.api = api.rstrip("/")
        self.attempts = attempts
        self._sleep = sleep

    def request(self, method, url, params=None, body=None):
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", USER_AGENT)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        delay = 2.0
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    return (json.loads(raw) if raw else None), dict(resp.headers)
            except urllib.error.HTTPError as e:
                raw = e.read().decode(errors="replace")
                last = attempt + 1 == self.attempts
                if e.code in (403, 429) and is_rate_limited(e) and not last:
                    wait = float(e.headers.get("Retry-After") or delay)
                    self._sleep(min(wait, 120.0))
                    delay = min(delay * 2, 120.0)
                    continue
                if e.code == 404:
                    return None, dict(e.headers)
                raise GitHubError(e.code, raw[:400]) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt + 1 == self.attempts:
                    raise
                self._sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    def repo_url(self, path):
        return f"{self.api}/repos/{self.repo}/{path}"

    def get(self, path, **params):
        return self.request("GET", self.repo_url(path), params=params or None)[0]

    def get_all(self, path, per_page=100, max_pages=10, **params):
        page = 1
        while page <= max_pages:
            batch = self.get(path, per_page=per_page, page=page, **params) or []
            yield from batch
            if len(batch) < per_page:
                return
            page += 1

    def post(self, path, body=None):
        return self.request("POST", self.repo_url(path), body=body)[0]

    def patch(self, path, body):
        return self.request("PATCH", self.repo_url(path), body=body)[0]

    def delete(self, path):
        return self.request("DELETE", self.repo_url(path))[0]

    def whoami(self):
        return (self.request("GET", f"{self.api}/user")[0] or {}).get("login", "")

    def approve_run(self, run_id):
        """Approve a workflow run held for a first-time contributor. Needs a token with
        `actions: write`; the workflow `GITHUB_TOKEN` is refused (403), so callers pass a PAT."""
        return self.request("POST", self.repo_url(f"actions/runs/{int(run_id)}/approve"), body={})[0]
