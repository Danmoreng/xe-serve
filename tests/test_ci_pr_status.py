#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU test for the pull request status bot (scripts/ci/).

Covers the decision table in xe_pr_status.py and the orchestration in pr_bot.py against an
in-memory fake of the GitHub API: no network, no token. The bot decides the `ci: *` labels and
the sticky comment on every open PR, so a wrong classification here is a wrong signal to the
maintainer on every PR at once.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ci"))

import pr_bot  # noqa: E402
from xe_pr_status import (  # noqa: E402
    CI_WORKFLOW_NAME,
    COMMENT_MARKER,
    MANAGED_LABELS,
    Run,
    authored_text,
    classify_changes,
    classify_ci,
    find_sticky_comment,
    has_ndiff_receipt,
    has_revert_plan,
    is_docs_only,
    label_plan,
    pr_hints,
    render_comment,
    wanted_labels,
)

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        failures.append(what)


def eq(got, want, what):
    check(got == want, f"{what} (got {got!r}, want {want!r})")


# ---------------------------------------------------------------- classification
eq(classify_ci([]), "none", "no runs -> none")
eq(classify_ci([Run(1, "completed", "success")]), "passing", "one green run -> passing")
eq(classify_ci([Run(1, "completed", "failure")]), "failing", "one red run -> failing")
eq(classify_ci([Run(1, "in_progress", "")]), "running", "in-flight run -> running")
eq(classify_ci([Run(1, "queued", "")]), "running", "queued run -> running")
eq(classify_ci([Run(1, "action_required", "")]), "approval", "held run -> approval")
eq(classify_ci([Run(1, "action_required", ""), Run(2, "completed", "failure")]),
   "approval", "held run outranks an old failure")
eq(classify_ci([Run(1, "completed", "success"), Run(2, "in_progress", "")]),
   "running", "re-run in flight outranks the old green result")
eq(classify_ci([Run(1, "completed", "success"), Run(2, "completed", "cancelled")]),
   "passing", "a cancelled duplicate does not fail the head")
eq(classify_ci([Run(1, "completed", "cancelled")]), "none", "only cancelled -> none")
eq(classify_ci([Run(1, "completed", "timed_out")]), "failing", "timeout -> failing")

foreign = [{"id": 9, "name": "Some other workflow", "status": "action_required", "conclusion": None}]
ci_held = [{"id": 7, "name": CI_WORKFLOW_NAME, "status": "action_required", "conclusion": None}]
eq(classify_ci(pr_bot.ci_runs(foreign)), "none", "runs of other workflows are ignored")
eq(classify_ci(pr_bot.ci_runs(foreign + ci_held)), "approval", "CI run picked out of a mixed list")

# ---------------------------------------------------------------------- labels
eq(sorted(wanted_labels("passing", "clean", 10, False, ["README.md"])),
   ["ci: passing", "docs-only", "size/S"], "docs-only PR labels")
eq(sorted(wanted_labels("none", "unknown", 500, True, ["src/main.cpp"])),
   ["first-time contributor", "size/M"], "unknown mergeability adds no rebase label")
eq("needs rebase" in wanted_labels("none", "dirty", 1, False, ["src/main.cpp"]), True,
   "conflicting PR wants needs rebase")
eq("kernels" in wanted_labels("none", "clean", 1, False, ["kernels/qwen4_exl3.cl"]), True,
   "kernel source -> kernels")
eq("kernels" in wanted_labels("none", "clean", 1, False, ["install.sh"]), True, "install.sh -> kernels")
eq("kernels" in wanted_labels("none", "clean", 1, False, ["docs/a.md"], files_complete=False), True,
   "truncated file list keeps kernels")
eq("docs-only" in wanted_labels("none", "clean", 1, False, ["docs/a.md"], files_complete=False), False,
   "truncated file list never claims docs-only")
for lines, label in ((299, "size/S"), (300, "size/M"), (999, "size/M"), (1000, "size/L"),
                     (2999, "size/L"), (3000, "size/XL")):
    eq(label in wanted_labels("none", "clean", lines, False, ["src/a.cpp"]), True, f"{lines} lines -> {label}")

eq(label_plan([], ["ci: passing"], "clean"), (["ci: passing"], []), "plan adds a missing label")
eq(label_plan(["ci: passing"], [], "clean"), ([], ["ci: passing"]), "plan removes a stale label")
eq(label_plan(["ci: passing", "enhancement"], ["ci: passing"], "clean"), ([], []),
   "human labels are never touched")
eq(label_plan(["needs rebase"], [], "unknown"), ([], []), "unknown mergeability leaves needs rebase")
eq(label_plan([], ["needs rebase"], "unknown"), ([], []), "unknown mergeability adds nothing")
check(all(name in MANAGED_LABELS for name in ("ci: passing", "ci: failing", "needs rebase")),
      "bot labels are declared")

# ----------------------------------------------------------------- change sets
eq(is_docs_only(["docs/BENCHMARKS.md", "CHANGELOG.md", "skills/xe-serve-contracts/SKILL.md"]), True,
   "docs, changelog and skill markdown are docs-only")
eq(is_docs_only(["docs/BENCHMARKS.md", "src/main.cpp"]), False, "one source file breaks docs-only")
eq(is_docs_only([".github/workflows/ci.yml"]), False, "workflow changes are not docs-only")
eq(is_docs_only([]), False, "no files is not docs-only")
eq(classify_changes(["kernels/build_all.sh"]), {"kernels": "true", "docs_only": "false"},
   "build script change needs the kernel gate")
eq(classify_changes(["docs/a.md"]), {"kernels": "false", "docs_only": "true"}, "docs change skips heavy jobs")
eq(classify_changes([".github/workflows/ci.yml"]), {"kernels": "true", "docs_only": "false"},
   "changing ci.yml exercises the kernel gate")

# ---------------------------------------------------------------------- hints
good_title = "fix(qwen): restore the K-bound guard in sparse attention"
good_body = (
    "## Summary\nRestores the guard.\n\n"
    "## Long-Context Lossless Parity (`ndiff = 0`)\n"
    "Verified 8K / 32K / 64K / 128K: `ndiff = 0` (PASS 16/16).\n\n"
    "## How to revert\n`git revert HEAD`\n\n"
    "- [x] parity checked"
)
clean = pr_hints(good_title, good_body,
                 ["src/qwen4_model.cpp", "tests/test_qwen4_cpu.cpp", "CHANGELOG.md"], False, 120)
eq([h.level for h in clean], [], "a complete PR raises no hint")

check(has_ndiff_receipt(good_body), "filled long-context ndiff section passes")
check(has_ndiff_receipt("## Long-Context Lossless Parity\nN/A: HTTP flag parser only."),
      "explicit N/A reason passes ndiff gate")
check(not has_ndiff_receipt("## Long-Context Lossless Parity\n<!-- comment -->\n"),
      "comment-only ndiff section fails")
check(not has_ndiff_receipt("## Long-Context Lossless Parity\nndiff = 0 on 64 tokens."),
      "short-context-only ndiff fails long-context gate")
check(has_revert_plan(good_body), "filled How to revert section passes")
check(not has_revert_plan("## How to revert\n<!-- rollback -->"), "comment-only How to revert fails")

h = pr_hints("some changes", "## Summary\n- [ ] audit_static.py passes",
             ["src/qwen4_model.cpp"], False, 4000)
texts = [x.text for x in h]
check(any("Conventional Commits" in t for t in texts), "non-conventional title is flagged")
check(any("unchecked boxes" in t for t in texts), "unchecked template boxes are flagged")
check(any("CHANGELOG.md" in t for t in texts), "missing changelog entry is flagged")
check(any("No change under `tests/`" in t for t in texts), "engine change without tests is flagged")
check(any("Long-Context Lossless Parity" in t for t in texts), "missing long-context ndiff receipt is flagged")
check(any("How to revert" in t for t in texts), "missing revert plan is flagged")
check(any("Large diff" in t for t in texts), "oversized diff is flagged")

eq([h.level for h in pr_hints("docs: fix typo", "Fixes a typo in the card table.", ["docs/a.md"], False, 5)],
   ["info"], "a described docs-only PR only gets the docs-only note")
eq([h.level for h in pr_hints("docs: fix typo", "", ["docs/a.md"], False, 5)], ["warn", "info"],
   "docs-only PR still needs a description")
k = pr_hints("perf(muse): ballot insert", "x" * 60, ["kernels/muse_glimmer_ops.cl"], True, 240)
check(any(x.level == "info" and "Kernel pack touched" in x.text for x in k), "kernel change explains the gate")
check(any("First pull request" in x.text for x in k), "first-time contributor is told about approval")
t = pr_hints(good_title, good_body, ["src/a.cpp", "CHANGELOG.md"], False, 10, files_complete=False)
check(any("truncated" in x.text for x in t), "truncated file list is disclosed")
eq([h.level for h in pr_hints("ci: add watchdog", "x" * 60, [".github/workflows/ci.yml"], False, 10)],
   ["info"], "CI-only PR gets the kernel-gate note, never changelog or test warnings")
untouched = ("## Summary\n<!-- What does this PR change? -->\n\n## Verification Checklist\n"
             "- [ ] `python3 tests/audit_static.py` passes\n")
eq(authored_text(untouched), "", "an untouched template has no authored text")
levels = [h.level for h in pr_hints(good_title, untouched, ["src/a.cpp", "CHANGELOG.md"], False, 10)]
check(levels == ["warn", "warn", "warn", "warn", "warn"],
      "untouched template: empty description, unchecked boxes, no tests, no ndiff, no revert")

# -------------------------------------------------------------------- comment
body = render_comment("approval", k[:1], [Run(77, "action_required", "")], "owner/repo", "abcdef0123456789")
eq(body.splitlines()[0], COMMENT_MARKER, "comment starts with the marker")
check("Waiting for maintainer approval" in body, "comment names the state")
check("https://github.com/owner/repo/actions/runs/77" in body, "comment links the run")
check("abcdef012345" in body, "comment names the head")
check("SECRET" not in render_comment("none", [], [], "o/r", "0" * 40), "comment leaks nothing")

comments = [
    {"id": 1, "user": {"login": "someone", "type": "User"}, "body": COMMENT_MARKER + "\nforged"},
    {"id": 2, "user": {"login": "github-actions", "type": "Bot"}, "body": "unrelated"},
    {"id": 3, "user": {"login": "github-actions", "type": "Bot"}, "body": COMMENT_MARKER + "\nreal"},
]
eq(find_sticky_comment(comments, "github-actions")["id"], 3, "sticky comment found by login")
eq(find_sticky_comment(comments, "")["id"], 3, "sticky comment found by bot type")
check(find_sticky_comment(comments[:1], "github-actions") is None, "a human comment is never claimed")


# ------------------------------------------------------------ orchestration
class FakeGitHub:
    def __init__(self, pr=None, files=(), runs=(), comments=()):
        self.repo = "owner/repo"
        self.pr = pr
        self.files = list(files)
        self.runs = list(runs)
        self.comments = list(comments)
        self.writes = []
        self._sleep = lambda s: None

    def repo_url(self, path):
        return f"https://api.test/repos/{self.repo}/{path}"

    def get(self, path, **params):
        if path.startswith("pulls/") and "/files" not in path:
            return dict(self.pr)
        if path == "actions/runs":
            return {"workflow_runs": [r for r in self.runs if r["head_sha"] == params["head_sha"]]}
        raise AssertionError(path)

    def get_all(self, path, **params):
        if path.endswith("/files"):
            return [{"filename": f} for f in self.files]
        if path.endswith("/comments"):
            return list(self.comments)
        raise AssertionError(path)

    def request(self, method, url, params=None, body=None):
        self.writes.append((method, url.rsplit("/", 2)[-2:], body))
        if method == "PUT" and url.endswith("/labels"):
            self.pr["labels"] = [{"name": n} for n in body["labels"]]
            return {}, {}
        raise AssertionError((method, url))

    def post(self, path, body=None):
        self.writes.append(("POST", path, body))
        self.comments.append({"id": 10, "user": {"login": "github-actions", "type": "Bot"}, "body": body["body"]})
        return self.comments[-1]

    def patch(self, path, body):
        self.writes.append(("PATCH", path, body))
        for c in self.comments:
            if c["id"] == int(path.rsplit("/", 1)[1]):
                c["body"] = body["body"]
        return {}

    def whoami(self):
        return "github-actions"


def make_pr(**over):
    pr = {"number": 5, "title": "feat(x): thing", "body": "y" * 60, "head": {"sha": "s1"},
          "labels": [{"name": "enhancement"}], "mergeable_state": "clean",
          "author_association": "CONTRIBUTOR", "additions": 10, "deletions": 2, "changed_files": 1,
          "html_url": "u"}
    pr.update(over)
    return pr


def run_id(state, conclusion=""):
    return {"id": 1, "name": CI_WORKFLOW_NAME, "status": state, "conclusion": conclusion, "head_sha": "s1"}


gh = FakeGitHub(make_pr(), ["src/main.cpp"], [run_id("completed", "success")])
res = pr_bot.update(gh, 5, bot_login="github-actions")
eq(res.state, "passing", "orchestration: green run -> passing")
eq([n["name"] for n in gh.pr["labels"]], ["ci: passing", "enhancement", "size/S"], "labels applied, human label kept")
writes_before = len(gh.writes)
pr_bot.update(gh, 5, bot_login="github-actions")
eq(len(gh.writes), writes_before, "second pass writes nothing when nothing changed")

gh.pr["labels"].append({"name": "ci: approval needed"})
gh.runs = [run_id("action_required")]
res = pr_bot.update(gh, 5, bot_login="github-actions")
eq(res.state, "approval", "held run -> approval")
eq("ci: approval needed" in [n["name"] for n in gh.pr["labels"]], True, "approval label present")
eq("ci: passing" in [n["name"] for n in gh.pr["labels"]], False, "stale passing label removed")

approved = []


class FakeApprover:
    def __init__(self, repo, token, sleep=None):
        check(token == "pat", "approval uses the PAT, never the workflow token")

    def approve_run(self, run_id):
        approved.append(run_id)


real_github = pr_bot.GitHub
pr_bot.GitHub = FakeApprover
try:
    res = pr_bot.update(gh, 5, bot_login="github-actions", approve_token="pat")
finally:
    pr_bot.GitHub = real_github
eq(approved, [1], "held run approved with the PAT")
eq(res.state, "running", "state moves to running after approval")
eq("ci: running" in [n["name"] for n in gh.pr["labels"]], True, "running label replaces approval label")

gh2 = FakeGitHub(make_pr(mergeable_state="unknown"), ["docs/a.md"], [])
res = pr_bot.update(gh2, 5, bot_login="github-actions")
eq(res.needs_rebase, False, "unknown mergeability does not claim a conflict")
eq("docs-only" in [n["name"] for n in gh2.pr["labels"]], True, "docs-only label set by orchestration")

print()
if failures:
    print(f"{len(failures)} CI BOT TEST(S) FAILED")
    sys.exit(1)
print("ALL CI BOT TESTS PASSED")
