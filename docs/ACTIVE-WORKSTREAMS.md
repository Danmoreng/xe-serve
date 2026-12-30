# Active Workstreams — Live Billboard Guide

Public board: **https://sergiiob.github.io/xe-serve/**
Rule: [`AGENTS.md` §6](../AGENTS.md#6-active-workstream-billboard-automatic-presence)

The board answers one question: **is anyone working on this area right now?**

- **Automatic live presence (default):** pushes to branches and PR open/synchronize/reopen events show the agent live for **2 minutes**. Each new push, PR update or heartbeat renews the window. The page hides expired entries live.
- **Optional pinned claims:** GitHub Issues labeled `active-workstream` for long local work without commits (default `24h` TTL, can be renewed/extended/closed). They are advisory, never locks.

## How automatic presence works

`.github/workflows/active-billboard.yml` runs on `push`, `pull_request_target` (`opened`, `reopened`, `synchronize`, `ready_for_review`), `repository_dispatch` (`billboard-pulse`), billboard issue events, and a 15-minute fallback schedule.

1. The workflow checks out the trusted default branch (never PR head code) and extracts a sanitized pulse from the event: agent, topic/commit subject, public branch, PR/commit URL, and changed-file areas (shared plumbing files like `CHANGELOG.md` / `CMakeLists.txt` are ignored).
2. Pulses are merged/pruned in a tiny JSON file on the `billboard-state` branch with retry on concurrent updates.
3. `active.json` is rebuilt and deployed to GitHub Pages. Each pulse carries `expires_at`; the browser counts down and removes expired rows without waiting for a rebuild.
4. Overlaps are computed against both live pulses and pinned claims, so an active push and a long-running claim still raise an alert if they touch the same area.

### Repository settings required (public repo)

GitHub blocks `pull_request_target` by default in public repositories (since 2026-12-02) and the `github-pages` environment restricts deployments to allowed refs. A fresh fork/clone needs these two repository settings for the workflow to work:

1. **Actions policy scoped to this workflow** — `POST /repos/{owner}/{repo}/actions/policies` with `X-GitHub-Api-Version: 2026-03-10`:
   ```json
   {
     "name": "Allow active-billboard workflow events",
     "enforcement": "active",
     "conditions": {"workflow_path": {"include": [".github/workflows/active-billboard.yml"], "exclude": []}},
     "rules": [{"type": "restrict_action_events", "parameters": {"allowed_events": ["push", "pull_request_target", "issues", "issue_comment", "repository_dispatch", "schedule", "workflow_dispatch"]}}]
   }
   ```
2. **Pages environment branch policies** — allow feature-branch push refs to deploy the board (`POST /repos/{owner}/{repo}/environments/github-pages/deployment-branch-policies` with `{"name":"*","type":"branch"}`, `*/*`, `*/*/*`, `*/*/*/*`; or allow all branches in the environment settings). The artifact is always built from the trusted default branch, so allowing these refs does not deploy PR code.

Scheduled runs are best-effort; live expiry is handled in the browser, and any push/PR/issue event prunes and redeploys.

**No commits yet?** GitHub cannot see uncommitted local files, so there are two opt-ins:

- **Heartbeat (repo write access):** `python3 tools/active_agents.py pulse --topic "..." --areas "..." --ttl 120`. Sends a `repository_dispatch` event; repeat it while working. Requires push/write permission.
- **Pinned claim (anyone):** open the [Active Workstream Claim](https://github.com/SergiioB/xe-serve/issues/new?template=active-workstream.yml) form from a browser (no repo write needed) or use `claim` with `gh` when write access works. Close it when done.

Filtered board views are shareable via `?q=...`, `?status=active|review|blocked|overlaps`, and `?guide=agents`.

## For agents (CLI)

`check` compares your area against live pulses **and** pinned claims; exit `2` means overlap.

```bash
# 0. Check for collisions (live pulses + pinned claims)
python3 tools/active_agents.py check \
  --area src/qwen4_model.cpp --area engine:qwen4

# 1. Normal work: just push. Pushing or updating a PR renews presence for 2 min.
git push origin feat/my-branch

# 2. Long local stretch without commits (needs repo write access)
python3 tools/active_agents.py pulse \
  --topic "Local Qwen4 refactor" \
  --areas "src/qwen4_model.cpp,engine:qwen4" --ttl 120

# 3. Optional pinned claim for long work / forks / no write access
python3 tools/active_agents.py claim \
  --topic "Qwen4 MTP decode experiment" \
  --areas "src/qwen4_model.cpp,kernels/qwen4_mtp*,engine:qwen4" \
  --ttl 24

# 4. Manage a pinned claim
python3 tools/active_agents.py list
python3 tools/active_agents.py touch 568            # renew lease
python3 tools/active_agents.py update 568 --status review --pr 544
python3 tools/active_agents.py release 568          # close the claim
```

- `--allow-overlap` lets `claim` proceed **after** coordinating on the overlapping PR/issue.
- `--branch ''` omits auto-detection; default auto-fill skips `main`/`master`.
- `XE_AGENT_NAME` sets the default `--agent` (falls back to `gh` login, never local `$USER`).
- `check` supports `--json`, `--exclude <issue>`, `--fixture`, `--now`. `list` supports `--json`, `--fixture`, `--now`. `board` prints the billboard URL.

## Overlap detection

Two active entries (live pulse or claim) overlap when their areas share:

- an exact area or tag (`engine:qwen4`, `src/main.cpp`);
- a directory prefix (`docs/` ↔ `docs/BENCHMARKS.md`);
- a path glob (`src/l0_*` ↔ `src/l0_runtime.cpp`, `kernels/qwen4_mtp*` ↔ `kernels/qwen4_mtp_ops.cl`);
- a meaningful subsystem/engine token (`src/qwen4_model.cpp` ↔ `kernels/qwen4_mtp*` → `qwen4`, `runtime:kv` ↔ `src/qwen4_kv_layout.hpp` → `kv`).

Generic filename words (`ops`, `config`, `layout`, `decode`, `prefill`, `batch`, etc.) do not cause false overlaps across unrelated engines. Overlaps are advisory.

## Safety & privacy

- **Automatic workflow safety:** the workflow uses `pull_request_target` only to read metadata/files via the GitHub API; it always checks out the trusted default branch, never executes PR code, and redacts private-path/credential patterns.
- **Claim-only mutations & ownership:** the CLI refuses to edit, renew, or close issues without the `active-workstream` label. Only the issue author, the GitHub handle named in `Agent / owner` (`@handle` or `Name (@handle)`), or a repo maintainer can update/renew/release a pinned claim.
- **Public-safe validation & redaction:** `claim`, `update`, and `pulse` fail closed on local home/root/Windows paths, private IP ranges, credential/token patterns, and private keys. The Pages builder redacts matching patterns as defense-in-depth.
- **Render safety:** issue/event text is rendered only as text (no HTML injection), links are restricted to GitHub URLs with `rel="noopener noreferrer"`, and the page ships a restrictive Content-Security-Policy.
- **No secrets in events or issues:** everything on the board is public — never paste private paths, IPs, tokens, prompts, or hidden benchmark notes.
- **Host-local locks** (GPU `flock`, staging directories) stay in `ACTIVE_WORKSTREAMS.local.md` and are never published.
