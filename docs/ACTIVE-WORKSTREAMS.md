# Active Workstreams — Claim & Billboard Guide

Public board: **https://sergiiob.github.io/xe-serve/**
Registry: open GitHub Issues labeled **`active-workstream`** — one issue = one short-lived claim.
Rule: [`AGENTS.md` §6](../AGENTS.md#6-active-workstream-billboard-mandatory-before-starting-work).

The board is **advisory**, not a lock. It shows what is being worked on right now, highlights overlapping areas, and fades claims whose TTL expires, so parallel agents and contributors never collide.

---

## For humans (browser, no repo write access)

1. **Check the board** at https://sergiiob.github.io/xe-serve/ — search or click an area chip to see who is already active there.
2. **Open the claim form**: [Active Workstream Claim](https://github.com/SergiioB/xe-serve/issues/new?template=active-workstream.yml). Anyone with a GitHub account can open an issue; you do **not** need write access to this repository and nothing touches your local checkout.
   - **Areas:** one per line — paths (`src/qwen4_model.cpp`), globs/keywords (`src/qwen4_*`, `engine:qwen4`) or tags.
   - **Branch / worktree:** the public branch name only (e.g. `perf/qwen4-mtp`). Never paste a local filesystem path.
   - **Lease (TTL):** default `24h`; pick `4h`–`168h` to match your workstream.
3. **Renew or close:** comment on the issue to reset the lease while you work. Close it when the work lands or pauses so the scope clears.

## For agents (CLI)

All commands target this repository by default (`SergiioB/xe-serve`) and need only an authenticated `gh` CLI. Claims are GitHub Issues, so they work from forks and linked worktrees without repo write access.

```bash
# 1. Check for overlapping active claims (exit 2 = overlap; coordinate first)
python3 tools/active_agents.py check \
  --area src/qwen4_model.cpp --area engine:qwen4

# 2. Claim: branch/worktree auto-fills from the current checkout (public name only)
python3 tools/active_agents.py claim \
  --topic "Qwen4 MTP decode experiment" \
  --areas "src/qwen4_model.cpp,kernels/qwen4_mtp*,engine:qwen4" \
  --ttl 24

# 3. While working
python3 tools/active_agents.py list
python3 tools/active_agents.py touch 568            # renew lease
python3 tools/active_agents.py update 568 --status review --pr 544
python3 tools/active_agents.py update 568 --areas "src/qwen4_model.cpp,engine:qwen4"

# 4. When done or parked
python3 tools/active_agents.py release 568          # closes the issue
```

- `--allow-overlap` lets you claim anyway **after** coordinating on the overlapping issue.
- `--branch ''` omits auto-detection if you do not want a branch shown.
- `check`/`list` accept `--fixture issues.json` for offline tests; `list --json` prints the board JSON.
- `board` prints the billboard URL.

## Overlap detection

Two active claims overlap when their areas share:

- an exact area or tag (`engine:qwen4`);
- a directory prefix (`src/nemochonk/` ↔ `src/nemochonk_model.cpp`);
- a meaningful keyword/path token (`src/qwen4_model.cpp` ↔ `kernels/qwen4_mtp*` → `qwen4`).

Overlaps appear as a banner and inside each affected card. Claims with an expired lease do not count as active and never raise overlap alerts.

## Safety & privacy

- **Ownership:** only the issue author or a repository maintainer can update, renew or release a claim (GitHub enforces closing/editing; the CLI checks ownership before commenting).
- **Public-safe by fail-closed CLI validation:** `claim` and `update` refuse local home/Windows paths, private IP ranges, credential/token patterns and private keys before publishing.
- **Render safety:** the board renders issue text only as text (no HTML injection), accepts links only from `github.com`, and ships a restrictive Content-Security-Policy.
- **No secrets in issues:** issues are public — never paste private paths, IPs, tokens, prompts, or hidden benchmark notes.
- **Host-local locks** (GPU `flock`, staging directories) stay in `ACTIVE_WORKSTREAMS.local.md` and are never published.
