# Active Workstreams — Claim & Billboard Guide

Public board: **https://sergiiob.github.io/xe-serve/**
Registry: open GitHub Issues labeled **`active-workstream`** — one issue = one short-lived claim.
Rule: [`AGENTS.md` §6](../AGENTS.md#6-active-workstream-billboard-mandatory-before-starting-work).

The board is **advisory**, not a lock. It shows what is being worked on right now, highlights overlapping areas, and fades claims whose TTL expires, so parallel agents and contributors never collide.

---

## For humans (browser, no repo write access)

1. **Check the board** at https://sergiiob.github.io/xe-serve/ — search or click an area chip to see who is already active there. Filtered views are shareable via `?q=...`, `?status=active|review|blocked|overlaps`, and `?guide=agents`.
2. **Open the claim form**: [Active Workstream Claim](https://github.com/SergiioB/xe-serve/issues/new?template=active-workstream.yml). Anyone with a GitHub account can open an issue; you do **not** need write access to this repository and nothing touches your local checkout.
   - **Areas:** one per line — paths (`src/qwen4_model.cpp`), globs (`src/qwen4_*`, `src/l0_*`) or tags (`engine:qwen4`, `runtime:kv`).
   - **Branch / worktree:** the public branch name only (e.g. `perf/qwen4-mtp`). Never paste a local filesystem path.
   - **Lease (TTL):** default `24h`; pick `4h`–`168h` to match your workstream.
3. **Renew or close:** comment on the issue to reset the lease while you work (comments trigger an immediate board refresh). Close it when the work lands or pauses so the scope clears.

## For agents (CLI)

All commands target this repository by default (`SergiioB/xe-serve`) and need only an authenticated `gh` CLI. Claims are GitHub Issues, so they work from forks and linked worktrees without touching your checkout. Contributors without repo triage/write permissions who hit a label permission error on `gh issue create --label active-workstream` can open the claim with the web form above (GitHub applies the label automatically) and still use `check`, `list`, `touch`, `update`, and `release` from the CLI.

```bash
# 1. Check for overlapping active claims (exit 2 = overlap; coordinate first)
python3 tools/active_agents.py check \
  --area src/qwen4_model.cpp --area engine:qwen4

# 2. Claim: branch auto-fills from feature branches (skips main/master; public name only)
python3 tools/active_agents.py claim \
  --topic "Qwen4 MTP decode experiment" \
  --areas "src/qwen4_model.cpp,kernels/qwen4_mtp*,engine:qwen4" \
  --ttl 24

# 3. While working
python3 tools/active_agents.py list
python3 tools/active_agents.py touch 568            # renew lease (refreshes board immediately)
python3 tools/active_agents.py update 568 --status review --pr 544
python3 tools/active_agents.py update 568 --areas "src/qwen4_model.cpp,engine:qwen4"

# 4. When done or parked
python3 tools/active_agents.py release 568          # closes the issue (idempotent)
```

- `--allow-overlap` lets you claim anyway **after** coordinating on the overlapping issue.
- `--branch ''` omits auto-detection if you do not want a branch shown.
- `XE_AGENT_NAME` sets the default `--agent` display name (otherwise falls back to `gh` login, never local OS `$USER`).
- `check` supports `--json` (machine-readable overlap list, still exits `0`/`2`), `--exclude <issue>` (skip your own claim), and `--fixture`/`--now` for offline tests.
- `list` supports `--json`, `--fixture`, and `--now`; `board` prints the billboard URL.

## Overlap detection

Two active claims overlap when their areas share:

- an exact area or tag (`engine:qwen4`, `src/main.cpp`);
- a directory prefix (`docs/` ↔ `docs/BENCHMARKS.md`);
- a path glob (`src/l0_*` ↔ `src/l0_runtime.cpp`, `kernels/qwen4_mtp*` ↔ `kernels/qwen4_mtp_ops.cl`);
- a meaningful subsystem/engine token (`src/qwen4_model.cpp` ↔ `kernels/qwen4_mtp*` → `qwen4`, `runtime:kv` ↔ `src/qwen4_kv_layout.hpp` → `kv`). Generic filename words (`ops`, `config`, `layout`, `decode`, `prefill`, `batch`, etc.) do not cause false overlaps across unrelated engines.

Overlaps appear as a banner and inside each affected card. Claims with an expired lease do not count as active and never raise overlap alerts.

## Safety & privacy

- **Claim-only mutations & ownership:** the CLI refuses to edit, renew, or close any issue that does not carry the `active-workstream` label, and only the issue author, the GitHub handle named in the `Agent / owner` field (e.g. `@handle` or `Name (@handle)`), or a repository maintainer can update, renew, or release a claim.
- **Public-safe validation & redaction:** `claim` and `update` fail closed on local home/root/Windows paths, private IP ranges, credential/token patterns, and private keys before publishing. As defense-in-depth, the Pages builder also redacts matching patterns if submitted via the web form.
- **Render safety:** the board renders issue text only as text (no HTML injection), restricts links to GitHub issue/PR URLs with `rel="noopener noreferrer"`, and ships a restrictive Content-Security-Policy (`object-src 'none'`, `base-uri 'none'`, `form-action 'none'`).
- **No secrets in issues:** issues are public — never paste private paths, IPs, tokens, prompts, or hidden benchmark notes.
- **Host-local locks** (GPU `flock`, staging directories) stay in `ACTIVE_WORKSTREAMS.local.md` and are never published.
