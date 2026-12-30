#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Synchronize and verify the vendored public Intel XPU inference-optimisation skill.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/docs/reference/intel-xpu-inference-optimisation"
UPSTREAM_URL="https://github.com/SergiioB/intel-xpu-inference-optimisation-skill"
SKILL_REL="docs/reference/intel-xpu-inference-optimisation"

usage() {
    cat <<USAGE
Usage:
  $0 --from <local_checkout>   Sync from a local upstream repository checkout or skill directory
  $0 --ref <branch_or_tag>     Shallow-clone upstream at a branch/tag and sync
  $0 --check                   Verify destination files against .upstream-sync.json and privacy rules
USAGE
}

fail() { echo "sync_xpu_skill: $*" >&2; exit 1; }
need_mode() { [ -n "${MODE:-}" ] && fail "choose exactly one mode"; MODE="$1"; ARG="$2"; }

MODE=""
ARG=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --from|--ref)
            [ "$#" -ge 2 ] || fail "$1 needs a value"
            need_mode "$1" "$2"
            shift 2
            ;;
        --check)
            need_mode "$1" ""
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
done
[ -n "$MODE" ] || { usage >&2; exit 2; }

if [ "$MODE" = "--check" ]; then
    python3 - "$ROOT" <<'PY'
import hashlib, json, os, re, sys
from pathlib import Path

root = Path(sys.argv[1])
dest = root / "docs" / "reference" / "intel-xpu-inference-optimisation"
manifest_path = dest / ".upstream-sync.json"
if not manifest_path.is_file():
    raise SystemExit("sync_xpu_skill: missing .upstream-sync.json; run a sync first")
manifest = json.loads(manifest_path.read_text())
expected = manifest.get("files")
if not isinstance(expected, dict) or not expected:
    raise SystemExit("sync_xpu_skill: manifest has no per-file SHA-256 map")

def hx(s):
    return bytes.fromhex(s).decode("ascii")

host_and_tool_words = [
    "6465736b746f70", "736f796f", "6e7563", "7865325f726c5f6c6162",
    "636c61756465", "636f646578", "646576696e", "616e7468726f706963",
    "6f707573", "736f6e6e6574", "67656d696e69", "6e656f6e",
]
word_alt = "|".join(re.escape(hx(x)) for x in host_and_tool_words)
private_path = re.compile(r"/(?:" + hx("64617461") + "|" + hx("686f6d65") + r")/")
private_ip = re.compile(
    r"(?<![\d.])(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\d.])"
)
forbidden_word = re.compile(r"\b(?:" + word_alt + r"|swe-?\d|glm-?\d)\b", re.I)
pci_bdf = re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
checks = (("private path", private_path), ("private IP", private_ip),
          ("private host/agent term", forbidden_word), ("concrete PCI BDF", pci_bdf))

errors = []
actual = {}
for p in sorted(dest.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(dest).as_posix()
    if rel != ".upstream-sync.json":
        actual[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        errors.append(f"{rel}: non-UTF-8 file in public skill payload")
        continue
    for label, rx in checks:
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                errors.append(f"{rel}:{lineno}: {label}: {line.strip()[:160]}")

missing = sorted(set(expected) - set(actual))
extra = sorted(set(actual) - set(expected))
changed = sorted(rel for rel in set(expected) & set(actual) if expected[rel] != actual[rel])
for rel in missing:
    errors.append(f"{rel}: missing")
for rel in extra:
    errors.append(f"{rel}: unexpected file not in manifest")
for rel in changed:
    errors.append(f"{rel}: sha256 mismatch")

if errors:
    print("[FAIL] intel-xpu skill sync/privacy check")
    for e in errors[:120]:
        print("  " + e)
    if len(errors) > 120:
        print(f"  ... {len(errors) - 120} more")
    raise SystemExit(1)
print(f"[PASS] intel-xpu skill sync check ({len(actual)} files match manifest; privacy scan clean)")
PY
    exit 0
fi

# Sync mode. Resolve the upstream checkout first.
CLEANUP=""
if [ "$MODE" = "--ref" ]; then
    command -v git >/dev/null 2>&1 || fail "git is required"
    TMP="$(mktemp -d)"
    CLEANUP="$TMP"
    trap '[ -z "$CLEANUP" ] || rm -rf "$CLEANUP"' EXIT
    git clone --quiet --depth 1 --branch "$ARG" "$UPSTREAM_URL" "$TMP/repo" || fail "could not clone ref '$ARG' from $UPSTREAM_URL"
    SRC_ROOT="$TMP/repo"
else
    SRC_ROOT="$ARG"
fi
[ -d "$SRC_ROOT" ] || fail "source does not exist: $SRC_ROOT"

if [ -f "$SRC_ROOT/SKILL.md" ]; then
    SRC_SKILL="$SRC_ROOT"
elif [ -f "$SRC_ROOT/$SKILL_REL/SKILL.md" ]; then
    SRC_SKILL="$SRC_ROOT/$SKILL_REL"
else
    fail "source is neither the skill directory nor an upstream checkout containing $SKILL_REL"
fi

BASE_SHA="unknown"
TREE_STATE="non-git snapshot"
if git -C "$SRC_ROOT" rev-parse HEAD >/dev/null 2>&1; then
    BASE_SHA="$(git -C "$SRC_ROOT" rev-parse HEAD)"
    if [ -n "$(git -C "$SRC_ROOT" status --porcelain 2>/dev/null)" ]; then
        TREE_STATE="dirty snapshot ahead of base commit"
    else
        TREE_STATE="clean"
    fi
fi

python3 - "$ROOT" "$SRC_SKILL" "$BASE_SHA" "$TREE_STATE" <<'PY'
import hashlib, json, os, re, shutil, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
src = Path(sys.argv[2])
base_sha = sys.argv[3]
tree_state = sys.argv[4]
dest = root / "docs" / "reference" / "intel-xpu-inference-optimisation"

def hx(s):
    return bytes.fromhex(s).decode("ascii")

data_word = hx("64617461")
home_word = hx("686f6d65")
display_word = hx("6465736b746f70")
pci_bdf = re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
local_path = re.compile(r"/(?:" + re.escape(data_word) + "|" + re.escape(home_word) + r")/")
display_rx = re.compile(r"\b" + re.escape(display_word) + r"\b", re.I)

def normalize(text):
    # Preserve readable prose for known upstream examples, then apply generic placeholder rules.
    dtop = display_word
    pci_example = hx("303030303a30663a30302e30")
    exact = [
        ("local paths (`/" + data_word + "/...`, `/" + home_word + "/...`)",
         "local paths (home directories or host-specific data mounts)"),
        ("`/" + data_word + "/...`, PCI IDs",
         "host-specific data mounts, PCI IDs"),
        ("live on `/" + data_word + "/*`. Always pass `--log-driver none` (or redirect logs to `/" + data_word + "/*`)",
         "live on an external data mount. Always pass `--log-driver none` (or redirect logs to that mount)"),
        ("drives the " + dtop + " (`DNR-024`)", "drives a graphical session (`DNR-024`)"),
        ("Display-driving B70 " + dtop + " VRAM overhead", "Display-driving B70 compositor VRAM overhead"),
        ("driving a KDE/GNOME " + dtop + " routinely", "driving a KDE/GNOME graphical session routinely"),
        (dtop + "_vram", "compositor_vram"),
        (dtop + " clients", "compositor clients"),
        ("& " + dtop + " `drm-resident-vram0`", "& compositor `drm-resident-vram0`"),
        ("(" + dtop + " + 1 GiB)", "(compositor_vram + 1 GiB)"),
        ("lab example: second B70 `" + pci_example + "`", "example placeholder: second B70 `<pci-bdf>`"),
        ("lab example: second B70 at `" + pci_example + "`", "example placeholder: second B70 at `<pci-bdf>`"),
    ]
    for before, after in exact:
        text = text.replace(before, after)
    # Public snapshots use host-independent placeholders for examples of local resources.
    text = local_path.sub("<local-path>/", text)
    text = pci_bdf.sub("<pci-bdf>", text)
    text = display_rx.sub("compositor", text)
    return text

if not src.is_dir() or not (src / "SKILL.md").is_file():
    raise SystemExit("sync_xpu_skill: source skill directory is invalid")

payload_parent = Path(tempfile.mkdtemp(prefix="xpu-skill-sync-"))
try:
    payload = payload_parent / "payload"
    payload.mkdir()
    count = 0
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__"}]
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src)
        out_dir = payload / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in sorted(filenames):
            if name in {".upstream-sync.json"} or name.endswith((".pyc", ".pyo")):
                continue
            sp = cur / name
            if not sp.is_file() or sp.is_symlink():
                raise SystemExit(f"sync_xpu_skill: refusing non-regular file or symlink {sp}")
            rel = (rel_dir / name).as_posix() if rel_dir.as_posix() != "." else name
            try:
                text = sp.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                raise SystemExit(f"sync_xpu_skill: non-UTF-8 public payload file {rel}: {e}")
            (payload / rel).write_text(normalize(text), encoding="utf-8")
            count += 1
    if count == 0:
        raise SystemExit("sync_xpu_skill: source contained no files")

    # Replace only the vendored skill directory, never anything outside it.
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(payload, dest)

    files = {}
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            rel = p.relative_to(dest).as_posix()
            if rel != ".upstream-sync.json":
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "upstream_repo": "https://github.com/SergiioB/intel-xpu-inference-optimisation-skill",
        "upstream_base_commit_sha": base_sha,
        "source_tree_state": tree_state,
        "synced_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "payload_normalization": "xe-serve-public-hygiene-v1",
        "files": files,
    }
    (dest / ".upstream-sync.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[PASS] synced {len(files)} files into {dest.relative_to(root)} (base {base_sha[:12]}, {tree_state})")
finally:
    shutil.rmtree(payload_parent, ignore_errors=True)
PY

"$0" --check
