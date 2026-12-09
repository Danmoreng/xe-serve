#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
Compare two xe-serve kernel packs (directories or .tar.gz archives) at the per-kernel
machine-code (.text.*) level for both bmg_g21 and bmg_g31 AOT binaries.

Exits 0 iff every changed/added/removed kernel is explicitly allow-listed (or no kernels
changed). Prevents accidental IGC/kernel regressions from slipping into a release.
"""
import argparse, hashlib, re, subprocess, sys, tarfile, tempfile
from pathlib import Path


def extract_if_tarball(p: Path, tmp_root: Path, tag: str) -> Path:
    if p.is_dir():
        return p
    out = tmp_root / tag
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(p, "r:*") as tf:
        tf.extractall(out)
    # Handle tarball containing a single subdirectory or flat files
    entries = list(out.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return out


def parse_zebin_text_hashes(bin_path: Path, tmp_elf: Path) -> dict[str, tuple[int, str]]:
    data = bin_path.read_bytes()
    idx = data.find(b"\x7fELF")
    if idx < 0:
        raise RuntimeError(f"No ELF/ZEBIN header found in {bin_path}")
    elf = data[idx:]
    tmp_elf.write_bytes(elf)
    # Collect per-kernel relocation offsets so adding another kernel to the same .cl module
    # (which shifts .const/.strtab addresses) does not cause false-positive hash diffs.
    rel_out = subprocess.check_output(["readelf", "-rW", str(tmp_elf)], text=True)
    relocs: dict[str, list[int]] = {}
    cur_rel_k: str | None = None
    for line in rel_out.splitlines():
        mh = re.match(r"Relocation section '\.rela?\.text\.([^']+)'", line)
        if mh:
            cur_rel_k = mh.group(1)
            relocs.setdefault(cur_rel_k, [])
            continue
        if cur_rel_k is not None:
            mr = re.match(r"\s*([0-9a-f]+)\s+[0-9a-f]+\s+\S+", line)
            if mr:
                relocs[cur_rel_k].append(int(mr.group(1), 16))
            elif line.strip() == "":
                cur_rel_k = None

    out = subprocess.check_output(["readelf", "-SW", str(tmp_elf)], text=True)
    # Section header columns: [Nr] Name Type Addr Off Size ...
    res: dict[str, tuple[int, str]] = {}
    for line in out.splitlines():
        m = re.search(r"\]\s+\.text\.(\S+)\s+PROGBITS\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
        if not m:
            continue
        kname = m.group(1)
        off = int(m.group(2), 16)
        sz = int(m.group(3), 16)
        buf = bytearray(elf[off : off + sz])
        # Zero out relocated 8-byte fields (address/offset placeholders) before hashing instructions
        for roff in relocs.get(kname, ()):
            for b in range(roff, min(roff + 8, len(buf))):
                buf[b] = 0
        digest = hashlib.sha256(buf).hexdigest()[:16]
        res[kname] = (sz, digest)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-kernel .text.* diff gate for xe-serve AOT packs")
    ap.add_argument("baseline", help="Baseline kernel dir or .tar.gz")
    ap.add_argument("candidate", help="Candidate kernel dir or .tar.gz")
    ap.add_argument("--allow-changed", default="",
                    help="Comma-separated list of allowed module:kernel_name or module:* patterns")
    args = ap.parse_args()

    allow = [x.strip() for x in args.allow_changed.split(",") if x.strip()]

    def is_allowed(mod: str, kname: str) -> bool:
        for pat in allow:
            if pat == "*" or pat == f"{mod}:*" or pat == f"{mod}:{kname}" or pat == kname:
                return True
        return False

    with tempfile.TemporaryDirectory(prefix="xe_kdiff_") as td:
        tmp = Path(td)
        bdir = extract_if_tarball(Path(args.baseline), tmp, "base")
        cdir = extract_if_tarball(Path(args.candidate), tmp, "cand")

        bins_b = {p.name: p for p in sorted(bdir.glob("*_bmg_g*.bin"))}
        bins_c = {p.name: p for p in sorted(cdir.glob("*_bmg_g*.bin"))}
        all_bins = sorted(set(bins_b) | set(bins_c))
        if not all_bins:
            print("ERROR: No *_bmg_g*.bin files found!", file=sys.stderr)
            return 2

        unexpected = []
        allowed_changes = []
        identical_kernels = 0

        for fname in all_bins:
            mod = re.sub(r"_bmg_g\d+\.bin$", "", fname)
            pb = bins_b.get(fname)
            pc = bins_c.get(fname)
            if pb is None or pc is None:
                msg = f"{fname}: {'added' if pb is None else 'removed'}"
                if is_allowed(mod, "*"):
                    allowed_changes.append(msg)
                else:
                    unexpected.append(msg)
                continue
            if pb.read_bytes() == pc.read_bytes():
                hb = parse_zebin_text_hashes(pb, tmp / "a.elf")
                identical_kernels += len(hb)
                continue
            hb = parse_zebin_text_hashes(pb, tmp / "a.elf")
            hc = parse_zebin_text_hashes(pc, tmp / "b.elf")
            for k in sorted(set(hb) | set(hc)):
                vb, vc = hb.get(k), hc.get(k)
                if vb == vc:
                    identical_kernels += 1
                    continue
                msg = f"{fname}:{k} ({vb} -> {vc})"
                if is_allowed(mod, k):
                    allowed_changes.append(msg)
                else:
                    unexpected.append(msg)

        print(f"[kernel-pack-diff] checked {len(all_bins)} AOT binaries: "
              f"{identical_kernels} identical kernels, {len(allowed_changes)} allowed changes, "
              f"{len(unexpected)} unexpected changes")
        for m in allowed_changes:
            print(f"  [ALLOWED]    {m}")
        for m in unexpected:
            print(f"  [UNEXPECTED] {m}", file=sys.stderr)
        return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
