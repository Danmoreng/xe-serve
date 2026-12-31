#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Disk-only host cache roots for Python tools and kernel builds.

Mirrors src/xe_host_cache.hpp: large caches refuse tmpfs/ramfs, and scratch
files are unlinked immediately after creation.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def path_is_ram_backed(path: str | Path) -> bool:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        st = os.statvfs(probe)
    except OSError:
        return False
    # Linux statvfs does not expose f_type; use /proc/mounts when available.
    try:
        resolved = str(probe.resolve())
    except OSError:
        resolved = str(probe)
    if resolved == "/dev/shm" or resolved.startswith("/dev/shm/") or resolved == "/run" or resolved.startswith("/run/"):
        return True
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    best = ""
    fstype = ""
    for line in mounts:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt, typ = parts[1], parts[2]
        if resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/"):
            if len(mnt) >= len(best):
                best, fstype = mnt, typ
    return fstype in {"tmpfs", "ramfs"}


def user_cache_root() -> Path | None:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg and Path(xdg).is_absolute() and not path_is_ram_backed(xdg):
        return Path(xdg) / "xe-serve"
    home = os.environ.get("HOME", "").strip()
    if home and not path_is_ram_backed(home) and not path_is_ram_backed(Path(home) / ".cache"):
        return Path(home) / ".cache" / "xe-serve"
    return None


def pick_disk_dir(candidates: list[Path]) -> Path | None:
    for cand in candidates:
        if path_is_ram_backed(cand):
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if not path_is_ram_backed(cand):
            return cand
    return None


def scratch_file(prefix: str, suffix: str = "") -> tuple[int, str]:
    """Create a scratch file and unlink its directory entry immediately."""
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.unlink(path)
    return fd, path


def named_scratch(prefix: str, suffix: str = "") -> tuple[int, str]:
    """Create a named scratch file. The caller must unlink `path` when finished."""
    return tempfile.mkstemp(prefix=prefix, suffix=suffix)
