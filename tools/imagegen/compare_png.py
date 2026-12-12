#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Compare two existing 1024² RGB PNGs on CPU, without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from decode_reference import read_rgb, rgb_metrics


def compare(expected, actual):
    left, right = read_rgb(expected), read_rgb(actual)
    return dict(reference_rgb_sha256=hashlib.sha256(left).hexdigest(),
                rgb_sha256=hashlib.sha256(right).hexdigest(),
                rgb8=rgb_metrics(left, right))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.expected, args.actual), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        sys.exit(f"PNG comparison refused: {exc}")
