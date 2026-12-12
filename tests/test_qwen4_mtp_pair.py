#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Check staggered two-slot MTP against serial greedy and count submissions.

Start a dedicated Qwen4 server with graph replay, XE_SERVE_HOST_PROFILE=1,
--max-concurrent 2 --mtp-k 3 --no-prefix-cache --max-seq 8192. Capture stderr.
Run once with XE_MTP_DRAFT_PAIR=0 and again on a fresh server with it set to 1:
  python3 tests/test_qwen4_mtp_pair.py --port 8080 --log off.log --baseline ref.json
  python3 tests/test_qwen4_mtp_pair.py --port 8080 --log on.log --paired ref.json
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import threading
import time
from urllib.request import Request, urlopen


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def profile(log, start):
    # The scheduler reports on completion of each request, just after handing
    # off its stats to the HTTP thread. Sum both windows regardless of order.
    until = time.monotonic() + 5
    pattern = rb"\[HOST-PROFILE scheduler window\].*? submit=[0-9.]+ms/(\d+) sync=[0-9.]+ms/(\d+)"
    while time.monotonic() < until:
        with log.open("rb") as f:
            f.seek(start)
            counts = re.findall(pattern, f.read())
        if len(counts) == 2:
            return [sum(map(int, col)) for col in zip(*counts)]
        time.sleep(0.02)
    raise RuntimeError("Expected two scheduler windows. Check XE_SERVE_HOST_PROFILE=1 and server isolation.")


def run(args):
    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        return urlopen(Request(f"http://127.0.0.1:{args.port}{path}", body, {"Content-Type": "application/json"}),
                       timeout=90)

    with request("/v1/capabilities") as response:
        caps = json.load(response)
    check(caps["drafter"] == "mtp" and caps["max_concurrent"] == 2 and not caps["prefix_cache"],
          "Use a two-slot MTP server with the prefix cache disabled")

    prompts, refs = [], []
    limits = (128, 64)
    # The long prompt crosses the QSA boundary at 2051. Both slots must
    # advance through different buckets while retaining their own history.
    for i, size in enumerate((2008, 96)):
        fixture = "".join(f"def case_{i}_{j}(x):\n    return x + {j}\n\n" for j in range(300))
        with request("/tokenize", {"prompt": fixture}) as response:
            ids = json.load(response)["tokens"][-size:]
        check(len(ids) == size, "Fixture is too short")
        prompts.append(dict(prompt=ids, temperature=0, max_tokens=limits[i]))
        # Asking for logprobs disables speculation on this server. Compare
        # individual visible token pieces, including whitespace, on both arms.
        with request("/v1/completions", dict(prompts[i], logprobs=1)) as response:
            result = json.load(response)
        pieces = result["choices"][0]["logprobs"]["tokens"]
        check(not result["timings"].get("spec_drafted") and len(pieces) == limits[i],
              f"Unusable serial reference for lane {i}")
        refs.append(pieces)

    def stream(i, started):
        pieces = []
        stats = None
        payload = dict(prompts[i], stream=True, stream_options={"include_usage": True})
        with request("/v1/completions", payload) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                obj = json.loads(line[6:])
                check("error" not in obj, f"Stream error on lane {i}")
                for choice in obj.get("choices", []):
                    if choice["text"]:
                        pieces.append(choice["text"])
                        if started is not None:
                            started.set()
                if "timings" in obj:
                    stats = obj["timings"]
        check(stats and stats.get("spec_batched_steps", 0) > 1 and stats.get("spec_drafted", 0) > 0,
              f"No shared MTP verify on lane {i}")
        check(pieces == refs[i] and stats["predicted_n"] == limits[i], f"Serial mismatch on lane {i}")

    receipt = {"pieces": refs, "counts": []}
    for first in (0, 1):
        start = args.log.stat().st_size
        event = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a = pool.submit(stream, first, event)
            check(event.wait(30), "First lane never produced text")
            b = pool.submit(stream, 1 - first, None)
            a.result()
            b.result()
        counts = profile(args.log, start)
        receipt["counts"].append(counts)
        print(f"PASS first={first} serial pieces match, submits={counts[0]}, syncs={counts[1]}")

    if args.baseline:
        with args.baseline.open("x") as f:
            json.dump(receipt, f)
    else:
        baseline = json.loads(args.paired.read_text())
        check(refs == baseline["pieces"], "Reference changed between runs")
        for i, (submits, syncs) in enumerate(receipt["counts"]):
            before = baseline["counts"][i]
            check(submits < before[0] and syncs < before[1], f"No reduction for first={i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    arm = parser.add_mutually_exclusive_group(required=True)
    arm.add_argument("--baseline", type=Path)
    arm.add_argument("--paired", type=Path)
    run(parser.parse_args())
