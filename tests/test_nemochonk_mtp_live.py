#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2027 xe-serve contributors
"""Exercise MTP live boundaries on an otherwise idle, fresh single-GPU NemoChonk server.

Start with XE_NC_STEP_STATS=1, --mtp-k 2 and --prefix-cache-mb 768.
Redirect stderr to a local file, then pass --port PORT --log FILE.
"""
import argparse
import http.client
import json
from pathlib import Path


def check(port, log):
    def post(path, body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path} returned {response.status}")
            return json.loads(data)
        finally:
            conn.close()

    def complete(ids, limit, **opts):
        return post("/v1/completions", dict(prompt=ids, temperature=0, max_tokens=limit, **opts))

    def live(ids, limit):
        offset = log.stat().st_size
        result = complete(ids, limit)
        # A changed continuation can end at EOS before the requested limit.
        emitted = result["usage"]["completion_tokens"]
        if not 1 <= emitted <= limit or result["timings"]["predicted_n"] != emitted:
            raise RuntimeError(f"Unexpected completion length at {limit} tokens")
        count = len(ids) + emitted - 1
        with log.open("rb") as stream:
            stream.seek(offset)
            marker = f"[nc-mtp-live] tokens={count} aligned=1".encode()
            if marker not in stream.read():
                raise RuntimeError(f"Missing aligned live MTP state at {count} tokens")
        return result

    # Obtain exact target token ids with a non-speculative reference. Include
    # a one-token prefill on the following request and a changed lookahead.
    limits = (1, 2, 3, 7, 16, 28, 33, 49, 68)
    for limit in limits:
        prompt = f"Batch {limit}. Repeat these records in order, verbatim.\n"
        prompt += "\n".join(f"Item {i}, queue {i % 7}, status pending." for i in range(32))
        body = dict(messages=[{"role": "user", "content": prompt}], reasoning_effort="off")
        tokens = post("/tokenize", body)["tokens"]
        reference = complete(tokens, limit, logprobs=1)
        ids = reference["choices"][0]["logprobs"]["token_ids"]
        if len(ids) != limit:
            raise RuntimeError(f"Fixture ended early at {len(ids)} tokens")
        prime = live(tokens, limit)
        if (prime["usage"]["completion_tokens"] != limit or
                prime["choices"][0]["text"] != reference["choices"][0]["text"]):
            raise RuntimeError(f"Greedy mismatch at {limit} tokens")
        if limit >= 7 and not prime["timings"].get("spec_drafted"):
            raise RuntimeError("Expected an MTP proposal")
        follow = tokens + ids
        if limit % 2:
            mid = len(tokens) // 2
            start = next(i for i in range(mid, mid + 32) if tokens[i] != follow[-1])
            follow[-1:] = tokens[start:start + 12]
        extension = live(follow, 8)
        cached = extension["timings"]["cache_n"]
        if cached != len(tokens) + limit - 1 or extension["timings"]["cache_status"] != "live":
            raise RuntimeError(f"Expected a live hit at {limit} tokens, got {cached} cached tokens")
        print(f"PASS aligned MTP prefix at limit {limit}, reused {cached} tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    check(args.port, args.log)
