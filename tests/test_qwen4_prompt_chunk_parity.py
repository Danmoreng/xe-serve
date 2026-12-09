#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU regression: greedy output of a short prompt must not depend on --max-concurrent or the draft depth.

A prompt chunk of 9..16 tokens ran the decode kernels when the server's decode batch was 12..32 rows
(--max-concurrent >= 9, or MTP / DFlash-2 with C*(K+1) > 8), and the prefill kernels on a serial server
(decode batch 8). Near ties then flipped: with --max-concurrent 4 --mtp-k 3, three of these four prompts differed
from the serial server within the first 30 tokens, even when the requests were sent one at a time.

Each prompt is served by a serial server (`--max-concurrent 1 --mtp-k 0`, the reference) and compared with:
  plain16  `--max-concurrent 16 --mtp-k 0`, one request at a time (no drafter, no multi-slot batch)
  mtp4x3   `--max-concurrent 4 --mtp-k 3`, all requests at once (16-row verify batches)
The test asserts that the prompts are 9..16 tokens long, so the cell exercises the range that diverged.
Requires a Qwen4 checkpoint with the MTP head. Stop other servers on the chosen device first.
"""
import argparse
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = [
    'Explain in four sentences why the sky looks blue.',
    'List the planets of the solar system with one fact each.',
    'Write a C function that reverses a string in place.',
    'Name three uses of a hash map in compilers.',
]
CONFIGS = {
    'serial': (['--max-concurrent', '1', '--mtp-k', '0'], False),
    'plain16': (['--max-concurrent', '16', '--mtp-k', '0'], False),
    'mtp4x3': (['--max-concurrent', '4', '--mtp-k', '3'], True),
}


def post(port, path, body):
    req = Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


@contextmanager
def serve(args, flags, log_path):
    cmd = [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels, '--device', str(args.device),
           '--max-seq', '8192', '--kv-quant', 'int8', '--no-prefix-cache', '--no-vision', '--no-update-check',
           '--host', '127.0.0.1', '--port', str(args.port)] + flags
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'XE_Q4_BATCH_STATS': '1'})
        try:
            until = time.monotonic() + 240
            while time.monotonic() < until:
                assert proc.poll() is None, (cmd, proc.returncode, log_path)
                try:
                    urlopen(f'http://127.0.0.1:{args.port}/health', timeout=2).read()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(log_path)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def complete(port, prompt, max_tokens):
    j = post(port, '/v1/completions', {'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0})
    return j['choices'][0]['text']


def run(args, concurrent):
    if not concurrent:
        return [complete(args.port, p, args.max_tokens) for p in PROMPTS]
    out = [None] * len(PROMPTS)
    barrier = threading.Barrier(len(PROMPTS))

    def work(i):
        barrier.wait(timeout=60)
        out[i] = complete(args.port, PROMPTS[i], args.max_tokens)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(PROMPTS))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--binary', default='build/xe-serve')
    ap.add_argument('--kernels', default='kernels')
    ap.add_argument('--model', required=True)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--port', type=int, default=18981)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--log-dir', type=Path, default=Path('/tmp'))
    args = ap.parse_args()

    texts = {}
    for name, (flags, concurrent) in CONFIGS.items():
        with serve(args, flags, args.log_dir / f'xe_prompt_chunk_{name}.log'):
            if name == 'serial':
                lengths = [post(args.port, '/tokenize', {'prompt': p})['count'] for p in PROMPTS]
                assert all(9 <= n <= 16 for n in lengths), f'prompts must be 9..16 tokens: {lengths}'
                print(f'prompt tokens: {lengths}', flush=True)
            texts[name] = run(args, concurrent)

    failed = 0
    for name in CONFIGS:
        if name == 'serial':
            continue
        for i, (ref, got) in enumerate(zip(texts['serial'], texts[name])):
            first = next((k for k, (a, b) in enumerate(zip(ref, got)) if a != b),
                         None if len(ref) == len(got) else min(len(ref), len(got)))
            ok = first is None
            failed += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] {name} prompt {i}" +
                  ('' if ok else f' first diff at char {first}: {ref[first:first + 24]!r} vs {got[first:first + 24]!r}'),
                  flush=True)
    print('FAILED' if failed else 'ALL PASS')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
