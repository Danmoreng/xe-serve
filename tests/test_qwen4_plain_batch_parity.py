#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU regression: batched greedy decode must match serial greedy token for token.

Serves each prompt alone (C=1, `--no-mtp`, no drafter), then sends all of them at once to a C=N server and
compares every stream with its serial one. Two modes:

* default: the same short prompt N times (N = 2..32, `--no-mtp`). Identical rows make any difference a function of
  a row's position in the batch. N = 9..32 must step at least once with more than 8 rows (past the small-M
  kernels); N = 2..8 is the small-M control.
* `--long-tokens T`: N distinct prompts of about T tokens each (built from this repository's files), so decode runs
  at sparse-attention depth (>= 2051 positions). With `--dflash <drafter> --dflash-k 7 --slots 2` and
  `--prefix-cache` this is the shape of GitHub issue #83 (two different long requests in flight at once).

One server at a time; stop other servers on the chosen device first.

Examples:
  python3 tests/test_qwen4_plain_batch_parity.py --binary build/xe-serve --kernels kernels \
      --model <Qwen4-XeBit-dir> --slots 9 --out /tmp/plain-parity
  python3 tests/test_qwen4_plain_batch_parity.py --binary build/xe-serve --kernels kernels \
      --model <Qwen4-XeBit-dir> --slots 2 --long-tokens 8192 --dflash <drafter-dir> --dflash-k 7 \
      --prefix-cache --out /tmp/issue83-parity
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

PROMPT = ('Write a Python function that parses a CSV file and returns the rows as a list of dictionaries. '
          'Include type hints and a docstring, then explain the edge cases.')
REPO = Path(__file__).resolve().parent.parent


def long_prompts(n, tokens):
    """n distinct prompts of about `tokens` tokens: repository text read from a different starting file each."""
    files = sorted(p for p in [*REPO.glob('docs/*.md'), *REPO.glob('src/*.hpp')] if p.stat().st_size > 2000)
    assert len(files) >= n, 'not enough repository files to build distinct long prompts'
    prompts = []
    for i in range(n):
        text, k = '', i
        while len(text) < 4 * tokens:
            text += f'\n\n=== {files[k % len(files)].relative_to(REPO)} ===\n' + files[k % len(files)].read_text(errors='replace')
            k += n
        prompts.append('Summarize the following files, then list three concrete risks you see in them.\n' +
                       text[:4 * tokens])
    return prompts


@contextmanager
def serve(args, slots, log_path, dflash=False):
    cmd = [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels, '--device', str(args.device),
           '--max-concurrent', str(slots), '--max-seq', str(args.max_seq), '--kv-quant', 'int8',
           '--no-vision', '--no-mtp', '--no-update-check', '--host', '127.0.0.1', '--port', str(args.port)]
    if not args.prefix_cache:
        cmd.append('--no-prefix-cache')
    if dflash:
        cmd += ['--dflash', args.dflash, '--dflash-k', str(args.dflash_k)]
    env = {**os.environ, 'XE_Q4_BATCH_STATS': '1'}
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            until = time.monotonic() + 300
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
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def stream(args, prompt, barrier=None):
    body = json.dumps({'model': 'qwen4', 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
                       'top_p': 1, 'top_k': 1, 'seed': 42, 'max_tokens': args.max_tokens, 'stream': True,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    request = Request(f'http://127.0.0.1:{args.port}/v1/chat/completions', body, {'Content-Type': 'application/json'})
    if barrier:
        barrier.wait(timeout=60)
    pieces = []
    with urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            for choice in json.loads(line[6:]).get('choices', []):
                delta = choice.get('delta', {})
                piece = (delta.get('content') or '') + (delta.get('reasoning_content') or '')
                if piece:
                    pieces.append(piece)
    assert pieces, 'empty stream'
    return pieces


def concurrent(args, prompts):
    n = len(prompts)
    barrier, out = threading.Barrier(n), {}

    def work(i):
        out[i] = stream(args, prompts[i], barrier)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(out) == n, f'{n - len(out)} streams failed'
    return [out[i] for i in range(n)]


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--binary', default='build/xe-serve')
    parser.add_argument('--kernels', default='kernels')
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--port', type=int, default=18974)
    parser.add_argument('--slots', type=int, default=9, help='concurrent requests (2..32)')
    parser.add_argument('--max-tokens', type=int, default=400)
    parser.add_argument('--max-seq', type=int, default=0, help='default 8192, or 2 x --long-tokens + 4096')
    parser.add_argument('--long-tokens', type=int, default=0, help='distinct prompts of about this many tokens')
    parser.add_argument('--dflash', help='DFlash-2 drafter dir for the batched server (serial stays target-only)')
    parser.add_argument('--dflash-k', type=int, default=7)
    parser.add_argument('--prefix-cache', action='store_true', help='keep the prefix cache on (default off)')
    parser.add_argument('--serial', type=Path, help='reuse a serial.json from an earlier run of the same binary')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not 2 <= args.slots <= 32:
        parser.error('--slots must be in 2..32')
    if args.long_tokens and args.long_tokens < 2560:
        parser.error('--long-tokens must be >= 2560 so decode runs past the 2051-position sparse boundary')
    if not args.max_seq:
        args.max_seq = 2 * args.long_tokens + 4096 if args.long_tokens else 8192
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = long_prompts(args.slots, args.long_tokens) if args.long_tokens else [PROMPT] * args.slots
    unique = list(dict.fromkeys(prompts))

    if args.serial:
        serial_by_prompt = dict(zip(unique, json.loads(args.serial.read_text())))
    else:
        with serve(args, 1, args.out / 'serial.log'):
            serial_by_prompt = {p: stream(args, p) for p in unique}
        (args.out / 'serial.json').write_text(json.dumps([serial_by_prompt[p] for p in unique]))
    with serve(args, args.slots, args.out / 'batched.log', dflash=bool(args.dflash)):
        batched = concurrent(args, prompts)
    (args.out / 'batched.json').write_text(json.dumps(batched))

    rows = [int(m) for m in re.findall(r'multi_slot_step M=(\d+)', (args.out / 'batched.log').read_text())]
    assert rows and max(rows) >= 2, 'no multi-slot step ran'
    assert args.slots <= 8 or max(rows) > 8, f'no step ran more than 8 rows: {sorted(set(rows))}'
    serial = [serial_by_prompt[p] for p in prompts]
    diffs = [(i, first_divergence(s, b)) for i, (s, b) in enumerate(zip(serial, batched))]
    bad = [(i, d) for i, d in diffs if d is not None]
    mode = f'DFlash K={args.dflash_k}' if args.dflash else 'plain'
    print(f'C={args.slots} {mode} long={args.long_tokens} prefix_cache={args.prefix_cache}: max rows per step '
          f'{max(rows)}, ndiff {len(bad)}/{len(batched)}, serial pieces {[len(s) for s in serial[:4]]}')
    for i, d in bad:
        print(f'  stream {i}: first divergent piece {d}: {serial[i][d:d + 3]!r} vs {batched[i][d:d + 3]!r}')
    assert not bad, f'{len(bad)} of {len(batched)} batched streams differ from serial greedy'


if __name__ == '__main__':
    main()
