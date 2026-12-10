#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU regression: greedy output of a short Gemma-4 prompt must not depend on the server flags.

Qwen4 picked the prefill or decode kernels for a prompt chunk by comparing its length with a decode batch that grew
with --max-concurrent and the draft depth, so a 9..16-token prompt changed output with the server flags (see
tests/test_qwen4_prompt_chunk_parity.py). Gemma-4 compares the same way (`M > max_decode_batch_`) but its decode batch
is the constant 8: nothing sizes it from a flag. This test pins that: a prompt of 9..16 tokens, one request at a time,
must produce the same greedy text on

  serial    no drafter (the reference)
  dflash7   `--dflash <drafter> --dflash-k 7` (8-row exact verify batches)
  dflash4   `--dflash <drafter> --dflash-k 4`
  nograph   `--no-graph` (eager step instead of recorded command lists)

and `--max-concurrent 4` must be rejected at start-up (Gemma-4 serves one request at a time; an accepted flag that
changed the decode batch would reopen the Qwen4 bug).
Requires a dense Gemma-4 XeBit4 checkpoint and its DFlash drafter. Stop other servers on the chosen device first.
"""
import argparse
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = [
    'Explain in four sentences why the sky looks blue.',
    'List the planets of the solar system with one fact each.',
    'Write a C function that reverses a string in place.',
    'Name three uses of a hash map in compilers.',
    'Why is the ocean salty? Answer briefly.',
    'Write a haiku about a quiet winter night.',
]
CONFIGS = {
    'serial': [],
    'dflash7': ['--dflash', '{drafter}', '--dflash-k', '7'],
    'dflash4': ['--dflash', '{drafter}', '--dflash-k', '4'],
    'nograph': ['--no-graph'],
}


def post(port, path, body):
    req = Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def command(args, flags):
    flags = [f.format(drafter=args.drafter) for f in flags]
    return [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels, '--device', str(args.device),
            '--max-seq', '4096', '--no-prefix-cache', '--no-vision', '--no-update-check',
            '--host', '127.0.0.1', '--port', str(args.port)] + flags


@contextmanager
def serve(args, flags, log_path):
    cmd = command(args, flags)
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ)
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
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def complete(port, prompt, max_tokens):
    j = post(port, '/v1/completions', {'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0})
    return j['choices'][0]['text']


def check_max_concurrent_rejected(args, log_dir):
    cmd = command(args, ['--max-concurrent', '4'])
    log = log_dir / 'xe_g4_prompt_chunk_maxc4.log'
    with log.open('w') as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=120).returncode
    text = log.read_text()
    ok = rc != 0 and '--max-concurrent > 1 is currently supported on qwen4_moe only' in text
    print(f"[{'PASS' if ok else 'FAIL'}] --max-concurrent 4 is rejected for Gemma-4 (rc={rc})", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--binary', default='build/xe-serve')
    ap.add_argument('--kernels', default='kernels')
    ap.add_argument('--model', required=True, help='dense Gemma-4 XeBit4 checkpoint directory')
    ap.add_argument('--drafter', required=True, help='Gemma-4 DFlash drafter directory')
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--port', type=int, default=18982)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--log-dir', type=Path, default=Path('/tmp'))
    args = ap.parse_args()

    texts = {}
    for name, flags in CONFIGS.items():
        with serve(args, flags, args.log_dir / f'xe_g4_prompt_chunk_{name}.log'):
            if name == 'serial':
                lengths = [post(args.port, '/tokenize', {'prompt': p})['count'] for p in PROMPTS]
                assert all(9 <= n <= 16 for n in lengths), f'prompts must be 9..16 tokens: {lengths}'
                print(f'prompt tokens: {lengths}', flush=True)
            texts[name] = [complete(args.port, p, args.max_tokens) for p in PROMPTS]

    assert all(len(t) >= 20 for t in texts['serial']), f'serial reference is empty or too short: {texts["serial"]}'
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
    failed += not check_max_concurrent_rejected(args, args.log_dir)
    print('FAILED' if failed else 'ALL PASS')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
