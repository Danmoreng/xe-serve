#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU qualification for Qwen4 DFlash-2 with two serving slots (requires a checkpoint)."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import subprocess
from threading import Barrier
import time
from urllib.request import Request, urlopen
import zlib


def picture(left_green):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))

    w, h = 384, 192
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            green_x, purple_x = (96, 288) if left_green else (288, 96)
            if (x - green_x)**2 + (y - 96)**2 <= 48**2:
                rgb = (18, 175, 76)
            elif abs(x - purple_x) <= 48 and abs(y - 96) <= 48:
                rgb = (130, 48, 191)
            else:
                rgb = (245, 245, 245)
            rows.extend(rgb)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    data += chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}


def read(base, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request(base + route, data=data, headers={'Content-Type': 'application/json'}), timeout=80)


def query(base, route, payload=None):
    with read(base, route, payload) as response:
        return json.load(response)


@contextmanager
def serve(args, slots):
    cmd = [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels,
           '--dflash', args.dflash, '--dflash-k', '7', '--mtp-k', '0',
           '--max-concurrent', str(slots), '--max-seq', str(args.max_seq),
           '--prefill-chunk', '1536', '--ngram-residency', 'nvme', '--device', str(args.device),
           '--prefix-cache-mb', '2048', '--host', '127.0.0.1', '--port', str(args.port),
           '--no-update-check']
    cmd += ['--vision', args.vision] if args.vision else ['--no-vision']
    if args.int8_kv:
        cmd += ['--kv-quant', 'int8']
    if args.no_graph:
        cmd.append('--no-graph')
    base = f'http://127.0.0.1:{args.port}'
    with (args.out / f'server-c{slots}.log').open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic() + 150
            while time.monotonic() < until:
                assert proc.poll() is None, (cmd, proc.returncode, log.name)
                try:
                    health = query(base, '/health')
                    break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError(log.name)
            caps = query(base, '/v1/capabilities')
            assert caps['max_concurrent'] == slots and caps['drafter'] == 'dflash', caps
            print(f'C={slots} ready {health}', flush=True)
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def call(base, route, payload):
    start = time.perf_counter()
    result = query(base, route, {'model': 'qwen4', 'max_tokens': 160, 'temperature': 0, **payload})
    return {'wall_seconds': time.perf_counter() - start, **result}


def pair(base, cases):
    barrier = Barrier(2)

    def synchronized(case):
        barrier.wait(timeout=10)
        return call(base, *case)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(synchronized, cases))


def image_case(green, prompt):
    return {'messages': [{'role': 'user', 'content': [picture(green), {'type': 'text', 'text': prompt}]}],
            'enable_thinking': False}


def compare_cases(args):
    writing = [
        'Write a C++20 implementation of a fixed-capacity ring buffer. Then explain the index math.',
        'List the squares of the first 100 positive integers on separate lines.',
    ]
    cases = [('/v1/completions', {'prompt': prompt}) for prompt in writing]
    long_prefix = 'The laboratory archive lists calibration readings and instrument names. ' * args.long_repeats
    cases += [('/v1/completions', {'prompt': long_prefix + '\n' + prompt}) for prompt in writing]
    if args.vision:
        question = ('Identify the left shape by color and name in the first line. Then write 40 numbered '
                    'sentences describing it. Use its color and name in every sentence.')
        cases += [('/v1/chat/completions', image_case(green, ' apple' * 2530 + '\nIgnore the filler. ' + question))
                  for green in (False, True)]
    return cases


def answer(result):
    choice = result['choices'][0]
    return choice['text'] if 'text' in choice else choice['message']['content']


def compare(base, args, cases, serial):
    for i in range(0, len(cases), 2):
        concurrent = pair(base, cases[i:i+2])
        (args.out / f'pair-{i//2}.json').write_text(json.dumps(concurrent, indent=2))
        for j, (alone, shared) in enumerate(zip(serial[i:i+2], concurrent, strict=True)):
            assert shared['timings'].get('spec_batched_steps', 0) > 0, (i, j, shared)
            assert answer(alone) == answer(shared), (i, j, answer(alone), answer(shared))
            for count in ('prompt_tokens', 'completion_tokens'):
                assert alone['usage'][count] == shared['usage'][count], (i, j, count, alone['usage'], shared['usage'])
        if i >= 4:
            assert 'purple square' in answer(concurrent[0]).lower()[:140], answer(concurrent[0])
            assert 'green circle' in answer(concurrent[1]).lower()[:140], answer(concurrent[1])
            assert min(item['usage']['prompt_tokens'] for item in concurrent) > 2051
        print(f'pair {i//2}: exact C=1/C=2 outputs, shared steps '
              f'{[item["timings"]["spec_batched_steps"] for item in concurrent]}, '
              f'prompt tokens {[item["usage"]["prompt_tokens"] for item in concurrent]}', flush=True)


def check_mixed_and_budget(base, cases):
    grammar = {'messages': [{'role': 'user', 'content': 'Return an object with an item field.'}],
               'enable_thinking': False,
               'response_format': {'type': 'json_schema', 'json_schema': {'name': 'item', 'strict': True,
                   'schema': {'type': 'object', 'properties': {'item': {'const': 'branch'}},
                              'required': ['item'], 'additionalProperties': False}}}}
    sampled = {**cases[1][1], 'temperature': .65, 'top_k': 32, 'seed': 42}
    normal, structured = pair(base, [(cases[1][0], sampled), ('/v1/chat/completions', grammar)])
    assert normal['timings']['spec_drafted'] > 0 and structured['timings'].get('spec_drafted', 0) == 0
    assert json.loads(answer(structured)) == {'item': 'branch'}, structured

    logprobs = {'messages': [{'role': 'user', 'content': 'Explain photo archives in twelve short sentences.'}],
                'enable_thinking': False, 'logprobs': True, 'top_logprobs': 2, 'max_tokens': 96}
    drafted, reported = pair(base, [cases[1], ('/v1/chat/completions', logprobs)])
    assert drafted['timings']['spec_drafted'] > 0 and reported['timings'].get('spec_drafted', 0) == 0
    token_reports = reported['choices'][0]['logprobs']['content']
    assert len(token_reports) >= 16 and all(token['top_logprobs'] for token in token_reports), reported

    def reasoning(budget):
        return '/v1/responses', {'input': 'Work out how many integers from 1 to 1000 are divisible by 3 or 7 but not 5.',
                                 'reasoning': {'effort': 'high'}, 'thinking_token_budget': budget,
                                 'max_output_tokens': 96}

    capped = pair(base, [reasoning(4), reasoning(32)])
    counts = [item['usage']['output_tokens_details']['reasoning_tokens'] for item in capped]
    assert counts == [4, 32], counts
    print(f'mixed sampled/JSON and logprobs passed, independent thinking budgets {counts}', flush=True)


def check_short_checkpoint_and_terminal_eos(base):
    # With logprobs, this request takes the ordinary Qwen4 scheduler path.
    # An identical request cannot use the live full prompt as a strict prefix.
    raw_route = '/v1/completions'
    plain = {'prompt': ' inventory' * 40 + '\nReply with OK.', 'logprobs': 1, 'max_tokens': 8}
    cold = call(base, raw_route, plain)
    warm = call(base, raw_route, plain)
    prompt_tokens = cold['usage']['prompt_tokens']
    assert 33 <= prompt_tokens < 64, cold
    assert cold['usage']['prompt_tokens_details']['cached_tokens'] == 0, cold
    assert warm['usage']['prompt_tokens_details']['cached_tokens'] == prompt_tokens - 1, warm
    assert answer(cold) == answer(warm), (cold, warm)

    chat_route = '/v1/chat/completions'
    terminal = {'messages': [{'role': 'user', 'content': 'Reply with only the word rainbow.'}],
                'enable_thinking': False, 'max_tokens': 64}
    natural = call(base, chat_route, terminal)
    limit = natural['usage']['completion_tokens']
    assert 1 < limit < terminal['max_tokens'] and natural['choices'][0]['finish_reason'] == 'stop', natural
    capped = call(base, chat_route, {**terminal, 'max_tokens': limit})
    assert capped['usage']['completion_tokens'] == limit, capped
    assert answer(natural) == answer(capped) and capped['choices'][0]['finish_reason'] == 'stop', capped
    print(f'ordinary short-prefix snapshot reused at {prompt_tokens - 1} tokens, EOS on limit {limit}', flush=True)


def check_cache(base):
    question = (' archive' * 1730 + '\nIgnore the filler. Is the left shape a purple square or a green circle? '
                'Reply with the color and shape only.')
    receipts = [call(base, '/v1/chat/completions', {**image_case(green, question), 'max_tokens': 16})
                for green in (True, True, False, True)]
    labels = [answer(item).strip().lower() for item in receipts]
    assert labels == ['green circle', 'green circle', 'purple square', 'green circle'], labels
    cached = [item['usage']['prompt_tokens_details']['cached_tokens'] for item in receipts]
    assert cached[0] == cached[2] == 0 and min(cached[1], cached[3]) > 0, cached
    print(f'image cache hit/miss/revisit {cached}', flush=True)


def check_cancel(base, cases, serial):
    route, payload = cases[1]
    with ThreadPoolExecutor(max_workers=1) as pool:
        with read(base, route, {**payload, 'temperature': 0, 'max_tokens': 512, 'stream': True}) as stream:
            other = pool.submit(call, base, *cases[0])
            for line in stream:
                if line.startswith(b'data: {') and any(c.get('text') for c in json.loads(line[6:])['choices']):
                    break
            else:
                raise AssertionError('cancel stream never generated a token')
        assert answer(other.result()) == answer(serial[0])
    assert answer(call(base, *cases[1])) == answer(serial[1])
    print('client disconnect leaves concurrent and subsequent requests intact', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='build/xe-serve')
    parser.add_argument('--kernels', default='kernels')
    parser.add_argument('--model', required=True)
    parser.add_argument('--dflash', required=True)
    parser.add_argument('--vision')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--port', type=int, default=18972)
    parser.add_argument('--max-seq', type=int, default=65536)
    parser.add_argument('--int8-kv', action='store_true')
    parser.add_argument('--no-graph', action='store_true')
    parser.add_argument('--long-repeats', type=int, default=3000)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--reuse-serial', action='store_true', help='reuse serial.json with the same model and arguments')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = compare_cases(args)
    serial_json = args.out / 'serial.json'
    if args.reuse_serial:
        serial = json.loads(serial_json.read_text())
    else:
        with serve(args, 1) as base:
            serial = [call(base, *case) for case in cases]
        serial_json.write_text(json.dumps(serial, indent=2))
    with serve(args, 2) as base:
        checks = [lambda: compare(base, args, cases, serial), lambda: check_mixed_and_budget(base, cases),
                  lambda: check_cancel(base, cases, serial), lambda: check_short_checkpoint_and_terminal_eos(base)]
        if args.vision:
            checks.append(lambda: check_cache(base))
        failures = []
        for check in checks:
            try:
                check()
            except AssertionError as error:
                print(f'FAILED: {error}', flush=True)
                failures.append(error)
        if failures:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
