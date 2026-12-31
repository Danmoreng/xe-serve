// SPDX-License-Identifier: Apache-2.0
// Run after npm ci and npm run setup:agent. All network inputs are fixtures.
import assert from 'node:assert/strict';
import { EventEmitter, once } from 'node:events';
import { Readable } from 'node:stream';
import { test } from 'node:test';
import { setImmediate as tick } from 'node:timers/promises';
import { WebSocket } from 'ws';
import { createLiveServer } from '../server.mjs';
import { readPage, readFeed } from '../web/page-reader.mjs';
import { bindWebAccess, createDownlink, eligibleHost, resolvePublic } from '../wisp.mjs';

test('local guest assets do not expose the optional web path', async t => {
  const server = await createLiveServer({ agent: true });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => { server.closeAllConnections(); server.close(); });
  const base = 'http://127.0.0.1:' + server.address().port + '/live/';
  const wasm = await fetch(base + 'vendor/unkernel.wasm');
  assert.equal(wasm.headers.get('content-type'), 'application/wasm');
  await wasm.body.cancel();
  const worker = await fetch(base + 'agent-worker.mjs');
  assert.match(worker.headers.get('content-security-policy'), /wasm-unsafe-eval/);
  assert.match(worker.headers.get('permissions-policy'), /camera=\(\)/);
  await worker.text();
  assert.equal((await fetch(base + 'vendor/curl-alpine.tar')).status, 404);
});

test('one web grant per tunnel is released when the tunnel closes', () => {
  const left = new EventEmitter(), right = new EventEmitter(), key = 'b'.repeat(48);
  assert.equal(bindWebAccess(key, 'peer', left), true);
  assert.equal(bindWebAccess(key, 'peer', right), false);
  left.emit('close');
  assert.equal(bindWebAccess(key, 'peer', right), true);
  right.emit('close');
});

test('relay accepts only a fully public DNS answer set', async () => {
  for (const host of ['localhost', 'host.local', '127.0.0.1', 'internal.lan', 'bad/name'])
    assert.equal(eligibleHost(host), false);
  const host = 'www.example.org';
  assert.equal(await resolvePublic(host, async () => ['1.1.1.1', '127.0.0.1']), null);
  assert.equal(await resolvePublic(host, async absolute => {
    assert.equal(absolute, host + '.');
    return ['1.1.1.1'];
  }), '1.1.1.1');
});

// Model a slow browser by holding ws write completions. Node Readables
// exercise actual pause/resume behavior without relying on kernel buffers.
function slowBrowser() {
  const pending = [], delivered = new Map(), sockets = new Set();
  const ws = {
    readyState: WebSocket.OPEN, bufferedAmount: 0,
    send(frame, options, done) {
      assert.equal(options.binary, true);
      this.bufferedAmount += frame.length;
      pending.push({ frame, done });
    },
    terminate() { this.readyState = WebSocket.CLOSED; },
  };
  const { addRemote, send } = createDownlink(ws, sockets);
  function open(id, count) {
    const remote = Readable.from(function* () {
      for (let n = 0; n < count; n++) yield Buffer.alloc(65536, n);
    }());
    delivered.set(id, []);
    addRemote(remote);
    remote.on('data', chunk => send(2, id, chunk));
    remote.on('close', () => sockets.delete(remote));
    return remote;
  }
  function flush(error) {
    const { frame, done } = pending.shift();
    ws.bufferedAmount -= frame.length;
    assert.equal(frame[0], 2);
    assert.equal(frame.length, 65541);
    if (!error) delivered.get(frame.readUInt32LE(1)).push(frame[5]);
    done(error);
  }
  return { ws, pending, delivered, open, flush, send, sockets };
}

test('slow Wisp receiver pauses concurrent and newly opened streams, then drains in order', async () => {
  const { ws, pending, delivered, open, flush } = slowBrowser();
  const first = open(1, 40), second = open(2, 36);
  await tick();
  assert.ok(first.isPaused() && second.isPaused());
  assert.equal(pending.length, 8);
  const late = open(3, 5);
  await tick();
  assert.ok(late.isPaused());
  assert.equal(pending.length, 8);
  while (pending.length > 2) flush();
  assert.ok(first.isPaused() && second.isPaused() && late.isPaused());
  flush();
  assert.ok(!first.isPaused() && !second.isPaused() && !late.isPaused());
  await tick();
  for (let round = 0; pending.length && round < 30; round++) {
    assert.ok(ws.bufferedAmount <= 512 * 1024 + 65541);
    while (pending.length) flush();
    await tick();
  }
  assert.equal(ws.readyState, WebSocket.OPEN);
  assert.equal(ws.bufferedAmount, 0);
  for (const [id, count] of [[1, 40], [2, 36], [3, 5]])
    assert.deepEqual(delivered.get(id), Array.from({ length: count }, (_, n) => n));
});

test('late completions never resume detached streams or a closed Wisp client', async () => {
  const { ws, pending, open, flush, sockets } = slowBrowser();
  const detached = open(1, 16), live = open(2, 16);
  await tick();
  sockets.delete(detached);
  while (pending.length) flush();
  assert.ok(detached.isPaused() && !live.isPaused());
  detached.destroy();
  await tick();
  assert.ok(live.isPaused());
  ws.terminate();
  while (pending.length) flush();
  assert.ok(live.isPaused());
  live.destroy();
});

test('transport errors and the hard queue limit still close a Wisp client', () => {
  const broken = slowBrowser();
  broken.send(2, 1, Buffer.alloc(65536));
  broken.flush(Error('write failed'));
  assert.equal(broken.ws.readyState, WebSocket.CLOSED);
  const stuck = slowBrowser();
  stuck.ws.bufferedAmount = 1024 * 1024;
  stuck.send(4, 1, Buffer.from([2]));
  assert.equal(stuck.ws.readyState, WebSocket.CLOSED);
  assert.equal(stuck.pending.length, 0);
});

test('bounded article extraction handles split UTF-8 and a partial page', () => {
  const page = readPage('https://example.org/article');
  const bytes = new TextEncoder().encode('<title>Report</title><script>hiddenData()</script>' +
    '<article><p>The café has opened a brand new reading room this week.</p></article>');
  for (const value of bytes) page.write(Uint8Array.of(value));
  const result = page.finish({ partial: true, mime: 'text/html' });
  assert.equal(result.partial, true);
  assert.match(result.modelText, /café/);
  assert.doesNotMatch(result.text, /hiddenData/);
});

test('news filters undated, future and stale items', () => {
  const now = Date.UTC(2026, 0, 15, 12);
  const item = day => '<item><title>A new library opens in town</title>' +
    '<link>https://example.org/library</link><pubDate>' + day + '</pubDate></item>';
  const items = readFeed('<rss>' + ['', '2026-01-15', '2026-01-01', '2026-02-01'].map(item).join('') +
    '</rss>', 'Example', 3, now);
  assert.deepEqual(items.map(item => item.day), ['2026-01-15']);
});
