// SPDX-License-Identifier: Apache-2.0
// Run after npm ci and npm run setup:agent. All network inputs are fixtures.
import assert from 'node:assert/strict';
import { EventEmitter, once } from 'node:events';
import { test } from 'node:test';
import { createLiveServer } from '../server.mjs';
import { readPage, readFeed } from '../web/page-reader.mjs';
import { bindWebAccess, eligibleHost, resolvePublic } from '../wisp.mjs';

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
