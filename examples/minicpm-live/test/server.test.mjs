// SPDX-License-Identifier: Apache-2.0
// No model, npm package, microphone or GPU required.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer, request } from 'node:http';
import { test } from 'node:test';
import { createLiveServer } from '../server.mjs';
import { features, conversation } from '../web/options.mjs';
import { config } from '../web/agent.mjs';

const loopback = '127.0.0.1';
const protocol = 'map.realtime';
const basic = { protocol, audio_input: 'f32le-16000', video_frames: 0, audio_output: null };
const full = { ...basic, audio_output: 'f32le-24000', video_frames: 1, transcription: true,
  fc_duplex: true, tool_execution: 'client', tool_format: 'minicpm4_xml' };

async function listen(t, server) {
  server.listen(0, loopback);
  await once(server, 'listening');
  t.after(() => { server.closeAllConnections(); server.close(); });
  return server.address().port;
}

async function example(t, upstream = createServer(), apiKey) {
  const enginePort = await listen(t, upstream);
  const server = await createLiveServer({ enginePort, apiKey });
  return 'http://' + loopback + ':' + await listen(t, server);
}

function upgrade(site, path, headers = {}) {
  const req = request(site + path, { agent: false, headers: {
    origin: site, connection: 'Upgrade', upgrade: 'websocket',
    'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==',
    'sec-websocket-version': '13', 'sec-websocket-protocol': protocol, ...headers,
  } });
  return new Promise((resolve, reject) => {
    req.on('error', reject);
    req.on('response', res => { res.resume(); resolve({ status: res.statusCode }); });
    req.on('upgrade', (res, socket, head) => {
      resolve({ status: res.statusCode, headers: res.headers, socket, head });
    });
    req.setTimeout(3000, () => req.destroy(Error('Upgrade timed out')));
    req.end();
  });
}

test('loopback UI serves only explicit assets', async t => {
  const site = await example(t);
  const res = await fetch(site);
  assert.equal(res.url, site + '/live/');
  assert.match(res.headers.get('content-security-policy'), /frame-ancestors 'none'/);
  assert.match(await res.text(), /MiniCPM Live/);
  for (const asset of ['app.js', 'options.mjs', 'capture.js']) {
    const script = await fetch(site + '/live/' + asset);
    assert.match(script.headers.get('content-type'), /javascript/);
    await script.text();
  }
  for (const path of ['/v1/realtime', '/server.mjs', '/live/package.json', '/live/.env',
    '/live/agent-worker.mjs', '/live/vendor/unkernel.wasm', '/live/app.js?file=key']) {
    assert.equal((await fetch(site + path)).status, 404, path);
  }
  assert.equal((await fetch(site, { method: 'POST' })).status, 403);
  assert.equal((await fetch(site, { headers: { origin: 'https://other.invalid' } })).status, 403);
});

test('only the worker receives its configured credential', async t => {
  const requests = [];
  const worker = createServer((req, res) => {
    requests.push(req);
    res.end(JSON.stringify({ state: 'ready', busy: true, realtime: full, private: 'do not relay' }));
  });
  const site = await example(t, worker, 'fixture');
  const status = await (await fetch(site + '/live/state', {
    headers: { authorization: 'Bearer browser', cookie: 'ignored=1' },
  })).json();
  assert.deepEqual(status, { state: 'ready', busy: true, realtime: full, example: { agent: false, web: false } });
  assert.equal(requests[0].url, '/v1/realtime/status');
  assert.equal(requests[0].headers.authorization, 'Bearer fixture');
  assert.equal(requests[0].headers.origin, site);
  assert.equal(requests[0].headers.cookie, undefined);
});

test('worker errors are actionable without relaying private response bodies', async t => {
  let code = 404;
  const site = await example(t, createServer((_, res) => {
    res.writeHead(code).end('internal detail');
  }));
  for (const [status, hint] of [[404, /--minicpm-realtime/], [401, /MINICPM_API_KEY/], [200, /Cannot reach/]]) {
    code = status;
    const state = await (await fetch(site + '/live/state')).json();
    assert.equal(state.state, 'error');
    assert.match(state.message, hint);
    assert.doesNotMatch(state.message, /internal detail/);
  }
});

test('realtime tunnel carries the exact browser origin, protocol and initial payload', async t => {
  const worker = createServer();
  const requests = [];
  worker.on('upgrade', (req, socket) => {
    requests.push(req);
    socket.on('error', () => {});
    socket.write('HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n' +
      'Sec-WebSocket-Protocol: map.realtime\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\nhello');
    socket.pipe(socket);
    t.after(() => socket.destroy());
  });
  const site = await example(t, worker, 'fixture');
  for (const suffix of ['', '/omni', '/audio']) {
    const reply = await upgrade(site, '/live/ws' + suffix, { cookie: 'ignored=1' });
    assert.equal(reply.status, 101);
    assert.equal(reply.headers['sec-websocket-protocol'], protocol);
    const req = requests.at(-1);
    assert.equal(req.url, '/v1/realtime' + (suffix ? '?mode=' + suffix.slice(1) : ''));
    assert.equal(req.headers.origin, site);
    assert.equal(req.headers.authorization, 'Bearer fixture');
    assert.equal(req.headers.cookie, undefined);
    const { socket, head } = reply;
    t.after(() => socket.destroy());
    let data = head.toString();
    socket.write('world');
    while (data.length < 10) data += (await once(socket, 'data', { signal: AbortSignal.timeout(2500) }))[0];
    assert.equal(data, 'helloworld');
    socket.destroy();
  }
});

test('rejects foreign origins, unsupported modes, missing protocol and disabled web access', async t => {
  const site = await example(t);
  const key = 'a'.repeat(48);
  for (const path of ['/live/wisp/' + key, '/live/ws/audio/' + key, '/live/ws/unknown', '/live/ws?model=x'])
    assert.equal((await upgrade(site, path)).status, 403);
  for (const headers of [{ origin: 'null' }, { host: 'other.invalid' }, { 'sec-websocket-protocol': 'other' }])
    assert.equal((await upgrade(site, '/live/ws', headers)).status, 403);
  await assert.rejects(createLiveServer({ host: '0.0.0.0' }), /private IPv4/);
  await assert.rejects(createLiveServer({ host: 'localhost' }), /private IPv4/);
  await assert.rejects(createLiveServer({ enginePort: 0 }), /port/);
});

test('negotiate voice, video, ASR and client tools independently', () => {
  const off = features({ realtime: basic });
  assert.deepEqual(off, { voice: false, video: false, captions: false, agent: false, web: false });
  assert.equal(conversation(off, 'auto').generate_audio, false);
  assert.deepEqual(conversation(off, 'auto').xe, { version: 1 });
  const media = features({ realtime: full });
  assert.equal(media.agent, false);
  assert.equal(media.video, true);
  assert.equal(conversation(media, 'de').xe.transcription, 'de');
  assert.equal(conversation(media, 'de').generate_audio, true);
  const enabled = { agent: true, web: true };
  assert.equal(features({ example: enabled, realtime: basic }).web, false);
  assert.equal(features({ example: enabled, realtime: full }).web, true);
  assert.equal(config(false, off, 'off').generate_audio, false);
  const names = web => config(web, media, 'off').tools.map(t => t.function.name);
  assert.deepEqual(names(false), ['show_note', 'read_notes', 'linux_shell']);
  assert.ok(names(true).includes('fetch_url'));
});

test('both session modes omit unsupported ASR and preserve an explicit off for capable workers', () => {
  const example = { agent: true, web: true };
  const withoutASR = { ...full };
  delete withoutASR.transcription;
  for (const realtime of [withoutASR, { ...full, transcription: false }, full]) {
    const options = features({ realtime, example });
    assert.equal(options.agent, true);
    for (const language of ['auto', 'de', 'en', 'off']) {
      const expected = realtime.transcription ? { version: 1, transcription: language } : { version: 1 };
      assert.deepEqual(conversation(options, language).xe, expected);
      for (const web of [false, true]) {
        const payload = config(web, options, language);
        assert.equal(payload.fc_duplex, true);
        assert.equal(payload.generate_audio, true);
        assert.deepEqual(payload.xe, expected);
      }
    }
  }
});
