// SPDX-License-Identifier: Apache-2.0
// Same-origin frontend for one local xe-serve Realtime worker.
// No model selection, shell endpoint, general-purpose proxy or session storage.
import { createReadStream, readFileSync, statSync } from 'node:fs';
import { createServer as httpServer, request as httpRequest } from 'node:http';
import { createServer as httpsServer } from 'node:https';
import { isIPv4 } from 'node:net';
import { join } from 'node:path';
import { pipeline } from 'node:stream';
import { parseArgs } from 'node:util';

const root = join(import.meta.dirname, 'web');
const baseFiles = ['index.html', 'style.css', 'icon.svg', 'app.js', 'options.mjs', 'capture.js'];
const linuxFiles = [
  'terminal.mjs', 'agent.mjs', 'agent-worker.mjs', 'page-reader.mjs',
  'vendor/web.mjs', 'vendor/_chunks/core.mjs', 'vendor/unkernel.wasm',
  'vendor/alpine.erofs', 'vendor/htmlparser.mjs', 'vendor/LICENSE',
  'vendor/LICENSE-MIT', 'vendor/THIRD-PARTY.md', 'vendor/PARSER-LICENSES.txt',
];
const networkFiles = ['vendor/curl-alpine.tar', 'vendor/curl-alpine.tar.sha256'];
const contentTypes = {
  html: 'text/html; charset=utf-8', css: 'text/css; charset=utf-8',
  svg: 'image/svg+xml', js: 'text/javascript; charset=utf-8',
  mjs: 'text/javascript; charset=utf-8', wasm: 'application/wasm',
  erofs: 'application/octet-stream', tar: 'application/octet-stream',
};

function checkPort(value) {
  if (!Number.isInteger(value) || value < 1 || value > 65535) throw Error('Expected a port from 1 to 65535.');
  return value;
}

function allowedHost(host, tls) {
  if (host === '127.0.0.1') return;
  if (!tls || !isIPv4(host) || !/^(?:10\.|172\.(?:1[6-9]|2\d|3[01])\.|192\.168\.)/.test(host))
    throw Error('LAN access requires a private IPv4 address, --cert and --key. Default is 127.0.0.1.');
}

function headersFor(origin, worker) {
  const ws = origin.replace(/^http/, 'ws');
  return {
    'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
    'x-frame-options': 'DENY', 'referrer-policy': 'no-referrer',
    'permissions-policy': worker ? 'camera=(), microphone=(), geolocation=()' :
      'camera=(self), microphone=(self), geolocation=()',
    'content-security-policy': [
      "default-src 'self'", "connect-src 'self' " + ws,
      worker ? "script-src 'self' 'wasm-unsafe-eval'" : "script-src 'self'",
      "style-src 'self'", "img-src 'self' blob: data:", "media-src 'self' blob:",
      "worker-src 'self'", "frame-ancestors 'none'", "base-uri 'none'",
      "form-action 'self'", "object-src 'none'",
    ].join('; '),
  };
}

function validPeer(req, origin) {
  const h = req.headers;
  return req.method === 'GET' && h.host === new URL(origin).host &&
    (h.origin === undefined || h.origin === origin) &&
    h['transfer-encoding'] === undefined && (h['content-length'] === undefined || h['content-length'] === '0');
}

async function workerState(enginePort, auth, origin) {
  const failed = message => ({ state: 'error', busy: false, message });
  try {
    const res = await fetch('http://127.0.0.1:' + enginePort + '/v1/realtime/status', {
      headers: { ...auth, origin }, redirect: 'error', signal: AbortSignal.timeout(4500),
    });
    if (!res.ok) {
      await res.body?.cancel();
      if (res.status === 401 || res.status === 403)
        return failed('Check MINICPM_API_KEY and the worker’s --cors-origin.');
      return failed('Start a Realtime-enabled xe-serve build with --minicpm-realtime.');
    }
    const { state, busy, realtime } = await res.json();
    if (realtime?.protocol !== 'map.realtime' || realtime.audio_input !== 'f32le-16000')
      return failed('This worker does not provide MiniCPM map.realtime with 16 kHz input.');
    return { state, busy: !!busy, realtime };
  } catch {
    return failed('Cannot reach xe-serve. Check that the worker is running on port ' + enginePort + '.');
  }
}

export async function createLiveServer({
  host = '127.0.0.1', enginePort = 8000, tls, agent = false, web = false, apiKey = '',
} = {}) {
  allowedHost(host, tls);
  checkPort(enginePort);
  const auth = apiKey ? { authorization: 'Bearer ' + apiKey } : {};
  const example = { agent: agent || web, web };
  const assets = new Map();
  for (const file of [...baseFiles, ...(example.agent ? linuxFiles : []), ...(web ? networkFiles : [])]) {
    const info = statSync(join(root, file), { throwIfNoEntry: false });
    if (!info?.isFile() || !info.size)
      throw Error('Missing ' + file + '. Run npm ci and npm run setup:' + (web ? 'web' : 'agent') + '.');
    assets.set('/live/' + file, file);
  }
  assets.set('/live/', 'index.html');
  const wisp = web ? await import('./wisp.mjs') : null;
  const server = tls ? httpsServer(tls) : httpServer();
  const origin = () => new URL((tls ? 'https://' : 'http://') + host + ':' + server.address().port).origin;
  server.on('request', async (req, res) => {
    const site = origin();
    if (!validPeer(req, site)) return res.writeHead(403).end();
    const file = assets.get(req.url);
    const headers = headersFor(site, file === 'agent-worker.mjs');
    if (req.url === '/' || req.url === '/live')
      return res.writeHead(302, { ...headers, location: '/live/' }).end();
    if (req.url === '/live/state') {
      const state = await workerState(enginePort, auth, site);
      if (!res.destroyed) res.writeHead(200, { ...headers, 'content-type': 'application/json' })
        .end(JSON.stringify({ ...state, example }));
      return;
    }
    if (!file) return res.writeHead(404, headers).end();
    const mime = contentTypes[file.split('.').pop()] || 'text/plain; charset=utf-8';
    res.writeHead(200, { ...headers, 'content-type': mime });
    pipeline(createReadStream(join(root, file)), res, () => {});
  });
  server.on('upgrade', (req, socket, head) => {
    liveUpgrade(req, socket, head, origin(), enginePort, auth, wisp);
  });
  return server;
}

function liveUpgrade(request,socket,head,origin,enginePort,auth,wisp){
  const h=request.headers;
  const guest=/^\/live\/wisp\/([a-f0-9]{48})$/.exec(request.url);
  const agent=/^\/live\/ws\/(omni|audio)(?:\/([a-f0-9]{48}))?$/.exec(request.url);
  if(!validPeer(request,origin) || (!wisp && (guest || agent?.[2])) ||
     h.origin!==origin || h.upgrade?.toLowerCase()!=='websocket' ||
     (!guest && ((!agent && request.url!=='/live/ws') || h['sec-websocket-protocol']!=='map.realtime')) ||
     !h['sec-websocket-key'] || h['sec-websocket-version']!=='13'){
    socket.end('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
    return;
  }
  if(guest){wisp.acceptWebAccess(request,socket,head,guest[1]);return;}
  const tunnel=httpRequest({
    hostname:'127.0.0.1',port:enginePort,path:'/v1/realtime'+(agent?'?mode='+agent[1]:''),method:'GET',agent:false,timeout:6500,
    headers:{
      ...auth, origin, connection:'Upgrade', upgrade:'websocket',
      'sec-websocket-protocol':'map.realtime',
      'sec-websocket-key':h['sec-websocket-key'],
      'sec-websocket-version':'13',
    },
  });
  const abort=()=>tunnel.destroy();
  socket.once('error',abort);
  socket.once('close',abort);
  tunnel.once('timeout',abort);
  tunnel.once('error',()=>socket.destroy());
  tunnel.once('response',res=>{res.resume();socket.destroy();});
  tunnel.once('upgrade',(res,target,upstreamHead)=>{
    const accept=res.headers['sec-websocket-accept'];
    if(res.statusCode!==101 || !accept || res.headers['sec-websocket-protocol']!=='map.realtime' || socket.destroyed){
      target.destroy();socket.destroy();return;
    }
    if(agent?.[2] && !wisp.bindWebAccess(agent[2],socket.remoteAddress,target)){
      target.destroy();socket.destroy();return;
    }
    socket.write('HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n'+
                 'Sec-WebSocket-Protocol: map.realtime\r\nSec-WebSocket-Accept: '+accept+'\r\n\r\n');
    socket.off('close',abort);
    socket.off('error',abort);
    socket.once('error',()=>target.destroy());
    target.once('error',()=>socket.destroy());
    target.once('close',()=>socket.destroy());
    socket.once('close',()=>target.destroy());
    socket.setTimeout(0);
    target.setTimeout(0);
    if(head.length)target.write(head);
    if(upstreamHead.length)socket.write(upstreamHead);
    socket.pipe(target).pipe(socket);
  });
  tunnel.end();
}

if (import.meta.main) {
  const { values } = parseArgs({ options: {
    port: { type: 'string', default: '8080' }, 'engine-port': { type: 'string', default: '8000' },
    host: { type: 'string', default: '127.0.0.1' }, cert: { type: 'string' }, key: { type: 'string' },
    agent: { type: 'boolean' }, 'allow-web': { type: 'boolean' }, help: { type: 'boolean' },
  } });
  if (values.help) {
    console.log('node server.mjs [--port 8080] [--engine-port 8000] [--agent | --allow-web]\n' +
      '                [--host PRIVATE_IPV4 --cert FILE --key FILE]\n' +
      'Set MINICPM_API_KEY for an authenticated local worker. See README.md for optional setup.');
    process.exit(0);
  }
  const { host, cert, key, agent } = values;
  if (!!cert !== !!key) throw Error('Provide --cert and --key together.');
  const tls = cert ? { cert: readFileSync(cert), key: readFileSync(key) } : undefined;
  const port = checkPort(Number(values.port));
  const enginePort = Number(values['engine-port']);
  if (host === '127.0.0.1' && port === enginePort) throw Error('Use separate UI and worker ports.');
  const server = await createLiveServer({
    host, enginePort, tls, agent, web: values['allow-web'], apiKey: process.env.MINICPM_API_KEY,
  });
  server.listen(port, host, () => {
    const site = new URL((tls ? 'https://' : 'http://') + host + ':' + port).origin;
    console.log('MiniCPM Live  ' + site + '/live/');
    console.log('Use --cors-origin ' + site + ' on the xe-serve worker.');
    if (host !== '127.0.0.1') console.warn('No browser login. Only use on a trusted network.');
    if (values['allow-web']) console.warn('Web tools available. Each call needs explicit opt-in.');
  });
}
