// SPDX-License-Identifier: Apache-2.0
// Restricted Wisp v1 endpoint for Unkernel. One live conversation can hold
// one multiplexed connection. No raw proxy listener, UDP, LAN, IP literals,
// user-supplied resolver, ambient HTTP credentials or remote web service.
import { WebSocketServer, WebSocket } from 'ws';
import { Resolver } from 'node:dns/promises';
import { connect, isIPv4 } from 'node:net';
import { networkInterfaces } from 'node:os';
import ipaddr from 'ipaddr.js';

const maxFrame = 64 * 1024;
const server = new WebSocketServer({
  noServer: true, clientTracking: false, perMessageDeflate: false, maxPayload: maxFrame + 5,
});
const grants = new Map();
const resolver = new Resolver({ timeout: 1700, tries: 2 });
const blocked = /(?:^|\.)(?:localhost|local|localdomain|lan|home|internal|corp|intranet|invalid|test|onion|arpa|fritz\.box)$/;
const maxOutgoing = 256 * 1024, maxIncoming = 3 * 1024 * 1024, windowSize = 12;
const pauseAt = 512 * 1024, resumeAt = 128 * 1024, hardLimit = 1024 * 1024;

export function eligibleHost(host) {
  return typeof host === 'string' && host.length <= 253 && !blocked.test(host) &&
    /^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$/.test(host);
}

export function eligibleAddress(address) {
  return isIPv4(address) && ipaddr.parse(address).range() === 'unicast' &&
    !Object.values(networkInterfaces()).flat().some(item => item.address === address);
}

export async function resolvePublic(host, lookup = name => resolver.resolve4(name)) {
  if (!eligibleHost(host)) return null;
  // Always make an absolute DNS request. Pin one checked IPv4 address for
  // connect(), rejecting the entire set on any local or reserved answer.
  const answers = await lookup(host + '.');
  return answers.length && answers.every(eligibleAddress) ? answers[0] : null;
}

// Grant lifetime follows the *actual* model tunnel, even after an abrupt
// browser disconnect. A capability is exclusive to its LAN peer.
export function bindWebAccess(key, peer, tunnel) {
  if (!/^[a-f0-9]{48}$/.test(key) || grants.has(key) || tunnel.destroyed || grants.size >= 2) return false;
  const grant = { peer, tunnel, client: null, opened: [], sockets: new Set(), received: 0, sent: 0 };
  grants.set(key, grant);
  tunnel.once('close', () => {
    grants.delete(key);
    grant.client?.terminate();
    for (const socket of grant.sockets) socket.destroy();
  });
  return true;
}

// All remote downloads share one WebSocket. Stop reading from TCP well
// before the hard limit, leaving room for the current read and Wisp control
// frames. The ws write callbacks wake the streams without a polling timer.
export function createDownlink(ws, sockets) {
  let paused = false;
  function addRemote(remote) {
    sockets.add(remote);
    if (paused) remote.pause();
  }
  function written(error) {
    if (ws.readyState !== WebSocket.OPEN) return;
    if (error) return ws.terminate();
    if (!paused || ws.bufferedAmount > resumeAt) return;
    paused = false;
    for (const remote of sockets) {
      if (!remote.destroyed) remote.resume();
    }
  }
  function send(type, id, data) {
    if (ws.readyState !== WebSocket.OPEN) return;
    if (ws.bufferedAmount + data.length + 5 > hardLimit) return ws.terminate();
    const p = Buffer.allocUnsafe(data.length + 5);
    p[0] = type;
    p.writeUInt32LE(id, 1);
    data.copy(p, 5);
    ws.send(p, { binary: true }, written);
    if (!paused && ws.bufferedAmount >= pauseAt) {
      paused = true;
      for (const remote of sockets) {
        if (!remote.destroyed) remote.pause();
      }
    }
  }
  return { addRemote, send };
}

export function acceptWebAccess(request, socket, head, key) {
  const grant = grants.get(key);
  if (!grant || grant.client || grant.peer !== socket.remoteAddress || grant.tunnel.destroyed ||
      request.headers['sec-websocket-protocol'] !== undefined) {
    socket.end('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
    return;
  }
  server.handleUpgrade(request, socket, head, ws => {
    if (grant.client || grant.tunnel.destroyed) return ws.terminate();
    grant.client = ws;
    const active = new Map();
    const { addRemote, send } = createDownlink(ws, grant.sockets);
    function credit(id, count) {
      const buf = Buffer.alloc(4);
      buf.writeUInt32LE(count);
      send(3, id, buf);
    }
    function finish(id, code, item = active.get(id)) {
      if (item && active.get(id) !== item) return;
      if (item) {
        active.delete(id);
        clearTimeout(item.timer);
        item.socket?.destroy();
        grant.sockets.delete(item.socket);
      }
      if (code) send(4, id, Buffer.from([code]));
    }
    async function open(id, payload) {
      if (active.has(id)) return ws.terminate();
      if (payload.length < 4 || payload.length > 256 || payload[0] !== 1 || payload.readUInt16LE(1) !== 443)
        return finish(id, 72);
      const host = payload.subarray(3).toString('latin1').toLowerCase();
      if (!eligibleHost(host)) return finish(id, 72);
      const now = performance.now();
      grant.opened = grant.opened.filter(t => t > now - 60_000);
      if (grant.opened.length >= 30 || active.size >= 4) return finish(id, 73);
      grant.opened.push(now);
      const item = { queue: [], queued: 0, received: 0, sent: 0, connected: false, socket: null };
      item.timer = setTimeout(() => finish(id, 71, item), 15_000);
      active.set(id, item);
      try {
        const address = await resolvePublic(host);
        if (active.get(id) !== item || grant.tunnel.destroyed) return;
        if (!address) return finish(id, 72, item);
        const remote = connect({ host: address, family: 4, port: 443, timeout: 7500, highWaterMark: maxFrame });
        item.socket = remote;
        addRemote(remote);
        remote.on('timeout', () => finish(id, 71, item));
        remote.on('error', () => finish(id, 66, item));
        remote.on('close', () => finish(id, 2, item));
        remote.on('connect', () => {
          if (remote.remoteAddress !== address) return finish(id, 72, item);
          item.connected = true;
          for (const buf of item.queue.splice(0)) write(id, item, buf);
        });
        remote.on('data', data => {
          if (active.get(id) !== item) return;
          item.received += data.length;
          grant.received += data.length;
          if (item.received > maxIncoming || grant.received > 40 * 1024 * 1024)
            return finish(id, 73, item);
          for (let i = 0; i < data.length; i += maxFrame) send(2, id, data.subarray(i, i + maxFrame));
        });
      } catch {
        finish(id, 66, item);
      }
    }
    function write(id, item, data) {
      item.socket.write(data, error => {
        if (active.get(id) !== item) return;
        if (error) return finish(id, 66, item);
        if (--item.queued === 0) credit(id, windowSize);
      });
    }
    ws.on('error', () => ws.terminate());
    ws.on('close', () => {
      if (grant.client === ws) grant.client = null;
      for (const id of active.keys()) finish(id, 0);
    });
    let count = 0, since = performance.now();
    ws.on('message', (p, binary) => {
      if (performance.now() - since > 1000) { count = 0; since = performance.now(); }
      if (!binary || p.length < 5 || ++count > 300) return ws.terminate();
      const type = p[0], id = p.readUInt32LE(1), data = p.subarray(5);
      if (!id) return ws.terminate();
      if (type === 1) { void open(id, data); return; }
      const item = active.get(id);
      if (!item) return;
      if (type === 4) return finish(id, 0);
      if (type !== 2 || !data.length) return finish(id, 65);
      // The first outbound record must start a TLS handshake. All TLS
      // negotiation and certificate verification stay inside the guest.
      if (!item.sent && (data.length < 6 || data[0] !== 22 || data[1] !== 3 || data[5] !== 1))
        return finish(id, 72);
      item.sent += data.length;
      grant.sent += data.length;
      if (++item.queued > windowSize || item.sent > maxOutgoing || grant.sent > 3 * 1024 * 1024)
        return finish(id, 73);
      if (item.connected) write(id, item, data);
      else item.queue.push(data);
    });
    credit(0, windowSize);
  });
}
