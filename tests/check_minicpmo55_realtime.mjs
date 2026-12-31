// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Node 22+ smoke test against an isolated server, with optional camera and
// speech fixtures. No microphone or camera permissions, no remote fallback.
import assert from 'node:assert/strict';
import { request } from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';

const [endpoint, question, frame, output] = process.argv.slice(2);
if (!endpoint) throw Error('Expected ws://127.0.0.1:PORT/v1/realtime [question.s16le frame.jpg answer.f32]');
const url = new URL(endpoint);
assert.ok(['127.0.0.1','localhost'].includes(url.hostname), 'isolated loopback server required');
const origin = 'http://' + url.host;
const limit = setTimeout(() => { console.error('timeout'); process.exit(1); },120000);
const get = async (path) => {
  const r = await fetch(origin+path);
  assert.equal(r.status,200);
  return r.json();
};
const routed=(await get('/health')).mode==='router';
const statusUrl='/v1/realtime/status'+(routed && url.searchParams.has('model') ?
  '?model='+encodeURIComponent(url.searchParams.get('model')):'');
const status = async (wanted) => {
  for (let n=0;n<100;n++) {
    if ((await get(statusUrl)).busy === wanted) return;
    await delay(50);
  }
  throw Error('Unexpected lease state');
};

class Channel {
  constructor() {
    this.events = [];
    this.ws = new WebSocket(url,'map.realtime');
    this.ws.onmessage = ({data}) => this.events.push(JSON.parse(data));
    this.closed = new Promise((ok) => {this.ws.onclose = ok;});
  }
  send(event) {this.ws.send(JSON.stringify(event));}
  async take(type) {
    for(let i=0;i<3000 && !this.events.length && this.ws.readyState !== 3;i++) await delay(5);
    const e=this.events.shift();
    assert.ok(e,'expected '+type);
    if(type) assert.equal(e.type,type,JSON.stringify(e).slice(0,200));
    return e;
  }
  async queued() {
    await this.take('session.queue_done');
    assert.equal(this.ws.protocol,'map.realtime');
  }
  async start(audio,transcription='off') {
    await this.queued();
    this.send({type:'session.init',payload:{fc_duplex:false,generate_audio:audio,xe:{version:1,seed:123456,transcription}}});
    const init=await this.take('session.created');
    assert.equal(init.session_config.generate_audio,audio);
    assert.ok(init.session_config.xe.interrupt);
    assert.equal(init.session_config.xe.transcription,transcription);
  }
  append(id,data) {this.send({type:'input.append',input:{input_id:id,...data}});}
  async end() {
    this.send({type:'session.close'});
    await this.take('session.closed');
    assert.equal((await this.closed).code,1000);
  }
}

await status(false);
const {model,realtime}=await get(statusUrl);
function rejectUpgrade(path,headers,expected) {
  return new Promise((ok,fail)=>{
    const req=request(origin+path,{headers:{
      Connection:'Upgrade', Upgrade:'websocket', 'Sec-WebSocket-Protocol':'map.realtime',
      'Sec-WebSocket-Version':'13', 'Sec-WebSocket-Key':'dGhlIHNhbXBsZSBub25jZQ==', ...headers
    }},(res)=>{
      res.resume();
      assert.equal(res.statusCode,expected);
      ok();
    });
    req.on('upgrade',(_r,s)=>{s.destroy();fail(Error('unexpected upgrade'));});
    req.on('error',fail);
    req.end();
  });
}
await rejectUpgrade(url.pathname,{Origin:'https://not-allowed.invalid'},403);
await rejectUpgrade(url.pathname+'?model=invalid-model',{},routed?404:400);
await rejectUpgrade(url.pathname,{'Sec-WebSocket-Protocol':'invalid'},400);
const postChat=(stream)=>fetch(origin+'/v1/chat/completions',{
  method:'POST', headers:{'Content-Type':'application/json'},
  body:JSON.stringify({model,stream,max_tokens:8,temperature:0,messages:[{role:'user',content:'Say hi.'}]}),
  signal:AbortSignal.timeout(5000)
});
const first=new Channel();
await first.start(false);
await status(true);
for(const stream of [false,true]) assert.equal((await postChat(stream)).status,503);
assert.equal((await get('/health')).status,'ok');
const second=new Channel();
await second.queued();
assert.equal((await second.take('error')).error.code,'worker_busy');
assert.equal((await second.closed).code,1013);
first.append('a',{text_list:['Describe ','a planet.']});
first.append('b',{audio_base64:Buffer.alloc(64000).toString('base64')});
first.send({type:'xe.interrupt',epoch:1,turn_id:0,played_samples:0});
let receipts=[];
for(;;) {
  const event=await first.take();
  assert.ok(event.kind!=='audio' && event.type!=='error');
  if(event.type==='xe.unit.committed') receipts.push(event.input_id);
  if(event.type==='xe.interrupted') {
    assert.equal(event.epoch,2);
    assert.equal(event.last_committed_input_id,'b');
    break;
  }
}
assert.deepEqual(receipts,['a','b']);
first.send({type:'xe.interrupt',epoch:1,turn_id:0,played_samples:0});
assert.equal((await first.take('xe.interrupted')).recovery,'already_retired');
first.send({type:'xe.reset',epoch:2,turn_id:0,played_samples:0});
assert.equal((await first.take('xe.interrupted')).recovery,'fresh_context');
await first.end();
await status(false);

for(const [event,code] of [
  [{type:'session.init',payload:{fc_duplex:true,max_spoken_tokens:1}},'invalid_request'],
  [{type:'session.init',payload:{ref_audio_path:'never-open'}},'unsupported_option'],
  [{type:'session.init',payload:{xe:{version:1,transcription:'bad'}}},'invalid_request'],
  [{type:'input.append',input:{input_id:'bad',audio_base64:'AAAA'}},'invalid_media'],
  [{type:'session.close',tail:{input_id:'no-mic',audio_base64:Buffer.alloc(64000).toString('base64')}},'invalid_request'],
  ...(!realtime.transcription ? [[{type:'session.init',payload:{xe:{version:1,transcription:'auto'}}},'invalid_request']] : [])
]) {
  const c=new Channel();
  if (event.type==='session.init') await c.queued();
  else await c.start(false);
  c.send(event);
  assert.equal((await c.take('error')).error.code,code);
  assert.equal((await c.closed).code,1008);
  await status(false);
}
console.log('PASS admission, in-flight input continuity, caption-only, duplicate interrupt, reset, close, invalid media and options');

if(question && frame) {
  const mic=readFileSync(question);
  const jpeg=readFileSync(frame).toString('base64');
  const c=new Channel();
  await c.start(true,realtime.transcription?'auto':'off');
  let caption='',done=false;
  const heard=new Map();
  const pcm=[];
  for(let n=0;n<32 && !done;n++) {
    const samples=new Float32Array(16000);
    for(let j=0;j<16000 && n*32000+2*j+1<mic.length;j++)
      samples[j]=mic.readInt16LE(n*32000+2*j)/32768;
    c.append(String(n),{audio_base64:Buffer.from(samples.buffer).toString('base64'),video_frames:[jpeg]});
    for(;;) {
      const e=await c.take();
      if(e.type==='xe.transcript') {
        assert.ok(realtime.transcription && Number(e.input_id)<=n);
        const previous=heard.get(e.id);
        assert.ok(!previous?.final);
        if(previous) assert.equal(previous.input_id,e.input_id);
        heard.set(e.id,e);
        continue;
      }
      assert.equal(e.input_id,String(n));
      if(e.type==='xe.unit.committed') {
        assert.equal(e.audio_rows,10);
        assert.ok(e.image_rows>0);
        console.log('unit',n,'ms',e.ms,'kv',e.kv,'speak',e.speak);
        break;
      }
      if(e.type==='response.done') done=true;
      if(e.kind==='text') caption+=e.text;
      if(e.kind==='audio') {
        assert.equal(e.sample_rate,24000);
        const block=Buffer.from(e.audio,'base64');
        assert.equal(block.length%4,0);
        for(let i=0;i<block.length;i+=4) assert.ok(Math.abs(block.readFloatLE(i))<=1);
        pcm.push(block);
      }
    }
  }
  assert.ok(done && caption && pcm.length);
  if(realtime.transcription) {
    const final=[...heard.values()].filter(e=>e.final && e.text);
    assert.ok(final.length);
    console.log('PASS microphone captions',final.map(e=>e.text));
  }
  const waveform=Buffer.concat(pcm);
  if(output) writeFileSync(output,waveform,{flag:'wx'});
  console.log('PASS',waveform.length/4,'samples',caption);
  await c.end();
  await status(false);
}
if(realtime.transcription && question) {
  // Closing with a padded microphone tail must never invoke the Talker.
  const mic=readFileSync(question);
  const c=new Channel();
  await c.start(Boolean(realtime.audio_output),'auto');
  let final='';
  for(let n=0;n<3;n++) {
    const samples=new Float32Array(16000);
    for(let j=0;j<16000 && n*32000+2*j+1<mic.length;j++)
      samples[j]=mic.readInt16LE(n*32000+2*j)/32768;
    const audio_base64=Buffer.from(samples.buffer).toString('base64');
    if(n===2) c.send({type:'session.close',tail:{input_id:String(n),audio_base64}});
    else c.append(String(n),{audio_base64});
    for(;;) {
      const e=await c.take();
      if(e.type==='xe.transcript' && e.final) final=e.text;
      if(e.type===(n<2?'xe.unit.committed':'session.closed')) break;
      if(n===2) {
        assert.equal(e.type,'xe.transcript');
        assert.ok(e.final || !e.text,'do not decode a redundant draft on close');
      }
    }
  }
  assert.ok(final);
  assert.equal((await c.closed).code,1000);
  await status(false);
  console.log('PASS final microphone-only tail',final);

  // The speech fixture must begin with two seconds of uninterrupted speech.
  // Interruption retires assistant output only. A reset abandons the current
  // microphone draft but may never reuse a transcript identity.
  if(process.env.TEST_CONTINUOUS_MIC==='1') {
    assert.ok(mic.length>=64000,'continuous microphone fixture needs two full seconds of s16 audio');
    const d=new Channel();
    await d.start(false,'auto');
    const capture=async (id,n)=>{
      const samples=new Float32Array(16000);
      for(let j=0;j<16000;j++) samples[j]=mic.readInt16LE(n*32000+2*j)/32768;
      d.append(id,{audio_base64:Buffer.from(samples.buffer).toString('base64')});
      const updates=[];
      for(;;) {
        const e=await d.take();
        if(e.type==='xe.transcript') updates.push(e);
        if(e.type==='xe.unit.committed') return updates;
      }
    };
    const [opened]=await capture('before',0);
    assert.ok(opened && !opened.final);
    d.send({type:'xe.interrupt',epoch:1,turn_id:0,played_samples:0});
    assert.equal((await d.take('xe.interrupted')).epoch,2);
    const continued=await capture('continued',1);
    assert.ok(continued.length && continued.every(e=>e.id===opened.id && !e.final));
    d.send({type:'xe.reset',epoch:2,turn_id:0,played_samples:0});
    assert.equal((await d.take('xe.interrupted')).recovery,'fresh_context');
    const [fresh]=await capture('after',0);
    assert.ok(fresh && fresh.id>opened.id && fresh.input_id==='after');
    d.send({type:'session.close'});
    const terminal=await d.take('xe.transcript');
    assert.ok(terminal.final && terminal.id===fresh.id);
    await d.take('session.closed');
    assert.equal((await d.closed).code,1000);
    await status(false);
    console.log('PASS interrupt preserves microphone drafts and reset retires identity');
  }
}
const lost=new Channel();
await lost.start(false);
lost.append('disconnected',{text:'Hello'});
lost.ws.close();
await lost.closed;
await status(false);
for(const stream of [false,true]) {
  const ordinary=await postChat(stream);
  assert.equal(ordinary.status,200);
  if(stream) assert.match(await ordinary.text(), /data: \[DONE\]/);
  else assert.ok((await ordinary.json()).choices.length);
}
await status(false);
console.log('PASS upgrade validation, health, disconnect, ordinary chat and SSE after teardown');
if(process.env.TEST_TIMEOUTS==='1') {
  const c=new Channel();
  await c.queued();
  assert.equal((await c.take('error')).error.code,'init_timeout');
  await c.closed;
  await status(false);
  console.log('PASS initialization deadline');
}
clearTimeout(limit);
