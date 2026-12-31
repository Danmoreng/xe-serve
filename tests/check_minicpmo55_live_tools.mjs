// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Node 22+, loopback-only protocol and native model replay. Provide a 16 kHz
// mono s16le fixture asking for a note. No generated command is executed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';

const [endpoint, question, frame] = process.argv.slice(2);
const url = new URL(endpoint);
assert.ok(url.protocol==='ws:' && ['localhost','127.0.0.1'].includes(url.hostname));
const image = frame ? readFileSync(frame).toString('base64') : undefined;
const fixture = readFileSync(question);
const audioUnits = Math.ceil(fixture.length/32000);
assert.ok(audioUnits>=1 && audioUnits<60 && !(fixture.length%2));
url.searchParams.set('mode', image?'omni':'audio');
const ws = new WebSocket(url,'map.realtime');
const queue = [];
ws.onmessage = event => queue.push(JSON.parse(event.data));
const closed = new Promise(resolve=>{ ws.onclose=resolve; });
const timeout = setTimeout(()=>{console.error('timeout');process.exit(1);},120000);
async function take(expected) {
  for(let n=0;n<2000 && !queue.length && ws.readyState!==3;n++) await delay(5);
  const event=queue.shift();
  assert.ok(event,'missing '+expected);
  assert.notEqual(event.type,'error',event.error?.code);
  assert.ok(!event.type.startsWith('response.think'));
  if(expected) assert.equal(event.type,expected);
  return event;
}
function send(event) { ws.send(JSON.stringify(event)); }
await take('session.queue_done');
const note = {type:'function',function:{name:'show_note',description:'Display a written note for the user.',
  parameters:{type:'object',properties:{text:{type:'string',maxLength:2000}},required:['text'],additionalProperties:false}}};
send({type:'session.init',payload:{fc_duplex:true,generate_audio:true,tools:[note],decode_mode:'greedy',
  decoding_policy:'constrained_decoding',tts_pad_protocol:'revised',
  system_prompt:'When the user asks for notes or a list, use show_note. Keep the spoken confirmation short.',
  xe:{version:1,seed:123456,transcription:'off'}}});
const init=await take('session.created');
assert.ok(init.session_config.fc_duplex);
const session_id=init.session_id;
async function result(id,suffix,content,expected) {
  send({type:'input.tool_result'+suffix,session_id,tool_call_id:id,content});
  const ack=await take('xe.tool_result.ack');
  assert.equal(ack.tool_call_id,id);
  assert.equal(ack.accepted,expected);
}
await result('old-session-tc_000001','','old',false);
let spoken='', samples=0, call='', callUnit=-1, consumed=0, confirmed=false;
const seen=new Set();
for(let n=0;n<audioUnits+24;n++) {
  const block=new Float32Array(16000);
  for(let j=0;j<16000 && n*32000+2*j<fixture.length;j++)
    block[j]=fixture.readInt16LE(n*32000+2*j)/32768;
  send({type:'input.append',input:{input_id:String(n+1),audio_base64:Buffer.from(block.buffer).toString('base64'),
                                   video_frames:image?[image]:[]}});
  let start=await take();
  if(start.type==='xe.context_reset') {
    assert.equal(start.unit_index,n);
    start=await take('response.unit.started');
    assert.equal(start.context_reset,true);
  }
  assert.equal(start.type,'response.unit.started');
  assert.equal(start.unit_index,n);
  for(const tool of start.tool_events) {
    assert.equal(tool.tool_call_id,call);
    assert.equal(n,callUnit+2);
    consumed++;
  }
  let end=false,privateEnd=false;
  for(;;) {
    const event=await take();
    assert.equal(event.unit_index,n);
    if(event.type==='response.spoken.delta') {
      assert.ok(!end);
      for(const s of event.steps) {
        assert.equal(s.kind,'text');
        spoken+=s.text;
      }
      if(event.audio) {
        const bytes=Buffer.from(event.audio,'base64');
        assert.equal(event.sample_rate,24000);
        for(let i=0;i<bytes.length;i+=4) assert.ok(Math.abs(bytes.readFloatLE(i))<=1);
        samples+=bytes.length/4;
      }
    } else if(event.type==='response.spoken.end') {
      assert.ok(!end); end=true;
      if(event.reason==='turn_eos' && consumed) confirmed=true;
    } else if(event.type==='response.tool_call.done') {
      assert.ok(end && !privateEnd && !seen.has(event.tool_call_id));
      seen.add(event.tool_call_id);
      assert.equal(event.call.name,'show_note');
      assert.deepEqual(Object.keys(event.call.arguments),['text']);
      assert.ok(event.call.arguments.text.trim().length && [...event.call.arguments.text].length<=2000);
      assert.ok(!event.full_text && event.tool_call_id.startsWith(session_id+'-'));
      console.log('note',event.call.arguments.text);
      if(!call) {call=event.tool_call_id;callUnit=n;}
    } else if(event.type==='response.warning') {
      console.log('warning',event.code);
    } else if(event.type==='response.non_spoken.end') {
      assert.ok(end && !privateEnd); privateEnd=true;
    } else {
      assert.equal(event.type,'response.unit.committed');
      assert.ok(end && privateEnd);
      assert.equal(event.audio_rows,10);
      assert.equal(event.image_rows>0,Boolean(image));
      console.log('unit',n,event.speak?'speak':'listen',event.ms,'ms',event.kv,'rows');
      break;
    }
  }
  if(call && n===callUnit) await result(call,'.delta','{"displayed":',true);
  if(call && n===callUnit+1) {
    // At least one real input unit must commit while the result is pending.
    await result(call,'.delta','true}',true);
    await result(call,'.done','',true);
    await result(call,'','duplicate',false);
  }
  if(confirmed && consumed && n>=audioUnits+2) break;
}
console.log('speech',samples,spoken);
assert.ok(samples>0 && spoken.trim() && !/<(think|tool_call|function|param)\b/.test(spoken));
assert.ok(call && consumed===1,'fixture must elicit one committed note and one consumed result');
await result(call,'','duplicate after commit',false);
send({type:'input.append',input:{input_id:'typed',text:'Goodbye.',
     audio_base64:Buffer.alloc(64000).toString('base64'),video_frames:image?[image]:[]}});
let typed=await take();
if(typed.type==='xe.context_reset') typed=await take('response.unit.started');
assert.equal(typed.type,'response.unit.started');
assert.deepEqual(typed.standalone_events,[{event_id:'typed'}]);
while((await take()).type!=='response.unit.committed') {}
send({type:'session.close'});
await take('session.closed');
assert.equal((await closed).code,1000);
console.log('PASS FC speech, note, concurrent input, streaming result, stale and duplicate rejection');
clearTimeout(timeout);
