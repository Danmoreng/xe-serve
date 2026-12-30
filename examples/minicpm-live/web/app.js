// SPDX-License-Identifier: Apache-2.0
import { features, conversation } from './options.mjs';
const $ = id => document.getElementById(id);
const paths = {
  prompt:'<path d="m5 5 7 7-7 7m8 0h7"/>',
  clear:'<path d="M4 6h16M9 6V3h6v3m-9 0 1 14h10l1-14m-8 4v6m4-6v6"/>',
  terminal:'<rect x="2.5" y="4" width="19" height="16" rx="3"/><path d="m6.8 9 3.2 3-3.2 3M13 15h4"/>',
  folder:'<path d="M3 19V5a1 1 0 0 1 1-1h5l2 3h9a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z"/>',
  note:'<path d="M4 5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v10l-6 6H6a2 2 0 0 1-2-2ZM14 21v-6h6M8 8h8M8 12h5"/>',
  download:'<path d="M12 3v11m-5-5 5 5 5-5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  weather:'<path d="M7 17a4 4 0 0 1-.7-7.94A6 6 0 0 1 17.7 11 3 3 0 0 1 18 17"/><path d="m8 16-2 4m7-4-2 4m7-4-2 4"/>',
  globe:'<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3q-8 9 0 18M12 3q8 9 0 18"/>',
  settings:'<circle cx="12" cy="12" r="3"/><path d="m9.3 2-.6 2.5L6.6 6 4 5.3 1.6 9.5l1.9 1.9v1.4l-1.9 1.9L4 18.8l2.5-.7 2.2 1.3.6 2.6h5.3l.7-2.6 2.1-1.3 2.6.7 2.4-4.1-1.9-1.9v-1.4l1.9-1.9-2.4-4.2-2.6.7-2.1-1.5-.7-2.5Z"/>',
  help:'<circle cx="12" cy="12" r="9.5"/><path d="M9 9a3 3 0 1 1 5 2.3c-1.3 1-2 1-2 2.7m0 3h.01"/>',
  mic:'<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v1.5a7 7 0 0 0 14 0V10m-7 9v3"/>',
  micOff:'<path d="M9 5a3 3 0 0 1 6 0v5M9 9v3a3 3 0 0 0 4 2.8M5 10v1.5a7 7 0 0 0 12 5M19 10v1.5l-.2 1M12 19v3M2 2l20 20"/>',
  cam:'<rect x="2" y="5" width="14" height="14" rx="3"/><path d="m16 10 5-3.5a.7.7 0 0 1 1 .7v9.6a.7.7 0 0 1-1 .7L16 14Z"/>',
  camOff:'<path d="M9 5h4a3 3 0 0 1 3 3v2l5-3.5a.7.7 0 0 1 1 .7v9.6M16 16a3 3 0 0 1-3 3H5a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3M2 2l20 20"/>',
  volume:'<path d="M3 9h4l5-5v16l-5-5H3ZM15.5 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14"/>',
  volumeOff:'<path d="M3 9h4l5-5v16l-5-5H3Zm13 1 5 5m0-5-5 5"/>',
  phone:'<path d="M7.1 3H4a2 2 0 0 0-2 2c.4 8.8 8.2 16.6 17 17a2 2 0 0 0 2-2v-3L16 15l-2.3 2.3a19 19 0 0 1-7-7L9 8Z" transform="translate(.5 -.5)"/>',
  hangup:'<path d="M2 15v-3c4-5 16-5 20 0v3l-5 1-1-3a15 15 0 0 0-8 0l-1 3Z"/>',
  expand:'<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  collapse:'<path d="M9 4v5H4m16 0h-5V4m0 16v-5h5M4 15h5v5"/>',
  flip:'<path d="M3 10a9 9 0 0 1 16-4l2 3m0-5v5h-5M21 14a9 9 0 0 1-16 4l-2-3m0 5v-5h5"/><circle cx="12" cy="12" r="2"/>',
  arrow:'<path d="m5 11 7-7 7 7m-7-6v15"/>',square:'<rect x="5" y="5" width="14" height="14" rx="3"/>',
  copy:'<rect x="8" y="8" width="13" height="13" rx="3"/><path d="M5 16a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2"/>',
  new:'<path d="M19 13v5a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3h5m-1 10 1-4 9-9 3 3-9 9Z"/>',
  bubble:'<path d="M4 20.5 5 16a8.6 8.6 0 0 1-2-5.3C3 6 7 3 12 3s9 3.2 9 8-4 8.5-9 8.5a10 10 0 0 1-4-.7Z"/><path d="M8 11h.1m3.9 0h.1m3.9 0h.1" stroke-width="2.4"/>',
  spark:'<path d="m10 4 2.2 6.4L19 13l-6.8 2.2L10 22l-2.3-6.8L1 13l6.7-2.6ZM19 2v6m-3-3h6"/>',
  eye:'<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  audio:'<path d="M3 10v4m4-8v12m5-15v18m5-13v8m4-6v4"/>',
  shield:'<path d="M12 2C8 5 5 5 4 5v7c0 5 5 9 8 10 3-1 8-5 8-10V5c-1 0-4 0-8-3Z"/><path d="m8 12 3 3 5-6"/>',
  chevron:'<path d="m6 10 6 6 6-6"/>',lock:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 1 1 8 0v3m-4 5v2"/>',
  x:'<path d="M6 6l12 12M6 18 18 6"/>',loader:'<path d="M12 2a10 10 0 1 1-9 6"/>'
};
function icon(el,key) {
  el.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24">' + paths[key] + '</svg>';
}
document.querySelectorAll('[data-i]').forEach(el => icon(el,el.dataset.i));
const stage=$('stage'), preview=$('preview'), feed=document.querySelector('.feed'), lines=$('messages');
const transcriptModes=new Set(['auto','en','de','off']);
localStorage.removeItem('mini.voice');
let connected=false, starting=false, closing=false;
let mic=true, cam=true, sound=true, facing='user', socket=null, context=null, worklet, silence, micInput;
let micStream, camStream, epoch=1, seq=0, turn=0, outputTurn=null, startAt=0, clockTimer, hideTimer, toastTimer;
let speaking=false, generating=false, nextAudio=0, level=0, vad=0, lastCut=0, playbackStart=0, floor=.004;
let queuedText='', requestId=0, serverTurn=0, played=0, resetUntil=0, committed=0;
const messages=[],silentAudio=new Float32Array(16000).buffer;
const sources=new Set(), cameraFrame=document.createElement('canvas'), frameCtx=cameraFrame.getContext('2d',{alpha:false});
let blocks=[];
for(let i=0; i<17; i++) $('meter').append(document.createElement('i'));

let agent=null,agentSettings=null,filesTask=null,release=Promise.resolve();
let options=features();
const language=()=>options.captions?$('transcription').value:'off';
const supportsGuest=window.isSecureContext && !!navigator.storage?.getDirectory && !!window.Worker &&
  typeof WebAssembly?.Suspending==='function' && typeof WebAssembly?.promising==='function';
const useLinux=$('agent-on'),useWeb=$('web-on');
useLinux.checked=false;
useWeb.checked=false;
// The terminal listens to the existing agent. Opening it never boots Linux.
let consolePanel=null, consoleLoading=null;
async function loadTerminal(){
  if(!consoleLoading){
    consoleLoading=import('./terminal.mjs').then(({makeTerminal})=>{
      consolePanel=makeTerminal({icon});
      if(agent?.info&&!agent.dead)consolePanel.attach(agent);
      refreshAgent();
      return consolePanel;
    }).catch(()=>{consoleLoading=null;return null;});
  }
  return consoleLoading;
}
function watchGuest(owner){
  owner.observe=event=>{
    if(owner!==agent)return;
    consolePanel?.observe(owner,event);
    if(event.channel==='stopped')refreshAgent();
  };
  consolePanel?.attach(owner);
}
function clearTrace(){consolePanel?.clear();}
$('terminal-toggle').onclick=async()=>{
  const terminal=await loadTerminal();
  if(terminal){
    if(stage.classList.contains('expanded'))expand();
    terminal.show($('workspace').hidden);
  }
  else toast('Could not load the terminal. Reload this page to try again.');
};
function refreshAgent(){
  const requested=options.agent && useLinux.checked && supportsGuest;
  const on=!!agent || requested;
  const web=on && (agent?.web??useWeb.checked);
  const locked=starting || connected || closing;
  const fixed=locked || !!filesTask;
  useLinux.disabled=fixed || !options.agent || !supportsGuest;
  $('terminal-toggle').hidden=!options.agent && $('workspace').hidden;
  useWeb.disabled=fixed || !requested || !options.web;
  $('web-indicator').hidden=!web;
  consolePanel?.update({enabled:on,supported:supportsGuest});
  const machine=$('machine-state');
  const message=!options.agent?'Linux requires a worker with client tools and the example server started with --agent.':
    !supportsGuest?'Linux needs JSPI and local storage. Try an up-to-date Chrome or Edge browser.':
    agent?.dead?'Linux stopped. Start a new call to reconnect.':
    starting && requested?'Starting Linux…':!options.web?'Web access requires the optional --allow-web relay.':'';
  if(machine.textContent!==message)machine.textContent=message;
  machine.hidden=!message;
  $('files').disabled=!options.agent || !!filesTask || !supportsGuest || starting || closing || !!agent?.dead;
  $('start').disabled=starting||closing||(!connected && !!filesTask);
  $('start').title=connected?'End call':on?'Start a call with the Linux agent':'Start call';
  const hint=locked?'End the call to change transcription or tool access.':'Choose transcription and tool access before starting a call.';
  if($('settings-hint').textContent!==hint)$('settings-hint').textContent=hint;
  const example=document.querySelector('#ideas button:last-child');
  example.dataset.ask=requested?'Save milk, bread and apples to my notes.':'Tell me a surprising fact about space.';
  example.lastChild.textContent=requested?'Save a note':'Surprise me';
  const symbol=example.firstElementChild, key=requested?'note':'spark';
  if(symbol.dataset.i!==key){symbol.dataset.i=key;icon(symbol,key);}
}
useLinux.onchange=()=>{
  localStorage.setItem('mini.linux',String(useLinux.checked));
  if(!useLinux.checked)useWeb.checked=false;
  if(useLinux.checked)navigator.storage.persist?.().catch(()=>{});
  refreshAgent();
};
useWeb.onchange=refreshAgent;
function retireAgent(){
  if(!agent)return;
  const previous=agent;
  agent=null;agentSettings=null;
  consolePanel?.attach(null);
  release=previous.close().catch(()=>toast('Linux could not confirm the save. Check your workspace files.'));
}
function paintFiles(files){
  const list=$('file-list');
  list.replaceChildren();
  if(!files.length){list.textContent='There are no files in /data/work yet.';return;}
  for(const file of files){
    const row=document.createElement('button');
    row.className='file-row';row.title='Download '+file;row.setAttribute('aria-label',row.title);
    const name=document.createElement('span'),symbol=document.createElement('span');
    name.textContent=file;icon(symbol,'download');
    row.append(name,symbol);
    row.onclick=()=>accessFiles(file);
    list.append(row);
  }
}
async function accessFiles(file){
  if(filesTask || starting || closing)return;
  const list=$('file-list');
  list.hidden=false;
  $('files').setAttribute('aria-expanded','true');
  if(!file)list.textContent='Opening workspace…';
  let workspace=agent;
  const local=!workspace;
  filesTask=true;
  refreshAgent();
  try{
    if(local){
      await release;
      const {PersonalAgent}=await import('./agent.mjs');
      workspace=new PersonalAgent(false,false);
      await workspace.start();
    }
    if(!file)paintFiles((await workspace.rpc('files')).files);
    else{
      const data=await workspace.rpc('download',{file});
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([data.bytes],{type:'application/octet-stream'}));
      a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
    }
  }catch(e){list.textContent=e.message;}
  finally{
    if(local && workspace)await workspace.close().catch(()=>{});
    filesTask=null;refreshAgent();
  }
}
$('files').onclick=()=>{
  if($('file-list').hidden)accessFiles('');
  else hideFiles();
};
function toolCard(call,unit){
  const names={linux_shell:'Linux',show_note:'Save note',read_notes:'Read notes',
    web_search:'Web search',fetch_url:'Open page',get_weather:'Weather',get_news:'News'};
  const detail=document.createElement('details'),head=document.createElement('summary');
  detail.className='tool-result';detail.dataset.seq=unit;detail.dataset.name=call.name;
  const [symbol,title,state,arrow]=Array.from({length:4},()=>document.createElement('span'));
  icon(symbol,call.name==='linux_shell'?'terminal':call.name==='get_weather'?'weather':['web_search','fetch_url','get_news'].includes(call.name)?'globe':'note');
  icon(arrow,'chevron');
  title.className='task';title.textContent=names[call.name]||'Tool';
  state.textContent='Running…';state.className='outcome waiting';
  head.append(symbol,title,state,arrow);
  head.setAttribute('aria-label',title.textContent);
  const body=document.createElement('pre');
  const input=String(call.arguments?.command||call.arguments?.url||call.arguments?.query||call.arguments?.location||call.arguments?.edition||'');
  body.textContent=input || '…';
  detail.append(head,body);lines.append(detail);feed.scrollTop=feed.scrollHeight;
  refresh();
  return result=>{
    const pin=feed.scrollHeight-feed.scrollTop-feed.clientHeight<70;
    const failed=!!(result.error||result.exitCode);
    state.className='outcome'+(failed?' error':'');
    state.textContent=failed?'Error':result.partial?'Excerpt':call.name==='show_note'?'Saved':'Done';
    if(call.name==='get_news'&&!failed){
      title.textContent='News · '+input;
      state.textContent=result.links.length+(result.links.length===1?' story':' stories');
    }
    head.setAttribute('aria-label',[title.textContent,state.textContent].join(' · '));
    body.textContent=(input && !result.location?input+'\n\n':'')+(result.error||result.detail||result.text||'');
    if(result.location && result.report){
      const f=result.report;
      const place=result.location.split(',')[0];
      title.textContent='Weather · '+place;
      state.textContent=new Intl.DateTimeFormat('en-US',{day:'numeric',month:'short',timeZone:'UTC'})
        .format(new Date(f.day+'T12:00Z'));
      const values=[];
      const num=n=>n.toLocaleString('en-US',{maximumFractionDigits:1});
      if(Number.isFinite(f.now))values.push('Now '+num(f.now)+' °C');
      if([f.low,f.high].every(Number.isFinite))values.push(num(f.low)+' to '+num(f.high)+' °C');
      if(Number.isFinite(f.chance))values.push('Rain chance up to '+num(f.chance)+'%');
      if(Number.isFinite(f.wind))values.push('Wind up to '+num(f.wind)+' km/h');
      const info=document.createElement('small');
      info.textContent=values.join(' · ');
      head.append(info);
      head.setAttribute('aria-label',[title.textContent,state.textContent,info.textContent].join(' · '));
    }
    for(const a of detail.querySelectorAll('a'))a.remove();
    for(const item of result.links||[]){
      let u;try{u=new URL(item.url)}catch{continue}
      if(u.protocol!=='https:' || u.username || u.password)continue;
      const a=document.createElement('a');a.textContent=(item.ref?item.ref+' · ':'')+u.hostname+' · '+item.title;
      a.href=u.href;a.target='_blank';a.rel='noopener noreferrer';
      detail.append(a);
    }
    if(call.name==='show_note' && !failed)detail.open=true;
    if(pin)feed.scrollTop=feed.scrollHeight;
  };
}

function toast(text,ms=4400){
  clearTimeout(toastTimer);
  $('toast').textContent=text;
  $('toast').hidden=false;
  toastTimer=setTimeout(()=>{$('toast').hidden=true;},ms);
}
function badge(state,text,title=''){
  $('status').dataset.state=state;
  $('status').querySelector('span').textContent=text;
  $('status').title=title || text;
  $('status').setAttribute('aria-label',text);
}
function hero(title,sub){
  $('headline').textContent=title;
  $('subtitle').textContent=sub;
}
function refresh(){
  refreshAgent();
  $('mic').setAttribute('aria-pressed',mic);
  $('cam').setAttribute('aria-pressed',cam);
  $('sound').setAttribute('aria-pressed',sound);
  $('mic').title=mic?'Mute microphone':'Unmute microphone';
  $('cam').title=cam?'Turn camera off':'Turn camera on';
  $('sound').title=sound?'Mute speaker':'Unmute speaker';
  icon($('mic'),mic?'mic':'micOff');
  icon($('cam'),cam?'cam':'camOff');
  icon($('sound'),sound?'volume':'volumeOff');
  $('sound').disabled=closing || !options.voice;
  $('cam').disabled=closing || !options.video;
  if(!options.voice)$('sound').title='No voice loaded on xe-serve';
  if(!options.video)$('cam').title='No vision encoder loaded on xe-serve';
  $('ideas').querySelector('button').hidden=!options.video;
  $('flip').hidden=!(connected && camStream && cam);
  $('clock').hidden=!connected;
  $('meter').hidden=!(connected && mic);
  $('start').classList.toggle('waiting',starting);
  icon($('start').firstElementChild,starting?'loader':connected?'hangup':'phone');
  $('call-text').textContent=closing?'Ending…':starting?'Connecting…':connected?'End call':'Start call';
  $('transcription').disabled=connected||starting||!options.captions;
  $('send').disabled=!$('input').value.trim()||starting||closing;
  $('interrupt').hidden=closing||!(connected && (generating || speaking));
  $('reset').disabled=closing||!(lines.children.length || connected);
  $('copy').disabled=!lines.children.length;
  if(!connected)$('phase').removeAttribute('title');
  $('phase').textContent=connected?(generating||speaking?'Speaking':mic?'Listening':cam?'Camera on':'Text only'):starting?'Connecting':'Preview';
  $('empty').hidden=!!lines.children.length;
  $('ideas').hidden=!!lines.children.length || starting;
  stage.classList.toggle('connected',connected);
  stage.classList.toggle('has-camera',!!(camStream && cam && connected));
  stage.classList.toggle('mirrored',$('mirror').checked && facing==='user');
  if (connected) hero(generating||speaking?(options.voice?'MiniCPM is speaking':'MiniCPM is replying'):mic?'I’m listening':'Ready when you are',
                      mic?'Go ahead, speak naturally.':'Type a message or turn on your mic.');
  else if (!starting) hero('Talk to MiniCPM',options.video?'Use your voice, camera or keyboard.':'Use your voice or keyboard.');
}
const transcriptNodes=new Map();
function transcript(event){
  const key=event.id;
  let item=transcriptNodes.get(key);
  const stayAtEnd=feed.scrollHeight-feed.scrollTop-feed.clientHeight<70;
  if(!event.text && event.final){
    item?.remove();transcriptNodes.delete(key);refresh();
    return;
  }
  if(!item){
    item=document.createElement('div');
    item.className='msg user voice';
    item.dataset.seq=event.seq;
    const after=[...lines.children].find(entry=>Number(entry.dataset.seq)>=event.seq);
    lines.insertBefore(item,after||null);
    transcriptNodes.set(key,item);
    refresh();
  }
  item.classList.toggle('partial',!event.final);
  item.classList.toggle('waiting',!event.text);
  item.textContent=event.text || 'Listening…';
  item.title=event.final?'Voice · Cohere Transcribe 2 Nano':'Live transcript';
  if(stayAtEnd)feed.scrollTop=feed.scrollHeight;
  if(event.final)transcriptNodes.delete(key);
}
function finalizeTranscript(){
  for(const item of transcriptNodes.values()){
    if(item.classList.contains('waiting')) item.remove();
    else {item.classList.remove('partial');item.title='Last available transcript';}
  }
  transcriptNodes.clear();
}
function append(kind,txt,seqIndex=seq) {
  const item=document.createElement('div');
  item.className='msg '+kind;
  item.dataset.seq=seqIndex;
  item.textContent=txt;
  lines.append(item);
  refresh();
  feed.scrollTop=feed.scrollHeight;
  return item;
}
function clearChat(){
  lines.replaceChildren();
  transcriptNodes.clear();
  outputTurn=null;
  turn=0;
  refresh();
}
function finishCaption(){
  if(outputTurn) outputTurn.classList.remove('pending');
  outputTurn=null;
  $('subtitles').hidden=true;
}
function caption(e){
  const scroll=feed.scrollHeight-feed.scrollTop-feed.clientHeight<70;
  if(turn!==e.turn || !outputTurn){
    finishCaption();
    turn=e.turn;
    outputTurn=append('assistant',e.text,e.seq);
  }
  outputTurn.textContent=e.text;
  outputTurn.classList.toggle('pending',!e.final);
  if(scroll) feed.scrollTop=feed.scrollHeight;
  if($('subs').checked && camStream && cam){
    $('subtitles').hidden=false;
    const words=e.text.split(' ');
    $('subtitles').textContent=words.slice(-19).join(' ');
    $('subtitles').scrollTop=$('subtitles').scrollHeight;
  }
}

async function api(name){
  const res=await fetch('./'+name,{credentials:'omit',cache:'no-store',signal:AbortSignal.timeout(7000)});
  if(!res.ok) throw Error('MiniCPM Live is unavailable right now.');
  return await res.json();
}
function showState(state){
  if(connected) return;
  if(state.state==='ready'){
    options=features(state);
    if(!options.video)cam=false;
    if(!options.voice)sound=false;
    useLinux.checked=options.agent && supportsGuest && localStorage.getItem('mini.linux')!=='false';
    if(!options.web)useWeb.checked=false;
    setVoice();
  }
  const labels={loading:'Loading model',voicing:'Loading voice'};
  if(state.busy) badge('busy','Busy');
  else if(state.state==='ready') badge('ready','Ready',options.voice?'MiniCPM and the English voice are ready.':'MiniCPM is ready for text replies.');
  else if(state.state==='error') badge('error','Check xe-serve',state.message);
  else if(state.state==='standby') badge('standby','Standby');
  else badge('loading',labels[state.state]||'Connecting…');
}
async function refreshStatus(){
  if(connected || starting) return;
  try { showState(await api('state')); }
  catch{ if(!connected) badge('error','Disconnected'); }
}
$('status').onclick=async()=>{
  if(connected){toast('Connected to xe-serve.');return;}
  await refreshStatus();
  toast($('status').title);
};
$('help').onclick=()=>$('guide').showModal();
function hideFiles(){
  $('files').setAttribute('aria-expanded','false');
  $('file-list').hidden=true;
  $('file-list').replaceChildren();
}
$('settings').onclick=()=>{
  if(!filesTask)hideFiles();
  setVoice();
  $('preferences').showModal();
};
document.querySelectorAll('.close').forEach(el=>el.onclick=()=>el.closest('dialog').close());
for(const dialog of document.querySelectorAll('dialog')){
  dialog.addEventListener('close',()=>{dialog.querySelector('.dialog-body').scrollTop=0;});
}
function setVoice(){
  $('voice-hint').textContent=!options.captions?'Microphone transcripts require --minicpm-asr and --minicpm-vad on the worker.':
    language()==='off'?
    'MiniCPM still hears your voice. Your words won’t appear in the chat.':
    'Cohere Transcribe 2 Nano transcribes your voice in xe-serve.';
  refresh();
}
for(const id of ['transcription','barge','subs','mirror']){
  const el=$(id), value=localStorage.getItem('mini.'+id);
  if(id==='transcription' && transcriptModes.has(value)) el.value=value;
  else if(id!=='transcription' && value!==null) el.checked=value==='true';
  el.onchange=()=>{
    localStorage.setItem('mini.'+id,id==='transcription'?el.value:String(el.checked));
    if(!$('subs').checked) $('subtitles').hidden=true;
    setVoice();
  };
}

$('copy').onclick=async()=>{
  const text=[...lines.children].filter(el=>!el.classList.contains('waiting')).map(el=>(el.classList.contains('user')?'You · ':el.classList.contains('assistant')?'MiniCPM · ':'')+el.textContent).join('\n\n');
  try{await navigator.clipboard.writeText(text);toast('Conversation copied.');}
  catch{toast('This browser blocked clipboard access.');}
};
$('reset').onclick=()=>$('confirm').showModal();
$('confirm-reset').onclick=()=>{
  $('confirm').close();
  if(connected) interrupt(true);
  clearTrace();
  clearChat();
};
function expand(){
  const big=stage.classList.toggle('expanded');
  for(const node of document.querySelectorAll('header,#chat,#workspace,.divider-handle'))node.inert=big;
  icon($('expand'),big?'collapse':'expand');
  $('expand').title=big?'Restore view':'Expand view';
  $('expand').setAttribute('aria-label',$('expand').title);
}
$('expand').onclick=expand;
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && stage.classList.contains('expanded') && !document.querySelector('dialog[open]')){e.preventDefault();expand();}
});

function primeAudio(){
  if(!window.isSecureContext || !window.AudioContext) return;
  if(!context || context.state==='closed') context=new AudioContext({latencyHint:'interactive'});
  if(context.state!=='running')context.resume().catch(()=>{});
}
function stopSources(){
  for(const node of sources){ node.onended=null;try{node.stop();node.disconnect();}catch{} }
  sources.clear();
  nextAudio=0;
  speaking=false;

}
function encodeAudio(data){
  const bytes=new Uint8Array(data);
  let stream='';
  for(let i=0;i<bytes.length;i+=8192)stream+=String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(stream);
}
function playedSamples(){
  let count=played;
  if(context)for(const node of sources){
    if(node.turn!==serverTurn)continue;
    count+=Math.max(0,Math.min(node.buffer.length,Math.floor((context.currentTime-node.startTime)*24000)));
  }
  return count;
}
function playFrame(e){
  if(!connected || !sound || !context || !e.audio || e.sample_rate!==24000)return;
  const bytes=Uint8Array.from(atob(e.audio),s=>s.charCodeAt(0));
  const samples=new Float32Array(bytes.buffer);
  const buffer=context.createBuffer(1,samples.length,24000);
  buffer.copyToChannel(samples,0);
  const node=context.createBufferSource();
  node.buffer=buffer;
  node.connect(context.destination);
  sources.add(node);
  const now=context.currentTime;
  const when=Math.max(now+.025, nextAudio || (now+.16));
  node.turn=e.turn_id;
  node.startTime=when;
  if(!speaking){playbackStart=performance.now();vad=0;}
  speaking=true;
  nextAudio=when+buffer.duration;
  node.onended=()=>{
    if(node.turn===serverTurn)played+=node.buffer.length;
    sources.delete(node);
    node.disconnect();
    if(!sources.size) {
      speaking=false; nextAudio=0;
      if(!generating)hideCaption();
      refresh();
    }
  };
  node.start(when);
  refresh();
}
function hideCaption(){
  clearTimeout(hideTimer);
  hideTimer=setTimeout(()=>{if(!generating && !speaking) $('subtitles').hidden=true;},1400);
}
function send(event){
  if(socket?.readyState===WebSocket.OPEN) socket.send(JSON.stringify(event));
}
function interrupt(reset=false){
  if(!connected || closing) return;
  send({type:reset?'xe.reset':'xe.interrupt',epoch,turn_id:serverTurn,played_samples:playedSamples()});
  epoch++;
  lastCut=performance.now();
  if(reset){
    agent?.cancel();
    resetUntil=epoch;
    messages.length=0;
    worklet?.port.postMessage('clear');
  }
  stopSources();
  finishCaption();
  generating=false;
  if(!reset)append('notice','Reply interrupted');
  refresh();
}
$('interrupt').onclick=()=>interrupt();
function meter(value){
  if(!connected || !mic || closing) return;
  level=level*.4+value*.6;
  blocks.push(level);
  if(blocks.length>17)blocks.shift();
  [...$('meter').children].forEach((el,i)=>el.style.height=(3+Math.min(15,100*(blocks[blocks.length-1-Math.abs(8-i)]||0)))+'px');
  if(value<.04 && !speaking)floor=.96*floor+.04*value;
  const loud=value>Math.max(.034,floor*4.2);
  vad=loud?vad+1:Math.max(0,vad-1);
  if($('barge').checked && speaking && performance.now()-playbackStart>360 &&
     performance.now()-lastCut>1700 && vad>=4){
    interrupt();
    vad=0;
  }
}
function snapshot(){
  if(agent){
    if(!agent.video)return null;
    // The FC protocol locks the encoder grid. Never reuse a previous
    // image after mute. Letterbox aspect changes and send black on mute.
    const width=640,height=480;
    cameraFrame.width=width;cameraFrame.height=height;
    frameCtx.fillStyle='#000';frameCtx.fillRect(0,0,width,height);
    if(cam && camStream && preview.readyState>=2 && preview.videoWidth && preview.videoHeight){
      const w=preview.videoWidth,h=preview.videoHeight;
      const scale=Math.min(width/w,height/h);
      frameCtx.drawImage(preview,(width-w*scale)/2,(height-h*scale)/2,w*scale,h*scale);
    }
    return cameraFrame.toDataURL('image/jpeg',.84).split(',')[1];
  }
  if(!cam || !camStream || preview.readyState<2 || !preview.videoWidth)return null;
  const w=preview.videoWidth,h=preview.videoHeight;
  const scale=Math.min(1,896/Math.max(w,h));
  cameraFrame.width=Math.round(w*scale);
  cameraFrame.height=Math.round(h*scale);
  if(Math.min(w,h)*scale<32 || w>4*h || h>4*w)return null;
  frameCtx.drawImage(preview,0,0,cameraFrame.width,cameraFrame.height);
  const jpeg=cameraFrame.toDataURL('image/jpeg',.84).split(',')[1];
  return jpeg?.length<=873812 ? jpeg : null;
}
function queueMessage(text){
  if(new TextEncoder().encode(text).length>256 || text.includes('\0')){
    toast('This message is too long. Split it into shorter messages.');
    return false;
  }
  if(messages.length>=4){toast('Wait for the previous messages to send.');return false;}
  const item=append('user',text,seq+messages.length+1);
  item.title='Queued for the next second of audio';
  item.classList.add('pending');
  messages.push({text,item});
  $('input').value='';sizeInput();refresh();
  return true;
}
function sendBlock(data){
  if(!connected || closing || socket?.readyState!==WebSocket.OPEN)return;
  if(socket.bufferedAmount>1200000 || seq-committed>=4){
    toast('The stream stalled. One second was skipped.');
    return;
  }
  const input={input_id:String(++seq),audio_base64:encodeAudio(mic?data:silentAudio)};
  const jpeg=snapshot();
  if(jpeg)input.video_frames=[jpeg];
  const msg=messages.shift();
  if(msg){
    input.text=msg.text;
    msg.item.dataset.seq=seq;
    msg.item.classList.remove('pending');
    msg.item.title='Typed';
  }
  send({type:'input.append',input});
}
function stopStream(stream){
  if(stream) for(const track of stream.getTracks()) track.stop();
}
function dropMedia(type){
  if(type==='mic'){
    if(!closing)worklet?.port.postMessage('clear');
    micInput?.disconnect();
    micInput=null;
    stopStream(micStream);
    micStream=null;
    level=0;vad=0;blocks=[];
    $('meter').hidden=true;
  } else {
    stopStream(camStream);
    camStream=null;
    preview.srcObject=null;
    $('subtitles').hidden=true;
  }
}
async function enable(type){
  if(!connected && !starting)return;
  const id=requestId;
  const isMic=type==='mic';
  const btn=$(type);
  btn.disabled=true;
  try{
    const media=await navigator.mediaDevices.getUserMedia(isMic?
      {audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false}:
      {audio:false,video:{facingMode:{ideal:facing},width:{ideal:1280},height:{ideal:720},frameRate:{ideal:24,max:30}}});
    if(id!==requestId || !(isMic?mic:cam)){stopStream(media);return;}
    media.getTracks()[0].onended=()=>{
      if(id!==requestId)return;
      if(isMic)mic=false;else cam=false;
      dropMedia(type);refresh();
      toast((isMic?'Microphone':'Camera')+' is no longer available.');
    };
    if(isMic){
      micStream=media;
      micInput=context.createMediaStreamSource(media);
      micInput.connect(worklet);
    }else{
      camStream=media;
      preview.srcObject=media;
      await preview.play();
    }
  } catch(e) {
    if(id!==requestId)return;
    dropMedia(type);
    if(isMic)mic=false;else cam=false;
    const reason=e.name==='NotAllowedError'?'permission denied':'unavailable';
    toast((isMic?'Microphone ':'Camera ')+reason+'. You can still type.');
  }finally{btn.disabled=false;refresh();}
}
async function toggle(type){
  if(starting || closing)return;
  if(type==='cam' && connected && agent && !agent.video){
    toast('To share video, start a new call with the camera on.');return;
  }
  primeAudio();
  if(type==='mic')mic=!mic;else cam=!cam;
  if(connected){
    if(type==='mic'?mic:cam)await enable(type);else dropMedia(type);
  }
  refresh();
}
$('mic').onclick=()=>toggle('mic');
$('cam').onclick=()=>toggle('cam');
$('flip').onclick=async()=>{
  facing=facing==='user'?'environment':'user';
  dropMedia('cam');
  await enable('cam');
};
$('sound').onclick=()=>{
  sound=!sound;primeAudio();
  if(!sound){played=playedSamples();stopSources();}
  refresh();
};

function hangUp(){
  if(!connected || closing)return;
  closing=true;
  agent?.cancel();
  refresh();
  const flush=mic && worklet && language()!=='off';
  $('start').disabled=true;
  $('call-text').textContent='Ending…';
  stopSources();
  dropMedia('mic');
  dropMedia('cam');
  const id=requestId;
  let sent=false;
  const stop=tail=>{
    if(sent || id!==requestId)return;
    sent=true;
    const event={type:'session.close'};
    if(tail)event.tail={input_id:String(++seq),audio_base64:encodeAudio(tail)};
    send(event);
  };
  if(flush){
    worklet.port.onmessage=e=>{if(e.data?.tail)stop(e.data.tail);};
    worklet.port.postMessage('flush');
    setTimeout(()=>stop(null),170);
  } else stop(null);
  setTimeout(()=>{if(id===requestId)endCall('Call ended.');},3900);
}
function endCall(message=''){
  requestId++;
  if(socket){
    if(!closing && connected)send({type:'session.close'});
    socket.onclose=socket.onmessage=socket.onerror=null;
    socket.close();socket=null;
  }
  retireAgent();
  useWeb.checked=false;
  starting=false;
  connected=false;
  closing=false;
  finalizeTranscript();
  generating=false;
  for(const entry of messages)entry.item.remove();
  if(messages.length && !$('input').value)$('input').value=messages.map(entry=>entry.text).join('\n');
  messages.length=0;
  queuedText='';
  clearInterval(clockTimer);
  stopSources();finishCaption();
  dropMedia('mic');dropMedia('cam');
  silence?.stop();silence?.disconnect();silence=null;
  if(worklet){worklet.port.onmessage=null;worklet.disconnect();worklet=null;}
  if(context){context.close().catch(()=>{});context=null;}
  if(stage.classList.contains('expanded'))expand();
  refresh();
  badge('ready','Ready');
  setTimeout(refreshStatus,450);
  if(message)toast(message,5400);
}
function tickClock(){
  const elapsed=Math.floor((performance.now()-startAt)/1000);
  $('clock').textContent=[Math.floor(elapsed/60),elapsed%60].map(n=>String(n).padStart(2,'0')).join(':');
}
async function joined(id){
  if(cam)await enable('cam');
  if(id!==requestId)return;
  // Open the microphone last so camera startup cannot discard the first spoken words.
  if(mic)await enable('mic');
  if(id!==requestId)return;
  clearChat();clearTrace();
  starting=false;
  connected=true;
  epoch=1;seq=0;turn=0;lastCut=0;serverTurn=played=resetUntil=committed=0;
  startAt=performance.now();
  tickClock();clockTimer=setInterval(tickClock,1000);
  badge('ready','Live');
  worklet.port.postMessage('clear');
  worklet.port.onmessage=event=>{
    if(typeof event.data==='number')meter(event.data);
    else sendBlock(event.data);
  };
  if(queuedText){
    queueMessage(queuedText);queuedText='';
  }
  refresh();
}
function handle(e){
  if(e.type==='error'){
    const reason={worker_busy:'Another call is using the worker.',input_overflow:'Input arrived too quickly.',
      invalid_request:'MiniCPM could not process that input.',model_error:'The model could not generate a reply.'};
    endCall(reason[e.error?.code]||'The call could not continue.');
    return;
  }
  if(e.type==='session.closed'){endCall('Call ended.');return;}
  if(e.type==='xe.interrupted'){
    committed=Math.max(committed,Number(e.last_committed_input_id)||0);
    if(e.recovery==='fresh_context' && e.epoch>=resetUntil)resetUntil=0;
    return;
  }
  if(e.type==='xe.transcript'){
    if(!resetUntil)transcript({...e,seq:Number(e.input_id)});
    return;
  }
  if(!closing && agent && !resetUntil && (e.type==='response.tool_call.done'||e.type==='xe.tool_result.ack')){
    agent.process(e,send,toolCard);
    return;
  }
  if(closing || e.epoch!==epoch)return;
  if(e.turn_id>serverTurn){serverTurn=e.turn_id;played=0;}
  if(e.type==='response.spoken.delta'){
    const text=e.steps.filter(s=>s.kind==='text').map(s=>s.text).join('');
    if(text){
      const prior=turn===e.turn_id && outputTurn?outputTurn.textContent:'';
      caption({turn:e.turn_id,text:prior+text,seq:Number(e.input_id),final:false});
    }
    if(e.audio)playFrame(e);
  }
  if(e.type==='response.warning' && e.code==='invalid_tool_call'){
    append('notice','Invalid tool request. Nothing ran.');
  }
  if(e.type==='response.output.delta'){
    if(e.kind==='audio')playFrame(e);
    if(e.kind==='text'){
      const prior=turn===e.turn_id && outputTurn?outputTurn.textContent:'';
      caption({turn:e.turn_id,text:prior+e.text,seq:Number(e.input_id),final:false});
    }
  }
  if(e.type==='xe.unit.committed' || e.type==='response.unit.committed'){
    committed=Math.max(committed,Number(e.input_id));
    generating=e.speak&&!e.turn_end;
    $('phase').title='Input '+e.input_id+' · '+e.ms+' ms · '+e.kv+' context positions';
    if(e.turn_end && !speaking)hideCaption();
    refresh();
  }
  if(e.type==='xe.context_reset'){
    finishCaption();
    append('notice','The context window is full. MiniCPM is starting a new segment.');
  }
  if(e.type==='response.done'||(e.type==='response.spoken.end' && ['turn_eos','turn_limit','muted_close'].includes(e.reason))){
    if(outputTurn)outputTurn.classList.remove('pending');
    if(e.reason==='turn_limit')toast('The reply reached the length limit.');
    if(!speaking)hideCaption();
    generating=false;
    refresh();
  }
}
async function begin(text='',cameraQuestion=false){
  if(starting||connected||filesTask||closing)return;
  if(!window.isSecureContext || !window.AudioContext){
    toast('Open the loopback address or use a trusted HTTPS certificate.',7500);return;
  }
  primeAudio();
  const id=++requestId;
  starting=true;
  queuedText=text;
  if(text){mic=false;cam=cameraQuestion;}
  refresh();
  try{
    let state=await api('state');
    if(state.busy)throw Error('Another call is using the worker. End it on the other device first.');

    for(let i=0;i<150 && state.state!=='ready';i++){
      showState(state);
      if(state.state==='error')throw Error(state.message || 'The worker is unavailable.');
      hero('Loading MiniCPM','Preparing the model on the worker.');
      await new Promise(resolve=>setTimeout(resolve,1000));
      if(requestId!==id)return;
      state=await api('state');
    }
    if(state.state!=='ready')throw Error('Startup is taking longer than expected. Try again shortly.');
    if(requestId!==id)return;
    showState(state);
    if(options.agent && useLinux.checked && supportsGuest){
      hero('Starting Linux','Opening the workspace in this browser.');
      await release;
      const {PersonalAgent,config}=await import('./agent.mjs');
      if(requestId!==id)return;
      agent=new PersonalAgent(options.web && useWeb.checked,cam);
      await Promise.all([agent.start(),loadTerminal()]);
      if(id!==requestId)return;
      agentSettings=config(agent.web,language(),options.voice);
      watchGuest(agent);
      navigator.storage.persist?.().catch(()=>{});
      refreshAgent();
    }
    if(!context.audioWorklet)throw Error('This browser does not support AudioWorklet. Please update your browser.');
    if(context.state!=='running')await context.resume();
    await context.audioWorklet.addModule('./capture.js');
    if(id!==requestId)return;
    worklet=new AudioWorkletNode(context,'mono-16',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
    silence=context.createConstantSource();
    silence.offset.value=0;
    silence.connect(worklet);
    worklet.connect(context.destination);
    silence.start();
    const protocol=location.protocol==='https:'?'wss://':'ws://';
    const path=agent?.path || (options.video?'/live/ws':'/live/ws/audio');
    socket=new WebSocket(protocol+location.host+path,'map.realtime');
    const guard=setTimeout(()=>{
      if(id===requestId && starting)endCall('The worker did not confirm the start of the call.');
    },15000);
    socket.onmessage=event=>{
      if(id!==requestId)return;
      const e=JSON.parse(event.data);
      if(e.type==='session.queue_done'){
        send({type:'session.init',payload:agentSettings||conversation(options,language())});
      }else if(e.type==='session.created'){
        clearTimeout(guard);
        if(agent){
          if(!e.session_config?.fc_duplex || !e.session_id){endCall('Tools are unavailable for this call.');return;}
          agent.session=e.session_id;
        }
        joined(id).catch(()=>{if(id===requestId)endCall('The microphone or camera could not start.');});
      }else handle(e);
    };
    socket.onclose=ev=>{
      if(id!==requestId)return;
      if(closing){endCall('Call ended.');return;}
      endCall(ev.code===1013?'The worker is busy.':'The connection closed.');
    };
  }catch(e){
    if(id===requestId){
      endCall(e.message || 'Could not connect.');
    }
  }
}
$('start').onclick=()=>connected?hangUp():begin();
function submit(text,cameraQuestion=false){
  if(!text.trim() || starting || closing)return;
  text=text.trim();
  if(new TextEncoder().encode(text).length>256 || text.includes('\0')){
    toast('Split your message into shorter sentences.');return;
  }
  if(!connected){begin(text,cameraQuestion);return;}
  if(generating||speaking)interrupt();
  queueMessage(text);
}
function fitDraft(){
  const el=$('input');el.style.height='auto';el.style.height=el.scrollHeight+'px';
}
function sizeInput(){
  fitDraft();
  $('send').disabled=!$('input').value.trim()||starting||closing;
}
$('composer').onsubmit=e=>{e.preventDefault();submit($('input').value);};
$('input').onkeydown=ev=>{
  if(ev.key==='Enter'&&!ev.shiftKey&&!ev.isComposing){ev.preventDefault();submit($('input').value);}
};
$('input').oninput=sizeInput;
$('ideas').querySelectorAll('button').forEach((el,i)=>el.onclick=async()=>{
  if(connected && i===0 && !cam)await toggle('cam');
  submit(el.dataset.ask,i===0);
});
window.addEventListener('pagehide',()=>{if(connected||starting)endCall();});
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden){if(connected)primeAudio();else refreshStatus();}
});
setVoice();
refreshStatus();
setInterval(()=>{if(!document.hidden)refreshStatus();},11000);

// A small procedural voice visualizer, rendered locally. The camera replaces it in video mode.
const art=$('orb'), ink=art.getContext('2d',{alpha:true});
const motion=matchMedia('(prefers-reduced-motion: reduce)');
let lastDraw=-1, animateAgain=true, pulse=0;

// Both splitter positions are local to the current browser tab.
function setupSplits(){
  const area=document.querySelector('main');
  const mobile=matchMedia('(max-width:795px),(max-aspect-ratio:4/5)');
  const handles=[];
  function pinned(){
    return [feed,$('activity')].filter(e=>e.clientHeight && e.scrollHeight-e.scrollTop-e.clientHeight<60);
  }
  function scrollEnd(tail){for(const e of tail)e.scrollTop=e.scrollHeight;}
  function renderSplits(){
    if(!mobile.matches) for(const resize of handles)resize();
  }
  function split(id,axis,minimum,other,initial){
    const handle=$(id), across=axis==='width';
    const name='--call-'+axis, key='mini.xe.'+axis;
    let ratio=Number(sessionStorage.getItem(key)) || initial;
    function geometry(){
      // Measure the shared grid gap even when the lower pane is closed.
      const gap=$('width-split').offsetWidth;
      const length=(across?area.clientWidth:area.clientHeight)-gap;
      return {length, min:minimum/length, max:1-other/length};
    }
    function render(value=ratio){
      const {length,min,max}=geometry();
      if(length<=0 || min>max)return;
      const clamped=Math.max(min,Math.min(max,value));
      const pixels=Math.round(length*clamped);
      const extent=pixels+'px';
      if(area.style.getPropertyValue(name)!==extent){
        const tail=pinned();
        area.style.setProperty(name,extent);
        if(across && $('input').value)fitDraft();
        scrollEnd(tail);
      }
      handle.setAttribute('aria-valuemin',Math.round(min*100));
      handle.setAttribute('aria-valuemax',Math.round(max*100));
      handle.setAttribute('aria-valuenow',Math.round(clamped*100));
      handle.setAttribute('aria-valuetext',pixels+' pixels');
      if(value!==ratio)ratio=clamped;
    }
    handles.push(render);
    function save(){sessionStorage.setItem(key,String(ratio));}
    handle.addEventListener('keydown',e=>{
      const {length,min,max}=geometry();
      const position=Math.max(min,Math.min(max,ratio));
      const step=(e.shiftKey?64:16)/length;
      const back=across?'ArrowLeft':'ArrowUp', forward=across?'ArrowRight':'ArrowDown';
      if(e.key===back)render(position-step);
      else if(e.key===forward)render(position+step);
      else if(e.key==='Home')render(min);
      else if(e.key==='End')render(max);
      else if(e.key==='Enter')render(initial);
      else return;
      e.preventDefault();save();
    });
    handle.addEventListener('dblclick',()=>{render(initial);save();});
    handle.addEventListener('pointerdown',e=>{
      if(!e.isPrimary || e.button!==0)return;
      handle.setPointerCapture(e.pointerId);
      handle.classList.add('dragging');
    });
    handle.addEventListener('pointermove',e=>{
      if(!handle.hasPointerCapture(e.pointerId))return;
      const rect=area.getBoundingClientRect();
      const distance=across?e.clientX-rect.left:e.clientY-rect.top;
      const grip=across?handle.offsetWidth:handle.offsetHeight;
      render((distance-grip/2)/geometry().length);
    });
    handle.addEventListener('lostpointercapture',()=>{
      handle.classList.remove('dragging');save();
    });
  }
  split('width-split','width',355,322,.59);
  split('height-split','height',260,162,.605);
  new ResizeObserver(renderSplits).observe(area);
  mobile.addEventListener('change',renderSplits);
  renderSplits();
}
setupSplits();

// Redraw before the resized surface is painted. A recording should never
// contain a frame with the previous canvas stretched across the new pane.
new ResizeObserver(()=>{animateAgain=true;paintOrb(performance.now());}).observe(art);
function draw(now){
  requestAnimationFrame(draw);
  paintOrb(now);
}
function paintOrb(now){
  if(document.hidden || stage.classList.contains('has-camera')){animateAgain=true;return;}
  if(!animateAgain && (motion.matches || now-lastDraw<42))return;
  animateAgain=false;lastDraw=now;
  const w=art.clientWidth,h=art.clientHeight,d=Math.min(2,window.devicePixelRatio || 1);
  if(art.width!==Math.round(w*d)||art.height!==Math.round(h*d)){
    art.width=Math.round(w*d);art.height=Math.round(h*d);
  }
  if(!w || !h)return;
  const compact=h<475;
  const r=Math.min(w*.235,h*(compact?.153:.18),192);
  const t=motion.matches?0:now/2850;
  pulse=pulse*.8+.2*(speaking?.7+Math.sin(t*35)*.2:Math.min(level*5,1.1));
  ink.setTransform(d,0,0,d,0,0);
  ink.clearRect(0,0,w,h);
  ink.translate(w*.5,h*(compact?.353:.395));
  ink.scale(r,r);
  const bloom=(x,y,radius,stops)=>{
    const g=ink.createRadialGradient(x,y,0,x,y,radius);
    stops.forEach(([at,c])=>g.addColorStop(at,c));
    ink.fillStyle=g;ink.fillRect(x-radius,y-radius,2*radius,2*radius);
  };
  bloom(-.18,-.12,1.96,[[0,'#1adcbc2b'],[.56,'#13b99f11'],[1,'#13b99f00']]);
  bloom(.54,.42,1.45,[[0,'#1695ad30'],[1,'#1695ad00']]);
  ink.lineWidth=.85/r;
  for(let k=0;k<3;k++){
    ink.strokeStyle=['#a0e3ff11','#a0e3ff0b','#a0e3ff06'][k];
    ink.beginPath();ink.arc(0,0,1.26+k*.245,0,Math.PI*2);ink.stroke();
  }
  const color=ink.createLinearGradient(-.64,-.91,.73,.92);
  const colors=['#a7f9db','#3ae2bb','#1bc5b7','#20aaca','#7adef0'];
  [0,.24,.52,.76,1].forEach((at,i)=>color.addColorStop(at,colors[i]));
  ink.globalCompositeOperation='lighter';
  ink.strokeStyle=color;
  const count=compact?62:87;
  for(let i=0;i<count;i++){
    const u=i/(count-1), q=u*2-1;
    ink.lineWidth=(.63+.31*Math.cos(u*6.28))/r;
    ink.globalAlpha=.22+.26*Math.pow(Math.sin(Math.PI*u),2);
    ink.beginPath();
    for(let n=0;n<=200;n++){
      const a=n*Math.PI/100, v=a+t*.32;
      const rad=.814+.08*Math.sin(3*v+u*2.7+t*.4)+.065*Math.cos(2*v-u*4-t*.66)
        +q*.111+.035*Math.cos(5*a-u*3+t)+.07*pulse*Math.sin(a*7-t*24+u*5);
      const x=rad*Math.cos(a)+.11*Math.sin(2*a+u*5+t);
      const y=rad*Math.sin(a)+.17*Math.sin(a*2+u*4-t*.85)-q*.12;
      if(n===0)ink.moveTo(x,y);else ink.lineTo(x,y);
    }
    ink.closePath();ink.stroke();
  }
  for(let j=0;j<52;j++){
    const u=j/51;
    ink.beginPath();ink.globalAlpha=.13+.12*u;ink.lineWidth=.65/r;
    for(let n=0;n<=140;n++){
      const a=n*Math.PI/70;
      const x=.86*Math.cos(a)+.1*Math.sin(a*3+u*4-t);
      const y=.43*Math.sin(a)*(1+Math.sin(u*2.9+t*.62))+.22*Math.sin(2*a+u*4+t*.86);
      const rot=.62*Math.sin(t*.53)-.64;
      const px=x*Math.cos(rot)-y*Math.sin(rot),py=x*Math.sin(rot)+y*Math.cos(rot);
      if(!n)ink.moveTo(px,py);else ink.lineTo(px,py);
    }
    ink.closePath();ink.stroke();
  }
  ink.globalAlpha=1;
  ink.globalCompositeOperation='source-over';
}
requestAnimationFrame(draw);
