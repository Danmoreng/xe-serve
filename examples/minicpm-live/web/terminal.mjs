// SPDX-License-Identifier: Apache-2.0
// A read-only view of agent events. It has no input path into the guest.
const $=id=>document.getElementById(id);
const labels={linux_shell:'Shell',get_weather:'Weather',get_news:'News',web_search:'Web search',
  fetch_url:'Open page',show_note:'Save note',read_notes:'Read notes'};
const timeFormat=new Intl.DateTimeFormat('en-GB',{hour:'2-digit',minute:'2-digit',second:'2-digit'});
const panel=$('workspace'),activity=$('activity'),log=$('trace-log'),toggle=$('terminal-toggle');

export function makeTerminal({icon}){
  let zoom=false,last=null,retained=0,active=false,owner=null,enabled=false,supported=false;
  const maxChars=65536;
  const nearBottom=()=>activity.scrollHeight-activity.scrollTop-activity.clientHeight<60;
  const scrollEnd=()=>{activity.scrollTop=activity.scrollHeight;};
  function layout(){
    const modal=zoom && !panel.hidden;
    $('app').classList.toggle('docked',!panel.hidden && !zoom);
    panel.classList.toggle('maximized',modal);
    for(const node of document.querySelectorAll('header,#stage,#chat,.divider-handle'))node.inert=modal;
    if(modal){
      panel.setAttribute('role','dialog');
      panel.setAttribute('aria-modal','true');
      if(!panel.contains(document.activeElement))$('terminal-expand').focus({preventScroll:true});
    }else{
      panel.removeAttribute('role');
      panel.removeAttribute('aria-modal');
    }
  }
  function status(){
    const state=$('trace-state');
    const live=!!owner && !owner.dead;
    const label=active?'Running':live?(owner.web?'Web enabled':'Local only'):enabled?'Idle':'Off';
    if(state.textContent!==label)state.textContent=label;
    state.dataset.mode=active?'running':live?(owner.web?'web':'local'):'idle';
    toggle.classList.toggle('running',active);
    $('trace-clear').disabled=active || !log.childElementCount;
    const hint=!supported?'Linux needs a browser with JSPI and local storage.':
      !enabled?'Enable Linux in Settings before your next call.':
      live?'Ask MiniCPM to save a note or list your files.':
      'MiniCPM’s commands and their output will appear here.';
    if($('trace-hint').textContent!==hint)$('trace-hint').textContent=hint;
  }
  function update(settings){
    ({enabled,supported}=settings);
    status();
  }
  function attach(next){
    if(next===owner)return;
    if(active)append({kind:'done',text:'cancelled'});
    owner=next;
    const version=owner?.info?.split('\n')[1];
    $('kernel').textContent='Unkernel · Alpine Linux'+(version?' '+version:'');
    status();
  }
  function observe(source,event){
    if(owner!==source)return;
    if(event.channel==='trace')append(event);
    else if(event.channel==='stopped')attach(null);
  }
  function clear(){
    log.replaceChildren();last=null;retained=0;active=false;
    $('trace-empty').hidden=false;
    status();
  }
  function append({kind,tool,text='',when=Date.now()}){
    const pinned=nearBottom();
    if(kind==='start'){
      $('trace-empty').hidden=true;
      const row=document.createElement('div'), tag=document.createElement('div');
      row.className='command';tag.className='trace-tag';
      const clock=document.createElement('time'), result=document.createElement('span');
      clock.textContent=timeFormat.format(new Date(when));result.className='result';result.textContent='Running…';
      tag.append(clock,labels[tool]||'Tool',result);
      row.append(tag);log.append(row);last={row,result,line:null};active=true;status();
    }else if(!last){
      // A reset may discard the start of a command. Ignore its trailing events.
      return;
    }else if(kind==='done'){
      last.result.classList.toggle('failed',text!=='0');
      last.result.textContent=text==='error'?'Error':text==='cancelled'?'Cancelled':'Exit '+text;
      last=null;active=false;status();
    }else{
      const type=kind==='command'?'cmd':kind;
      if(type==='cmd'||!last.line||!last.line.classList.contains(type)){
        last.line=document.createElement('div');last.line.className='trace-line '+type;
        last.row.append(last.line);
      }
      last.line.append(document.createTextNode(text));
      retained+=text.length;
      last.row.dataset.count=String(Number(last.row.dataset.count||'0')+text.length);
    }
    while(log.children.length>1 && (retained>maxChars||log.children.length>90)){
      retained-=Number(log.firstElementChild.dataset.count||'0');
      log.firstElementChild.remove();
    }
    if(pinned && !panel.hidden)scrollEnd();
  }
  function setZoom(on){
    const pinned=nearBottom();
    zoom=on;
    const button=$('terminal-expand');
    icon(button,zoom?'collapse':'expand');
    button.title=zoom?'Restore terminal':'Expand terminal';
    button.setAttribute('aria-label',button.title);
    layout();
    if(pinned && !panel.hidden)scrollEnd();
  }
  function show(visible){
    panel.hidden=!visible;
    toggle.setAttribute('aria-expanded',String(visible));
    toggle.title=visible?'Hide terminal':'Show terminal';
    toggle.lastElementChild.textContent=toggle.title;
    toggle.setAttribute('aria-label',toggle.title);
    if(!visible){setZoom(false);toggle.focus({preventScroll:true});return;}
    status();layout();scrollEnd();
  }
  $('terminal-expand').onclick=()=>setZoom(!zoom);
  $('trace-clear').onclick=clear;
  document.addEventListener('keydown',e=>{
    if(e.key!=='Escape'||!zoom||e.defaultPrevented||document.querySelector('dialog[open]'))return;
    e.preventDefault();
    setZoom(false);
    $('terminal-expand').focus({preventScroll:true});
  });
  return {observe,attach,clear,update,show};
}
