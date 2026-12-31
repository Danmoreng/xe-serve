// SPDX-License-Identifier: Apache-2.0
// Linux runs in this dedicated browser worker. Only fixed app assets enter
// via fetch. The guest has an OPFS disk and no host mounts, host commands,
// browser file handles, camera, microphone, shared memory or credentials.
import { createKernel, BaseDisk, wispBackend } from './vendor/web.mjs';
import { readPage, readFeed } from './page-reader.mjs';

let vm, online=false, pending, stop=false, depth=0, queue=Promise.resolve();
const diskName='minicpm-live-personal';
const home='/data/work';
const digest = bytes => Array.from(new Uint8Array(bytes), x=>x.toString(16).padStart(2,'0')).join('');

async function asset(file,hash){
  const res=await fetch('./vendor/'+file,{credentials:'omit',redirect:'error',signal:AbortSignal.timeout(15000)});
  if(!res.ok)throw Error('Could not download the Linux image.');
  const bytes=new Uint8Array(await res.arrayBuffer());
  if(digest(await crypto.subtle.digest('SHA-256',bytes))!==hash)throw Error('The Linux image failed its integrity check.');
  return bytes;
}
async function system(script,input){
  // No model or web data is ever concatenated into a root command.
  const result=await vm.exec('/bin/sh',['-ec',script],{
    user:'root',cwd:'/',input,signal:AbortSignal.timeout(13000),maxBuffer:8192,
  });
  if(result.exitCode!==0)throw Error('Linux setup failed. '+result.stderr.slice(-300));
  return result.stdout.trim();
}
async function flush(){
  if(!await vm.sync({timeout:4000}))throw Error('The browser did not confirm that your files were saved.');
}
async function boot(grant){
  if(vm || stop)throw Error('Linux is already running.');
  if(!self.isSecureContext || !navigator.storage?.getDirectory ||
     typeof WebAssembly.Suspending!=='function' || typeof WebAssembly.promising!=='function')
    throw Error('Linux requires a browser with JSPI and local storage.');
  const imageHash='562fe5903b78ff621cb06ba89c16a07a62eb951fbbad3a2873975a09541c28bc';
  const image=await asset('alpine.erofs',imageHash);
  const distro=new BaseDisk({
    size:image.byteLength,identity:imageHash,
    read(offset,len){return image.subarray(offset,offset+len)}
  });
  if(grant!=='' && !/^[0-9a-f]{48}$/.test(grant))throw Error('Invalid web access grant.');
  online=!!grant;
  const path=(self.location.protocol==='https:'?'wss://':'ws://')+self.location.host+'/live/wisp/'+grant;
  const net=online?wispBackend(path):undefined;
  try{
    vm=await createKernel({
      worker:false, memoryMiB:256, distro, net,
      disks:[{kind:'data',template:'bundled',backend:'opfs',name:diskName}],
    });
  }catch(e){
    if(/in use|another (worker|tab)|DiskInUse/i.test(String(e)))
      throw Error('Linux is open in another tab. End the call there first.');
    throw Error('Could not start Linux in this browser. '+String(e).slice(0,200));
  }
  // Alpine's bundled account can use doas. Use a distinct uid without
  // supplementary groups for all assistant and workspace operations.
  const install=await system([
    'mountpoint -q /data',
    'test ! -L /data/work',
    'mkdir -p /data/work',
    'if ! id agent >/dev/null 2>&1; then adduser -D -H -u 1001 -h /data/work -s /bin/sh agent; fi',
    'test "$(id -u agent)" = 1001',
    'chown 1001:1001 /data/work',
    'chmod 0700 /data/work',
    'if [ ! -x /usr/bin/curl ]; then echo needcurl; fi'
  ].join('\n'));
  if(online && install==='needcurl'){
    const hash=await fetch('./vendor/curl-alpine.tar.sha256',{
      credentials:'omit',redirect:'error',signal:AbortSignal.timeout(5000)
    });
    if(!hash.ok)throw Error('Missing curl bundle. Run npm run setup:web.');
    const packages=await asset('curl-alpine.tar',(await hash.text()).trim());
    await system('cd "$(mktemp -d /run/curl.XXXXXX)"\ntar xf -\napk --no-network --repositories-file /dev/null add ./*.apk',packages);
  }
  const info=await system('uname -srmo; cat /etc/alpine-release'+(online?'; /usr/bin/curl --version | head -n 1':''));
  if(online && !info.includes('curl '))throw Error('The Linux guest is missing curl.');
  await flush();
  return {info,online};
}

const baseEnv={PATH:'/usr/bin:/bin:/usr/sbin:/sbin',HOME:home,LANG:'C.UTF-8'};
const emit=(channel,payload={})=>postMessage({channel,...payload});
function eventText(text){
  return String(text).replace(/\x1b\[[0-?]*[ -/]*[@-~]/g,'').replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g,'');
}
let traceName='';
function trace(kind,text){
  if(traceName)emit('trace',{kind,tool:traceName,text:eventText(text).slice(0,4800)});
}
function shellArg(s){
  if(/^[a-zA-Z0-9+_.,:/@=-]+$/.test(s))return s;
  return "'"+s.replaceAll("'","'\\''")+"'";
}
// Use pipes for model commands. This preserves stdout/stderr and the
// existing byte and time limits while revealing output before the exit.
async function streamedShell(argv,opts,maxBuffer,page=null){
  const child=await vm.spawn('/bin/sh',argv,{...opts,pty:false});
  const signal=opts.signal;
  let failure;
  const abort=()=>{
    try{child.kill('SIGKILL')}catch{}
    void child.close().catch(()=>{});
  };
  child.ended.catch(()=>{});
  const collect=async(stream,kind)=>{
    const reader=stream.getReader(),decoder=new TextDecoder();
    let result='',count=0,display='',timer;
    const show=()=>{clearTimeout(timer);timer=null;if(display&&!page)trace(kind,display);display='';};
    try{
      while(!failure && !signal.aborted){
        const {done,value}=await reader.read();
        if(done)break;
        if(page && kind==='out'){
          try{
            if(page.write(value))continue;
            failure=Object.assign(new Error('Page excerpt'),{code:'EXCERPT'});
          }catch(e){failure=e;}
          abort();break;
        }
        count+=value.length;
        if(count>maxBuffer){
          failure=Object.assign(new Error('Output too large.'),{code:'ENOBUFS'});abort();break;
        }
        const text=decoder.decode(value,{stream:true});
        result+=text;display+=text;
        while(display.length>=4096){if(!page)trace(kind,display.slice(0,4096));display=display.slice(4096);}
        if(!timer)timer=setTimeout(show,32);
      }
      const rest=decoder.decode();
      display+=rest;
      return result+rest;
    }finally{show();reader.releaseLock();}
  };
  if(signal.aborted)abort();
  signal.addEventListener('abort',abort,{once:true});
  try{
    const [stdout,stderr,end]=await Promise.all([
      collect(child.stdout,'out'),collect(child.stderr,'err'),child.ended,
      child.stdin.close().catch(e=>{if(e.code!=='EPIPE')throw e;}),
    ]);
    if(failure)throw failure;
    if(end.type==='lost'||end.type==='closed')throw Error('Shell session ended.');
    return {stdout,stderr,exitCode:end.type==='exit'?end.code:128+(end.signal??0)};
  }catch(e){
    if(signal.aborted)throw Object.assign(new Error('Timed out or cancelled'),{code:'ABORTED'});
    if(failure?.code==='EXCERPT')return {exitCode:63,stderr:''};
    throw failure||e;
  }finally{
    signal.removeEventListener('abort',abort);
    await child.close().catch(()=>{});
  }
}

// No agent jobs survive a tool, even after timeout or too much output.
async function runGuest(args, {input='',maxBuffer=16384,timeout=6500,encoding='utf8',page=null}={}){
  const signal=AbortSignal.any([AbortSignal.timeout(timeout),pending.signal]);
  const limits='umask 077; ulimit -c 0; ulimit -f 8192; ulimit -n 64; ulimit -u 32; ulimit -t 5; ulimit -v 131072; '+
    'exec /bin/setpriv --no-new-privs "$@"';
  const argv=['-ec',limits,'agent',...args];
  const options={user:'agent',cwd:home,env:baseEnv,signal};
  trace('command',traceName==='linux_shell'?args[2]:args.map(shellArg).join(' '));
  if(traceName==='linux_shell'||page)return streamedShell(argv,options,maxBuffer,page);
  const result=await vm.exec('/bin/sh',argv,{...options,input,maxBuffer,encoding});
  if(traceName && result.stderr)trace('err',result.stderr);
  if(traceName && args[0]==='/usr/bin/curl' && !result.exitCode)
    trace('transfer',new URL(args.at(-1)).hostname+' · '+new TextEncoder().encode(result.stdout).byteLength.toLocaleString('en-US')+' bytes');
  return result;
}
const trimOutput=text=>text.replace(/[\x00-\x08\x0b-\x1f\x7f]/g,'').trim().slice(0,6000);
function textArg(args,name,max){
  if(!args || Object.keys(args).length!==1 || typeof args[name]!=='string' ||
      !args[name].trim() || Array.from(args[name]).length>max || args[name].includes('\0'))
    throw Error('Invalid arguments');
  return args[name];
}
function entities(text){
  return text.replace(/&(?:#(?:x[0-9a-f]{1,6}|[0-9]{1,7})|amp|lt|gt|quot|apos|nbsp);/gi, value=>{
    const code=value.slice(1,-1).toLowerCase();
    if(code.startsWith('#')){
      const cp=Number(code.startsWith('#x')?'0x'+code.slice(2):code.slice(1));
      return cp>0 && cp<=0x10ffff?String.fromCodePoint(cp):'';
    }
    return ({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:' '})[code]||'';
  });
}
function plaintext(html){
  return trimOutput(entities(html.replace(/<(script|style|noscript)\b[^>]*>[\s\S]*?<\/\1\s*>/gi,' ')
    .replace(/<[^>]{0,4000}>/g,' ')).replace(/\s+/gu,' '));
}
function safeUrl(value){
  const u=new URL(value);
  if(u.protocol!=='https:' || u.port || u.username || u.password || !u.hostname.includes('.') ||
     u.hostname.length>253 || /^\d+(?:\.\d+){3}$/.test(u.hostname) || u.hostname.includes(':'))
    throw Error('Only public HTTPS names are supported');
  return u.href;
}
// IDs are local to this conversation. The decoder only needs to copy r1,
// r2, etc., rather than regenerate long provider-specific URLs.
const sources=new Map();
let sourceNumber=0;
function searchResult(hits,provider){
  const summaries=[];
  for(const item of hits){
    const ref=remember(item.url);
    item.ref=ref;
    const site=new URL(item.url).hostname.replace(/^www\./,'').slice(0,33);
    const summary=(item.summary||item.title||'').slice(0,95);
    summaries.push(ref+' '+site+' '+summary);
  }
  return {text:provider+'\n'+hits.map(h=>h.title+' — '+(h.summary||'')).join('\n'),
    modelText:'Open with fetch_url(url="r1") using the IDs below.\n'.replace('r1',hits[0].ref)+summaries.join('\n'),links:hits};
}
function sourceURL(value){
  const key=value.trim().toLowerCase().replace(/^#?(\d+)$/,'r$1');
  if(sources.has(key))return sources.get(key);
  if(/^r\d+$/.test(key))throw Error('Unknown or expired result ID. Search again.');
  return safeUrl(value);
}
function available(){
  const hints=Array.from(sources).slice(-3).map(([k,url])=>k+' '+new URL(url).hostname);
  return hints.length?' Saved results: '+hints.join(', ')+'.':'';
}

// Open-Meteo's local calendar dates are authoritative. In particular,
// tomorrow is not computed from UTC or from the microphone computer.
const conditions=new Map([
  [0,'clear'],[1,'mainly clear'],[2,'partly cloudy'],[3,'overcast'],[45,'fog'],[48,'rime fog'],
  [51,'light drizzle'],[53,'drizzle'],[55,'dense drizzle'],[56,'freezing drizzle'],[57,'freezing drizzle'],
  [61,'light rain'],[63,'rain'],[65,'heavy rain'],[66,'freezing rain'],[67,'heavy freezing rain'],
  [71,'light snow'],[73,'snow'],[75,'heavy snow'],[77,'snow grains'],[80,'light rain showers'],
  [81,'rain showers'],[82,'violent rain showers'],[85,'snow showers'],[86,'heavy snow showers'],
  [95,'thunderstorms'],[96,'thunderstorms with hail'],[99,'thunderstorms with heavy hail']
]);
const prettyTemp=x=>Number.isFinite(x)?x+'°C':'unavailable';
function forecastIndex(day,dates){
  if(!day)return null;
  const word=day.toLowerCase().replace(/\s+/g,' ').trim();
  if(['today','heute','now','jetzt','current','0'].includes(word))return 0;
  if(['tomorrow','morgen','1'].includes(word))return 1;
  if(['day after tomorrow','the day after tomorrow','übermorgen','2'].includes(word))return 2;
  const position=dates.indexOf(word);
  if(position!==-1)return position;
  for(const lang of ['en','de']){
    const format=new Intl.DateTimeFormat(lang,{timeZone:'UTC',weekday:'long'});
    const index=dates.findIndex(d=>format.format(new Date(d+'T12:00Z')).toLowerCase()===word);
    if(index>=0)return index;
  }
  if(/^\d{4}-\d\d-\d\d$/.test(word))throw Error('Date outside this seven-day forecast.');
  return null;
}
function describeWeather(place,data,day,source){
  const d=data.daily,c=data.current,dates=d?.time;
  if(!c?.time || !Array.isArray(dates) || dates.length<3 || dates[0]!==c.time.slice(0,10) ||
     data.daily_units?.temperature_2m_max!=='°C' || data.daily_units?.precipitation_probability_max!=='%')
    throw Error('Open-Meteo returned incomplete data');
  const label=[place.name,place.admin1,place.country_code].filter(Boolean).join(', ');
  const index=forecastIndex(day,dates);
  const describe=i=>{
    const values=[(i===0?'Today ':i===1?'Tomorrow ':'')+dates[i],conditions.get(d.weather_code[i])||'',
      'low '+prettyTemp(d.temperature_2m_min[i]),'high '+prettyTemp(d.temperature_2m_max[i])];
    const add=(field,label,unit)=>{
      if(Number.isFinite(d[field]?.[i]))values.push(label+d[field][i]+unit);
    };
    add('precipitation_probability_max','peak precip. chance ','%');
    add('precipitation_sum','',' mm');
    add('wind_speed_10m_max','max wind ',' km/h');
    return values.filter(Boolean).join(', ');
  };
  const now='Now '+c.time.replace('T',' ')+' local, '+(conditions.get(c.weather_code)||'')+
    ', '+prettyTemp(c.temperature_2m)+', feels like '+prettyTemp(c.apparent_temperature)+
    (Number.isFinite(c.relative_humidity_2m)?', humidity '+c.relative_humidity_2m+'%':'')+
    (Number.isFinite(c.wind_speed_10m)?', wind '+c.wind_speed_10m+' km/h':'');
  const heading='Open-Meteo · '+label;
  const focus=index===null?[now,describe(0),describe(1)]:index===0?[now,describe(0)]:[describe(index),now];
  return {text:[heading,now,...dates.map((_,i)=>describe(i))].join('\n'),
    modelText:[heading,...focus].join('\n'),location:label,forecast:focus,
    report:{day:dates[index??0],low:d.temperature_2m_min[index??0],high:d.temperature_2m_max[index??0],
      wind:d.wind_speed_10m_max?.[index??0],chance:d.precipitation_probability_max?.[index??0],
      now:index===null||index===0?c.temperature_2m:null},
    links:[{title:'Weather data · Open-Meteo (CC BY 4.0)',url:source},
           {title:'Open-Meteo',url:'https://open-meteo.com/'}]};
}
async function weather(args){
  if(!args || Object.keys(args).some(k=>!['location','day'].includes(k)))throw Error('Expected location and optional day');
  const location=textArg({location:args.location},'location',100).trim();
  const day=args.day===undefined||args.day===''?'':textArg({day:args.day},'day',32);
  const parts=location.replace(/^(.+?)\s+(DE|Germany|Deutschland|Österreich|Austria|Schweiz|Switzerland|France|United Kingdom|United States)$/i,'$1, $2').split(/\s*,\s*/);
  const city=parts[0]?.trim();
  if(!city)throw Error('Please specify a city.');
  const lookup=new URL('https://geocoding-api.open-meteo.com/v1/search');
  lookup.search=new URLSearchParams({name:city,count:'8',language:'en',format:'json'});
  const data=JSON.parse(await get(lookup.href));
  const places=data.results||[];
  const region=parts.at(-1).toLowerCase();
  const names=new Intl.DisplayNames(['de'],{type:'region'});
  const place=parts.length<=1?places[0]:places.find(p=>
    [p.country_code,p.country,p.admin1,p.admin2,p.country_code?names.of(p.country_code):null]
      .some(x=>x && x.toLowerCase()===region));
  if(!place || !Number.isFinite(place.latitude) || !Number.isFinite(place.longitude))
    throw Error('City not found. Ask for the city name and country.');
  const url=new URL('https://api.open-meteo.com/v1/forecast');
  url.search=new URLSearchParams({latitude:String(place.latitude),longitude:String(place.longitude),
    current:'temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m,precipitation',
    daily:'weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max',
    timezone:'auto',forecast_days:'7'});
  return describeWeather(place,JSON.parse(await get(url.href)),day,url.href);
}

function curlArgs(){
  return ['/usr/bin/curl','-q','-fsSL','-4','--compressed','--proto','=https','--proto-redir','=https',
    '--max-redirs','3','--connect-timeout','4','--max-time','8',
    '--user-agent','MiniCPM-Live/1.0 (personal LAN voice assistant)'];
}
function transferError(result){
  if([6,7,35,56].includes(result.exitCode))return Error('HTTPS host unreachable. Check the address.'+available());
  if(result.exitCode===63)return Error('No readable content within the download limit.'+available());
  if(result.exitCode===28)return Error('HTTPS request timed out.'+available());
  return Error((trimOutput(result.stderr).slice(0,150)||'HTTPS request failed')+available());
}
async function get(url){
  if(!online)throw Error('Web access disabled');
  // Small, complete JSON or search responses. Never parse truncated data.
  const bytes=524288;
  const r=await runGuest([...curlArgs(),'--max-filesize',String(bytes),'--url',safeUrl(url)],
    {timeout:9300,maxBuffer:bytes});
  if(r.exitCode!==0)throw transferError(r);
  return r.stdout;
}
function remember(url){
  const ref='r'+(++sourceNumber);
  if(sources.size>=48)sources.delete(sources.keys().next().value);
  sources.set(ref,url);
  return ref;
}
function concise(text,n){
  if(text.length<=n)return text;
  const piece=text.slice(0,n);
  const end=piece.lastIndexOf(' ');
  return piece.slice(0,end>.64*n?end:n)+'…';
}
async function fetchPage(url){
  if(!online)throw Error('Web access disabled');
  const page=readPage(url);
  // Wisp caps encrypted traffic independently. Stream decompressed bytes
  // into a bounded parser instead of retaining the entire page in vm.exec.
  const r=await runGuest([...curlArgs(),'--write-out',String.raw`%{stderr}\nXE-TEXT\t%{content_type}\t%{url_effective}`,
    '--url',safeUrl(url)],{page,timeout:10500,maxBuffer:8192});
  const [diagnostic,metadata]=r.stderr.split('\nXE-TEXT\t');
  const [mime,actual]=metadata?.split('\t')||[];
  const partial=r.exitCode!==0;
  if(partial && (!page.size || ![18,23,28,56,63].includes(r.exitCode)))
    throw transferError({...r,stderr:diagnostic});
  const source=actual?safeUrl(actual):url;
  const result=page.finish({url:source,mime,partial});
  const links=[{title:result.heading||new URL(source).hostname,url:source}];
  trace('transfer',new URL(source).hostname+' · '+page.size.toLocaleString('en-US')+' bytes read'+
    (result.partial?' · excerpt':''));
  if(result.list.length){
    const headlines=[];
    for(const entry of result.list){
      let ref='';
      if(entry.url && entry.url!==source){
        ref=remember(entry.url);
        links.push({...entry,ref});
      }
      headlines.push((ref?ref+' ':'')+concise(entry.title,115));
    }
    result.modelText=result.source+' headlines\n'+headlines.slice(0,4).join('\n');
  }
  return {text:result.text,modelText:result.modelText,partial:result.partial,links};
}
async function search(query){
  let body='',primaryError;
  try{
    body=await get('https://html.duckduckgo.com/html/?q='+encodeURIComponent(query).replace(/%20/g,'+'));
  }catch(e){
    if(pending.signal.aborted)throw e;
    primaryError=e;
  }
  const hits=[];
  for(const match of body.matchAll(/<a\b([^>]{1,4096})>([\s\S]{1,6000}?)<\/a>/ig)){
    const attrs=match[1];
    if(/class="result__a"/.test(attrs)){
      let url;
      try{
        const link=new URL(entities(/href="([^"]+)"/.exec(attrs)?.[1]||''),'https://duckduckgo.com');
        url=safeUrl(link.searchParams.get('uddg')||link.href);
      }catch{continue}
      if(hits.length>=3)break;
      hits.push({title:plaintext(match[2]).slice(0,140),url});
    }else if(/class="result__snippet"/.test(attrs) && hits.length){
      hits.at(-1).summary=plaintext(match[2]).slice(0,380);
    }
  }
  if(hits.length)return searchResult(hits,'DuckDuckGo');
  // A restricted or unavailable HTML search is not a successful lookup.
  // Use the documented public MediaWiki search API and label this source.
  const wiki=JSON.parse(await get('https://en.wikipedia.org/w/rest.php/v1/search/page?q='+encodeURIComponent(query)+'&limit=3'));
  for(const p of wiki.pages??[]){
    if(p.key && p.title)hits.push({title:p.title,url:'https://en.wikipedia.org/wiki/'+encodeURIComponent(p.key),
      summary:plaintext(String(p.excerpt||'')).slice(0,380)});
  }
  if(!hits.length)throw primaryError||Error('No web results');
  return searchResult(hits,'Wikipedia');
}
// Public publisher feeds need no account, token or personal query. Other
// regions, topics, source-specific and archive searches use the normal tools.
const press={
  us:[['CBS','https://www.cbsnews.com/latest/rss/us/'],
      ['BBC','https://feeds.bbci.co.uk/news/world/us_and_canada/rss.xml']],
  world:[['BBC','https://feeds.bbci.co.uk/news/world/rss.xml'],
         ['CBS','https://www.cbsnews.com/latest/rss/world/']],
  de:[['Tagesschau','https://www.tagesschau.de/infoservices/alle-meldungen-100~rss2.xml']],
};
async function news(args){
  if(!online)throw Error('Web access disabled');
  if(!args||Object.keys(args).some(k=>!['edition','days'].includes(k)))throw Error('Expected edition and optional days');
  const requested=textArg({edition:args.edition},'edition',64).trim().toLowerCase().replaceAll('.','');
  const days=args.days??7;
  if(!Number.isInteger(days)||days<1||days>7)throw Error('Choose a maximum age from 1 to 7 days.');
  const edition=/^(us|usa|united states( of america)?|america|american|vereinigte staaten)( news)?$/.test(requested)?'us':
    /^(de|germany|german|deutschland|tagesschau)( news)?$/.test(requested)?'de':
    /^(world|welt|global|international|worldwide|general|top)( news)?$/.test(requested)?'world':'';
  if(!edition)throw Error('No matching edition. Use web_search for a specific topic or country.');
  const now=Date.now();
  const feeds=[];
  for(const [name,url] of press[edition]){
    try{
      const items=readFeed(await get(url),name,days,now);
      if(items.length)feeds.push(items);
    }catch(error){
      if(pending.signal.aborted)throw error;
      trace('err',name+' · '+String(error.message||error).slice(0,120));
    }
  }
  if(!feeds.length)throw Error('No recent dated headlines available in these feeds.');
  const seen=new Set(),words=[],hits=[];
  for(let i=0;i<80&&hits.length<6;i++)for(const feed of feeds){
    const row=feed[i];if(!row||hits.length>=6)continue;
    const tokens=new Set(row.title.toLowerCase().match(/[\p{Letter}\p{Number}]{4,}/gu)||[]);
    if(seen.has(row.url)||words.some(set=>tokens.size>=3 && [...tokens].filter(t=>set.has(t)).length>=.6*tokens.size))continue;
    seen.add(row.url);words.push(tokens);
    row.ref=remember(row.url);
    hits.push(row);
  }
  const header=({us:'US',world:'World',de:'German'})[edition]+' edition · last '+days+' day'+(days>1?'s':'');
  const line=h=>h.ref+' '+h.source+' '+h.day+' '+concise(h.title,108);
  return {text:header+'\n\n'+hits.map(h=>line(h)+(h.summary?'\n'+h.summary:'')).join('\n\n'),
    modelText:header+'\n'+hits.slice(0,3).map(line).join('\n'),
    links:hits.map(h=>({url:h.url,ref:h.ref,title:h.source+' · '+h.day+' · '+h.title}))};
}

async function operate(name,args){
  if(name==='show_note'){
    const text=textArg(args,'text',2000);
    const r=await runGuest(['/bin/sh','-ec','test ! -L notes.txt; cat >> notes.txt'],{input:text+'\n'});
    if(r.exitCode!==0)throw Error('Could not write notes.txt');
    return {text:'Saved in notes.txt',detail:text};
  }
  if(name==='read_notes'){
    if(Object.keys(args).length)throw Error('Unexpected arguments');
    const r=await runGuest(['/bin/sh','-c','if test -f notes.txt; then tail -c 4096 notes.txt; fi']);
    if(r.exitCode!==0)throw Error('Could not read notes.txt');
    return {text:trimOutput(r.stdout)||'No notes yet'};
  }
  if(name==='linux_shell'){
    const cmd=textArg(args,'command',900);
    const r=await runGuest(['/bin/sh','-c',cmd],{timeout:10500});
    const text=trimOutput([r.stdout,r.stderr].filter(Boolean).join('\n'));
    return {text:text||(r.exitCode===0?'Done':'Command failed'),exitCode:r.exitCode??-1};
  }
  if(name==='get_weather' && online)return weather(args);
  if(name==='get_news' && online)return news(args);
  if(name==='web_search' && online)return search(textArg(args,'query',240));
  if(name==='fetch_url' && online){
    const url=sourceURL(textArg(args,'url',700));
    return fetchPage(url);
  }
  if(name==='files'){
    const r=await runGuest(['/bin/sh','-ec',
      'for file in ./*; do if test -f "$file" && ! test -L "$file"; then printf "%s\\0" "$file"; fi; done']);
    if(r.exitCode!==0)throw Error('Could not read the workspace files.');
    return {files:r.stdout.split('\0').map(f=>f.slice(2)).filter(f=>/^[^/\x00-\x1f]{1,200}$/u.test(f)).slice(0,100)};
  }
  if(name==='download'){
    const file=textArg(args,'file',200);
    if(!/^[^./\x00-\x1f][^/\x00-\x1f]*$/u.test(file))throw Error('Invalid file name.');
    const r=await runGuest(['/bin/sh','-ec','test -f "$1" && test ! -L "$1" && exec /bin/cat "$1"','read','./'+file],
      {maxBuffer:4*1024*1024,encoding:'buffer'});
    if(r.exitCode!==0)throw Error('This file is no longer available.');
    return {bytes:r.stdout};
  }
  throw Error('Tool not allowed');
}
async function run(msg){
  if(msg.name==='boot')return boot(msg.grant);
  if(!vm || stop)throw Error('Linux is not running.');
  if(msg.name==='stop'){
    stop=true;
    try{await flush()}finally{await vm.stop()}
    return {};
  }
  pending=new AbortController();
  traceName=['linux_shell','show_note','read_notes','fetch_url','get_weather','get_news','web_search'].includes(msg.name)?msg.name:'';
  trace('start','');
  let result;
  try{
    result=await operate(msg.name,msg.args);
    if(traceName!=='linux_shell' && result.text)trace('out',result.modelText||result.text);
    return result;
  }catch(e){
    trace('err',String(e.message||e).slice(0,340));
    throw e;
  }finally{
    pending=null;
    // This is a fixed command executed as root *inside the guest*. Only
    // terminate processes of the dedicated unprivileged guest account.
    try{
      await system('/usr/bin/pkill -KILL -u 1001 || test "$?" -eq 1');
      await flush();
      trace('done',result?String(result.exitCode??0):'error');
    }catch(e){trace('done','error');throw e}
    finally{traceName='';}
  }
}
let generation=0;
onmessage=({data})=>{
  if(data.name==='cancel'){
    sources.clear();
    generation++;
    pending?.abort();
    return;
  }
  if(depth>=10){postMessage({id:data.id,error:'Linux is busy.'});return;}
  const which=generation;
  depth++;
  queue=queue.then(async()=>{
    try{
      if(which!==generation && !['stop','boot'].includes(data.name))throw Error('Cancelled');
      const output=await run(data);
      postMessage({id:data.id,output});
    }catch(error){
      const reason=error.code==='ENOBUFS'?'Output too large. Limit command output.':
        error.code==='ABORTED'?'Timed out or cancelled':String(error.message||error).slice(0,340);
      postMessage({id:data.id,error:reason});
    }finally{depth--}
  });
};
