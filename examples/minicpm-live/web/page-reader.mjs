// SPDX-License-Identifier: Apache-2.0
// Incremental, inert text extraction in the browser's dedicated VM worker.
// No page DOM, script, subresource request, host filesystem or browser cookies.
import { Parser } from './vendor/htmlparser.mjs';

export const MAX_PAGE=12*1024*1024;
const silent=new Set(['style','script','noscript','template','svg','iframe','video','audio','nav',
  'footer','form','button','select','canvas','dialog','aside','textarea','object']);
const noise=/\b(cookie settings|cookie preferences|accept cookies|allow all cookies|advertisement|privacy policy|consent preferences|sign up for our|subscribe to our|all rights reserved|enable javascript|enable ads to continue|we value your privacy|values your feedback|cookie-einstellungen|datenschutzerklärung|newsletter abonnieren)\b/i;
const compact=(s,n=480)=>String(s||'').replace(/[\x00-\x20\x7f-\x9f\u202a-\u202e\u2066-\u2069\s]+/gu,' ').trim().slice(0,n);
function meaningful(s,min=16){
  return s.length>=min && /[\p{Letter}]{2}/u.test(s) && !noise.test(s);
}
function key(text){return text.normalize('NFKC').toLowerCase().replace(/[\s\p{P}\p{S}]+/gu,'').slice(0,55);}
function articleLink(raw,base){
  if(!raw||raw.length>1400 || raw[0]==='#')return '';
  try{
    const url=new URL(raw,base);
    if(url.protocol!=='https:'||url.port||url.username||url.password||!url.hostname.includes('.')||
      url.hostname.includes(':')||/^[\d.]+$/.test(url.hostname))return '';
    url.hash='';
    return url.href;
  }catch{return '';}
}
function shorten(value,n){
  if(value.length<=n)return value;
  const slice=value.slice(0,n);
  const pos=slice.lastIndexOf(' ');
  return slice.slice(0,pos>n*.69?pos:n).trimEnd()+'…';
}
export function readPage(location){
  const blocks=[],stack=[],seen=new Set(),meta=Object.create(null);
  const decoder=new TextDecoder();
  let total=0,tags=0,clipped=false,first='',fallback='',title='',schemaBody='';
  const full=Symbol('enough');
  function block(text,role,href='',main=false){
    text=compact(text,1050);
    if(!meaningful(text,role==='body'?18:23)||blocks.length>=320)return;
    const id=key(text);
    if(id.length<11||seen.has(id))return;
    seen.add(id);blocks.push({text,role,href,main});
  }
  function structured(raw){
    if(raw.length>98304)return;
    let items;
    try{items=[JSON.parse(raw)];}catch{return;}
    for(let i=0;i<items.length && i<32;i++){
      const obj=items[i];
      if(!obj||typeof obj!=='object')continue;
      if(Array.isArray(obj)){items.push(...obj.slice(0,20));continue;}
      if(obj['@graph'])items.push(obj['@graph']);
      if(!/Article|BlogPosting/i.test(String(obj['@type']||'').slice(0,80)))continue;
      if(typeof obj.headline==='string')meta.headline=compact(obj.headline,180);
      if(typeof obj.datePublished==='string')meta.datepublished=compact(obj.datePublished,40);
      if(typeof obj.articleBody==='string')schemaBody=compact(obj.articleBody,3900);
      if(typeof obj.description==='string'&&!meta.description)meta.description=compact(obj.description,360);
    }
  }
  function close(){
    const node=stack.pop();
    if(!node)return;
    if(node.role==='json'){structured(node.text);return;}
    if(node.hidden)return;
    const text=compact(node.text,1100);
    if(node.role==='title')title=text.slice(0,175);
    if(node.role==='headline'||node.role==='body'||node.role==='link'){
      if(node.role!=='link'||(node.href && text.length>=35 && text.length<=225))
        block(text,node.role,node.href,node.main);
    }
  }
  const parser=new Parser({
    onopentag(name,attr){
      if(++tags>100000 || stack.length>160)throw full;
      const parent=stack.at(-1);
      const classes=(attr.class||'').slice(0,260);
      const hidden=!!parent?.hidden || silent.has(name) || attr.hidden!==undefined ||
        attr['aria-hidden']==='true'||attr.role==='navigation'||attr.role==='dialog'||
        /(?:^|[\s_-])(advertisement|cookie-banner|consent-modal|site-menu|navigation|social-share)(?:$|[\s_-])/.test(classes);
      const main=!!parent?.main||name==='article'||name==='main'||attr.role==='main';
      const href=name==='a'?String(attr.href||'').slice(0,1401):parent?.href;
      let role='';
      if(name==='script'&&!parent?.hidden && attr.type==='application/ld+json')role='json';
      else if(!hidden){
        if(name==='meta' && attr.content){
          const k=String(attr.name||attr.property||attr.itemprop||'').slice(0,45).toLowerCase();
          if(['og:title','og:type','description','og:description','article:published_time','datepublished'].includes(k))
            meta[k]=compact(attr.content,400);
        }
        if(name==='title')role='title';
        else if(/^h[1-4]$/.test(name)||attr.role==='heading'||attr.itemprop==='headline'||
          /(?:^|[\s_-])(?:headline(?:-text)?|item__hed|story-title|article-title)(?:$|[\s_-])/i.test(classes))role='headline';
        else if(name==='p'||name==='li'||name==='dd'||name==='tr')role='body';
        else if(name==='a' && href)role='link';
      }
      stack.push({name,hidden,main,href,role,text:''});
    },
    onclosetag:close,
    ontext(chunk){
      const node=stack.at(-1);
      if(node?.role==='json'){
        if(node.text.length<=98304)node.text+=chunk.slice(0,98305-node.text.length);
        return;
      }
      if(node?.hidden)return;
      if(fallback.length<14000)fallback+=chunk.slice(0,14000-fallback.length);
      // Collect nested spans and inline markup without retaining a page tree.
      for(let i=stack.length-1;i>=0 && i>=stack.length-12;i--){
        const item=stack[i];
        if(!item.role||item.text.length>=1300)continue;
        item.text+=chunk.slice(0,1300-item.text.length);
      }
    },
  },{decodeEntities:true});
  function accept(text){
    if(first.length<1200)first+=text.slice(0,1200-first.length);
    if(first.includes('\0'))throw Error('Binary content, no readable article.');
    try{parser.write(text);}catch(e){if(e!==full)throw e;clipped=true;}
  }
  return {
    write(chunk){
      if(clipped)return false;
      const amount=Math.min(chunk.length,MAX_PAGE-total);
      total+=amount;
      accept(decoder.decode(chunk.subarray(0,amount),{stream:true}));
      if(amount!==chunk.length)clipped=true;
      return !clipped;
    },
    get size(){return total;},
    finish({url=location,partial=false,mime=''}={}){
      const type=mime.toLowerCase().split(';')[0].trim();
      if(type && !/^(?:text\/|application\/(?:json|[\w.+-]*xml)$)/.test(type))
        throw Error('This link is not a text page.');
      if(!clipped){
        accept(decoder.decode());
        if(!clipped)try{parser.end();}catch(e){if(e!==full)throw e;clipped=true;}
      }
      const cut=partial||clipped;
      const heading=compact(meta.headline||meta['og:title']||title,175);
      const desc=meta['og:description']||meta.description||'';
      const date=(meta['article:published_time']||meta.datepublished||'').match(/^\d{4}-\d\d-\d\d/)?.[0]||'';
      const article=!!(meta.headline||schemaBody||meta['og:type']==='article');
      const headlines=blocks.filter(b=>b.role==='headline');
      const regular=blocks.filter(b=>b.role==='body'&&!b.href);
      const main=regular.filter(b=>b.main);
      const anchors=blocks.filter(b=>b.role==='link');
      const body=main.length>=2?main:regular;
      const listings=headlines.length>=3?headlines:[...headlines,...anchors];
      const isList=!article && (headlines.filter(b=>b.href).length>=3 ||
        (listings.length>=3 && body.length<3));
      const publication=new URL(url).hostname.replace(/^www\./,'');
      const source=publication+(date?' · '+date:'')+(cut?' (excerpt)':'');
      const list=[];
      if(isList){
        const used=new Set();
        for(const b of listings){
          const href=articleLink(b.href,url);
          if(href && used.has(href))continue;
          if(href)used.add(href);
          list.push({title:b.text,url:href});
          if(list.length===8)break;
        }
      }
      const content=[];
      const lines=new Set();
      function add(s,n=900){
        const text=compact(s,n);
        const id=key(text);
        if(!meaningful(text)||lines.has(id)||content.length>=12)return;
        content.push(text);lines.add(id);
      }
      if(isList){for(const b of list)add(b.title,250);}
      else{
        if(desc && (!heading||key(desc)!==key(heading)))add(desc,330);
        if(schemaBody)add(schemaBody,2200);
        for(const b of body)add(b.text);
        if(!content.length)for(const b of listings)add(b.text,250);
        if(!content.length && !article && fallback.length>0)add(fallback,1700);
      }
      if(!content.length || (!isList && !body.length && !schemaBody &&
          /just a moment|enable javascript|access denied|robot check|captcha|checking your browser/i.test(heading+' '+content[0])))
        throw Error(cut?'No readable text in the bounded excerpt.':'No readable article on this page.');
      const text=[source,heading,...content].filter(Boolean).join('\n').slice(0,5500);
      return {text,heading,source,list,partial:cut,
        modelText:[source,shorten(heading,110),...content].filter(Boolean).join('\n')};
    }
  };
}

// Only RSS fields with publication dates and original HTTPS links. Never
// accept markup or entity declarations as commands or external resources.
export function readFeed(xml,source,days,now=Date.now()){
  const items=[];
  let row,field='',depth=0;
  const cut=now-days*86400000;
  new Parser({
    onopentag(name){
      if(++depth>70)throw Error('RSS nesting limit');
      if(name==='item')row={};
      if(row&&['link','title','pubDate','description'].includes(name)){
        field=name;
        row[field]='';
      }
    },
    ontext(s){if(row && field && row[field].length<2000)row[field]+=s.slice(0,2000-row[field].length);},
    onclosetag(name){
      depth--;
      if(field===name)field='';
      if(name!=='item'||!row)return;
      const timestamp=Date.parse(row.pubDate||'');
      const title=compact(row.title,225);
      const link=articleLink(row.link?.trim(),'https://invalid/');
      const summary=compact((row.description||'').replace(/<[^>]{0,1024}>/g,' '),340);
      row=null;field='';
      if(!meaningful(title,12)||!link||!Number.isFinite(timestamp)||timestamp<cut||timestamp>now+5*60000)return;
      const day=new Date(timestamp).toISOString().slice(0,10);
      if(items.length<80)items.push({title,url:link,source,day,summary,timestamp});
    }
  },{xmlMode:true,decodeEntities:true,recognizeCDATA:true}).end(xml);
  return items;
}
