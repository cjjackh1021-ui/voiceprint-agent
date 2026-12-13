'use strict';
const $ = id => document.getElementById(id);
const token = new URLSearchParams(location.hash.slice(1)).get('token');
let sid = '', last = 0, state = {}, selected, audioURL, follow = true, metadata = '';
const rows = new Map(), seen = new Set();
const stamp = ms => [Math.floor(ms/60000), Math.floor(ms/1000)%60].map(n => String(n).padStart(2,'0')).join(':');
const showError = err => { $('error').textContent = err.message; };
async function api(action, args={}, binary=false) {
  const r = await fetch('/api/'+action, {method:'POST',headers:{Authorization:'Bearer '+token,
    'Content-Type':'application/json'},body:JSON.stringify({sid,...args})});
  if (!r.ok) throw new Error((await r.json().catch(()=>({}))).error || '本地授权失败，请从启动页重新进入');
  return binary ? r.blob() : r.json();
}
function button(id, fn) {
  $(id).onclick = async () => {
    $('error').textContent='';
    try { await fn(); } catch(e) { showError(e); }
  };
}
async function devices() {
  const r = await api('devices');
  $('hint').textContent = r.hint;
  const d = $('device'), current = d.value;
  d.length = 1;
  if (r.wav) d.add(new Option('本地 WAV 回放','wav'));
  for (const [id,name] of Object.entries(r.devices)) d.add(new Option(name,id));
  d.value = current;
  $('drafts').length = 1;
  for (const id of r.drafts) $('drafts').add(new Option('草稿 '+id.slice(0,8),id));
}
function element(tag, cls, text) {
  const el=document.createElement(tag);
  el.className=cls;
  el.textContent=text;
  return el;
}
function paintWord(node,w) {
  node.textContent=w.text;
  for (const f of w.flags) node.append(element('span','flag','['+f+']'));
  if (state.notes[w.seq_id]) node.append(element('span','note','注释 · '+state.notes[w.seq_id]));
  else if (state.clips.includes(String(w.seq_id))) node.append(element('span','note','可回听'));
}
function append(container,w) {
  const locked = !!w.seq_id, group=w.turn+'/'+w.speaker;
  let article=container.lastElementChild;
  if (!article || article.dataset.group !== group) {
    article=element('article','','');
    article.dataset.group=group;
    article.dataset.start=stamp(w.start_ms);
    article.append(element('div','tag',''));
    container.append(article);
  }
  article.firstChild.textContent=[article.dataset.start+'–'+stamp(w.end_ms),
    state.aliases[w.speaker] || w.speaker,locked?'已锁定':'暂定'].join('    ');
  const node=element(locked?'button':'span','word','');
  paintWord(node,w);
  article.append(node);
  if (locked) {
    node.onclick=()=>edit(w).catch(showError);
    rows.set(w.seq_id,{w,node});
  }
}
function refreshLabels() {
  const labels = [...new Set([...rows.values()].map(x=>x.w.speaker))]
    .filter(x=>x!=='未知' && !state.aliases[x]);
  for(const id of ['from','to']) {
    const old=$(id).value;
    $(id).replaceChildren(...labels.map(x=>new Option(x,x)));
    if(labels.includes(old)) $(id).value=old;
  }
  $('merge').disabled=labels.length<2;
}
function render(s) {
  const changed = sid!==s.sid;
  if (changed) {
    sid=s.sid; last=0; rows.clear(); seen.clear(); follow=true; metadata='';
    $('locked').replaceChildren(); $('editor').close(); $('error').textContent='';
  }
  if (state.running && !s.running) {
    $('consent').checked=false;
    devices().catch(showError);
  }
  state=s;
  if (s.error) $('error').textContent=s.error;
  $('start').hidden=s.running; $('stop').hidden=!s.running;
  $('start').disabled=!$('consent').checked;
  for(const id of ['device','terms','drafts','consent']) $(id).disabled=s.running;
  if (s.running && s.device) $('device').value=s.device;
  $('level').value=s.level;
  $('time').textContent=stamp(s.now);
  $('mode').textContent=(s.running?'● 记录中 · ':'')+s.mode;
  $('health').textContent=s.mode ? 'VAD / SCD / OSD · 双遍识别 · VPNet MoE  /  '+s.latency+' ms 每块 · '+(s.running?'运行中':'已停止') : '本机处理 · 未开启采集';
  if (s.running) $('health').textContent+=s.cpu_limit==null?' · 热状态不可用':' · CPU 速度上限 '+s.cpu_limit+'%';
  $('empty').hidden=!!(last+s.locked.length+s.tail.length);
  for(const w of s.locked) {
    if(w.seq_id!==last+1) throw new Error('序号不连续');
    append($('locked'),w); last++;
  }
  const meta=JSON.stringify([s.aliases,s.notes,s.clips]);
  const metadataChanged=metadata!==meta;
  if (metadataChanged) {
    for(const {node,w} of rows.values()) {
      paintWord(node,w);
      const tag=node.parentElement.firstChild;
      tag.textContent=tag.textContent.split('    ')[0]+'    '+(s.aliases[w.speaker]||w.speaker)+'    已锁定';
    }
    metadata=meta;
  }
  if(changed || s.locked.length || metadataChanged) refreshLabels();
  $('tail').replaceChildren();
  for (const w of s.tail) append($('tail'),w);
  if (follow) $('log').scrollTop=$('log').scrollHeight;
  const fresh=[...s.locked,...s.tail].filter(w=>!seen.has(w.start_ms) && !w.first_render_wall_ms && w.text!=='[采集缺口]');
  if(fresh.length) {
    const current=sid;
    requestAnimationFrame(()=>requestAnimationFrame(()=>{
      if(current!==sid || document.hidden) return;
      const times=fresh.filter(w=>!seen.has(w.start_ms)).map(w=>[w.start_ms,Date.now()]);
      for(const [key] of times) seen.add(key);
      if(times.length) api('render',{times}).catch(showError);
    }));
  }
}
function connect() {
  const ws=new WebSocket('ws://'+location.host+'/events?sid='+sid+'&last_seq_id='+last,['meeting',token]);
  ws.onopen=()=>{ $('connection').textContent='● 已连接本机'; };
  ws.onmessage=e=>render(JSON.parse(e.data));
  ws.onclose=()=>{ $('connection').textContent='正在重连 · 后台独立运行'; setTimeout(connect,1000); };
}
$('log').onscroll=()=>{
  const log=$('log');
  follow=log.scrollHeight-log.scrollTop-log.clientHeight<32;
  $('latest').hidden=follow;
};
button('latest',()=>{ follow=true; $('log').scrollTop=$('log').scrollHeight; });
$('consent').onchange=()=>{ $('start').disabled=!$('consent').checked; };
$('drafts').onchange=()=>{ if($('drafts').value) api('restore',{sid:$('drafts').value}).catch(showError); };
button('start',async()=>{
  let terms={};
  const file=$('terms').files[0];
  if(file) {
    const text=await file.text();
    if(file.name.endsWith('.json')) {
      terms=JSON.parse(text);
      if(Array.isArray(terms)) terms=Object.fromEntries(terms.map(s=>[s,s]));
    } else terms=Object.fromEntries(text.split(/\r?\n/).map(l=>l.trim()).filter(Boolean).map(line=>{
      const [a,b=a]=line.split('=');
      return [a.trim(),b.trim()];
    }));
  }
  await api('start',{device:$('device').value,consent:$('consent').checked,terms});
});
button('stop',()=>api('stop'));
button('merge',()=>api('merge',{from:$('from').value,to:$('to').value}));
for(const id of ['markdown','review']) button(id,async()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(await api(id,{},true));
  a.download='会议-'+sid.slice(0,8)+(id==='markdown'?'.md':'.json');
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
});
function countdown() {
  const remain=Math.max(0,state.expires-Math.floor(Date.now()/1000));
  $('ttl').textContent=state.running?'散会后 24 小时到期':'剩余 '+Math.floor(remain/3600)+' 小时 '+stamp(remain%3600*1000);
  if (!remain) $('editor').close();
}
async function edit(w) {
  selected=w.seq_id;
  const key=String(selected), has=state.clips.includes(key);
  $('original').textContent=stamp(w.start_ms)+'  '+w.speaker+' · '+w.text;
  $('note').value=state.notes[key] || '';
  $('mark').hidden=has || !state.running || !!state.notes[key];
  $('player').hidden=!has;
  $('confirm').textContent=has?'确认并删除原声':'保存注释';
  countdown(); $('editor').showModal();
  if(has) {
    const blob=await api('audio',{seq_id:selected},true);
    if (!$('editor').open || selected!==w.seq_id) return;
    audioURL=URL.createObjectURL(blob);
    $('player').src=audioURL;
  }
}
setInterval(()=>{if($('editor').open)countdown();},1000);
$('editor').onclose=()=>{
  $('player').pause(); $('player').removeAttribute('src'); $('player').load();
  if(audioURL)URL.revokeObjectURL(audioURL);
};
button('mark',async()=>{await api('mark',{seq_id:selected}); $('editor').close();});
button('cancel',()=>$('editor').close());
button('confirm',async()=>{
  await api('confirm',{seq_id:selected,note:$('note').value});
  $('editor').close();
});
devices().then(connect).catch(showError);
