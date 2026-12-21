"""Standalone reader for the two courtyards in 004-G."""
import json


def render(data) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-G　同龄两院</title>
<style>
*{box-sizing:border-box}
body{margin:0;--ink:#183f36;--green:#13665b;--rust:#984620;--line:#d4d7c8;
background:#faf8f0;color:var(--ink);font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1040px,92%);margin:3vw auto 70px;border-top:3px solid}
h1,h2,h3{font-family:"Songti SC",SimSun,serif;line-height:1.35;margin:.45em 0}
h1{font-size:clamp(30px,4.5vw,48px)}h2{font-size:26px}h3{font-size:21px}
p{margin:.5em 0;max-width:52em}
a{color:var(--green);text-underline-offset:4px}
.jump{display:flex;flex-wrap:wrap;gap:18px;font-size:15px}
#need{color:var(--green);font-size:15px}
#review{border-left:3px solid var(--rust);padding-left:12px}
.band{display:grid;grid-template-columns:130px 1fr;align-items:center;gap:14px;margin:16px 0}
.band small{display:block}
.stripe{display:flex;align-items:center;gap:10px;font-size:14px}
.stripe>span{flex:1;background:#eaeadd;height:9px}
.stripe i{display:block;height:100%;background:currentColor}
.stripe b{min-width:55px;text-align:right}
.stripe:nth-child(2){color:var(--rust)}
.pairing{margin-top:20px;display:flex;gap:15px;flex-wrap:wrap;align-items:center}
.pairing b:before{content:"";display:inline-block;width:14px;height:8px;background:currentColor;margin-right:6px;vertical-align:middle}
#calibration{max-width:820px}
small,.sub{color:#50625a;font-size:14px}
.row,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.row{justify-content:space-between;margin:12px 0}
.rust,#stats strong{color:var(--rust)}
#stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:16px;margin:24px 0}
#stats div{border-top:1px solid var(--line);padding-top:10px}
#stats strong{display:block;font-size:24px}
section{margin-top:32px;border-top:1px solid;padding-top:10px}
button{font:inherit;color:var(--green);background:transparent;border:1px solid #a4b6a9;
border-radius:5px;min-height:42px;padding:6px 13px;cursor:pointer}
button:hover:enabled{border-color:var(--green)}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}
button:disabled{opacity:.42;cursor:default}
button:focus-visible,input:focus-visible{outline:3px solid #ba723f;outline-offset:3px}
nav{margin:10px 0 16px}
.stage{background:#fffdf7;border:1px solid var(--line);padding:clamp(10px,2vw,22px);margin-top:16px}
.stage>.row:first-child{margin-top:0}
.pair,.panel{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.panel{grid-template-columns:1.35fr 1fr;align-items:center;gap:26px}
.pair>*,.panel>*{min-width:0}
figure{margin:0;text-align:center}
svg{display:block;width:100%;max-width:290px;margin:auto}
figcaption{font-weight:600}
.track{display:flex;align-items:center;gap:10px;margin-top:16px;border-top:1px solid var(--line);padding-top:14px}
input{min-width:0;flex:1;accent-color:var(--green);height:36px;cursor:pointer}
.compare{border-block:1px solid var(--line);padding:12px 0;margin:10px 0}
.compare strong{font-size:24px;display:block}
.meter{background:#ebe9de;height:6px;margin:6px 0 12px}
.meter i{display:block;height:100%;background:currentColor}
table{width:100%;border-collapse:collapse;text-align:left}
th,td{vertical-align:top;padding:12px 12px 12px 0;border-bottom:1px solid var(--line)}
thead{color:var(--green)}th{width:19%}td:last-child{width:34%}
@media(max-width:840px){.panel{grid-template-columns:1fr;gap:8px}}
@media(max-width:640px){
.band{grid-template-columns:86px 1fr;gap:8px}.stripe{gap:6px}
#stats{grid-template-columns:1fr 1fr;gap:12px}
#stats strong,.compare strong{font-size:21px}
.pair{gap:8px}button{padding:6px 10px}
.track{gap:6px;flex-wrap:wrap}.track input{order:-1;flex-basis:100%}
table,tbody{display:block}thead{display:none}tr{display:grid;grid-template-columns:1fr 1fr;
gap:4px 12px;padding:12px 0;border-bottom:1px solid var(--line)}
th,td,td:last-child{border:none;width:auto;padding:0}th,td:last-child{grid-column:1/-1}
td[data-label]::before{display:block;content:attr(data-label);color:var(--green);font-size:14px}
td:last-child{font-size:14px;color:#50625a}}
</style>
<main>
<header>
<div class="row"><b>004-G　同龄两院</b><small id="period"></small></div>
<h1 id="headline"></h1><p id="summary"></p>
<div id="stats"></div>
<div class="jump"><a href="#reader">逐刻回看</a><a href="#calibration">估计有多准</a><a href="#results">初测与复测</a></div>
</header>
<section id="reader">
<h2>隔窗看同伴</h2>
<p>她只能从窗中看见同伴的位置和纹理。两人各自取食，每四小时重新分配左右两端的果子。前两段是同一对孩子，后来各段按批次、童年和编号区分个人。</p>
<nav aria-label="选择片段" id="stories"></nav>
<div class="sub" id="meta"></div>
<div id="need"></div>
<div class="stage">
<div class="row"><div aria-live="polite"><b id="time"></b>　<small id="tick"></small></div>
<div class="row" role="group" aria-label="地图视角">
<button id="own">本人视角</button><button id="all">研究者视角</button></div></div>
<div class="panel">
<div>
<div class="pair">
<figure><figcaption id="person"></figcaption><div id="left"></div><small id="local"></small></figure>
<figure><figcaption id="peer"></figcaption><div id="right"></div><small id="windowState"></small></figure>
</div>
<p class="sub" id="legend"></p>
<p class="sub rust" id="reveal" hidden></p>
</div>
<div>
<h3>左端是乙果的概率</h3>
<div class="pair compare">
<div>本人估计<strong id="prob"></strong><div class="meter"><i id="probBar"></i></div>
<small>原选择</small><div id="forecast"></div></div>
<div class="rust">去掉同伴位置<strong id="blind"></strong><div class="meter"><i id="blindBar"></i></div>
<small>只替换估计</small><div id="without"></div></div>
</div>
<p class="sub" id="comparison"></p>
<h3>本刻实际行动</h3>
<b id="action"></b><p id="outcome"></p>
</div></div>
<div class="track">
<button id="prev">← 前一刻</button>
<input type="range" min="0" step="1" id="seek" aria-label="片段进度">
<button id="next">后一刻 →</button><button id="focusTick">回到决定刻</button>
</div>
<div class="row"><small id="index"></small><small>每刻十分钟 · 可用左右方向键</small></div>
</div>
<p id="note"></p>
<p class="sub" id="review" hidden></p>
</section>
<section id="calibration">
<h2>估计有多准？</h2>
<p>每次看她认为更可能的摆法，把估计的概率和实际猜中的比例放在一起。切换条件可看同一起点分开的三段生活。</p>
<nav id="world" aria-label="选择两院条件"></nav>
<p id="levels"></p>
<div class="pairing"><b>她给出的概率</b><b class="rust">实际猜中比例</b></div>
<div id="bands"></div>
<p id="old"></p>
<p class="sub">每个区间内先算个人平均，再按有记录的经历等权。各半时计半次。末档包含 100%。数字只用于分析，不计入她的感受。</p>
</section>
<section id="results">
<h2>主要读数</h2>
<p class="sub">括号中为按原邻里整组重抽 5,000 次得到的 95% 区间。每条成长经历权重相同。正数表示原生活占优。</p>
<table><thead><tr><th>指标</th><th>初测</th><th>复测</th><th>说明</th></tr></thead>
<tbody id="metrics"></tbody></table>
</section>
</main>
<script type="application/json" id="source">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('source').textContent);
function put(id,text){$(id).textContent=text}
function add(parent,tag,text){
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}
for(const name of ['headline','summary','period']) put(name,data[name]);
for(const item of data.stats){
  const block=add($('stats'),'div',item.label);
  add(block,'strong',item.value);
  add(block,'small',item.note);
}
$('results').hidden=!data.metrics.length;
for(const item of data.metrics){
  const row=add($('metrics'),'tr','');
  add(row,'th',item.label).scope='row';
  add(row,'td',item.initial).dataset.label='初测';
  add(row,'td',item.replication).dataset.label='复测';
  add(row,'td',item.note);
}
const fruit=['甲','乙'];
function pct(x){return (100*x).toFixed(1)+'%'}
const settings=[['linked','两院有固定关系'],['separate','两院独立摆放'],['screen','关闭视窗']];
function graph(id){
  const g=data.charts[id],o=g.overall,s=g.seen;
  Array.from($('world').children).forEach((el,i)=>el.setAttribute('aria-pressed',settings[i][0]===id));
  put('levels','共 '+o.n.toLocaleString('zh-CN')+' 次机会。她给出的概率平均为 '+pct(o.p)+'，实际猜中的比例为 '+pct(o.actual)+'。');
  put('old','上轮曾看到果色的 '+s.n.toLocaleString('zh-CN')+' 次机会里，她给上轮摆法的概率平均为 '+pct(s.p)+'，实际重复的比例为 '+pct(s.actual)+'。');
  $('bands').replaceChildren();
  g.bins.forEach((v,k)=>{
    const band=add($('bands'),'div','');
    band.className='band';
    const label=add(band,'div',(50+10*k)+'–'+(60+10*k)+'%');
    add(label,'small',v.n.toLocaleString('zh-CN')+' 次');
    const series=add(band,'div','');
    for(const [name,u] of [['给出的概率',v.p],['猜中比例',v.actual]]){
      const row=add(series,'div','');
      row.className='stripe';
      row.setAttribute('aria-label',name+' '+pct(u));
      const bar=add(row,'span','');
      add(bar,'i','').style.width=pct(u);
      add(row,'b',pct(u));
    }
  });
}
settings.forEach(([id,label])=>add($('world'),'button',label).onclick=()=>graph(id));
graph('linked');
function yard(id,pos,truth,peer){
  const ink=peer?'#974721':'#146558';
  let art='<rect x="5" y="5" width="250" height="250" rx="10" fill="#f5f2e6"/>';
  art+='<path fill="#e4ebdc" d="M5 55 Q120 58 255 55 V205 Q120 202 5 205Z"/>';
  for(let n=55;n<=205;n+=50){
    art+='<path stroke="#a5b5a4" stroke-dasharray="5 3" fill="none" d="M5 '+n+'q126 3 250 0 M'+n+' 5q-3 126 0 250"/>';
  }
  art+='<path d="M7 6Q129 3 254 6L255 254Q134 257 6 254Z" fill="none" stroke="#708974" stroke-width="2"/>';
  for(const site of [5,19]){
    const kind=truth===null?null:truth^(site===19?1:0);
    const color=kind===null?'#657166':kind?'#984620':'#146558';
    const x=site===5?30:230, y=site===5?80:180;
    art+='<g transform="translate('+(x-(pos===site?10:0))+' '+y+')">';
    art+='<path fill="'+color+'" d="M0 -15Q-22 -20 -18 3Q-15 23 0 18Q16 22 18 1Q20 -19 0 -15M0 -15Q0 -26 14 -23Q11 -15 0 -15"/>';
    art+='<text y="10" font-size="25" text-anchor="middle" font-weight="bold" fill="white">'+(kind===null?'?':fruit[kind])+'</text></g>';
  }
  if(pos!==null){
    const onSite=pos===5||pos===19;
    const x=30+50*(pos%5)+(onSite?16:0),y=30+50*Math.floor(pos/5);
    art+='<g transform="translate('+x+' '+y+') scale('+(onSite?.68:1)+')" fill="'+(peer?'#fffaf0':ink)+'" stroke="'+ink+'" stroke-width="3">';
    art+='<circle cy="-10" r="8"/><path d="M-13 16Q-13 1 0 1Q13 1 13 16Q0 19 -13 16Z"/>';
    if(peer)art+='<path d="M-10 10L3 3M-8 16L10 7M3 17L12 12"/>';
    art+='</g>';
  }
  const desc=(pos===null?'位置不可见':'第'+pos+'格')+'，'+(truth===null?'果色不可见':'左'+fruit[truth]+'右'+fruit[1-truth]);
  $(id).innerHTML='<svg viewBox="0 0 260 260" role="img" aria-label="'+desc+'">'+art+'</svg>';
}
let story,index,inspect=false;
function show(i){
  const end=story.frames.length-1;
  index=Math.max(0,Math.min(i,end));
  const f=story.frames[index];
  $('seek').value=index;
  $('prev').disabled=index===0;
  $('next').disabled=index===end;
  $('focusTick').disabled=index===story.focus;
  $('own').setAttribute('aria-pressed',!inspect);
  $('all').setAttribute('aria-pressed',inspect);
  put('time',f.time);
  put('tick','世界刻 '+f.tick);
  put('index','第 '+(index+1)+' / '+(end+1)+' 刻'+(index===story.focus?' · 决定刻':''));
  $('seek').setAttribute('aria-valuetext',$('index').textContent);
  yard('left',f.pos,inspect||(f.awake&&!f.dim)?f.truth:null,false);
  yard('right',inspect||f.visible?f.other:null,inspect?f.otherTruth:null,true);
  put('local',(f.awake?'醒着':'睡着')+' · '+(f.dim?'挡板落下':'挡板打开'));
  put('windowState',f.visible?'她看见了同伴':'她看不见同伴');
  put('legend','图中是刻初的位置。浅绿为窗前的三行。'+(inspect?'两院果色与位置均已显示。':'问号表示看不清果色。'));
  $('reveal').hidden=!inspect;
  $('review').hidden=!inspect;
  if(inspect)put('reveal','两院果色'+(story.mirror?'反向':'同向')+'。本人吃'+fruit[story.rich]+'果补给较多，同伴吃'+fruit[story.otherRich]+'果补给较多。同伴本刻行动为'+f.otherAction+'。');
  for(const key of ['prob','blind']){
    const pct=(100*f[key]).toFixed(1)+'%';
    put(key,f.awake?pct:'—');
    $(key+'Bar').style.width=f.awake?pct:'0%';
  }
  for(const key of ['forecast','without','action'])put(key,f[key]);
  put('comparison',!f.awake?'刻初仍在睡眠中，未读取果色。':f.dim?'两列都沿用她当时的身体和经历。右列仅拿掉同伴坐标及其历史，保留可见性和纹理。':'挡板已开。两列是网络估计，她按亲眼所见选择。');
  put('outcome','刻末体力 '+f.energy+'　·　当刻到账 '+f.gain);
}
const stories=data.stories.filter(s=>s.frames.length);
function select(i){
  story=stories[i];
  inspect=false;
  Array.from($('stories').children).forEach((el,j)=>el.setAttribute('aria-pressed',i===j));
  for(const key of ['note','meta','review'])put(key,story[key]);
  put('need','本人吃'+fruit[story.rich]+'果补给 28，吃'+fruit[1-story.rich]+'果补给 4。');
  put('person','本人 · '+story.person);
  put('peer','同伴 · '+story.peer);
  $('seek').max=story.frames.length-1;
  show(story.focus);
}
$('reader').hidden=!stories.length;
if(stories.length){
  stories.forEach((s,i)=>add($('stories'),'button',s.title).onclick=()=>select(i));
  $('seek').oninput=e=>show(+e.target.value);
  $('prev').onclick=()=>show(index-1);
  $('next').onclick=()=>show(index+1);
  $('focusTick').onclick=()=>show(story.focus);
  $('own').onclick=()=>{inspect=false;show(index)};
  $('all').onclick=()=>{inspect=true;show(index)};
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target===$('seek'))return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();
      show(index+(e.key==='ArrowLeft'?-1:1));
    }
  });
  select(0);
}
</script>
</html>"""
