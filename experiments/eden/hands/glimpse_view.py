"""Offline reader for the four glimpses in 004-H."""
import json


def render(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>004-H　四眼都一样，下一次呢？</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#faf7ee;color:#203832;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;--line:#d2d1bf;--jade:#16685d;--red:#a24728}
main{width:min(94%,1020px);margin:auto;padding:32px 0 70px}
h1,h2,h3,strong{font-family:Georgia,"Songti SC",SimSun,serif}
h1{font-size:clamp(26px,5vw,46px);margin:8px 0 20px;line-height:1.4}
h2{font-size:28px;margin:8px 0}
h3,p{margin:8px 0}
header,nav,.row,.tabs{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,nav,.row{justify-content:space-between}
header,small,.meta{font-size:14px;color:#58665e}
header{letter-spacing:.12em;border-bottom:1px solid;padding-bottom:10px}
button,select{background:transparent;color:inherit;font:inherit;border:1px solid #afb7aa;border-radius:4px;padding:6px 12px;cursor:pointer;max-width:100%}
select{width:min(100%,430px)}
button:hover{background:#eceadf}
button:disabled{opacity:.45;cursor:default}
button[aria-pressed=true],button[aria-current=true]{background:#203832;color:#fffdf4}
.tabs{gap:0;flex-wrap:nowrap}
.tabs button{border-radius:0}
.tabs button+button{border-left:0}
.meta{margin:12px 0}
#strip{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid var(--line);padding:14px 0}
#strip button{border:0;border-radius:0;padding:4px;font-size:14px}
#strip button+button{border-left:1px solid var(--line)}
.fruit{display:block;width:56px;height:62px;margin:4px auto}
#moment{padding:18px 0;display:grid;grid-template-columns:1fr 2fr;gap:14px}
strong{font-size:30px;color:var(--jade)}
#moment em{font-style:normal;font-size:20px;color:var(--jade);font-weight:600}
#ticks{display:grid;grid-template-columns:repeat(24,1fr);gap:3px;margin:10px 0}
#ticks button{font-size:14px;border:0;border-top:3px solid var(--line);border-radius:0;padding:7px 0}
#ticks .seen{border-color:var(--red)}
#record{padding:16px 0;border-top:1px solid var(--line);margin-top:16px}
section{border-top:2px solid;margin-top:38px;padding-top:18px}
table{width:100%;border-collapse:collapse;text-align:right;margin:10px 0 18px}
th,td{padding:9px 4px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
th:first-child,td:first-child{text-align:left}
th{font-weight:500}
#history{display:grid;grid-template-columns:repeat(12,1fr);gap:4px;margin:14px 0}
#history button{padding:4px 0;font-size:14px;border-color:var(--line)}
#history .reset{border-top:3px solid var(--red)}
#plots{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
figure{margin:0;min-width:0}
figcaption{display:flex;align-items:baseline;justify-content:space-between;gap:5px}
figcaption small{font-size:13px}
.range{display:grid;grid-template-columns:5em 1fr 6em;gap:10px;align-items:center;font-size:14px;margin:5px 0}
.range b{text-align:right;font-weight:500}
.rail{height:8px;background:#eeebdf;position:relative}
.rail i{display:block;height:100%;background:#196859}
.rail span{display:block;position:absolute;top:-3px;height:14px;width:3px;background:#ad4925}
.jade{color:#16685d}.rust{color:#984020}
figure svg{width:100%;display:block}
details{margin-top:14px}
summary{cursor:pointer}
.scroll{overflow:auto}
.scroll table{white-space:nowrap}
@media(max-width:680px){
main{width:92%;padding-top:18px}
.steps{display:grid;grid-template-columns:auto auto;gap:6px}
.steps small{grid-area:2/1/3/3;text-align:center}
#ticks,#history{grid-template-columns:repeat(12,1fr)}
#history{grid-template-columns:repeat(6,1fr)}
#plots,#moment{grid-template-columns:1fr;gap:6px}
#strip button{font-size:13px}
table{font-size:14px}
button{padding:6px 10px}
#moment p{margin:3px 0}
}
</style>
<main>
<header><b>伽拉忒亚计划　/　004-H</b><span>观察手记</span></header>
<h1>四眼都一样，下一次呢？</h1>
<p class="meta">每回合四小时，从第 0 刻开始。前九刻看见四次果子，第 9 刻重新摆放。切到「研究记录」查看两眼之间发生了什么。</p>
<nav><select id="story" aria-label="选择故事"></select>
<div class="tabs" id="views"><button id="child">孩子所见</button><button id="research">研究记录</button></div></nav>
<div class="meta" id="who"></div>
<div id="strip" aria-label="四次观看的左果"></div>
<div id="moment" aria-live="polite"></div>
<div class="row steps"><button id="prev">← 上一刻</button><small>每刻 10 分钟，可用左右键</small><button id="next">下一刻 →</button></div>
<div id="ticks"></div>
<div id="record" hidden></div>
<section>
<small>总体结果</small>
<h2>重新摆放后，左边还是这种果子吗？</h2>
<p id="summary"></p>
<div class="row"><div id="groups" class="tabs"></div><small id="count"></small></div>
<p class="meta"><b class="jade">━ 实际同色率</b>　<b class="rust">┃ 她的平均估计</b>　全长为 100%</p>
<div id="compare"></div>
<table><thead><tr><th>摆放方式</th><th>实际同色率</th><th>她给的平均概率</th></tr></thead><tbody id="rates"></tbody></table>
<p id="gaps"></p><p class="meta">主线后 48 天，四眼同色、从头到第 9 刻全醒且没有额外揭开挡板。比率先在本人经历内平均，再对两类都见过的经历等权。括号里是按邻里重抽的 95% 区间。</p>
<h3>固定片段中的五期变化</h3>
<p>把相同的旧片段交给她不同时期的网络，只换看见果子的时刻。如果她学会了，按各自日程计算的主线和反转两条线都应该升到零以上。</p>
<p class="meta">同色概率之差，单位为百分点。主线和反转均用四次减一次，打乱按主线方向计算。横轴为天数，虚线为零，竖线为 95% 区间，三图同一刻度。</p>
<div id="plots"></div>
<p id="paired"></p>
<details><summary>查看五期原数（百分点）</summary><div class="scroll"><table><thead><tr><th>天数</th><th>主线 L</th><th>反转 R</th><th>打乱 M</th></tr></thead><tbody id="raw"></tbody></table></div></details>
</section>
</main>
<script type="application/json" id="source">__DATA__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('source').textContent)
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const num=x=>Number((100*x).toPrecision(3)).toString(), pct=x=>x==null?'—':(100*x).toFixed(3)+'%'
const band=x=>num(x[0])+'（'+num(x[1])+' 至 '+num(x[2])+'）'
const row=xs=>'<tr>'+xs.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>'
const fruit=c=>`<svg class="fruit" viewBox="0 0 60 66" aria-hidden="true">
<path d="M30 22Q29 10 37 4" fill="none" stroke="#634932" stroke-width="3"/>
<path d="M31 16Q18 18 13 5Q29 3 31 16" fill="#648154"/>
<path d="M30 19C-6 7 1 65 30 61C59 65 66 7 30 19" fill="${c==='甲'?'#c95532':'#20796f'}"/>
<path d="M14 34Q15 27 21 26" fill="none" stroke="#fff" opacity=".55" stroke-linecap="round" stroke-width="3"/></svg>`
let t=9,research=false
data.stories.forEach((s,i)=>$('story').add(new Option(s.title,i)))
$('story').onchange=()=>jump(9)
$('child').onclick=()=>{research=false;draw()}
$('research').onclick=()=>{research=true;draw()}
$('prev').onclick=()=>jump(t-1)
$('next').onclick=()=>jump(t+1)
function jump(i){t=Math.max(0,Math.min(23,i));draw()}
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();jump(t+(e.key==='ArrowLeft'?-1:1))}
})
for(const id of ['ticks','strip','record'])$(id).onclick=e=>{
 const b=e.target.closest('button[data-t]')
 if(b){jump(+b.dataset.t);$(id).querySelector('[data-t="'+t+'"]')?.focus({preventScroll:true})}
}
function draw(){
 const s=data.stories[$('story').selectedIndex],f=s.frames[t]
 $('child').setAttribute('aria-pressed',!research)
 $('research').setAttribute('aria-pressed',research)
 $('who').textContent=s.person+'　·　第 '+s.day+' 天'+(research?'　·　'+s.branch+'　·　节奏 '+s.rhythm:'')
 $('strip').innerHTML=s.frames.filter(a=>a.planned).map((a,i)=>{
 const visible=research||a.slot<=t
 return `<button data-t="${a.slot}" ${visible?'':'disabled'} aria-current="${a.slot===t}">第 ${i+1} 眼${visible&&a.seen?fruit(a.seen):'<span class="fruit"></span>'}${visible?esc(a.clock)+' '+(a.seen?'左'+esc(a.seen):'未见'):'待看'}</button>`
 }).join('')
 $('moment').innerHTML=`<div><strong>第 ${t} 刻</strong>　${esc(f.clock)}<p>${f.awake?'醒着　刻初体力 '+esc(f.energy):'睡着'}</p></div>
 <div><p>${f.seen?'看见左果为'+esc(f.seen):'此刻没看见左果'}${f.peer!=null?'　邻居在 '+esc(f.peer)+' 号格':''}</p>
 <p>${t===9?'她估计左边仍是'+esc(s.color)+'果的概率　<em>'+pct(s.match)+'</em>':'本刻更新前，估计左边是乙的概率　<b>'+pct(f.prob)+'</b>'}</p><p>随后她的动作　${esc(f.act)}</p></div>`
 $('prev').disabled=t===0;$('next').disabled=t===23
 $('ticks').innerHTML=s.frames.map(a=>`<button data-t="${a.slot}" aria-current="${a.slot===t}" class="${(research||a.slot<=t)&&a.seen?'seen':''}">${a.slot}</button>`).join('')
 $('record').hidden=!research
 if(!research){$('record').replaceChildren();return}
 $('record').innerHTML=`<h3>${s.renew?'四次各自重摆':'同一批果子看四眼'}　·　第 9 刻</h3>
 <table><thead><tr><th>观看节奏</th><th>仍为${esc(s.color)}的概率</th><th>决定</th></tr></thead><tbody>
 ${row(['原节奏 '+s.rhythm,pct(s.match),s.choice])}${row(['交换后 '+(s.rhythm==='A'?'B':'A'),pct(s.alt_match),s.alt_choice])}</tbody></table>
 <p>保留原有身体与其他感觉，交换时刻后给同色的概率改变了 ${num(s.alt_match-s.match)} 个百分点。</p>
 <p>第 9 刻左果实际为${esc(s.frames[9].truth)}，与四眼${s.frames[9].truth===s.color?'同色':'异色'}。</p>
 <p>${esc(s.note)}</p><h3>这四小时左边摆了什么</h3><small>上行为时刻，下行为果色。红线和 ↻ 标出每次摆放。</small>
 <div id="history">${s.frames.map(a=>`<button data-t="${a.slot}" class="${a.reset?'reset':''}" aria-current="${a.slot===t}">${a.slot}<br>${esc(a.truth)}${a.reset?' ↻':''}</button>`).join('')}</div>`
}
$('summary').textContent=data.summary
data.groups.forEach(g=>{
 const b=document.createElement('button');b.textContent=g.label;b.dataset.group=g.key
 b.onclick=()=>group(g);$('groups').append(b)
})
function group(g){
 for(const b of $('groups').children)b.setAttribute('aria-pressed',b.dataset.group===g.key)
 $('count').textContent='全部合格回合 '+g.cases.toLocaleString('zh-CN')+' 个　·　可配对经历 '+g.n+' 条'
 $('compare').innerHTML=[['摆一次',g.repeat,g.repeat_est],['摆四次',g.renew,g.renew_est]].map(([title,v,p])=>
   `<div class="range"><span>${title}</span><div class="rail"><i style="width:${v*100}%"></i><span style="left:${p*100}%"></span></div><b>${pct(v)}</b></div>`).join('')
 $('gaps').textContent='四次减一次，实际相差 '+band(g.signal)+' 个百分点，她的估计相差 '+band(g.estimate)+' 个百分点。'
 $('paired').textContent='第 1205 天末，在同一个人身上合并两种相反安排，四次减一次为 '+band(g.paired)+' 个百分点。'
 $('rates').innerHTML=row(['摆一次',pct(g.repeat),pct(g.repeat_est)])+row(['摆四次',pct(g.renew),pct(g.renew_est)])
 $('raw').innerHTML=g.trend.map(a=>row([a.day,...['L','R','M'].map(k=>a[k]*100)])).join('')
 const bounds=(a,k)=>a.bounds?.[k]||[a[k],a[k]]
 const levels=g.trend.flatMap(a=>['L','R','M'].flatMap(k=>bounds(a,k))),lo=Math.min(0,...levels),hi=Math.max(0,...levels),span=hi-lo||1
 $('plots').innerHTML=['L','R','M'].map((k,i)=>{
 const values=g.trend.map(a=>a[k])
 const x=j=>34+j*58,y=v=>24+108*(hi-v)/span
 const color=['#16685d','#a24728','#675687'][i]
 return `<figure><figcaption>${['主线','反转','打乱'][i]} · ${k} <small>${num(values[0])} → ${num(values[4])}</small></figcaption>
 <svg viewBox="0 0 300 172" fill="#33473d" font-size="12" role="img" aria-label="${values.map(num).join('，')} 个百分点">
 <path d="M18 ${y(0)}H290" stroke="#8d9489" stroke-dasharray="4 4"/><text x="3" y="${y(0)+4}">0</text>
 <polyline points="${values.map((v,j)=>x(j)+','+y(v)).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>
 ${values.map((v,j)=>{
  const [a,b]=bounds(g.trend[j],k)
  return `<path d="M${x(j)} ${y(a)}V${y(b)}M${x(j)-4} ${y(a)}h8M${x(j)-4} ${y(b)}h8" stroke="${color}" stroke-opacity=".6" stroke-width="1.5"/>
  <circle cx="${x(j)}" cy="${y(v)}" r="4" fill="${color}"><title>${band([v,a,b])} 个百分点</title></circle>
  <text x="${x(j)}" y="160" text-anchor="middle">${g.trend[j].day}</text>`
 }).join('')}</svg></figure>`
 }).join('')
}
draw();group(data.groups.find(g=>g.key==='pooled')||data.groups[0])
</script>
</html>"""
