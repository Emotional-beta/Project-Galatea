"""Offline reading page for the mutual influence study."""
import json
from pathlib import Path


def render(data) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-E　相互影响</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#faf8f0;color:#22352f;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;--green:#126860;--rust:#984320;--line:#d7d7c9;overflow-wrap:anywhere}
main{width:min(1000px,92%);margin:4vw auto 80px;border-top:3px solid}
h1,h2,h3{font-family:"Songti SC",SimSun,serif;line-height:1.4;margin:.5em 0}
h1{font-size:clamp(30px,5vw,48px);letter-spacing:.08em}
h2{font-size:26px}h3{font-size:21px}
p{max-width:50em;margin:.55em 0}
small,.muted,dt{color:#51635c;font-size:14px}
.bar,#tabs,#stages{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.bar{justify-content:space-between;margin:14px 0}
.folio{font:18px Georgia;letter-spacing:.09em;color:var(--rust)}
section{margin-top:32px;padding-top:8px;border-top:1px solid #8c978e}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:18px 0}
article{background:#fffef9;border-top:3px solid var(--accent,#83958c);padding:6px clamp(12px,2vw,24px) 16px}
dl{margin:12px 0 0}dl div{display:flex;justify-content:space-between;align-items:baseline;gap:10px;border-top:1px solid var(--line);padding:4px 0}
dd{margin:0;text-align:right;font-weight:600}
.value{font:30px Georgia;color:var(--green);margin-right:10px}
.loss{color:var(--rust)}
summary{cursor:pointer;color:var(--green);width:fit-content;padding:6px 0}
table{border-collapse:collapse;width:100%;font-size:15px}
td,th{border-bottom:1px solid var(--line);padding:4px;text-align:right}
td:first-child,th:first-child{text-align:left}
.porthole{border-left:3px solid var(--green);padding:.2em .9em;margin:1em 0;background:#e9eee7}
.porthole p,.porthole small{display:block;margin:0}
button,select{background:#fffef9;border:1px solid #a3afa5;color:inherit;font:inherit;
padding:6px 12px;border-radius:5px;cursor:pointer;max-width:100%;min-width:0}
button:hover:enabled{border-color:var(--green)}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}
button:disabled{cursor:default;opacity:.45}
#case{flex:1}
#stages button{flex:auto;font-size:15px}
#phase{font-weight:600;color:var(--green);margin:0 auto;text-align:center}
#stamp{font-weight:500;display:block;font-size:15px}
#boards article:first-child{--accent:var(--green)}
#boards article:last-child{--accent:var(--rust)}
#boards h3,.route{color:var(--accent)}
svg{display:block;width:min(100%,250px);margin:12px auto;color:var(--accent)}
#physio{padding-top:1em}
#chart{width:100%;max-width:none;margin:0;overflow:visible}
#readings article:first-child{--accent:var(--green)}
#readings article:last-child{--accent:var(--rust)}
#readings strong{color:var(--accent)}
#readings p{margin-bottom:0}
#readings{margin-top:4px}
.route{text-align:center;font-size:14px}
.legend{text-align:center;margin:0 auto}
aside{padding:14px 18px;border-left:3px solid #b7855d;background:#f3eee1;margin-top:24px}
@media(max-width:620px){.pair{grid-template-columns:1fr;gap:12px}button,select{padding:6px 8px}
#phase{order:-1;width:100%}section{margin-top:24px}}
</style>
<main>
<header class="bar"><span class="folio">004-E</span><small>第 822 至 917 天</small></header>
<h1>相互影响</h1>
<p id="lead"></p>
<section>
<h2>共同生活的 24 天</h2>
<p>每个孩子有 20 天可以和长辈隔窗相见，再独立生活 4 天。固定回放让孩子看到同一位长辈对她另一条路线的反应。双向相见时，长辈能看见她此刻走到哪里。</p>
<p>用固定回放时的身体不适减去双向互动时的不适。正值表示双向时更舒适，负值表示更难受。</p>
<div id="rows" class="pair"></div>
<p id="note" class="muted"></p>
<details><summary>从相互看见到改变走向，逐步还剩多少次？</summary>
<table><thead><tr><th>三刻比较</th><th>初测</th><th>复测</th></tr></thead><tbody id="funnel"></tbody></table>
<p class="muted">一刻是十分钟，同一对可以有多次机会。下方两种观察分别查看连续三刻的同状态比较和整段相处中的首次分歧。</p></details>
</section>
<section>
<div class="bar"><h2>逐刻观察</h2><div id="tabs" role="group" aria-label="观察方式"></div></div>
<p id="intro"></p>
<p id="empty" hidden>这一组暂无可查看的片段。</p>
<div id="book">
<div class="bar"><label for="case">片段</label><select id="case"></select></div>
<div class="porthole"><h3 id="who"></h3><p id="story"></p></div>
<div id="stages" role="group" aria-label="时间阶段"></div>
<div class="bar"><button id="prev">← 上一步</button>
<div id="phase" aria-live="polite"><span id="label"></span><span id="stamp"></span></div>
<button id="next">下一步 →</button></div>
<p id="detail"></p>
<div class="pair" id="boards"></div>
<p class="legend muted">圆点是起点，色块是落点，圆环表示停留。浅底标出中央九格。左右方向键可翻页。</p>
<p class="muted">图上方向按走路的人所在的院子画。隔窗看对面时，左右翻转。概率指本人已经决定迈步后，在感觉相同的可选方向中走这一边的概率。</p>
<div id="physio" hidden>
<h3>孩子改步以后的 24 小时</h3>
<p class="muted">从双向相见和固定回放的孩子第一次选了不同方向算起。横轴为经过的小时，阴影是体力低于 34 的时段所在区域。圆点标出下一餐，随后两刻才得到补给。</p>
<svg id="chart" role="img" aria-label="孩子在双向相见和固定回放的两条路线下，24 小时内的体力变化"></svg>
<div class="pair" id="readings"></div>
</div>
</div>
<aside>三刻比较先换给孩子看的落点，再把孩子两种走法的落点分别给同一状态的长辈看。整段相处则允许双方沿不同路线继续生活。两人都只按自己的走路习惯选方向，孩子的体力和困意没有传给长辈。</aside>
</section>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent);
function add(parent,tag,text,cls=''){
  const el=document.createElement(tag);
  el.textContent=text; el.className=cls; parent.append(el); return el;
}
const scaled=x=>(x>0?'+':'')+(x*10000).toFixed(3);
const count=x=>x.toLocaleString('zh-CN');
$('lead').textContent=data.lead;
$('note').textContent=data.note;
for(const r of data.rows){
  const card=add($('rows'),'article','');
  add(card,'h3',r.group);
  add(card,'span',scaled(r.gain),'value'+(r.gain<0?' loss':''));
  add(card,'small','每刻平均差 × 10,000');
  add(card,'p','95% 区间　'+scaled(r.low)+' 至 '+scaled(r.high),'muted');
  const list=add(card,'dl','');
  for(const [name,n] of [['共同生活记录',r.n],['可观察的三刻起点',r.opportunity],
    ['严格回传次数',r.strict],['出现严格回传的记录',r.strictPeople],
    ['长辈改变动作的记录',r.adjusted],['变化传回孩子的记录',r.feedback]]){
    const line=add(list,'div','');
    add(line,'dt',name); add(line,'dd',count(n));
  }
}
for(const row of data.funnel){
  const tr=add($('funnel'),'tr','');
  add(tr,'td',row[0]); for(const value of row.slice(1)) add(tr,'td',count(value));
}
function board(side,size){
  const card=add($('boards'),'article','');
  add(card,'h3',side.title);
  const {start:a,end:b}=side;
  const coord=i=>i<0?'格外':(Math.floor(i/size)+1)+' 行 '+(i%size+1)+' 列';
  const route=coord(a)+' → '+coord(b);
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 '+size*40+' '+size*40);
  svg.setAttribute('role','img'); svg.setAttribute('aria-label',route);
  card.append(svg);
  function shape(tag,attrs){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    svg.append(node);
  }
  const point=i=>[i%size*40+20,Math.floor(i/size)*40+20];
  for(let i=0;i<size*size;i++){
    const [x,y]=point(i), middle=Math.max(Math.abs(x-size*20),Math.abs(y-size*20))<=40;
    shape('rect',{x:x-18.5,y:y-18.5,width:37,height:37,rx:4,
      fill:i===b?'currentColor':middle?'#e3e9df':'#f3f1e9','fill-opacity':i===b?.28:1});
  }
  if(a>=0){
    const [x,y]=point(a);
    shape('circle',{cx:x,cy:y,r:5,fill:'currentColor'});
    if(a===b) shape('circle',{cx:x,cy:y,r:12,stroke:'currentColor','stroke-width':2,fill:'none'});
    else if(b>=0){
      const [u,v]=point(b), d=Math.hypot(u-x,v-y), angle=Math.atan2(v-y,u-x)*180/Math.PI;
      shape('path',{transform:'translate('+x+' '+y+') rotate('+angle+')',
        d:'M0 0 H'+d+' m-9 -7 9 7 -9 7',stroke:'currentColor','stroke-width':3,fill:'none','stroke-linejoin':'round'});
    }
  }
  add(card,'div',route,'route');
  add(card,'p',side.action);
  if(side.probability!=null) add(card,'div','动作概率　'+(side.probability*100).toFixed(2)+'%','muted');
  add(card,'p',side.caption,'muted');
}
let group,story,index;
function profile(){
  $('physio').hidden=!story?.profile;
  const svg=$('chart');
  svg.replaceChildren();$('readings').replaceChildren();
  if(!story?.profile)return;
  const w=Math.max(300,svg.clientWidth),h=225,x=i=>36+i*(w-56)/144,y=e=>h-30-(e-20)*(h-54)/60;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);
  function shape(tag,attrs,text){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    if(text!=null)node.textContent=text;
    svg.append(node);
  }
  function label(x,y,s,anchor='middle'){
    shape('text',{x,y,'text-anchor':anchor,fill:'#51635c','font-size':13},s);
  }
  shape('rect',{x:x(0),y:y(34),width:x(144)-x(0),height:y(20)-y(34),fill:'#f2e5d9'});
  label(0,14,'体力','start');
  for(const e of [20,34,50,65,80]){
    shape('path',{d:'M'+x(0)+' '+y(e)+' H'+x(144),stroke:e===34?'#bb9173':'#d7d7c9'});
    label(28,y(e)+4,e,'end');
  }
  for(const i of [0,36,72,108,144])label(x(i),h-8,i/6+'h');
  for(const [i,row] of story.profile.entries()){
    const color=i?'#984320':'#126860';
    const points=row.energy.map((e,n)=>x(n)+','+y(e)).join(' ');
    shape('polyline',{points,fill:'none',stroke:color,'stroke-width':i?2.3:2.8,
      'stroke-linejoin':'round','stroke-dasharray':i?'6 4':'none'});
    if(row.meal<=144)shape('circle',{cx:x(row.meal),cy:y(row.energy[row.meal]),r:i?3:5,fill:color});
    const card=add($('readings'),'article','');
    add(card,'strong',row.name+(i?' · 虚线':' · 实线'));
    add(card,'p',row.caption);add(card,'small','低体力 '+row.low+' 分钟，平均每刻不适 '+row.cost.toFixed(5));
  }
}
window.addEventListener('resize',profile);
function mark(id,selected){
  Array.from($(id).children).forEach((el,i)=>el.setAttribute('aria-pressed',i===selected));
}
function show(i){
  if(!story||!story.steps[i]) return;
  index=i;
  const step=story.steps[i];
  mark('stages',i);
  $('prev').disabled=i===0;
  $('next').disabled=i===story.steps.length-1;
  $('label').textContent=(i+1)+' / '+story.steps.length+'　'+step.label;
  $('stamp').textContent='时间　'+step.stamp;
  $('detail').textContent=step.detail;
  $('boards').replaceChildren();
  board(step.left,step.size); board(step.right,step.size);
}
function choose(i){
  story=group.cases[i];
  profile();
  const empty=!story?.steps.length;
  $('empty').hidden=!empty; $('book').hidden=empty;
  if(empty) return;
  $('who').textContent=story.who; $('story').textContent=story.note;
  $('stages').replaceChildren();
  story.steps.forEach((s,j)=>add($('stages'),'button',s.label).onclick=()=>show(j));
  show(0);
}
function switchGroup(i){
  group=data.groups[i]; mark('tabs',i);
  $('intro').textContent=group.intro;
  $('case').replaceChildren();
  group.cases.forEach((c,j)=>add($('case'),'option',c.title).value=j);
  choose(0);
}
data.groups.forEach((g,i)=>add($('tabs'),'button',g.title).onclick=()=>switchGroup(i));
$('case').onchange=e=>choose(e.target.selectedIndex);
$('prev').onclick=()=>show(index-1);
$('next').onclick=()=>show(index+1);
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey) return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault(); show(index+(e.key==='ArrowLeft'?-1:1));
  }
});
switchGroup(0);
</script></html>"""


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "results" / "visits"
    data = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    (folder / "004-E.html").write_text(render(data), encoding="utf-8")
