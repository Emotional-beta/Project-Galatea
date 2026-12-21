"""Build the standalone paired yard viewer from the scored scenes."""
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-C　换了院子以后</title>
<style>
*{box-sizing:border-box}
body{margin:auto;padding:clamp(14px,4vw,48px) 4%;max-width:1060px;background:#f7f5eb;color:#173f37;font:16px/1.65 "PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
h1,h2,h3,p{margin:0}
h1,h2{font-family:"Songti SC",SimSun,serif}
h1{font-size:clamp(22px,5vw,42px)}
header{border-top:4px solid;padding:16px 0 22px}
header p{margin-top:6px;max-width:49em}
section{border-top:1px solid #b6c4b8;padding:18px 0 26px}
h2{font-size:21px}
.row,.legend,.nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}
.row,.nav{justify-content:space-between}
.legend,small,#time,article p{font-size:14px;color:#48615b}
i{display:inline-block;width:20px;height:9px;margin-right:6px;background:#236759}
i.rev{background:#b35331}
#bars{margin-top:12px}
.pair{display:grid;grid-template-columns:minmax(86px,20%) 1fr;align-items:center;padding:6px 0;border-top:1px solid #dedfd3}
.metric{display:grid;grid-template-columns:1fr 146px;align-items:center;font-size:14px;text-align:right}
.track{background:#e4e6dc;height:10px}
.track i{display:block;height:100%}
button,select{font:inherit;color:inherit;background:#fffef7;border:1px solid #b6c4b8;border-radius:5px;cursor:pointer;padding:5px 12px;max-width:100%}
button:hover:enabled,select:hover{border-color:#236759}
button:disabled{opacity:.4;cursor:default}
:focus-visible{outline:3px solid #c87642;outline-offset:2px}
#note{margin:9px 0 14px}
.nav{background:#e6ebe1;padding:9px;border-radius:7px}
#time{flex:1;text-align:center}
#yards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0}
article{background:#fffef7;border:1px solid #d7ddd2;border-radius:9px;text-align:center;padding:12px 6px}
h3{font-size:17px}
article svg{display:block;margin:10px auto;width:100%;max-width:250px}
strong{color:#a14220}
.legend svg{height:24px;width:24px;vertical-align:middle}
#steps{display:grid;gap:4px;margin:12px 0}
#steps button{padding:5px 1px;font-size:13px;line-height:1.4}
#steps span{display:block;border-top:1px solid #ccd6cb;padding:5px 0}
#steps [aria-current=true]{background:#174d43;color:white}
#steps [aria-current=true] strong{color:#ffdcb1}
@media(max-width:600px){
body{font-size:15px}.metric{grid-template-columns:1fr 113px;font-size:12px}
#yards{gap:6px}h3{font-size:15px}article p,.legend,#time{font-size:12px}
.nav{gap:4px;padding:6px}.nav button{padding:6px}#steps{grid-template-columns:repeat(5,1fr)!important}
}
</style>
<header><h1>004-C　换了院子以后</h1><p id="lead"></p></header>
<section>
<div class="row"><h2>过去的经验帮了多少</h2>
<select id="metric" aria-label="比较指标">
<option value="bout">首段连续操作落果</option>
<option value="direct">前两下落果</option>
<option value="fresh">14 天内吃到新落果</option>
</select>
<div class="legend"><span><i></i>原规则</span><span><i class="rev"></i>反转</span></div></div>
<div id="bars"></div>
<small>每行都是同一批可布置的成长经历，未动手者也计入分母。读取开关只影响第 768 天之前的工具记录。两种机构在动手前看起来一样。</small>
</section>
<section>
<div class="row"><h2>同一个孩子，两条轨迹</h2><select id="pick" aria-label="选择片段"></select></div>
<p id="note"></p>
<div class="nav"><button id="prev">← 上一刻</button><b id="time" aria-live="polite"></b><button id="next">下一刻 →</button></div>
<div id="yards"></div>
<div class="legend" id="key"></div>
<small>院图显示行动前的位置和篮况，体力取刻末值，加号表示消化到账。能选工具时列出动作概率。下方两行依次对应左院和右院。点选刻数或按方向键 ← → 回看。</small>
<div id="steps"></div>
</section>
<script>
const data = __SCENES__;
const el = id => document.getElementById(id);
const esc = v => String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
el('lead').textContent = data.lead;
function metric(count,rev){
  const pct = 100*count/data.n;
  return `<div class="metric" aria-label="${rev?'反转':'原规则'}">
    <div class="track"><i class="${rev?'rev':''}" style="width:${pct}%"></i></div>
    <span>${count}/${data.n}　${pct.toFixed(1)}%</span></div>`;
}
function bars(){
  el('bars').innerHTML = data.bars.map(b => `<div class="pair"><b>${esc(b.label)}</b>
    <div>${b[el('metric').value].map((count,i)=>metric(count,i===1)).join('')}</div></div>`).join('');
}
el('metric').onchange=bars;
bars();
const icons = {
  '孩子':'<circle cx="20" cy="12" r="8" fill="#193b40"/><path d="M8 35Q8 21 20 21T32 35Z" fill="#193b40"/>',
  '树':'<path stroke="#7d5237" stroke-width="5" d="M20 21V37"/><path fill="#448266" d="M20 3Q45 29 20 29T20 3"/>',
  '工具':'<g fill="none" stroke="#845230" stroke-width="4"><circle cx="15" cy="20" r="10"/><path d="M5 20H25M15 10V30M33 32V9H28"/></g>',
  '篮中果':'<circle cx="20" cy="15" r="10" fill="#d55923"/><path fill="#966138" d="M3 21H37L32 34H8Z"/>'
};
function icon(name,x,y,size){
  return `<svg x="${x}" y="${y}" width="${size}" height="${size}" viewBox="0 0 40 40">${icons[name]}</svg>`;
}
el('key').innerHTML = Object.keys(icons).map(k=>`<span>${icon(k,0,0,24)}${k}</span>`).join('');
let scene,index,frameCount;
function yard(f){
  let grid = '';
  for(let p=0;p<25;p++){
    const items=[];
    if(scene.trees.includes(p)) items.push('树');
    if(scene.site===p){
      items.push('工具');
      if(f.full) items.push('篮中果');
    }
    if(f.pos===p) items.push('孩子');
    const size=items.length>1?23:34;
    grid+=`<g transform="translate(${p%5*50} ${Math.floor(p/5)*50})">
      <rect width="48" height="48" rx="4" fill="${p===f.pos?'#f4d7ad':'#e9eee2'}"/>
      ${items.map((name,j)=>icon(name,items.length===1?7:j%2*23+1,items.length===1?7:items.length===2?12:j===2?24:1,size)).join('')}</g>`;
  }
  return `<svg viewBox="0 0 248 248" role="img" aria-label="孩子在第${Math.floor(f.pos/5)+1}行第${f.pos%5+1}列，${f.full?'篮中有果':'空篮'}">${grid}</svg>`;
}
function action(f){
  return (f.eat?'<strong>吃篮果</strong>':esc(f.action))+(f.drop?'<strong> 落果</strong>':'')+(f.gain?'<strong> +'+f.gain+'</strong>':'');
}
function show(i){
  index=Math.max(0,Math.min(frameCount-1,i));
  const t=scene.start+index, mins=(480+10*t)%1440;
  const pad=n=>String(n).padStart(2,'0');
  el('time').textContent=`${scene.who} · 第 ${Math.floor(t/144)+1} 天 ${pad(Math.floor(mins/60))}:${pad(mins%60)} · 世界刻 ${t}`;
  el('prev').disabled=index===0;
  el('next').disabled=index===frameCount-1;
  el('yards').innerHTML=scene.branches.map(b=>{
    const f=b.frames[index];
    const q=f.prob.map(x=>(100*x).toFixed(1)+'%');
    const chance=f.prob[0]+f.prob[1]>0 ? `<p>转 ${q[0]} · 拉 ${q[1]} · 其他 ${q[2]}</p>`:'';
    return `<article><h3>${esc(b.label)}</h3>${yard(f)}<b>${action(f)}</b>
      <p>${f.holding?'手里有东西':'空手'} · ${f.full?'篮中有果':'空篮'}</p><p>体力 ${f.energy}</p>${chance}</article>`;
  }).join('');
  Array.from(el('steps').children).forEach((button,j)=>button.setAttribute('aria-current',String(j===index)));
}
function selectScene(){
  scene=data.cases[el('pick').selectedIndex];
  el('note').textContent=scene.note;
  frameCount=scene.branches[0].frames.length;
  const steps=el('steps');
  steps.replaceChildren();
  steps.style.gridTemplateColumns=`repeat(${frameCount},minmax(0,1fr))`;
  for(let j=0;j<frameCount;j++){
    const button=document.createElement('button');
    button.innerHTML=`第 ${j+1} 刻`+scene.branches.map(b=>`<span>${action(b.frames[j])}</span>`).join('');
    button.onclick=()=>show(j);
    steps.append(button);
  }
  show(scene.focus);
}
data.cases.forEach(c=>el('pick').add(new Option(c.title)));
el('pick').onchange=selectScene;
el('prev').onclick=()=>show(index-1);
el('next').onclick=()=>show(index+1);
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT'||e.altKey||e.metaKey||e.ctrlKey) return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();
    show(index+(e.key==='ArrowLeft'?-1:1));
    if(el('steps').contains(e.target)) el('steps').children[index].focus();
  }
});
selectScene();
</script>
</html>"""


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "results" / "transfer"
    data = json.loads((root / "scenes.json").read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (root / "004-C.html").write_text(PAGE.replace("__SCENES__", payload), encoding="utf-8")
