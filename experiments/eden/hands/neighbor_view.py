"""Standalone notebook for the two neighbour forecasts."""
import json
from pathlib import Path


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-D　认识其他个体</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#faf8f0;color:#22352f;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;--green:#126860;--line:#d7d7c9;--rust:#984320}
main{width:min(1040px,92%);margin:4vw auto 80px;border-top:3px solid}
h1,h2,h3{font-family:"Songti SC",SimSun,serif;line-height:1.4;margin:.45em 0}
h1{font-size:clamp(26px,4vw,46px)}h1 span,h2 span{font:normal .69em Georgia;color:var(--rust);margin-right:.65em}
h2{font-size:25px}h3{font-size:20px}
p{margin:.6em 0;max-width:52em}small,.muted,caption{font-size:14px;color:#53635c}
section{margin-top:32px;border-top:1px solid #8c978e;padding-top:16px}
button,select{font:inherit;color:inherit;background:transparent;border:1px solid #adb8ad;
padding:6px 13px;border-radius:5px;cursor:pointer;max-width:100%}
button:hover{border-color:var(--green)}button[aria-pressed=true],#reveal{background:var(--green);color:white;border-color:var(--green)}
.bar,.options{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.bar{justify-content:space-between;gap:14px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:15px;text-align:right}
th,td{border-bottom:1px solid var(--line);padding:10px 8px}
th:first-child,caption{text-align:left}caption{padding:12px 0 4px}
thead th{font-weight:500;color:#53635c}
.score,.selected{background:#e3eee6;color:#105a51;font-weight:700}
#peers{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
article{border-top:3px solid var(--accent);padding:12px clamp(10px,2vw,23px) 20px;background:#fffef9}
article:first-child{--accent:var(--green)}article:last-child{--accent:var(--rust)}
article h3,strong{color:var(--accent)}strong{font: bold 32px Georgia;display:block}
.yard{display:grid;grid-template-columns:repeat(5,1fr);width:47%;max-width:210px;border:1px solid var(--line);gap:1px;background:var(--line)}
.yard div{position:relative;aspect-ratio:1;background:#f9f8ef;color:#52634f;font-weight:bold;text-align:center;font-size:14px}
.yard .tree{background:#dfe7d7}
.yard i{position:absolute;bottom:3%;right:4%;width:39%;aspect-ratio:1;border-radius:50%;background:var(--accent);box-shadow:0 0 0 1px white}
.yard i.old{background:transparent;border:1px dashed var(--accent)}
.forecast{flex:1}.answer{font-weight:bold;color:var(--accent)}
.meter{margin:7px 0;height:6px;border-radius:4px;background:#e4e6dc;overflow:hidden}
.meter div{height:100%;background:var(--accent)}
.curve{margin:16px 0 0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-left:3px solid var(--green);background:#e9f0e7}
.curve div{padding:8px 14px;border-right:1px solid #c9d3c6}
.curve b{display:block;font:normal 25px Georgia;color:var(--green)}
#lead{font-size:18px;color:var(--green)}
#question{margin-bottom:2px;font-weight:600}
details{margin:1em 0}summary{cursor:pointer;color:var(--green)}
article .record{height:2.8em;font-size:14px}
article table{font-size:14px}article th,article td{padding:6px 1px;text-align:center}
#case{flex:1;min-width:0}
@media(max-width:750px){
#peers{grid-template-columns:1fr}
#scores thead{display:none}
#scores tr{display:block;margin:12px 0;border-top:1px solid #97a799}
#scores th,#scores td{display:flex;justify-content:space-between;flex-wrap:wrap;gap:4px}
#scores td:before{content:attr(data-label);color:#53635c;font-weight:400}
button{padding:6px 9px}article table{font-size:13px}
.curve div{padding:6px 4px}.curve b{font-size:18px}.curve small{font-size:12px}
#case{flex-basis:100%} .forecast small{font-size:13px}
}
</style>
<main>
<p class="muted">第 782 至 821 天　／　相处 24 天 · 测试 16 天</p>
<h1><span>004-D</span>认识其他个体</h1>
<p id="lead"></p>
<section>
<div class="bar"><h2><span>01</span>预测与对照</h2>
<div id="task" class="options" role="group" aria-label="预测问题"></div></div>
<p id="question"></p><p id="note" class="muted"></p>
<div class="curve" id="curve"></div>
<small>同一批新布局问题，分别用相处前和相处各阶段结束时的记录来答。两批合计，分数越低越准。</small>
<div id="scores"></div>
<details><summary>三种对照怎样读</summary>
<p>互换归属，把以往见过的两位同伴的纹理对调后再学一遍。两人平均，把她在同一时段给两位同伴的概率取平均。合并学习，从头把两人的纹理当成一种。每个对照都回答相同的问题。</p>
<p>平方误差按同伴、布局和成长经历依次等权。95% 区间按邻里整组重抽。初测和复测中都要分别胜过三种对照，区间下限大于零，两个布局方向也要一致。</p></details>
</section>
<section>
<h2><span>02</span>她眼中的两位同伴</h2>
<div id="examples">
<div class="bar"><label for="case">观察记录</label><select id="case"></select></div>
<p id="who"></p><p class="muted" id="detail"></p>
<div class="bar">
<div class="options" id="layout" role="group" aria-label="新布局">新布局</div>
<div class="options" id="days" role="group" aria-label="已相处天数">已相处</div>
</div>
<p class="muted">切换天数，比较各次存档对同一道测试题的预测。甲、乙表示果树，实心点表示同伴。编号仅供查阅，预测时只能看到纹理和时段。</p>
<div class="bar"><b id="phase"></b><button id="reveal"></button></div>
<div id="peers" aria-live="polite"></div>
</div>
<p id="empty" hidden>本题暂无配对记录。</p>
</section>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const {tasks,lead}=JSON.parse(document.getElementById('data').textContent);
const get=id=>document.getElementById(id);
const days=[0,4,12,24];
let task,layout,index,day,shown;
function add(parent,tag,value,cls=''){
  const el=document.createElement(tag);
  el.textContent=value??'—';
  el.className=cls;
  parent.append(el);
  return el;
}
function choices(id,values,change){
  for(const [key,label] of values){
    const btn=add(get(id),'button',label);
    btn.value=key;
    btn.onclick=()=>change(key);
  }
}
function selectButton(id,key){
  for(const btn of get(id).querySelectorAll('button'))
    btn.setAttribute('aria-pressed',String(btn.value===String(key)));
}
function number(n){return n==null?'—':n.toFixed(4)}
function percent(n){return n==null?'—':(100*n).toFixed(1)+'%'}
function interval(pair){return pair?'['+pair.map(number).join(', ')+']':'—'}
function table(title,labels,rows,highlight=-1){
  const t=add(get('scores'),'table','');
  add(t,'caption',title);
  const head=t.createTHead().insertRow();
  labels.forEach(label=>add(head,'th',label).scope='col');
  const body=t.createTBody();
  for(const values of rows){
    const row=body.insertRow();
    values.forEach((v,i)=>{
      const cell=add(row,i?'td':'th',v,i===highlight?'score':'');
      if(i)cell.dataset.label=labels[i];
      else cell.scope='row';
    });
  }
}
function switchTask(key){
  task=key; layout='mirror_x'; index=0; day=24; shown=false;
  selectButton('task',key);
  const {rows,note,cases}=tasks[key];
  get('question').textContent=key==='fruit'?
    '如果同伴走到树下进食，会吃甲果还是乙果？只在看到取食结果时计分。':
    '接下来的十分钟，同伴会移步还是留在原格？要连续两帧都能看清才计分。';
  get('note').textContent=note;
  get('curve').replaceChildren();
  tasks[key].scores.forEach((s,i)=>{
    const cell=add(get('curve'),'div','');
    add(cell,'small',i?'相处 '+days[i]+' 天':'初遇前');
    add(cell,'b',number(s));
  });
  get('scores').replaceChildren();
  const controls=['互换归属','两人平均','合并学习'];
  table('相处 24 天后的 Brier 分数 · 越低越准',['组别','成长经历','邻里组','原预测',...controls,'通过判据'],
    rows.map(r=>[r.group,r.n,r.clusters,...[r.actual,r.swap,r.mean,r.merged].map(number),
      r.pass==null?'—':r.pass?'是':'否']),3);
  if(rows.some(r=>r.gains?.length))
    table('改善的 95% 区间 · 对照分数减去原预测分数，正值表示原预测更准',['组别',...controls],
      rows.map(r=>[r.group,...controls.map((_,i)=>interval(r.gains?.[i]))]));
  get('case').replaceChildren();
  cases.forEach((c,i)=>add(get('case'),'option',c.title).value=i);
  get('examples').hidden=!cases.length;
  get('empty').hidden=!!cases.length;
  draw();
}
function peer(p){
  const card=add(get('peers'),'article','');
  const target=task==='fruit'?'乙果':'移步';
  const heading=add(card,'div','','bar');
  add(heading,'h3','同伴 '+p.id+'　纹理 '+p.mark);
  add(heading,'small',p.stamp);
  const d=days.indexOf(day), [seen,yes]=p.visits[d];
  add(card,'div','已看见这位同伴 '+seen+' 次'+(task==='fruit'?'取食':'行动')+'，其中'+target+' '+yes+' 次','muted');
  const scene=add(card,'div','','bar');
  const yard=add(scene,'div','','yard');
  const trees=layout==='mirror_x'?[9,15]:[15,9];
  const position=shown?p.end:p.start;
  yard.setAttribute('role','img');
  yard.setAttribute('aria-label','同伴在第'+(Math.floor(position/5)+1)+'行第'+(position%5+1)+'列');
  for(let i=0;i<25;i++){
    const tree=trees.indexOf(i);
    const cell=add(yard,'div',['甲','乙'][tree]??'',tree>=0?'tree':'');
    if(i===position)add(cell,'i','');
    else if(shown&&i===p.start)add(cell,'i','','old');
  }
  const forecast=add(scene,'div','','forecast');
  add(forecast,'small',target+'概率');
  add(forecast,'strong',percent(p.p[d]));
  const meter=add(forecast,'div','','meter');
  add(meter,'div','').style.width=100*p.p[d]+'%';
  add(forecast,'small','两人平均 '+percent(p.mean[d]));
  if(shown){
    add(forecast,'div','实际'+(task==='fruit'?['吃甲果','吃乙果']:['留下','移步'])[p.y],'answer');
    add(card,'p',p.result,'record');
  }
  const history=add(card,'table','');
  const top=history.createTHead().insertRow(), bottom=history.createTBody().insertRow();
  add(top,'th','相处'); add(bottom,'th',target);
  days.forEach((d,i)=>{
    const cls=d===day?'selected':'';
    add(top,'th',d+' 天',cls); add(bottom,'td',percent(p.p[i]),cls);
  });
}
function draw(){
  const c=tasks[task].cases[index];
  get('peers').replaceChildren();
  if(!c)return;
  selectButton('layout',layout); selectButton('days',day);
  get('who').textContent=c.who; get('detail').textContent=c.note;
  get('phase').textContent=shown?'行动后 · 虚线圈标出离开的格子':'行动前';
  get('reveal').textContent=shown?'回到行动前':'揭晓实际行动';
  get('reveal').setAttribute('aria-expanded',String(shown));
  c.layouts[layout].forEach(peer);
}
get('lead').textContent=lead;
choices('task',Object.entries(tasks).map(([k,t])=>[k,t.title]),switchTask);
choices('layout',[['mirror_x','甲在右上'],['mirror_y','甲在左下']],key=>{layout=key;shown=false;draw()});
choices('days',days.map(d=>[d,d+' 天']),d=>{day=d;draw()});
get('case').onchange=e=>{index=e.target.selectedIndex;shown=false;draw()};
get('reveal').onclick=()=>{shown=!shown;draw()};
switchTask('fruit');
</script></html>"""


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "results" / "neighbors"
    data = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    (folder / "004-D.html").write_text(render(data), encoding="utf-8")
