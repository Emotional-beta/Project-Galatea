"""Build the offline paired observation and test figure."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "young"


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>隔夜换位 · 004-A</title>
<style>
*{box-sizing:border-box}body{background:#f7f5ec;color:#173936;margin:0;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1020px;padding:36px 5%;margin:auto}header,nav,.line{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
header{border-bottom:2px solid;padding-bottom:9px;letter-spacing:2px;font-size:13px}
h1,h2{font-family:Georgia,"Songti SC",SimSun,serif;margin:.5em 0;line-height:1.3}h1{font-size:clamp(38px,6vw,64px);letter-spacing:.09em}
p{max-width:45em;margin:12px 0 22px}small,footer{color:#526864;font-size:14px}nav{justify-content:start;margin:16px 0}
button{font:inherit;font-size:14px;border:1px solid #acbdb4;background:transparent;color:inherit;border-radius:5px;padding:7px 11px;cursor:pointer}
button:hover{border-color:#164d45}button[aria-pressed=true]{background:#164d45;color:white;border-color:#164d45}button:disabled{opacity:.35}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0 34px}
article{background:#fffef9;border-top:3px solid #22675d;padding:18px;min-width:0}article+article{border-color:#bf532e}
input{width:100%;accent-color:#17695e;margin:15px 0;cursor:pointer}strong{font-size:22px}b{color:#a53f1e}
.row{display:grid;grid-template-columns:5em 1fr 6em;align-items:center;padding:7px 0;gap:7px;font-size:14px}
.row span:last-child{text-align:right}i{display:block;height:9px;background:#eceee6}em{display:block;height:100%;background:#28776c}
.row:first-of-type em{background:#bd5027}svg{display:block;width:100%;height:125px}footer{border-top:1px solid #acbdb4;padding:15px 0}
#action{display:grid;align-content:center;height:125px}#action strong{font-size:28px}#summary{border-left:3px solid #bf532e;padding-left:14px}
@media(max-width:720px){.grid{grid-template-columns:1fr}main{padding:20px 4%}article{padding:14px}button{padding:7px 8px}}
</style>
<main>
<header><span>004-A　观察与操作</span><span>初测 / 46501</span></header>
<h1>隔夜换位</h1>
<p>昨天隔窗看长辈，今天关窗，装置移到小院另一侧，轮和柄的排列照旧。遮住长辈的手，孩子还能第一次尝试就让果子落入篮中吗？</p>
<nav id="cases" aria-label="个人历史"></nav>
<p id="summary"></p>
<nav id="conditions" aria-label="观察条件"></nav>
<div class="grid">
<article><small>第 659 天　/　隔窗观察</small><h2 id="view"></h2>
<div id="watch"></div>
<div id="panel"></div><div id="hand"></div><div id="fruit"></div>
<nav><button onclick="jump(0,0)">08:00</button><button onclick="jump(0,40)">14:40</button><button onclick="nextTouch()">下一次接触 ›</button></nav>
<small>跳转依据完整条件的接触记录。虚线表示偏转不可见，实线表示可见，橙色表示本刻发生变化。</small></article>
<article><small>第 660 天　/　换位测试</small><h2 id="result"></h2>
<div id="test"></div><div id="action"></div><div id="prob"></div>
<nav><button onclick="jump(1,start)">首次动手</button><button onclick="jump(1,start+1)">紧接一刻</button></nav>
<small>概率为抽签前的操作概率。测试摘录到首次动手后的第三刻，每刻 10 分钟。</small></article>
</div>
<h2>换位后，第一次就落果的有多少？</h2>
<p>合并初测和两批复测，按完整条件下看到的过程分组。每条个人历史都在四种条件下测试，分母包含未动手者。</p>
<div class="grid" id="groups"></div>
<footer>图中个案为事后选取。共同视野组能同时看到手与部件，两种线索指向同一处。斜视组能看到连续接触和落果，窗框挡住了至少一步的机械行程。另有 484 条历史未见完整过程。<br>记录来源　examples.csv　/　angle.csv</footer>
</main>
<script>
const data=__DATA__, angles=__ANGLES__, $=id=>document.getElementById(id)
const names={full:'完整',motion:'遮手',fruit:'只见果篮',solo:'无演示'}
const labels=['34 号 · 稳定童年','34 号 · 反复改变','87 号 · 反复改变']
let who=0,cond='motion',watch,test,start,idx=[0,0]
function buttons(id,items,value,fn){
  $(id).replaceChildren(...Object.entries(items).map(([key,label])=>{
    let b=document.createElement('button')
    b.textContent=label
    b.setAttribute('aria-pressed',key==value)
    b.onclick=()=>fn(key)
    return b
  }))
}
function choose(reset){
  buttons('cases',labels,who,k=>{who=+k;choose(true)})
  buttons('conditions',names,cond,k=>{cond=k;choose(false)})
  let record=data[who][cond]
  watch=data[who].full.filter(r=>r.op==='')
  test=record.filter(r=>r.op!=='')
  start=test.findIndex(r=>+r.op>=0)
  $('summary').textContent=[
    '稳定童年的 34 号在 08:00 斜看，窗框挡住了转轮的偏转。试着切换「完整」与「遮手」，看看第二天的第一步如何变化。',
    '同一个 34 号，经历另一种童年后，在 14:40 和 14:50 又正面看见轮转、柄拉和落果。遮手后，隔天先转再拉，首次就落果。',
    '87 号在 12:50 起正面看完两步。完整条件下，隔天仍先拉柄，直到 10:10 才落果。'
  ][who]
  $('result').textContent=test[start+1].drop==='True'?'首次尝试落果':'首次尝试未落果'
  jump(0,reset?[0,40,29][who]:idx[0]);jump(1,start)
}
function jump(day,n){
  let rows=day?test:watch
  idx[day]=n
  let r=rows[n],box=$(day?'test':'watch')
  box.innerHTML=`<div class="line"><button aria-label="上一刻" onclick="jump(${day},${n-1})" ${n===0?'disabled':''}>←</button><strong>${r.time.slice(-5)}</strong><button aria-label="下一刻" onclick="jump(${day},${n+1})" ${n===rows.length-1?'disabled':''}>→</button></div><input aria-label="${day?'测试':'观察'}时刻" type="range" min="0" max="${rows.length-1}" value="${n}" oninput="slide(${day},+this.value)">`
  draw(day)
}
function slide(day,n){
  idx[day]=n
  let box=$(day?'test':'watch'),rows=day?test:watch
  box.querySelector('strong').textContent=rows[n].time.slice(-5)
  let btn=box.querySelectorAll('button')
  btn[0].onclick=()=>jump(day,n-1)
  btn[1].onclick=()=>jump(day,n+1)
  btn[0].disabled=n===0;btn[1].disabled=n===rows.length-1
  draw(day)
}
function nextTouch(){
  let matches=watch.map((r,i)=>Math.abs(+r.contact)===1?i:-1).filter(i=>i>=0)
  jump(0,matches.find(i=>i>idx[0])??matches[0])
}
function row(label,value,caption){
  return `<div class="row"><span>${label}</span><i><em style="width:${100*value}%"></em></i><span>${caption}</span></div>`
}
function draw(day){
  if(day){
    let t=test[idx[1]]
    $('action').innerHTML=`<small>本人 · ${t.pos} 号格</small><strong>${['未操作','转轮','拉柄'][+t.op+1]}</strong><b>${t.drop==='True'?'落果':'本刻未落果'}${t.eat==='True'?' · 吃果':''}</b>`
    $('prob').innerHTML=[t.p_turn,t.p_pull].map((v,i)=>row(['转轮','拉柄'][i],+v,(100*v).toFixed(2)+'%')).join('')
    return
  }
  let n=idx[0],f=watch[n],r=data[who][cond][n]
  $('view').textContent=(+f.site===-9?'窗外不可见':+f.travel_left===-9?'斜视':'正面')+' · '+r.pos+' 号格'
  let fruit=v=>({'-9':'不可见','-1':'空','0':'果种 0','1':'果种 1'})[v]
  $('fruit').textContent='果篮　'+(+r.before===-9?'不可见':fruit(r.before)+' → '+fruit(r.after))
  $('hand').textContent='手　　'+({'-9':'不可见','0':'没有接触','-1':'接触左侧','1':'接触右侧'})[r.contact]
  $('panel').innerHTML=`<svg viewBox="0 0 320 120" role="img" aria-label="左右部件和偏转状态">${[-1,1].map(side=>{
    let v=+(side===-1?r.travel_left:r.travel_right),wheel=+r.wheel_x===side
    let title=+r.wheel_x===-9?'部件不可见':(wheel?'轮':'柄')+' · '+({'-9':'行程不可见','0':'未偏转','1':'转动','-1':'拉动'})[v]
    return `<g transform="translate(${160+side*78} 46)" stroke="${Math.abs(v)===1?'#bd5027':'#28776c'}" stroke-width="3" fill="none" stroke-dasharray="${v===-9?'5 4':'none'}">
    ${+r.wheel_x===-9?'<rect x="-30" y="-25" width="60" height="50" rx="5"/>':wheel?'<circle r="28"/><path d="M0 -28V28 M-28 0H28"/>':'<path d="M-26 -19H26 M0 -19V24 M-14 24H14"/>'}
    ${+r.contact===side?'<circle cy="-38" r="5" fill="#bd5027" stroke="none"/>':''}
    <text y="55" fill="#173936" stroke="none" font-size="14" text-anchor="middle">${side<0?'左':'右'}${title}</text></g>`
  }).join('')}</svg>`
}
$('groups').innerHTML=['clear','slant'].map((view,i)=>{
  let rows=angles.filter(r=>r.view===view)
  return `<article><small>${rows[0].n} 条个人历史</small><h2>${i?'斜视':'共同视野'}</h2>`+Object.keys(names).map(c=>{
    let r=rows.find(r=>r.condition===c)
    return row(names[c],r.success/r.n,r.success+' · '+(100*r.success/r.n).toFixed(1)+'%')
  }).join('')+'</article>'
}).join('')
choose(true)
</script></html>"""


def main():
    records = [{}, {}, {}]
    for row in read("examples.csv"):
        index = [("34", "stable"), ("34", "change"), ("87", "change")].index(
            (row["id"], row["file"].split("-")[0]))
        records[index].setdefault(row["condition"], []).append(row)
    html = PAGE.replace("__DATA__", json.dumps(records)).replace(
        "__ANGLES__", json.dumps(read("angle.csv")))
    (OUT / "隔夜换位.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()

