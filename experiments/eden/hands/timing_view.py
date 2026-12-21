"""Build the offline comparison from recorded paired windows."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "timing"


def clock(tick):
    hour, minute = divmod((480 + tick * 10) % 1440, 60)
    return f"{hour:02}:{minute:02}"


def window(data, row):
    tick = int(data["tick"][row])
    case = dict(day=tick // 144 + 1, who=int(data["id"][row]),
                times=[clock(tick + j) for j in range(13)], series=[])
    for key in ("early", "late"):
        trace = data[key + "_trace"][row]
        values = [float(data["energy"][row]), *trace[:, 6].tolist()]
        actions = []
        for code, bite, op in zip(trace[:, 5], data[key + "_eat"][row], data[key + "_op"][row]):
            if bite:
                action = "吃篮果"
            elif op >= 0:
                action = ("转轮","拉柄")[op]
            elif code in (11, 12):
                action = "吃树果"
            elif code in (14, 15):
                action = "去果树"
            else:
                action = ("移动" if code<4 else "放下" if code==4 else "推动" if code<9
                          else "拿起" if code==9 else "睡觉" if code==13 else "其他")
            actions.append(action)
        recovered = next((case["times"][j] for j, v in enumerate(values) if v >= 34), "未达到")
        case["series"].append(dict(values=values, actions=actions, recovered=recovered))
    return case


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>早二十分钟 · 能量与进食</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#faf9f4;color:#243331;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:4vw 4%}h1{font:700 clamp(32px,5vw,52px)/1.2 serif;margin:0}
p,footer{color:#53645f}nav{display:flex;gap:8px;flex-wrap:wrap;margin:24px 0}
button{background:transparent;border:1px solid #bdc8c2;color:inherit;font:inherit;padding:7px 14px;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#233e38;color:white;border-color:#233e38}
section{border-block:1px solid #ccd3cd;padding:18px 0;display:flex;flex-wrap:wrap;gap:12px 40px}
strong{margin-right:12px}figure{margin:12px 0;overflow:auto}svg{display:block;width:100%;min-width:880px;font-size:14px}
footer{font-size:14px}text{font-variant-numeric:tabular-nums}
</style>
<main><h1>早二十分钟</h1>
<p>同一颗篮中果，一次立即可取，一次等二十分钟。两次都可以去树上取果。</p>
<nav aria-label="观察窗口"></nav>
<section aria-live="polite"></section>
<figure><svg viewBox="0 0 980 468" role="img" aria-label="两小时内的能量曲线与逐次行动"></svg></figure>
<footer>每十分钟记录一次。第一列是起点，之后各列显示这十分钟内的行动和结束时的体力。圆点与菱形重合时，两边体力相同。三个片段均来自 46501 批稳定童年。</footer>
</main>
<script>
const cases=DATA, nav=document.querySelector('nav')
const colors=['#006f68','#af491c'], names=['● 立即可取','◇ 等二十分钟']
const x=i=>116+i*68, y=v=>40+(60-v)*6.6
function draw(index){
  const {times,series}=cases[index]
  Array.from(nav.children).forEach((b,i)=>b.setAttribute('aria-pressed',i===index))
  document.querySelector('section').innerHTML=series.map((s,k)=>
    `<span><strong style="color:${colors[k]}">${names[k]}</strong>能量首次达到 34　<b>${s.recovered}</b></span>`).join('')
  let svg=''
  function label(a,b,t,c='#53645f',anchor='middle'){
    svg+=`<text x="${a}" y="${b}" text-anchor="${anchor}" fill="${c}">${t}</text>`
  }
  label(6,19,'能量','#243331','start')
  for(const v of [60,50,40,34,30,25]){
    const color=v===34?'#87691f':'#ccd3cd'
    svg+=`<path d="M89 ${y(v)}H963" stroke="${color}" stroke-dasharray="${v===34?'5 4':'none'}"/>`
    label(76,y(v)+5,v===34?'恢复 34':v,v===34?color:'#53645f','end')
  }
  times.forEach((t,i)=>label(x(i),301,t))
  for(const k of [1,0]){
    const {values,actions}=series[k], c=colors[k]
    svg+=`<polyline points="${values.map((v,i)=>x(i)+','+y(v)).join(' ')}" fill="none" stroke="${c}" stroke-width="${k?4:2}" stroke-dasharray="${k?'7 5':'none'}"/>`
    label(6,336+k*27,k?'晚 · 能量':'早 · 能量',c,'start')
    label(6,410+k*27,k?'晚 · 行动':'早 · 行动',c,'start')
    values.forEach((v,i)=>{
      const a=x(i), b=y(v), action=actions[i-1]??'—'
      svg+=k?`<path d="M${a} ${b-8}l8 8 -8 8 -8 -8Z" fill="#faf9f4" stroke="${c}" stroke-width="2"/>`:
        `<circle cx="${a}" cy="${b}" r="4" fill="${c}"/>`
      label(a,336+k*27,v,c)
      label(a,410+k*27,action,isNaN(action)?c:'#68746f')
    })
  }
  document.querySelector('svg').innerHTML=svg
}
cases.forEach(({day,who},i)=>{
  const b=document.createElement('button')
  b.textContent=`第 ${day} 天 · ${who} 号`
  b.onclick=()=>draw(i)
  nav.append(b)
})
draw(0)
</script></html>"""


if __name__ == "__main__":
    with np.load(ROOT / "paired" / "stable-46501.npz") as data:
        cases = [window(data, row) for row in (175, 5409, 2357)]
    (ROOT / "早二十分钟.html").write_text(
        PAGE.replace("DATA", json.dumps(cases, ensure_ascii=False)), encoding="utf-8")
