"""Offline, step-by-step comparison of shared table encounters."""
import json
from pathlib import Path


def render(data) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-F　自发帮助</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#faf8f0;color:#22352f;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;--green:#126860;--rust:#984320;--line:#d7d7c9;overflow-wrap:anywhere}
main{width:min(1000px,92%);margin:3vw auto 70px;border-top:3px solid}
h1,h2,h3{font-family:"Songti SC",SimSun,serif;line-height:1.4;margin:.35em 0}
h1{font-size:clamp(30px,5vw,48px);letter-spacing:.08em}
h2{font-size:26px}h3{font-size:21px;color:var(--accent)}
p{max-width:52em;margin:.5em 0}
small,#note,#foot{color:#51635c;font-size:14px}
.bar,#stages,footer{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bar{justify-content:space-between;margin:10px 0}
.folio{font:18px Georgia;letter-spacing:.09em;color:var(--rust)}
section{margin-top:22px;padding-top:6px;border-top:1px solid #8c978e}
button,select{background:#fffef9;border:1px solid #a3afa5;color:inherit;font:inherit;
padding:6px 12px;border-radius:5px;cursor:pointer;max-width:100%;min-width:0}
button:hover:enabled{border-color:var(--green)}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}
button:disabled{cursor:default;opacity:.45}
#case{flex:1}
#stages button{flex:auto;font-size:15px}
#stamp{flex:1;text-align:center;color:var(--green);font-weight:600}
#detail{margin:10px 0 14px;border-left:3px solid var(--green);padding:7px 12px;background:#e9eee7;max-width:none}
#boards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{--accent:var(--green);background:#fffef9;border-top:3px solid var(--accent);
padding:5px clamp(12px,2vw,22px) 12px;display:flex;flex-direction:column}
article:last-child{--accent:var(--rust)}
svg{display:block;width:min(100%,345px);margin:auto auto 0;color:var(--accent);font-size:15px;fill:#22352f;text-anchor:middle}
.action{font-weight:600;color:var(--accent);margin:0 0 8px}
footer{border-top:1px solid var(--line);padding-top:7px;justify-content:space-between;font-size:15px}
footer b{color:var(--accent);font-size:18px}
table{border-collapse:collapse;width:100%;font-size:15px;table-layout:fixed}
td,th{border-bottom:1px solid var(--line);padding:6px 3px;text-align:right}
th:first-child{text-align:left;width:40%}
tbody th{font-weight:400}
#foot{margin-top:16px}
@media(max-width:620px){
#boards{grid-template-columns:1fr;gap:12px}
button,select{padding:6px 8px}
#stamp{order:-1;flex-basis:100%}
#case{flex-basis:100%}
}
</style>
<main>
<header class="bar"><span class="folio">004-F</span><small>共用桌旁</small></header>
<h1>自发帮助</h1>
<p id="lead"></p>
<section>
<div class="bar"><label for="case">生活片段</label><select id="case"></select></div>
<strong id="who"></strong>
<p id="note"></p>
<div id="stages" role="group" aria-label="逐刻观察"></div>
<div class="bar">
<button id="prev" aria-keyshortcuts="ArrowLeft">← 上一步</button>
<span id="stamp" aria-live="polite"></span>
<button id="next" aria-keyshortcuts="ArrowRight">下一步 →</button>
</div>
<p id="detail" aria-live="polite"></p>
<div id="boards"></div>
<small>左右按孩子面对桌子的方向。画面取自这一刻开始，体力与补给为这一刻结束时孩子的读数。</small>
</section>
<section>
<h2>对照结果</h2>
<p id="summary"></p>
<table><thead><tr><th>观察指标</th><th>初测</th><th>复测</th></tr></thead><tbody id="rows"></tbody></table>
<p id="foot"></p>
</section>
</main>
<template id="board">
<article>
<h3></h3>
<svg viewBox="0 0 320 203" role="img">
<rect x="9" y="29" width="302" height="105" rx="22" fill="#e6d6b8" stroke="#bda987"/>
<rect x="9" y="24" width="302" height="104" rx="22" fill="#f4ead4" stroke="#bda987"/>
<g fill="#fffaf0" stroke="#cbb998">
<ellipse cx="87" cy="64" rx="46" ry="26"/><ellipse cx="233" cy="64" rx="46" ry="26"/>
</g>
<text x="87" y="17">左</text><text x="233" y="17">右</text>
<g class="turn" fill="currentColor">
<path d="M128 54 Q160 25 192 54" fill="none" stroke="currentColor" stroke-width="2"/>
<path d="M193 56l-12 -3 9 -8Z"/><text x="160" y="76">转动</text>
</g>
<g class="fruit">
<ellipse cy="78" rx="17" ry="4" fill="#bf9761" opacity=".26"/>
<path d="M0 51C-23 41 -18 80 -5 78Q0 76 5 78C18 80 23 41 0 51" fill="#cb4c2b"/>
<path d="M0 53Q2 45 -2 41" stroke="#75462f" stroke-width="2" fill="none"/>
<path d="M0 48Q2 39 13 42Q9 50 0 48" fill="#387449"/>
<ellipse cx="-8" cy="57" rx="3" ry="4" fill="#ffaf80"/>
</g>
<path d="M15 98H305V128H15Z" fill="#89775f"/>
<g fill="#fffaf0">
<rect x="27" y="100" width="120" height="28" rx="3"/>
<rect x="173" y="100" width="120" height="28" rx="3"/>
</g>
<g class="glass">
<rect x="-60" y="100" width="120" height="28" rx="3" fill="#c1e1e6" stroke="#497682" stroke-width="2"/>
<path d="M-55 122l14 -18m-7 19 14 -18m70 18 14 -18" stroke="white" stroke-width="3"/>
<text y="119">透明挡板</text>
</g>
<text class="gap" y="119" fill="#126860" font-weight="bold">开口</text>
<g class="child">
<path d="M132 172Q134 148 160 148T188 172Z" fill="currentColor"/>
<circle cx="160" cy="150" r="15" fill="#eab88d"/>
<path d="M145 151Q144 133 160 134T175 151Q163 149 155 142Q151 149 145 151" fill="#554333"/>
</g>
<text class="presence" x="160" y="194"></text>
</svg>
<p class="caption"></p>
<p class="action"></p>
<footer><span>体力 <b class="energy"></b></span><span>补给 <b class="dose"></b></span></footer>
</article>
</template>
<script>
const data = __DATA__;
const byId = id => document.getElementById(id);
for (const key of ['lead','summary','foot']) byId(key).textContent = data[key];
for (const row of data.rows) {
  const tr = byId('rows').insertRow();
  tr.append(document.createElement('th'));
  tr.cells[0].textContent = row.label;
  tr.insertCell().textContent = row.initial;
  tr.insertCell().textContent = row.replication;
}
function board(state, side) {
  const card = byId('board').content.firstElementChild.cloneNode(true);
  card.id = side;
  const find = selector => card.querySelector(selector);
  find('h3').textContent = state.title;
  for (const key of ['caption','energy','dose']) find('.'+key).textContent = state[key];
  find('.action').textContent = '动作　' + state.action;
  const position = i => 'translate(' + [87,233][i] + ' 0)';
  find('.gap').setAttribute('transform', position(state.gap));
  find('.glass').setAttribute('transform', position(1-state.gap));
  if (state.fruit < 0) find('.fruit').remove();
  else find('.fruit').setAttribute('transform', position(state.fruit));
  if (!state.child) find('.child').remove();
  if (!state.turn) find('.turn').remove();
  else if (state.fruit===1) {
    for (const arrow of card.querySelectorAll('.turn path'))
      arrow.setAttribute('transform','translate(320 0) scale(-1 1)');
  }
  const presence = state.child ? '孩子在桌前' : '孩子不在桌前';
  find('.presence').textContent = presence;
  const fruit = state.fruit < 0 ? '桌上没有水果' : '水果在'+'左右'[state.fruit]+'边';
  find('svg').setAttribute('aria-label', '左右'[state.gap]+'边开口，'+'左右'[1-state.gap]+
    '边有透明挡板，'+fruit+'，'+presence+(state.turn?'，正在转动':''));
  return card;
}
const picker = byId('case');
data.cases.forEach((story,i) => picker.add(new Option(story.title,i)));
let steps, current;
function show(i) {
  if (i < 0 || i >= steps.length) return;
  current = i;
  const step = steps[i];
  Array.from(byId('stages').children).forEach((button,j) => button.setAttribute('aria-pressed',i===j));
  byId('prev').disabled = i===0;
  byId('next').disabled = i===steps.length-1;
  byId('stamp').textContent = step.stamp;
  byId('detail').textContent = step.detail;
  byId('boards').replaceChildren(board(step.left,'left'),board(step.right,'right'));
}
function choose() {
  const story = data.cases[picker.selectedIndex];
  steps = story.steps;
  byId('who').textContent = story.who;
  byId('note').textContent = story.note;
  byId('stages').replaceChildren(...steps.map((step,i) => {
    const button = document.createElement('button');
    button.textContent = step.label;
    button.onclick = () => show(i);
    return button;
  }));
  show(0);
}
picker.onchange = choose;
byId('prev').onclick = () => show(current-1);
byId('next').onclick = () => show(current+1);
document.addEventListener('keydown',event => {
  if (event.target===picker || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key==='ArrowLeft' || event.key==='ArrowRight') {
    event.preventDefault();
    show(current+(event.key==='ArrowLeft'?-1:1));
  }
});
choose();
</script>
</html>"""


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "results" / "reach"
    data = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    (folder / "004-F.html").write_text(render(data), encoding="utf-8")
