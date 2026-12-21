"""Render the paired 004-B observations as a standalone page."""
import csv
from html import escape
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results/routes"
SIDES = (("两步", "#006e65"), ("四步", "#b04921"))


def difference(r):
    return int(r["four_low"]) - int(r["two_low"])


def choose(rows):
    def order(r):
        near = 34 <= float(r["energy"]) < 36
        return int(r["pending"]), not near, -abs(difference(r)), int(r["tick"])

    for sign in (1, 0, -1):
        group = [r for r in rows if np.sign(difference(r)) == sign]
        if group:
            yield min(group, key=order)


def chart(series):
    low = min(34, *np.ravel(series)) - 1
    high = max(34, *np.ravel(series)) + 1

    def y(e):
        return 16 + 168 * (high - e) / (high - low)

    svg = ['<svg viewBox="0 0 980 204" aria-label="两步与四步的体力变化">']
    for value in (low, 34, high):
        h = y(value)
        color = "#aa4040" if value == 34 else "#d8dfdc"
        svg.append(f'<path d="M70 {h}H980" stroke="{color}" stroke-dasharray="4 4"/>'
                   f'<text x="55" y="{h+5}" text-anchor="end">{value:.1f}</text>')
    for i, values in enumerate(series):
        color = SIDES[i][1]
        coords = [(105 + 70*j, y(e)) for j, e in enumerate(values)]
        points = " ".join(f"{x},{h}" for x, h in coords)
        dash = "7 5" if i else "none"
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                   f'stroke-width="3" stroke-dasharray="{dash}"/>')
        for (x, h), e in zip(coords, values):
            svg.append(f'<circle cx="{x}" cy="{h}" r="{3 if i else 5}" fill="{color}">'
                       f'<title>{SIDES[i][0]} · {e:.2f}</title></circle>')
    return "".join(svg) + "</svg>"


def lane(label, color, data, key, start):
    trace = data[key + "_trace"]
    values = [start, *trace[:, 6]]
    cells = [f'<td class="{"low" if e < 34 else ""}">{e:.2f}</td>' for e in values]
    events = ["<td></td>"]
    for z, drop, eat in zip(trace, data[key + "_drop"], data[key + "_eat"]):
        items = ["落果"] if drop else []
        if z[5] in (11, 12):
            items.append("吃篮果" if eat else "吃树果")
        if z[12] > 0:
            items.append(f"+{z[12]:.2f}")
        events.append("<td>" + "<br>".join(items) + "</td>")
    return values, (f'<tbody style="color:{color}"><tr><th>{label}</th>{"".join(cells)}</tr>'
                    f'<tr><th>事件</th>{"".join(events)}</tr></tbody>')


def panel(r):
    tick, row = int(r["tick"]), int(r["row"])
    minute = (tick * 10 + 480) % 1440
    keys = ("main", "alt") if int(r["main"]) == 2 else ("alt", "main")
    with np.load(OUT / "paired" / r["file"]) as archive:
        data = {k + s: archive[k + s][row] for k in keys for s in ("_trace", "_drop", "_eat")}
    series, tables = zip(*(lane(*side, data, k, float(r["energy"])) for side, k in zip(SIDES, keys)))
    diff = difference(r)
    title = f'四步低体力时间{"多" if diff > 0 else "少"} {abs(diff)} 分钟' if diff else "低体力时间相同"
    times = "".join(f"<th>{m}</th>" for m in range(0, 121, 10))
    pending = "有旧餐待消化" if int(r["pending"]) else "无旧餐待消化"
    return f"""<section>
    <small>第 {tick//144+1} 天　{minute//60:02}:{minute%60:02}　·　起始体力 {float(r['energy']):.2f}　·　{pending}</small>
    <header><h2>{title}</h2><strong>两步 {int(r['two_low'])} 分钟　<span>四步 {int(r['four_low'])} 分钟</span></strong></header>
    <div><article>{chart(series)}<table><thead><tr><th>分钟</th>{times}</tr></thead>
    {''.join(tables)}</table></article></div>
    <footer>个体 {int(r['id'])}　·　世界刻 {tick}　·　{escape(r['file'])}　·　row {row}</footer></section>"""


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>004-B · 从伸手到消化</title>
<style>
body{background:#f0f3ef;color:#203731;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;
margin:4vw auto;padding:0 16px;max-width:1040px;font-variant-numeric:tabular-nums}
h1{font-size:clamp(26px,4vw,40px);margin:8px 0}h2{font-size:22px;margin:10px 0}
small,footer,p{color:#516661}b,strong{color:#006e65}span{color:#b04921}
section{background:white;padding:2.6%;border-radius:16px;margin:24px 0;border:1px solid #dae2de}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap}
div{overflow-x:auto}article{min-width:940px}svg{width:100%;display:block;fill:#516661}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px;text-align:center}
thead{background:#edf2ef;color:#516661}th,td{padding:6px 0}
tbody{border-bottom:1px solid #dae2de}tbody tr+tr{font-size:13px}
.low{background:#fce6de}footer{font-size:12px;margin-top:16px;overflow-wrap:anywhere}
</style><main><b>004-B　/　精确配对选例</b><h1>从伸手到消化的两小时</h1>
<p>同一起点，<b>两步用实线</b>，<span>四步用虚线</span>。第 0 分钟是动手前，之后每 10 分钟记录一次刻末体力。
浅红底表示体力低于 34，每个低于阈值的刻末计 10 分钟。事件栏的加号表示消化到账的能量。</p>"""


if __name__ == "__main__":
    with (OUT / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        examples = list(choose([r for r in csv.DictReader(f) if r["exact"] == "1"]))
    content = "".join(map(panel, examples)) or "<p>没有精确配对。</p>"
    (OUT / "routes.html").write_text(PAGE + content + "</main></html>", encoding="utf-8")
