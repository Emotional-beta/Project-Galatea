"""Render the two PM02 figures from the published mean estimates."""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent / "results"
INK, MUTED, TEAL, RUST = "#142f41", "#485f72", "#007770", "#bb4c20"
SEEDS = ("15311", "12307")


def canvas(heading):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     width="1020", height="480", viewBox="0 0 1020 480",
                     attrib={"font-family": "Arial, Microsoft YaHei, PingFang SC, sans-serif"})
    ET.SubElement(svg, "title").text = heading
    ET.SubElement(svg, "rect", width="1020", height="480", fill="#fafbf9")

    def label(x, y, text, size=15, color=MUTED, align="start", weight="400"):
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color, attrib={
            "font-size": str(size), "text-anchor": align, "font-weight": weight
        }).text = str(text)

    def trace(points, color, batch):
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        ET.SubElement(svg, "polyline", points=path, stroke=color, fill="none",
                      attrib={"stroke-width": "2.5", "stroke-dasharray": "7 5" if batch else "none"})
        for x, y in points:
            if batch:
                ET.SubElement(svg, "rect", x=str(x-3), y=str(y-3), width="6", height="6",
                              fill=color, stroke="white")
            else:
                ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="5.5",
                              fill="white", stroke=color, attrib={"stroke-width": "2"})

    return svg, label, trace


def save(svg, name):
    out = ROOT / f"{name}.svg"
    ET.indent(svg)
    ET.ElementTree(svg).write(out, encoding="utf-8", xml_declaration=True)
    ET.parse(out)


def draw(name, condition, heading, note, steps, xlabel, panels):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["condition"] == condition]
    svg, label, trace = canvas(heading)
    label(35, 43, heading, 25, INK, weight="700")
    label(35, 74, note)
    for b, seed in enumerate(SEEDS):
        x = 684 + 159*b
        trace([(x, 38), (x+39, 38)], INK, b)
        label(x+52, 43, "批次 " + seed, 15, INK)

    for i, (title, ticks, series) in enumerate(panels):
        left = 77 + i*495
        label(left, 122, title, 18, INK, weight="700")

        def ordinate(v):
            return 383 - 206*(v-ticks[0])/(ticks[-1]-ticks[0])

        for v in ticks:
            y = ordinate(v)
            label(left-13, y+5, f"{v:g}", align="end")
            ET.SubElement(svg, "line", x1=str(left), x2=str(left+400),
                          y1=str(y), y2=str(y), stroke="#d7dfdf" if v != ticks[0] else "#889da4")
        if name == "retention":
            xs = [left + 400*j/(len(steps)-1) for j in range(len(steps))]
        else:
            xs = [left + 400*(s-1)/143 for s in steps]
        for x, step in zip(xs, steps):
            label(x, 409, step, align="middle")
        label(left+200, 449, xlabel, 16, align="middle")
        for j, (probe, metric, legend, color) in enumerate(series):
            label(left + j*152, 151, "━  " + legend, 15, color, weight="600")
            for b, seed in enumerate(SEEDS):
                values = sorted((int(r["step"]), 100*float(r["mean"])) for r in rows
                                if (r["seed"], r["probe"], r["metric"]) == (seed, probe, metric))
                assert [s for s, _ in values] == steps
                assert all(ticks[0] <= v <= ticks[-1] for _, v in values)
                trace([(x, ordinate(v)) for x, (_, v) in zip(xs, values)], color, b)
    save(svg, name)


def reversal():
    from statistics import mean

    steps = range(1, 9)
    with (ROOT / "curves.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {(r["seed"], r["phase"], r["direction"], int(r["received"])): r
                for r in csv.DictReader(stream)}

    heading = "反转后，哪段经历的预测更准？"
    svg, label, trace = canvas(heading)
    label(35, 43, heading, 25, INK, weight="700")
    label(35, 75, "两批等权，每批 256 人。损失 =（预测概率 − 设定的物件变化概率）²，越低越好。")
    label(85, 119, "反转后 A 损失 − B 损失（正值表示 B 更准）", 18, INK, weight="700")
    label(544, 119, "收到 1–8 次反馈后的平均损失", 18, INK, weight="700")

    for i in range(-2, 3):
        y = 284 - 51*i
        label(73, y+5, f"{i/100:.2f}" if i else "0", align="end")
        ET.SubElement(svg, "path", d=f"M85 {y}h386", stroke="#637989" if not i else "#d7dfdf",
                      attrib={"stroke-width": "1" if i else "1.8"})
    xs = [85 + (j-1)*55 for j in steps]
    for x, j in zip(xs, steps):
        label(x, 411, j, align="middle")
    label(278, 449, "已收到的反馈次数", align="middle")
    for b, (direction, title, color) in enumerate([
            ("initial_high", "0.8 → 0.2", TEAL), ("initial_low", "0.2 → 0.8", RUST)]):
        x = 94 + 172*b
        trace([(x, 148), (x+39, 148)], color, b)
        label(x+53, 153, title, 16, color)
        points = []
        for x, j in zip(xs, steps):
            pair = [rows[seed, "switch", direction, j] for seed in SEEDS]
            diff = mean(float(r["A"]) - float(r["B"]) for r in pair)
            assert abs(diff) <= .02
            points.append((x, 284 - 2550*diff))
        trace(points, color, b)

    label(651, 154, "稳定", 16, TEAL, "middle", "700")
    label(889, 154, "反转", 16, RUST, "middle", "700")
    for i, (metric, title) in enumerate([("A", "经历 A"), ("B", "经历 B"),
                                          ("window", "四次频率"), ("ema", "指数平均"),
                                          ("constant", "恒猜 0.5")]):
        y = 192 + i*46
        label(770, y+5, title, 15, INK, "middle")
        for phase, sign, color in [("stable", -1, TEAL), ("switch", 1, RUST)]:
            loss = mean(float(rows[seed, phase, "both", j][metric]) for seed in SEEDS for j in steps)
            assert 0 <= loss <= .13
            width = 940*loss
            edge = 770 + sign*46
            ET.SubElement(svg, "rect", x=str(edge-width if sign < 0 else edge),
                          y=str(y-9), width=str(width), height="18", rx="2", fill=color)
            label(edge + sign*(width+6), y+5, f"{loss:.4f}", 15, INK,
                  "end" if sign < 0 else "start")
    label(770, 449, "两个方向、八个时点等权，条长从零起算", align="middle")
    save(svg, "reversal")


if __name__ == "__main__":
    draw("retention", "MRRM", "重复 MRRM 后，两段经历留下多大差异？",
         "木块实验　每批 256 人，每人三条分支等权平均。两批分别绘制，部分点重合。",
         [4, 8, 16, 32, 64, 128, 256], "共同持物写入次数（对数刻度）", [
             ("物件变化预测的绝对差（百分点）", range(7),
              [("home", "predict", "当前窗口", TEAL), ("windows", "prediction", "16 种旧窗等权平均", RUST)]),
             ("动作分布的总变差距离 TV（%）", [0, .2, .4, .6, .8],
              [("home", "choice", "原手原区，当前窗口", TEAL)])])
    draw("observer", "wood", "动作分歧有多常见，旧经历有多容易辨认？",
         "木块实验　每批 256 人，每人三条分支，每条分支使用 4 对随机流。两种经历先验各半。",
         [1, 12, 36, 72, 144], "共同覆盖四次后的自主生活时长（拍）", [
             ("至少一次动作不同的路径占比（%）", range(0, 36, 5),
              [("path", "same_draw_divergence", "两条路径共用抽签结果", TEAL)]),
             ("最优辨识率（%）", [50, 50.5, 51, 51.5, 52],
              [("path", "accuracy", "抽签结果不可见，随机猜测为 50%", RUST)])])
    reversal()
