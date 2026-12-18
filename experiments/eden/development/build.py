"""Offline Chinese study and exact double-island playback."""
import json
from results_table import read
from orchard import HERE,OUT,JUVENILE,SEEDS,np
import csv


def storybook():
    young={r["policy"]:int(r["first"]) for r in read("lifetime") if r["mode"]=="stable"}
    adults={r["arm"]:[int(r[p]) for p in ("half","mixed")] for r in read("replica") if r["outcome"]=="adult"}
    rows={(r["stage"],r["group"],r["mode"]):r for r in read("outcomes") if r["batch"]=="all"}
    probes={r["code"]:r for r in read("sensitivity") if r["stage"]=="paired"}
    with (HERE/"free"/"totals.csv").open(encoding="utf-8-sig") as f:
        free={r["plan"]:r for r in csv.DictReader(f) if r["batch"]=="pooled" and r["mode"]=="once"}
    d=dict(n=int(probes["base"]["n"]),examples=[],young=young,adults=adults,
        free=[int(free["scatter"]["entered"]),int(free["scatter"]["adult"]),int(free["cluster"]["adult"])],
        fade=[dict(label=f"{j} 轮",value=float(probes[f"common{j}"]["pp"])) for j in (0,8,16,32,64,128,256)],
        notes=[
        "本次有 8,192 人从 001-C 的起点出生。3,429 人活到第 256 秒。清空手中物、等消化结束后，有 3,242 人剩余体力至少 16 点，进入配餐。两种童年里她们都完成了配餐。",
        "配餐期间每轮 10 秒。小网络一次看同一种果子最近四次是否补充体力，学习预测下一次。新果园的两种果子没有以前的进食记录。这个网络由我们加入，每个人独自学习。",
        "第七颗以后，她每隔 8 秒自己选一次颜色，拿取与吃下由实验安排，至多 24 次。自由找果子的对照把走路、拿取和吞咽交还给原网络，观察 256 秒。两张表用的终点不同。",
        "自由生活在第 257 至 496 秒按吃到原有效颜色的次数安排六次失效，随后 64 秒照常。回放第一段用新增的预测网络选择颜色，后四段沿用 001-C 原有的办法。",
        "换判断时，每人两个成年身体分别比较两套经验，最后每人取平均。没有等到下一次拿取的人也计入分母。"
        ])
    with (HERE/"free"/"transfer"/"effects.csv").open(encoding="utf-8-sig") as f:
        w=next(r for r in csv.DictReader(f) if r["stage"]=="new" and r["endpoint"]=="after_weights")
        d["transfer"]=[int(w["pairs"]),float(w["scatter"]),float(w["cluster"])]
    for num,seed in enumerate(SEEDS,1):
        with np.load(OUT/f"orchard-{seed}.npz") as z:
            index=int(np.flatnonzero(z["eligible"])[0])
            d["examples"].append(dict(id=f"第 {num} 批 · {index} 号岛",
               **{g:z[g+"_history"][index].astype(int).tolist() for g in JUVENILE}))
    for g in JUVENILE:
        def vals(stage):
            return [int(rows[stage,g,m]["alive"]) for m in ("normal","once","reverse")]
        d[g]=dict(normal=float(rows["paced",g,"normal"]["p"]),once=float(rows["paced",g,"once"]["p"]),
                  alive=vals("paced"),moving=vals("moving"),estimate=float(rows["paced",g,"once"]["familiar"])*100)
    return d


def build():
    for tpl,name in (("viewer","伊甸园"),("replay","自由生活")):
        template=(HERE/f"{tpl}.txt").read_text(encoding="utf-8")
        if tpl=="viewer":
            data=storybook()
        else:
            prev=HERE.parent/"movement"
            data=json.loads((OUT/"stories.json").read_text(encoding="utf-8"))
            three=(prev/"vendor"/"three.min.js").read_text(encoding="utf-8")
            lic=(prev/"vendor"/"THREE-LICENSE.txt").read_text(encoding="utf-8")
            scene=(prev/"scene.js").read_text(encoding="utf-8")
            assert "</script" not in (three+scene).lower()
            template=template.replace("__THREE__","/*\n"+lic+"\n*/\n"+three+"\n").replace("__SCENE__",scene)
        assert template.count("__DATA__")==1
        payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</",r"<\/")
        page=OUT/f"{name}-001D.html"
        page.write_text(template.replace("__DATA__",payload),encoding="utf-8")
        print(page,page.stat().st_size)


if __name__=="__main__":
    build()

