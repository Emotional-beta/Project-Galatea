"""Render concrete decisions, failures and later meals from the recorded 004-G paths."""
import json
from canopy_base import (np,eq,OUT,BEGIN,SPAN,DAY,CYCLE,ROOT,JOBS,token,readnp,
                         read,csvout,folder,check_snapshot)
from canopy_extra import EXTRA
from canopy_trace import DONE as TRACE, path as history
from canopy_arrivals import DONE as ARRIVALS
from canopy_view import render

ARM = {"stable":"稳定","change":"改变","replay":"回放"}
OPTIONS = {-2:"已揭开，沿用原选择",-1:"继续自由活动",0:"走向左端",1:"走向右端",2:"睡觉",3:"吃篮中果"}
ACT = ["向左移步","向右移步","向上移步","向下移步","放下物件","向左推","向右推","向上推",
       "向下推","拿起物件","停留","吃甲果","吃乙果","睡觉"]


def time(t):
    day,slot = divmod(int(t),DAY)
    hm = (480+slot*10)%1440
    return f"第 {day+1} 天 {hm//60:02d}:{hm%60:02d}"


def verb(raw,i,j):
    t = raw["trace"][i,j]
    a = int(t[5])
    if a>=14:
        assert t[0] in (5,19)
        return "走向左端" if t[0]==5 else "走向右端"
    if a in (11,12):
        return "吃了"+("篮中" if raw["eat"][i,j] else "取食点的")+"甲乙"[a-11]+"果"
    if raw["op"][i,j]>=0:
        return "操作自己的工具"
    return ACT[a]


def candidates():
    for job in JOBS:
        d = readnp(OUT/"journeys"/token(*job))
        for k in range(len(d["id"])):
            r = {key:a[k].item() for key,a in d.items() if a.ndim==1}
            r.update(seed=job[0],arm=job[1],live=int(d["opts"][k,0]),cut=int(d["opts"][k,1]))
            # A few steps before and after, without crossing the peer rotation.
            if r["tick"]%DAY<2 or r["tick"]%DAY>DAY-6 or r["tick"]%CYCLE>18:
                continue
            r["lag"] = r["tick"]-r["landed_at"] if r["landing"]>=0 else -1
            r["different"] = {r["live"],r["cut"]}=={0,1}
            r["away"] = r["actor"]<0
            r["saw"] = (0<=r["lag"]<=4)
            r["opposed"] = r["landing"]>=0 and r["departed"] and r["endpos"]!=r["landing"]
            yield r


def pick():
    pool = sorted(candidates(),key=lambda r:(r["seed"]==46501,r["tick"],r["seed"],r["arm"],r["id"]))
    selected = []
    def add(name,cond):
        r = next((r for r in pool if r not in [s for _,s in selected] and cond(r)),None)
        if r is not None:
            selected.append((name,r))
    add("她走向另一边",lambda r:r["saw"] and r["opposed"] and r["opposite"] and
        r["step_gain"]==2 and r["immediate"] and not r["away"])
    if selected:
        first = selected[0][1]
        add("同一对，走错了",lambda r:r["tick"]>first["tick"] and
            all(r[k]==first[k] for k in ("seed","arm","id","partner","landing","live"))
            and r["saw"] and r["step_gain"]<0 and r["minutes"]==20)
    add("她跟去同一边",lambda r:r["saw"] and not r["opposed"] and not r["opposite"] and
        r["step_gain"]==2 and r["immediate"] and not r["away"])
    add("同伴已离开视野",lambda r:r["saw"] and r["away"] and r["step_gain"]==2 and r["immediate"])
    add("这次转错了方向",lambda r:r["saw"] and r["step_gain"]==-2 and r["minutes"] in (10,20,30))
    add("改了估计，没改方向",lambda r:r["saw"] and r["departed"] and not r["changed"] and
        abs(r["prob"]-r["blind"])>.08 and r["immediate"])
    add("眼前有人，没见到落点",lambda r:not r["away"] and r["landing"]<0 and
        r["step_gain"]==-2 and r["minutes"] in (10,20,30))
    add("这一刻没有出发",lambda r:r["saw"] and r["changed"] and
        not r["departed"] and r["cut"] in (0,1))
    add("刚换果，没见到人",lambda r:r["tick"]%CYCLE==0 and r["away"] and
        r["departed"] and r["landing"]<0)
    if not selected:
        add("第一次选择",lambda r:True)
    assert selected
    return selected


def story(title,r):
    i,p,j = r["id"],r["partner"],r["tick"]-BEGIN-r["block"]*SPAN
    root = folder("linked",r["block"])
    name = token(r["seed"],r["arm"])
    with np.load(root/"raw"/name) as rawfile:
        raw = {k:rawfile[k] for k in ("pos","trace","op","eat")}
    a = readnp(root/"light"/name)
    assert a["first"][i,j] and a["awake"][i,j] and a["dim"][i,j]
    eq(a["opts"][i,j,:2],[r["live"],r["cut"]])
    assert r["prob"]==a["prob"][i,j] and r["blind"]==a["blind"][i,j]
    start = max(j-j%DAY,min(j-2,j-max(r["lag"],0)-1))
    if r["lag"]>=0:
        l = j-r["lag"]
        assert start<=l-1 and a["actor"][i,l]==r["landing"] and a["actor"][i,l-1]>=0
        assert a["actor"][i,l-1]!=r["landing"]
    stop = min(j+1+max(4,min(10,r["minutes"]//10+2)),j-j%DAY+DAY)
    frames = []
    for k in range(start,stop):
        t = raw["trace"][i,k]
        assert p==a["partner"][i,k]
        tick = int(a["begin"])+k
        f = dict(tick=tick,time=time(tick),pos=int(raw["pos"][i,k]),other=int(raw["pos"][p,k]),
                 awake=bool(a["awake"][i,k]),visible=bool(a["actor"][i,k]>=0),dim=bool(a["dim"][i,k]),
                 truth=int(a["truth"][i,k]),otherTruth=int(a["truth"][p,k]),
                 action=verb(raw,i,k),otherAction=verb(raw,p,k),energy=float(t[6]),gain=int(t[12]),
                 prob=float(a["prob"][i,k]),blind=float(a["blind"][i,k]),
                 forecast=OPTIONS[int(a["opts"][i,k,0])],without=OPTIONS[int(a["opts"][i,k,1])])
        frames.append(f)
    lead = ""
    if r["lag"]>=0:
        site = "左" if r["landing"]==5 else "右"
        lead = f'她在{time(r["landed_at"])} 看见同伴移到{site}端。'
    else:
        lead = "这一轮决定前，她还没连续两刻看见同伴从别处移到取食点。"
    main = f'她{OPTIONS[r["live"]]}。'
    if r["changed"]:
        main += f'同一个起点去掉同伴坐标和相应的历史记录，她会{OPTIONS[r["cut"]]}。'
    else:
        main += "拿掉同伴位置，去向仍相同。"
    meal = ""
    if r["meal_tick"]>=0:
        via = "篮中" if r["basket"] else "取食点的"
        if r["departed"] and r["original"] and not r["ate_here"] and not r["basket"]:
            main += "看清后，她又去了另一端。"
        wait = f'{r["minutes"]} 分钟后' if r["minutes"] else "同一刻"
        meal = f'{wait}，她吃了{via}{"甲乙"[r["meal_kind"]]}果'
        if r["digested"]:
            meal += f'，再过 20 分钟补给 {r["replenishment"]}。'
        else:
            meal += "。"
    recorded = readnp(history("linked",(r["seed"],r["arm"])))
    k, = np.flatnonzero((recorded["id"]==i)&(recorded["tick"]==r["tick"]))
    n = int(recorded["looks"][k])
    review = "上一轮她没有亲眼看清果色。"
    if n:
        old = "甲乙"[recorded["prior"][k]]
        review = f"上一轮她有 {n} 刻看到左端是{old}果。"
    if r["landing"]>=0:
        other = readnp(OUT/"arrivals"/"linked"/name)
        z, = np.flatnonzero((other["id"]==i)&(other["tick"]==r["tick"]))
        d = int(other["distance"][z])
        movement = "寻食" if other["directed"][z] else "日常活动"
        review += f'同伴这次从第 {other["source"][z]} 格移到第 {r["landing"]} 格，相距 {d} 格。记录的动作是{movement}，她只看到位置和纹理。'
    return dict(title=title,person=f"{i} 号",peer=f"{p} 号",review=review,
                meta=f'{r["seed"]} 批 · {ARM[r["arm"]]}童年 · {time(r["tick"])} 决定',
                focus=j-start,frames=frames,note=lead+main+meal,rich=r["fertile"],
                otherRich=int(a["fertile"][p]),mirror=bool(a["mirror"][i]))


def stats():
    gates = {x["group"]:x for x in read(OUT/"gates.csv")}
    signal,inside,use,body = [int(gates["pooled"][k]) for k in ("probe","network","action","body")]
    totals = {r["metric"]:int(r["count"]) for r in read(OUT/"opportunities.csv")
              if r["stage"]=="late" and r["condition"]=="linked" and r["group"]=="pooled"}
    m = {(r["group"],r["metric"],r["comparison"]):r for r in read(OUT/"effects.csv")
         if r["stage"]=="late"}
    def contrast(group,k,ref,scale=1.):
        r = m[group,k,ref]
        return ("{:+.5f} [{:+.5f}, {:+.5f}]").format(*(float(r[f])*scale for f in ("diff","lo","hi")))
    def row(label,k,ref,note,scale=1.):
        return dict(label=label,initial=contrast("initial",k,ref,scale),
                    replication=contrast("replication",k,ref,scale),note=note)
    stat = [dict(label=label,value=f"{totals[key]:,} 次",note=detail) for label,key,detail in (
        ("可能出发","opportunities","每轮只看第一次，且刻初清醒"),
        ("看见移到取食点","landings","连续两帧内从别处移入"),
        ("去掉位置会改选","blind_changed","保持身体、经历和抽值不动"),
        ("左右两端直接互换","blind_reversed","两次读数都决定出发"))]
    metric = [
        row("用落点估果色","probe","chance","研究者相对各猜一半的平方误差减少量"),
        row("她估得怎样","network","chance","她自己的估计相对各猜一半的误差减少量"),
        row("位置对估计的作用","network","blind","同一起点，去掉同伴位置后的误差减原误差"),
        row("位置对去向的作用","action","blind","走到适合自己的端记 +1，另一端 −1，没走记 0。仅供统计"),
        row("两院各自安排","action","separate","原去向得分减两院位置独立时的得分"),
        row("关闭视窗","action","screen","原去向得分减完全看不见同伴时的得分"),
        row("双方适合不同端","opposite_action","blind","只看双方高营养端相反时，原得分减去掉位置后的得分"),
        row("身体变化 · 独立安排","cost","separate","两院各自安排时的不适减原不适，乘一万",10000.),
        row("身体变化 · 关闭视窗","cost","screen","关闭视窗时的不适减原不适，乘一万",10000.)]
    p = {r["choice"]:r for r in read(OUT/"recovery.csv") if r["group"]=="pooled"}["poor"]
    text = ["同伴往哪边走，确实透露了果色。" if signal else "同伴落点透露果色的证据未在两批中稳定出现。",
            "她自己的估计也更准了。" if inside else "她会据此改选，整体估计仍比各猜一半差。",
            f'她有 {int(p["n"]):,} 次先去了补给较少的一端，其中 {int(p["next28_same_round_other_site"]):,} 次在换果前又去另一端吃到了补给较多的果子。',
            "两批都观察到身体改善。" if body else "身体不适没有稳定减少。"]
    charts = {}
    rows = read(OUT/"calibration.csv")
    for key in ("linked","separate","screen"):
        values = {(r["subset"],r["metric"]):r for r in rows if r["group"]=="pooled" and r["condition"]==key}
        def pair(subset,x,y):
            v,u = values[subset,x],values[subset,y]
            return dict(n=int(v["count"]),p=float(v["mean"]),actual=float(u["mean"]))
        charts[key] = dict(bins=[pair("band"+str(j),"confidence","correct") for j in range(5,10)],
                           overall=pair("all","confidence","correct"),
                           seen=pair("prior","previous","repeat_rate"))
    return dict(headline="隔着窗，她会往哪边走？",summary="".join(text),
                period="第 1014 至 1109 天 · 以下读数取后 48 天",stats=stat,metrics=metric,charts=charts)


def main():
    for f in (EXTRA,TRACE,ARRIVALS):
        check_snapshot(f)
    selected = pick()
    data = stats()
    data["stories"] = [story(title,r) for title,r in selected]
    csvout(OUT/"examples.csv",[dict(title=title,**r) for title,r in selected])
    (OUT/"examples.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
    (OUT/"004-G.html").write_text(render(data),encoding="utf8")
    print("Scenes",len(selected))
    for x in data["stories"]:
        print(x["title"],x["meta"],x["note"])


if __name__=="__main__":
    main()
