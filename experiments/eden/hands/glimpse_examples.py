"""Select and verify short episodes. The two main illustrations are chosen without using outcomes."""
from collections import defaultdict
import json
from glimpse_base import (BEGIN,DAY,CYCLE,SPAN,BLOCKS,QUERY,RHYTHMS,JOBS,OUT,Days,token,
                          np,folder,previous,roster,read,readnp,csvout,eq,check_snapshot,SCORED,
                          file_plan,source)
from glimpse_replay import path
from glimpse_score import identity
from canopy_examples import time, verb, OPTIONS, ARM
from glimpse_view import render

LABELS = {"linked":"主线","reverse":"反转","mixed":"打乱"}
COLORS = "甲乙"


def opening():
    """A strict negative control when both rules happen to give identical initial frames."""
    people = {identity(r):r for r in roster() if r["dark"]}
    rows = []
    for job in JOBS:
        meta = readnp(file_plan(job[0],0))
        first = meta["draws"][:,0,:4]
        possible = meta["dark"]&(first==first[:,:1]).all(1)
        ids = np.flatnonzero(possible)
        renew = source(meta,"linked")[:,0]
        eq(renew,~source(meta,"reverse")[:,0])
        copies = []
        for c in ("linked","reverse"):
            root = folder(c,0)
            with np.load(root/"light"/token(*job)) as z:
                seen = {k:z[k][ids,:QUERY+1] for k in
                        ("awake","actor","mark","near","dim","truth","prob","opts","peer_prediction")}
            with np.load(root/"raw"/token(*job)) as z:
                seen.update({k:z[k][ids,:QUERY+1] for k in ("pos","trace","op","full","eat")})
            copies.append(seen)
        a,b = copies
        for k in a:
            eq(a[k],b[k])
        exact = (a["awake"]&~a["near"]).all(1)
        for j,i in enumerate(ids):
            rows.append(dict(people[*job,i],tick=BEGIN+QUERY,exact=int(exact[j]),renew=int(renew[i]),
                             left=int(first[i,0]),rhythm=int(meta["rhythm"][i,0]),
                             left_b=float(a["prob"][j,QUERY]),choice=int(a["opts"][j,QUERY,0])))
    return rows


def events():
    by = {identity(r):r for r in roster() if r["dark"]}
    for c in ("linked","reverse","mixed"):
        for job in JOBS:
            data = readnp(path(c,job))
            eligible = data["same"] & ((data["block"]>=2) if c!="reverse" else
                                      ((data["block"]>=2)|(data["tick"]==BEGIN+QUERY)))
            if c=="linked":
                eligible |= data["same"] & (data["tick"]==BEGIN+QUERY)
            for j in np.flatnonzero(eligible):
                i = int(data["id"][j])
                d = by[*job,i]
                first = int(data["four"][j,0])
                fresh = int(data["truth"][j])
                rich = fresh^int(data["fertile"][j])
                choice,alt = int(data["opts"][j,0]),int(data["alt_choice"][j])
                def gain(a):
                    return 1 if a==rich else -1 if a==1-rich else 0
                def match(k):
                    p = float(data[k][j])
                    return p if first else 1.-p
                yield dict(d,condition=c,block=int(data["block"][j]),tick=int(data["tick"][j]),
                           partner=int(data["partner"][j]),actor=int(data["actor"][j]),
                           rhythm=int(data["rhythm"][j]),renew=int(data["renew"][j]),
                           first=first,truth=fresh,choice=choice,alt=alt,rich=rich,
                           p=match("prob"),q=match("alt_prob"),seen_after=int(data["seen_after"][j]),
                           movement=gain(choice)-gain(alt))


def key(r):
    return (r["condition"],*identity(r),r["tick"])


def pick(rows):
    selected,used = [],set()
    def add(r,title,reason):
        assert key(r) not in used
        selected.append(dict(r,title=title,reason=reason))
        used.add(key(r))
    core = [r for r in rows if r["condition"]=="linked" and r["block"]>=2]
    # Match within a person on visible features at query, without matching on choice,
    # the eventual answer or the estimated probability. Prefer the original replication arm.
    cells = defaultdict(lambda: [[],[]])
    for r in core:
        cells[identity(r),r["first"],r["tick"]%DAY,r["partner"],r["actor"]][r["renew"]].append(r)
    pairs = [(a,b) for left,right in cells.values() for a in left for b in right]
    def score(pair):
        a,b = pair
        return (a["group"]!="replication",1-a["original"],abs(a["tick"]-b["tick"]),
                min(a["tick"],b["tick"]),identity(a))
    if pairs:
        a,b = min(pairs,key=score)
        for x,title in ((a,"同一钟点 · 片段一"),(b,"同一钟点 · 片段二")):
            add(x,title,"同一个人、同一钟点、同一位邻居、窗中此刻所见和四眼果色相同。两个日子的身体和此前经历可以不同。")
    # A factual negative control. Before the first round, both bodies and all weights agree.
    first = defaultdict(dict)
    for r in rows:
        if r["tick"]==BEGIN+QUERY:
            first[identity(r)][r["condition"]] = r
    common = [(v["linked"],v["reverse"]) for v in first.values()
              if "linked" in v and "reverse" in v and v["linked"]["first"]==v["reverse"]["first"]]
    if common:
        a,b = min(common,key=lambda pair:identity(pair[0]))
        assert a["renew"]!=b["renew"]
        for k in ("p","q","first","truth","rhythm","choice","alt","actor","partner"):
            assert a[k]==b[k],k
        for x,title in ((a,"刚接档 · 片段一"),(b,"刚接档 · 片段二")):
            add(x,title,"从同一存档开始，打开的时刻和四眼所见相同。中间有无重摆只有研究者知道。")
    all_late = [r for r in rows if r["block"]>=2]
    def earliest(test,title,reason,candidates=None):
        possible = [r for r in (core if candidates is None else candidates) if key(r) not in used and test(r)]
        if possible:
            r = min(possible,key=lambda r:(r["condition"]!="linked",r["tick"],identity(r)))
            add(r,title,reason)
            return True
        return False
    for sign,title in ((1,"去向对照 · 片段一"),(-1,"去向对照 · 片段二")):
        if not earliest(lambda r:r["movement"]*sign>0,title,
                      "交换四眼的时刻，保留其他感觉、身体和动作抽数。两种估计让她在第 9 刻作出不同选择。",all_late):
            earliest(lambda r:r["choice"] in (0,1) and (r["choice"]==r["rich"])==(sign==1),title,
                     "她在第 9 刻走向一端。到那里之后她仍可以改变主意。")
    earliest(lambda r:r["choice"] not in (0,1),"没有出发寻食","第 9 刻她选择了别的活动。")
    earliest(lambda r:not r["seen_after"],"最后一眼","这次她后来一直没有看清新摆法。研究者仍用当刻摆放核算预测。")
    earliest(lambda r:r["condition"]=="mixed" and r["truth"]!=r["first"],"另一种日程",
             "这条诊断经历里，节奏与重摆次数没有固定关系。",all_late)
    assert len(selected)>=4
    return selected


def story(r):
    seed,arm,i = identity(r)
    name = token(seed,arm)
    c,b = r["condition"],r["block"]
    first = r["tick"]-QUERY
    j = first-BEGIN-b*SPAN
    assert 0<=j<=SPAN-CYCLE and j%CYCLE==0
    root = folder(c,b)
    with np.load(root/"light"/name) as z:
        light = {k:z[k][i,j:j+CYCLE] for k in
                 ("awake","dim","truth","actor","prob","partner","near")}
        eq(z["opts"][i,j+QUERY,0],r["choice"])
    with np.load(root/"raw"/name) as z:
        raw = {k:z[k][i:i+1,j:j+CYCLE] for k in ("trace","op","eat","pos")}
        energy = (z["trace"][i,j-1,6] if j else
                  Days.load(previous(c,b)/"body"/name).y.energy[i])
    assert (light["partner"]==r["partner"]).all() and light["actor"][QUERY]==r["actor"]
    scheduled = RHYTHMS[r["rhythm"]]
    eq(np.flatnonzero(light["awake"][:QUERY+1]&~light["dim"][:QUERY+1]),scheduled)
    eq(light["near"][:QUERY+1],False)
    eq(light["truth"][scheduled],r["first"])
    eq(light["truth"][QUERY:],r["truth"])
    frames = []
    for h in range(CYCLE):
        awake = bool(light["awake"][h])
        actor = int(light["actor"][h])
        color = COLORS[light["truth"][h]]
        plan = bool(h in scheduled)
        frames.append(dict(slot=h,clock=time(first+h).split()[-1],awake=awake,
                           seen=color if awake and not light["dim"][h] else None,truth=color,
                           reset=h in (0,QUERY) or bool(r["renew"] and plan),planned=plan,
                           prob=float(light["prob"][h]) if awake else None,
                           pos=int(raw["pos"][0,h]),act=verb(raw,0,h),
                           energy=float(energy),peer=actor if actor>=0 else None))
        energy = raw["trace"][0,h,6]
    assert frames[QUERY]["seen"] is None
    p = frames[QUERY]["prob"]
    assert r["p"]==(p if r["first"] else 1-p)
    note = r["reason"]
    if r["choice"] in (0,1):
        note += "这一步到达的是"+("高" if r["choice"]==r["rich"] else "低")+"补给一端。"
    note += "这位孩子吃"+COLORS[r["rich"]^r["truth"]]+"果得到的补给较多。"
    return dict(title=r["title"],person=f"{seed} · {i} 号 · {ARM[arm]}童年",
                day=first//DAY+1,branch=LABELS[c],rhythm="AB"[r["rhythm"]],renew=bool(r["renew"]),
                color=COLORS[r["first"]],match=r["p"],alt_match=r["q"],
                choice=OPTIONS[r["choice"]],alt_choice=OPTIONS[r["alt"]],note=note,frames=frames)


def grouped():
    source = read(OUT/"conditional.csv")
    panel = read(OUT/"background.csv")
    groups = []
    for k,label in (("initial","初测"),("replication","复测"),("pooled","合并")):
        actual = {r["metric"]:r for r in source if r["group"]==k and
                  r["stage"]=="late" and r["condition"]=="linked"}
        counts, = [r for r in read(OUT/"opportunities.csv") if
                   r["group"]==k and r["stage"]=="late" and r["condition"]=="linked"]
        fixed = {(int(r["block"]),r["metric"]):r for r in panel if r["group"]==k}
        def interval(r):
            return [float(r[v]) for v in ("mean","lo","hi")]
        base,lo,hi = interval(fixed[0,"D0"])
        trend = [dict(day=1109,L=base,R=-base,M=base,
                      bounds=dict(L=[lo,hi],R=[-hi,-lo],M=[lo,hi]))]
        for b in range(BLOCKS):
            trend.append(dict(day=1109+(b+1)*24,**{h:float(fixed[b,h]["mean"]) for h in "LRM"},
                              bounds={h:interval(fixed[b,h])[1:] for h in "LRM"}))
        groups.append(dict(key=k,label=label,n=int(actual["actual_gap"]["n"]),cases=int(counts["same"]),
                           signal=interval(actual["actual_gap"]),estimate=interval(actual["est_gap"]),
                           paired=interval(fixed[BLOCKS-1,"both"]),
                           repeat=float(actual["repeat_actual"]["mean"]),renew=float(actual["renew_actual"]["mean"]),
                           repeat_est=float(actual["repeat_est"]["mean"]),renew_est=float(actual["renew_est"]["mean"]),
                           trend=trend))
    return groups


def verdict(gates):
    samples = [r for r in gates if r["group"] in ("initial","replication")]
    assert len(samples)==2
    def passed(k):
        return all(int(r[k]) for r in samples)
    if not (passed("linked_coverage") and passed("reverse_coverage")):
        return "至少一批的两类经历配对不足，难以判断她遇到了多大的差别。"
    if not passed("information"):
        return "下一次同色的机会差异没有在两批的两种安排中都得到确认。"
    fact = "同一回合有一种摆法更常出现。按这个偏向各自抽取四次且碰巧同色时，下一次也同色的机会更高。"
    if not passed("backgrounds"):
        return fact+"可用的旧片段覆盖不足，无法判断她是否学会这种区别。"
    failed = [label for k,label in (("L","主线"),("R","反转")) if not passed(k)]
    if failed:
        return fact+"第 1205 天末，在相同的旧片段上，"+"和".join(failed)+"的四次与一次之差未能在两批中都稳定大于零。"
    if not (passed("L_gain") and passed("R_gain")):
        return fact+"期末固定片段的两种安排都显示出差别，相对起点的提高未能稳定复现。"
    if not (passed("L_mixed") and passed("R_mixed")):
        return fact+"期末固定片段的两种安排都显示出差别，相对打乱日程的优势未能稳定复现。"
    if not passed("both"):
        return fact+"第 1205 天末，配对后的差值没有在两批中都稳定大于零。"
    assert passed("learned")
    return fact+"第 1205 天末，固定片段中两份相反安排都对各自对应四次摆放的节奏给了更高的同色估计。"


def build():
    check_snapshot(SCORED)
    initial = opening()
    selected = pick(list(events()))
    stories = [story(r) for r in selected]
    first = [s for s in stories if s["title"].startswith("刚接档")]
    if first:
        left,right = first
        for a,b in zip(left["frames"][:QUERY+1],right["frames"][:QUERY+1]):
            for k in a:
                if k!="reset":
                    assert a[k]==b[k],k
    text = verdict(read(OUT/"gates.csv"))
    payload = dict(summary=text,groups=grouped(),stories=stories)
    csvout(OUT/"opening.csv",initial)
    csvout(OUT/"examples.csv",selected)
    (OUT/"examples.json").write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    (OUT/"004-H.html").write_text(render(payload),encoding="utf8")
    print("Saved",len(selected),"episodes")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    build()
