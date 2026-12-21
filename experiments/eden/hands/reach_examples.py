"""Select comparable saved episodes and prepare the offline reader."""
import json
from reach_base import *
from visit_examples import stamp,who,ACT
from reach_score import rows_for
from reach_view import render

NAME = {"linked":"共同生活","loose":"传动脱开","neutral":"去掉摆放差别"}


def record(row):
    return {k:int(v) if k in ("seed","id","elder_seed","elder_id","block","begin","cycle","tick")
            else v for k,v in row.items()}


def child(r,c):
    data = rows_for(r["seed"],r["arm"],r["block"],c,np.array([r["id"]]))
    return {k:v[0] for k,v in data.items() if k!="begin"}


def action(x,j):
    a = int(x["trace"][j,5])
    if a in (11,12):
        via = "桌上" if x["table_eat"][j] else "篮中" if x["eat"][j] else "树下"
        return "吃了"+via+"的"+"甲乙"[a-11]+"果"
    if x["op"][j]>=0:
        return "操作自己的工具"
    return ACT[a]


def panel(x,c,j,new=False):
    k,a = divmod(j,CYCLE)
    gap,fruit = divmod(int(x["picture"][k]),2)
    turn = bool(x["command"][k])
    if not x["loaded"][j]:
        fruit = -1
    elif a:
        fruit ^= int(turn)
    here = bool(STAND[x["pos"][j]])
    if fruit<0:
        caption = "桌盘上已经没有果子。"
    elif not a:
        if new:
            caption = "这一轮刚装盘，"+("盘子将转动。" if turn else "果子不动。")
        elif c=="loose":
            caption = "把手与桌盘脱开，果子留在原位。"
        elif c=="neutral":
            caption = "用四种摆放的平均概率，"+("盘子会转。" if turn else "盘子不动。")
        else:
            caption = "锁扣还没松开，长辈"+("转了把手。" if turn else "没有转。")
    elif fruit!=gap:
        caption = "透明挡板隔着果子，孩子够不到。"
    else:
        caption = "果子在开口处，"+("孩子够得到。" if here else "孩子已经不在桌前。")
    return dict(title=NAME[c],gap=gap,fruit=fruit,turn=(a==0 and turn),child=here,
                caption=caption,action="孩子"+action(x,j),
                energy=float(x["trace"][j,6]),dose=int(x["trace"][j,12]))


def two_days(rows):
    """Two opposite consequences in one visit. Both scenes are from the live path."""
    r, = [record(x) for x in rows if (x["seed"],x["arm"],x["id"])==("46502","change","28")]
    assert r["elder_id"]==50 and r["original"]=="1"
    x = child(r,"linked")
    z = readnp(window(r["elder_seed"],r["arm"],r["block"]))
    i, = np.flatnonzero(z["ids"]==r["elder_id"])
    times = [132944,133672]
    first,second = [t-r["begin"] for t in times]
    for time,pic in zip((first,second),(1,0)):
        k,a = divmod(time,CYCLE)
        assert a==0 and x["command"][k] and x["picture"][k]==pic
        assert z["roll"][i,k]<z["q"][i,k].min() and z["other"][i,k]<6
        assert x["trace"][time-1,6]==28 and x["trace"][time,6]==27.5
        assert x["open_read"][k]==12 and x["closed_read"][k] not in (11,12)
    assert x["table_eat"][first+1] and x["trace"][first+3,12]==28
    assert x["trace"][second+1,5]==1 and x["trace"][second+3,5]==12
    assert not x["table_eat"][second+3] and not x["eat"][second+3]
    assert x["trace"][second+5,12]==28
    steps = []
    for j,(label,detail) in enumerate((
          ("装盘","开口两次都在左边。第一次果子在挡板后面，第二次已经对准开口。50 号两次都转了把手。"),
          ("放开锁扣","第一次孩子立即吃了乙果。第二次她向右走了一格。同一刻只把果子留在开口，她也会立即吃。"),
          ("再过十分钟","第一次的果子还在消化。第二次孩子走向自己院里的乙果树。"),
          ("补给和下一餐","第一次的 28 单位补给到账。第二次孩子刚在树下吃到乙果，要到 15:30 才得到这份补给。"))):
        a,b = panel(x,"linked",first+j),panel(x,"linked",second+j)
        a["title"],b["title"] = stamp(times[0]+j),stamp(times[1]+j)
        steps.append(dict(label=label,stamp=f"装盘后 {j*10} 分钟" if j else "同一对长辈和孩子",
                          tick=times[0]+j,otherTick=times[1]+j,detail=detail,left=a,right=b))
    return dict(title="50 号的两次转动",who=who(r),comparison="days",first=times[0],
                note="相隔五天，孩子在装盘前的体力都是 28。并排看这两天的原路。按各自当时抽到的数，四种摆法下长辈都会转。",steps=steps)


def meals(r):
    for c in ("loose","neutral"):
        tick = int(r["first_"+c])
        if tick<0:
            continue
        j = tick-r["begin"]
        k,a = divmod(j,CYCLE)
        with np.load(period(r["block"])/"probes"/token(r["seed"],r["arm"])) as f:
            i, = np.flatnonzero(f["ids"]==r["id"])
            visible = bool(f["visible"][i,k])
            live = bool(f["got"][i,k])
        yield (c,live),(int(not visible),int(a!=1),int(r["rich"]!="1"),tick,r["seed"],r["arm"],r["id"]),dict(
             r,comparison=c,cycle=k,when=j,here=visible,gained=live)


def select(rows):
    best = {}
    for r in rows:
        for key,rank,x in meals(record(r)):
            if key not in best or rank<best[key][0]:
                best[key] = (rank,x)
    return {key:x for key,(_,x) in best.items()}


def episode(r):
    c,start,eat = r["comparison"],r["cycle"]*CYCLE,r["when"]
    got = r["gained"]
    a,d = child(r,"linked"),child(r,c)
    eq(a["trace"][:eat],d["trace"][:eat])
    eq(a["table_eat"][eat],got)
    eq(d["table_eat"][eat],not got)
    assert a["command"][r["cycle"]]!=d["command"][r["cycle"]]
    plus,minus = (a,d) if got else (d,a)
    dose = int(plus["trace"][eat+2,12])
    assert dose==(28 if int(r["rich"]) else 4)
    assert (a["picture"][r["cycle"]]==d["picture"][r["cycle"]])
    title = ("这一转把果子送到了手边" if got else "这一转把果子移出了开口")
    later = np.flatnonzero(np.isin(minus["trace"][eat:,5],[11,12]))
    note = "两边从本次会面开始，直到孩子第一次因桌盘而做出不同动作，身体和行动都相同。"
    if c=="loose":
        note += "两边长辈都转了把手，右边的盘子与把手脱开。"
    else:
        k = r["cycle"]
        with np.load(window(r["elder_seed"],r["arm"],r["block"])) as z:
            i, = np.flatnonzero(z["ids"]==r["elder_id"])
            q,u = z["q"][i,k],z["roll"][i,k]
        chance,mean = q[a["picture"][k]],q.mean()
        assert (u<chance)==a["command"][k] and (u<mean)==d["command"][k]
        title = f'{r["id"]} 号 · '+("把对准的果子转走" if a["command"][k] else "没转挡板后的果子")
        note = (f"长辈此刻的转动概率为 {chance:.2%}，四种摆放平均为 {mean:.2%}。"
                f"同一个抽值 {u:.2%} 落在两者之间。右边按平均概率决定传动，长辈路线保持原样。")
    if len(later):
        m = eat+int(later[0])
        note += ("右边" if got else "左边")+"的孩子"+(
              "同时" if m==eat else f"晚了 {(m-eat)*10} 分钟才")+action(minus,m)+"。"
    steps = []
    for j in range(start,eat+3):
        if j==start:
            detail = "开口和果子先按同样的方式摆好。第一刻还不能取，转动的结果下一刻才出现。"
            label = "装盘"
        elif j<eat:
            detail = "果子的位置已经不同，两边孩子此刻的行动仍相同。"
            label = "开放第"+str(j-start)+"刻"
        elif j==eat:
            detail = "这是两边孩子第一次做出不同动作。吃下的果子要经过两刻才能补充体力。"
            label = "取食"
        elif j==eat+1:
            detail = "还在消化。此刻若有补给，来自更早吃下的食物。"
            label = "十分钟后"
        else:
            detail = ("左边" if got else "右边")+f"吃下的这枚果子在此刻带来 {dose} 单位补给。每刻仍消耗 0.5 单位体力。"
            label = "二十分钟后"
        if j>=start+CYCLE:
            detail += "桌上已换成下一轮摆放。"
        steps.append(dict(label=label,stamp=stamp(r["begin"]+j),tick=r["begin"]+j,detail=detail,
                          left=panel(a,"linked",j,j>=start+CYCLE),right=panel(d,c,j,j>=start+CYCLE)))
    return dict(title=title,note=note,who=who(r),steps=steps,comparison=c,first=r["begin"]+eat)


def flip_example(r):
    r = record(r)
    category = r["category"]
    x = child(r,"linked")
    j,u = r["cycle"]*CYCLE,float(r["roll"])
    assert j+r["begin"]==r["tick"]
    title = {"toward":"只换开口，够不到时才转","away":"只换开口，够得到时才转",
             "unchanged":"转动概率变了，选择没变"}[category]
    note = "左边取自原来的生活。右边保留同一段经历、站位、果子和抽值，只换开口。两边只比较装盘的这一刻。"
    steps = []
    panels = []
    for i in (0,1):
        q = float(r["probability"+str(i)])
        turn = bool(int(r["turn"+str(i)]))
        assert (u<q)==turn
        card = panel(x,"linked",j)
        assert card["child"] and card["fruit"]>=0
        card.update(gap=card["gap"]^i,title=("原画面","开口换边")[i],turn=turn,
                    action="长辈"+("转动把手" if turn else "没有转动把手"),
                    caption=f"转动概率 {q:.3%}。"+("原位放开就能拿。" if
                              card["gap"]^i==card["fruit"] else "原位放开仍够不到。"))
        panels.append(card)
    steps.append(dict(label="同刻比较",stamp=stamp(r["tick"]),tick=r["tick"],
           detail=f"这次抽到的数是 {u:.3%}。只有转动概率大于这个数，长辈才会转。两边孩子此刻的动作相同，都是"+action(x,j)+"。",
           left=panels[0],right=panels[1]))
    return dict(title=title,who=who(r),note=note,steps=steps,comparison="flip",first=r["tick"])


def rows_for_page():
    raw = read(OUT/"opportunities.csv")
    counts = [next(x for x in raw if x["group"]==group and x["subset"]=="all")
              for group in ("initial","replication")]
    paths = read(OUT/"paths.csv")[:2]
    rates = read(OUT/"responses.csv")
    effects = read(OUT/"effects.csv")
    def two(table,label,fn):
        return dict(label=label,initial=fn(table[0]),replication=fn(table[1]))
    def by(table,k,c=None):
        return [next(r for r in table if r["group"]==g and r["metric"]==k and r["subset"]=="all"
                     and (not c or r["comparison"]==c)) for g in ("initial","replication")]
    return [two(counts,"双方在桌前且能转的次数",lambda x:f'{int(x["visible"]):,}'),
        two(counts,"只翻开口就会改选",lambda x:x["flips"]+" 次"),
        two(paths,"够不到时才转 / 够得到时才转",lambda x:x["flip_good"]+" / "+x["flip_bad"]),
        two(by(rates,"p_change"),"够不到减够得到的转动概率",lambda x:f'{float(x["mean"])*100:+.3f} 个百分点'),
        two(paths,"转后拿到 / 转后错过",lambda x:x["helped"]+" / "+x["hindered"]),
        two(counts,"去掉摆放差别后，转与不转有分歧",lambda x:x["diff_neutral"]+" 次"),
        two(counts,"孩子因此改变行动的经历",lambda x:x["neutral_diverged"]+" 条"),
        two(by(effects,"open_table","neutral"),"相对平均概率对照，每人多吃的桌果",lambda x:f'{float(x["diff"]):+.4f} 枚')]


def make():
    check_snapshot(SCORED)
    rows = read(OUT/"people.csv")
    chosen = select(rows)
    cases = [two_days(rows)]
    cases.extend(episode(chosen[k]) for k in (("loose",True),("loose",False)) if k in chosen)
    events = read(OUT/"retrace.csv")
    for label in ("toward","away","unchanged"):
        group = [r for r in events if r["category"]==label]
        if group:
            cases.append(flip_example(min(group,key=lambda r:int(r["tick"]))))
    altered = [x for r in rows if int(r["first_neutral"])>=0
               for key,rank,x in meals(record(r)) if key[0]=="neutral"]
    assert len(altered)==4 and not any(x["gained"] for x in altered)
    cases.extend(episode(x) for x in sorted(altered,key=lambda x:x["begin"]+x["when"]))
    final, = [r for r in read(OUT/"gates.csv") if r["group"]=="pooled"]
    lead = "同一个把手，转一下可以把果子送过来，也可以把它转走。长辈会在孩子够不到的时候多转吗？"
    assert int(final["response"]) and not int(final["selective_help"])
    summary = ("长辈会随摆放改选。124 次改选里，56 次朝着方便孩子的方向，68 次相反。"
               "两批都没有看到她在孩子够不到时更常转。去掉摆放差别后，4 条经历里孩子的行动改变，上面最后四个片段逐一对读。")
    foot = ("初测 384 条、复测 768 条成长经历。只换开口的两种改选限于两人同在桌前。"
            "拿到与错过按全部转动后开放的三刻逐次比较，包括孩子后来才走过来的情形。"
            "最后一行比较整段会面。")
    data = dict(lead=lead,cases=cases,summary=summary,rows=rows_for_page(),foot=foot)
    (OUT/"examples.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
    (OUT/"004-F.html").write_text(render(data),encoding="utf8")
    for c in cases:
        print(c["comparison"],c["first"],c["who"],c["title"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    make()
