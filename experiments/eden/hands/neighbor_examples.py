"""Read selected trajectories and saved pre-test probabilities. No new life or fitting."""
import json

from neighbor_score import (OUT, LAYOUTS, CUT, DAY, AGES, token, target, readnp, read,
                            np, check_snapshot, MODELS)

# Entries are illustrative matched scenes selected after scoring.
EXAMPLES = {
    "fruit":[
        (46502,"replay",87,"87 号 · 相同钟点，相同出发格",
         "87 号自己常吃乙果。甲树在右上时，两位同伴都在 21:30 从第 17 格出发。换一个布局，再看她给同两人的预期。",
         [(117297,117729),(117440,117586)]),
        (46503,"replay",119,"119 号 · 两位同伴的纹理相同",
         "两位同伴看上去都是纹理 11。编号来自记录，119 号在同一时段只能读到一份共同的预期。",
         [(116290,117729),(117993,116982)]),
        (46501,"replay",90,"90 号 · 自己和两位同伴吃得不同",
         "90 号自己常吃乙果。两位同伴的纹理各异，但她看到的取食记录十分相似。辨得出两个人时，给出相近的预期也可能很有用。",
         [(116145,117729),(116145,117153)]),
        (46501,"stable",12,"12 号 · 初测中的两位同伴",
         "两位同伴从原来长甲树的第 5 格起步。两种新布局把树放到了另外两处。观察树种换边后各自走向哪里。",
         [(117729,117441),(117011,116719)])],
    "move":[
        (46502,"replay",87,"87 号 · 同一对同伴，下一步会走吗",
         "相处期，她看清 20 号移步或停留 202 次，37 号 145 次。对照两种布局里的片段，看看谁更常走动和谁这次会走，答案是否一致。",
         [(117244,118108),(116085,117093)]),
        (46501,"stable",12,"12 号 · 两个上午的 11 点",
         "甲树在右上时，这是测试的头两天。两次都从第 10 格起步。她能从过去的相处中猜出谁会留在原地吗？",
         [(115938,116082),(117719,117287)]),
        (46503,"replay",119,"119 号 · 同一种纹理，两种行动",
         "问的是两次不同的相遇。同一时段，同一种纹理，让她在这两次相遇时给出了相同预期。",
         [(116072,117080),(116070,116358)])]
}


def stamp(t):
    minute = (t%DAY*10+8*60)%(24*60)
    return f"第 {t//DAY+1} 天 {minute//60:02d}:{minute%60:02d}"


def event(a,train,z,i,slot,task,tick):
    e, = a[(a["id"]==i)&(a["tick"]==tick)]
    assert e["slot"]==slot
    visits = []
    for d in AGES:
        y = train[task][i,:d*DAY]
        visible = train["slot"][i,:d*DAY]==slot
        visits.append([int(((y>=0)&visible).sum()),int(((y==1)&visible).sum())])
    actor,j = int(e["peer"]),tick-CUT
    pos,end = int(e["start"]),int(e["finish"])
    assert pos==z["pos"][actor,j] and end==z["pos"][actor,j+1]
    move = int(z["trace"][actor,j,5])
    if task=="fruit":
        assert z["trace"][actor,j+1,5]==11+e["y"] and not z["eat"][actor,j+1]
        note = f"从第 {pos} 格到第 {end} 格，下一刻在树下进食。"
    else:
        note = f"从第 {pos} 格走到第 {end} 格。" if pos!=end else f"仍在第 {pos} 格。"
        if move==4 and z["holding"][actor,j] and not z["holding"][actor,j+1]:
            obj = "石头" if z["trace"][actor,j-1,1]<0 else "木块"
            note = f"在第 {pos} 格放下了{obj}。"
    return dict(id=actor,mark=int(e["mark"]),stamp=stamp(tick),seen=visits[-1][0],
                yes=visits[-1][1],visits=visits,tick=tick,start=pos,end=end,
                p=e["p"][:,0].tolist(),mean=e["p"][:,MODELS.index("mean")].tolist(),
                y=int(e["y"]),result=note)


def case(task,seed,arm,i,title,note,times):
    name = token(seed,arm)
    train = readnp(target("linked","learn")/"view"/name)
    layouts = {}
    with np.load(OUT/"questions"/name,allow_pickle=False) as qa:
        for key,points in zip(LAYOUTS,times):
            a = qa[task+"_"+key]
            z = readnp(target(key,"test")/"raw"/name)
            peers = [event(a,train,z,i,u,task,tick) for u,tick in enumerate(points)]
            assert peers[0]["start"]==peers[1]["start"]
            assert points[0]%DAY//36==points[1]%DAY//36
            layouts[key] = peers
    group = "初测" if seed==46501 else "复测"
    who = f"观察者 {i} 号　·　{group} {seed}　·　童年档 {arm}"
    return dict(title=title,who=who,note=note,layouts=layouts)


def statistics(task):
    def rows(file):
        return [r for r in read(OUT/file) if r["task"]==task and r.get("subgroup","all")=="all"
                and r.get("layout","both")=="both"]
    tests = rows("gates.csv")
    summary = rows("summary.csv")
    changes = rows("contrasts.csv")
    result = []
    fields = ("actual","swap","mean","merged")
    for batch,label in (("initial","初测"),("replication","复测")):
        ok, = [r["passed"]=="1" for r in tests if r["group"]==batch]
        x, = [r for r in summary if r["group"]==batch and r["variant"]=="main"]
        estimates = {r["control"]:[float(r[k]) for k in ("lo","hi")] for r in changes
                     if r["group"]==batch and r["variant"]=="main"}
        result.append(dict(group=label,n=int(x["n"]),clusters=int(x["clusters"]),
                           gains=[estimates[k] for k in fields[1:]],
                           **{"pass":ok},**{k:float(x[k]) for k in fields}))
    combined = {r["variant"]:float(r["actual"]) for r in summary if r["group"]=="pooled"}
    return result,[combined[k] for k in ("day0","day4","day12","main")]


def collect():
    check_snapshot(OUT/"end.sha256")
    tasks = {}
    for kind,title,note in (
        ("fruit","吃哪种果子","在同伴起步前读出吃乙果的概率。两棵树都还有果子，离同伴至少两格。993 条成长经历在两种新布局中都看清过两位同伴取食。"),
        ("move","会不会移步","只在同伴位于中间一行时读出移步概率。1,152 条成长经历都获得了足够的观察机会。同一位置放下东西也算留在原格。")):
        rows,scores = statistics(kind)
        tasks[kind] = dict(title=title,note=note,rows=rows,scores=scores,
                           cases=[case(kind,*x) for x in EXAMPLES[kind]])
    lead = "换过树位，她仍能凭外观记住同伴常吃哪种果子。对接下来十分钟的走动，分人预测没有稳定胜过两人平均。"
    data = dict(lead=lead,tasks=tasks)
    (OUT/"examples.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,
                                               allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    collect()
