"""Read-only examples and supplementary counts from 004-C. No calls to the policy."""
from transfer_c import *
from collections import Counter

LABEL = {"new":"旧记录全读","new_none":"暂停读取旧记录","new_seen":"只读旧旁观",
         "new_own":"只读旧亲历","reverse":"机构反转","reverse_none":"反转，暂停读旧记录"}
ARM = {"stable":"稳定","replay":"配餐","change":"反复改变"}
EXAMPLES = [
    ("stable-46502.npz",45,"new","new_none","同刻动手，走法不同",
     "面板从第 {prior_site} 格移到第 {site} 格。两边都在 10:20 伸手。左边先拉再转，右边连续转了三下。"),
    ("stable-46502.npz",20,"new","new_none","她也能直接去树下",
     "左边转、拉之后吃到篮中果。右边拉了一下就停手，转去树下进食。两边获得能量只差一刻。"),
    ("replay-46503.npz",111,"new_seen","new_none","单靠旧旁观也能做成",
     "两边都暂时读不到来这里之前的工具亲历。左边能读旧旁观，连做转、拉、拉、转后落果。右边第一下拉完就走开了。"),
    ("stable-46503.npz",22,"new","reverse","相同的两下，结果不同",
     "两边先拉再转，只有左边落果。右边的机构已反转，她移动了一格，随后转、拉成功。"),
    ("change-46503.npz",109,"new","new_none","旧经验也会带来失手",
     "左边先连转两下，走了一格后再次动手才成功。右边第一次就转、拉成功。")]


def frame(z,i,j):
    op = int(z["op"][i,j])
    act = int(z["trace"][i,j,5])
    if op>=0:
        action = ("转轮","拉柄")[op]
    elif act<4:
        action = "移步"
    elif act==4:
        action = "放下"
    elif act<9:
        action = "推动"
    elif act==9:
        action = "拿起"
    elif act==10:
        action = "停留"
    elif act in (11,12):
        action = "进食" if z["eat"][i,j] else "吃树果"
    elif act==13:
        action = "睡眠"
    else:
        assert act in (14,15)
        action = "去树下"
    return dict(pos=int(z["pos"][i,j]),full=bool(z["full"][i,j]),action=action,
                energy=float(z["trace"][i,j,6]),drop=bool(z["drop"][i,j]),
                gain=int(z["trace"][i,j,12]),
                eat=bool(z["eat"][i,j]),holding=bool(z["holding"][i,j]),
                op=op,act=act,draw=float(z["draw"][i,j]),prob=z["prob"][i,j].tolist())


def scenes(index):
    result = []
    for name,i,left,right,title,note in EXAMPLES:
        a,b = (index[c][name,i] for c in (left,right))
        j = int(a["first_touch"])-BEGIN
        assert j>=0 and a["first_touch"]==b["first_touch"] and a["site"]==b["site"]
        start = max(0,j-2)
        blocks = []
        for c in (left,right):
            z = readnp(target(c)/"raw"/name)
            blocks.append(dict(label="原规则" if right=="reverse" and c==left else LABEL[c],
                               condition=c,frames=[frame(z,i,t) for t in range(start,start+10)]))
        assert blocks[0]["frames"][j-start]["draw"]==blocks[1]["frames"][j-start]["draw"]
        who = f'{a["seed"]} 批 · {ARM[a["arm"]]}童年 · {i} 号'
        result.append(dict(title=title,note=note.format(**a),who=who,site=int(a["site"]),
                      trees=z["trace"][i,j,10:12].astype(int).tolist(),start=BEGIN+start,
                      focus=j-start,branches=blocks))
    return result


def describe(data):
    index = {c:{(r["file"],int(r["id"])):r for r in data
                if r["condition"]==c and int(r["eligible"])} for c in TESTS}
    bars = []
    for suffix in ("","_own","_seen","_none"):
        a,b = ("new"+suffix,"reverse"+suffix)
        bars.append(dict(label=LABEL[a],**{metric:[sum(int(r[metric]) for r in index[c].values())
                   for c in (a,b)] for metric in ("direct","bout","fresh")}))
    n = len(index["new"])
    offered = [r for r in index["new"].values() if int(r["offer"])]
    assert len(offered)==557 and n==1137
    assert bars[0]["direct"]==[154,49] and bars[-1]["direct"]==[44,55]
    lead = ("换了装置和两棵树的位置，能读旧记录时，第一段连续操作就让果子落下的经历从 44 条增至 246 条。"
            "把轮和柄的有效顺序反过来，这个优势就消失了。")
    payload = dict(n=n,lead=lead,bars=bars,cases=scenes(index))
    (OUT/"scenes.json").write_text(json.dumps(payload,ensure_ascii=False,indent=1),encoding="utf8")
    changes = []
    for a,b in (("new","new_none"),("new","new_own"),("new","new_seen"),
                ("new_seen","new_none"),("new_own","new_none"),("reverse","reverse_none")):
        ab = [(index[a][i],index[b][i]) for i in index[a]]
        for pop,rr in (("eligible",ab),("same_time",[(x,y) for x,y in ab if
                    int(x["tried"]) and x["first_touch"]==y["first_touch"]])):
            for k in ("direct","bout","ever","fresh"):
                count = Counter((int(x[k]),int(y[k])) for x,y in rr)
                changes.append(dict(left=a,right=b,population=pop,metric=k,n=len(rr),
                    only_left=count[1,0],only_right=count[0,1],both=count[1,1],neither=count[0,0]))
    csvout(OUT/"discordant.csv",changes)
    more = []
    for c in TESTS:
        for group in ("initial","replication","pooled"):
            rr = [r for r in index[c].values() if int(r["offer"]) and
                  (group=="pooled" or r["group"]==group)]
            for field in ("all","old_order","opposite","same","incomplete"):
                sub = [r for r in rr if (field=="all" or
                         (field=="incomplete" and not int(r["complete"])) or
                         (field in r and int(r[field])))]
                more.append(dict(group=group,condition=c,opening=field,n=len(sub),
                      act_first=sum(r["first_touch"]==r["first_offer"] for r in sub),
                      successful_four=sum(int(r["bout"]) and int(r["first_length"])==4 for r in sub),
                      **{k:sum(int(r[k]) for r in sub) for k in
                         ("tried","start_correct","direct","bout","ever","again","fresh",
                          "attempts1","wins1","attempts2","wins2")}))
    csvout(OUT/"subsequent.csv",more)


if __name__=="__main__":
    check_snapshot(OUT/"end.sha256")
    describe(read(OUT/"people.csv"))
