"""004-B. Matched natural histories, one bootstrap unit per original elder pair."""
from sequence_b import B,LOCK,IMPL,CONDITIONS,check_snapshot,csvout,read,np
from collections import Counter

def key(r):
    return r["seed"],r["id"],r["arm"]


def pair(rows):
    sets = {c:{key(x):x for x in rows if x["condition"]==c}
            for c in (*CONDITIONS,"masked")}
    assert len(rows)==4608 and all(len(d)==1152 for d in sets.values())
    return [{c:d[k] for c,d in sets.items()} for k in sorted(sets["linked"])]


def compare(a,b,metric,gen):
    clusters = sorted(set(r["cluster"] for r in a))
    n = len(clusters)
    cnt = np.zeros(n)
    delta = np.zeros(n)
    up,down = 0,0
    assert len(a)==len(b)
    for x,y in zip(a,b):
        assert key(x)==key(y) and x["cluster"]==y["cluster"]
        i = clusters.index(x["cluster"])
        v = int(x[metric])-int(y[metric])
        cnt[i] += 1
        delta[i] += v
        up += v>0
        down += v<0
    if len(a):
        ids = gen.integers(n,size=(5000,n))
        lo,hi = np.quantile(delta[ids].sum(1)/cnt[ids].sum(1),[.025,.975])
        return dict(n=len(a),clusters=n,up=up,down=down,diff=(up-down)/len(a),lo=lo,hi=hi)
    return dict(n=0,clusters=0,up=0,down=0,diff="",lo="",hi="")


def main():
    check_snapshot(LOCK)
    check_snapshot(IMPL)
    rows = pair(read(B/"people.csv"))
    gen = np.random.default_rng(404031)
    summary,contrasts,gates = [],[],[]
    for group in ("initial","replication"):
        group_rows = [p for p in rows if p["linked"]["group"]==group]
        ok = True
        correction = True
        for label,test in (("all",lambda x:True),("opportunity",lambda x:int(x["opportunity"])),
                ("old",lambda x:int(x["old_drop"])),("no_old",lambda x:not int(x["old_drop"])),
                ("seen",lambda x:int(x["saw_linked"])),("copied_then_short",lambda x:int(x["eligible"]))):
            ab = [p for p in group_rows if test(p["linked"])]
            core = label=="copied_then_short"
            conditions = ("linked","masked") if core else CONDITIONS
            for c in conditions:
                subset = [p[c] for p in ab]
                f = "linked" if c=="masked" else c
                get = lambda k:sum(int(r[k]) for r in subset)
                count = lambda k:sum(int(r[k])>=0 for r in subset)
                summary.append(dict(group=group,subset=label,condition=c,n=len(subset),
                    clusters=len(set(r["cluster"] for r in subset)),
                    seen=sum(int(x["saw_"+f])>0 for x in subset),
                    left=get("left_"+f),stored=get("stored_"+f),short_memory=get("short_"+f),
                    **{k:get(k) for k in ("near","offer","tried","start_extra","match","direct",
                            "ever","ate","eligible","returned","next_match","next_direct")},
                    copied=count("copy_tick"),omitted=count("omit_tick"),
                    known_before=sum(bool(int(x["own_before"]) or int(x["prior_direct"]))
                        for x in subset if int(x["eligible"]))))
            a = [p["linked"] for p in ab]
            if core:
                returned = [x for x in a if int(x["returned"])]
                number,families = len(returned),len(set(x["cluster"] for x in returned))
                correction &= number>=12 and families>=8
            for c in conditions[1:]:
                for outcome in (("next_direct","next_match") if core else ("match","start_extra","direct")):
                    item = compare(a,[p[c] for p in ab],outcome,gen)
                    contrasts.append(dict(group=group,subset=label,control=c,outcome=outcome,**item))
                    if outcome=="match" and label in ("all","opportunity"):
                        ok &= item["n"]>0 and item["lo" if label=="all" else "diff"]>0
                    if core:
                        correction &= item["n"]>0 and (item["lo"]>0 if outcome=="next_direct"
                                                         else item["hi"]<0)
        gates.append(dict(group=group,transfer=int(ok),returned=number,families=families,
                          correction=int(correction)))
    csvout(B/"summary.csv",summary)
    csvout(B/"contrasts.csv",contrasts)
    csvout(B/"gates.csv",gates)
    print(gates)


if __name__=="__main__":
    main()
