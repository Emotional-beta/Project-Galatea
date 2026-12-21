"""Read-only integrity audit of the trajectories and paired windows."""
from timing import *
from timefork import W,KEYS
from collections import defaultdict,Counter


def audit():
    check_snapshot(CODE)
    check_snapshot(LOCK)
    manifest = read(OUT/"archives.csv")
    assert len(manifest)==27 and sum(int(x["n"]) for x in read(OUT/"elders.csv"))==5091
    pairs = []
    totals = Counter()
    for r in manifest:
        name,c = r["file"],r["condition"]
        folder = target(c)
        for k in ("body","tool","raw","predict"):
            assert digest(folder/k/name)==r[k+"_hash"]
        assert r["code"]==digest(CODE)
        t = readnp(folder/"tool"/name)
        p = Days.load(folder/"body"/name)
        ef = COMMON/c/name
        assert t["observation_hash"]==r["sight_hash"]==digest(ef)
        assert t["body_hash"]==r["body_hash"] and p.tick==13104 and t["tick"]==END and p.alive.all()
        eq(p.y.at,7958400)
        restore(p,t,readnp(ef),c)
        LagTape(p,t,END,END)
        if c!="linked":
            continue
        assert digest(OUT/"paired"/name)==r["paired"]
        x = readnp(OUT/"paired"/name)
        z = readnp(folder/"raw"/name)
        i,j = x["id"],x["tick"]-BEGIN
        assert len(j)==int(r["cases"])
        assert (j%24<=12).all()
        assert len(set(zip(i,j)))==len(j)
        for k in KEYS:
            eq(z[k][i[:,None],j[:,None]+np.arange(W)],x["early_"+k])
        eq(x["early_draw"],x["late_draw"])
        assert not x["late_eat"][:,:2].any()
        eq(x["early_trace"][:,:2,6],x["late_trace"][:,:2,6])
        # The only permitted divergence starts within the first two ticks. If equal through tick 2,
        # both timelines must stay identical. A bite from the other tree still counts as eating.
        identical = np.ones(len(i),bool)
        for k in ("op","eat","drop","trace"):
            raw = x["early_"+k][:,:2]==x["late_"+k][:,:2]
            identical &= raw.reshape(len(i),-1).all(1)
        for k in KEYS:
            eq(x["early_"+k][identical],x["late_"+k][identical])
        totals["pairs"] += len(i)
        totals["identical"] += identical.sum()
        for label in ("early","late"):
            trace = x[label+"_trace"]
            meals = (trace[:,:,5,None]==[11,12]).astype(int)
            stock = trace[:,:,8:10].astype(int)
            assert ((stock+np.cumsum(meals,1))==x["stock"][:,None,:]).all()
            eq(trace[:,:2,12],x["due"])
        for key in ("unfinished","loaded","open_memory"):
            totals[key] += int(r[key])
    print(totals,flush=True)
    data = read(OUT/"events.csv")
    assert len(data)==totals["pairs"]
    by = defaultdict(list)
    for x in data:
        label = "above" if x["level"]=="above" else "low"
        by[x["source"],label,x["pending"]].append(x)
    for (ev,level,pen),subset in sorted(by.items()):
        counts=Counter(x["favored"] for x in subset)
        pairs.append(dict(source=ev,level=level,pending=pen,events=len(subset),
            people=len({(x["seed"],x["arm"],x["id"]) for x in subset}),preferred=counts["1"],
            **{k:sum(int(x[k]) for x in subset) for k in ("earlier","later","earlier_meal",
                "later_meal","earlier_gain","early_lost","late_lost","early_hungry","late_hungry")},
            early_basket=sum(int(x["early_tray"])<=2 for x in subset),
            late_tree=sum(int(x["late_meal"])<=2 for x in subset)))
    csvout(OUT/"counts.csv",pairs)
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"timing_audit.py",*OUT.glob("*.csv")])


if __name__=="__main__":
    audit()
