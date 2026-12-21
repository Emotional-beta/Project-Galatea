"""Read saved predictions, timing and individual examples, never advance the world."""
from lag import *
from collections import defaultdict,Counter


def event(z,i,j):
    x = z["op"][i]
    lo,hi = j,j+1
    while lo>0 and x[lo-1]>=0:
        lo -= 1
    while hi<len(x) and x[hi]>=0:
        hi += 1
    return "".join(map(str,x[lo:hi])),int(z["drop"][i,hi-1])


def audit():
    check_snapshot(CODE)
    check_snapshot(LOCK)
    manifest = read(OUT/"archives.csv")
    assert len(manifest)==45
    scenes,notes = [],[]
    for s,a in JOBS:
        name = token(s,a)
        old = [r for r in read(B/"people.csv") if int(r["seed"])==s and r["arm"]==a and r["condition"]=="linked"]
        eq([int(x["id"]) for x in old],np.arange(Y["n"]))
        for c in CONDS:
            f = target(c)
            rec, = [x for x in manifest if x["file"]==name and x["condition"]==c]
            assert rec["code"]==digest(CODE)
            for k in ("body","tool","raw","predict"):
                assert digest(f/k/name)==rec[k+"_hash"]
            t = readnp(f/"tool"/name)
            ef = COMMON/rec["source"]/name
            assert digest(ef)==rec["sight_hash"]==t["observation_hash"]
            p = Days.load(f/"body"/name)
            assert t["body_hash"]==rec["body_hash"] and t["tick"]==END and p.tick==10080
            eq(p.y.at,6144000)
            assert p.alive.all()
            m = restore(p,t,readnp(ef),c)
            assert np.isfinite(t["sensory"][t["sensory_start"]>=0,0]).all()
            if c not in ("linked","previous","blind"):
                continue
            z = readnp(f/"raw"/name)
            r = readnp(f/"predict"/name)["rows"]
            best = r[r["paired"]&r["best"]]
            pairs = defaultdict(lambda:[[],[]])
            for x in best:
                pairs[int(x["id"]),int(x["tick"])-BEGIN][x["action"]].append(x)
            assert len(pairs)==int(np.isfinite(z["cost"][:,:,0]).sum())
            if c=="linked":
                main = z
                mainpairs = pairs
            if c=="previous":
                diff = main["op"]!=z["op"]
                first = { (i,int(np.argmax(row))) for i,row in enumerate(diff) if row.any()}
            for (i,j),opts in pairs.items():
                assert all(opts)
                vals = np.array([np.mean([x["cost"] for x in option]) for option in opts])
                prior = np.array([np.mean([x["oldcost"] for x in option]) for option in opts])
                if np.max(abs(z["cost"][i,j]-(prior if c=="previous" else vals)))>1e-9:
                    raise ValueError("decision cost mismatch")
                if c=="previous" and (i,j) not in first:
                    continue
                new,raw = [np.stack([np.mean([x[k][:2,0].astype(float) for x in group],axis=0)
                                    for group in opts]) for k in ("curve","oldcurve")]
                gap = abs(new[0]-new[1]).max()
                assert gap<=1e-5
                x = opts[0][0]
                meta = dict(seed=s,arm=a,id=i,group=old[i]["group"],fixed=old[i]["fixed"],
                        pattern=old[i]["pattern"],tick=BEGIN+j,day=705+j//DAY)
                if c!="previous":
                    notes.append(dict(**meta,condition=c,prior_gap=abs(raw[0]-raw[1]).max(),
                        new_gap=gap,delta=x["delta"],incoming=x["incoming"].sum(),
                        changed_rank=int(np.sign(vals[0]-vals[1])!=np.sign(prior[0]-prior[1])),
                        tied=int(abs(vals[0]-vals[1])<1e-12)))
                    continue
                np.testing.assert_allclose(main["cost"][i,j],vals)
                clock=(480+(j%DAY)*10)%1440
                for action in (0,1):
                    u = main if main["op"][i,j]==action else z
                    ops,drop = event(u,i,j)
                    reading = "new" if u is main else "previous"
                    if j+2<=len(z["op"][i]):
                        eq(main["trace"][i,j:j+2,6],z["trace"][i,j:j+2,6])
                    scenes.append(dict(**meta,clock=f"{clock//60:02}:{clock%60:02}",reading=reading,
                        op=action,segment=ops,fruit=drop,energy=x["energy"],draw=z["draw"][i,j],
                        turn=u["prob"][i,j,0],incoming0=x["incoming"][0],incoming1=x["incoming"][1],
                        expected_cost=vals[action],old_cost=prior[action],
                        expected0=new[action,0],expected1=new[action,1],
                        old0=raw[action,0],old1=raw[action,1],
                        actual0=u["trace"][i,j,6],actual1=u["trace"][i,j+1,6] if j+1<u["op"].shape[1] else "",
                        experience=" ".join(str(v) for v in u["trace"][i,j:j+H,6]),
                        paths="/".join("".join(map(str,k["acts"][:k["size"]])) for k in opts[action])))
    if scenes:
        csvout(OUT/"scenes.csv",scenes)
    csvout(OUT/"paired.csv",notes)
    assert len(scenes)==2*len(read(OUT/"changes.csv"))
    print("different",len(scenes)//2)
    for c in ("linked","blind"):
        part = [r for r in notes if r["condition"]==c]
        print(c,len(part),sum(r["prior_gap"]>1e-5 for r in part),max(r["new_gap"] for r in part),
              sum(r["tied"] for r in part),Counter(r["delta"] for r in part).most_common(4))
    assert sum(int(x["n"]) for x in read(OUT/"elders.csv"))==5091
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"lag_audit.py",*OUT.glob("*.csv"),*OUT.glob("bouts/*.csv")])


if __name__=="__main__":
    audit()
