"""Inspect sealed outcomes without stepping either body."""
from feel import *
from sensation import bodily_cost
from collections import Counter


def episode(z,i,j):
    op = z["op"][i]
    a,b = j,j+1
    while a>0 and op[a-1]>=0:
        a -= 1
    while b<len(op) and op[b]>=0:
        b += 1
    return "".join(map(str,op[a:b])),int(z["drop"][i,b-1])


def audit():
    check_snapshot(CODE)
    check_snapshot(LOCK)
    records = read(OUT/"archives.csv")
    assert len(records)==36
    scenes,checks = [],[]
    days = []
    for seed,arm in JOBS:
        name = token(seed,arm)
        entry = [x for x in read(OUT/"people.csv") if int(x["seed"])==seed and x["arm"]==arm and x["condition"]=="linked"]
        eq([int(x["id"]) for x in entry],np.arange(128))
        for c in CONDS:
            f = target(c)
            rec, = [r for r in records if r["file"]==name and r["condition"]==c]
            assert rec["code"]==digest(CODE)
            for k in ("body","tool","raw","predict"):
                assert digest(f/k/name)==rec[k+"_hash"]
            p = Days.load(f/"body"/name)
            t = readnp(f/"tool"/name)
            assert t["body_hash"]==rec["body_hash"] and t["observation_hash"]==rec["sight_hash"]
            ef = COMMON/rec["source"]/name
            assert digest(ef)==rec["sight_hash"]
            m = restore(p,t,readnp(ef),c)
            assert t["tick"]==END and p.tick==7056 and p.alive.all()
            eq(p.y.at,4329600)
            ends = np.column_stack((m.own["tick"],m.opened["tick"]))
            sizes = np.column_stack((m.own["size"],m.opened["size"]))
            a = ends-sizes+1
            eq(t["sensory_start"],np.where((a>=BEGIN)&(sizes>0),a,-1))
            ii,jj = np.nonzero(t["sensory_start"]>=0)
            assert np.isfinite(t["sensory"][ii,jj,0]).all()
            if c not in ("linked","baseline"):
                continue
            z = readnp(f/"raw"/name)
            pred = readnp(f/"predict"/name)["rows"]
            tt = pred["source"].max(1)+1-pred["size"]+pred["depth"]+H
            assert (tt<=pred["tick"]).all()
            for r in pred[::31]:
                for end in r["source"][:r["nsrc"]]:
                    b = int(end)+1-BEGIN
                    eq(z["op"][r["id"],b-int(r["size"]):b],r["acts"][:r["size"]])
            if c=="linked":
                main,fore = z,pred
            for i,x in enumerate(entry):
                paired = np.isfinite(z["cost"][i,:,0])
                cost = z["cost"][i,paired]
                checks.append(dict(seed=seed,arm=arm,id=i,condition=c,group=x["group"],fixed=x["fixed"],
                    count=int(paired.sum()),both_zero=int((cost==0).all(1).sum()),
                    same=int((abs(cost[:,0]-cost[:,1])<1e-12).sum()),
                    raw_low=float(z["trace"][i,:,6].min()),
                    full=int(z["full"][i].sum()),low_ticks=int((z["trace"][i,:,6]<34).sum())))
                if c!="baseline":
                    continue
                diff = np.flatnonzero(z["op"][i]!=main["op"][i])
                if not len(diff):
                    continue
                j = int(diff[0])
                sample = fore[(fore["id"]==i)&(fore["tick"]==BEGIN+j)&fore["best"]&fore["paired"]]
                for tag,u in (("new",main),("old",z)):
                    ops,drop = episode(u,i,j)
                    op = u["op"][i,j]
                    opts = sample[sample["action"]==op]
                    assert len(opts)
                    curve = opts["curve"].mean(0)
                    actual = u["trace"][i,j:j+H,6:8].astype(float)
                    actual[:,1] /= 100
                    stamp = (480+10*(j%DAY))%1440
                    scenes.append(dict(seed=seed,arm=arm,id=i,group=x["group"],fixed=x["fixed"],
                        pattern=x["pattern"],tick=BEGIN+j,day=684+j//DAY,clock=f"{stamp//60:02}:{stamp%60:02}",
                        read=tag,chosen=op,ops=ops,fruit=drop,candidates="/".join(
                            "".join(map(str,r["acts"][:r["size"]])) for r in opts),
                        prob_turn=u["prob"][i,j,0],draw=z["draw"][i,j],cost=u["cost"][i,j,op],
                        experienced=float(bodily_cost(actual,4032+j)) if len(actual)==H else "",
                        expected_energy=" ".join(f"{e:.1f}" for e in curve[:,0]),
                        energy=" ".join(f"{e:.1f}" for e in actual[:,0]),
                        expected_pressure=" ".join(f"{v:.3f}" for v in curve[:,1]),
                        pressure=" ".join(f"{v:.3f}" for v in actual[:,1])))
    csvout(OUT/"exposure.csv",checks)
    if scenes:
        csvout(OUT/"scenes.csv",scenes)
    assert len(scenes)==2*sum(int(x["first_diff"])>=0 for x in read(OUT/"people.csv"))
    print("first changes",len(scenes)//2)
    for c in ("linked","baseline"):
        print(c,[sum(x[k] for x in checks if x["condition"]==c) for k in ("count","both_zero","same","low_ticks")])
    assert sum(int(r["n"]) for r in read(OUT/"elders.csv"))==5091
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"feel_audit.py",*OUT.glob("*.csv"),*OUT.glob("bouts/*.csv")])


if __name__=="__main__":
    audit()
