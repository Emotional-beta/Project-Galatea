"""Classify recorded landings after scoring. The actual motor code is researcher-only."""
from canopy_base import (np,eq,OUT,ROOT,BEGIN,CYCLE,SPAN,JOBS,token,folder,readnp,save,
                         read,roster,csvout,check_snapshot,snapshot)
from canopy_score import choice_file,utility,bootstrap
from canopy_extra import EXTRA
from visit_stats import denominator

DONE = OUT/"arrivals.sha256"


def classify(source,site,act):
    distance = np.abs(source//5-site//5)+np.abs(source%5-site%5)
    directed = np.isin(act,[14,15])
    assert (np.isin(site,[5,19]) & (source>=0) & (distance>0)).all()
    assert (directed|(distance==1)).all()
    return distance,directed


def collect(job,c):
    name = token(*job)
    data = readnp(choice_file(c,job))
    use = (data["block"]>=2)&(data["landing"]>=0)
    d = {k:v[use] for k,v in data.items()}
    source,act,rich = [np.full(len(d["tick"]),-1,int) for _ in range(3)]
    for b in (2,3):
        m = d["block"]==b
        i,p = d["id"][m],d["partner"][m]
        # Position at the beginning of step j was reached by the action on j-1.
        j = d["landed_at"][m]-BEGIN-b*SPAN
        t = d["tick"][m]-BEGIN-b*SPAN
        assert (j%CYCLE>0).all() and (j<=t).all()
        eq(j//CYCLE,t//CYCLE)
        root = folder(c,b)
        with np.load(root/"light"/name) as z,np.load(root/"raw"/name) as r:
            eq(z["partner"][i,j-1],p)
            eq(z["partner"][i,j],p)
            eq(z["actor"][i,j],d["landing"][m])
            eq(z["mark"][i,j],d["texture"][m])
            source[m] = z["actor"][i,j-1]
            eq(source[m],r["pos"][p,j-1])
            step = r["trace"][p,j-1]
            eq(step[:,0],d["landing"][m])
            act[m] = step[:,5]
            kind = z["truth"][p,j-1]^(d["landing"][m]==19)
            rich[m] = kind==z["fertile"][p]
            seek = np.isin(act[m],[14,15])
            eq(act[m][seek],14+kind[seek])
            if c=="linked":
                eq(rich[m].astype(bool),((d["truth"][m]^d["fertile"][m])==(d["landing"][m]==19))
                    ^d["opposite"][m])
    distance,directed = classify(source,d["landing"],act)
    taken = utility(d["opts"],d["truth"],d["fertile"])
    return dict(id=d["id"],tick=d["tick"],partner=d["partner"],landed_at=d["landed_at"],
                landing=d["landing"],source=source,distance=distance,directed=directed,
                actor_action=act,partner_rich=rich,probe=d["probe"],prob=d["prob"],truth=d["truth"],
                changed=d["opts"][:,0]!=d["opts"][:,1],gain=taken[:,0]-taken[:,1],
                brier_gain=(d["blind"]-d["truth"])**2-(d["prob"]-d["truth"])**2)


def score(d,rows,c):
    ids = np.array([r["id"] for r in rows])
    def total(x):
        return np.bincount(d["id"],weights=x,minlength=128)[ids]
    def hit(p):
        return np.where(p==.5,.5,((p>.5)==d["truth"]).astype(float))
    for subset,keep in (("all",d["distance"]>0),("long",d["distance"]>1),("one",d["distance"]==1),
                        ("seek",d["directed"]),("other",~d["directed"])):
        n = total(keep)
        measures = dict(probe=hit(d["probe"]),network=hit(d["prob"]),
                        action=d["gain"],brier=d["brier_gain"])
        values = {k:total(v*keep)/np.maximum(1,n) for k,v in measures.items()}
        counts = dict(seek=total(keep&d["directed"]),rich=total(keep*d["partner_rich"]),
                      changed=total(keep&d["changed"]),better=total(keep&(d["gain"]>0)),
                      worse=total(keep&(d["gain"]<0)))
        for j,r in enumerate(rows):
            if n[j]:
                yield dict(r,condition=c,subset=subset,count=int(n[j]),
                           **{k:int(v[j]) for k,v in counts.items()},
                           **{k:v[j] for k,v in values.items()})


def summarize(rows):
    keys = ("probe","network","action","brier")
    for g in ("initial","replication","pooled"):
        for c in ("linked","separate"):
            for s in ("all","long","one","seek","other"):
                part = [r for r in rows if r["condition"]==c and r["subset"]==s
                        and (g=="pooled" or g==r["group"])]
                if not part:
                    continue
                cols = np.array([[r[k] for k in keys] for r in part])
                counts = {k:sum(r[k] for r in part) for k in ("count","seek","rich","changed","better","worse")}
                for k,(m,lo,hi) in zip(keys,bootstrap(part,cols,404521)):
                    yield dict(group=g,condition=c,subset=s,**denominator(part),**counts,
                               metric=k,mean=m,lo=lo,hi=hi)


def main():
    check_snapshot(EXTRA)
    if DONE.exists():
        check_snapshot(DONE)
        return
    people = roster()
    rows,files = [],[]
    for job in JOBS:
        ids = [r for r in people if (r["seed"],r["arm"])==job and r["dark"]]
        for c in ("linked","separate"):
            d = collect(job,c)
            path = OUT/"arrivals"/c/token(*job)
            save(path,**d)
            rows.extend(score(d,ids,c))
            files.append(path)
    stats = list(summarize(rows))
    for g in ("initial","replication","pooled"):
        a = {r["subset"]:r for r in stats if r["condition"]=="linked" and r["group"]==g and r["metric"]=="probe"}
        for k in ("count","seek","rich","changed","better","worse"):
            assert a["all"][k]==a["long"][k]+a["one"][k]==a["seek"][k]+a["other"][k]
        ref, = [r for r in read(OUT/"cues.csv") if r["group"]==g and r["subset"]=="arrival"
                and r["metric"]=="decoder"]
        assert int(ref["count"])==a["all"]["count"] and abs(float(ref["mean"])-a["all"]["mean"])<1e-12
    csvout(OUT/"arrivals.csv",stats)
    snapshot(DONE,[EXTRA,ROOT/"canopy_arrivals.py",OUT/"arrivals.csv",*files])
    check_snapshot(DONE)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
