"""Cross-check supplementary comparisons, the reader, and first meals after divergence."""
import json
from reach_base import *
from reach_view import render
from reach_score import rows_for
from sensation import bodily_cost,H


def meals_after(x,i,j):
    trace = x["trace"][i]
    idx = np.flatnonzero(np.isin(trace[j:,5],[11,12]))
    k = j+int(idx[0]) if len(idx) else None
    data = trace[j:j+DAY,6:8].astype(float)
    data[:,1] /= 100
    starts = (int(x["begin"])+j-94320+np.arange(0,DAY,H))[:,None]
    cost = bodily_cost(data.reshape(1,-1,H,2),starts).sum()/DAY
    return dict(when=int(x["begin"])+k if k is not None else -1,
                kind=int(trace[k,5]-11) if k is not None else -1,
                dose=int(trace[k+2,12]) if k is not None and k+2<SPAN else -1,
                source=("table" if x["table_eat"][i,k] else "basket" if x["eat"][i,k] else "tree")
                       if k is not None else "none",
                low=int((data[:,0]<34).sum())*10,cost=float(cost))


def details(job):
    seed,arm,b = job
    rows = [r for r in read(OUT/"people.csv") if (int(r["seed"]),r["arm"],int(r["block"]))==job]
    ids = np.array([int(r["id"]) for r in rows])
    answers = readnp(period(b)/"first_bites"/token(seed,arm))
    eq(answers["ids"],ids)
    eq(answers["begin"],BEGIN+b*SPAN)
    assert ((answers["first"]>=0)&(answers["first"]<CYCLE)).all()
    eq(answers["shut"]==-2,answers["first"]==0)
    logs = []
    live = None
    for c in ("loose","neutral"):
        times = np.array([int(x["first_"+c]) for x in rows])
        if not (times>=0).any():
            continue
        if live is None:
            live = rows_for(seed,arm,b,"linked",ids)
        other = rows_for(seed,arm,b,c,ids)
        for i in np.flatnonzero(times>=0):
            r = rows[i]
            j = int(times[i]-int(r["begin"]))
            assert 0<=j<OPEN and j%CYCLE==int(answers["first"][i,j//CYCLE])>0
            a,d = meals_after(live,i,j),meals_after(other,i,j)
            assert min(a["when"],d["when"])==times[i]
            assert (a["source"]=="table" and a["when"]==times[i]) != (
                    d["source"]=="table" and d["when"]==times[i])
            mins = (d["when"]-a["when"])*10
            entry = dict(group=r["group"],seed=seed,arm=arm,id=r["id"],block=b,comparison=c,
                    first=int(times[i]),minutes_earlier=mins,
                    timing="early" if mins>0 else "late" if mins<0 else "same",
                    less_low=d["low"]-a["low"],less_cost=d["cost"]-a["cost"],
                    visit=float(r[c+"_all_cost"])-float(r["live_all_cost"]))
            for label,obj in (("live",a),("control",d)):
                entry.update({label+"_"+k:v for k,v in obj.items()})
            logs.append(entry)
    return logs


def summarize(rows):
    data = []
    for group in ("initial","replication","pooled"):
        for c in ("loose","neutral"):
            for timing in ("early","same","late","all"):
                use = [r for r in rows if r["comparison"]==c and
                       (r["timing"]==timing or timing=="all") and (group=="pooled" or r["group"]==group)]
                counts = {}
                for k in ("less_low","less_cost","visit"):
                    a = np.array([r[k] for r in use])
                    counts.update({k+"_better":int((a>0).sum()),k+"_equal":int((a==0).sum()),
                                   k+"_worse":int((a<0).sum())})
                data.append(dict(group=group,comparison=c,timing=timing,n=len(use),**counts))
    return data


def seal():
    for key in ("design","implementation","observations","scores","end"):
        check_snapshot(OUT/(key+".sha256"))
    jobs = [(*job,b) for job in JOBS for b in range(BLOCKS)]
    rows = [r for part in run_jobs(details,jobs,4) for r in part]
    meals = summarize(rows)
    csvout(OUT/"meals.csv",meals)
    csvout(OUT/"forks.csv",rows)
    for totals in read(OUT/"paths.csv"):
        cohort = totals["group"]
        source, = [v for v in read(OUT/"opportunities.csv") if v["group"]==cohort and v["subset"]=="all"]
        for c in ("loose","neutral"):
            n, = [r["n"] for r in meals if r["comparison"]==c and r["group"]==cohort and r["timing"]=="all"]
            assert n==int(source[c+"_diverged"])==int(totals[c+"_against"])+int(totals[c+"_for"])
    data = json.loads((OUT/"examples.json").read_text(encoding="utf8"))
    assert (OUT/"004-F.html").read_text(encoding="utf8")==render(data)
    assert len(data["cases"])>=2 and all(x["steps"] for x in data["cases"])
    for case in data["cases"]:
        if case["comparison"]=="days":
            frames = case["steps"]
            eq([s["tick"] for s in frames],np.arange(132944,132948))
            eq([s["otherTick"] for s in frames],np.arange(133672,133676))
            eq([frames[-1][side]["dose"] for side in ("left","right")],[28,0])
        elif case["comparison"]=="flip":
            assert any(case["first"]==int(r["tick"]) for r in read(OUT/"retrace.csv"))
        else:
            assert any(case["first"]==r["first"] and case["comparison"]==r["comparison"] for r in rows)
    files = [OUT/"end.sha256",SCORED,ROOT/"visit_examples.py",
             *(ROOT/("reach_"+s+".py") for s in ("paths","retrace","view","examples","seal")),
             *(OUT/k for k in ("path_details.csv","paths.csv","retrace.csv","examples.json","004-F.html",
                                "meals.csv","forks.csv")),
             *(period(b)/"first_bites"/token(s,a) for s,a,b in jobs)]
    snapshot(OUT/"supplement.sha256",files)
    check_snapshot(OUT/"supplement.sha256")
    print("Sealed",len(rows),"paired first meals",len(data["cases"]),"examples")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    seal()
