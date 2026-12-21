"""Describe existing predictions after the main results. No motor state or new trials."""
from canopy_base import (np,BEGIN,SPAN,CYCLE,JOBS,OUT,ROOT,token,folder,previous,readnp,
                         read,csvout,eq,roster,check_snapshot,snapshot)
from canopy_score import BRANCHES,choice_file,bootstrap,utility
from canopy_order import DONE
from canopy_extra import EXTRA
from visit_stats import denominator

CHECKED = OUT/"readings.sha256"
GROUPS = ("initial","replication","pooled")


def old_sight(a,i,j):
    """a begins exactly one cycle before this block. Only awake clear colors count."""
    row = i[:,None]
    first = j-j%CYCLE
    cols = first[:,None]+np.arange(CYCLE)
    clear = a["awake"][row,cols]&~a["dim"][row,cols]
    last = np.where(clear,np.arange(CYCLE),-1).max(1)
    old = np.full(len(i),-1,int)
    m = last>=0
    old[m] = a["truth"][i[m],first[m]+last[m]]
    current = cols+CYCLE
    in_time = current<=j[:,None]+CYCLE
    assert not (in_time & a["awake"][row,current] & ~a["dim"][row,current]).any()
    nobody = ~(in_time & (a["actor"][row,current]>=0)).any(1)
    return old,nobody


def batch(c,job):
    name = token(*job)
    data = readnp(choice_file(c,job))
    d = {k:a[data["block"]>=2] for k,a in data.items()}
    old = np.full(len(d["id"]),-2,int)
    alone = np.zeros(len(old),bool)
    for b in (2,3):
        m = d["block"]==b
        i = d["id"][m]
        j = d["tick"][m]-BEGIN-b*SPAN
        with np.load(previous(c,b)/"light"/name) as prev, np.load(folder(c,b)/"light"/name) as now:
            assert prev["begin"]+SPAN==now["begin"]==BEGIN+b*SPAN
            z = {k:np.column_stack((prev[k][:,-CYCLE:],now[k])) for k in ("dim","awake","truth","actor")}
            eq(z["truth"][i,j+CYCLE],d["truth"][m])
            eq(z["actor"][i,j+CYCLE],d["actor"][m])
            old[m],alone[m] = old_sight(z,i,j)
    assert np.isin(old,(-1,0,1)).all() and (d["landing"][alone]<0).all()
    if c=="screen":
        assert alone.all()
    p,y = d["prob"],d["truth"]
    conf = np.maximum(p,1-p)
    correct = np.where(p==.5,.5,((p>.5)==y).astype(float))
    previous_seen = old>=0
    repeats = old==y
    def total(x):
        return np.bincount(d["id"],weights=x,minlength=128)
    bins = np.searchsorted([.6,.7,.8,.9],conf,side="right")
    masks = dict(all=np.ones(len(p),bool),arrival=d["landing"]>=0,nobody=alone,
                 prior=previous_seen,prior_alone=previous_seen&alone,
                 repeat=previous_seen&repeats,swap=previous_seen&~repeats,
                 unseen=~previous_seen)
    masks.update({f"band{5+k}":bins==k for k in range(5)})
    rows = [r for r in roster() if (r["seed"],r["arm"])==job and r["dark"]]
    for subset,mask in masks.items():
        counts = total(mask)
        values = dict(confidence=conf,correct=correct,gap=conf-correct,error=(p-y)**2)
        if subset in ("prior","prior_alone","repeat","swap"):
            placed = np.where(old==1,p,1-p)
            values.update(previous=placed,repeat_rate=repeats,excess=placed-repeats)
        means = {k:total(mask*x)/np.maximum(1,counts) for k,x in values.items()}
        for r in rows:
            i = r["id"]
            if counts[i]:
                yield dict(r,condition=c,subset=subset,count=int(counts[i]),
                           **{k:v[i] for k,v in means.items()})


def summaries(rows):
    for group in GROUPS:
        pool = [r for r in rows if group=="pooled" or group==r["group"]]
        for c,subset in sorted({(r["condition"],r["subset"]) for r in pool}):
            part = [r for r in pool if r["condition"]==c and r["subset"]==subset]
            keys = ("confidence","correct","gap","error")
            if "previous" in part[0]:
                keys += ("previous","repeat_rate","excess")
            counts = sum(r["count"] for r in part)
            cols = np.array([[r[k] for k in keys] for r in part])
            for key,(mean,lo,hi) in zip(keys,bootstrap(part,cols,404519)):
                yield dict(group=group,condition=c,subset=subset,**denominator(part),
                           count=counts,metric=key,mean=mean,lo=lo,hi=hi)


def switches(a,b,mask):
    """Separate a switch between destinations from starting or cancelling a walk."""
    go = np.isin(a,[0,1])
    alt = np.isin(b,[0,1])
    diff = mask&(a!=b)
    rev = diff&go&alt
    yes = diff&go&~alt
    no = diff&alt&~go
    rest = diff&~go&~alt
    assert diff.sum()==rev.sum()+yes.sum()+no.sum()+rest.sum()
    return dict(changed=int(diff.sum()),reversed=int(rev.sum()),only_original_go=int(yes.sum()),
                only_other_go=int(no.sum()),other=int(rest.sum()))


def checks():
    order = read(OUT/"order.csv")
    journeys,steps = [],[]
    for group in GROUPS:
        choices,rows = [],[]
        for job in JOBS:
            if group!="pooled" and (job[0]==46501)!=(group=="initial"):
                continue
            d = readnp(OUT/"journeys"/token(*job))
            v = readnp(OUT/"order"/token(*job))
            eq(v["tick"],d["tick"])
            eq(v["id"],d["id"])
            eq(v["choice"][:,0],d["opts"][:,0])
            rows.append(d)
            choices.append(v)
        v = {k:np.concatenate([z[k] for z in choices]) for k in choices[0]}
        d = {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
        all_rows = np.ones(len(v["tick"]),bool)
        for mode,col in (("reverse",1),("past",2)):
            for subset,mask in (("all",all_rows),("reordered",v["history_changed"]),("visible",v["visible"])):
                counts = switches(v["choice"][:,0],v["choice"][:,col],mask)
                x, = [r for r in order if r["group"]==group and r["intervention"]==mode
                      and r["subset"]==subset and r["metric"]=="action"]
                assert counts["changed"]==int(x["changed"]) and mask.sum()==int(x["opportunities"])
                steps.append(dict(group=group,intervention=mode,subset=subset,n=int(mask.sum()),**counts))
        for label,col in (("blind",1),("now",2),("flat",3)):
            counts = switches(d["opts"][:,0],d["opts"][:,col],all_rows)
            steps.append(dict(group=group,intervention=label,subset="all",n=len(all_rows),**counts))
        score = utility(d["opts"],d["truth"],d["fertile"])[:,0]
        for choice,mask in (("rich",score==1),("poor",score==-1),("stay",score==0)):
            here = d["ate_here"]
            dose = d["replenishment"]
            assert (dose[mask&here]==(28 if choice=="rich" else 4)).all()
            if choice=="stay":
                assert not (mask&here).any()
            journeys.append(dict(group=group,choice=choice,n=int(mask.sum()),
                ate_here=int((mask&here).sum()),immediate=int((mask&d["immediate"]).sum()),
                next28=int((mask&(dose==28)).sum()),next4=int((mask&(dose==4)).sum()),
                unknown=int((mask&(dose==0)).sum()),basket=int((mask&d["basket"]).sum()),
                within_round=int((mask&d["original"]).sum()),
                next28_same_round_other_site=int((mask&d["original"]&~d["basket"]&~here&(dose==28)
                                                  &d["departed"]).sum()),
                median_minutes=float(np.median(d["minutes"][mask&(dose>0)]))))
    return steps,journeys


def main():
    for f in (EXTRA,DONE):
        check_snapshot(f)
    if CHECKED.exists():
        check_snapshot(CHECKED)
        return
    rows = [r for c in BRANCHES for job in JOBS for r in batch(c,job)]
    stats = list(summaries(rows))
    steps,journeys = checks()
    for c in BRANCHES:
        x = {r["subset"]:r["count"] for r in stats if r["metric"]=="error" and
             r["group"]=="pooled" and r["condition"]==c}
        assert x["all"]==sum(x.get("band"+str(k),0) for k in range(5,10))
        assert x["prior"]==x["repeat"]+x["swap"]
        assert x["all"]==x["prior"]+x.get("unseen",0)
    effects = read(OUT/"effects.csv")
    for r in stats:
        if r["condition"]!="linked" or r["metric"]!="error" or r["subset"] not in ("all","arrival"):
            continue
        target = "network" if r["subset"]=="all" else "landing_network"
        e, = [q for q in effects if q["group"]==r["group"] and q["stage"]=="late" and
              q["comparison"]=="chance" and q["metric"]==target]
        assert abs(float(e["live"])-r["mean"])<1e-12
    files = [EXTRA,DONE,ROOT/"CANOPY-READINGS.md",ROOT/"canopy_readings.py",ROOT/"test_canopy_readings.py"]
    for name,records in (("calibration",stats),("switches",steps),("recovery",journeys)):
        f = OUT/(name+".csv")
        csvout(f,records)
        files.append(f)
    snapshot(CHECKED,files)
    check_snapshot(CHECKED)
    print("Read",len(stats),len(steps),len(journeys))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
