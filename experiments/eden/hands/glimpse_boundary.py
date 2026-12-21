"""Read two equally recent views on opposite sides of a replenishment boundary."""
import argparse
import numpy as np
from glimpse_base import (OUT,ROOT,BEGIN,SPAN,DAY,CYCLE,CYCLES,QUERY,STUDY,BLOCKS,CODE,
                          SCORED,token,readnp,save,csvout,folder,eq,roster,JOBS,check_snapshot,
                          snapshot,run_jobs)
from glimpse_replay import path
from glimpse_score import describe,GROUPS,STAGES,sample
from visit_stats import denominator

PRE = OUT/"boundary-plan.sha256"
IMPL = OUT/"boundary-code.sha256"
DONE = OUT/"boundary.sha256"
SCOPES = ("all","within_day")
METRICS = ("old_rate","p_stay","p_fresh","p_gap","q_stay","q_fresh","q_gap",
           "effect_stay","effect_fresh","effect_gap","error_stay","error_fresh",
           "gain_stay","gain_fresh","gain_gap","fresh_vs_flat")


def measured(d):
    old,new = d["truth_old"],d["truth_new"]
    old_rate = (old==new).astype(float)
    a,b,c,e = (np.where(old==1,d[k],1.-d[k]) for k in ("p_stay","p_fresh","q_stay","q_fresh"))
    g = (1.-c)**2-(1.-a)**2
    h = (e-old_rate)**2-(b-old_rate)**2
    values = dict(old_rate=old_rate,p_stay=a,p_fresh=b,p_gap=a-b,q_stay=c,q_fresh=e,q_gap=c-e,
                  effect_stay=a-c,effect_fresh=b-e,effect_gap=(a-c)-(b-e),error_stay=(a-1.)**2,
                  error_fresh=(b-old_rate)**2,gain_stay=g,gain_fresh=h,
                  gain_gap=g-h,fresh_vs_flat=.25-(b-old_rate)**2)
    assert tuple(values)==METRICS
    return values


def triplet_stats(files):
    records = []
    anyone = [r for r in roster() if r["dark"]]
    for job in JOBS:
        src = OUT/"triplets"/token(*job)
        assert src in files
        d = readnp(src)
        eq((d["tick"]-BEGIN)//SPAN,d["block"])
        eq(d["tick"]%CYCLE,0)
        assert ((d["tick"]>BEGIN)&(d["tick"]<BEGIN+BLOCKS*SPAN)).all()
        assert len(np.unique(np.column_stack((d["id"],d["tick"])),axis=0))==len(d["id"])
        values = measured(d)
        people = [r for r in anyone if (r["seed"],r["arm"])==job]
        for stage,blocks in STAGES.items():
            for scope in SCOPES:
                take = np.isin(d["block"],blocks)
                if scope=="within_day":
                    take &= d["tick"]%DAY!=0
                for r in people:
                    here = take&(d["id"]==r["id"])
                    n = int(here.sum())
                    row = {k:float(v[here].mean()) if n else "" for k,v in values.items()}
                    records.append(dict(r,stage=stage,scope=scope,triplets=n,**row))
    results = []
    for g in GROUPS:
        for stage in STAGES:
            for scope in SCOPES:
                all_people = [r for r in sample(records,g) if r["stage"]==stage and r["scope"]==scope]
                keep = [r for r in all_people if r["triplets"]]
                meta = dict(group=g,stage=stage,scope=scope,assigned=len(all_people),
                            triplets=sum(r["triplets"] for r in keep))
                results += describe(keep,METRICS,meta,404613)
    return records,results


def delay(clear):
    """First visible target including slot 9. -1 means no visual feedback."""
    assert clear.shape[-1]==CYCLE-QUERY
    return np.where(clear.any(-1),clear.argmax(-1),-1).astype("i1")


def witness(args):
    c,job = args
    d = readnp(path(c,job))
    parts = []
    for b in range(BLOCKS):
        with np.load(folder(c,b)/"light"/token(*job)) as z:
            ids = np.flatnonzero(z["dark"])
            visible = (z["awake"][ids]&~z["dim"][ids]).reshape(-1,CYCLES,CYCLE)
            parts.append(delay(visible[:,:,QUERY:]).ravel())
            sl = d["block"]==b
            eq(d["id"][sl],ids.repeat(CYCLES))
            eq(d["tick"][sl],np.tile(np.arange(BEGIN+b*SPAN+QUERY,BEGIN+(b+1)*SPAN,CYCLE),len(ids)))
    wait = np.concatenate(parts)
    eq(wait>=0,d["seen_after"])
    keep = d["same"]
    assert not (wait[keep]==0).any()
    dest = OUT/"feedback"/c/token(*job)
    save(dest,wait=wait[keep],**{k:d[k][keep] for k in
                               ("id","tick","block","rhythm","renew","truth","seen_after")})
    return dest


def timing(files):
    people = [r for r in roster() if r["dark"]]
    out = []
    for c in STUDY:
        data = []
        for job in JOBS:
            dest = OUT/"feedback"/c/token(*job)
            assert dest in files
            x = readnp(dest)
            group = next(r["group"] for r in people if (r["seed"],r["arm"])==job)
            data.append((group,x))
        for group in GROUPS:
            samples = [x for g,x in data if group in ("pooled",g)]
            wait,block,renew = (np.concatenate([x[k] for x in samples]) for k in ("wait","block","renew"))
            for stage,blocks in STAGES.items():
                subset = np.isin(block,blocks)
                for source in ("all","repeat","renew"):
                    use = subset if source=="all" else subset&(renew==(source=="renew"))
                    w = wait[use]
                    seen = w[w>=0]
                    hist = np.bincount(seen.astype(int),minlength=CYCLE-QUERY)
                    assert len(hist)==CYCLE-QUERY and hist[0]==0
                    out.append(dict(group=group,condition=c,stage=stage,source=source,events=len(w),
                                    visible=len(seen),missing=int((w<0).sum()),
                                    visible_rate=len(seen)/len(w) if len(w) else "",
                                    mean=float(seen.mean()) if len(seen) else "",
                                    median=float(np.median(seen)) if len(seen) else "",
                                    **{f"lag_{j}":v for j,v in enumerate(hist)}))
    return out


def plan():
    for f in (CODE,PRE):
        check_snapshot(f)
    if not IMPL.exists():
        snapshot(IMPL,[PRE,*(ROOT/(k+".py") for k in
                      ("glimpse_triplets","glimpse_boundary","test_glimpse_triplets","test_glimpse_boundary"))])
    check_snapshot(IMPL)


def run(workers):
    from glimpse_triplets import triplets
    for f in (CODE,PRE,IMPL,SCORED):
        check_snapshot(f)
    if not DONE.exists():
        files = triplets(workers)
        people,stats = triplet_stats(files)
        files += run_jobs(witness,[(c,job) for c in STUDY for job in JOBS],workers)
        for name,rows in (("triple_people",people),("triples",stats),("feedback",timing(files))):
            target = OUT/(name+".csv")
            csvout(target,rows)
            files.append(target)
        snapshot(DONE,[IMPL,SCORED,*files])
    check_snapshot(DONE)
    print("Transitions and first feedback checked")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","run"])
    parser.add_argument("--workers",type=int,default=7)
    args = parser.parse_args()
    if args.action=="plan":
        plan()
    else:
        run(args.workers)
