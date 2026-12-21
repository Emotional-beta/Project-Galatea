"""004-G. Re-read the decision at a fixed state. Do not step either body."""
import argparse
from canopy_base import (np,eq,readnp,save,read,roster,ROOT,OUT,JOBS,BEGIN,SPAN,CYCLE,
                         csvout,run_jobs,token,previous,folder,Days,snapshot,check_snapshot,AUDITED)
from canopy_frozen import observations
from canopy_score import utility,bootstrap,choice_file
from canopy_sense import XY,MASK,no_trail
from visit_stats import denominator
import canopy_net as net

PRE = OUT/"order-plan.sha256"
CODE = OUT/"order-code.sha256"
DONE = OUT/"order.sha256"


def change(positions,indices,j):
    """Reverse only the values at visible slots. Same neighbor, window and missingness."""
    cut = min(6,j%CYCLE)
    out = np.zeros((len(indices),2))
    if cut<2:
        return out
    for r,i in enumerate(indices):
        seen = positions[i,j-cut:j]
        use = np.flatnonzero(seen>=0)
        if len(use)<2:
            continue
        coords = XY[seen[use]]
        out[r] = (.15*.85**(cut-1-use))@(coords[::-1]-coords)
    return out


def decode(state,x,who):
    """Use the fixed pre-update weights with selected visual trace entries substituted."""
    feat = np.column_stack((x.reshape(len(x),-1),state["trace"][who],np.ones(len(who))))
    feat[:,12:14] = 0.
    feat[:,26:28] = 0.
    def project():
        hid = np.tanh(np.einsum("ijk,ik->ij",state["w"][who],feat,optimize=False))
        q = np.einsum("ij,ij->i",state["v"][who,12,:-1],hid,optimize=False)
        return np.clip(.5+.5*(q+state["v"][who,12,-1]),0.,1.)
    base = project()
    current = feat[:,8:10].copy()
    feat[:,8:10] = 0.
    past = project()
    feat[:,8:10] = current
    return base,past


def counter(state,x,indices,j,positions):
    delta = change(positions,indices,j)
    observed = x[indices]
    base,past = decode(state,observed,indices)
    # The original arrays are never modified. Re-evaluate only the view at this instant.
    new = state["trace"].copy()
    new[indices,8:10] += delta
    rev,_ = decode({**state,"trace":new},observed,indices)
    changed = np.max(np.abs(delta),axis=1)>1e-14
    rev[~changed] = base[~changed]
    return np.column_stack((base,rev,past)),changed


def block(job,b,ids):
    from canopy_motor import motor
    name = token(*job)
    root,src = folder("linked",b),previous("linked",b)
    start = Days.load(src/"body"/name)
    with np.load(src/"net"/name) as a:
        state = {k:a[k][ids] for k in ("w","v","count","trace")}
    with np.load(root/"tool"/name) as a:
        tool_kind = a["kind"][ids]
    with np.load(root/"raw"/name) as a:
        raw = {k:a[k][ids] for k in ("pos","trace","d","full","holding")}
    with np.load(root/"light"/name) as a:
        light = {k:a[k][ids] for k in ("prob","blind","now","opts","awake","dim",
                                      "truth","mark","actor","first","fertile")}
    mask = light["first"]&light["awake"]
    assert light["dim"][mask].all()
    pred = np.zeros((*mask.shape,3))
    changed = np.zeros_like(mask)
    stream = observations(start,ids,raw["pos"],raw["trace"],light)
    for j,(x,seen,awake) in enumerate(stream):
        who = np.flatnonzero(mask[:,j])
        if len(who):
            values,alter = counter(state,x,who,j,light["actor"])
            pred[who,j] = values
            changed[who,j] = alter
        net.step(state,x,seen,awake,MASK)
    with np.load(root/"net"/name) as current:
        for k,v in state.items():
            eq(v,current[k][ids])
    i,j = np.nonzero(mask)
    alt = pred[i,j]
    p = light["prob"][i,j]
    np.testing.assert_allclose(alt[:,0],p,atol=1e-13,rtol=0)
    # Keep exact recorded values when a numerical reordering left the sensory input unchanged.
    alt[~changed[i,j],1] = p[~changed[i,j]]
    hidden = light["actor"][i,j]<0
    alt[hidden,2] = p[hidden]
    opt = motor(start,ids,raw,light,tool_kind,i,j,alt[:,1:])
    choice = np.column_stack((light["opts"][i,j,0],opt))
    eq(choice[~changed[i,j],0],choice[~changed[i,j],1])
    eq(choice[hidden,0],choice[hidden,2])
    pairs = np.column_stack((p,alt[:,1:]))
    return dict(id=ids[i],tick=BEGIN+b*SPAN+j,history_changed=changed[i,j],visible=~hidden,
                prob=pairs,choice=choice,truth=light["truth"][i,j],fertile=light["fertile"][i])


def table(records,ids,d):
    score = utility(d["choice"],d["truth"],d["fertile"])
    err = (d["prob"]-d["truth"][:,None])**2
    def total(x):
        return np.bincount(d["id"],weights=x,minlength=128)[ids]
    rows = []
    for label,keep in (("all",np.ones(len(d["id"]),bool)),("reordered",d["history_changed"]),
                       ("visible",d["visible"])):
        n = total(keep)
        for mode,col in (("reverse",1),("past",2)):
            change = d["choice"][:,0]!=d["choice"][:,col]
            delta = score[:,0]-score[:,col]
            moved = total(keep&change)
            better,worse = total(keep&(delta>0)),total(keep&(delta<0))
            metrics = dict(brier=err[:,col]-err[:,0],action=delta,
                           probability_shift=np.abs(d["prob"][:,0]-d["prob"][:,col]),
                           change=change.astype(float))
            avg = {k:total(x*keep)/np.maximum(1,n) for k,x in metrics.items()}
            for q,r in enumerate(records):
                rows.append(dict(r,subset=label,intervention=mode,opportunities=int(n[q]),
                                 changed=int(moved[q]),better=int(better[q]),worse=int(worse[q]),
                                 **{k:float(v[q]) for k,v in avg.items()}))
    return rows


def batch(job):
    records = sorted((r for r in roster() if r["dark"] and (r["seed"],r["arm"])==job),
                     key=lambda r:r["id"])
    ids = np.array([r["id"] for r in records])
    data = [block(job,b,ids) for b in (2,3)]
    d = {k:np.concatenate([t[k] for t in data]) for k in data[0]}
    original = readnp(choice_file("linked",job))
    late = original["block"]>=2
    for k in ("id","tick","truth","fertile"):
        eq(d[k],original[k][late])
    eq(d["choice"][:,0],original["opts"][late,0])
    eq(d["prob"][:,0],original["prob"][late])
    save(OUT/"order"/token(*job),**d)
    return table(records,ids,d)


def summarize(rows):
    metrics = ("brier","action","probability_shift","change")
    output = []
    for group in ("initial","replication","pooled"):
        for mode in ("reverse","past"):
            for subset in ("all","reordered","visible"):
                sample = [r for r in rows if (group=="pooled" or r["group"]==group) and
                          r["subset"]==subset and r["intervention"]==mode and
                          (subset=="all" or r["opportunities"])]
                if not sample:
                    continue
                fields = ("opportunities","changed","better","worse")
                meta = dict(group=group,intervention=mode,subset=subset,**denominator(sample),
                            **{k:sum(r[k] for r in sample) for k in fields})
                v = np.array([[r[k] for k in metrics] for r in sample])
                for k,(m,lo,hi) in zip(metrics,bootstrap(sample,v,404517)):
                    output.append(dict(meta,metric=k,mean=m,lo=lo,hi=hi))
    return output


def main(workers):
    for doc in (AUDITED,PRE,CODE):
        check_snapshot(doc)
    if DONE.exists():
        check_snapshot(DONE)
        return
    people = [r for part in run_jobs(batch,JOBS,workers) for r in part]
    rows = summarize(people)
    csvout(OUT/"order_people.csv",people)
    csvout(OUT/"order.csv",rows)
    snapshot(DONE,[PRE,CODE,AUDITED,OUT/"order_people.csv",OUT/"order.csv",
                   *(OUT/"order"/token(*job) for job in JOBS)])
    check_snapshot(DONE)
    for r in rows:
        if r["group"]=="pooled" and r["subset"]=="all":
            print(r,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=["plan","run"])
    cli.add_argument("--workers",type=int,default=6)
    args = cli.parse_args()
    if args.step=="plan":
        if not CODE.exists():
            snapshot(CODE,[PRE,ROOT/"canopy_order.py",ROOT/"canopy_motor.py",ROOT/"canopy_frozen.py",
                           ROOT/"test_canopy_motor.py",ROOT/"test_canopy_order.py"])
        check_snapshot(CODE)
    else:
        main(args.workers)
