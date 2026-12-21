"""Account for the most recent fruit readout updates along already recorded lives."""
import argparse
from canopy_base import (np,eq,BEGIN,SPAN,CYCLE,BLOCKS,ROOT,OUT,JOBS,Days,token,folder,previous,
                         readnp,read,save,csvout,check_snapshot,snapshot,run_jobs,roster)
from canopy_sense import MASK
from canopy_frozen import observations
from canopy_score import BRANCHES,choice_file,bootstrap
from canopy_readings import CHECKED
from visit_stats import denominator
import canopy_net as net

DONE = OUT/"trace.sha256"


def components(x,trace,w,base,one,last):
    """All three weight vectors see the same hidden activity. Include their biases."""
    z = np.column_stack((x.reshape(len(x),14),trace,np.ones(len(x))))
    z[:,12:14] = 0
    z[:,26:28] = 0
    h = np.column_stack((np.tanh(np.einsum("ijk,ik->ij",w,z,optimize=False)),np.ones(len(x))))
    pieces = np.stack((base,one-base,last-one),axis=1)
    delta = np.einsum("ijk,ik->ij",pieces,h,optimize=False)*.5
    delta[:,0] += .5
    levels = np.column_stack([.5+.5*(q*h).sum(1) for q in (base,one,last)])
    np.testing.assert_allclose(np.cumsum(delta,axis=1),levels,rtol=0,atol=1e-13)
    return delta,np.clip(levels,0,1)


def start_round(v,truth):
    return dict(base=v.copy(),one=v.copy(),truth=truth.copy(),n=np.zeros(len(v),int))


def record(round_,v,seen):
    first = seen & (round_["n"]==0)
    round_["one"][first] = v[first]
    round_["n"] += seen


def path(c,job):
    return OUT/"contributions"/c/token(*job)


def replay(job,c,ids):
    # The previous cycle for the first opportunity in period 3 is inside period 2.
    name = token(*job)
    with np.load(folder(c,0)/"net"/name) as src:
        state = {k:src[k][ids] for k in ("w","v","trace","count")}
    this = None
    records = []
    for b in range(1,BLOCKS):
        root = folder(c,b)
        start = Days.load(previous(c,b)/"body"/name)
        with np.load(root/"raw"/name) as raw,np.load(root/"light"/name) as light:
            pos,t = raw["pos"][ids],raw["trace"][ids]
            a = {k:light[k][ids] for k in ("dim","awake","truth","actor","mark","prob","first")}
            assert light["begin"]==raw["begin"]==BEGIN+b*SPAN
        keep = a["first"] & a["awake"]
        assert a["dim"][keep].all()
        v = state["v"][:,12]
        for j,(x,seen,awake) in enumerate(observations(start,ids,pos,t,a)):
            if j%CYCLE==0:
                old,this = this,start_round(v,a["truth"][:,j])
            if b>=2:
                i = np.flatnonzero(keep[:,j])
                if len(i):
                    eq(this["n"][i],0)
                    eq(this["base"][i],v[i])
                    n = old["n"][i]
                    base,one,last = old["base"][i],old["one"][i],v[i]
                    eq(base[n==0],last[n==0])
                    eq(one[n<=1],last[n<=1])
                    raw_delta,p = components(x[i],state["trace"][i],state["w"][i],base,one,last)
                    np.testing.assert_allclose(p[:,2],a["prob"][i,j],rtol=0,atol=1e-13)
                    records.append(dict(id=ids[i],tick=np.full(len(i),BEGIN+b*SPAN+j),
                        truth=a["truth"][i,j],prior=old["truth"][i],looks=n,
                        delta=raw_delta,prob=p))
            pred,_,_,_ = net.step(state,x,seen,awake,MASK)
            record(this,v,seen[:,6])
            if j%CYCLE==CYCLE-1:
                eq(this["truth"],a["truth"][:,j])
        with np.load(root/"net"/name) as dest:
            for k,val in state.items():
                eq(val,dest[k][ids])
    d = {k:np.concatenate([r[k] for r in records]) for k in records[0]}
    original = readnp(choice_file(c,job))
    late = original["block"]>=2
    def order(z):
        return np.lexsort((z["tick"],z["id"]))
    q = {k:v[late] for k,v in original.items()}
    ix,jx = order(d),order(q)
    for k in ("id","tick","truth"):
        eq(d[k][ix],q[k][jx])
    np.testing.assert_allclose(d["prob"][ix,2],q["prob"][jx],atol=1e-13,rtol=0)
    d["arrived"] = np.empty(len(ix),bool)
    d["arrived"][ix] = q["landing"][jx]>=0
    save(path(c,job),**d)
    return d


def measure(d,people,c):
    ids = np.array([r["id"] for r in people])
    p = d["prob"]
    old = np.where(d["prior"][:,None]==1,p,1-p)
    error = (p-d["truth"][:,None])**2
    measures = dict(looks=d["looks"],base_error=error[:,0],first_error=error[:,1],
                    final_error=error[:,2],first_error_added=error[:,1]-error[:,0],
                    rest_error_added=error[:,2]-error[:,1])
    for k,keep in (("all",d["looks"]>=0),("prior",d["looks"]>0),
                   ("arrival",d["arrived"]),("arrival_prior",d["arrived"]&(d["looks"]>0))):
        def total(x):
            return np.bincount(d["id"],weights=x,minlength=128)[ids]
        counts = total(keep)
        signals = dict(measures)
        if k.endswith("prior"):
            signals.update(base_previous=old[:,0],first_added=old[:,1]-old[:,0],
                           rest_added=old[:,2]-old[:,1],final_previous=old[:,2])
        value = {m:total(x*keep)/np.maximum(counts,1) for m,x in signals.items()}
        for j,r in enumerate(people):
            if counts[j]:
                yield dict(r,condition=c,subset=k,count=int(counts[j]),**{m:x[j] for m,x in value.items()})


def batch(arg):
    job,c = arg
    rows = sorted((r for r in roster() if r["dark"] and (r["seed"],r["arm"])==job),
                  key=lambda r:r["id"])
    ids = np.array([r["id"] for r in rows])
    return list(measure(replay(job,c,ids),rows,c))


def summarize(rows):
    for group in ("initial","replication","pooled"):
        pool = [r for r in rows if group=="pooled" or group==r["group"]]
        for c,subset in sorted({(r["condition"],r["subset"]) for r in pool}):
            part = [r for r in pool if r["condition"]==c and r["subset"]==subset]
            keys = list(part[0])
            keys = keys[keys.index("looks"):]
            cols = np.array([[r[k] for k in keys] for r in part])
            for key,(m,lo,hi) in zip(keys,bootstrap(part,cols,404520)):
                yield dict(group=group,condition=c,subset=subset,**denominator(part),
                           count=sum(r["count"] for r in part),metric=key,mean=m,lo=lo,hi=hi)


def main(workers):
    check_snapshot(CHECKED)
    if DONE.exists():
        check_snapshot(DONE)
        return
    jobs = [(job,c) for c in BRANCHES for job in JOBS]
    rows = [r for part in run_jobs(batch,jobs,workers) for r in part]
    stats = list(summarize(rows))
    compare = {(r["group"],r["condition"],r["subset"],r["metric"]):r
               for r in read(OUT/"calibration.csv")}
    for r in stats:
        if r["subset"]=="arrival_prior" or r["metric"] not in ("final_error","final_previous"):
            continue
        name = r["metric"].removeprefix("final_")
        q = compare[r["group"],r["condition"],r["subset"],name]
        assert int(q["count"])==r["count"] and abs(float(q["mean"])-r["mean"])<1e-12
    csvout(OUT/"contributions.csv",stats)
    snapshot(DONE,[CHECKED,ROOT/"CANOPY-TRACE.md",ROOT/"canopy_trace.py",ROOT/"test_canopy_trace.py",
                   OUT/"contributions.csv",*(path(c,job) for job,c in jobs)])
    check_snapshot(DONE)
    print("Previous-exposure accounting",len(jobs),len(stats))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=6)
    main(cli.parse_args().workers)
