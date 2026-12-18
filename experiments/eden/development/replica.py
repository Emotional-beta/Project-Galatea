"""Independent test of a fixed 25% predictor share, changing all omission calendars."""
import sys
from copy import deepcopy
from functools import partial
import numpy as np
from choice_rules import Rule,Islands,MONITOR,MODES,develop,follow,OUT,write,interval
from orchard import N,stream
from free.free_life import START,STOP
SEEDS=tuple(range(12801,12809))


def schedules(seed):
    rng=stream(seed,702)
    scatter=np.zeros((N,STOP-START+2),bool)
    cluster=scatter.copy()
    for i in range(N):
        last=int(rng.integers(18,24))
        # Five earlier, nonadjacent omissions with no immediate predecessor of the last.
        positions=np.sort(rng.choice(np.arange(2,last-5),5,replace=False))+np.arange(5)
        scatter[i,np.r_[positions,last]]=True
        first=int(rng.integers(3,last-6))
        cluster[i,np.r_[first:first+3,last-2:last+1]]=True
    assert (scatter.sum(1)==6).all() and (cluster.sum(1)==6).all()
    assert not (scatter[:,1:] & scatter[:,:-1]).any()
    assert ((cluster[:,1:] & cluster[:,:-1]).sum(1)==4).all()
    np.testing.assert_array_equal(cluster[:,::-1].argmax(1),scatter[:,::-1].argmax(1))
    return dict(scatter=scatter,cluster=cluster)


def replicate(seed):
    schedules_here=schedules(seed)
    data={}
    for version in ("half","mixed"):
        b=Islands(seed,agent_type=partial(Rule,variant=version,seed=seed))
        b.agent.arm(MONITOR)
        b.grow(START)
        data[version+"_entered"]=b.env.alive.copy()
        for arm,spec in schedules_here.items():
            data[arm+"_positions"]=np.where(spec)[1].reshape(N,6)
            x=deepcopy(b)
            state=develop(x,spec)
            pre=version+"_"+arm+"_"
            for k in ("adult","opportunities","misses","energy"):
                data[pre+k]=state[k]
            np.testing.assert_array_equal(state["misses"],(data[arm+"_positions"]<=state["opportunities"][:,None]).sum(1))
            for mode in MODES:
                y=follow(deepcopy(x),mode)
                for k in ("alive","death","after","after_alt"):
                    data[pre+mode+"_"+k]=y[k]
            print(seed,version,arm,state["adult"].sum(),flush=True)
    np.savez_compressed(OUT/f"replica-{seed}.npz",**data)


def report_replica():
    rows=[]
    all_data=[np.load(OUT/f"replica-{seed}.npz") for seed in SEEDS]
    for arm in ("scatter","cluster"):
        for outcome in ("entered","adult",*[m+"_alive" for m in MODES]):
            key=outcome if outcome=="entered" else arm+"_"+outcome
            a,b=[np.stack([d[version+"_"+key] for d in all_data]) for version in ("mixed","half")]
            diff=a.astype(float)-b
            rows.append(dict(arm=arm,outcome=outcome,n=a.size,half=b.sum(),mixed=a.sum(),
                             positive_batches=int((diff.sum(1)>0).sum()),**interval(diff.ravel())))
    for z in all_data:
        z.close()
    write("replica",rows)
    for row in rows: print(*row.values())


if __name__=="__main__":
    if sys.argv[1:]==["--report"]:
        report_replica()
    else:
        for s in map(int,sys.argv[1:] or SEEDS):
            replicate(s)
        if not sys.argv[1:]:
            report_replica()

