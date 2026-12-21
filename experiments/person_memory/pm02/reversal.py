"""A fixed upward push, a stochastic choice of starting cell, and a hidden change in its rate."""
import sys
from time import perf_counter
from common import (TRAIN, TEST, WASH, np, Results, apply, assert_matched, cohort,
                    deepcopy, histories, net, write, sources)
from kernel import predict, force


def push(pair, event):
    start = np.where(event,7,12)
    for q in pair:
        q.y.pos[:] = start
        q.y.obj[:,0] = 24
        q.y.obj[:,1] = start
        force(q,7)
        assert (q.y.obj[:,1]==12).all()
        np.testing.assert_array_equal(q.y.memory[:,0,3,-1], 2*event.astype(int)-1)
    np.testing.assert_array_equal(pair[0].y.memory,pair[1].y.memory)


def second(orig, stream, mirror, switch, estimate):
    pair = deepcopy(orig)
    alpha = .2 if switch else .8
    target = (1-alpha) if mirror else alpha
    result = []
    for u in stream:
        # Both network forecasts are read before supplying position or event.
        a,b = [predict(q,0,3) for q in pair]
        fa,fb = [predict(net(q,z),0,3) for q,z in zip(pair,orig)]
        hist = pair[0].y.memory[:,0,3]
        window = (1+(hist==1).sum(1))/(2+(hist!=0).sum(1))
        record = dict(A=a,B=b,frozen_A=fa,frozen_B=fb,window=window,ema=estimate)
        # Probability error under complementary environments, variance .16 omitted.
        d = {key:(x-target)**2 for key,x in record.items()}
        d["constant"] = np.full(len(u),.09)
        d["gain_A"] = d["frozen_A"]-d["A"]
        d["gain_B"] = d["frozen_B"]-d["B"]
        d["extra_gain_B"] = d["gain_B"]-d["gain_A"]
        d["advantage_B"] = d["A"]-d["B"]
        # Direction-standardized prediction, one means belief in currently frequent outcome.
        d["aligned_A"] = a if target>.5 else 1-a
        d["aligned_B"] = b if target>.5 else 1-b
        if not result:
            assert not d["gain_A"].any() and not d["gain_B"].any()
        result.append(d)
        event = (u<alpha)^mirror
        push(pair,event)
        estimate = estimate+.20*(event-estimate)
    return {k:np.stack([r[k] for r in result]) for k in result[0]}


def run(p, stats, curves, pilot):
    stats.start(p)
    pair, st = histories(p,"wood")
    for q in pair:
        apply(q,WASH[:4],*st)
    assert_matched(*pair)
    groups = {(switch,mirror):[] for switch in (False,True) for mirror in (False,True)}
    for j in range(1 if pilot else 4):
        rng = np.random.default_rng([20261219,118,p.seed,j])
        u = rng.random((48,len(p.ids)))
        for mirror in (False,True):
            start = deepcopy(pair)
            estimate = np.full(len(p.ids),.5)
            for row in u[:24]:
                event = (row<.8)^mirror
                push(start,event)
                estimate += .20*(event-estimate)
            for switch in (False,True):
                groups[switch,mirror].append(second(start,u[24:],mirror,switch,estimate))
        print(p.seed,"stream",j,flush=True)
    by = {}
    for switch,name in ((False,"stable"),(True,"switch")):
        for mirror,label in ((False,"initial_high"),(True,"initial_low"),(None,"both")):
            records = (groups[switch,False]+groups[switch,True] if mirror is None else groups[switch,mirror])
            data = {k:np.mean([r[k] for r in records],axis=0) for k in records[0]}
            for t in range(24):
                curves.append(dict(seed=p.seed,phase=name,direction=label,received=t,
                                   **{k:x[t].mean() for k,x in data.items()}))
            for window,sl in (("start",slice(1)),("early",slice(1,9)),("late",slice(9,24))):
                values = {k:v[sl].mean(0) for k,v in data.items()}
                if label=="both":
                    by[name,window] = values
                stats.add(name,label,window,values)
    for window in ("early","late"):
        metrics = {k:by["switch",window][k]-by["stable",window][k]
                   for k in ("extra_gain_B","advantage_B")}
        stats.add("interaction","both",window,metrics,keep=True)


def main(pilot):
    sources()
    start = perf_counter()
    stats,curves = Results(),[]
    for seed in ([TRAIN] if pilot else TEST):
        run(cohort(seed,8 if pilot else 256),stats,curves,pilot)
        print(seed,"seconds",round(perf_counter()-start,2),flush=True)
    if not pilot:
        write("reversal",stats.stats)
        write("reversal_person",stats.paired)
        write("curves",curves)


if __name__ == "__main__":
    if sys.argv[1:] not in ([],["--pilot"]):
        raise SystemExit("usage: reversal.py [--pilot]")
    main(bool(sys.argv[1:]))
