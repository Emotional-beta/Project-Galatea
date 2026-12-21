"""Bayes observer of full action paths under hidden fresh random streams."""
import sys
from time import perf_counter
from common import (np, TRAIN, TEST, DAY, WASH, Results, apply, assert_matched,
                    cohort, histories, deepcopy, write, sources)
from kernel import policy
from replay import quantiles

HORIZONS = (1,12,36,72,144)


def observe(pair, generated, streams, steps):
    # p generates a path. q scores it prequentially, always updating on p's actions.
    p, q = deepcopy((pair[generated], pair[1-generated]))
    p._date = q._date = p.tick//DAY
    p._random = streams
    q._random = streams.copy()
    z = np.zeros(len(p.ids))
    hits = {}
    acts = []
    for t in range(steps):
        left, right = policy(p), policy(q)
        frame = p.step()
        a = frame[:,5].astype(int)
        acts.append(a)
        free = a<=10
        ix = p.y.r[free],a[free]
        z[free] += (1-2*generated)*(np.log(left[ix])-np.log(right[ix]))
        # These draws force only the played action, not decisions on non-play rows.
        draw = streams[t,:,5:8].copy()
        quantiles(q,right,a,draw)
        q._random[t,free,5:8] = draw[free]
        np.testing.assert_array_equal(q.step(),frame)
        np.testing.assert_array_equal(p.y.memory,q.y.memory)
        if t==0:
            first = .5*np.abs(left-right).sum(1)*free
        if t+1 in HORIZONS or t+1==steps:
            gap = np.tanh(.5*z)
            hits[t+1] = dict(accuracy=.5+.5*np.abs(gap), signed=gap,
                             log_ratio=(1-2*generated)*z,
                             hard_hit=np.where(z==0,.5,((1-2*generated)*z>0).astype(float)))
            if t == 0:
                hits[t+1]["first_tv"] = first
    return hits, np.stack(acts,axis=1)


def run(p, condition, stats, pilot):
    pair, st = histories(p,condition)
    for q in pair:
        apply(q,WASH[:4],*st)
    assert_matched(*pair, wait=condition=="wait")
    runs = []
    steps = 36 if pilot else DAY
    for j in range(1 if pilot else 4):
        rng = np.random.default_rng([20261219, 777, p.seed, j])
        streams = rng.random((steps,len(p.ids),8))
        (a, left),(b, right) = [observe(pair, i, streams, steps) for i in (0,1)]
        for t in a:
            diff = (left[:,:t]!=right[:,:t]).any(1)
            a[t]["same_draw_divergence"] = b[t]["same_draw_divergence"] = diff
        runs.extend((a,b))
    for t, data in runs[0].items():
        metrics = {k:np.mean([r[t][k] for r in runs],axis=0) for k in data}
        if t==1:
            metrics["first_residual"] = metrics["accuracy"]-.5-.5*metrics["first_tv"]
        stats.add(condition,"path",t,metrics,keep=t==DAY)


def main(pilot):
    sources()
    stats = Results()
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed, 8 if pilot else 256)
        stats.start(p)
        for condition in ("wood","wait"):
            run(p,condition,stats,pilot)
            print(seed, condition, round(perf_counter()-start,1), flush=True)
    if not pilot:
        write("observer",stats.stats)
        write("observer_person",stats.paired)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: observer.py [--pilot]")
    main(bool(sys.argv[1:]))
