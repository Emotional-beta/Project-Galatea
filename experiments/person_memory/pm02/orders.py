"""Exhaust all balanced 8-event histories on the two ordinary cells."""
from itertools import product, combinations
import os
from time import perf_counter
import sys
from common import (csv, OUT, TRAIN, TEST, WASH, PREFIX, PRIMARY, Results, apply, assert_matched,
                    cohort, deepcopy, place, net, np, scores, tv, write, sources)


def balanced(word):
    site, counts = 0, [0,0]
    for s in word:
        if s=="M":
            site = 1-site
        else:
            counts[site]+=1
    return counts==[2,2]


def response(p,word):
    q = deepcopy(p)
    place(q,*PRIMARY)
    apply(q,word+WASH[:4],*PRIMARY)
    start = deepcopy(q)
    choice, event = scores(q,*PRIMARY)
    records = []
    for _ in range(8):
        apply(q,"M",*PRIMARY)
        records.append(scores(q,*PRIMARY)[0]-scores(net(q,start),*PRIMARY)[0])
    return start,(choice,event,np.stack(records))


def evaluate(p, stats, pairs, pilot):
    stats.start(p)
    words = ["".join(s) for s in product("MR", repeat=8) if balanced(s)]
    assert len(words)==18
    lookup = {}
    for word in words:
        state, lookup[word] = response(p,word)
        if word==words[0]:
            first = state
        else:
            assert_matched(first,state)
    totals = {k:[] for k in ("all","same4","same5")}
    for w,z in combinations(words,2):
        overlap = len(os.path.commonprefix([w[::-1],z[::-1]]))
        x,y = lookup[w],lookup[z]
        metrics = dict(choice=tv(x[0],y[0]),predict=np.abs(x[1]-y[1]),learn=tv(x[2],y[2]).mean(0))
        totals["all"].append(metrics)
        for k in (4,5):
            if overlap>=k:
                totals["same"+str(k)].append(metrics)
        pairs.append(dict(seed=p.seed,history1=w,history2=z,matched_tail=overlap,
                          primary=int({w,z}==set(PREFIX["wood"])),
                          **{k:v.mean() for k,v in metrics.items()}))
    assert [len(v) for v in totals.values()]==[153,7,2]
    for label,items in totals.items():
        stats.add("wood",label,4,{k:np.mean([a[k] for a in items],axis=0) for k in items[0]})
    if not pilot:
        primary, = [r for r in pairs if r["seed"]==p.seed and r["primary"]]
        with (OUT/"effects.csv").open(encoding="utf-8") as f:
            eff = {(r["probe"],r["step"],r["metric"]):float(r["mean"])
                   for r in csv.DictReader(f) if r["condition"]=="wood" and int(r["seed"])==p.seed}
        for key, idx in dict(choice=("home","4","choice"),predict=("home","4","predict"),
                             learn=("learn_M","avg","choice")).items():
            np.testing.assert_allclose(primary[key],eff[idx],atol=1e-14,rtol=0)


def main(pilot):
    sources()
    start = perf_counter()
    stats, pairs = Results(), []
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed,8 if pilot else 256)
        evaluate(p,stats,pairs,pilot)
        print(seed,round(perf_counter()-start,1),flush=True)
    if not pilot:
        write("orders",stats.stats)
        write("pairs",pairs)


if __name__ == "__main__":
    if sys.argv[1:] not in ([],["--pilot"]):
        raise SystemExit("usage: orders.py [--pilot]")
    main(bool(sys.argv[1:]))
