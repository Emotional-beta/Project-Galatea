"""Explore matched schedules after four writes. Hold out identities, not schedules."""
from itertools import product
from time import perf_counter
import sys

from common import (TRAIN, TEST, np, WASH, histories, assert_matched, apply, Results,
                    deepcopy, cohort, scores, tv, write, dump, sources)

TIMES = (4,8,16,32,64,128,256)
WINDOWS = np.array(list(product((-1.,1.), repeat=4)))


def schedules():
    length = TIMES[-1]-4
    rng = np.random.default_rng([20261219, 203])
    texts = {t:(t*length)[:length] for t in ("MRRM","MMRR","M","R","W")}
    for k in range(4):
        texts["random"+str(k)] = "".join("".join(rng.permutation(list("MMRR")))
                                        for _ in range(length//4))
    return texts


def sweep(q):
    # These scalar readouts use the same weights for every hand and region.
    y = q.y
    h = np.tanh(WINDOWS @ y.m[:,:4,:]+y.m[:,None,4,:])
    def head(w):
        prob = 1/(1+np.exp(-((h*w[:,None,:8]).sum(2)+w[:,8,None])))
        # Untouched windows (last entry=0) are not part of this full-binary sweep.
        return prob
    return head(y.u), head(y.v)


def evaluate(stats, label, time, pair, initial, st):
    x,y = [sweep(q) for q in pair]
    stats.add(label, "windows",time,dict(prediction=np.abs(x[0]-y[0]).mean(1),
                                          value=np.abs(x[1]-y[1]).mean(1)))
    for key, here in (("home", st), ("both", (1,2))):
        natural, equal = [], []
        for p, base in zip(pair, initial):
            natural.append(scores(p,*here))
            routine = p.routine
            p.routine = base.routine
            equal.append(scores(p,*here)[0])
            p.routine = routine
        (a,pa),(b,pb) = natural
        aa, bb = 1-a[:,:,10], 1-b[:,:,10]
        stats.add(label,key,time,dict(choice=tv(a,b), fixed_habit=tv(*equal),
                     predict=np.abs(pa-pb), activity=np.abs(aa-bb).mean(1),
                     given_active=tv(a[:,:,:10]/aa[:,:,None], b[:,:,:10]/bb[:,:,None])))


def run(p, stats, pilot):
    stats.start(p)
    initial, st = histories(p,"wood")
    for z in initial:
        apply(z,WASH[:4],*st)
    assert_matched(*initial)
    for name, words in schedules().items():
        start = perf_counter()
        pair = deepcopy(initial)
        last = 4
        for t in TIMES:
            if pilot and t>32:
                break
            for z in pair:
                apply(z,words[last-4:t-4],*st)
            assert_matched(*pair)
            evaluate(stats,name,t,pair,initial,st)
            if name=="W":
                for z,base in zip(pair,initial):
                    for k in ("m","u","v","memory"):
                        np.testing.assert_array_equal(getattr(z.y,k),getattr(base.y,k))
            last = t
        print(p.seed, name, "seconds", round(perf_counter()-start,2), flush=True)


def main(pilot):
    sources()
    stats = Results()
    for seed in ([TRAIN] if pilot else TEST):
        run(cohort(seed, 8 if pilot else 256),stats,pilot)
    if not pilot:
        write("retention", stats.stats)
        dump("schedules", schedules())


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: retention.py [--pilot]")
    main(bool(sys.argv[1:]))
