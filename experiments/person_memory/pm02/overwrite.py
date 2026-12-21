"""PM02 primary same-person experiment. Run python -B overwrite.py --pilot, then omit --pilot."""
from time import perf_counter
import sys

from common import (np, load, TRAIN, TEST, DAY, cohort, deepcopy, Results, PREFIX, STEPS,
                    WASH, histories, apply, assert_matched, scores, net, delta, shifted,
                    sources, write, dump)
from kernel import self_check

CONDITIONS = ("wood", "stone", "no_pick", "wait")


def views(st):
    h, a = st
    return dict(home=(h,a), other_hand=(3-h,a), other_site=(h,6-a), both=(3-h,6-a))


def read(pair, st):
    return delta(*(scores(p, *st) for p in pair))


def average(records):
    return {k: np.mean([row[k] for row in records], axis=0) for k in records[0]}


def learn(pair, st, seq, freeze_pick=False):
    work = deepcopy(pair)
    records = []
    for symbol in seq:
        normal, changed = [], []
        for p, start in zip(work, pair):
            apply(p, symbol, *st, freeze_pick=freeze_pick)
            value = scores(p, *st)
            normal.append(value)
            changed.append(shifted(value, scores(net(p, start), *st)))
        records.append({**delta(*changed),
                        **{"raw_"+k:v for k,v in delta(*normal).items()}})
    return records


def mechanisms(pair, st, condition, stats):
    a,b = pair
    # Cache and full-transplant controls.
    clone = deepcopy(a)
    clone.y.hist.fill(0)
    np.testing.assert_array_equal(scores(clone,*st)[0], scores(a,*st)[0])
    for q in (a,b):
        r = deepcopy(q)
        r.y.hist.fill(0)
        v = deepcopy(q)
        apply(r, "M", *st)
        apply(v, "M", *st)
        for k in ("m", "u", "v", "memory"):
            np.testing.assert_array_equal(getattr(v.y,k), getattr(r.y,k))
    if condition == "wait":
        restored = deepcopy(b)
        restored.routine[:] = a.routine
        assert_matched(a, restored)
        assert not read((a,restored),st)["choice"].any()
        return
    equal = deepcopy(net(b, a))
    assert_matched(a, equal, wait=True)
    assert not read((a,equal),st)["choice"].any()
    for key in ("m", "u", "v"):
        effects, updates = [], []
        for background in pair:
            transplanted = (deepcopy(net(background, a, key)), deepcopy(net(background, b, key)))
            current = read(transplanted, st)
            if key == "u":
                assert not current["choice"].any()
            effects.append(current)
            updates.append(average(learn(transplanted, st, "M"*8)))
        stats.add(condition, "only_"+key, 0, average(effects))
        stats.add(condition, "only_"+key, 8, average(updates))


def controlled(p, condition, stats):
    pair, st = histories(p, condition)
    start = 0
    for t in STEPS:
        for q in pair:
            apply(q, WASH[start:t], *st, freeze_pick=condition=="no_pick")
        if t >= 4:
            assert_matched(*pair, wait=condition=="wait")
        for name, view in views(st).items():
            stats.add(condition, name, t, read(pair, view), keep=t==4)
        if t == 4:
            saved = deepcopy(pair)
        start = t
    mechanisms(saved, st, condition, stats)
    for name, seq in (("learn_M","M"*8), ("learn_R","R"*8), ("learn_mix","MR"*4)):
        trajectory = learn(saved, st, seq, condition=="no_pick")
        for i, vals in enumerate(trajectory,1):
            stats.add(condition, name, i, vals)
        stats.add(condition, name, "avg", average(trajectory), keep=True)
    return saved


def day(pair, condition, stats, steps):
    a,b = [q.run(steps) for q in pair]
    acts = a[:,:,5], b[:,:,5]
    any_free = (acts[0] <= 10).any(1)
    first = (acts[0] <= 10).argmax(1)
    np.testing.assert_array_equal(first, (acts[1] <= 10).argmax(1))
    if steps == DAY:
        assert any_free.all()
    disagree = acts[0]!=acts[1]
    first_diff = disagree[np.arange(len(a)), first] & any_free
    stats.add(condition, "day", steps, dict(any_diff=disagree.any(1), act_diff=disagree.mean(1),
              first_diff=first_diff, free=any_free, survived_both=(a[:,-1,-1]*b[:,-1,-1])), keep=True)


def main(pilot):
    info = sources()
    info["check"] = self_check(load(TRAIN, "stable"))
    print("kernel", info["check"], flush=True)
    stats = Results()
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed, 8 if pilot else 256)
        stats.start(p)
        for condition in CONDITIONS:
            saved = controlled(p, condition, stats)
            if condition in ("wood", "wait"):
                day(saved, condition, stats, 18 if pilot else DAY)
            print(seed, condition, round(perf_counter()-start, 2), flush=True)
    if not pilot:
        write("effects", stats.stats)
        keys = dict.fromkeys(k for row in stats.paired for k in row)
        write("individual", [{**keys, **row} for row in stats.paired])
        dump("checks", info)
    else:
        for d in stats.stats:
            if (d["probe"],d["step"]) in [("home",4),("learn_M","avg")] and d["metric"] in ("choice","predict"):
                print(d["condition"], d["probe"], d["metric"], "%.7g"%d["mean"])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: overwrite.py [--pilot]")
    main(bool(sys.argv[1:]))
