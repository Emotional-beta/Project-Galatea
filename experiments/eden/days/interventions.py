"""Paired first decisions from day-seven survivors. Never advance or rewrite a life."""
import csv
from copy import deepcopy

import numpy as np
from daylife import ARMS, DAY, OUT, Days, readout


def comparisons(base, draw):
    """Mutate only cloned inputs. All branches see the same draw and stock snapshot."""
    r = base.y.r
    high = base.fertile()
    low = 1-high

    def scene(energy=40, pressure=.25, hour=15, distance=1, only=False):
        p = deepcopy(base)
        p.y.energy[:] = energy
        p.y.pos[:] = 12
        p.s[:] = pressure
        p.asleep[:] = False
        p.tick = 7*DAY + 6*((hour-8) % 24)
        p.stock[:] = 1
        p.tree[:] = [11, 13]
        p.pending[:] = -1
        p.expected[:] = 0
        p.calories[:] = 0
        p.interval[:] = 0
        if only:
            p.stock[r, low] = 0
            p.tree[r, high] = {0:12, 1:7, 4:0}[distance]
        return p

    def compare(label, a, b):
        acts = []
        for p in (a, b):
            act, direction = p.decide(draw)
            assert np.all(np.isin(act, [-1,11,12,13,14,15]))
            eats = np.isin(act, [11,12])
            walks = np.isin(act, [14,15])
            seeks = eats | walks
            rich = (act == 11+high) | (act == 14+high)
            acts.append(dict(food=seeks, eat=eats, walk=walks, rich=rich,
                             sleep=act==13, free=act==-1, action=act,
                             direction=np.where(walks, direction, -1)))
        yield label, acts[0], acts[1]

    yield from compare("energy", scene(68), scene(40))
    yield from compare("phase", scene(55,.70), scene(55,.70,3))
    a, b = scene(55,.70), scene(55,.70,3)
    a.mode = b.mode = "pressure"
    yield from compare("no_phase", a, b)
    yield from compare("fatigue", scene(40,.25), scene(40,.97))
    yield from compare("near_limit", scene(40,.93), scene(40,.94))
    yield from compare("near_limit_more", scene(40,.94), scene(40,.95))
    yield from compare("conflict", scene(40,.97), scene(24,.97))
    yield from compare("distance", scene(40,.92,only=True), scene(40,.92,distance=4,only=True))
    yield from compare("hunger_far", scene(40,.92,distance=4,only=True),
                       scene(24,.92,distance=4,only=True))
    a = scene(24,.92,distance=4,only=True)
    b = deepcopy(a)
    b.seen[:,2] = 0  # north is required for 12 -> 0
    yield from compare("unknown_direction", a, b)
    b = deepcopy(a)
    b.stock[:] = 0
    yield from compare("out_of_stock", a, b)

    def bite(item):
        p = scene(48,distance=0,only=True)
        p.lastbite[:] = p.tick-1
        if item is not None:
            p.pending[:,1] = item
            p.expected[:,1] = p.belief[r,item]
            p.calories[:,1] = np.where(item == high,28.,4.)
            p.interval[:,1] = 24
        return p

    yield from compare("recent_rich", bite(None), bite(high))
    yield from compare("recent_poor", bite(None), bite(low))
    a = bite(high)
    b = deepcopy(a)
    b.mode = "forget"
    yield from compare("forget_expected", a, b)
    b = deepcopy(a)
    b.calories[:,1] = 4.
    yield from compare("hidden_gain", a, b)

    a = scene()
    b = deepcopy(a)
    b.belief[:] = 18.
    yield from compare("neutral", b, a)
    b = deepcopy(a)
    rng = np.random.default_rng([14408, base.seed])
    order = rng.permutation(len(r))
    donor = np.empty_like(order)
    donor[order] = np.roll(order,1)
    b.brain[:] = b.brain[donor]
    b.belief[:] = readout(b.brain)
    yield from compare("other_history", b, a)
    b = deepcopy(a)
    b.belief[:] = b.belief[:,::-1].copy()
    yield from compare("swap_prediction", a, b)


def measure(arm):
    p = Days.load(OUT/f"day7-gru-{arm}-12908.npz")
    assert p.tick == 7*DAY and p.mode == "gru"
    base = p.select(np.flatnonzero(p.alive))
    assert (base.seen > 0).all()
    np.testing.assert_array_equal(readout(base.brain),base.belief)
    n = len(base.ids)
    draw = base.draws().copy()
    rows, people = [], []
    for name, a, b in comparisons(base, draw):
        changed = (a["action"]!=b["action"]) | (a["direction"]!=b["direction"])
        if name in ("hidden_gain", "no_phase"):
            assert not changed.any()
        for key in ("food","eat","walk","rich","sleep","free"):
            diff = 100*(b[key].astype(float)-a[key])
            mid = diff.mean()
            width = 1.96*diff.std(ddof=1)/np.sqrt(n)
            rows.append(dict(arm=arm, probe=name, metric=key, total=len(p.ids), n=n,
                             a=a[key].sum(), b=b[key].sum(), changed=changed.sum(),
                             diff=round(mid,3), lo=round(mid-width,3), hi=round(mid+width,3)))
        for i, island in enumerate(base.ids):
            people.append(dict(arm=arm, island=island, probe=name, high=base.fertile()[i],
                               guess_a=base.belief[i,0], guess_b=base.belief[i,1],
                               act_a=a["action"][i], act_b=b["action"][i],
                               dir_a=a["direction"][i], dir_b=b["direction"][i]))
    return rows, people


if __name__ == "__main__":
    summary, personal = [], []
    for arm in ARMS:
        stats, detail = measure(arm)
        summary.extend(stats)
        personal.extend(detail)
    for name, rows in (("probes",summary),("probes-individual",personal)):
        with (OUT/f"{name}.csv").open("w", encoding="utf-8",newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

