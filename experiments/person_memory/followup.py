"""Exploratory follow-up. Run after study.py."""
from study import (np, load, TRAIN, TEST, ARMS, write, DAY, saves, feed, deepcopy,
                   readout, probe, policy, FOCUS, OUT, standard)


def code(g):
    return g.argmax(1) + 2*(g.max(1) >= 30)


def fit30():
    paths = [p for a in ARMS for p in saves(load(TRAIN, a))]
    h = np.vstack([p.brain for p in paths])
    c = code(np.vstack([p.belief for p in paths]))
    assert set(c) == set(range(4))
    return np.stack([h[c == i].mean(0) for i in range(4)])


def tv(x, y):
    return .5*np.abs(x-y).sum(-1).mean(-1)


def bound(seed, chunks):
    # Relax normalized distributions to independent real coordinates.
    x = np.concatenate([p for _, p in chunks])
    group = np.concatenate([i for i, _ in chunks])
    centers = np.stack([x[group == i].mean(0) for i in range(4)])
    weights = np.bincount(group)/len(group)
    scatter = tv(x, centers[group]).mean()
    def cost(sub):
        if len(sub) < 2:
            return 0.
        values = centers[sub]
        # Weighted L1 is minimized at a sample coordinate (weighted median).
        loss = (np.abs(values[:, None]-values[None, :]) *
                weights[sub][None, :, None, None]).sum(1)
        return .5*loss.min(0).sum(1).mean()
    costs = []
    for mask in range(8):
        idx = (mask >> np.arange(4)) & 1
        costs.append(sum(cost(np.flatnonzero(idx == j)) for j in range(2)))
    return dict(seed=seed, relaxed=min(costs), dispersion=scatter,
                lower=min(costs)-scatter, mask=np.argmin(costs),
                color0_tv=tv(centers[0], centers[2]), color1_tv=tv(centers[1], centers[3]))


def delay(p, t):
    q = deepcopy(p)
    n = len(p.ids)
    q.digest(np.ones(n, bool), p.first, np.full(n, 4.), np.full(n, t))
    return q


def main():
    OUT.mkdir(exist_ok=True)
    book = fit30()
    trajectories, bounds, delays = [], [], []
    for seed in TEST:
        chunks = []
        for arm in ARMS:
            p = load(seed, arm)
            short = delay(p, 24)
            long = delay(p, 24+7*DAY)
            np.testing.assert_array_equal(long.brain, delay(p, 48).brain)
            delays.append(dict(seed=seed, arm=arm, tv=tv(policy(short.belief), policy(long.belief)).mean(),
                               mae=np.abs(short.belief-long.belief).mean()))
            twice = deepcopy(short)
            feed(twice, 1-p.first, True)
            for stage, q in enumerate((p, short, twice)):
                _, ref = probe(q, "ref", {}, True)
                if stage < 2:
                    chunks.append((2*stage+q.belief.argmax(1), ref[0]))
                r = deepcopy(q)
                bits = code(q.belief)
                r.brain[:] = book[bits]
                r.belief[:] = readout(r.brain)
                _, rec = probe(r, "ref", {}, True)
                dist = tv(ref, rec)
                ix = np.arange(len(p.ids))
                d = standard(deepcopy(q), FOCUS)
                act = d.decide(np.full((len(ix), 8), .5))[0]
                trajectories.append(dict(seed=seed, arm=arm, stage=stage, bit2=(bits>=2).mean(),
                    start=dist[0].mean(), early=dist[1:5].mean(), late=dist[5:].mean(),
                    free40=(act == -1).mean(), sleep40=(act == 13).mean(),
                    other40=ref[0, :, FOCUS, 2].mean(), other24=ref[0, :, 0, 2].mean(),
                    new24=ref[0, ix, 0, 1-p.first].mean(),
                    new_grid=ref[0, ix, :, 1-p.first].mean(),
                    old_grid=ref[0, ix, :, p.first].mean(),
                    other_grid=ref[0, :, :, 2].mean()))
        bounds.append(bound(seed, chunks))
    write("two30", trajectories)
    write("lower", bounds)
    write("delay", delays)


if __name__ == "__main__":
    main()
