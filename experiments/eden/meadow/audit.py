"""Read-only 002-F archive checks. Run python audit.py [seed ...]."""
import sys

from meadow import BASE, CFG, DAY, LENGTH, RAW, SEEDS, Meadow, grid, habitat, initial, key, np

equal = np.testing.assert_array_equal


def before(start, series):
    return np.concatenate((start[:, None], series[:, :-1]), axis=1)


def body(p, q, z):
    assert np.isfinite(z).all() and (z[..., 15] == 1).all()
    act = z[..., 5].astype(int)
    equal(act, z[..., 5])
    assert (act >= 0).all() and (act <= 15).all()
    assert (z[..., 3:5] == p.y.bin[:, None]).all()
    assert (z[..., 10:12] == p.tree[:, None]).all()
    pos = z[..., 0].astype(int)
    equal(pos, z[..., 0])
    assert (pos >= 0).all() and (pos < p.width**2).all()
    prev = before(p.y.pos, pos)
    g = grid(p.width)
    move = act < 4
    equal(pos[move], g.D[prev[move], act[move]])
    still = (act >= 4) & (act < 14)
    equal(pos[still], prev[still])
    for a in (11, 14):
        r, t = np.where((act == a) | (act == a+1))
        goal = p.tree[r, act[r, t]-a]
        if a == 11:
            equal(pos[r, t], goal)
        else:
            def distance(x):
                return abs(g.X[x]-g.X[goal])+abs(g.Y[x]-g.Y[goal])
            equal(distance(pos[r, t]), np.maximum(distance(prev[r, t])-p.stride, 0))

    eat = (act == 11) | (act == 12)
    meal = np.where(eat, np.where(act == 11+p.first[:, None], 28, 4), 0)
    gain = np.concatenate((p.calories, meal), axis=1)
    equal(z[..., 12], gain[:, :-2])
    equal(q.calories, gain[:, -2:])
    energy = z[..., 6]
    assert (energy > 0).all()
    equal(energy, np.minimum(before(p.y.energy, energy)+z[..., 12]-p.burn, 96))
    pressure = z[..., 7]
    old = before(100*p.s, pressure).astype(float)
    nap = act == 13
    expected = np.where(nap, old*np.exp(-1/(6*p.sleep_tau)), 100-(100-old)*np.exp(-1/96))
    np.testing.assert_allclose(pressure, expected, atol=1e-5, rtol=0)
    equal(q.asleep, nap[:, -1])
    equal(q.sleep_onset, p.sleep_onset+(nap & ~before(p.asleep, nap)).sum(1))
    equal(q.y.at, p.y.at+600*LENGTH)
    equal(q.y.diet, p.y.diet+eat.sum(1))
    equal(q.totalgain, p.totalgain+z[..., 12].sum(1))
    equal(q.spent, p.spent+p.burn*LENGTH)
    equal(q.y.energy, q.startE+q.totalgain-q.spill-q.spent)
    supply = (p.tick+np.arange(LENGTH)-p.shift) % 24 == 0
    for k in range(2):
        stock = z[..., 8+k]
        equal(stock, np.minimum(3, before(p.stock[:, k], stock)+supply)-(act == 11+k))
        assert (stock >= 0).all()
    equal(z[:, -1, :5], np.column_stack((q.y.pos, q.y.obj, q.y.bin)))
    equal(z[:, -1, 6:12], np.column_stack((q.y.energy, q.s*100, q.stock, q.tree)).astype('f'))
    return act, prev


def choices(p, z, note, act, prev):
    # Rebuild the reach table from Manhattan distances, independent of Meadow.play.
    g = grid(p.width)
    centers = np.array(CFG['centers'])
    objects = (centers[:, None]+CFG['offsets']).reshape(-1, 2)
    cell, item = np.where(abs(g.X[:, None]-objects[:, 0])+abs(g.Y[:, None]-objects[:, 1]) <= 1)
    site = np.full(p.width**2, -1)
    site[cell] = item//4
    equal(site[cell], item//4)
    slots = np.full((p.width**2, 2), -1)
    slots[cell, np.r_[False, cell[1:] == cell[:-1]].astype(int)] = item % 4
    obj = z[..., 1:3].astype(int)
    equal(obj, z[..., 1:3])
    assert (obj >= -1).all() and (obj < p.width**2).all()
    old = before(p.y.obj, obj)
    r, t = np.where((act <= 10) & (site[prev] >= 0) & (old >= 0).all(2))
    here = prev[r, t]
    obstacle = np.column_stack((old[r, t], p.y.bin[r]))
    clear = (abs(g.X[here, None]-g.X[obstacle])+abs(g.Y[here, None]-g.Y[obstacle]) > 1).all(1)
    r, t, here = r[clear], t[clear], here[clear]
    available = slots[here]
    expected = np.full_like(note[..., :3], -1)
    expected[r, t, 0] = site[here]
    kinds = p.layout[r[:, None], available]
    expected[r, t, 1:3] = np.where(available >= 0, kinds, -1)
    equal(note[..., :3], expected)
    equal(obj[r, t], old[r, t])
    assert ((act[r, t] < 4) | (act[r, t] == 10)).all()
    touch = note[..., 3] != -1
    assert (note[..., 4][~touch] == -1).all()
    r, t = np.where(touch)
    chosen = note[r, t, 3]
    assert (chosen >= 0).all() and (act[r, t] == 10).all()
    assert (note[r, t, 1:3] == chosen[:, None]).any(1).all()
    return r, t


def courtyard(p, q, state, note, r, t, weather):
    # Each transition starts from the preceding saved frame. Apply weather
    # to all four gardens before resolving the one possible hand action.
    clock = p.tick-BASE+np.arange(LENGTH)
    sky = weather[clock]
    expected = before(p.estate.astype('u1'), state)
    flower, water, bell, stones = np.moveaxis(expected, -1, 0)
    half = clock % 3 == 0
    water[:, half] %= 10
    chord = 4+(clock[half, None]//3+np.arange(4)) % 3
    bell[:, half] = np.where(sky[half, None] == 2, chord, 0)
    rain = (clock % 12 == 0) & (sky == 1)
    water[:, rain] = np.minimum(4, water[:, rain]+1)
    flower[:, rain] = flower[:, rain] % 10+10
    grow = (clock > 0) & (clock % 72 == 0)
    flower[:, grow] = np.array([0,1,2,3,5,0,-1,-1,-1,-1,0,2,3,4,5,0])[flower[:, grow]]
    patch = note[r, t, 0]
    kind = note[r, t, 3]
    which = r, t, patch, kind
    old = expected[which]
    for k in range(4):
        mask = kind == k
        idx = r[mask], t[mask], patch[mask]
        value = old[mask]
        if k == 0:
            phase = value % 10
            flower[idx] = np.where((phase == 0) | (phase == 5), value-phase+1, phase+10)
        elif k == 1:
            release = value % 10 > 0
            water[idx] = np.where(release, value % 10+9, value)
            flower[idx] = np.where(release, flower[idx] % 10+10, flower[idx])
        elif k == 2:
            bell[idx] = value % 3+1
        else:
            pattern = (value//8+clock[t[mask]]//6+sky[t[mask]]) % 4
            stones[idx] = np.where(value % 8 == 0, 8*pattern+1, value+1)
    equal(expected, state)
    equal(q.estate, state[:, -1])
    changed = expected[which] != old
    equal(note[r, t, 4], changed)
    # Reconstruct each activity's four most recent sensory outcomes.
    history = p.finger.reshape(-1, 4)
    groups = np.r_[np.repeat(np.arange(len(history)), 4), (r*4+patch)*4+kind]
    values = np.r_[history.ravel(), np.where(changed, 1, -1)]
    order = np.argsort(groups, kind='stable')
    ends = np.bincount(groups).cumsum()
    equal(q.finger.reshape(-1, 4), values[order[ends[:, None]+np.arange(-4, 0)]])


def branch(seed, arm, name, p, weather):
    token = key(seed, arm)
    end = {'early':'end100', 'keep':'end114', 'swap':'swap114'}[name]
    q = Meadow.load(RAW/f'{end}-{token}')
    n = len(p.ids)
    assert p.tick == (86 if name == 'early' else 100)*DAY
    assert q.tick == p.tick+LENGTH
    for save in (p, q):
        assert (save.seed, save.arm, save.mode, save.burn) == (seed, arm, 'steady', .5)
        assert save.width == (53 if name == 'early' else 61)
        assert save.alive.all() and (save.death == -1).all()
        assert len(np.unique(save.ids)) == n
        assert save.finger.shape == (n, 4, 4, 4) and save.estate.shape == (n, 4, 4)
        for obj in (save, save.y):
            for field, value in vars(obj).items():
                if isinstance(value, np.ndarray) and value.dtype.kind == 'f':
                    assert np.isfinite(value).all(), field
    for field in ('ids', 'first', 'tree', 'layout', 'stride', 'shift', 'sleep_tau'):
        equal(getattr(p, field), getattr(q, field))
    with np.load(RAW/f'{name}-{token}') as data:
        equal(data['ids'], p.ids)
        equal(data['layout'], p.layout)
        equal(data['start'], p.y.pos)
        equal(data['first'], p.tick-BASE)
        z, note, state = (data[k] for k in ('trace', 'note', 'state'))
    assert z.shape == (n, LENGTH, 16) and note.shape == (n, LENGTH, 5)
    assert state.shape == (n, LENGTH, 4, 4)
    act, prev = body(p, q, z)
    r, t = choices(p, z, note, act, prev)
    courtyard(p, q, state, note, r, t, weather)
    if name != 'early':
        rows = np.unique([0, n//2, n-1, np.argmax((note[:, :DAY, 3] >= 0).sum(1))])
        sample = p.select(rows)
        sample.log = np.full((len(rows), DAY, 5), -1, 'i1')
        sample.scene = np.empty((len(rows), DAY, 4, 4), 'u1')
        sample.record_start = sample.tick
        equal(sample.run(DAY), z[rows, :DAY])
        equal(sample.log, note[rows, :DAY])
        equal(sample.scene, state[rows, :DAY])
        q.run(1)
        assert q.tick == 114*DAY+1 and q.alive.all()
    return len(r)


def audit(seed, weather):
    for arm in CFG['arms']:
        p = initial(seed, arm)
        if arm == CFG['arms'][0]:
            ids, layout = p.ids, p.layout
            equal(layout, [np.random.default_rng([CFG['seed'], seed, int(i), 1]).permutation(4)
                           for i in ids])
        equal(p.ids, ids)
        equal(p.layout, layout)
        assert (np.sort(layout) == np.arange(4)).all()
        assert (p.estate == [0, 2, 0, 0]).all() and not p.finger.any()
        counts = [branch(seed, arm, 'early', p, weather)]
        path = RAW/f'end100-{key(seed, arm)}'
        keep, swap = Meadow.load(path), Meadow.load(path)
        for save in (keep, swap):
            save.expand(61)
        swap.layout = swap.layout[:, [2, 3, 0, 1]]
        for left, right in ((keep, swap), (keep.y, swap.y)):
            for field in vars(left).keys()-{'layout', 'y'}:
                equal(getattr(left, field), getattr(right, field))
        for name, save in (('keep', keep), ('swap', swap)):
            counts.append(branch(seed, arm, name, save, weather))
        print(seed, arm, len(ids), 'touches early/keep/swap', *counts, flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run audit.py without -O')
    sky = np.array(list(habitat._SKY), int)
    assert len(sky) == 42 and DAY == 144 and LENGTH == 14*DAY
    ticks = np.arange(2*LENGTH+1)
    weather = sky[(ticks//24+ticks//(7*DAY)) % 42]
    equal(weather, [habitat.weather_at(int(t)) for t in ticks])
    for seed in list(map(int, sys.argv[1:])) or SEEDS:
        audit(seed, weather)
