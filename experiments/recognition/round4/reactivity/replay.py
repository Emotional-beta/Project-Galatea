"""Run python -B replay.py pilot, then python -B replay.py full."""
from pathlib import Path
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"round2"), str(ROOT/"round3")]
import people as design
from assay import start, menu, apply, touch, sources, first, meadow, Meadow, ARMS, TRAIN, np

TEST = (38183, 38201)
ROUTE = design.fixed_design()
DAY = meadow.DAY


def transfer(dst, src):
    for k in ("m", "u", "v"):
        getattr(dst.y, k)[:] = getattr(src.y, k)


def prepare(q, j):
    q.finger.fill(0)
    q.estate.fill(0)
    a, b, last, _ = design.QUESTIONS[j]
    parts = ((1, a), (0, b))
    for tool, seq in (parts if last == -1 else parts[::-1]):
        for c in seq:
            touch(q, tool, c)
    return menu(q)


def interview(p, u, forced=False, check=False):
    q = start(p)
    q.log = np.full((len(u), 1, 5), -1, dtype="i1")
    q.record_start = q.tick
    for t, j in enumerate(ROUTE):
        left, cut, prob = prepare(q, j)
        if check and t in (0, 31):
            # Verify both menu boundaries against unmodified policy.
            from assay import verify
            verify(q)
        event = int(t % 2 == 0)
        pick = np.full(len(u), event, bool) if forced else u[:, t] < prob
        if not forced:
            u[:, t] = pick
        q.estate[:, 0, 1] = event
        q.estate[:, 0, 0] = 1 if event else 11
        x = np.where(pick, (left+cut)/2, (cut+1)/2)
        draw = np.column_stack([np.full(len(u), 1e-8), x, np.full(len(u), .5)])
        q.log.fill(-1)
        assert (q.play(np.ones(len(u), bool), draw) == 10).all()
        assert (q.log[:, 0, 3] == pick).all() and (q.log[:, 0, 4] == event).all()
    assert p.tick == q.tick == 86*DAY
    return q


def endpoints(p, check=False):
    base = start(p)
    cols = []
    for pair in design.PREFIXES:
        for prefix in pair:
            q = apply(base, prefix, 1)
            for tail in design.TAILS:
                trial = apply(q, tail, 1)
                prob = menu(trial)[2]
                if check:
                    other = first.probe(p, prefix+tail)
                    np.testing.assert_allclose(prob, other, atol=1e-12, rtol=0)
                cols.append(prob)
    return np.column_stack(cols).reshape(len(p.ids), 2, 2, 4)


def simulate(base, steps, *states):
    p = base.select(np.arange(len(base.ids)))
    for src in states:
        transfer(p, src)
    p.log = np.full((len(p.ids), steps, 5), -1, dtype="i1")
    p.record_start = p.tick
    trace = p.run(steps)
    assert p.alive.all() and p.tick == 86*DAY+steps
    note = p.log
    del p.log, p.record_start
    return p, trace, note


def load(seed, arm, pilot=False):
    birth, future, early = sources(seed, arm, "original")
    p = Meadow.load(birth)
    end = Meadow.load(future)
    assert (p.seed, p.arm, p.tick, end.tick) == (seed, arm, 86*DAY, 100*DAY)
    np.testing.assert_array_equal(p.ids, end.ids)
    with np.load(early) as data:
        np.testing.assert_array_equal(p.ids, data["ids"])
        z, note = data["trace"], data["note"]
        p.expand(meadow.CFG["widths"][0])
        p.layout = data["layout"]
        p.estate = meadow.habitat.init(len(p.ids))
        p.finger = np.zeros((len(p.ids), 4, 4, 4))
        np.testing.assert_array_equal(p.y.pos, data["start"])
    if pilot:
        p, end = p.select(np.arange(16)), end.select(np.arange(16))
        z, note = z[:16], note[:16]
    rng = np.random.default_rng([48610, seed, ARMS.index(arm)])
    u = rng.random((len(p.ids), len(ROUTE)))
    return p, end, z, note, u


def stack(states):
    out = states[0].select(np.arange(len(states[0].ids)))
    for dst, parts in ((out, states), (out.y, [s.y for s in states])):
        for k, v in vars(dst).items():
            if isinstance(v, np.ndarray):
                setattr(dst, k, np.concatenate([getattr(x, k) for x in parts]))
            elif k not in ("arm", "y"):
                assert all(getattr(x, k) == v for x in parts)
    out.y.r = np.arange(len(out.ids))
    return out


def batch(seed, pilot=False):
    tic = perf_counter()
    parts = zip(*(load(seed, a, pilot) for a in ARMS))
    p, end, z, note, u = [f(x) for f, x in zip((stack, stack, np.concatenate, np.concatenate, np.concatenate), parts)]
    assert (p.ids.reshape(3, -1) == p.ids[:len(p.ids)//3]).all()
    probs = {j: prepare(start(p), j)[2] for j in np.unique(ROUTE)}
    reset = np.column_stack([probs[j] for j in ROUTE])
    answers = u.copy()
    active = interview(p, answers, check=pilot)
    fixed = interview(p, u, forced=True)
    row = dict(ids=p.ids, reset=reset, reset_answers=u < reset, answers=answers,
               base86=endpoints(p, pilot), base100=endpoints(end, pilot))
    _, orig, log = simulate(p, DAY, active, p)
    np.testing.assert_array_equal(orig, z[:, :DAY])
    np.testing.assert_array_equal(log, note[:, :DAY])
    steps = DAY if pilot else 14*DAY
    ready = perf_counter()
    joined = stack([p, p])
    weights = stack([active, fixed])
    future, logs, diaries = simulate(joined, steps, weights)
    for i, (name, state) in enumerate((("active", active), ("fixed", fixed))):
        q = p.select(np.arange(len(p.ids)))
        transfer(q, state)
        row[name+"86"] = endpoints(q)
        ix = np.arange(len(p.ids))+i*len(p.ids)
        after, trace, diary = future.select(ix), logs[ix], diaries[ix]
        if not pilot:
            row[name+"100"] = endpoints(after)
        diff = (trace[..., 5] != z[:, :steps, 5]) | (diary[..., 3] != note[:, :steps, 3])
        row[name+"split"] = diff.any(1)
        row[name+"fraction"] = diff.mean(1)
    if not pilot:
        np.savez_compressed(HERE/f"{seed}.npz", **row)
    print(seed, len(p.ids), steps, round(ready-tic, 2), round(perf_counter()-tic, 2), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["pilot"]:
        batch(TRAIN[0], True)
    elif sys.argv[1:] == ["full"]:
        for seed in TRAIN + TEST:
            batch(seed)
    elif len(sys.argv) == 2 and int(sys.argv[1]) in TRAIN + TEST:
        batch(int(sys.argv[1]))
    else:
        raise SystemExit("Specify pilot, full, or a single seed")
