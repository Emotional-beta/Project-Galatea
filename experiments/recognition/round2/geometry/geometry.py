"""python -B geometry.py --pilot | python -B geometry.py 38127 38157"""
from copy import copy, deepcopy
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from recognize import ARMS, DAY, G, PATCH, RAW, REACH, Meadow, bench, boundaries, np

TESTS = (("-++", "-+-+", "--++", 4), ("+-+", "--++", "-+-+", 4),
         ("+--", "+--+", "-+-+", 2), ("-++", "-+-+", "+--+", 2))
POSITIONS = (G.index[-9, -10], G.index[9, 8], G.index[-16, -17])


def encode(s):
    return np.array([1 if c == "+" else -1 for c in s])


def at(q, garden):
    # boundaries reads garden zero. Give it a read-only view of the intended garden.
    pos = POSITIONS[garden]
    assert PATCH[pos] == garden and REACH[pos].tolist() == [0, 1]
    q.y.pos[:] = pos
    view = copy(q)
    view.finger = q.finger[:, garden:garden+1].view()
    view.finger.flags.writeable = False
    return view


def touch(q, garden, seq):
    view = at(q, garden)
    n = len(q.ids)
    for symbol in seq:
        lo, hi, _ = boundaries(view)
        q.estate[:, garden, 1] = int(symbol == "+")
        draws = np.column_stack((np.full(n, 1e-8), (lo+hi)/2, np.full(n, .5)))
        action = q.play(np.ones(n, bool), draws)
        assert (action == 10).all() and (q.finger[:, garden, 1, -1] == encode(symbol)[0]).all()
        assert (q.finger[:, :, 2] == 0).all()


def read(q, garden, history):
    view = at(q, garden)
    assert (view.finger[:, 0, 1] == encode(history)).all()
    natural = boundaries(view)[2]
    # Work on a private copy of the walking memory only.
    view.y = copy(q.y)
    view.y.memory = q.y.memory.copy()
    view.y.memory[:, 0, 4, 3] = 0
    fixed = boundaries(view)[2]
    return np.stack((fixed, natural))


def item(p, prefix, zero, signal, factor):
    x = np.r_[0, encode(prefix)]
    assert [1+x@encode(s) for s in (zero, signal)] == [0, factor]
    assert zero.count("+") == signal.count("+") == 2 and zero[-1] == signal[-1]
    q = bench(p)
    gardens = sorted([zero, signal])
    for j, seq in enumerate(gardens):
        touch(q, j, seq)
    touch(q, 2, prefix)
    assert (q.finger[:, 2, 1] == x).all()
    plus, minus = deepcopy(q), deepcopy(q)
    out = []
    for i in (0, 1):
        touch(plus, 2, "+")
        touch(minus, 2, "-" if not i else "+")
        if not i:
            np.testing.assert_array_equal(plus.y.v, minus.y.v)
        out.append(np.stack([read(plus, gardens.index(s), s)-read(minus, gardens.index(s), s)
                             for s in (zero, signal)]))
    return np.stack(out)


def load(seed, pilot):
    if pilot:
        assert seed == 12908
        base = RAW
    else:
        assert seed in (38127, 38157)
        directory = HERE.parent/"generated"/str(seed)
        with (directory/"verified.csv").open(encoding="utf-8-sig") as f:
            approved = [r for r in csv.DictReader(f) if r["stream"] == "original"]
        assert sorted(r["arm"] for r in approved) == sorted(ARMS)
        assert all(int(r["seed"]) == seed and r["alive"] == r["n"] == "256" and
                   int(r["tick"]) == 100*DAY for r in approved)
        base = directory/"original"
    data = []
    for arm in ARMS:
        p = Meadow.load(base/f"end100-{arm}-{seed}.npz")
        assert (p.seed, p.arm, p.tick, p.mode, p.width) == (seed, arm, 100*DAY, "steady", 53)
        if pilot:
            p = p.select(np.arange(8))
        if not data:
            ids = p.ids
            assert len(np.unique(ids)) == len(ids) == (8 if pilot else 256)
        np.testing.assert_array_equal(ids, p.ids)
        assert p.alive.all()
        data.append(np.stack([item(p, *test) for test in TESTS]))
    return np.stack(data, axis=-1)


def report(seed, d):
    n = d.shape[-2]
    rng = np.random.default_rng([20261219, seed])
    w = rng.multinomial(n, np.full(n, 1/n), size=3000)
    w = np.vstack((np.ones(n), w))/n
    for i, (prefix, zero, signal, factor) in enumerate(TESTS):
        for step, walk in np.ndindex(2, 2):
            row = dict(seed=seed, ids=n, prefix=prefix, zero=zero, signal=signal, factor=factor,
                       extra=step, walk=("one", "natural")[walk])
            z, s = d[i, step, :, walk]
            a, b = np.sqrt(w @ (z*z).mean(1)), np.sqrt(w @ (s*s).mean(1))
            for name, value in (("zero_rms", a), ("signal_rms", b), ("gap", b-a)):
                row[name] = value[0]
                row[name+"_low"], row[name+"_high"] = np.percentile(value[1:], [2.5, 97.5])
            for name, value in (("zero", z), ("signal", s)):
                row[name+"_max"] = np.max(abs(value))
                row[name+"_count"] = np.sum(abs(value) > 1e-12)
            row["pass"] = "" if walk else int(a[0] > 1e-6 if step else
                row["zero_max"] < 1e-12 and b[0] > 1e-6 and row["gap_low"] > 0)
            yield row


if __name__ == "__main__":
    assert not sys.flags.optimize
    pilot = sys.argv[1:] == ["--pilot"]
    for seed in ([12908] if pilot else map(int, sys.argv[1:])):
        rows = list(report(seed, load(seed, pilot)))
        print(seed, "failed", sum(r["pass"] == 0 for r in rows), flush=True)
        if not pilot:
            with (HERE/f"geometry-{seed}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

