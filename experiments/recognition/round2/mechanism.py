"""Read the nine original day-100 batches. Run python -B mechanism.py [--pilot]."""
import csv
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recognize import ARMS, DAY, LAST, RAW, TEST, TRAIN, Meadow, bench, boundaries, force, np, probe

SUFFIX = "+-+-"
ALIGN = ("natural", "++-+", "++--")
MODES = ("full", "v", "mu", "frozen", "skip4mu")


def read(q):
    p = boundaries(q)[2]
    # boundaries sets the movement logit to 0 if the last memory slot is 0.
    last = q.y.memory[:, 0, 4, 3]
    old = last.copy()
    last[:] = 0
    fixed = boundaries(q)[2]
    last[:] = old
    return np.stack((p, fixed))


def trace(p, fork, mode, align):
    q = bench(p)
    out = []
    for i, event in enumerate("++-" + fork + SUFFIX, 1):
        restore = ""
        if mode == "skip4mu" and i == 4:
            restore = "mu"
        elif mode in ("frozen", "v", "mu"):
            restore = {"frozen": "muv", "v": "mu", "mu": "v"}[mode]
        old = {k: getattr(q.y, k).copy() for k in restore}
        a, b, _ = boundaries(q)
        action = force(q, (a+b)/2, event == "+")
        assert (action == 10).all() and (q.finger[:, 0, 2] == 0).all()
        assert (q.finger[:, 0, 1, -1] == (1 if event == "+" else -1)).all()
        for k, value in old.items():
            getattr(q.y, k)[:] = value
        if i == 4 and align != "natural":
            q.finger[:, 0, 1] = [1 if c == "+" else -1 for c in align]
        if i >= 4:
            out.append(read(q))
    np.testing.assert_array_equal(q.finger[:, 0, 1], np.tile([1,-1,1,-1], (len(q.ids), 1)))
    return np.stack(out)


def diagnose(p, check):
    d = {m: np.stack([trace(p, "+", m, a) - trace(p, "-", m, a)
                      for a in ALIGN], axis=2) for m in MODES}
    for m in ("v", "frozen", "skip4mu"):
        assert (d[m][:, :, 1:] == 0).all()
    assert (d["frozen"][-1] == 0).all()
    if check:
        for i in (0, 4):
            for frozen in (False, True):
                a, b = [probe(p, "++-"+sign+SUFFIX[:i], frozen) for sign in "+-"]
                np.testing.assert_allclose(d["frozen" if frozen else "full"][i, 0, 0],
                                           a-b, atol=1e-14, rtol=0)
    f = d["full"]
    d["full-v"] = f-d["v"]
    d["full-mu"] = f-d["mu"]
    d["interaction"] = f-d["v"]-d["mu"]+d["frozen"]
    d["full-skip4mu"] = f-d["skip4mu"]
    return d


def load(seed, pilot):
    arms = []
    for arm in ARMS:
        p = Meadow.load(RAW/f"end100-{arm}-{seed}.npz")
        assert (p.seed, p.arm, p.tick, p.mode, p.width) == (seed, arm, 100*DAY, "steady", 53)
        if pilot:
            p = p.select(np.arange(8))
        if not arms:
            ids = p.ids
            assert len(ids) == len(np.unique(ids))
        np.testing.assert_array_equal(p.ids, ids)
        assert p.alive.all()
        arms.append(diagnose(p, not arms))
    return {k: np.stack([a[k] for a in arms], axis=-1) for k in arms[0]}


def results(group, batches, reps):
    # Common bootstrap multiplicities for every intervention. Each row preserves
    # batch sizes and keeps all three childhood branches of an identity together.
    rng = np.random.default_rng(20261219)
    sizes = [b["full"].shape[-2] for b in batches]
    n = sum(sizes)
    w = np.concatenate([rng.multinomial(k, np.full(k, 1/k), size=reps) for k in sizes], axis=1)
    w = np.vstack((np.ones(n), w))/n
    data = {k: np.concatenate([b[k] for b in batches], axis=-2) for k in batches[0]}
    for i, walk, align in np.ndindex(5, 2, 3):
        y = data["full"][i, walk, align]
        for k, array in data.items():
            x = array[i, walk, align]
            xx, yy, xy, mx, my = (
                w @ np.stack([z.mean(1) for z in (x*x,y*y,x*y,x,y)], axis=1)).T
            rms = np.sqrt(xx)
            low, high = np.percentile(rms[1:], [2.5, 97.5])
            row = dict(group=group, ids=n, suffix_steps=i, walk=("original","one")[walk],
                       align=ALIGN[align], term=k, mean=mx[0], rms=rms[0], rms_low=low, rms_high=high,
                       r="", r_low="", r_high="")
            if x.std() and y.std():
                r = (xy-mx*my)/np.sqrt((xx-mx**2)*(yy-my**2))
                lo, hi = np.percentile(r[1:], [2.5,97.5])
                row.update(r=r[0], r_low=lo, r_high=hi)
            yield row


if __name__ == "__main__":
    assert not sys.flags.optimize
    pilot = "--pilot" in sys.argv
    start = perf_counter()
    rows = []
    for label, seeds in (("three", TRAIN), ("six", TEST+LAST)):
        parts = [load(s, pilot) for s in (seeds[:1] if pilot else seeds)]
        rows.extend(results(label, parts, 30 if pilot else 3000))
        print(label, rows[-1]["ids"], round(perf_counter()-start, 2), "seconds cumulative", flush=True)
        if pilot:
            break
    if not pilot:
        with (HERE/"mechanism.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
