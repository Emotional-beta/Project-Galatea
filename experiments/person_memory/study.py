"""PM01, NumPy only. Run with python -B study.py [--pilot]."""
import sys
import os
sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import hashlib
import json
from pathlib import Path
from copy import deepcopy
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
EDEN = HERE.parent / "eden"
sys.path.insert(0, str(EDEN / "days"))
from daylife import Days, DAY, ARMS, readout, compare_future, weights, future_weights
from pack import pack, restore, RECORD_BYTES, FIELD_BYTES

TRAIN = 12908
TEST = (15311, 12307)
METHODS = ("ref", "packed", "fp16", "int8", "sign", "two", "one", "output", "blank", "swap")
SOURCE = EDEN / "wishes/natural/results"
HASHES = {k: v for v, k in (line.split("  ") for line in
          (EDEN / "days/baseline/SHA256SUMS").read_text().splitlines())}


def check(path):
    data = path.read_bytes()
    if path.suffix == ".py":
        data = data.replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == HASHES[path.relative_to(EDEN).as_posix()]


def load(seed, arm):
    path = SOURCE / f"end-{arm}-{seed}.npz"
    check(path)
    p = Days.load(path)
    assert (p.seed, p.arm, p.tick, p.mode, p.schedule, p.retuned) == (
        seed, arm, 44*DAY, "steady", "bothPause", True)
    assert p.alive.all() and (p.pending == -1).all() and not p.expected.any()
    np.testing.assert_array_equal(p.belief, readout(p.brain))
    return p


def feed(p, old, rich):
    n = len(p.ids)
    p.digest(np.ones(n, bool), old, np.full(n, 28. if rich else 4.), np.full(n, 24))


def saves(p):
    q = deepcopy(p)
    feed(q, p.first, False)
    return p, q


def group(g, two):
    return g.argmax(1) + (2*(g.max(1) >= 24) if two else 0)


def fit():
    paths = [q for a in ARMS for q in saves(load(TRAIN, a))]
    h = np.vstack([p.brain for p in paths])
    g = np.vstack([p.belief for p in paths])
    books, sizes = {}, {}
    for name in ("one", "two"):
        code = group(g, name == "two")
        size = 2 if name == "one" else 4
        sizes[name] = np.bincount(code, minlength=size).tolist()
        books[name] = np.stack([h[code == i].mean(0) if (code == i).any()
                                else books["one"][i % 2] for i in range(size)])
    return books, sizes


def recover(p, name, books):
    q = deepcopy(p)
    h = p.brain
    if name == "ref":
        return q
    if name == "packed":
        data = [pack(p, i) for i in range(len(p.ids))]
        restore(q, data)
        return q
    if name == "fp16":
        q.brain[:] = h.astype("f2")
    elif name == "int8":
        assert np.abs(h).max() <= 1
        q.brain[:] = np.rint(h*127).astype("i1").astype("f")/127
    elif name == "sign":
        q.brain[:] = np.where(h >= 0, 1, -1)
    elif name in books:
        q.brain[:] = books[name][group(p.belief, name == "two")]
    elif name in ("output", "blank"):
        q.brain.fill(0)
        if name == "blank":
            q.belief.fill(18)
        return q
    elif name == "swap":
        for color in range(2):
            idx = np.flatnonzero(p.belief.argmax(1) == color)
            assert len(idx) != 1
            q.brain[idx] = h[np.roll(idx, 1)]
    else:
        raise KeyError(name)
    q.belief[:] = readout(q.brain)
    return q


# Cache the common sleep threshold and six meal values, using the original network.
ENERGY = np.tile(np.arange(24., 73., 2), 2)
PRESSURE = np.repeat([.25, .92], 25)
AT = 44*DAY + 42
FOCUS = 8
BINS = np.array([0, 4, 12, 20, 28, 36])
SNOOZE, MEAL = compare_future(AT-12, np.zeros(50, bool), PRESSURE, ENERGY,
                              np.tile(BINS, (50, 1)), half=True)


def policy(g):
    """Integrate two independent uniform score jitters over the choice regions."""
    j = np.clip(np.searchsorted(BINS, g)-1, 0, 4)
    frac = (g-BINS[j])/(BINS[j+1]-BINS[j])
    m = MEAL.T
    scores = (m[j]*(1-frac[..., None]) + m[j+1]*frac[..., None])*.93 - .010
    # In units of one jitter width, each score spans [lo,lo+1].
    lo = scores/.004 - .5
    floor = np.maximum(0., SNOOZE)/.004
    def wins(a, b):
        # Integrate clip(x-b,0,1) from max(a,floor) to a+1.
        left = np.clip(floor-a, 0., 1.)
        x = a-b
        start = np.clip(x+left, 0., 1.)
        end = np.clip(x+1, 0., 1.)
        return .5*(end**2-start**2) + np.clip(x, 0., 1-left)
    a, b = lo[:, 0], lo[:, 1]
    pa, pb = wins(a, b), wins(b, a)
    return np.stack((pa, pb, np.maximum(0, 1-pa-pb)), axis=-1)


def standard(q, idx):
    q.tick = AT
    q.y.energy[:] = ENERGY[idx]
    q.s[:] = PRESSURE[idx]
    q.asleep.fill(False)
    q.y.pos.fill(12)
    q.y.obj[:] = [6, 8]
    q.tree[:] = [11, 13]
    q.stock.fill(1)
    q.seen.fill(1)
    q.expected.fill(0)
    return q


def guards(p):
    # Midpoint quadrature via actual Days.decide, including a near-tie and a sleep boundary.
    n = 64
    u, v = np.meshgrid((np.arange(n)+.5)/n, (np.arange(n)+.5)/n)
    draws = np.full((n*n, 8), .5)
    draws[:, 0], draws[:, 1] = u.ravel(), v.ravel()
    q = deepcopy(p)
    for obj in (q, q.y):
        for k, arr in vars(obj).items():
            if isinstance(arr, np.ndarray):
                setattr(obj, k, np.repeat(arr[:1], len(draws), axis=0))
    q.y.r = np.arange(len(draws))
    errors = []
    for g in ([18.,18.], [27.,4.], [4.2,26.9], [12.,12.1], p.belief[0]):
        q.belief[:] = g
        probs = policy(np.array([g], float))[0]
        for i in (0, FOCUS, 15, 18, 24, 25, 33, 41, 49,
                  int(probs.max(1).argmin())):
            a = standard(q, i).decide(draws)[0]
            assert np.isin(a, [-1, 13, 14, 15]).all()
            freq = np.array([(a == 14).mean(), (a == 15).mean(), (a < 14).mean()])
            errors.append(np.abs(freq-probs[i]).max())
    assert max(errors) <= 2/n
    # Waiting with no digestion events, same scene on return.
    q = standard(deepcopy(p), FOCUS)
    draw = np.full((len(p.ids), 8), .5)
    initial = q.decide(draw)[0]
    q.tick += 7*DAY
    np.testing.assert_array_equal(initial, q.decide(draw)[0])
    # Negative control: no personal identifier, hidden-world or dormant count input.
    q.first ^= 1
    q.ids[:] = -1
    q.seed = -1
    q.count.fill(700)
    q.local.fill(8)
    q.calories.fill(28)
    np.testing.assert_array_equal(initial, q.decide(draw)[0])
    r = deepcopy(p)
    for z in (r, q):
        feed(z, p.first, False)
    np.testing.assert_array_equal(q.brain, r.brain)
    return float(max(errors))


def probe(p, method, books, reversal):
    q = recover(p, method, books)
    g = [q.belief.copy()]
    for t in range(8):
        old = t % 2 == 0
        feed(q, p.first if old else 1-p.first, old != (reversal and t < 4))
        g.append(q.belief.copy())
    g = np.stack(g)
    probs = policy(g.reshape(-1, 2)).reshape(9, len(p.ids), 50, 3)
    assert np.allclose(probs.sum(-1), 1) and probs.min() >= 0
    return g, probs


def compare(p, method, books, rev, ref):
    g, prob = probe(p, method, books, rev) if method != "ref" else ref
    g0, p0 = ref
    tv = .5*np.abs(prob-p0).sum(-1).mean(-1)
    same = prob[:, :, FOCUS].argmax(-1) == p0[:, :, FOCUS].argmax(-1)
    if method == "packed":
        np.testing.assert_array_equal(g, g0)
    if method == "output":
        assert not tv[0].any()
    r = np.arange(len(p.ids))
    return dict(tv=tv, same=same, mae=np.abs(g-g0).mean(-1),
                choose_new=prob[:, r, FOCUS, 1-p.first],
                predict_old=g[:, r, p.first], predict_new=g[:, r, 1-p.first])


def live(p, books, steps, methods=("ref", "packed", "one", "output", "int8"), decoder=recover):
    results = {}
    for name in methods:
        q = decoder(p, name, books)
        q.first ^= 1
        trace = q.run(steps)
        act = trace[:, :, 5]
        if name == "ref":
            base, original = trace, q
        if name == "packed":
            np.testing.assert_array_equal(trace, base)
            for i in range(len(p.ids)):
                assert pack(q, i) == pack(original, i)
        ate = act == (11+q.first[:, None])
        first = np.where(ate.any(1), ate.argmax(1)+1, steps+1)
        if name == "ref":
            ref_first = first
        results[name] = dict(any_diff=(act != base[:, :, 5]).any(1),
                             act_diff=(act != base[:, :, 5]).mean(1),
                             ate_new=ate.any(1), first_capped=first,
                             timing_diff=(first != ref_first), alive=q.alive.copy())
    return results


def bootstrap(x, boot):
    lo, hi = np.quantile(x[boot].mean(1), [.025, .975])
    return x.mean(), lo, hi, np.quantile(x, .95), x.max()


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(books):
    summary, trajectory, daily, individuals = [], [], [], []
    for seed in TEST:
        ps = [load(seed, a) for a in ARMS]
        ids = ps[0].ids
        assert len(np.unique(ids)) == len(ids) == 256
        for p in ps:
            np.testing.assert_array_equal(p.ids, ids)
        boot = np.random.default_rng([321, seed]).integers(256, size=(2000, 256))
        for stage, paths in enumerate(zip(*(saves(p) for p in ps))):
            for rev in (True, False):
                refs = [probe(p, "ref", books, rev) for p in paths]
                for method in METHODS:
                    rows = [compare(p, method, books, rev, ref) for p, ref in zip(paths, refs)]
                    m = {k: np.mean([item[k] for item in rows], 0) for k in rows[0]}
                    key = dict(seed=seed, stage=stage, reversal=int(rev), method=method)
                    for t in range(9):
                        trajectory.append(dict(**key, t=t, **{k: v[t].mean() for k,v in m.items()}))
                    for phase, sl in (("start", slice(1)), ("early", slice(1,5)), ("late", slice(5,9))):
                        x = m["tv"][sl].mean(0)
                        avg, lo, hi, p95, worst = bootstrap(x, boot)
                        summary.append(dict(**key, phase=phase, tv=avg, lo=lo, hi=hi,
                                            p95=p95, worst=worst, same=m["same"][sl].mean(),
                                            mae=m["mae"][sl].mean()))
                    if rev:
                        for i, island in enumerate(ids):
                            individuals.append(dict(seed=seed, island=island, stage=stage, method=method,
                                start=m["tv"][0,i], early=m["tv"][1:5,i].mean(), late=m["tv"][5:,i].mean()))
        print(seed, "controlled OK", flush=True)
        data = [live(p, books, DAY) for p in ps]
        for name in data[0]:
            for metric in data[0][name]:
                x = np.mean([arm[name][metric] for arm in data], 0)
                avg, lo, hi, _, _ = bootstrap(x, boot)
                daily.append(dict(seed=seed, method=name, metric=metric, mean=avg, lo=lo, hi=hi))
        print(seed, "autonomous OK", flush=True)
    for name, rows in dict(summary=summary, trajectory=trajectory, daily=daily, paired=individuals).items():
        write(name, rows)


def inventory(books, sizes, err):
    fields = dict(world="stock tree first yard_pos yard_bin yard_obj",
                  body="alive s asleep calories yard_energy",
                  learned="brain belief seen routine yard_m yard_u yard_v yard_memory",
                  pending="pending expected interval lastbite",
                  id="ids", scratch="yard_hist yard_r",
                  accounting="spent death count local spill totalgain startE startAt sleep_onset yard_at yard_diet")
    info = {}
    for seed in (12301, TRAIN, *TEST):
        path = SOURCE / f"end-stable-{seed}.npz"
        check(path)
        with np.load(path) as z:
            n = len(z["ids"])
            scalar = {k: v.nbytes for k,v in z.items() if not v.ndim}
            arrays = {k: v.nbytes//n for k,v in z.items() if v.ndim}
            by = {cat: sum(arrays[k] for k in keys.split()) for cat, keys in fields.items()}
            assert sorted(" ".join(fields.values()).split()) == sorted(arrays)
            info[seed] = dict(n=n, file=path.stat().st_size, metadata=sum(scalar.values()),
                              per_row=sum(by.values()), groups=by)
    memory = dict(python=sys.version.split()[0], numpy=np.__version__, stable=info,
                  fields=arrays, metadata=scalar, packed=FIELD_BYTES, record=RECORD_BYTES,
                  shared={k:sum(a.nbytes for a in w.values()) for k,w in
                          (("diet", weights()), ("future", future_weights(True)))},
                  codebooks={k:v.nbytes for k,v in books.items()}, training_counts=sizes,
                  max_quadrature_error=err)
    (OUT / "storage.json").write_text(json.dumps(memory, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    for file in ("daylife.py", "results/diet.npz", "results/half-future.npz"):
        check(EDEN / "days" / file)
    books, sizes = fit()
    sample = load(TRAIN, "stable").select(np.arange(16))
    err = guards(sample)
    print("grid check", err, flush=True)
    start = perf_counter()
    if sys.argv[1:] == ["--pilot"]:
        ref = probe(sample, "ref", books, True)
        for method in METHODS:
            compare(sample, method, books, True, ref)
        live(sample, books, 24)
    elif not sys.argv[1:]:
        OUT.mkdir(exist_ok=True)
        inventory(books, sizes, err)
        run(books)
    else:
        raise SystemExit("usage: study.py [--pilot]")
    print("seconds", round(perf_counter()-start, 3))
