"""Shared PM02 read-only loader, interventions, probes and paired summaries."""
from __future__ import annotations
import sys
from pathlib import Path
from copy import copy, deepcopy
import csv
import hashlib
import json
import platform

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent))
from study import TRAIN, TEST, EDEN, check, load, ARMS, DAY, np
# daylife adds the legacy continuity folder, which has its own replay.py.
sys.path.insert(0, str(HERE))
from kernel import policy, force, predict

PREFIX = {
    "wood": ("RMRMRMRM", "MRMRMRMR"),
    "stone": ("RMMMRRMR", "RMRMMRMR")
}
PRIMARY = (2, 4)
RETEST = (1, 2)
SITE = {4: (11, (10, 14)), 2: (21, (16, 17))}
WASH = "MRRM" * 16
STEPS = (0, 1, 4, 8, 16, 64)


def sources():
    for file in ("daylife.py", "results/diet.npz", "results/half-future.npz"):
        check(EDEN / "days" / file)
    files = [EDEN / path for path in ("days/daylife.py", "purpose/yard.py", "purpose/touch.py")]
    return dict(python=platform.python_version(), numpy=np.__version__,
                arms=ARMS, holdout=TEST, hashes={str(p.relative_to(EDEN).as_posix()):
                hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files})


def cohort(seed, n=256):
    return stack([load(seed, arm) for arm in ARMS], n)


def stack(arms, n=256):
    """Stack arms in blocks, retaining common random streams for the same identity."""
    assert len(np.unique(arms[0].ids)) == 256 and 1 <= n <= 256
    for a in arms:
        np.testing.assert_array_equal(arms[0].ids, a.ids)
    p = copy(arms[0])
    p.y = copy(arms[0].y)
    for target, src in ((p, arms), (p.y, [a.y for a in arms])):
        for k, v in vars(src[0]).items():
            if isinstance(v, np.ndarray):
                setattr(target, k, np.concatenate([getattr(a, k)[:n] for a in src]))
    p.y.r = np.arange(len(p.ids))
    p.arm = "stack"
    return p


def place(p, hand, area, offset=0):
    pos, bins = SITE[area]
    p.y.pos[:] = pos + offset
    p.y.bin[:] = bins
    p.y.obj[:] = [24, -1] if hand == 2 else [-1, 24]


def scene(p, hand, area, offset=0):
    """Read-only probe with independent world arrays, sharing personal arrays."""
    q = copy(p)
    q.y = copy(p.y)
    for k in ("pos", "obj", "bin"):
        setattr(q.y, k, getattr(p.y, k).copy())
    place(q, hand, area, offset)
    return q


def scores(p, hand, area):
    return (np.stack([policy(scene(p, hand, area, i)) for i in (0, 1)], axis=1),
            predict(p, hand, area))


def net(p, donor, keys="muv"):
    q = copy(p)
    q.y = copy(p.y)
    for k in keys:
        setattr(q.y, k, getattr(donor.y, k))
    return q


def apply(p, symbols, hand, area, freeze_pick=False):
    """Each symbol supplies one held-context event. R also includes one empty-hand event."""
    base = SITE[area][0]
    for symbol in symbols:
        before = int(p.y.pos[0])
        if symbol == "W":
            force(p, 10)
            continue
        if symbol == "M":
            force(p, 1 if before == base else 0)
            assert (p.y.pos == 2*base+1-before).all()
        elif symbol == "R":
            force(p, 4)
            assert (p.y.obj[:, hand-1] == before).all()
            if freeze_pick:
                frozen = {k:getattr(p.y, k).copy() for k in "muv"}
            force(p, 9)
            if freeze_pick:
                for k, v in frozen.items():
                    setattr(p.y, k, v)
            assert (p.y.pos == before).all() and (p.y.memory[:, 0, area, -1] == 1).all()
        else:
            raise ValueError(symbol)
        assert (p.y.obj[:, hand-1] == -1).all()
        assert (p.y.memory[:, hand, area, -1] == (1 if symbol == "R" else -1)).all()


def histories(p, condition):
    st = RETEST if condition == "stone" else PRIMARY
    words = PREFIX["stone" if condition == "stone" else "wood"]
    if condition == "wait":
        x = words[0]
        words = ("W"*12+x, x+"W"*12)
    a, b = deepcopy(p), deepcopy(p)
    for q, word in zip((a,b), words):
        place(q, *st)
        apply(q, word, *st, freeze_pick=condition == "no_pick")
        assert (q.y.pos == SITE[st[1]][0]).all()
    for k in ("pos", "obj", "bin"):
        np.testing.assert_array_equal(getattr(a.y,k), getattr(b.y,k))
    np.testing.assert_array_equal(a.seen, b.seen)
    return (a, b), st


def assert_matched(a, b, wait=False):
    """Test all serialized state, including nuisance counters and working memory."""
    for left, right, skip in ((a, b, ("y", "routine") if wait else ("y",)),
                              (a.y, b.y, () if wait else ("m", "u", "v"))):
        for key, x in vars(left).items():
            if key in skip:
                continue
            y = getattr(right, key)
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y, err_msg=key)
            else:
                assert x == y, key


def tv(x, y):
    return .5*np.abs(x-y).sum(-1).mean(-1)


def delta(sa, sb):
    a, b = sa[0], sb[0]
    return dict(choice=tv(a,b), drop=(a[:,:,4]-b[:,:,4]).mean(1),
                wait=(a[:,:,10]-b[:,:,10]).mean(1),
                predict=np.abs(sa[1]-sb[1]), predict_signed=sa[1]-sb[1])


def shifted(learned, frozen):
    return tuple(l-f for l, f in zip(learned, frozen))


def write(name, items):
    OUT.mkdir(exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def dump(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


class Results:
    def __init__(self):
        self.stats = []
        self.paired = []

    def start(self, p):
        n = len(p.ids)//len(ARMS)
        self.seed, self.ids = p.seed, p.ids[:n]
        rng = np.random.default_rng([20261219, 2, self.seed])
        # Use bootstrap multiplicities for fast simultaneous paired intervals.
        self.boot = rng.multinomial(n, np.ones(n)/n, size=2000).astype(float)/n

    def add(self, condition, probe, step, values, keep=False):
        labels = dict(seed=self.seed, condition=condition, probe=probe, step=step)
        mat = np.column_stack([np.asarray(v).reshape(len(ARMS), -1).mean(0) for v in values.values()])
        assert mat.shape[0] == len(self.ids) and np.isfinite(mat).all()
        lo, hi = np.quantile(self.boot @ mat, [.025, .975], axis=0)
        for j, key in enumerate(values):
            x = mat[:,j]
            self.stats.append(dict(**labels, metric=key, mean=x.mean(), lo=lo[j], hi=hi[j],
                                   median=np.median(x), p95=np.quantile(x,.95), max=x.max(),
                                   above_001=(x>.001).mean(), above_01=(x>.01).mean()))
        if keep:
            for row, island in zip(mat, self.ids):
                self.paired.append(dict(**labels, island=int(island), **dict(zip(values,row))))
