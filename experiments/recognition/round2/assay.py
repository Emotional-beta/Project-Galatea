"""Day-86 interview and day-100 intervention. All forced exposures use Meadow.play."""
from itertools import product, combinations, permutations
import hashlib
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import recognize as first
from recognize import np, ARMS, EDEN, RAW, Meadow
import meadow

TRAIN = first.TRAIN
DEV = first.TEST + first.LAST
TEST = (38127, 38157)
GEN = HERE/"generated"
CACHE = HERE/"cache"
SEQ = tuple("".join(x) for x in product("-+", repeat=4))
U = tuple(s for s in SEQ if s.count("+") != 2)
T = tuple(s for s in SEQ if s not in U)
ASK = tuple(permutations(U, 2))
assert (len(U), len(T), len(ASK)) == (10, 6, 90)


def history(s):
    return np.array([1 if c == "+" else -1 for c in s], dtype=float)


def pair_matrix(seqs):
    eye = np.eye(len(seqs))
    return np.stack([eye[i]-eye[j] for i, j in combinations(range(len(seqs)), 2)
                     if seqs[i].count("+") == seqs[j].count("+") and seqs[i][-1] == seqs[j][-1]], axis=1)


DU, DT = pair_matrix(U), pair_matrix(T)
assert DU.shape == (10, 6) and DT.shape == (6, 6)
HU, HT = np.stack(list(map(history, U))), np.stack(list(map(history, T)))
# Use only the ten non-balanced single-tool histories to estimate four lag weights.
PROJECTION = np.linalg.pinv(np.column_stack([np.ones(len(U)), HU]))[1:].T
np.testing.assert_allclose(HU.T @ PROJECTION, np.eye(4), atol=1e-12)
np.testing.assert_allclose(PROJECTION.sum(axis=0), 0, atol=1e-12)


def menu(q):
    y = q.y
    h = np.stack((y.memory[:, 0, 4], q.finger[:, 0, 1], q.finger[:, 0, 0]), axis=1)
    z = np.tanh(h @ y.m[:, :4] + y.m[:, None, 4])
    score = np.einsum("nkj,nj->nk", z, y.v[:, :8]) + y.v[:, 8, None]
    val = first.dl.sigmoid(np.where(h[:, :, 3] == 0, 0, score))
    w, a, b = np.exp((val-.5)*5/.48).T
    t = 4*w+a+b
    A, B = .94*a/t+.01, .94*b/t+.01
    return 1-A-B, 1-B, A/(A+B)


def touch(q, tool, event):
    # Use garden slot 0 for the water wheel, slot 1 for the flower bed.
    # Empty/dry manipulations are experimental inputs, not natural weather.
    a, b, _ = menu(q)
    u = (a+b)/2 if tool == 1 else (1+b)/2
    q.estate[:, 0, tool] = (int(event == "+") if tool == 1 else (1 if event == "+" else 11))
    draws = np.column_stack((np.full(len(u), 1e-8), u, np.full(len(u), .5)))
    act = q.play(np.ones(len(u), bool), draws)
    assert (act == 10).all()
    assert (q.finger[:, 0, tool, -1] == (1 if event == "+" else -1)).all()


def start(p):
    q = first.bench(p)
    q.layout[:] = [1, 0, 2, 3]
    return q


def apply(p, s, tool):
    q = p.select(np.arange(len(p.ids)))
    for c in s:
        touch(q, tool, c)
    return q


def verify(q):
    # A log disambiguates two contacts even when their most recent signs coincide.
    left, right, _ = menu(q)
    for cut, delta, kind in ((left, -1, -1), (left, 1, 1), (right, -1, 1), (right, 1, 0)):
        x = q.select(np.arange(len(q.ids)))
        x.routine[:] = -.48
        x.y.energy[:] = 21
        x.s[:] = .95
        x.log = np.full((len(q.ids), 1, 5), -1, dtype="i1")
        x.record_start = x.tick
        draw = np.column_stack((np.full(len(q.ids), 1e-8), cut+delta*1e-7, np.full(len(q.ids), .5)))
        x.play(np.ones(len(q.ids), bool), draw)
        assert (x.log[:, 0, 0] == 0).all() and (x.log[:, 0, 3] == kind).all()


def questions(p, validate=False):
    base = start(p)
    one = {s: apply(base, s, 1) for s in U}
    cols = []
    for a, b in ASK:
        q = apply(one[a], b, 0)
        assert (q.finger[:, 0, 1] == history(a)).all() and (q.finger[:, 0, 0] == history(b)).all()
        if validate:
            verify(q)
        cols.append(menu(q)[2])
    previous = np.column_stack([first.probe(p, s) for s in "+-"])
    return dict(X=np.column_stack(cols), previous=previous)


def responses(p, seqs, validate=False):
    base = start(p)
    before, after = [], []
    for s in seqs:
        q = apply(base, s, 1)
        x = menu(q)[2]
        q = apply(q, "+-+-", 1)
        y = menu(q)[2]
        if validate:
            np.testing.assert_allclose(x, first.probe(p, s), atol=1e-12, rtol=0)
            np.testing.assert_allclose(y, first.probe(p, s+"+-+-"), atol=1e-12, rtol=0)
        before.append(x)
        after.append(y)
    return np.stack((np.column_stack(before), np.column_stack(after)), axis=1)


def sources(seed, arm, stream):
    key = f"{arm}-{seed}.npz"
    if seed in TRAIN+DEV:
        assert stream == "original"
        birth = RAW.parent/"birth" if seed in first.LAST else EDEN/"leisure/results/natural"
        life = RAW
    else:
        root = GEN/str(seed)
        assert (root/"verified.csv").is_file()
        birth, life = root/"birth", root/stream
    return birth/f"end86-{key}", life/f"end100-{key}", life/f"early-{key}"


def digest(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()


def batch(seed, task, stream="original", cache=True):
    assert task in ("query", "fit", "target")
    if task == "query":
        assert stream == "original"
    paths = [sources(seed, arm, stream)[int(task != "query")] for arm in ARMS]
    stamp = digest(paths+[Path(__file__), HERE.parent/"recognize.py",
                          EDEN/"meadow/meadow.py", EDEN/"meadow/habitat.py",
                          EDEN/"meadow/config.json", EDEN/"days/daylife.py", EDEN/"tomorrow/garden.py"])
    file = CACHE/f"{task}-{seed}-{stream}-{stamp[:20]}.npz"
    if cache and file.exists():
        with np.load(file) as d:
            return {k: d[k] for k in d.files}
    rows = []
    for arm, path in zip(ARMS, paths):
        p = Meadow.load(path)
        day = 86 if task == "query" else 100
        assert (p.seed, p.arm, p.mode, p.tick) == (seed, arm, "steady", day*144)
        assert p.alive.all()
        if rows:
            np.testing.assert_array_equal(p.ids, rows[0]["island"])
        row = dict(island=p.ids, seed=np.full(len(p.ids), seed), arm=np.full(len(p.ids), arm))
        if task == "query":
            row.update(questions(p))
        else:
            row[task] = responses(p, U if task == "fit" else T)
        rows.append(row)
    # All three outcomes of an identity are adjacent.
    out = {}
    for k in rows[0]:
        a = np.stack([row[k] for row in rows], axis=1)
        out[k] = a.reshape((-1,)+a.shape[2:])
    if cache:
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(file, **out)
    return out


def data(seeds, stream="original", tasks=("query", "target")):
    chunks = []
    for seed in seeds:
        row = {}
        for task in tasks:
            d = batch(seed, task, "original" if task == "query" else stream)
            for key in set(row).intersection(d):
                np.testing.assert_array_equal(row[key], d[key])
            row.update(d)
        chunks.append(row)
    return first.join(chunks)


if __name__ == "__main__":
    t = perf_counter()
    p = Meadow.load(sources(TRAIN[0], ARMS[0], "original")[0]).select(np.arange(8))
    questions(p, True)
    q = Meadow.load(sources(TRAIN[0], ARMS[0], "original")[1]).select(np.arange(8))
    responses(q, U+T, True)
    print("All 90 question boundaries and single-tool readings checked on 8 training paths:",
          round(perf_counter()-t, 3), "s")

