"""Transfer the equal-contact design to Garden. Freeze on old training families."""
from pathlib import Path
import sys
import json
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"round2"), str(ROOT/"round3")]
import assay as a
from assay import np, Meadow, first
from metrics import SEL, fit, loss, max_abs, boot, by_id, interval
from people import QUESTIONS, PREFIXES, TAILS, fixed_design, D, P, simulate
TEST = (38183, 38201)
PLAN = HERE/"frozen.json"
OLD = [(a.ASK[i][0], a.ASK[i][1], -1, 1) for i in SEL]
ALL = QUESTIONS+OLD
CACHE = HERE/"cache"


def prepare(base, item):
    sa, sb, last, _ = item
    order = [(sa, 1), (sb, 0)]
    if last == 1:
        order.reverse()
    assert order[-1][0]
    q = base.select(np.arange(len(base.ids)))
    for seq, tool in order:
        for event in seq:
            a.touch(q, tool, event)
    return q


def ask(p, validate=False):
    base = a.start(p)
    seen = {}
    for question in ALL:
        code = question[:3]
        if code not in seen:
            q = prepare(base, question)
            for text, tool in zip(code[:2], (1, 0)):
                assert (q.finger[:, 0, tool] == a.history(("0000"+text)[-4:])*
                        np.array([int(c!="0") for c in ("0000"+text)[-4:]])).all()
            if validate:
                a.verify(q)
            seen[code] = a.menu(q)[2]
    return np.column_stack([seen[item[:3]] for item in ALL])


def targets(p, validate=False):
    base = a.start(p)
    probs = {}
    for pair in PREFIXES:
        for prefix in pair:
            temp = a.apply(base, prefix, 1)
            for suffix in TAILS:
                final = a.apply(temp, suffix, 1)
                assert (final.finger[:, 0, 1] == a.history(suffix)).all()
                value = a.menu(final)[2]
                if validate:
                    np.testing.assert_allclose(value, first.probe(p, prefix+suffix), rtol=0, atol=1e-12)
                probs[prefix, suffix] = value
    long = np.column_stack([probs[x, s]-probs[y, s] for x, y in PREFIXES for s in TAILS])
    immediate = np.column_stack([a.menu(a.apply(base, s, 1))[2] for s in a.T])@a.DT
    return np.column_stack((long, immediate))


def measure(seed, phase):
    query = phase == "ask"
    paths = [a.sources(seed, arm, "original" if query else phase)[int(not query)] for arm in a.ARMS]
    tag = a.digest(paths+[Path(__file__), ROOT/"round2/assay.py", ROOT/"round3/people.py",
                          ROOT/"round2/design.json", ROOT/"recognize.py",
                          a.EDEN/"meadow/meadow.py", a.EDEN/"meadow/habitat.py",
                          a.EDEN/"days/daylife.py", a.EDEN/"tomorrow/garden.py"])
    cache = CACHE/f"{phase}-{seed}-{tag[:16]}.npz"
    if not cache.exists():
        values = []
        for path, arm in zip(paths, a.ARMS):
            p = Meadow.load(path)
            assert (p.seed, p.arm, p.tick) == (seed, arm, (86 if query else 100)*144)
            assert p.alive.all()
            if not values:
                ids = p.ids
                assert len(set(ids)) == len(ids)
            np.testing.assert_array_equal(p.ids, ids)
            values.append(ask(p) if query else targets(p))
        val = np.stack(values, axis=1).reshape(len(ids)*3, -1)
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(cache, ids=ids, val=val)
    with np.load(cache) as d:
        return d["ids"], d["val"]


def data(seeds, stream="original"):
    X, Y = [], []
    for seed in seeds:
        ids, xx = measure(seed, "ask")
        other, yy = measure(seed, stream)
        np.testing.assert_array_equal(ids, other)
        X.append(xx)
        Y.append(yy)
    return np.vstack(X), np.vstack(Y)


def freeze():
    X, Y = data(a.TRAIN)
    y = Y[:, :8]
    plan = {"short": fixed_design(X[:, :64], y).tolist(),
            "native": fixed_design(X[:, :len(QUESTIONS)], y).tolist(),
            "transferred": fixed_design().tolist(),
            "previous": list(range(len(QUESTIONS), len(ALL)))*8}
    rng = np.random.default_rng(40711)
    result = dict(designs=plan, train=list(a.TRAIN), test=list(TEST), random_seed=40711,
                  items={str(i): ALL[i] for i in sorted({j for v in plan.values() for j in v})})
    content = json.dumps(result, ensure_ascii=False, indent=1)+"\n"
    if PLAN.exists():
        assert PLAN.read_text(encoding="utf-8") == content
    else:
        PLAN.write_text(content, encoding="utf-8")
    # Independent brute-force check for first selected item.
    losses = np.array([loss(X[:, [k]], fit(X[:, [k]], y, 1), y, 1).mean()
                       for k in range(len(QUESTIONS))])
    np.testing.assert_allclose(losses[plan["native"][0]], losses.min(), atol=1e-12)
    for k, v in plan.items():
        print(k, {str(i): v.count(i) for i in sorted(set(v))})
    print("Frozen:", a.digest([PLAN]))


def pilot():
    seed = a.TRAIN[0]
    t = perf_counter()
    x, y, _ = a.sources(seed, a.ARMS[0], "original")
    paths = np.arange(8)
    p, q = (Meadow.load(file).select(paths) for file in (x, y))
    X, Y = ask(p, True), targets(q, True)
    assert X.shape == (8, len(ALL)) and Y.shape == (8, 14)
    np.testing.assert_allclose(X[:, -4:], a.questions(p)["X"][:, SEL])
    print("8-path boundary and formula checks passed, seconds:", round(perf_counter()-t, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    if sys.argv[1:] == ["--pilot"]:
        pilot()
    elif sys.argv[1:] == ["--freeze"]:
        freeze()
    else:
        raise SystemExit("Specify --pilot or --freeze")

