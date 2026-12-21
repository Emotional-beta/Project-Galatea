"""Run with python -B recognize.py [--pilot]. No world state is saved."""
import csv
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
EDEN = HERE.parent / "eden"
sys.path.insert(0, str(EDEN / "meadow"))
from meadow import Meadow, RAW, G, REACH, PATCH, grid, np, dl, DAY

TRAIN = (12908, 15311, 12307)
TEST = (26219, 26227, 26303, 26404, 26505)
LAST = (26606,)
ARMS = ("stable", "replay", "change")
FILES = {}


def source(path):
    with path.open("rb") as f:
        FILES[path.relative_to(HERE.parent).as_posix()] = hashlib.sha256(f.read()).hexdigest()
    return path


def bench(p):
    # Two new instruments. Force a water wheel response by setting its tank.
    q = p.select(np.arange(len(p.ids)))
    n = len(p.ids)
    pos = G.index[-9, -10]
    assert PATCH[pos] == 0 and REACH[pos].tolist() == [0, 1]
    q.y.pos[:] = pos
    q.y.obj[:] = [0, 1]
    assert (q.y.bin < 25).all()
    q.layout = np.tile([1, 2, 0, 3], (n, 1))
    q.finger = np.zeros((n, 4, 4, 4))
    q.estate = np.zeros((n, 4, 4), dtype=np.int16)
    q.routine[:] = 0
    return q


def boundaries(q):
    # Unconditional within the active menu, before conditioning on touching.
    y = q.y
    h = np.stack([y.memory[:, 0, 4], q.finger[:, 0, 1], q.finger[:, 0, 2]], axis=1)
    z = np.tanh(h @ y.m[:, :4] + y.m[:, None, 4])
    v = dl.sigmoid(np.where(h[:, :, 3] == 0, 0,
                            np.einsum("nkj,nj->nk", z, y.v[:, :8]) + y.v[:, 8, None]))
    w, a, b = np.exp((v - .5) * 5 / .48).T
    t = 4*w + a + b
    A, B = .94*a/t + .01, .94*b/t + .01
    return 1-A-B, 1-B, A/(A+B)


def force(q, u, change):
    q.estate[:, 0, 1] = int(change)
    draws = np.column_stack((np.full(len(u), 1e-8), u, np.full(len(u), .5)))
    return q.play(np.ones(len(u), bool), draws)


def validate(q):
    # Bracket the move/A and A/B cutoffs in the unmodified policy.
    left, right, prob = boundaries(q)
    for u, choice in ((left-1e-7, 3), (left+1e-7, 1), (right-1e-7, 1), (right+1e-7, 2)):
        x = q.select(np.arange(len(u)))
        x.routine[:] = .49
        x.y.energy[:] = 25
        x.s[:] = .91
        act = force(x, u, True)
        if choice == 3:
            assert (act == 3).all()
        else:
            assert (act == 10).all() and (x.finger[:, 0, choice, -1] == 1).all()
            if choice == 2:
                assert (q.finger[:, 0, 2] == 0).all()
                np.testing.assert_array_equal(x.finger[:, 0, 1], q.finger[:, 0, 1])
            else:
                assert (x.finger[:, 0, 2] == 0).all()


def probe(p, sequence, freeze=False, check=False):
    q = bench(p)
    for event in sequence:
        low, high, _ = boundaries(q)
        hit = event == "+"
        act = force(q, (low+high)/2, hit)
        assert (act == 10).all() and (q.finger[:, 0, 1, -1] == (1 if hit else -1)).all()
        assert (q.finger[:, 0, 2] == 0).all()
        if freeze:
            for name in ("m", "u", "v"):
                getattr(q.y, name)[:] = getattr(p.y, name)
    if check:
        validate(q)
    return boundaries(q)[2]


def natural(z):
    # Frame t-1 supplies position and both objects before action t.
    g = grid(45)
    pos, stone, wood, red, blue = z[:, :-1, :5].astype(int).transpose(2, 0, 1)
    act = z[:, 1:, 5]
    valid = (act <= 10) & (stone >= 0) & (wood >= 0) & (pos > 24)
    for dst in g.D[pos].transpose(2, 0, 1):
        valid &= (dst > 24) & (dst != pos)
    for x in (stone, wood, red, blue):
        valid &= (abs(g.X[x]-g.X[pos]) + abs(g.Y[x]-g.Y[pos]) > 1)
    assert np.isin(act[valid], [0, 1, 2, 3, 10]).all()
    out = []
    for row, mask in zip(act, valid):
        moves = row[mask] < 4
        out.append([moves[-n:].mean() if moves.size >= n else np.nan for n in (32, 256)])
    return np.array(out)


def field(note, endpoint):
    # Process ONLY touches, in temporal order. Compare to pre-action histories.
    latest = np.zeros((len(note), 4, 4), dtype=int)
    wins = np.zeros(len(note), int)
    count = wins.copy()
    for r, t in zip(*np.nonzero(note[:, :, 3] >= 0)):
        garden, a, b, action, change = note[r, t]
        assert garden >= 0 and action in (a, b) and change in (0, 1)
        old = latest[r, garden]
        if b >= 0 and old[a]*old[b] == -1:
            wins[r] += old[action] == 1
            count[r] += 1
        old[action] = 2*int(change)-1
    np.testing.assert_array_equal(latest, endpoint.finger[:, :, :, -1])
    return wins/np.where(count, count, np.nan), count


def batch(seed, check=False):
    base = RAW.parent/"birth" if seed in LAST else EDEN/"leisure/results/natural"
    rows, actions, bare = [], [], []
    for j, arm in enumerate(ARMS):
        tag = f"{arm}-{seed}.npz"
        p = Meadow.load(source(base/("end86-"+tag)))
        q = Meadow.load(source(RAW/("end100-"+tag)))
        if not j:
            ids = p.ids
            assert len(np.unique(ids)) == len(ids)
        for x, day, width in ((p, 86, 45), (q, 100, 53)):
            assert (x.seed, x.arm, x.mode, x.tick, x.width) == (seed, arm, "steady", day*DAY, width)
            np.testing.assert_array_equal(x.ids, ids)
            assert x.alive.all()
        with np.load(source(base/("life-"+tag))) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            assert f["columns"].tolist() == dl.NAMES
            z = f["trace"]
            assert z.shape == (len(ids), 7*DAY, 16) and (z[:, :, 15] == 1).all()
            np.testing.assert_array_equal(z[:, -1, 1:3], p.y.obj)
            act = z[:, :, 5].astype(int)
            actions.append(act)
            bare.append(((act < 4) | (act >= 10)).all(1) & (z[:, :, 1:3] >= 0).all((1, 2)))
            freq = natural(z)
        with np.load(source(RAW/("early-"+tag))) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            assert f["first"].item() == 0 and f["note"].shape == (len(ids), 14*DAY, 5)
            rate, count = field(f["note"], q)
        np.testing.assert_allclose(probe(p, ""), .5, atol=1e-12)
        obs = np.column_stack([probe(p, s, check=check) for s in "+-"])
        choices = np.column_stack([probe(q, "++-"+s, check=check) for s in "+-"])
        def difference(suffix, frozen):
            return (probe(q, "++-+"+suffix, frozen) - probe(q, "++--"+suffix, frozen))
        washed = difference("+-+-", False)
        frozen = difference("", True)
        np.testing.assert_allclose(difference("+-+-", True), 0, atol=1e-12)
        targets = np.column_stack((choices[:, 0]-choices[:, 1], choices, washed, rate))
        rows.append(dict(obs=obs, freq=freq, y=targets, frozen=frozen, count=count))
    same = (np.ptp(actions, axis=0) == 0).all(1) & np.all(bare, axis=0)
    return dict(seed=np.full(len(ids), seed), id=ids, same=same,
                **{k: np.stack([a[k] for a in rows], axis=1) for k in rows[0]})


if __name__ == "__main__" and "--pilot" in sys.argv:
    t = perf_counter()
    data = batch(TRAIN[0], check=True)
    print("pilot:", len(data["id"]), "identities,", round(perf_counter()-t, 2), "s")
    sys.exit()


def join(parts):
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def answers(d, panel):
    # Each cell represents 16 independent conditional answers from reset copies.
    x = np.empty_like(d["obs"])
    for s in np.unique(d["seed"]):
        group = d["seed"] == s
        for j in range(3):
            rng = np.random.default_rng([19261219, int(s), j, panel])
            x[group, j] = rng.binomial(16, d["obs"][group, j])/16
    return x


def designs(d, panel):
    x = answers(d, panel)
    return {"constant": x[..., :0], "total": x.mean(2, keepdims=True), "split": x,
            "last32": d["freq"][..., :1], "last256_32": d["freq"]}


def predict(train, test, panel=0, targets=(0, 1, 2, 3, 4)):
    tr, te = designs(train, panel), designs(test, panel)
    out = {}
    for j in targets:
        y = train["y"][:, :, j].ravel()
        pred = {}
        for name, x in tr.items():
            if panel and name not in ("total", "split"):
                continue
            def intercept(z):
                return np.column_stack((np.ones(z.shape[0]*3), z.reshape(z.shape[0]*3, z.shape[2])))
            X, Q = intercept(x), intercept(te[name])
            valid = np.isfinite(y) & np.isfinite(X).all(1)
            beta = np.linalg.lstsq(X[valid], y[valid], rcond=None)[0]
            pred[name] = np.clip(Q @ beta, -1 if j in (0, 3) else 0, 1).reshape(-1, 3)
        out[j] = pred
    return out


def mean_rows(z):
    return np.nansum(z, axis=1)/np.maximum(1, np.isfinite(z).sum(1))


def grouped_loss(y, p, mask):
    z = np.where(mask, (p-y)**2, np.nan)
    return mean_rows(z)[mask.any(1)]


def resampling(seed, rng):
    # Resample the complete triplet of childhood branches as one unit.
    chunks = [np.flatnonzero(seed == s) for s in np.unique(seed)]
    return np.concatenate([rng.choice(ix, (2000, len(ix))) for ix in chunks], axis=1)


def interval(v, indices):
    return np.percentile(v[indices].mean(1), [2.5, 97.5]).tolist()


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def scores(label, d, forecasts):
    rng = np.random.default_rng([9721, int(d["seed"][0])])
    for j, pred in forecasts.items():
        y = d["y"][:, :, j]
        ok = np.isfinite(y)
        tag = ("D", "plus", "minus", "washed", "field")[j]
        indices = resampling(d["seed"][ok.any(1)], rng)
        base = grouped_loss(y, pred["constant"], ok)
        total = grouped_loss(y, pred["total"], ok)
        split = grouped_loss(y, pred["split"], ok)
        improve = total-split
        lo, hi = interval(improve, indices)
        vslo, vshi = interval(base-split, indices)
        yield dict(group=label, target=tag, ids=len(base), branches=int(ok.sum()),
                   trials=int(d["count"].sum()) if j == 4 else "", mean=np.nanmean(y),
                   sd=np.nanstd(y), base=base.mean(), total=total.mean(), split=split.mean(),
                   gain=improve.mean(), low=lo, high=hi, vs_base=(base-split).mean(),
                   base_low=vslo, base_high=vshi)
        if not j:
            for name in ("last32", "last256_32"):
                mask = np.isfinite(pred[name])
                naive = grouped_loss(y, pred["constant"], mask)
                fitted = grouped_loss(y, pred[name], mask)
                idx = resampling(d["seed"][mask.any(1)], rng)
                lo, hi = interval(naive-fitted, idx)
                NAT.append(dict(group=label, model=name, n_ids=len(naive), branches=int(mask.sum()),
                                base=naive.mean(), mse=fitted.mean(), gain=(naive-fitted).mean(),
                                low=lo, high=hi))


def permutation(d, pred):
    y = d["y"][:, :, 0]
    x = pred[0]["split"]
    rng = np.random.default_rng([3010, int(d["seed"][0])])
    idx = [np.flatnonzero(d["seed"] == s) for s in np.unique(d["seed"])]
    # Same fit, same arm and batch, permute all three forecasts together.
    loss = np.mean((y-x)**2)
    null = []
    order = np.arange(len(y))
    for _ in range(1999):
        for rows in idx:
            order[rows] = rng.permutation(rows)
        null.append(np.mean((y-x[order])**2))
    return np.mean(null)-loss, (1+np.sum(np.array(null) <= loss))/2000


def diagnosis(label, d, pred):
    y = d["y"][:, :, 0]
    w = d["y"][:, :, 3]
    f = d["frozen"]
    rms = lambda z: np.sqrt(np.mean(z**2))
    gap, p = permutation(d, pred)
    same = d["same"]
    def within(mask):
        truth = centered(y[mask])
        error = truth - centered(pred[0]["split"][mask])
        return rms(truth), np.mean(truth**2-error**2)
    all_sd, all_gain = within(np.ones(len(y), bool))
    same_sd, same_gain = within(same)
    return dict(group=label, identities=len(y), rms=rms(y), frozen_rms=rms(f),
                frozen_diff_rms=rms(y-f), washed_rms=rms(w), washed_p95=np.percentile(abs(w), 95),
                same=int(same.sum()), same_within_sd=same_sd, same_gain=same_gain,
                all_within_sd=all_sd, all_gain=all_gain, shuffle_loss_increase=gap, p=p)


def dump(name, rows):
    with (HERE/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    parts = {s: batch(s, check=(s == TRAIN[0])) for s in TRAIN+TEST+LAST}
    train = join([parts[s] for s in TRAIN])
    summary, diagnostics, panels, indiv = [], [], [], []
    for label, seeds in (("five", TEST), ("26606", LAST)):
        d = join([parts[s] for s in seeds])
        pred = predict(train, d)
        summary.extend(scores(label, d, pred))
        diagnostics.append(diagnosis(label, d, pred))
        x = answers(d, 0)
        for i, seed in enumerate(d["seed"]):
            for a, arm in enumerate(ARMS):
                indiv.append(dict(seed=seed, island=d["id"][i], arm=arm, same_week=int(d["same"][i]),
                                  yes_plus=int(16*x[i,a,0]), yes_minus=int(16*x[i,a,1]),
                                  p_plus=d["y"][i,a,1], p_minus=d["y"][i,a,2],
                                  D=d["y"][i,a,0], washed=d["y"][i,a,3], frozen=d["frozen"][i,a],
                                  field_n=d["count"][i,a], field_rate=d["y"][i,a,4],
                                  **{k:v[i,a] for k,v in pred[0].items()}))
        for k in range(64):
            pk = pred[0] if k == 0 else predict(train, d, k, (0,))[0]
            y = d["y"][:, :, 0]
            gain = (y-pk["total"])**2 - (y-pk["split"])**2
            panels.append(dict(group=label, panel=k, gain=gain.mean()))
    dump("scores", summary)
    dump("natural", NAT)
    dump("mechanism", diagnostics)
    dump("panels", panels)
    dump("predictions", indiv)
    for file in ("meadow/meadow.py", "meadow/habitat.py", "meadow/config.json", "days/daylife.py",
                 "tomorrow/garden.py"):
        source(EDEN/file)
    for file in ("PROTOCOL.md", "recognize.py"):
        source(HERE/file)
    (HERE/"SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k,v in sorted(FILES.items())), encoding="utf-8")


NAT = []
if __name__ == "__main__":
    assert not sys.flags.optimize
    run()

