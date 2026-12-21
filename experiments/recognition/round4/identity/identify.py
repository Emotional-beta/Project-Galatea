"""python -B identify.py [--confirm]"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
R2 = HERE.parents[1]/"round2"
sys.path.insert(0, str(R2))
import assay as a
from assay import np

SELECT = json.loads((R2/"design.json").read_text())["selected"]
assert SELECT == [65, 24, 41, 58]
R = 32


def read(seed, day, stream="original"):
    rows = []
    for arm in a.ARMS:
        path = a.sources(seed, arm, stream)[int(day == 100)]
        p = a.Meadow.load(path)
        assert (p.seed, p.arm, p.mode, p.tick) == (seed, arm, "steady", 144*day)
        assert p.alive.all()
        if rows:
            np.testing.assert_array_equal(ids, p.ids)
        ids = p.ids.copy()
        assert len(ids) == len(np.unique(ids))
        base = a.start(p)
        cols = []
        for i in SELECT:
            left, right = a.ASK[i]
            q = a.apply(a.apply(base, left, 1), right, 0)
            cols.append(a.menu(q)[2])
        rows.append(np.column_stack(cols))
    return ids, np.stack(rows, axis=1)


def cohort(seed, both):
    ids, x = read(seed, 86)
    data = {"retest": x}
    for name in ("original", "independent") if both else ("original",):
        other, data[name] = read(seed, 100, name)
        np.testing.assert_array_equal(ids, other)
    return data


def fit(x, y, exact):
    z = np.concatenate([x, y], axis=-1).reshape(-1, 8)
    cov = np.cov(z.T) + np.eye(8)*1e-6
    if not exact:
        cov += np.diag((z*(1-z)).mean(0)/8)
    marginal = cov.copy()
    marginal[4:, :4] = marginal[:4, 4:] = 0
    return z.mean(0), np.linalg.inv(marginal) - np.linalg.inv(cov)


def score(q, candidates, model):
    # Query and candidate order need not agree. Drop query-only terms.
    mu, w = model
    x, y = q-mu[:4], candidates-mu[4:]
    return ((x @ w[:4, 4:]) @ y.swapaxes(-2, -1)
            + .5*((y @ w[4:, 4:])*y).sum(-1)[..., None, :])


def votes(s):
    hit = s == s.max(-1, keepdims=True)
    return hit/hit.sum(-1, keepdims=True)


def classify(train, counts):
    # Each of the 9^4 count tuples needs only one likelihood evaluation.
    patterns, index = np.unique(counts.reshape(-1, 4), axis=0, return_inverse=True)
    cols = []
    for p in train.transpose(1, 0, 2):
        logp = patterns @ np.log(p.T) + (8-patterns) @ np.log1p(-p.T)
        cols.append(np.exp(logp).mean(1))
    return votes(np.column_stack(cols))[index].reshape(counts.shape[:-1]+(3,))


def run(train, seed):
    data = cohort(seed, True)
    rng = np.random.default_rng([419602, seed])
    n = len(data["retest"])
    groups = rng.permutation(n).reshape(-1, 8)
    def sample(p):
        return rng.binomial(8, p, size=(R,)+p.shape)
    observed = sample(data["retest"])
    replies = {k: sample(v)/8 for k,v in data.items()}
    results = {}
    def save(name, raw):
        # repetitions x identities, before aggregation over identity groups
        assert raw.shape[1] == n
        results[name] = raw[:, groups]
    v = classify(train["retest"], observed)
    blank = classify(train["retest"], np.full((1,1,3,4), 4))
    np.testing.assert_allclose(blank.diagonal(axis1=-2, axis2=-1).mean(), 1/3)
    save("childhood", v.diagonal(axis1=-2, axis2=-1).mean(-1))
    label = (np.arange(3)+rng.integers(3, size=(R,n,1)))%3
    save("childhood_null", np.take_along_axis(v, label[..., None], -1)[...,0].mean(-1))
    for name, target in data.items():
        for cross in (False, True):
            if name == "retest" and cross:
                continue
            i, j = np.where((np.arange(3)[:,None] != np.arange(3)) == cross)
            for exact in (False, True):
                model = fit(train["retest"][:,i], train.get(name, train["original"])[:,j], exact)
                x = data["retest"][None] if exact else observed/8
                y = target[None] if exact else replies[name]
                left = x[:,groups].swapaxes(2,3)[:,:,i]
                right = y[:,groups].swapaxes(2,3)[:,:,j]
                s = score(left, right, model)
                np.testing.assert_allclose(score(left, right[...,::-1,:], model), s[...,::-1], atol=1e-10)
                blank = np.zeros_like(left[:1])
                assert (votes(score(blank, blank, model)) == .125).all()
                pred = votes(s)
                key = name+("_cross" if cross else "_same")+("_exact" if exact else "")
                results[key] = pred.diagonal(axis1=-2,axis2=-1).mean(2)
                if key == "original_same":
                    shifts = rng.integers(8, size=pred.shape[:3]+(1,))
                    labels = (np.arange(8)+shifts)%8
                    results["match_null"] = np.take_along_axis(pred, labels[...,None], -1)[...,0].mean(2)
    return results


def report(rows, filename):
    rng = np.random.default_rng([419602, 0])
    with (HERE/filename).open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["measure", *rows, "mean", "low", "high", "repeat_sd", "chance"])
        for key in next(iter(rows.values())):
            child = key.startswith("childhood")
            scores = np.stack([d[key] for d in rows.values()])
            unit = scores.mean(1)
            unit = unit.reshape(len(rows), -1) if child else unit.mean(-1)
            boot = np.mean([rng.choice(u, (4000,len(u))).mean(1) for u in unit], axis=0)
            sd = scores.mean((0,2,3)).std(ddof=1) if scores.shape[1]>1 else None
            vals = [*unit.mean(1), unit.mean(), *np.quantile(boot,[.025,.975]), sd, 1/(3 if child else 8)]
            out.writerow([key, *["" if z is None else f"{z:.6f}" for z in vals]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true")
    confirm = parser.parse_args().confirm
    seeds = (38183,38201) if confirm else (38127,)
    assert __debug__ and all((a.GEN/str(s)/"verified.csv").is_file() for s in seeds)
    batches = [cohort(s, False) for s in a.TRAIN]
    train = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    report({s: run(train,s) for s in seeds}, "confirm.csv" if confirm else "dev.csv")
