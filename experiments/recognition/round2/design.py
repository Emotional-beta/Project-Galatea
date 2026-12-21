"""Freeze query design and lag model using ONLY non-balanced histories on training people."""
from itertools import product
import json
import assay as a
from assay import np, ASK, TRAIN, HERE, HU, DU, PROJECTION


def fit(x, y, repeats=8):
    """Optimal affine coefficients under independent finite binomial panels."""
    mx, my = x.mean(0), y.mean(0)
    xc = x-mx
    noise = (x*(1-x)).sum(0)/repeats
    slope = np.linalg.solve(xc.T@xc + np.diag(noise), xc.T@(y-my))
    return np.vstack((my - mx@slope, slope))


def predictions(x, coef, repeats=8):
    return coef[0]+x@coef[1:], (x*(1-x)/repeats)@(coef[1:]**2)


def loss(x, coef, y, repeats=8):
    mean, variance = predictions(x, coef, repeats)
    return ((mean-y)**2+variance).mean(1)


def max_abs(coef):
    low = coef[0]+np.minimum(coef[1:], 0).sum(0)
    high = coef[0]+np.maximum(coef[1:], 0).sum(0)
    return float(np.maximum(abs(low), abs(high)).max())


def bank(train):
    x = train["X"]
    # y is computed from U only. The same linear lag assumption is used in testing.
    single = train["fit"][:, 0]
    lag = single @ PROJECTION
    proxy = single @ DU
    folds = [(train["seed"] != s, train["seed"] == s) for s in TRAIN]
    out, steps = [], []
    for step in range(4):
        options = []
        for j in range(len(ASK)):
            if j in out:
                continue
            z = x[:, out+[j]]
            errors = []
            for tr, va in folds:
                coef = fit(z[tr], lag[tr]) @ HU.T @ DU
                errors.append(loss(z[va], coef, proxy[va]).mean())
            options.append((float(np.mean(errors)), j))
        best, which = min(options)
        out.append(which)
        steps.append(dict(step=step+1, index=which, A=ASK[which][0], B=ASK[which][1],
                          held_batch_proxy_mse=best))
    return out, steps


def control_banks(selected):
    rng = np.random.default_rng(20261219)
    random = [rng.choice(len(ASK), 4, replace=False).tolist() for _ in range(256)]
    def signature(pair):
        return tuple((s.count("+"), s[-1]) for s in pair)
    cells = [[k for k, p in enumerate(ASK) if signature(p) == signature(ASK[j])] for j in selected]
    options = sorted({tuple(sorted(xx)) for xx in product(*cells) if len(set(xx)) == 4})
    # Keep original bank in randomization support so that draws are exchangeable.
    matched = [list(options[k]) for k in rng.integers(len(options), size=256)]
    return random, matched, len(options)


def freeze():
    train = a.data(TRAIN, tasks=("query", "fit"))
    assert "target" not in train
    ids, steps = bank(train)
    var = np.argsort(-train["X"].var(0), kind="stable")[:4].tolist()
    random, matched, support = control_banks(ids)
    coefs = [fit(train["X"][:, ids], train["fit"][:, j] @ PROJECTION).tolist() for j in range(2)]
    obj = dict(training=list(TRAIN), nonbalanced=list(a.U), selected=ids, steps=steps, by_sd=var,
               random=random, matched=matched, matched_support=support, lag_model=coefs)
    file = HERE/"design.json"
    content = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1)+"\n"
    if file.exists():
        old = json.loads(file.read_text(encoding="utf-8"))
        for k in ("selected", "by_sd", "random", "matched"):
            assert old[k] == obj[k]
        np.testing.assert_allclose(old["lag_model"], coefs, rtol=1e-9, atol=1e-12)
    else:
        file.write_text(content, encoding="utf-8")
    print(steps, "matched support", support, "top variance", var, flush=True)
    print("Frozen file digest:", a.digest([file]))


if __name__ == "__main__":
    freeze()

