"""Expected 32-answer squared risk, including the original synthetic decoder."""
import csv
from itertools import product
from math import comb
import transfer as t
from transfer import (np, a, json, fit, max_abs, by_id, boot, interval, D, P, HERE, PLAN,
                      fixed_design, data, TEST, QUESTIONS)
from design import predictions

BANK = json.loads(PLAN.read_text(encoding="utf-8"))
METHODS = BANK["designs"]
GROUPS = {"eight":slice(0,8), "different_count":slice(0,4),
          "same_count":slice(4,8), "recent":slice(8,14)}
OUT = HERE/"results"


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def prior_decode(x):
    # The five unique trial types occur 1, 10, 11, 6 and 4 times. Sum all 9240 count vectors.
    route = METHODS["transferred"]
    np.testing.assert_array_equal(route, fixed_design())
    idx, sizes = np.unique(route, return_counts=True)
    grid = np.array(list(product(*[range(n+1) for n in sizes])))
    assert len(grid) == 9240
    logw = grid@np.log(P[:, idx]).T+(sizes-grid)@np.log1p(-P[:, idx]).T
    w = np.exp(logw-logw.max(1, keepdims=True))
    pred = (w/w.sum(1, keepdims=True))@D
    moments = np.column_stack((pred, pred**2))
    results = []
    for first in range(0, len(x), 64):
        part = x[first:first+64, idx]
        dist = np.ones((len(part), 1))
        for n, q in zip(sizes, part.T):
            k = np.arange(n+1)
            prob = q[:, None]**k*(1-q[:, None])**(n-k)*[comb(n, int(i)) for i in k]
            dist = (dist[:, :, None]*prob[:, None, :]).reshape(len(part), -1)
        np.testing.assert_allclose(dist.sum(1), 1, atol=1e-12, rtol=0)
        results.append(dist@moments)
    avg, sq = np.split(np.vstack(results), 2, axis=1)
    assert np.min(sq-avg**2) > -1e-12
    return avg, sq-avg**2


def infer(training, x):
    X, Y = training
    pred, checks, models = {}, [], {}
    for name, items in METHODS.items():
        coef = fit(X[:, items], Y, 1)
        models[name] = coef
        bound = max_abs(coef)
        assert bound < 1
        pred[name] = predictions(x[:,items], coef, 1)
        checks.append(dict(model=name, max_abs=bound, distinct=len(set(items)),
                           long=sum(len(t.ALL[j][0])>4 for j in items)))
    rng = np.random.default_rng(BANK["random_seed"])
    banks = rng.integers(len(QUESTIONS), size=(256,32))
    mus, sqs = np.zeros((2,len(x),Y.shape[1]))
    limit = 0.
    for items in banks:
        coef = fit(X[:, items], Y, 1)
        limit = max(limit, max_abs(coef))
        m, v = predictions(x[:,items], coef, 1)
        mus += m/len(banks)
        sqs += (m*m+v)/len(banks)
    assert limit < 1
    checks.append(dict(model="random", max_abs=limit, distinct="", long=""))
    pred["random"] = mus, sqs-mus**2
    pred["population"] = (np.tile(Y.mean(0), (len(x),1)), np.zeros_like(mus))
    pred["unchanged_decoder"] = prior_decode(x)
    return pred, checks, models


def panel(x, models, seed):
    u = np.random.default_rng([32088,seed]).random((len(x),32))
    out = {}
    for name, coef in models.items():
        z = u < x[:, METHODS[name]]
        out[name] = z@coef[1:]+coef[0]
    return out


def exchange(obs, y, seed):
    rng = np.random.default_rng([32871,seed])
    yy = y.reshape(-1,3,y.shape[1])
    pred = obs.reshape(yy.shape)
    mse = ((yy-pred)**2).mean()
    shuffled = np.array([np.mean((yy-pred[rng.permutation(len(yy))])**2) for _ in range(1999)])
    return mse, (1+np.sum(shuffled <= mse))/2000


def assess(pred, one, y, seed, stream):
    n = len(y)//3
    ix = boot(seed, n)
    rows = []
    for group, sl in GROUPS.items():
        risks = {}
        for name, (mu,var) in pred.items():
            if name == "unchanged_decoder" and group == "recent":
                continue
            risks[name] = by_id((((mu[:,sl]-y[:,sl])**2)+var[:,sl]).mean(1))
        for name, risk in risks.items():
            base = risks["population"]
            gain = base-risk
            lo, hi = interval(gain, ix)
            advantage = risks["short"]-risk
            min_a,max_a = interval(advantage, ix)
            if name in one:
                empirical, p = exchange(one[name][:,sl], y[:,sl], seed)
                panel_gain = base.mean()-empirical
            else:
                panel_gain = p = ""
            rows.append(dict(seed=seed, stream=stream, target=group, method=name, ids=n,
                             rms=np.sqrt(np.mean(y[:,sl]**2)), base=base.mean(),
                             mse=risk.mean(), gain=gain.mean(), relative=gain.mean()/base.mean(),
                             low=lo, high=hi, over_short=advantage.mean(), short_low=min_a,
                             short_high=max_a, one_panel_gain=panel_gain, one_panel_p=p))
    return rows


def run(seeds):
    train = data(a.TRAIN)
    out, detail = [], []
    for seed in seeds:
        ids, x = t.measure(seed, "ask")
        preds, checks, models = infer(train, x)
        drawn = panel(x,models,seed)
        for stream in ("original","independent"):
            other,y = t.measure(seed,stream)
            np.testing.assert_array_equal(ids, other)
            out.extend(assess(preds,drawn,y,seed,stream))
            for i in range(len(y)):
                detail.append(dict(seed=seed, stream=stream, island=ids[i//3], arm=a.ARMS[i%3],
                                  **{f"d{k}":v for k,v in enumerate(y[i])},
                                  **{f"native{k}":v for k,v in enumerate(drawn["native"][i])},
                                  **{name:np.mean((y[i,:8]-m[i,:8])**2+v[i,:8])
                                     for name,(m,v) in preds.items()}))
            print(seed, stream, "scored", flush=True)
    write("scores", out)
    write("predictions", detail)
    write("bounds", checks)


def pilot():
    # With a uniform prior over profiles, mean posterior predictions must recover the prior mean.
    avg, var = prior_decode(P)
    np.testing.assert_allclose(avg.mean(0), D.mean(0), atol=1e-13, rtol=0)
    mse = np.mean((avg-D)**2+var)
    np.testing.assert_allclose(mse, np.mean(D**2)-np.mean(avg**2+var), atol=1e-13)
    print("Count-grid probabilities and Bayes identities verified. Fixed expected risk:", mse)
    tr = data(a.TRAIN)
    infer(tr, tr[0][:8])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    if t.sys.argv[1:] == ["--pilot"]:
        pilot()
    elif not t.sys.argv[1:]:
        run(TEST)
    else:
        raise SystemExit("Usage: python -B score.py [--pilot]")

