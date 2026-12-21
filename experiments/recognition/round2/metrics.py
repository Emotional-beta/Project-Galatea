"""Expected square risk for a fixed-budget, independent reset questionnaire."""
import csv
import json
from itertools import product
import assay as a
from assay import np, HERE, HU, HT, DT, PROJECTION
from design import fit, predictions, loss, max_abs

BANK = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
SEL = BANK["selected"]
WEIGHTS = np.array(BANK["lag_model"])
assert BANK["training"] == list(a.TRAIN) and BANK["nonbalanced"] == list(a.U)
LAG2D = HT.T @ DT
PRIMARY = WEIGHTS @ LAG2D
OUT = HERE/"results"


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def by_id(x):
    return x.reshape(-1, 3).mean(1)


def boot(seed, n):
    return np.random.default_rng([20261220, seed]).integers(n, size=(3000, n))


def interval(x, ix):
    return np.percentile(x[ix].mean(1), [2.5, 97.5]).tolist()


def training():
    tr = a.data(a.TRAIN, tasks=("query", "fit", "target"))
    for j in range(2):
        predicted = fit(tr["X"][:, SEL], tr["fit"][:, j]@PROJECTION)
        np.testing.assert_allclose(WEIGHTS[j], predicted, rtol=1e-9, atol=1e-12)
    return tr


def pooled(x, y):
    # E[grand mean | person] and E[var(grand mean | person)].
    z = x.mean(1, keepdims=True)
    noise = (x*(1-x)).sum()/(8*x.shape[1]**2)
    zm = z-z.mean()
    slope = (zm.T@(y-y.mean(0)))/((zm**2).sum()+noise)
    return np.vstack((y.mean(0)-z.mean()*slope, np.repeat(slope/x.shape[1], x.shape[1], axis=0)))


def permutation(y, m, v, seed):
    # The within-batch donor keeps its own binomial variance. It cancels on averaging.
    y, m = y.reshape(-1, 3, 6), m.reshape(-1, 3, 6)
    assert m.shape == y.shape
    rng = np.random.default_rng([42162, seed])
    own = np.mean((m-y)**2)
    null = np.array([np.mean((m[rng.permutation(len(m))]-y)**2) for _ in range(1999)])
    cen = lambda x: x-x.mean(1, keepdims=True)
    within = np.mean(cen(y)**2 - cen(m-y)**2) - (2/3)*v.mean()
    return dict(permutation_p=(1+np.sum(null <= own))/2000,
                change_if_swapped=null.mean()-own, within_gain=within)


def risk_table(tr, test, seed, stream):
    n = len(test["X"])//3
    assert n*3 == len(test["X"]) and len(np.unique(test["island"])) == n
    ix = boot(seed, n)
    rows, stats, draws, details = [], [], [], []
    for j, target in enumerate(("order", "covered")):
        key = dict(seed=seed, stream=stream, target=target)
        labels = tr["target"][:, j]@DT
        y = test["target"][:, j]@DT
        proxy = tr["fit"][:, j]@PROJECTION@LAG2D
        xtr, x = tr["X"][:, SEL], test["X"][:, SEL]
        mean, var = predictions(x, PRIMARY[j])
        primary = by_id(((mean-y)**2+var).mean(1))
        base = by_id(((labels.mean(0)-y)**2).mean(1))
        ref = by_id(((proxy.mean(0)-y)**2).mean(1))
        controls = {"strong_mean": base, "unseen_mean": ref, "selected": primary}
        bounds = {"selected": max_abs(PRIMARY[j])}
        for name, x1, x2, beta, reps in (
            ("pooled", xtr, x, pooled(xtr, proxy), 8),
            ("short", tr["previous"], test["previous"], fit(tr["previous"], proxy, 16), 16),
            ("supervised", xtr, x, fit(xtr, labels), 8),
            ("exact_probabilities", xtr, x, fit(xtr, proxy, np.inf), np.inf)):
            controls[name] = by_id(loss(x2, beta, y, reps))
            bounds[name] = max_abs(beta)
        # Expected risk over banks; no per-subject selection using their results.
        for name in ("random", "matched", "by_sd"):
            banks = BANK[name] if name != "by_sd" else [BANK[name]]
            total, bound = np.zeros(n), 0.
            for ids in banks:
                coef = fit(tr["X"][:, ids], proxy)
                total += by_id(loss(test["X"][:, ids], coef, y))
                bound = max(bound, max_abs(coef))
            controls[name] = total/len(banks)
            bounds[name] = bound
        for name, risk in controls.items():
            if name != "exact_probabilities" and name in bounds:
                assert bounds[name] <= 1
            gain = base-risk
            lo, hi = interval(gain, ix)
            gap = risk-primary
            low, high = interval(gap, ix)
            rows.append(dict(**key, model=name, n=n, mse=risk.mean(), gain=gain.mean(),
                             relative=gain.mean()/base.mean(), low=lo, high=hi,
                             selected_advantage=gap.mean(), advantage_low=low,
                             advantage_high=high, abs_limit=bounds.get(name, "")))
        stats.append(dict(**key, n=n, mse=primary.mean(), rms=np.sqrt(np.mean(y**2)),
                          noiseless_part=np.mean((mean-y)**2), answer_variance=var.mean(),
                          **permutation(y, mean, var, seed)))
        # Same measured answers for both target types and both future streams.
        rng = np.random.default_rng([80199, seed])
        for panel in range(128):
            counts = rng.binomial(8, x)
            m = PRIMARY[j, 0]+(counts/8)@PRIMARY[j, 1:]
            risk = by_id(((m-y)**2).mean(1))
            gains = base-risk
            draws.append(dict(**key, panel=panel, gain=gains.mean(), mse=risk.mean()))
            if panel == 0:
                for i in range(len(y)):
                    details.append(dict(**key, island=test["island"][i], arm=test["arm"][i],
                                        **{f"answers{k}": v for k, v in enumerate(counts[i])},
                                        **{f"d{k}": v for k, v in enumerate(y[i])},
                                        **{f"hat{k}": v for k, v in enumerate(m[i])},
                                        **{f"population{k}": v for k, v in enumerate(labels.mean(0))},
                                        expected_loss=((mean[i]-y[i])**2+var[i]).mean()))
    return rows, stats, draws, details


def check_exact():
    # Enumerate the entire 9^4 response support for a nontrivial example.
    from math import comb
    counts = np.array(list(product(range(9), repeat=4)))
    coef = PRIMARY[0]
    x = np.array([.33, .48, .57, .61])
    y = np.arange(6)*.01
    coeff = np.array([comb(8, i) for i in range(9)])[counts]
    weight = (coeff*x**counts*(1-x)**(8-counts)).prod(1)
    np.testing.assert_allclose(weight.sum(), 1, rtol=1e-13)
    brute = np.sum(weight*((coef[0]+(counts/8)@coef[1:]-y)**2).mean(1))
    np.testing.assert_allclose(brute, loss(x[None, :], coef, y[None, :])[0], rtol=1e-13)
    assert max_abs(coef) <= 1


if __name__ == "__main__":
    check_exact()
    print("9^4 complete-panel check passed.")

