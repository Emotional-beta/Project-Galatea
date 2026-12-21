"""Post hoc diagnostics in AFTER.md. Run with python -B after.py."""
import csv
from itertools import product
import metrics as m
from metrics import a, np

BUDGETS = (8, 32, 128, 512, 2048, np.inf)


def ids(x):
    return m.by_id(x.mean(1))


def add(row, label, x, ix):
    row[label] = x.mean()
    row[label+"_low"], row[label+"_high"] = m.interval(x, ix)


def spread(y, baseline, ix):
    grouped = y.reshape(-1, 3, 6)
    mean = grouped.mean(1)
    within = ((grouped-mean[:, None])**2).mean((1,2))
    between = ((mean-mean.mean(0))**2).mean(1)
    bias = ((mean.mean(0)-baseline)**2).mean()
    np.testing.assert_allclose(between.mean()+within.mean()+bias, ((y-baseline)**2).mean())
    row = dict(mean_shift_sq=bias)
    add(row, "within", within, ix)
    # Re-estimate each batch center inside each bootstrap draw.
    centered = mean-mean.mean(0)
    bootstrap = between[ix].mean(1) - (centered[ix].mean(1)**2).mean(1)
    row["between"] = between.mean()
    row["between_low"], row["between_high"] = np.percentile(bootstrap, [2.5,97.5])
    row["within_share"] = within.mean()/(within.mean()+between.mean())
    return row


def replay(y, z, baseline, ix):
    base = ids(((y-baseline)**2+(z-baseline)**2)/2)
    variance = ids((y-z)**2/2)
    floor = variance/2
    np.testing.assert_allclose(floor+ids(((y+z)/2-baseline)**2), base, atol=1e-16)
    row = {}
    for name, value in (("base", base), ("variance", variance), ("floor", floor),
                        ("base_minus_variance", base-variance)):
        add(row, name, value, ix)
    ratio = variance[ix].mean(1)/base[ix].mean(1)
    row["variance_share"] = variance.mean()/base.mean()
    row["share_low"], row["share_high"] = np.percentile(ratio, [2.5, 97.5])
    return row


def questionnaire(key, seed, x, y, base, j, ix, scores):
    mean, var = m.predictions(x, m.PRIMARY[j])
    integrated = ids((mean-y)**2 + var)
    np.testing.assert_allclose(integrated.mean(), float(scores["mse"]), atol=1e-16)
    rng = np.random.default_rng([80199, seed])
    # A common panel for both futures and targets, as in metrics.risk_table.
    counts = rng.binomial(8, x, size=(128,)+x.shape)
    pred = m.PRIMARY[j,0]+(counts/8)@m.PRIMARY[j,1:]
    risk = ((pred-y)**2).mean((1,2))
    actual = ids((pred[0]-y)**2)
    gain = base.mean()-risk
    np.testing.assert_allclose(actual.mean(), risk[0])
    actual_perm = m.permutation(y, pred[0], np.zeros_like(y), seed)
    row = dict(**key, integrated_gain=(base-integrated).mean(),
               integrated_p=float(scores["permutation_p"]), integrated_within=float(scores["within_gain"]),
               panel0_p=actual_perm["permutation_p"], panel0_within=actual_perm["within_gain"],
               panel0_swap=actual_perm["change_if_swapped"], panel0_mse=actual.mean(),
               panel_mean=gain.mean(), panel_sd=gain.std(ddof=1), panel_mcse=gain.std(ddof=1)/np.sqrt(128),
               positive=int((gain>0).sum()), reached=int((gain>=.0001).sum()))
    add(row, "panel0_gain", base-actual, ix)
    row["panel_p025"], row["panel_p975"] = np.percentile(gain, [2.5,97.5])
    row["mc_z"] = (gain.mean()-row["integrated_gain"])/row["panel_mcse"]
    return row, gain


def budget_table(key, xtr, lag, x, y, base, j, ix, seed):
    corners = np.array(list(product([0,1], repeat=4)))
    for n in BUDGETS:
        reps = n/4
        beta = m.fit(xtr, lag, reps) @ m.LAG2D
        if n == 32:
            np.testing.assert_allclose(beta, m.PRIMARY[j], atol=1e-13)
        expected, variance = m.predictions(x, beta, reps)
        risk = ids((expected-y)**2+variance)
        hull = beta[0]+corners@beta[1:]
        np.testing.assert_allclose(abs(hull).max(), m.max_abs(beta))
        if np.isfinite(reps):
            rng = np.random.default_rng([80199, seed])
            freq = rng.binomial(int(reps), x, size=(128,)+x.shape)/reps
            pred = beta[0]+freq@beta[1:]
        else:
            pred = expected[None]
        row = dict(**key, budget=n, mse=risk.mean(), answer_noise=variance.mean(),
                   mean_prediction_error=((expected-y)**2).mean(), hull_low=hull.min(), hull_high=hull.max(),
                   mean_min=expected.min(), mean_max=expected.max(), measured_min=pred.min(),
                   measured_max=pred.max(), measured_count=pred.size, outside=int((abs(pred)>1).sum()))
        add(row, "gain", base-risk, ix)
        row["relative"] = row["gain"]/base.mean()
        yield row


def run():
    tr = m.training()
    with (m.OUT/"within.csv").open(encoding="utf-8") as f:
        scores = {(int(r["seed"]), r["stream"], r["target"]): r for r in csv.DictReader(f)}
    with (m.OUT/"panels.csv").open(encoding="utf-8") as f:
        known = {(int(r["seed"]), r["stream"], r["target"], int(r["panel"])): float(r["gain"])
                 for r in csv.DictReader(f)}
    tables = {k: [] for k in ("budget", "panels", "variance", "replay", "projection")}
    for j, target in enumerate(("order", "covered")):
        labels = tr["target"][:,j]@a.DT
        baseline = labels.mean(0)
        lag = tr["fit"][:,j]@a.PROJECTION
        # Independent least-squares implementation includes the intercept.
        fit = np.linalg.lstsq(np.column_stack((np.ones(10),a.HU)), tr["fit"][:,j].T, rcond=None)[0]
        proxy = lag@m.LAG2D
        direct = (np.column_stack((np.ones(6),a.HT))@fit).T@a.DT
        np.testing.assert_allclose(proxy, direct, atol=1e-14, rtol=0)
        tables["projection"].append(dict(target=target, max_gap=abs(proxy-direct).max(),
            training_mse=((proxy-labels)**2).mean(), training_base=((labels-baseline)**2).mean(),
            min_proxy=proxy.min(), max_proxy=proxy.max(), outside=int((abs(proxy)>1).sum())))
        for seed in a.TEST:
            ypair = []
            for stream in ("original", "independent"):
                d = a.data((seed,), stream)
                if not ypair:
                    query = d
                for k in ("arm", "island", "X"):
                    np.testing.assert_array_equal(query[k], d[k])
                assert len(np.unique(d["island"])) == 256
                np.testing.assert_array_equal(d["arm"], np.tile(a.ARMS,256))
                assert (np.ptp(d["island"].reshape(-1,3), axis=1)==0).all()
                y = d["target"][:,j]@a.DT
                ypair.append(y)
                base = ids((y-baseline)**2)
                ix = m.boot(seed, len(base))
                x = d["X"][:,m.SEL]
                key = dict(seed=seed, stream=stream, target=target)
                tables["variance"].append(dict(**key, **spread(y, baseline, ix)))
                row, gain = questionnaire(key, seed, x, y, base, j, ix, scores[seed,stream,target])
                np.testing.assert_allclose(gain, [known[seed,stream,target,k] for k in range(128)],
                                           rtol=0, atol=1e-15)
                tables["panels"].append(row)
                tables["budget"].extend(budget_table(key, tr["X"][:,m.SEL], lag, x, y, base, j, ix, seed))
            tables["replay"].append(dict(seed=seed,target=target, **replay(*ypair, baseline, ix)))
    for name, rows in tables.items():
        m.write("after_"+name, rows)
        print(name,len(rows))


if __name__ == "__main__":
    assert __debug__
    run()
