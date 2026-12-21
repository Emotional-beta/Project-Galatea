"""Evaluate held-out interventions and linear forecast errors."""
import csv
from replay import HERE, TEST, TRAIN, np


def read(seed):
    with np.load(HERE/f"{seed}.npz") as f:
        rows = {k: f[k].reshape((3, 256)+f[k].shape[1:]).swapaxes(0, 1) for k in f}
    assert (rows["ids"] == rows["ids"][:, :1]).all()
    for day in ("86", "100"):
        for kind in ("active", "fixed", "base"):
            p = rows[kind+day]
            rows[kind+day+"D"] = (p[..., 0, :]-p[..., 1, :]).reshape(256, 3, 8)
    return {k: v.reshape(768, -1).astype(float) for k, v in rows.items()}


def decoder(tr, outcome, reset):
    x = tr["reset" if reset else "answers"]
    y = tr[outcome]
    z, b = x-x.mean(0), y-y.mean(0)
    cov = z.T@z
    if reset:
        cov += np.diag((x*(1-x)).sum(0))
    coef = np.linalg.solve(cov, z.T@b)
    return lambda a: y.mean(0)+(a-x.mean(0))@coef


def evaluate(tr, seed):
    test = read(seed)
    idx = np.random.default_rng([48611, seed]).integers(256, size=(3000, 256))
    weights = np.vstack([np.ones(256), np.stack([np.bincount(i, minlength=256) for i in idx])])/256
    stats = []

    def mean(x):
        return weights@x.reshape(256, 3, -1).mean(axis=1)

    def mse(x, y):
        return mean((x-y)**2).mean(1)

    def report(item, values):
        lo, hi = np.quantile(values[1:], [.025, .975])
        stats.append(dict(seed=seed, item=item, value=values[0], low=lo, high=hi))

    for day in ("86", "100"):
        for target in (day+"D", day):
            y = test["base"+target]
            sd = np.sqrt((mean(y*y)-mean(y)**2).mean(1))
            report(target+"_sd", sd)
            for mode in ("active", "fixed"):
                delta = np.sqrt(mse(test[mode+target], y))
                report(target+"_"+mode+"_rms", delta)
                report(target+"_"+mode+"_ratio", delta/sd)
                # Exploratory after the first cohort. Is it a shift shared by all?
                if target == "100D":
                    change = test[mode+target]-y
                    report(target+"_"+mode+"_shared_share", (mean(change)**2).mean(1)/delta**2)
            report(target+"_active_vs_fixed", np.sqrt(mse(test["active"+target], test["fixed"+target])))
    for mode in ("active", "fixed"):
        for metric in ("split", "fraction"):
            report(mode+"_"+metric, mean(test[mode+metric]).ravel())

    reset = decoder(tr, "base100D", True)
    wrong = reset(test["answers"])
    reference = reset(test["reset_answers"])
    report("base_reset_reference", mse(reference, test["base100D"]))
    for kind in ("base", "active"):
        key = kind+"100D"
        y = test[key]
        real = decoder(tr, key, False)(test["answers"])
        for pred in (wrong, reference, real):
            assert np.max(abs(pred)) <= 1
        loss = mse(real, y)
        report(kind+"_refit", loss)
        for tag, forecast in (("wrong", wrong), ("prior", tr[key].mean(0))):
            err = mse(forecast, y)
            report(kind+"_"+tag, err)
            report(kind+"_gain_vs_"+tag, err-loss)
    return stats


if __name__ == "__main__":
    old = list(map(read, TRAIN))
    tr = {k: np.concatenate([v[k] for v in old]) for k in old[0]}
    rows = [r for seed in TEST for r in evaluate(tr, seed)]
    with (HERE/"results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
