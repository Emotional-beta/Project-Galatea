"""004-F. Separate table, basket and tree meals in paired child histories."""
import visit_health
from visit_base import OPEN, SPAN, np
from visit_stats import denominator


def measure(z, ids):
    ids = list(ids)
    rows = visit_health.measure(z, ids)
    for i, row in zip(ids, rows):
        trace = z["trace"][i]
        table = z["table_eat"][i].astype(bool)
        basket = z["eat"][i].astype(bool)
        kind, fertile = z["kind"][i], z["fertile"][i]
        assert kind in (0, 1) and fertile in (0, 1)
        assert not (table & basket).any()
        assert (trace[table, 5] == 11 + kind).all()
        meals = np.isin(trace[:, 5], (11, 12))
        assert meals[basket].all()
        tree = meals & ~(table | basket)
        due = np.flatnonzero(table) + 2
        assert (due < SPAN).all()
        assert (trace[due, 12] == (28 if kind == fertile else 4)).all()

        for label, window in (("all", slice(0, SPAN)), ("open", slice(0, OPEN)),
                              ("after", slice(OPEN, SPAN))):
            n = int(table[window].sum())
            fields = dict(table=n, taken=int(n > 0), tree=int(tree[window].sum()),
                          table28=n if kind == fertile else 0,
                          table4=n if kind != fertile else 0)
            row.update({label + "_" + k: v for k, v in fields.items()})
    return rows


def bootstrap(rows, values):
    """Resample original neighborhoods, keeping all paired histories together."""
    if not rows:
        return []
    _, ix, n = np.unique([r["cluster"] for r in rows], return_inverse=True, return_counts=True)
    totals = np.zeros((len(n), values.shape[1]))
    np.add.at(totals, ix, values)
    draws = np.random.default_rng(404412).integers(len(n), size=(5000, len(n)))
    counts = np.bincount((draws + len(n)*np.arange(len(draws))[:, None]).ravel(),
                         minlength=draws.size).reshape(draws.shape)
    dist = (counts @ totals) / (counts @ n)[:, None]
    bounds = np.quantile(dist, [.025, .975], axis=0)
    return list(zip(values.mean(0), bounds[0], bounds[1]))


def paired(rows, labels, comparison):
    if not rows:
        return []
    metrics = [k[5:] for k in rows[0] if k.startswith("live_") and not k.startswith("live_elder_")]
    live, control = [np.array([[r[prefix + "_" + k] for k in metrics] for r in rows], float)
                     for prefix in ("live", comparison)]
    # Meal counts describe uptake. Only costs and time at low energy reverse sign.
    diffs = live - control
    lower = {"cost", "deficit", "pressure", "low"}
    diffs[:, [k.split("_")[-1] in lower for k in metrics]] *= -1
    common = dict(labels, **denominator(rows), comparison=comparison)
    out = []
    for j, (mean, lo, hi) in enumerate(bootstrap(rows, diffs)):
        diff = diffs[:, j]
        out.append(dict(common, metric=metrics[j], live=live[:, j].mean(),
                        control=control[:, j].mean(), diff=mean, lo=lo, hi=hi,
                        positive=int((diff > 0).sum()), equal=int((diff == 0).sum()),
                        negative=int((diff < 0).sum())))
    return out
