"""Per-seed accounting and paired, delete-one-cohort intervals."""
import csv
import numpy as np
from free_life import HERE, PILOT, SEEDS, PLANS, MODES, ADULT


def load(seeds):
    batches = []
    for seed in seeds:
        with np.load(HERE / f"free-{seed}.npz") as f:
            batches.append(dict(f))
    return {k: np.concatenate([d[k] for d in batches]) for k in batches[0]}


def save(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def totals(label, d):
    for name in PLANS:
        def x(k):
            return d[name + "_" + k]
        adult = x("adult")
        for mode in MODES:
            def y(k):
                return x(mode + "_" + k)
            probe = y("probe")
            after = y("after") > 0
            yield dict(batch=label, plan=name, mode=mode, births=len(adult),
                       entered=d["entered"].sum(), grown=x("grown").sum(), adult=adult.sum(),
                       **{f"lost_{j}": ((x("misses") == j) & d["entered"]).sum() for j in range(7)},
                       full24=(x("opportunities") >= 24).sum(),
                       adult24=(adult & (x("opportunities") >= 24)).sum(),
                       adult_mean_opps=x("opportunities")[adult].mean(),
                       adult_mean_gap=(ADULT-x("last_miss")[adult]).mean() if PLANS[name] else "",
                       adult_mean_wash_good=x("wash_good")[adult].mean(),
                       adult_mean_energy=x("energy")[adult].mean(),
                       probe=(probe > 0).sum(), probe_mean_energy=y("probe_energy")[probe > 0].mean(),
                       next_pick=(y("next") > 0).sum(), next_alt=y("next_alt").sum(),
                       after_pick=after.sum(), after_alt=y("after_alt").sum(),
                       after_hungry=(after & (y("after_energy") < 80)).sum(),
                       after_other_swallow=(after & (y("intervening") > 0)).sum(),
                       alive=y("alive").sum())


def contrasts(d):
    a, b = "cluster_", "scatter_"
    eligible = d["entered"]
    both = d[a+"adult"] & d[b+"adult"]
    full = both & (d[a+"opportunities"] >= 24) & (d[b+"opportunities"] >= 24)
    seed = np.repeat(list(SEEDS), len(both)//len(SEEDS))
    def diff(label, mask, x, y):
        z = x.astype(float) - y
        loo = np.array([z[mask & (seed != j)].mean() for j in SEEDS])
        delta = z[mask].mean()
        radius = 2.364624 * np.sqrt(7/8 * np.sum((loo - loo.mean())**2))
        return dict(endpoint=label, pairs=mask.sum(), cluster=x[mask].sum(), scatter=y[mask].sum(),
                    pp=100*delta, low=100*(delta-radius), high=100*(delta+radius),
                    **{str(j):100*z[mask & (seed == j)].mean() for j in SEEDS})
    for key in ("adult", "once_after_alt", "stable_alive", "once_alive", "reverse_alive"):
        for pop, mask in (("birth", np.ones_like(both)), ("entered", eligible)):
            yield diff(key+"_"+pop, mask, d[a+key], d[b+key])
    for mode in MODES:
        key = mode + "_alive"
        yield diff(key+"_full", full, d[a+key], d[b+key])
    for pick in ("next", "after"):
        key = "once_" + pick
        paired = full & (d[a+key]>0) & (d[b+key]>0)
        x, y = d[a+key+"_alt"], d[b+key+"_alt"]
        yield diff(key+"_paired", paired, x, y)
        clean = paired.copy()
        for p in (a,b):
            clean &= d[p+"once_intervening"] == 0
            clean &= d[p+"once_after"] > 0
            clean &= d[p+"once_after_energy"] < 80
        if pick == "after":
            yield diff(key+"_hungry_no_intervening", clean, x, y)
            similar = (np.abs(d[a+"last_miss"] - d[b+"last_miss"]) <= 16)
            similar &= np.abs(d[a+"once_probe_energy"] - d[b+"once_probe_energy"]) <= 10
            yield diff(key+"_similar", paired & similar, x, y)
        ref = "stable_" + pick
        shared = paired & (d[a+ref]>0) & (d[b+ref]>0)
        u, v = d[a+ref+"_alt"], d[b+ref+"_alt"]
        yield diff(ref+"_shared", shared, u, v)
        yield diff(key+"_shared", shared, x, y)
        yield diff(pick+"_once_minus_stable", shared, x-u, y-v)


if __name__ == "__main__":
    pooled = load(SEEDS)
    rows = [row for j in (PILOT, *SEEDS) for row in totals(j, load([j]))]
    save("totals.csv", rows + list(totals("pooled", pooled)))
    save("paired.csv", list(contrasts(pooled)))
