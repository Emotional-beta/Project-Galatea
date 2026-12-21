"""004-H. Natural five-tick peer histories and simultaneous estimates on tick six."""
from canopy_score import bootstrap
from canopy_sense import XY
from glimpse_base import (BEGIN, BLOCKS, DAY, JOBS, OUT, SPAN, csvout, eq, folder, np,
                          roster, run_jobs, save, token)
from glimpse_old import windows
from visit_stats import denominator

STAGES = {"early": (0, 1), "late": (2, 3), "all": tuple(range(BLOCKS))}
GROUPS = ("initial", "replication", "pooled")
OUTCOMES = ("still", "actual", "estimate", "mse")


def extract(actor, partner, prediction, dark, begin):
    """tick is the fifth tick. Only windows with a sixth tick that day are eligible."""
    w = windows(actor, partner, begin)
    keep = dark[w["id"]] & ((w["tick"] - begin) % DAY < DAY - 1)
    w = {k: a[keep] for k, a in w.items()}
    i, j = w["id"], w["tick"] - begin + 1
    eq(partner[i, j], w["peer"])
    sixth = actor[i, j]
    seen = sixth >= 0
    pred = prediction[i[seen], j[seen]].astype(float)
    assert np.isfinite(pred).all()
    target, position = XY[w["site"][seen]], XY[sixth[seen]]

    def projection(x):
        return (x * target).sum(1) / (target ** 2).sum(1)

    w.update(sixth=sixth, visible=seen, estimate_xy=np.full((len(i), 2), np.nan))
    w["estimate_xy"][seen] = pred
    for k, a in zip(OUTCOMES, (sixth[seen] == w["site"][seen], projection(position),
                               projection(pred), ((position - pred) ** 2).mean(1))):
        w[k] = np.full(len(i), np.nan)
        w[k][seen] = a
    return w


def paired_people(w, eligible, metrics):
    """One job at a time. Group by person, peer, site and frequency before averaging."""
    ix = np.flatnonzero(eligible)
    keys = np.column_stack([w[k][ix] for k in ("id", "peer", "site", "count")])
    cells, inverse = np.unique(keys, axis=0, return_inverse=True)
    index = (inverse, w["returned"][ix].astype(int))
    counts = np.zeros((len(cells), 2), int)
    sums = np.zeros((len(cells), 2, len(metrics)))
    np.add.at(counts, index, 1)
    np.add.at(sums, index, np.column_stack([w[k][ix] for k in metrics]))
    both = (counts > 0).all(1)
    people = cells[both, 0]
    means = sums[both] / counts[both, :, None]
    for person in np.unique(people):
        take = people == person
        yield person, take.sum(), counts[both][take].sum(0), means[take].mean(0)


def window_path(job):
    return OUT / "window" / token(*job)


def batch(job):
    records = {r["id"]: r for r in roster() if r["dark"] and (r["seed"], r["arm"]) == job}
    blocks = []
    for b in range(BLOCKS):
        with np.load(folder("linked", b) / "light" / token(*job)) as z:
            eq(z["ids"], np.arange(len(z["dark"])))
            eq(np.flatnonzero(z["dark"]), sorted(records))
            begin = int(z["begin"])
            assert begin == BEGIN + b * SPAN
            blocks.append(extract(z["actor"], z["partner"], z["peer_prediction"], z["dark"], begin))
    w = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    w["block"] = (w["tick"] - BEGIN) // SPAN
    save(window_path(job), seed=job[0], arm=job[1], **w)
    return summarize_job(w, records)


def summarize_job(w, records):
    group = next(iter(records.values()))["group"]
    raw, pairs = {}, []
    for stage, blocks in STAGES.items():
        period = np.isin(w["block"], blocks)
        for count in (2, 3, "all"):
            use = period if count == "all" else period & (w["count"] == count)
            for flag, label in enumerate(("stay", "returned")):
                subset = use & (w["returned"] == flag)
                seen = subset & w["visible"]
                raw[group, stage, count, label] = (subset.sum(), seen.sum(), w["still"][seen].sum())
            for metrics, mask in ((("visible",), use), (OUTCOMES, use & w["visible"])):
                for i, n, sizes, values in paired_people(w, mask, metrics):
                    pairs.append(dict(records[i], stage=stage, count=count, metrics=metrics,
                                      cells=n, sizes=sizes, values=values))
    return raw, pairs


def summarize(jobs):
    raw, paired = [], []
    for group in GROUPS:
        people = [r for _, rows in jobs for r in rows if group in ("pooled", r["group"])]
        for stage in STAGES:
            for count in (2, 3, "all"):
                labels = dict(group=group, stage=stage, count=count)
                for kind in ("stay", "returned"):
                    totals = np.zeros(3, int)
                    for data, _ in jobs:
                        for (g, s, c, k), v in data.items():
                            if group in ("pooled", g) and (s, c, k) == (stage, count, kind):
                                totals += np.asarray(v, int)
                    total, seen, still = totals
                    raw.append(dict(labels, kind=kind, windows=total, visible=seen, still=still,
                                    visible_rate=seen/total if total else "", still_rate=still/seen if seen else ""))
                for metrics in (("visible",), OUTCOMES):
                    rows = [r for r in people if (r["stage"], r["count"], r["metrics"]) == (stage, count, metrics)]
                    base = dict(labels, **denominator(rows), cells=sum(r["cells"] for r in rows),
                                stay_n=sum(r["sizes"][0] for r in rows), returned_n=sum(r["sizes"][1] for r in rows))
                    if not rows:
                        paired.extend(dict(base, metric=k, stay="", returned="", diff="", lo="", hi="")
                                      for k in metrics)
                        continue
                    values = np.stack([r["values"] for r in rows])
                    bounds = bootstrap(rows, values[:, 0] - values[:, 1], seed=404609)
                    for k, (stay, back), (diff, lo, hi) in zip(metrics, values.mean(0).T, bounds):
                        paired.append(dict(base, metric=k, stay=stay, returned=back, diff=diff, lo=lo, hi=hi))
    return raw, paired


def window(workers):
    reports = summarize(run_jobs(batch, JOBS, workers))
    files = [window_path(job) for job in JOBS]
    for name, rows in zip(("window_raw", "window_paired"), reports):
        path = OUT / (name + ".csv")
        csvout(path, rows)
        files.append(path)
    return files
