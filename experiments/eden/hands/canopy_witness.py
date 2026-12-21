"""004-G. Refit the frozen landing probe with answers visible to the observer."""
import argparse
from collections import Counter

from canopy_base import (AUDITED, BEGIN, CYCLE, JOBS, OUT, ROOT, SCORED, SPAN,
                         check_snapshot, csvout, eq, folder, np, readnp, roster,
                         snapshot, token)
from canopy_score import bootstrap, choice_file, probe
from visit_stats import denominator

PLAN = OUT/"witness-plan.sha256"
DONE = OUT/"witness.sha256"
BRANCHES = ("linked", "separate")
RELATIONS = ("same", "mixed", "opposite")
COUNTS = ("early", "answered", "landings", "training", "together", "late", "late_landings")
DELAYS = dict(decision="answered", paired_decision="training", landing="training")


def relation(row, fertile):
    own = fertile[row["id"]] ^ row["mirror"]
    return RELATIONS[sum(int(own ^ fertile[row[k]]) for k in ("peer0", "peer1"))]


def first_answer(light, i, j, landing, partner):
    """Read the first clear, waking observation strictly after each decision."""
    ticks = (j-j%CYCLE)[:, None]+np.arange(CYCLE)
    visible = light["awake"] & ~light["dim"]
    valid = visible[i[:, None], ticks] & (ticks > j[:, None])
    seen = valid.any(axis=1)
    who = i[seen]
    when = ticks[seen, valid[seen].argmax(axis=1)]
    answer = np.full(len(i), -1, "i1")
    delay = np.full(len(i), -1, int)
    together = np.zeros(len(i), bool)
    answer[seen] = light["truth"][who, when]
    delay[seen] = when-j[seen]
    together[seen] = ((landing[seen] >= 0) & (light["actor"][who, when] == landing[seen])
                      & (light["partner"][who, when] == partner[seen]))
    return answer, delay, together


def observations(job, branch, data, rows):
    pieces = []
    for b in (0, 1):
        start = BEGIN+b*SPAN
        with np.load(folder(branch, b)/"light"/token(*job)) as f:
            assert int(f["begin"]) == start
            light = {k: f[k] for k in ("awake", "dim", "truth", "actor", "partner")}
            i, j = np.nonzero(f["first"] & light["awake"] & f["dark"][:, None])
            eq(np.flatnonzero(f["dark"]), [r["id"] for r in rows])
            if b == 0:
                fertile = f["fertile"]
            else:
                eq(fertile, f["fertile"])
        use = data["block"] == b
        eq(i, data["id"][use])
        eq(start+j, data["tick"][use])
        eq(light["partner"][i, j], data["partner"][use])
        assert light["dim"][i, j].all()
        pieces.append(first_answer(light, i, j, data["landing"][use], data["partner"][use]))
    answer, delay, together = (np.concatenate(parts) for parts in zip(*pieces))
    early = data["block"] < 2
    assert (np.diff(data["block"].astype(int)) >= 0).all()
    eq(answer[answer >= 0], data["truth"][early][answer >= 0])
    return fertile, answer, delay, together


def predictions(data, answer):
    early = data["block"] < 2
    late = ~early
    # Mask only fitting rows. All later decisions keep their original cues.
    training = data["landing"].copy()
    training[early] = np.where(answer >= 0, training[early], -1)
    labels = data["truth"].copy()
    labels[early] = np.where(answer >= 0, answer, 0)
    result = dict(chance=np.full(late.sum(), .5))
    for suffix, texture in (("", data["texture"]), ("_merged", np.zeros_like(data["texture"]))):
        x = dict(data, texture=texture)
        result["probe"+suffix] = probe(x)[late]
        result["witness"+suffix] = probe(dict(x, landing=training, truth=labels))[late]
    eq(result["probe"], data["probe"][late])
    return result


def measures(data, ids, answer, delay, together):
    early = data["block"] < 2
    landed = data["landing"] >= 0
    seen = answer >= 0
    training = landed[early] & seen
    i = data["id"]

    def total(index, weights):
        return np.bincount(index, weights=weights, minlength=int(ids.max())+1)[ids]

    a = dict(early=total(i, early), landings=total(i, early & landed),
             answered=total(i[early], seen), training=total(i[early], training),
             together=total(i[early], together), late=total(i, ~early),
             late_landings=total(i, ~early & landed))
    out = {k: v.astype(int) for k, v in a.items()}
    gaps = dict(decision=delay, paired_decision=np.where(training, delay, -1),
                landing=np.where(training, delay+data["tick"][early]-data["landed_at"][early], -1))
    for key, gap in gaps.items():
        assert ((gap == -1) | ((gap > 0) & (gap < CYCLE))).all()
        out[key+"_ticks"] = total(i[early], np.maximum(0, gap)).astype(int)
    for key, p in predictions(data, answer).items():
        out[key] = total(i[~early], (p-data["truth"][~early])**2)/np.maximum(1, out["late"])
    return out, gaps


def batch(job, histogram):
    rows = sorted((r for r in roster() if r["dark"] and (r["seed"], r["arm"]) == job),
                  key=lambda r: r["id"])
    ids = np.array([r["id"] for r in rows])
    assert len(ids) == 64
    for branch in BRANCHES:
        data = readnp(choice_file(branch, job))
        fertile, answer, delay, together = observations(job, branch, data, rows)
        values, gaps = measures(data, ids, answer, delay, together)
        for j, row in enumerate(rows):
            kind = relation(row, fertile)
            if branch == "linked":
                row["relation"] = kind
            else:
                assert row["relation"] == kind
            row.update({branch+"_"+k: v[j].item() for k, v in values.items()})
        by_id = {r["id"]: (r["group"], r["relation"]) for r in rows}
        i = data["id"][data["block"] < 2]
        for key, gap in gaps.items():
            histogram.update((*by_id[person], branch, key, int(t)) for person, t in
                             zip(i, gap) if t > 0)
    return rows


def contrasts():
    """Each difference is the reduction in squared error relative to the control."""
    for c in BRANCHES:
        for suffix in ("", "_merged"):
            yield c, "witness"+suffix, c, "chance"
            yield c, "probe"+suffix, c, "witness"+suffix
        for k in ("witness", "probe"):
            yield c, k, c, k+"_merged"
    for k in ("witness", "witness_merged"):
        yield "linked", k, "separate", k


def summarize(rows):
    effects, totals = [], []
    specs = list(contrasts())
    for group in ("initial", "replication", "pooled"):
        pool = [r for r in rows if group == "pooled" or group == r["group"]]
        for relation_name in ("all", *RELATIONS):
            part = [r for r in pool if relation_name == "all" or relation_name == r["relation"]]
            if not part:
                continue
            meta = dict(group=group, relation=relation_name, **denominator(part))

            def column(c, k):
                return np.array([r[c+"_"+k] for r in part])

            for c in BRANCHES:
                counts = {k: column(c, k).sum() for k in COUNTS}
                ticks = {k+"_ticks": column(c, k+"_ticks").sum() for k in DELAYS}
                totals.append(dict(meta, branch=c, **counts, **ticks))
            model = np.column_stack([column(c, k) for c, k, _, _ in specs])
            control = np.column_stack([column(d, ref) for _, _, d, ref in specs])
            stats = bootstrap(part, control-model, 404518)
            for j, (mean, lo, hi) in enumerate(stats):
                c, k, d, ref = specs[j]
                effects.append(dict(meta, branch=c, metric=k, control_branch=d, comparison=ref,
                                    brier=model[:, j].mean(), control=control[:, j].mean(),
                                    diff=mean, lo=lo, hi=hi))
    return effects, totals


def run():
    for path in (PLAN, SCORED, AUDITED):
        check_snapshot(path)
    if DONE.exists():
        check_snapshot(DONE)
        return
    histogram = Counter()
    rows = [r for job in JOBS for r in batch(job, histogram)]
    assert len(rows) == len({(r["seed"], r["arm"], r["id"]) for r in rows}) == 576
    effects, totals = summarize(rows)
    delays = [dict(group=g, relation=r, branch=c, origin=k, ticks=t, count=n)
              for (g, r, c, k, t), n in sorted(histogram.items())]
    for c in BRANCHES:
        for k, field in DELAYS.items():
            assert sum(d["count"] for d in delays if d["branch"] == c and d["origin"] == k) == sum(
                r[c+"_"+field] for r in rows)
    files = []
    for name, table in (("witness", effects), ("witness_people", rows),
                        ("witness_counts", totals), ("witness_delays", delays)):
        files.append(OUT/(name+".csv"))
        csvout(files[-1], table)
    snapshot(DONE, [PLAN, SCORED, AUDITED, ROOT/"canopy_witness.py",
                    ROOT/"test_canopy_witness.py", *files])
    check_snapshot(DONE)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["run"])
    cli.parse_args()
    run()
