"""Local accessibility experiment following the distant-tree branch."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from natural import (BOARD, CASES, DAY, DIST, FRESH, Garden, OLD, OUT as SOURCE,
                     X, Y, candidate, dl, np, read_trace, write_csv)

OUT = SOURCE.parent / "nearby"
BRANCHES = ("local", "mirror")


def design(seed, identity, early):
    site, count = candidate(early)
    axis = int(np.random.default_rng([26229, seed, int(identity)]).integers(2))
    if site is None:
        return dict(reason="no_site", group="none")
    tree = int(DIST[site, OLD].argmin())
    xy = [int(X[site]), int(Y[site])]
    step = -2 if xy[axis] > 0 else 2
    xy[axis] += step
    new = BOARD.index[tuple(xy)]
    xy[axis] += step
    other = BOARD.index[tuple(xy)]
    less = int(((early[:, 5] <= 10) & (early[:, 0] == other) & (early[:, 15] == 1)).sum())
    assert DIST[new, site] == DIST[new, other] == 2
    return dict(reason="ok" if count > less else "tie", axis=axis, tree=tree,
                group="tree" if site in OLD else "other", site=site, new=new,
                other=other, site_min=count*10, other_min=less*10)


def layout(plan, branch):
    def place(i):
        xy = [int(X[i]), int(Y[i])]
        if branch == "mirror":
            xy[1-plan["axis"]] *= -1
        return BOARD.index[tuple(xy)]

    trees = [place(i) for i in OLD]
    trees[plan["tree"]] = place(plan["new"])
    a, b = place(plan["site"]), place(plan["other"])
    assert DIST[a, trees[plan["tree"]]] == DIST[b, trees[plan["tree"]]] == 2
    return trees, a, b


def setup(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    p = Garden.load(SOURCE / f"end58-{key}")
    assert p.tick == 58*DAY and p.width == 21 and (p.tree == OLD).all()
    early = read_trace("early", key, p.ids)
    group = str(seed) if seed in (12301, 26219, 26227) else "old"
    rows = [dict(cohort=group, seed=seed, id=int(i), arm=arm, **design(seed, i, trace))
            for i, trace in zip(p.ids, early)]
    return key, p, rows


def simulate(case):
    key, p, rows = setup(case)
    choose = [i for i, r in enumerate(rows) if r["reason"] == "ok"]
    if not choose:
        return
    for branch in BRANCHES:
        q = p.select(choose)
        q.tree[:] = [layout(rows[i], branch)[0] for i in choose]
        trace = q.run(7*DAY)
        q.save(OUT / f"end-{branch}-{key}")
        np.savez_compressed(OUT / f"{branch}-{key}", ids=q.ids, trace=trace,
                            columns=np.array(dl.NAMES))
    print(key, flush=True)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(simulate, CASES+FRESH))


def evaluate(trace, tree, a, b):
    meal = np.flatnonzero(trace[:, 5] == 11+tree)
    result = dict(a=a, b=b, alive=int(trace[-1, 15]), ate=int(meal.size > 0))
    if not meal.size:
        return result
    first = int(meal[0])
    assert trace[first, 0] == trace[first, 10+tree]
    after = trace[first+1:]
    free = after[after[:, 5] <= 10, 0]
    hits = free[(free == a) | (free == b)]
    score = (1 if hits[0] == a else -1) if hits.size else 0
    return dict(**result, meal_tick=first, score=score, a_first=int(score == 1),
                b_first=int(score == -1), neither=int(score == 0),
                a_any=int((free == a).any()), b_any=int((free == b).any()))


def records(case):
    key, p, rows = setup(case)
    valid = [r for r in rows if r["reason"] == "ok"]
    if valid:
        for branch in BRANCHES:
            with np.load(OUT / f"{branch}-{key}") as z:
                np.testing.assert_array_equal(z["ids"], [r["id"] for r in valid])
                for r, trace in zip(valid, z["trace"], strict=True):
                    trees, a, b = layout(r, branch)
                    assert (trace[:, 10:12] == trees).all()
                    result = evaluate(trace, r["tree"], a, b)
                    r.update({branch+"_"+k: v for k, v in result.items()})
        for r in valid:
            r["paired"] = int(r["local_ate"] and r["mirror_ate"])
            if r["paired"]:
                r["effect"] = r["local_score"] - r["mirror_score"]
    return rows


def summarize(rows):
    for cohort in ("old", "26219", "26227"):
        for group in ("tree", "other"):
            batch = [r for r in rows if r["cohort"] == cohort and r["group"] == group]
            if not batch:
                continue
            ids = sorted({(r["seed"], r["id"]) for r in batch})
            index = {identity: i for i, identity in enumerate(ids)}
            n = len(ids)
            rng = np.random.default_rng(26230)
            draws = rng.multinomial(n, np.full(n, 1/n), size=5000).astype(float)
            stats = {}
            for row in batch:
                fields = dict(matched=int(row["reason"] == "ok"))
                if fields["matched"]:
                    fields.update({k: row[k] for k in ("local_ate", "mirror_ate", "paired",
                                                       "local_alive", "mirror_alive")})
                    if row["paired"]:
                        fields.update(effect=row["effect"])
                        for branch in BRANCHES:
                            for name in ("a_first", "b_first", "neither", "score", "a_any", "b_any"):
                                key = branch+"_"+name
                                fields[key] = row[key]
                for name, val in fields.items():
                    if name not in stats:
                        stats[name] = np.zeros((n, 2))
                    stats[name][index[row["seed"], row["id"]]] += (val, 1)
            for name, data in stats.items():
                total, den = data.sum(0)
                sums, counts = (draws @ data).T
                ok = counts > 0
                lo, hi = np.percentile(sums[ok]/counts[ok], [2.5, 97.5])
                yield dict(cohort=cohort, group=group, measure=name, paths=int(den),
                           identities=np.count_nonzero(data[:, 1]), total=int(total),
                           mean=total/den, lower=lo, upper=hi)


def check():
    z = np.zeros((5, 16))
    z[:, 0] = [1, 3, 2, 1, 2]
    z[:, 5] = [0, 11, 14, 1, 2]
    z[:, 10] = 3
    assert not evaluate(z[:1], 0, 1, 2)["ate"]
    assert evaluate(z[:3], 0, 1, 2)["neither"]
    assert evaluate(z, 0, 1, 2)["score"] == 1
    assert evaluate(z, 0, 2, 1)["score"] == -1
    assert evaluate(z, 0, 1, 2)["b_any"]


def report():
    check()
    rows = [r for case in CASES+FRESH for r in records(case)]
    columns = dict.fromkeys(k for r in rows for k in r)
    write_csv(OUT / "individual.csv", [columns | r for r in rows])
    write_csv(OUT / "summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    if not parser.parse_args().report:
        run()
    report()
