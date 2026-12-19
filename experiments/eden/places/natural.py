"""002-B natural history. Use the unchanged 002-A Garden and its daily draws."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tomorrow"))
from garden import DAY, Garden, OUT as SOURCE, dl, grid, metrics, np, write_csv

OUT = HERE / "results" / "natural"
CASES = [(seed, arm) for seed in (12908, 15311, 12307, 26219, 12301) for arm in dl.ARMS]
BOARD = grid(21)
OLD = [BOARD.index[-9, -9], BOARD.index[9, 9]]
NEW = [BOARD.index[-9, 9], BOARD.index[9, -9]]


def run_case(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    src = OUT.parent / "birth" if seed == 26227 else SOURCE
    p = Garden.load(src / f"end-{key}")
    assert (p.tick, p.width, p.burn, p.stride) == (51*DAY, 21, .5, 8)
    assert (p.tree == OLD).all()
    for branch, save in (("early", "end58"), ("keep", "end65"), ("shift", "shift65")):
        if branch == "shift":
            p = Garden.load(OUT / f"end58-{key}")
            p.tree[:] = NEW
        trace = p.run(7*DAY)
        p.save(OUT / f"{save}-{key}")
        np.savez_compressed(OUT / f"{branch}-{key}", ids=p.ids, trace=trace,
                            columns=np.array(dl.NAMES))
    print(key, flush=True)


FRESH = [(26227, arm) for arm in dl.ARMS]


def simulate(cases):
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_case, cases))

X, Y = BOARD.X, BOARD.Y
DIST = abs(X[:, None] - X) + abs(Y[:, None] - Y)
WALLS = np.sort(np.array([10-X, 10+X, 10-Y, 10+Y]).T, axis=1)


def candidate(trace):
    free = (trace[:, 5] <= 10) & (trace[:, 15] == 1)
    counts = np.bincount(trace[free, 0].astype(int), minlength=len(X))
    return (int(counts.argmax()), int(counts.max())) if free.any() else (None, 0)


def match(site, start, trees):
    gap = abs(DIST[start] - DIST[start, site])
    valid = ((DIST[site] >= 3) & (gap <= 2) &
             (WALLS == WALLS[site]).all(1) &
             (DIST[:, trees] == DIST[site, trees]).all(1))
    return int(np.where(valid, gap, np.inf).argmin()) if valid.any() else None


def visits(trace, site, start):
    pos = np.r_[start, trace[:, 0].astype(int)]
    distance = DIST[site, pos]
    act = trace[:, 5]
    free = (act <= 10) & (trace[:, 15] == 1)
    # Collapse the trajectory to observations at the site or beyond its buffer.
    # Intervening one- and two-step movements cannot create another return.
    ix = np.flatnonzero((distance == 0) | (distance >= 3))
    home = distance[ix] == 0
    incoming = ix[1:][~home[:-1] & home[1:]] - 1
    returns = incoming[free[incoming]]
    away = np.flatnonzero(distance[1:] >= 3)
    departures = away[np.searchsorted(away, returns[returns < away[-1]])] if away.size else away
    eaten = np.cumsum((act == 11) | (act == 12)) > 0
    return dict(free_min=int((free & (distance[1:] == 0)).sum()*10),
                returns=len(returns), after_meal=int(eaten[returns].sum()),
                departures=len(departures), free_departures=int(free[departures].sum()))


def read_trace(branch, key, ids):
    with np.load(OUT / f"{branch}-{key}") as file:
        np.testing.assert_array_equal(file["ids"], ids)
        np.testing.assert_array_equal(file["columns"], dl.NAMES)
        return file["trace"]


def records(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    p = Garden.load(OUT / f"end58-{key}")
    early = read_trace("early", key, p.ids)
    np.testing.assert_array_equal(early[:, -1, 0], p.y.pos)
    sites = [candidate(trace) for trace in early]
    cohort = str(seed) if seed in (12301, 26219, 26227) else "old"
    for branch, trees in (("keep", OLD), ("shift", NEW)):
        traces = read_trace(branch, key, p.ids)
        assert (traces[:, :, 10:12] == trees).all()
        summary = metrics(traces)
        for i, (site, count) in enumerate(sites):
            start = p.y.pos[i]
            row = dict(cohort=cohort, seed=seed, id=int(p.ids[i]), arm=arm, branch=branch,
                       start=start, site=site, early_min=count*10,
                       alive=int(summary["survival"][i]), meals=int(summary["meals"][i]),
                       sleep_min=int(summary["sleep_min"][i]), food_min=int(summary["food_min"][i]))
            if site is not None:
                control = match(site, start, trees)
                row.update(x=X[site], y=Y[site], old_dist=DIST[site, OLD].min(),
                           tree_dist=DIST[site, trees].min(), start_dist=DIST[start, site],
                           control=control, **visits(traces[i], site, start))
                if control is not None:
                    row.update(control_start_dist=DIST[start, control],
                               **{"control_"+k: v for k, v in visits(traces[i], control, start).items()})
                # Exploratory rematch after the first meal at the relocated trees.
                meals = np.flatnonzero(np.isin(traces[i, :, 5], [11, 12]))
                if branch == "shift" and meals.size:
                    origin = int(traces[i, meals[0], 0])
                    other = match(site, origin, trees)
                    row.update(meal_origin=origin, meal_control=other)
                    if other is not None:
                        later = traces[i, meals[0]+1:]
                        row["meal_control_returns"] = visits(later, other, origin)["returns"]
                        free = later[later[:, 5] <= 10, 0].astype(int)
                        row["near_site"] = int((DIST[site, free] <= 1).any())
                        row["near_control"] = int((DIST[other, free] <= 1).any())
            yield row


def measures(row):
    yield "alive", row["alive"]
    for name in ("meals", "food_min", "sleep_min"):
        yield name+"_daily", row[name]/7
    yield "eligible", row["site"] is not None
    if row["site"] is None:
        return
    yield "matched", row["control"] is not None
    yield "far", row["tree_dist"] >= 8
    yield "on_old_tree", row["old_dist"] == 0
    if row["branch"] == "shift":
        yield "meal_matched", row.get("meal_control") is not None
        if row.get("meal_control") is not None:
            yield "meal_control_returns", row["meal_control_returns"] > 0
            yield "meal_difference", int(row["after_meal"] > 0) - int(row["meal_control_returns"] > 0)
            yield "near_site", row["near_site"]
            yield "near_control", row["near_control"]
    for prefix in (["", "far_"] if row["tree_dist"] >= 8 else [""]):
        for field, cutoff in (("returns", 1), ("returns", 2), ("departures", 1),
                              ("free_departures", 1), ("after_meal", 1)):
            yield prefix+field+str(cutoff), row[field] >= cutoff
        yield prefix+"free_min", row["free_min"]
        if row["control"] is not None:
            for field in ("returns", "after_meal"):
                a = int(row[field] > 0)
                b = int(row["control_"+field] > 0)
                yield prefix+"matched_"+field, a
                yield prefix+"control_"+field, b
                yield prefix+"difference_"+field, a-b


def summarize(rows):
    for cohort in ("old", "26219", "26227"):
        pairs = {(r["seed"], r["id"], r["arm"]): r for r in rows
                 if r["cohort"] == cohort and r["branch"] == "keep"}
        if not pairs:
            continue
        identities = sorted(set(k[:2] for k in pairs))
        n = len(identities)
        assert len(pairs) == n*3
        index = {key: i for i, key in enumerate(identities)}
        rng = np.random.default_rng(26228)
        weights = rng.multinomial(n, np.full(n, 1/n), size=5000).astype(float)
        data = {}
        for row in rows:
            if row["cohort"] != cohort:
                continue
            key = row["seed"], row["id"], row["arm"]
            items = [(row["branch"], name, val) for name, val in measures(row)]
            if row["branch"] == "shift" and row["site"] is not None:
                other = pairs[key]
                for name in ("returns", "after_meal"):
                    diff = int(row[name] > 0) - int(other[name] > 0)
                    items.append(("shift-keep", name, diff))
            for branch, name, val in items:
                k = branch, name
                if k not in data:
                    data[k] = np.zeros((n, 2))
                data[k][index[key[:2]]] += (val, 1)
        for (branch, measure), values in data.items():
            total, count = values.sum(0)
            sums, sizes = (weights @ values).T
            ok = sizes > 0
            lo, hi = np.percentile(sums[ok]/sizes[ok], [2.5, 97.5])
            yield dict(cohort=cohort, branch=branch, measure=measure,
                       paths=int(count), identities=np.count_nonzero(values[:, 1]),
                       total=total, mean=total/count, lower=lo, upper=hi, draws=int(ok.sum()))


def report(cases):
    rows = [row for case in cases for row in records(case)]
    columns = dict.fromkeys(k for row in rows for k in row)
    write_csv(OUT / "individual.csv", [columns | row for row in rows])
    write_csv(OUT / "summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("old", "fresh", "report", "all"))
    phase = parser.parse_args().phase
    if phase in ("old", "all"):
        simulate(CASES)
    if phase in ("fresh", "all"):
        simulate(FRESH)
    if phase in ("report", "all"):
        report(CASES + FRESH)
