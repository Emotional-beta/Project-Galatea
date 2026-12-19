"""002-C, days 66–72. Matched expansion only, original action policy."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tomorrow"))
from garden import DAY, Garden, dl, grid, metrics, np, write_csv

OUT = HERE / "results" / "natural"
OLD = (12908, 15311, 12307)
PRIOR = (12301,) + OLD + (26219, 26227)
NEW = (26303,)
BOARD = grid(29)
RADIUS = np.maximum(abs(BOARD.X), abs(BOARD.Y))
TREES = [BOARD.index[-9, -9], BOARD.index[9, 9]]
ARMS = (("wide", 29), ("keep", 21))


def run_case(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    src = OUT.parent / "birth" if seed in NEW else HERE.parent / "places/results/natural"
    for branch, width in ARMS:
        p = Garden.load(src / f"end65-{key}")
        assert (p.tick, p.width, p.burn, p.stride) == (65*DAY, 21, .5, 8)
        assert (p.tree == TREES).all()
        start = p.y.pos.copy()
        p.expand(width)
        trace = p.run(7*DAY)
        assert p.tick == 72*DAY
        p.save(OUT / f"end72-{branch}-{key}")
        np.savez_compressed(OUT / f"{branch}-{key}", ids=p.ids, trace=trace,
                            columns=np.array(dl.NAMES), start=start)
    print(key, flush=True)


def episodes(start, trace):
    # Log post-action positions. Multi-cell food travel counts only at its endpoint.
    pos = trace[:, 0].astype(int)
    act = trace[:, 5].astype(int)
    prev = np.r_[start, pos[:-1]]
    moving = act < 4
    np.testing.assert_array_equal(pos[moving], BOARD.D[prev[moving], act[moving]])
    outside = RADIUS[pos] > 10
    enter = outside & (RADIUS[prev] <= 10)
    back = ~outside & (RADIUS[prev] > 10)
    assert moving[enter].all() and enter.sum() - back.sum() == int(outside[-1])
    free = act <= 10
    edge = (RADIUS[prev] == 10) & free
    # Exploratory ceiling check. At the first free opportunity by the old
    # wall preserve pauses and hand actions, permuting only step directions.
    index = edge.argmax()
    left = int(edge.any() and enter[index])
    ways = int(np.count_nonzero(RADIUS[BOARD.D[prev[index]]] > 10))
    null = ways/4 if edge.any() and moving[index] else 0
    first = int(enter.argmax()) + 1 if enter.any() else None
    return dict(entered=int(enter.any()), repeated=int(enter.sum() >= 2),
                entries=int(enter.sum()), cells=len(np.unique(pos[outside])),
                outside_min=int(outside.sum())*10, returned=int(back.any()),
                free_return=int((back & moving).any()), food_return=int((back & ~free).any()),
                had_edge=int(edge.any()), first_edge_exit=left,
                first_edge_null=null, first_edge_excess=left-null,
                edge_opportunities=int(edge.sum()), free_steps=int(moving.sum()),
                tree_min=int(np.isin(pos, TREES).sum())*10, max_radius=int(RADIUS[pos].max()),
                first_step=first, first_day=(first-1)//DAY + 66 if first else None)


def records(seed, arm):
    for branch, width in ARMS:
        with np.load(OUT / f"{branch}-{arm}-{seed}.npz") as f:
            z, ids, start = f["trace"], f["ids"], f["start"]
            np.testing.assert_array_equal(f["columns"], dl.NAMES)
        assert z.shape == (len(ids), 7*DAY, len(dl.NAMES))
        assert (z[:, :, 10:12] == TREES).all() and (z[:, :, 0] < width**2).all()
        if branch == "wide":
            wide, original, initial = z, ids, start
        else:
            np.testing.assert_array_equal(ids, original)
            np.testing.assert_array_equal(start, initial)
            # Both paths must agree before the first action at the old wall.
            edge = RADIUS[np.column_stack((start, wide[:, :-1, 0])).astype(int)] == 10
            same = np.cumsum(edge, axis=1) == 0
            np.testing.assert_array_equal(z[same], wide[same])
        m = metrics(z)
        for i, identity in enumerate(ids):
            yield dict(cohort="old" if seed in OLD else str(seed), seed=seed, id=int(identity),
                       arm=arm, branch=branch, alive=int(m["survival"][i]),
                       meals=int(m["meals"][i]), food_min=int(m["food_min"][i]),
                       sleep_min=int(m["sleep_min"][i]), **episodes(start[i], z[i]))


def summary(rows):
    fields = list(rows[0])[5:-2]
    for cohort in ("old", "26219", "26227", "26303", "12301"):
        data = [r for r in rows if r["cohort"] == cohort]
        keys = sorted({(r["seed"], r["id"]) for r in data})
        n = len(keys)
        assert len(data) == 2*len(dl.ARMS)*n
        by_key = {(r["seed"], r["id"], r["arm"], r["branch"]): r for r in data}
        rng = np.random.default_rng(26304)
        weights = rng.multinomial(n, np.full(n, 1/n), size=5000)/n
        means = {}
        for branch in ("wide", "keep", "wide-keep"):
            if branch == "wide-keep":
                a = means["wide"] - means["keep"]
            else:
                a = np.array([[[by_key[s, i, arm, branch][k] for k in fields]
                               for arm in dl.ARMS] for s, i in keys])
                means[branch] = a
            lo, hi = np.percentile(weights @ a.mean(axis=1), [2.5, 97.5], axis=0)
            for j, k in enumerate(fields):
                # A 21x21 wall has no outward options.
                if k.startswith("first_edge") and branch != "wide":
                    continue
                yield dict(cohort=cohort, branch=branch, measure=k, identities=n,
                           paths=n*len(dl.ARMS), total=a[:, :, j].sum(),
                           mean=a[:, :, j].mean(), lower=lo[j] if n > 1 else None,
                           upper=hi[j] if n > 1 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prior", "new", "report", "all"))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    if phase != "report":
        seeds = {"prior": PRIOR, "new": NEW, "all": PRIOR+NEW}[phase]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_case, [(s, a) for s in seeds for a in dl.ARMS]))
    if phase in ("all", "report"):
        rows = [r for s in PRIOR+NEW for a in dl.ARMS for r in records(s, a)]
        write_csv(OUT / "individual.csv", rows)
        write_csv(OUT / "summary.csv", list(summary(rows)))
