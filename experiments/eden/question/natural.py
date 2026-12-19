"""002-D. Continue the original action policy and score encounters offline."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tomorrow"))
from garden import DAY, Garden, dl, grid, metrics, np, write_csv

OUT = HERE / "results" / "natural"
OLD = (12908, 15311, 12307)
PRIOR = (12301,) + OLD + (26219, 26227, 26303)
NEW = (26404,)
BOARD = grid(37)
RADIUS = np.maximum(abs(BOARD.X), abs(BOARD.Y))
TREES = [BOARD.index[-9, -9], BOARD.index[9, 9]]
WINDOW = 36


def distance(a, b):
    return abs(BOARD.X[a] - BOARD.X[b]) + abs(BOARD.Y[a] - BOARD.Y[b])


def detect(start, trace):
    """Zero-based post-action indices from day 73. Missing measurements are -1."""
    n, steps, _ = trace.shape
    fields = ("t0 site sleep wake sleep_ticks wake_pos distance eligible "
              "first_return returned free_return food_return first_act").split()
    out = {k: np.full(n, -1, dtype=int) for k in fields}
    out["eligible"].fill(0)
    # Day starts at 08:00. The first action finishes at 08:10.
    day, slot = divmod(np.arange(steps) + 1, DAY)
    afternoon = (day < 3) & (slot >= 36) & (slot < 72)
    for i, z in enumerate(trace):
        pos, act = z[:, 0].astype(int), z[:, 5].astype(int)
        prev = np.r_[start[i], pos[:-1]]
        near = (distance(pos, TREES[0]) == 4) | (distance(pos, TREES[1]) == 4)
        hits = np.flatnonzero(afternoon & near & (act >= 0) & (act < 4) & (pos != prev))
        if not len(hits):
            continue
        t = out["t0"][i] = hits[0]
        site = out["site"][i] = pos[t]
        midnight = day[t]*DAY + 96
        # [s,w) records sleep actions. Sleeping past midnight requires
        # an interval ending after 00:00, including a sleep beginning at 00:00.
        edges = np.flatnonzero(np.diff(np.r_[False, act == 13, False]))
        for s, w in edges.reshape(-1, 2):
            if s > t and w > midnight and w-s >= 18:
                break
        else:
            continue
        out["sleep"][i], out["sleep_ticks"][i] = s, w-s
        if w == steps:
            continue
        out["wake"][i], out["wake_pos"][i] = w, prev[w]
        d = out["distance"][i] = distance(prev[w], site)
        out["first_act"][i] = act[w]
        if d < 3 or w+WINDOW > steps:
            continue
        out["eligible"][i] = 1
        # Only an arrival counts. Food travel can span several cells per action.
        window = slice(w, w+WINDOW)
        back = (pos[window] == site) & (prev[window] != site)
        out["returned"][i] = back.any()
        out["free_return"][i] = (back & (act[window] < 4)).any()
        out["food_return"][i] = (back & np.isin(act[window], [14, 15])).any()
        if back.any():
            out["first_return"][i] = w + back.argmax()
    return out


def run_case(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    src = OUT.parent / "birth" if seed in NEW else HERE.parent / "horizon/results/natural"
    p = Garden.load(src / f"end72-wide-{key}")
    assert (p.tick, p.width, p.burn, p.stride) == (72*DAY, 29, .5, 8)
    assert (p.tree == TREES).all()
    start = p.y.pos.copy()
    p.expand(37)
    trace = p.run(7*DAY)
    assert p.tick == 79*DAY
    p.save(OUT / f"end79-{key}")
    np.savez_compressed(OUT / f"life-{key}", ids=p.ids, trace=trace, start=start,
                        columns=np.array(dl.NAMES), **detect(start, trace))
    print(key, flush=True)


def records(seed, arm):
    key = f"{arm}-{seed}.npz"
    with np.load(OUT / f"life-{key}") as f:
        z, ids, start = f["trace"], f["ids"], f["start"]
        np.testing.assert_array_equal(f["columns"], dl.NAMES)
        assert z.shape == (len(ids), 7*DAY, len(dl.NAMES))
        assert (z[:, :, 10:12] == TREES).all()
        fields = detect(start, z)
        for k, array in fields.items():
            np.testing.assert_array_equal(f[k], array)
    p = Garden.load(OUT / f"end79-{key}")
    assert (p.seed, p.arm, p.tick, p.width) == (seed, arm, 79*DAY, 37)
    np.testing.assert_array_equal(p.ids, ids)
    np.testing.assert_array_equal(p.y.pos, z[:, -1, 0])
    np.testing.assert_array_equal(p.alive, z[:, -1, 15])
    np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                               rtol=0, atol=1e-7)
    m = metrics(z)
    for i, identity in enumerate(ids):
        pos = z[i, :, 0].astype(int)
        outside = RADIUS[pos] > 14
        data = {k: int(value[i]) for k, value in fields.items()}
        if data["eligible"]:
            assert data["returned"] == max(data["free_return"], data["food_return"])
        yield dict(cohort="old" if seed in OLD else str(seed), seed=seed, id=int(identity),
                   arm=arm, alive=int(p.alive[i]), meals=int(m["meals"][i]),
                   food_min=int(m["food_min"][i]), sleep_min=int(m["sleep_min"][i]),
                   entered=int(outside.any()), cells=len(np.unique(pos[outside])),
                   outside_min=int(outside.sum())*10, encountered=int(data["t0"] >= 0),
                   woke=int(data["wake"] >= 0), **data)


def summary(rows):
    groups = {"old": OLD, **{str(s): (s,) for s in PRIOR+NEW},
              "pooled": PRIOR[1:]+NEW}
    for cohort, seeds in groups.items():
        paths = [r for r in rows if r["seed"] in seeds]
        identities = {(r["seed"], r["id"]) for r in paths}
        assert len(paths) == len(identities)*len(dl.ARMS)
        eligible = [r for r in paths if r["eligible"]]
        for k in ("alive", "entered", "cells", "outside_min", "meals", "food_min",
                  "sleep_min", "encountered", "woke", "eligible", "sleep_ticks",
                  "distance", "returned", "free_return", "food_return"):
            group = eligible if k in ("sleep_ticks", "distance", "returned",
                                      "free_return", "food_return") else paths
            total = sum(r[k] for r in group)
            yield dict(cohort=cohort, measure=k, identities=len(identities),
                       paths=len(paths), n=len(group), total=total,
                       mean=total/len(group) if group else None)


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
