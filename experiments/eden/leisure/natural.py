"""002-E. Days 80-86 under the unchanged Garden policy."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tomorrow"))
from garden import DAY, Garden, dl, grid, metrics, np, write_csv

OUT = HERE / "results" / "natural"
OLD = (12908, 15311, 12307)
PRIOR = (12301,) + OLD + (26219, 26227, 26303, 26404)
NEW = (26505,)
BOARD = grid(45)
RADIUS = np.maximum(abs(BOARD.X), abs(BOARD.Y))
TREES = [BOARD.index[-9, -9], BOARD.index[9, 9]]
NEAR = np.minimum.reduce([abs(BOARD.X-BOARD.X[t]) + abs(BOARD.Y-BOARD.Y[t])
                          for t in TREES]) <= 1


def initial(seed, arm):
    src = OUT.parent / "birth" if seed in NEW else HERE.parent / "question/results/natural"
    p = Garden.load(src / f"end79-{arm}-{seed}.npz")
    assert (p.seed, p.arm, p.tick, p.width, p.burn, p.stride) == (seed, arm, 79*DAY, 37, .5, 8)
    assert (p.tree == TREES).all()
    return p


def run_case(case):
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    p = initial(seed, arm)
    start = p.y.pos.copy()
    p.expand(45)
    trace = p.run(7*DAY)
    assert p.tick == 86*DAY
    p.save(OUT / f"end86-{key}")
    np.savez_compressed(OUT / f"life-{key}", ids=p.ids, trace=trace, start=start,
                        columns=np.array(dl.NAMES))
    print(key, flush=True)


def records(seed, arm):
    key = f"{arm}-{seed}.npz"
    before = initial(seed, arm)
    with np.load(OUT / f"life-{key}") as f:
        z, ids, start = f["trace"], f["ids"], f["start"]
        np.testing.assert_array_equal(f["columns"], dl.NAMES)
        np.testing.assert_array_equal(ids, before.ids)
        np.testing.assert_array_equal(start, before.y.pos)
        assert z.shape == (len(ids), 7*DAY, len(dl.NAMES))
        assert (z[:, :, 10:12] == TREES).all()
    p = Garden.load(OUT / f"end86-{key}")
    assert (p.seed, p.arm, p.tick, p.width) == (seed, arm, 86*DAY, 45)
    np.testing.assert_array_equal(p.ids, ids)
    np.testing.assert_array_equal(p.y.pos, z[:, -1, 0])
    np.testing.assert_array_equal(p.y.obj, z[:, -1, 1:3])
    np.testing.assert_array_equal(p.alive, z[:, -1, 15])
    m = metrics(z)
    pos = z[:, :, 0].astype(int)
    act = z[:, :, 5]
    # Logs describe the end of an action. Both location and hand must precede it.
    prev = np.column_stack((start, pos[:, :-1]))
    empty = np.column_stack(((before.y.obj >= 0).all(1), (z[:, :-1, 1:3] >= 0).all(2)))
    opportunities = ((act <= 10) & empty & NEAR[prev]).sum(1)
    walk = (act < 4).sum(1)*10
    stop = (act == 10).sum(1)*10
    hand = ((act >= 4) & (act <= 9)).sum(1)*10
    np.testing.assert_array_equal(walk + stop + hand, m["play_min"])
    outside = (RADIUS[pos] > 18) & (act != 16)
    for i, identity in enumerate(ids):
        yield dict(seed=seed, id=int(identity), arm=arm, alive=int(p.alive[i]),
                   entered=int(outside[i].any()), cells=len(np.unique(pos[i, outside[i]])),
                   outside_min=int(outside[i].sum())*10, opportunities=int(opportunities[i]),
                   walk_min=int(walk[i]), stop_min=int(stop[i]), hand_min=int(hand[i]),
                   **{k: int(m[k][i]) for k in ("meals", "food_min", "sleep_min", "play_min")})


def summary(rows):
    groups = {"old": OLD, **{str(s): (s,) for s in PRIOR+NEW},
              "pooled": PRIOR[1:]+NEW}
    for cohort, seeds in groups.items():
        paths = [r for r in rows if r["seed"] in seeds]
        identities = {(r["seed"], r["id"]) for r in paths}
        assert len(paths) == len(identities)*len(dl.ARMS)
        counts = np.array([r["opportunities"] for r in paths])
        daily = {k+"_per_day": np.mean([r[k] for r in paths])/7
                 for k in ("meals", "food_min", "sleep_min", "play_min",
                           "walk_min", "stop_min", "hand_min")}
        yield dict(cohort=cohort, identities=len(identities), paths=len(paths),
                   alive=sum(r["alive"] for r in paths), entered=sum(r["entered"] for r in paths),
                   cells_mean=np.mean([r["cells"] for r in paths]),
                   outside_min_mean=np.mean([r["outside_min"] for r in paths]), **daily,
                   opportunities_mean=counts.mean(), paths_with_opportunities=int((counts > 0).sum()),
                   **{f"opportunities_p{q}": np.percentile(counts, q)
                      for q in (0, 10, 25, 50, 75, 90, 100)})


def report():
    rows = [r for s in PRIOR+NEW for a in dl.ARMS for r in records(s, a)]
    write_csv(OUT / "individual.csv", rows)
    write_csv(OUT / "summary.csv", list(summary(rows)))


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
        report()
