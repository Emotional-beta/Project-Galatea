"""002-B replication cohort from birth through the end of garden day 51."""
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tomorrow"))
import fresh
import garden
from garden import DAY, Garden, grid, np, write_csv

OUT = HERE / "results" / "birth"
EARLY = OUT / "day44"
SEED = 26227
IDS = np.arange(96)


def verify(arm):
    p = Garden.load(OUT / f"end-{arm}-{SEED}.npz")
    np.testing.assert_array_equal(p.ids, IDS)
    assert (p.seed, p.arm, p.tick, p.width) == (SEED, arm, 51 * DAY, 21)
    assert (p.burn, p.stride, p.schedule) == (.5, 8, "bothPause")
    assert (p.y.at == 96000 + p.tick * 600).all()
    assert p.alive.all() and ((p.y.energy > 0) & (p.y.energy <= 96)).all()
    index = grid(21).index
    assert (p.tree == [index[-9, -9], index[9, 9]]).all()
    return dict(seed=p.seed, arm=p.arm, n=len(p.ids), alive=int(p.alive.sum()),
                tick=p.tick, seconds=int(p.y.at[0]), min_energy=float(p.y.energy.min()))


def run():
    with patch.multiple(fresh, OUT=EARLY, SEED=SEED, IDS=IDS):
        fresh.run()
    # garden.simulate reads all seeds except 26219 from ORIGINAL.
    rows = []
    with patch.multiple(garden, ORIGINAL=EARLY, OUT=OUT):
        for arm in garden.dl.ARMS:
            garden.simulate((SEED, arm))
            rows.append(verify(arm))
    write_csv(OUT / "audit.csv", rows)


if __name__ == "__main__":
    run()
