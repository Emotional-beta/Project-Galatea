"""002-D. Rebuild only the natural, expanded-garden history from birth."""
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from places import birth as previous
from garden import DAY, Garden, dl, grid, np, write_csv

OUT = HERE / "results" / "birth"
SEED = 26404
IDS = np.arange(96)


def audit(path, arm, day, width):
    p = Garden.load(path)
    np.testing.assert_array_equal(p.ids, IDS)
    assert (p.seed, p.arm, p.tick, p.width) == (SEED, arm, day * DAY, width)
    assert (p.burn, p.stride, p.schedule) == (.5, 8, "bothPause")
    index = grid(width).index
    assert (p.tree == [index[-9, -9], index[9, 9]]).all()
    assert (p.y.at == 96000 + p.tick * 600).all()
    np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                               rtol=0, atol=1e-7)
    assert p.alive.all() and ((p.y.energy > 0) & (p.y.energy <= 96)).all()
    return p, dict(seed=SEED, arm=arm, day=day, width=width, n=len(p.ids),
                   alive=int(p.alive.sum()), min_energy=p.y.energy.min(),
                   tick=p.tick, seconds=p.y.at[0])


def run():
    with patch.multiple(previous, OUT=OUT, EARLY=OUT / "day44", SEED=SEED, IDS=IDS):
        previous.run()
    rows = []
    assert len(set(dl.ARMS)) == 3
    for arm in dl.ARMS:
        key = f"{arm}-{SEED}.npz"
        p, row = audit(OUT / f"end-{key}", arm, 51, 21)
        rows.append(row)
        for day, branch, save in ((58, "early", "end58"), (65, "keep", "end65"),
                                  (72, "wide", "end72-wide")):
            start = p.y.pos.copy()
            if day == 72:
                p.expand(29)
            trace = p.run(7 * DAY)
            path = OUT / f"{save}-{key}"
            p.save(path)
            np.savez_compressed(OUT / f"{branch}-{key}", ids=p.ids, trace=trace,
                                columns=np.array(dl.NAMES), start=start)
            loaded, row = audit(path, arm, day, 29 if day == 72 else 21)
            rows.append(row)
            if day == 72:
                np.testing.assert_array_equal(p.run(1), loaded.run(1))
            p = loaded
        print(row, flush=True)
    write_csv(OUT / "histories.csv", rows)


if __name__ == "__main__":
    run()
