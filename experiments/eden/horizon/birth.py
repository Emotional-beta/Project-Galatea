"""002-C. Replicate the three 002-B histories from a new birth cohort."""
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "places"))

OUT = HERE / "results" / "birth"
SEED = 26303
SIZE = 96

# Childhood and place learning import unrelated modules named learn.
if __name__ == "__main__" and sys.argv[1:] == ["early"]:
    import birth as previous
    with patch.multiple(previous, OUT=OUT, EARLY=OUT / "day44", SEED=SEED,
                        IDS=previous.np.arange(SIZE)):
        previous.run()
    sys.exit(0)

import learn
import incidental
import natural
from garden import DAY, Garden, dl, np, write_csv


def audit(path, arm, day):
    p = Garden.load(path)
    np.testing.assert_array_equal(p.ids, np.arange(SIZE))
    assert (p.seed, p.arm, p.tick, p.width) == (SEED, arm, day * DAY, 21)
    assert (p.y.at == 96000 + p.tick * 600).all()
    np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                               rtol=0, atol=1e-7)
    assert p.alive.all() and ((p.y.energy > 0) & (p.y.energy <= 96)).all()
    if day == 57:
        assert (p.done == 4 * learn.CYCLES).all()
    return dict(seed=SEED, arm=arm, day=day, n=len(p.ids), alive=int(p.alive.sum()),
                min_energy=p.y.energy.min(), tick=p.tick, seconds=p.y.at[0])


def run():
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "early"], check=True)
    rows = []
    with patch.multiple(natural, SOURCE=OUT, OUT=OUT):
        for arm in dl.ARMS:
            natural.run_case((SEED, arm))
            rows.append(audit(OUT / f"end65-{arm}-{SEED}.npz", arm, 65))
    print("Day 65 complete", flush=True)
    for module, branch, day in [(learn, "training", 57), (incidental, "incidental", 58)]:
        with patch.multiple(module, OLD=OUT, OUT=OUT / branch):
            for arm in dl.ARMS:
                module.run((SEED, arm))
                rows.append(audit(OUT / branch / f"end-{arm}-{SEED}.npz", arm, day))
    write_csv(OUT / "histories.csv", rows)


if __name__ == "__main__":
    run()
