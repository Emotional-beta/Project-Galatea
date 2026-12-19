"""002-E. Generate the new cohort through day 79 using the 002-D natural policy."""
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from question import birth as previous, natural
from garden import dl, np, write_csv

OUT = HERE / "results" / "birth"
SEED = 26505
IDS = np.arange(96)


def run():
    rows = []
    with patch.multiple(previous, OUT=OUT, SEED=SEED, IDS=IDS), \
         patch.multiple(natural, OUT=OUT, NEW=(SEED,)):
        previous.run()
        for arm in dl.ARMS:
            key = f"{arm}-{SEED}.npz"
            natural.run_case((SEED, arm))
            p, row = previous.audit(OUT / f"end79-{key}", arm, 79, 37)
            with np.load(OUT / f"life-{key}") as z:
                np.testing.assert_array_equal(z["ids"], IDS)
                trace = z["trace"]
                assert trace.shape == (len(IDS), 7 * natural.DAY, len(dl.NAMES))
                np.testing.assert_array_equal(trace[:, -1, 0], p.y.pos)
                np.testing.assert_allclose(trace[:, -1, 6], p.y.energy, rtol=1e-6)
            rows.append(row)
            print(row, flush=True)
    write_csv(OUT / "audit79.csv", rows)


if __name__ == "__main__":
    run()
