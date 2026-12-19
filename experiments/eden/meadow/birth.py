"""002-F. Rebuild the natural history from birth through garden day 86."""
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from leisure import birth as previous, natural
from question import birth as history
from garden import DAY, dl, np, write_csv

OUT = HERE / "results" / "birth"
SEED = 26606
IDS = np.arange(96)


def run():
    with patch.multiple(previous, OUT=OUT, SEED=SEED, IDS=IDS):
        previous.run()
    rows = []
    with patch.multiple(natural, OUT=OUT, NEW=(SEED,)), \
         patch.multiple(history, SEED=SEED, IDS=IDS):
        for arm in dl.ARMS:
            key = f"{arm}-{SEED}.npz"
            # Both weeks use the same trace filename in their original scripts.
            (OUT / f"life-{key}").replace(OUT / f"life79-{key}")
            natural.run_case((SEED, arm))
            p, row = history.audit(OUT / f"end86-{key}", arm, 86, 45)
            with np.load(OUT / f"life-{key}") as z:
                np.testing.assert_array_equal(z["ids"], IDS)
                np.testing.assert_array_equal(z["columns"], dl.NAMES)
                np.testing.assert_array_equal(z["start"], natural.initial(SEED, arm).y.pos)
                trace = z["trace"]
                assert trace.shape == (len(IDS), 7 * DAY, len(dl.NAMES))
                np.testing.assert_array_equal(trace[:, -1, 0], p.y.pos)
                np.testing.assert_allclose(trace[:, -1, 6], p.y.energy, rtol=1e-6)
            rows.append(row)
            print(row, flush=True)
    write_csv(OUT / "audit86.csv", rows)


if __name__ == "__main__":
    run()
