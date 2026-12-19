"""Generate 002-A's independent day-44 replication cohort from birth, on CPU."""
import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "fresh"
sys.path.insert(0, str(HERE.parent / "origin"))
import rebuild
sys.path.insert(0, str(HERE.parent / "days"))
import balance
import daylife

SEED = 26219
IDS = np.arange(64)


def moves(entry):
    # daylife.prior_moves only knows the archive paths for the 001 cohorts.
    # Use the identical 1,440 committed K1 actions from the newly saved log.
    with np.load(OUT / f"log-{entry.arm}-{SEED}.npz") as z:
        np.testing.assert_array_equal(z["ids"], entry.ids)
        actions = z["last"][:, :, 5]
    assert actions.shape == (len(IDS), 1440)
    return np.column_stack([(actions == direction).sum(1) for direction in range(4)])


def verify(path, arm, days):
    life = daylife.Days.load(path)
    np.testing.assert_array_equal(life.ids, IDS)
    assert (life.seed, life.arm, life.tick) == (SEED, arm, days * daylife.DAY)
    assert (life.mode, life.schedule, life.burn, life.retuned, life.stride,
            life.sleep_tau, life.stop_cost) == ("steady", "bothPause", .5, True, 8, 3.5, .1)
    assert (life.y.at == 96000 + life.tick * 600).all()
    assert life.alive.all() and ((life.y.energy > 0) & (life.y.energy <= 96)).all()
    return life


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with patch.object(rebuild, "FRESH", SEED), patch.object(rebuild, "OUT", OUT):
        data = rebuild.childhood(SEED, len(IDS), OUT)
        rows = []
        for arm in rebuild.ARMS:
            row = rebuild.continue_day(SEED, arm, IDS, OUT, data)
            key = f"{arm}-{SEED}.npz"
            entry = rebuild.Life.load(OUT / f"K1-{key}")
            with patch.object(balance, "source", return_value=entry), \
                 patch.object(daylife, "prior_moves", moves):
                p = balance.start(SEED, arm, .5, "bothPause")
            first = p.run(30 * daylife.DAY)
            p.save(OUT / f"day30-{key}")
            p = verify(OUT / f"day30-{key}", arm, 30)
            late = p.run(14 * daylife.DAY)
            p.save(OUT / f"end-{key}")
            q = verify(OUT / f"end-{key}", arm, 44)
            np.testing.assert_array_equal(p.run(1), q.run(1))
            trace = np.concatenate((first, late), axis=1)
            np.savez_compressed(OUT / f"days-{key}", ids=IDS, trace=trace)
            row.update(day44_alive=int(trace[:, -1, 15].sum()),
                       min_energy=float(trace[:, :, 6].min()))
            rows.append(row)
            print(arm, row, round(perf_counter() - start, 2), flush=True)
        balance.export(OUT / "audit.csv", rows)


if __name__ == "__main__":
    run()
