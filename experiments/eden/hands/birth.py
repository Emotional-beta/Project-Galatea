"""004-A. Independent newborns through the 001-P Days boundary.

Run in its own Python process (origin and nightfall use different life.py).
Childhood: code[:, t] covers 10 seconds. J and K1 logs each span 1,440
30-second intervals. The resulting personal Days clock starts at zero, while
the body is 96,000 seconds old. Calendar alignment belongs to the caller.
"""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "young" / "birth"
SEEDS = (46501, 46502, 46503)
COUNT = 128
sys.path.insert(0, str(ROOT.parent / "origin"))
import rebuild as origin
from rebuild import ARMS, Life, np, torch
sys.path.insert(0, str(ROOT.parent / "days"))
import balance
import daylife

equal = np.testing.assert_array_equal


def movements(entry, path):
    """Same four personal counts as daylife.prior_moves, read from actual K1 steps."""
    with np.load(path, allow_pickle=False) as z:
        equal(z["ids"], entry.ids)
        first, last = z["first"], z["last"]
    assert first.shape == last.shape == (len(entry.ids), 1440, 9)
    prev = np.column_stack((first[:, -1, 0], last[:, :-1, 0]))
    action = last[:, :, 5]
    moving = action < 4
    assert (action >= 0).all()
    equal(daylife.D[prev[moving], action[moving]], last[:, :, 0][moving])
    equal(last[:, -1, 0], entry.yard.pos)
    return np.column_stack([(action == j).sum(axis=1) for j in range(4)])


def days_entry(seed, arm, folder):
    name = f"{arm}-{seed}.npz"
    entry = Life.load(folder / ("K1-" + name))
    assert (entry.seed, entry.arm, entry.model) == (seed, arm, "K1")
    counts = movements(entry, folder / ("log-" + name))
    # Only redirect old batch-specific readers. The original body options and
    # diet/future functions are fixed; neural m,u,v and hidden states are personal.
    with patch.object(balance, "source", return_value=entry), \
            patch.object(daylife, "prior_moves", return_value=counts):
        p = balance.start(seed, arm, .5, "bothPause")
    path = folder / ("days-" + name)
    p.save(path)
    body = daylife.Days.load(path)
    assert (body.seed, body.arm, body.tick, body.mode, body.burn, body.stride,
            body.retuned, body.stop_cost, body.sleep_tau) == (
                seed, arm, 0, "steady", .5, 8, True, .1, 3.5)
    equal(body.ids, entry.ids)
    equal(body.seen, counts)
    for key, field in vars(entry.yard).items():
        equal(getattr(body.y, key), field, err_msg=key)
    assert body.alive.all() and (body.y.at == 96000).all()
    assert not body.brain.any() and not body.count.any() and not body.routine.any()
    assert (body.pending == -1).all() and (body.belief == 18).all()
    return path


def grow_batch(seed, n, folder):
    folder.mkdir(parents=True, exist_ok=True)
    ids = np.arange(n)
    rows = []
    # Use origin's fresh pathway without selecting from archived childhoods.
    # FRESH only controls file routing and the use of solo random streams.
    with patch.object(origin, "FRESH", seed), patch.object(origin, "OUT", folder):
        data = origin.childhood(seed, n, folder)
        assert len(np.unique(data["initial_m"], axis=0)) == n
        for arm in ARMS:
            assert data[arm+"_code"].shape == (n, 960)
            row = origin.continue_day(seed, arm, ids, folder, data)
            path = days_entry(seed, arm, folder)
            row.update(days=path.name, tick=0, sha256=sha256(path.read_bytes()).hexdigest())
            rows.append(row)
    with (folder / f"audit-{seed}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="*", type=int)
    parser.add_argument("--test", action="store_true", help="Only run a temporary four-person batch")
    args = parser.parse_args()
    if not __debug__ or not set(args.seeds).issubset(SEEDS):
        parser.error("Run without -O and use only 46501, 46502 or 46503")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.test:
        with TemporaryDirectory() as tmp:
            grow_batch(991234, 4, Path(tmp))
            for arm in ARMS:
                p = daylife.Days.load(Path(tmp) / f"days-{arm}-991234.npz")
                p.run(3)
                equal(p.y.at, 97800)
            print("Temporary 001-P handoff passed")
        return
    for seed in args.seeds or SEEDS:
        grow_batch(seed, COUNT, OUT)


if __name__ == "__main__":
    main()
