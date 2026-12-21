"""Generate two prospective cohorts. All output redirected to ./generated."""
import argparse
import os
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
sys.path[:0] = [str(EXPERIMENTS), str(EXPERIMENTS/"eden/meadow")]
import meadow as m
import audit
from meadow import np, DAY

COHORTS = (38127, 38157)
ARMS = ("stable", "replay", "change")
N = 256
ROOT = HERE/"generated"


def independent_draws(self):
    day, slot = divmod(self.tick, DAY)
    if day != self._date:
        self._random = np.stack([
            np.random.default_rng([338915, self.seed, int(i), day, ARMS.index(self.arm)])
            .random((DAY, 8)) for i in self.ids], axis=1)
        self._date = day
    return self._random[slot]


def pilot():
    p = m.initial(26606, "stable").select(np.arange(16))
    alt = deepcopy(p)
    t = perf_counter()
    actual = p.run(DAY)
    print("16 paths, one day, original stream (s)", round(perf_counter()-t, 3))
    with np.load(m.RAW/"early-stable-26606.npz") as f:
        np.testing.assert_array_equal(actual, f["trace"][:16, :DAY])
    with patch.object(m.Meadow, "draws", independent_draws):
        q = deepcopy(alt)
        trial = alt.run(DAY)
        np.testing.assert_array_equal(trial, q.run(DAY))
    assert not np.array_equal(trial, actual)
    print("One-day original and independent replay checked.")


def birth(seed, folder):
    from eden.meadow import birth as old
    history = old.history.run

    def through72():
        history()
        for a in ARMS:
            tag = m.key(seed, a)
            (folder/f"life-{tag}").replace(folder/f"life51-{tag}")

    with patch.multiple(old, SEED=seed, OUT=folder, IDS=np.arange(N)), \
            patch.object(old.history, "run", through72):
        old.run()


def advance(seed, arm, root, variant):
    dst = root/variant
    dst.mkdir(parents=True, exist_ok=True)
    with patch.multiple(m, OUT=root, RAW=dst), patch.dict(m.CFG, new=seed):
        p = m.initial(seed, arm)
        q = deepcopy(p)
        assert (p.tick, p.width) == (86*DAY, 53)
        np.testing.assert_array_equal(p.ids, np.arange(N))
        if variant == "independent":
            with patch.object(m.Meadow, "draws", independent_draws):
                m.episode(q, "early")
        else:
            m.episode(q, "early")
        token = m.key(seed, arm)
        end = m.Meadow.load(dst/f"end100-{token}")
        assert (end.seed, end.arm, end.tick, end.width) == (seed, arm, 100*DAY, 53)
        assert (end.y.at == 96000+100*DAY*600).all()
        with np.load(dst/f"early-{token}") as f:
            for field in ("ids", "layout"):
                np.testing.assert_array_equal(f[field], getattr(p, field))
                np.testing.assert_array_equal(f[field], getattr(end, field))
            assert f["first"].item() == 0
            np.testing.assert_array_equal(f["start"], p.y.pos)
            z, note, state = f["trace"], f["note"], f["state"]
        act, prev = audit.body(p, end, z)
        r, t = audit.choices(p, z, note, act, prev)
        weather = np.array([m.habitat.weather_at(i) for i in range(m.LENGTH)])
        audit.courtyard(p, end, state, note, r, t, weather)
        assert end.alive.all()
        return dict(seed=seed, arm=arm, stream=variant, n=len(end.ids),
                    alive=int(end.alive.sum()), tick=end.tick,
                    min_energy=float(z[:, :, 6].min()))


def run(seed, resume=False):
    root = ROOT/str(seed)
    if (root/"verified.csv").exists():
        raise FileExistsError(f"Completed cohort exists: {root}")
    t0 = perf_counter()
    if not resume:
        (root/"birth").mkdir(exist_ok=False, parents=True)
        birth(seed, root/"birth")
    else:
        assert (root/"birth/audit86.csv").is_file()
    print("Through day 86, seconds", round(perf_counter()-t0, 2), flush=True)
    rows = []
    for arm in ARMS:
        for stream in ("original", "independent"):
            rows.append(advance(seed, arm, root, stream))
            print(seed, arm, stream, "verified at", round(perf_counter()-t0, 2), flush=True)
    m.write_csv(root/"verified.csv", rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", choices=COHORTS, type=int, nargs="?")
    parser.add_argument("--resume86", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        pilot()
    else:
        run(args.seed, args.resume86)

