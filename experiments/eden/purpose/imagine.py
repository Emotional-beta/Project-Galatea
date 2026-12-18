"""001-J supplement. Random episodic recall and a separately supplied controller."""
import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "childhood"))
from grow import OUT, enter

ARMS = ("stable", "replay", "change")
SEEDS = [base + i for base in (12300, 12900) for i in range(1, 9)]
PERIOD = 4 * 3600
CLICK = 5
BEFORE = 2
PLAY = 30
LIMIT = 24
RING = 9
DIRECTIONS = np.array([1, -1], dtype=np.int8)


def distance(x, y):
    delta = (x - y) % RING
    return np.minimum(delta, RING - delta).sum(-1)


def bench(seed, n):
    rng = np.random.default_rng([512, seed, 870])
    axes = rng.permuted(np.broadcast_to(np.arange(3), (n, 3)), axis=1)
    signs = rng.choice(DIRECTIONS, (n, 3))
    wiring = np.eye(3, dtype=np.int8)[axes] * signs[..., None]
    draws = rng.random((PLAY + LIMIT, n, 2))
    # Different time indices can still contain identical pictures.
    first = rng.integers(PLAY, size=n)
    other = (first + rng.integers(1, PLAY, size=n)) % PLAY
    return wiring, draws, first, other


def play(p, wiring, draws):
    """Use the existing conditional knob policy. Turn direction is a fair coin."""
    n, r = p.n, p.r
    p.freeze = True
    model = np.zeros_like(wiring)
    x = np.zeros((n, 3), np.int8)
    pictures, keys = [], []
    for choice, turn in draws.transpose(0, 2, 1):
        hidden, q, v = p.prior()
        knob, _ = p.choose("shared", v, np.column_stack((np.zeros(n), choice)))
        reverse = (turn < .5).astype(int)
        direction = DIRECTIONS[reverse]
        delta = wiring[r, knob] * direction[:, None]
        x = (x + delta) % RING
        model[r, knob] = delta * direction[:, None]
        same = delta.sum(1) == direction
        forecast = .9 * p.fast[r, knob, 0] + .1 * q[r, knob]
        p.observe("shared", knob, np.ones(n, bool), np.zeros(n, int), same, hidden, forecast)
        keys.append(2 * knob + reverse)
        pictures.append(x)
    return np.stack(pictures, 1), model, np.stack(keys, 1).astype(np.int8)


def decide(x, model, picture):
    """A supplied one-step controller. Idle wins ties with any turn."""
    moves = (model[:, :, None, :] * DIRECTIONS[None, None, :, None]).reshape(len(x), 6, 3)
    cost = distance(x[:, None] + moves, picture[:, None])
    return np.where(cost.min(1) < distance(x, picture), cost.argmin(1), -1)


def trial(wiring, model, picture, *, changed=True, update=True, replacement=None, script=None):
    """Clone the same reset bench. Meal interrupts after two turns in every clone."""
    n = len(wiring)
    model = model.copy()
    x = np.zeros_like(picture)
    keys = np.full((n, LIMIT), -1, np.int8)
    running = np.ones(n, bool)
    for t in range(LIMIT):
        if t == BEFORE:
            # A scheduled meal has no input/output connection to the policy.
            at_meal = x.copy()
            if changed:
                wiring = np.roll(wiring, 1, axis=1)
            if replacement is not None:
                picture = replacement
        key = decide(x, model, picture) if script is None else script[:, t]
        running &= key >= 0
        keys[running, t] = key[running]
        row = np.flatnonzero(running)
        knob = key[row] // 2
        direction = DIRECTIONS[key[row] % 2, None]
        delta = wiring[row, knob] * direction
        x[row] = (x[row] + delta) % RING
        if update:
            model[row, knob] = delta * direction
        if t >= BEFORE and not running.any():
            break
    return keys, x, at_meal


def success(trace, picture):
    keys, final, _ = trace
    return (keys[:, -1] == -1) & (final == picture).all(1)


def run(seed, arm, archive):
    p = enter(seed, arm, archive)
    wiring, draws, first, other = bench(seed, p.n)
    # Independent task clock. The 32 turns before lunch occupy the final 160 s.
    p.life.at[:] = PERIOD - (PLAY + BEFORE) * CLICK
    frames, model, keys = play(p, wiring, draws[:PLAY])
    assert np.all(p.life.at + BEFORE * CLICK == PERIOD)
    picture, alt = frames[p.r, first], frames[p.r, other]
    original = trial(wiring, model, picture, changed=False)
    habit = trial(wiring, model, picture, script=original[0])
    adapt = trial(wiring, model, picture)
    stale = trial(wiring, model, picture, update=False)
    swap = trial(wiring, model, picture, replacement=alt)
    # Recall without a comparator: continue choosing as in free play for a fixed window.
    _, _, free = play(p, np.roll(wiring, 1, axis=1), draws[PLAY:])
    continuing = trial(wiring, model, picture, script=np.column_stack(
        (original[0][:, :BEFORE], free[:, :LIMIT - BEFORE])))
    eligible = success(original, picture) & (distance(picture, 0) > BEFORE)
    return dict(frame=first, other=other, play=keys, wiring=wiring, target=picture,
                alternate=alt, original=original[0], adapt=adapt[0], meal=adapt[2],
                final=adapt[1], eligible=eligible, ordinary=success(original, picture),
                replay_ok=success(habit, picture), adapt_ok=success(adapt, picture),
                stale_ok=success(stale, picture), swapped_ok=success(swap, picture),
                swapped_alt=success(swap, alt), free_end=(continuing[1] == picture).all(1),
                stalled=(adapt[0][:, -1] < 0) & (adapt[1] != picture).any(1))


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    records = {arm: [] for arm in ARMS}
    for seed in SEEDS:
        with np.load(OUT / f"child-{seed}.npz") as archive:
            for arm in ARMS:
                records[arm].append(run(seed, arm, archive))
    data = dict(seeds=SEEDS)
    for arm, batches in records.items():
        a = {k: np.stack([b[k] for b in batches]) for k in batches[0]}
        data.update({arm + "_" + k: v for k, v in a.items()})
        mask = a["eligible"]
        print(arm, "ordinary", a["ordinary"].sum(), "eligible", mask.sum())
        for k, v in a.items():
            if v.dtype == bool and k not in ("ordinary", "eligible"):
                print(k, v[mask].sum(), round(v[mask].mean() * 100, 2))
        for k in ("replay_ok", "swapped_ok"):
            gains = ((a["adapt_ok"].astype(int) - a[k]) * mask).sum(1) / mask.sum(1)
            print(k, "batch gain range", gains.min(), gains.max())
    np.savez_compressed(out / "imagine.npz", **data)


if __name__ == "__main__":
    main()
