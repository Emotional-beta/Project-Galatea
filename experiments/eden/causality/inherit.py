"""Replay 001-F's learned waits and finish the last outing before transfer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "stream"))
from initiative import Rest
from contact import Touch
from island import (DURATION, ORIGINAL, REPEAT, OUT as F_RESULTS, Start,
                    Room, scene, make, probability)
from perception import reliability

OUT = ROOT / "results"
SEEDS = ORIGINAL + REPEAT


def replay(b, world, arm, end=DURATION):
    n = b.n
    idx = np.arange(n)
    room = Room(b.seed, b.energy)
    actor = make(b, "middle", arm)
    reader = Touch(n, known=False)
    pace = Rest(n, "learn")
    moves = np.random.default_rng([507, b.seed, 1])
    delays = np.random.default_rng([507, b.seed, 2])
    visible = np.pad(world.senses[:end, :, [0, 1, 2, 3, 4, 5, 7]],
                     ((13, 0), (0, 0), (0, 0)))
    at = np.zeros(n, int)
    energy = room.energy
    snapshot = energy.copy()

    while (active := room.alive & (at < end)).any():
        # Only current and past observations enter the decision.
        t = np.where(active, at, 0)
        x = visible[t[:, None] + np.arange(13, -1, -1), idx[:, None]].reshape(n, -1)
        p = reader.predict(x)
        trust = reliability(p)
        values = actor.values() * (1 - trust) + p * trust
        alt = (moves.random(n) < probability(values)) & active
        touched = active & (energy > 1)
        access = (world.senses[t + 2, idx, 6] > 0) == alt
        opened = room._operate(alt, room.action, access) & touched
        duration = np.where(opened, 8, 3)

        # Observe F at its cut, without interrupting the actual outing.
        elapsed = np.minimum(duration, end - t)
        fed = opened & (energy > 7)
        partial = np.clip(energy - elapsed + 10 * (fed & (elapsed == 8)), 0, 160)
        snapshot[active] = partial[active]
        at[active] += np.minimum(duration, energy).astype(int)[active]
        energy[active] = np.clip(energy - duration + 10 * fed, 0, 160)[active]
        room.alive &= energy > 0
        back = active & room.alive
        actor.see(alt.astype(int), opened, back & touched)
        reader.see(x, p, alt, opened, back & touched)
        pace.settle(energy, back)
        wait = pace.choose(energy, back & ~opened & (at < end), delays.random(n))
        snapshot[wait] = np.maximum(0, energy[wait] - np.minimum(5, end - at[wait]))
        at[wait] += np.minimum(5, energy[wait]).astype(int)
        energy[wait] = np.maximum(0, energy[wait] - 5)
        room.alive &= energy > 0

    # No pending trial crosses into the new environment.
    checkpoint = np.column_stack((snapshot > 0, pace.metrics, snapshot)).astype(np.int16)
    return dict(index=b.index, energy=energy, alive=room.alive, at=at,
                total=pace.total, count=pace.count, m=actor.m, u=actor.u,
                hist=actor.hist, z=actor.z, w=reader.w, mass=reader.mass,
                loss=reader.loss, checkpoint=checkpoint)


def prepare(seed):
    b = Start(seed)
    world = scene(b, "change", DURATION + 1)
    arms = [replay(b, world, a) for a in (0, 1)]
    data = {key: np.stack([a[key] for a in arms]) for key in arms[0]}
    with np.load(F_RESULTS / f"initiative-{seed}.npz") as old:
        np.testing.assert_array_equal(data["checkpoint"], old["change_learn"])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"start-{seed}.npz", **data)
    print(seed, *data["alive"].sum(1), data["alive"].all(0).sum(), flush=True)


def load_start(seed, arm):
    with np.load(OUT / f"start-{seed}.npz") as data:
        return {key: data[key][arm] for key in data.files}


def paired(seed):
    with np.load(OUT / f"start-{seed}.npz") as data:
        return data["alive"].all(0)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare, SEEDS))
