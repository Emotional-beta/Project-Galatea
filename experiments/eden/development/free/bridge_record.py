"""Passively log 001-D free life, then query a separate observer."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import deque
import sys
import numpy as np

from free_life import HERE, PLANS, START, ADULT, SEEDS, develop, initialize
sys.path.insert(0, str(HERE.parent))
from orchard import Reader, stream

ARMS = ("cluster", "scatter")


def observe(b, plan):
    # Event code 0 = no observation, 1..4 = 1 + 2*held color + rise.
    e = b.env
    assert e.cfg.delay == 3 and not e.cfg.jitter
    events = np.zeros((b.n, ADULT-START), np.int8)
    queue = deque()
    advance = b.step

    def recorded_step(*args):
        prior = b.obs[:, 0].copy()
        result = advance(*args)
        queue.append(np.where(e.swallowed, result[1], -1))
        if len(queue) > 3:
            item = queue.popleft()
            mask = (item >= 0) & e.alive
            rise = b.obs[:, 0] > prior
            events[mask, e.t-START-1] = 1 + 2*item[mask] + rise[mask]
        return result

    b.step = recorded_step
    growth = develop(b, plan)
    return growth, events


def record(seed):
    with np.load(HERE / f"free-{seed}.npz") as f:
        b = initialize(seed, "half").grow(START)
        for key, val in (("entered", b.env.alive), ("food", b.original),
                         ("initial_energy", b.env.energy)):
            np.testing.assert_array_equal(val, f[key])
        data = {}
        for arm in ARMS:
            branch = deepcopy(b)
            growth, events = observe(branch, PLANS[arm])
            for k,v in growth.items():
                np.testing.assert_array_equal(v, f[arm+"_"+k])
            death = f[arm+"_stable_death"]
            np.testing.assert_array_equal(branch.death, np.where(death<=ADULT, death, 0))
            data[arm] = events
    np.savez_compressed(HERE / f"observed-{seed}.npz", **data)
    print(seed, "matched", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(record, SEEDS))
