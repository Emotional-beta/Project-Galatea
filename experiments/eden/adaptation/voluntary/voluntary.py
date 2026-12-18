"""One local choice every 12 seconds. No cross-island or cross-life updates."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from islands import Islands, Intervention

SEEDS = {"pilot": (713401, 713402), "test": (713411, 713412, 713413, 713414)}
START, PERIOD, LENGTH, ROUNDS = 256, 12, 6, 32
END = START + PERIOD*ROUNDS
SEARCH = Intervention(search="scarce", threshold=2, duration=42)
# (controller, pause on option 1, reduced cost on option 1)
CASES = {
    "awake": ("none", False, False),
    "frozen": ("freeze", True, False),
    "learn": ("learn", True, False),
    "pooled": ("pool", True, False),
    "cheap_frozen": ("freeze", True, True),
    "cheap_learn": ("learn", True, True),
    "awake_frozen": ("freeze", False, True),
    "awake_learn": ("learn", False, True),
    "coin_sleep": ("coin", True, True),
    "coin_awake": ("coin", False, True),
}


def sensation(obs):
    # Signed distance in quarter energy units. The observation is E/80-1.
    return np.rint(obs[:, 0]*320).astype(np.int16)


class Choice:
    def __init__(self, seed, n, rule):
        self.rule = rule
        self.rows = np.arange(n)
        rng = np.random.default_rng([seed, 412])
        self.first = rng.integers(2, size=(n, 3))
        self.draw = rng.random((ROUNDS, n))
        self.count = np.zeros((n, 3, 2), np.int16)
        self.total = np.zeros((n, 3, 2), np.int32)

    def preference(self):
        # One zero pseudo-observation for each choice, same comparison at all energies.
        p = np.full((len(self.rows), 3), 5, np.int8)
        if self.rule == "none":
            p.fill(0)
        if self.rule in ("learn", "pool"):
            q = self.total / (1+self.count)
            ready = (self.count > 0).all(2)
            p[ready & (q[:, :, 1] > q[:, :, 0])] = 8
            p[ready & (q[:, :, 1] < q[:, :, 0])] = 2
            if self.rule == "pool":
                p[:] = p[:, :1]
        return p

    def choose(self, obs, turn):
        self.before = sensation(obs)
        self.bin = np.digitize(self.before, [-80, 0])
        if self.rule == "pool":
            self.bin.fill(0)
        slot = self.rows, self.bin
        selected = self.draw[turn] < self.preference()[slot]/10
        if self.rule not in ("none", "coin"):
            # Sample each option once, in randomized order, before using a preference.
            tries = self.count[slot].sum(1)
            selected = np.where(tries < 2, self.first[slot] != tries, selected)
        self.option = selected.astype(np.int8)
        return selected

    def finish(self, obs, live):
        score = np.abs(self.before)-np.abs(sensation(obs))
        key = self.rows[live], self.bin[live], self.option[live]
        self.total[key] += score[live]
        self.count[key] += 1
        return np.where(live, score, -999)


class Voluntary(Islands):
    selector = None

    def follow(self, arm, mode, switch):
        rule, self.pause, self.cheap = CASES[arm]
        self.selector = Choice(self.seed, self.n, rule)
        self.log = {key: np.zeros((self.n, ROUNDS), np.int16)
                    for key in ("energy4", "option", "feedback4")}
        self.log["cheap_seconds"] = np.zeros(self.n, np.int16)
        self.log["sleep_seconds"] = np.zeros(self.n, np.int16)
        d, _ = self.branch(SEARCH, mode, at=switch, until=END, copy=False)
        d.update(self.log)
        d.update(seed=np.full(self.n, self.seed), island=np.arange(self.n),
                 mode=np.full(self.n, mode), arm=np.full(self.n, arm))
        keys = ("seed", "island", "mode", "arm", "food", "switch", "prior_e",
                "pre_energy", "at_risk", "death", "alive", "good", "attempts", "alert",
                "first_good", "third", "search_steps", "late_select", "late", "late_eaten",
                *self.log)
        return {k: d[k][d["eligible"]] for k in keys}

    def step(self, mode="stable", phase=None):
        if self.selector is None:
            return super().step(mode, phase)
        z, policy = self.agent, self.selector
        turn, tick = divmod(z.t-START, PERIOD)
        if tick == 0:
            self.selected = policy.choose(self.obs, turn)
            self.log["energy4"][:, turn] = np.where(z.live, policy.before+320, -1)
            self.log["option"][:, turn] = np.where(z.live, self.selected, -1)
        active = self.selected & z.live & (tick < LENGTH)
        if self.pause:
            z.sleep_left[active] = 1
        if self.cheap:
            self.env.cfg.cost = np.where(active, 0.25, 1.)
            self.log["cheap_seconds"] += active
        result = super().step(mode, phase)
        self.log["sleep_seconds"] += z.resting
        if tick == LENGTH-1:
            self.log["feedback4"][:, turn] = policy.finish(self.obs, z.live)
            if turn+1 in (8, 16, 32):
                self.log[f"p{turn+1}"] = policy.preference()
        return result


def fork(base):
    other = deepcopy(base)
    for field in ("w", "u", "tried", "count", "hits"):
        np.testing.assert_array_equal(getattr(base.agent, field), getattr(other.agent, field))
    for field in ("pending", "recent"):
        for original, branch in zip(getattr(base.agent, field), getattr(other.agent, field), strict=True):
            for a, b in zip(original, branch, strict=True):
                np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(base.env.energy, other.env.energy)
    np.testing.assert_array_equal(base.env._stomach, other.env._stomach)
    return other


def run(stage):
    results = []
    for seed in SEEDS[stage]:
        base = Voluntary(seed).grow(START)
        switch = np.random.default_rng([seed, 1001]).integers(288, 352, base.n)
        for mode in ("stable", "reverse"):
            for arm in CASES:
                d = fork(base).follow(arm, mode, switch)
                results.append(d)
                print(seed, mode, arm, len(d["alive"]), d["alive"].sum(), flush=True)
    destination = HERE / stage
    destination.mkdir(exist_ok=True)
    np.savez_compressed(destination/"lives.npz", **{k: np.concatenate([r[k] for r in results])
                                                    for k in results[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SEEDS)
    run(parser.parse_args().stage)
