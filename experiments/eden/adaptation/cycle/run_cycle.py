"""Periodic and energy-gated rest on the two original transfer cohorts."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from islands import Islands, Intervention
from report import report

SEARCH = Intervention(search="scarce", threshold=2, duration=42)
SEEDS = (412181, 412182)
START, PERIOD, DEADLINE, LENGTH = 256, 64, 32, 6
ARMS = [("none", "awake"), ("late", "rest"), ("deadline", "rest")]
ARMS += [(schedule, effect) for schedule in ("fixed", "fed")
         for effect in ("rest", "save", "awake_save", "global", "color", "awake_color")]


def opening(schedule, tick, full, used):
    """Only the local cycle, perceived energy and previous starts determine timing."""
    if schedule == "none":
        return np.zeros_like(full)
    if schedule == "fixed":
        return np.full_like(full, tick == 0)
    if schedule == "late":
        return np.full_like(full, tick == DEADLINE)
    if schedule not in ("fed", "deadline"):
        raise ValueError(schedule)
    return ~used & (tick <= DEADLINE) & (full | ((schedule == "deadline") & (tick == DEADLINE)))


class Cycles(Islands):
    schedule = None

    def follow(self, schedule, effect, mode, switch):
        self.schedule, self.effect = schedule, effect
        self.pause = not effect.startswith("awake")
        self.saving = effect in ("save", "awake_save")
        self.fade = {"global": "global", "color": "color", "awake_color": "color"}.get(effect)
        self.left = np.zeros(self.n, np.int32)
        self.used = np.zeros(self.n, bool)
        # Only the recorder uses the evaluation horizon.
        self.end = switch + 256
        self.log = {k: np.zeros(self.n, np.int32) for k in
                    ("reached80", "windows", "seconds", "full_starts", "fades", "sleep_gain")}
        for i in range((self.end.max()-START+PERIOD-1)//PERIOD):
            self.log[f"start{i}"] = np.zeros(self.n, np.int32)
        d, _ = self.branch(SEARCH, mode=mode, at=switch, copy=False)
        d.update(self.log)
        d["rests"] = d["windows"] * int(self.pause)
        d["rest_seconds"] = d["seconds"] * int(self.pause)
        d["cheap_seconds"] = d["seconds"] * int(self.saving)
        d.update(seed=np.full(self.n, self.seed), island=np.arange(self.n),
                 mode=np.full(self.n, mode), arm=np.full(self.n, f"{schedule}_{effect}"))
        keep = ("seed", "island", "mode", "arm", "food", "switch", "horizon", "prior_e",
                "at_risk", "pre_energy", "death", "alive", "first_good", "third", "good",
                "attempts", "late", "late_eaten", "late_select", "search_steps", "alert",
                "false_early", "end_energy", "rests", "rest_seconds", "cheap_seconds",
                "slept", *self.log)
        return {k: d[k][d["eligible"]] for k in keep}

    def step(self, mode="stable", phase=None):
        if self.schedule is None:
            return super().step(mode, phase)
        z = self.agent
        cycle, tick = divmod(z.t-START, PERIOD)
        if tick == 0:
            self.used.fill(False)
        full = self.obs[:, 0] >= 0
        start = opening(self.schedule, tick, full, self.used) & z.live
        self.used |= start
        self.left[start] = LENGTH
        in_window = (self.left > 0) & z.live
        # Mark just this second. Adaptive sees the normal alert state when
        # a transition matures, and exploration still counts awake steps.
        if self.pause:
            z.sleep_left[in_window] = 1
        if self.saving:
            self.env.cfg.cost = np.where(in_window, 0.25, 1.)

        record = self.env.t < self.end
        self.log[f"start{cycle}"][record & start] = self.env.t+1
        self.log["reached80"] |= record & z.live & full
        self.log["full_starts"] += record & start & full
        self.log["windows"] += record & start
        self.log["seconds"] += record & in_window
        result = super().step(mode, phase)
        self.log["sleep_gain"] += record & z.resting & self.env.delivered
        self.left[in_window] -= 1
        if self.fade:
            done = in_window & (self.left == 0) & z.live
            if done.any():
                # Reuse the main experiment's fade operation only at window end.
                z.spec = replace(SEARCH, fade=self.fade, fade_amount=0.2 if self.fade == "global" else 0.8)
                z._fade(z.rows[done])
                z.spec = SEARCH
                self.log["fades"] += record & done
        return result


def run():
    branches = []
    for seed in SEEDS:
        cohort = Cycles(seed).grow(START)
        dates = np.random.default_rng([seed, 1001]).integers(288, 352, cohort.n)
        for mode in ("stable", "reverse"):
            for schedule, effect in ARMS:
                d = deepcopy(cohort).follow(schedule, effect, mode, dates)
                print(seed, mode, schedule, effect, d["alive"].sum(), flush=True)
                branches.append(d)
    data = {k: np.concatenate([d[k] for d in branches]) for k in branches[0]}
    report(data)
    np.savez_compressed(HERE / "lives.npz", **data)


if __name__ == "__main__":
    run()
