"""Single-life reverse replay in 001-B. Run from experiments/eden/movement."""
import csv
from collections import deque
from functools import partial

import numpy as np

from experiment import RESULTS, SEEDS, Spatial, run, summary


class Rehearsal(Spatial):
    """Tabular Q replaces the network. Only Spatial's coordinate transform is reused."""
    relative = True
    gamma = 0.95
    alpha = 0.25
    epsilon = 0.2

    def __init__(self, name, n, rng, *, timing="aligned", replay=6, order="reverse", lag=3):
        if timing not in ("immediate", "paused", "aligned"):
            raise ValueError(timing)
        if order not in ("reverse", "forward", "current"):
            raise ValueError(order)
        self.rows = np.arange(n)
        self.live = np.ones(n, bool)
        self.pending = deque()
        self.timing = timing
        self.lag = 0 if timing == "immediate" else lag
        self.recent = deque(maxlen=replay)
        self.order = order
        self.q = np.zeros((n, 12, 9), np.float32)
        self.tried = np.zeros_like(self.q, bool)
        self.allowed = np.ones((12, 9), bool)
        if name != "relative":
            state = np.arange(12)
            empty, far = state % 3 == 0, state >= 6
            self.allowed[:, :2] = (empty & ~far)[:, None]
            self.allowed[:, 2:4] = (~empty)[:, None]
            if name == "focus":
                self.allowed[:, 5:] = (empty & far)[:, None]
            elif name != "both":
                raise ValueError(name)
        self.q[:, ~self.allowed] = -np.inf

    @staticmethod
    def encode(obs):
        return obs[:, 1:4].argmax(1) + 3*(obs[:, 0] >= 0) + 6*(obs[:, 4] == 0)

    def _policy(self, s, obs):
        allowed = self.allowed[s]
        untried = allowed & ~self.tried[self.rows, s]
        values = self.q[self.rows, s]
        best = values == values.max(1, keepdims=True)
        p = (1-self.epsilon)*best/best.sum(1, keepdims=True)
        p += self.epsilon*allowed/allowed.sum(1, keepdims=True)
        new = untried.any(1)
        p[new] = untried[new]/untried[new].sum(1, keepdims=True)
        return self._outside(p, obs)

    def probe(self, obs):
        return self._policy(self.encode(obs), obs)

    def probs(self, obs):
        self.s = self.encode(obs)
        self.mapping = self._permutation(obs)
        return self._policy(self.s, obs)

    def _backup(self, s, a, next_s, rewards, alive):
        value = self.q[self.rows, s, a]
        bootstrap = self.q[self.rows, next_s].max(1) * alive
        target = rewards + self.gamma * bootstrap
        self.q[self.rows, s, a] += self.live * self.alpha * (target-value)

    def update(self, actions, rewards, next_obs, alive):
        a = np.where(actions < 5, actions, 5+self.mapping[self.rows,(actions-5).clip(0)])
        next_s = self.encode(next_obs)
        self.tried[self.rows, self.s, a] |= self.live
        self.pending.append((self.s, a, next_s, rewards.copy(), alive.copy()))
        if len(self.pending) > self.lag:
            transition = self.pending.popleft()
            # Assign one observed reward to each matured transition. Paused
            # keeps the original pairing with exactly the same update delay.
            if self.timing == "aligned":
                s, prev, successor, _, survived = transition
                transition = (s, prev, successor, rewards.copy(), survived)
            self._backup(*transition)
            older = reversed(self.recent) if self.order == "reverse" else self.recent
            for previous in older:
                self._backup(*(transition if self.order == "current" else previous))
            self.recent.append(transition)
        self.live &= alive


def milestones(data):
    """Unconditional counts and the step at which half of all births succeed."""
    result = {"twice": int((data["second"] > 0).sum())}
    for key in ("first", "second", "third"):
        times = data[key]
        observed = np.sort(times[times > 0])
        result[key+"_60"] = int((observed <= 60).sum())
        mid = (len(times)-1)//2
        result[key+"_half"] = int(observed[mid]) if len(observed) > mid else None
    return result


def cases(check):
    if check:
        for delay, jitter, order in [(2, 0, "reverse"), (4, 0, "reverse"), (3, 1, "reverse"),
                                     (3, 0, "current"), (3, 0, "forward")]:
            yield "both", "aligned", 6, order, delay, jitter, 3
        for delay, lag in [(3, 2), (3, 4), (2, 2), (4, 4)]:
            yield "both", "aligned", 6, "reverse", delay, 0, lag
    else:
        for support in ("both", "relative", "focus"):
            for timing in ("immediate", "paused", "aligned"):
                for replay in (0, 6):
                    yield support, timing, replay, "reverse", 3, 0, 3


def measure(seed, check=False):
    RESULTS.mkdir(exist_ok=True)
    rows, arrays = [], {}
    for i, (support, timing, replay, order, delay, jitter, lag) in enumerate(cases(check)):
        factory = partial(Rehearsal, timing=timing, replay=replay, order=order, lag=lag)
        data, _ = run(support, "moving", seed, 1024, 512, factory=factory,
                      delay=delay, jitter=jitter)
        extra = dict(order=order, delay=delay, jitter=jitter, lag=lag) if check else {}
        row = dict(seed=seed, case=i, support=support, timing=timing, replay=replay,
                   **extra, **summary(data), **milestones(data))
        rows.append(row)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        print(seed, support, timing, replay, extra, row["ate"], row["twice"],
              row["again"], row["alive"], flush=True)
    prefix = "rehearsal-check" if check else "rehearsal"
    with (RESULTS/f"{prefix}-{seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS/f"{prefix}-{seed}.npz", **arrays)


if __name__ == "__main__":
    for seed in SEEDS:
        measure(seed)
        measure(seed, check=True)
