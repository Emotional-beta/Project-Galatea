"""Single-life neural Q-learning with the same replay as rehearsal.py."""
import argparse
import csv
from functools import partial

import numpy as np

from experiment import RESULTS, SEEDS, run, summary
from rehearsal import Rehearsal, milestones


class MemoryNet(Rehearsal):
    """Independent 12 -> 16 tanh -> 9 MLPs. Train both layers on every backup."""

    def __init__(self, name, n, rng, **options):
        super().__init__(name, n, rng, **options)
        del self.q
        self.w = rng.normal(0, 0.25, (n, 12, 16)).astype(np.float32)
        self.u = rng.normal(0, 0.001, (n, 9, 16)).astype(np.float32)

    def _values(self, s):
        h = np.tanh(self.w[self.rows, s])
        q = np.einsum("nij,nj->ni", self.u, h)
        return np.where(self.allowed[s], q, -np.inf)

    def _policy(self, s, obs):
        allowed = self.allowed[s]
        untried = allowed & ~self.tried[self.rows, s]
        values = self._values(s)
        best = values == values.max(1, keepdims=True)
        p = (1-self.epsilon)*best/best.sum(1, keepdims=True)
        p += self.epsilon*allowed/allowed.sum(1, keepdims=True)
        new = untried.any(1)
        p[new] = untried[new]/untried[new].sum(1, keepdims=True)
        return self._outside(p, obs)

    def _backup(self, s, a, next_s, rewards, alive):
        target = rewards + self.gamma * self._values(next_s).max(1) * alive
        w, u = self.w[self.rows, s], self.u[self.rows, a]
        h = np.tanh(w)
        error = target - np.einsum("ij,ij->i", u, h)
        grad = (1 - h*h) * u
        step = self.live * self.alpha * error
        # Bound the first-order change in Q(s,a) by alpha * abs(error).
        step /= np.maximum(1, (grad*grad + h*h).sum(1))
        self.w[self.rows, s] = w + step[:, None] * grad
        self.u[self.rows, a] = u + step[:, None] * h


class EventNet(MemoryNet):
    """Pair a rise in sensed energy with one of the last seven decisions."""

    def __init__(self, name, n, rng, *, rule, replay=6):
        super().__init__(name, n, rng, timing="paused", replay=replay, lag=6)
        if rule not in ("none", "fixed", "history", "swallow", "rare"):
            raise ValueError(rule)
        self.rule = rule
        self.count = np.zeros((n, 9), np.int32)
        self.hits = np.zeros((n, self.lag+1, 9), np.int32)
        self.chosen = np.zeros((n, self.lag+1), np.int32)
        self.assignments = np.full((n, 10), -1, np.int8)
        self.used = np.zeros_like(self.chosen, bool)

    def probs(self, obs):
        self.energy = obs[:, 0].copy()
        return super().probs(obs)

    def _assign(self, rows, current):
        past = [current] + [transition[1] for transition in reversed(self.pending)]
        actions = np.stack([a[rows] for a in past], axis=1)
        lags = np.arange(len(past))
        available = ~self.used[rows, :len(past)]
        if self.rule == "history":
            # Score each relative action by how often this delay to a rise
            # has followed it, compared with its total frequency so far.
            key = (rows[:, None], lags, actions)
            self.hits[key] += 1
            score = self.hits[key] / self.count[rows[:, None], actions]
        elif self.rule == "rare":
            score = 1 / self.count[rows[:, None], actions]
        elif self.rule == "swallow":
            score = (actions == 2)
        else:
            score = (lags == 3) if self.rule == "fixed" else (lags == 0)
        return np.where(available, score, 0).argmax(1)

    def update(self, actions, rewards, next_obs, alive):
        a = np.where(actions < 5, actions, 5+self.mapping[self.rows, (actions-5).clip(0)])
        self.count[self.rows, a] += self.live
        self.used[:, 1:] = self.used[:, :-1]
        self.used[:, 0] = False
        rows = np.flatnonzero(self.live & (next_obs[:, 0] > self.energy))
        if len(rows):
            lag = self._assign(rows, a)
            number = self.chosen[rows].sum(1)
            early = number < self.assignments.shape[1]
            self.assignments[rows[early], number[early]] = lag[early]
            self.chosen[rows, lag] += 1
            self.used[rows, lag] = True
            # Swap rewards in the pending queue, preserving one reward per
            # decision. Neither a rise nor its recipient can be counted twice.
            rewards = rewards.copy()
            for k in range(1, len(self.pending)+1):
                selected = rows[lag == k]
                old = self.pending[-k][3]
                old[selected], rewards[selected] = rewards[selected], old[selected]
        super().update(actions, rewards, next_obs, alive)


def cases():
    for timing in ("immediate", "paused", "aligned"):
        for replay in (0, 6):
            yield "both", timing, replay, "reverse", 3, 0
    for order in ("current", "forward"):
        yield "both", "aligned", 6, order, 3, 0
    for delay, jitter in ((2, 0), (4, 0), (3, 1)):
        yield "both", "aligned", 6, "reverse", delay, jitter
    for replay in (0, 6):
        yield "relative", "aligned", replay, "reverse", 3, 0


def event_cases():
    for delay, jitter in ((3, 0), (3, 1)):
        for rule in ("none", "fixed", "history", "swallow"):
            yield "both", rule, 6, delay, jitter
        yield "both", "history", 0, delay, jitter
    for delay in (2, 4):
        yield "both", "history", 6, delay, 0


def control_cases():
    for delay, jitter in ((3, 0), (3, 1)):
        yield "both", "rare", 6, delay, jitter
        yield "relative", "history", 6, delay, jitter
    for delay in (2, 4):
        yield "both", "fixed", 6, delay, 0


def measure(seed, suite):
    RESULTS.mkdir(exist_ok=True)
    rows, arrays = [], {}
    groups = {"net": cases, "events": event_cases, "controls": control_cases}
    for i, case in enumerate(groups[suite]()):
        if suite != "net":
            support, rule, replay, delay, jitter = case
            timing, order = rule, "reverse"

            def factory(*args):
                agent = EventNet(*args, rule=rule, replay=replay)
                arrays[f"{i}_chosen"] = agent.chosen
                arrays[f"{i}_assignments"] = agent.assignments
                return agent
        else:
            support, timing, replay, order, delay, jitter = case
            factory = partial(MemoryNet, timing=timing, replay=replay, order=order)
        data, _ = run(support, "moving", seed, 1024, 512, factory=factory,
                      delay=delay, jitter=jitter)
        row = dict(seed=seed, case=i, support=support, timing=timing, replay=replay,
                   order=order, delay=delay, jitter=jitter, **summary(data), **milestones(data))
        rows.append(row)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        print(seed, i, support, timing, replay, order, delay, jitter, row["ate"],
              row["twice"], row["again"], row["alive"], flush=True)
    prefix = "memory-net" if suite == "net" else f"memory-net-{suite}"
    with (RESULTS/f"{prefix}-{seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS/f"{prefix}-{seed}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("net", "events", "controls"), nargs="?", default="net")
    args = parser.parse_args()
    for seed in SEEDS:
        measure(seed, args.suite)
