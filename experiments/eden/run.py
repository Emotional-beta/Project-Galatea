"""Run Eden 001-A from this folder. All test conditions use paired world IDs."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from env import Config, Eden
from neural import Neural
from online import Online
from tabular import Tabular


@dataclass(frozen=True)
class Trial:
    model: str
    delay: int = 3
    grace: int = 0
    initial: int = 60
    fast: int = 0
    flip: int = 0
    horizon: int = 512
    nutrition: int = 10
    mirror: bool = False
    freeze_at: int = 0
    jitter: int = 0

    @property
    def key(self):
        return (f"{self.model}_d{self.delay}_g{self.grace}_e{self.initial}"
                f"_f{self.fast}_r{self.flip}_t{self.horizon}_n{self.nutrition}"
                + ("_mirror" if self.mirror else "")
                + (f"_stop{self.freeze_at}" if self.freeze_at else "")
                + (f"_j{self.jitter}" if self.jitter else ""))


def trials(suite):
    if suite in ("main", "pretrain"):
        models = (["B", "frozen", "no_trace", "table", "actor", "random", "clock"]
                  if suite == "main" else ["A", "C", "A2", "C2", "A3", "C3"])
        return [Trial(m, d, g) for m in models for d in (0, 3, 8) for g in (0, 120)]
    if suite == "growth":
        return (
            [Trial("B", d, g, e) for d in (3, 8) for e in (20, 40, 60) for g in (0, 60, 120, 240)
             if not (e == 60 and g in (0, 120))]
            + [Trial("B", d, g, fast=f) for d in (3, 8) for g in (0, 120) for f in (30, 120)]
        )
    if suite == "transfer":
        return ([Trial(m, 3, 120, flip=256) for m in ("B", "table", "A", "C", "clock")]
                + [Trial(m, 3, 120, nutrition=4) for m in ("B", "table", "A", "C", "clock")]
                + [Trial(m, d, 120, horizon=2048) for d in (3, 8) for m in ("B", "table", "A", "C")])
    if suite == "sensing":
        return [Trial(m, d, g) for m in ("rnn", "plain", "rnn_frozen", "plain_frozen")
                for d in (0, 3, 8) for g in (0, 120)]
    if suite == "replication":
        return ([Trial(m, d, g) for m in ("B", "frozen", "no_trace", "table", "random")
                 for d in (3, 8) for g in (0, 120)]
                + [Trial("B", d, 60) for d in (3, 8)]
                + [Trial("B", 8, 0, fast=120), Trial("B", 8, 120, initial=40),
                   Trial("B", 3, 120, flip=256)])
    if suite == "mechanism":
        return ([Trial(m, 3, 120, mirror=True) for m in ("B", "frozen", "no_trace", "table")]
                + [Trial("B", d, 120, freeze_at=t) for d in (3, 8) for t in (10, 30, 59, 120, 256)]
                + [Trial(m, d, g) for m in ("eps20", "eps00", "scale10", "scale100")
                   for d in (3, 8) for g in (0, 120)]
                + [Trial("B", d, 60, horizon=2048) for d in (3, 8)]
                + [Trial("B", 8, 0, fast=120, horizon=2048),
                   Trial("B", 8, 120, initial=40, horizon=2048)])
    if suite == "timing":
        return ([Trial(m, d, g, jitter=3) for m in ("B", "table", "no_trace", "A", "C")
                 for d in (3, 8) for g in (0, 120)]
                + [Trial("B", d, 60, jitter=3) for d in (3, 8)]
                + [Trial("B", d, 120, jitter=3, horizon=2048) for d in (3, 8)])
    if suite == "short":
        # B at d=3 / d=8 is already part of the growth suite.
        return [Trial(m, d, 60)
                for m in ("B", "frozen", "no_trace", "table", "actor", "random", "clock", "A", "C")
                for d in (0, 3, 8) if m != "B" or d == 0]
    raise ValueError(suite)


def make_agent(name, n, rng):
    if name in ("random", "clock"):
        return None
    if name == "table":
        return Tabular(n)
    if name == "actor":
        return Online(n, rng)
    if name in ("eps20", "eps00", "scale10", "scale100"):
        settings = {"eps20": {"epsilon": 0.2}, "eps00": {"epsilon": 0},
                    "scale10": {"scale": 0.01}, "scale100": {"scale": 0.1}}
        return Neural(n, rng, **settings[name])
    if name in ("rnn", "plain", "rnn_frozen", "plain_frozen"):
        from continuous import Continuous
        return Continuous(n, rng, recurrent=name.startswith("rnn"),
                          alpha=0 if name.endswith("frozen") else 0.01)
    if name in ("B", "frozen", "no_trace"):
        kwargs = {"B": {}, "frozen": {"alpha": 0}, "no_trace": {"lam": 0}}[name]
        return Neural(n, rng, **kwargs)
    if name in ("A", "A2", "A3", "C", "C2", "C3"):
        import torch
        from ac import AC
        torch.set_num_threads(2)
        return AC(n, name[0] == "C", f"checkpoints/ac{name[1:]}.pt")
    raise ValueError(name)


def sample(p, u):
    # Inverse CDF with the last endpoint set to 1 by construction.
    return (u[:, None] >= p[:, :4].cumsum(axis=1)).sum(axis=1)


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def probe(agent, env):
    # Standardize to a hungry, empty-handed observation following a wait.
    # No call to step, no feedback, and no RNN state committed.
    x = np.zeros((len(env.alive), 9), np.float32)
    x[:, 0] = -0.5
    x[:, [1, 8]] = 1
    p = agent.probe(x)
    pick = (p[:, 0] - p[:, 1]) * (1 - 2 * env.food)
    x[:, 1] = 0
    x[:, 2] = 1
    swallow0 = agent.probe(x)[:, 2].copy()
    x[:, 2] = 0
    x[:, 3] = 1
    swallow1 = agent.probe(x)[:, 2]
    swallow = (swallow0 - swallow1) * (1 - 2 * env.food)
    return (np.where(env.alive, pick, np.nan), np.where(env.alive, swallow, np.nan))


def simulate(trial, n, seed, example=None):
    # Separate streams keep mappings and action quantiles paired across agents.
    worlds, weights, draws, timing = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    food = worlds.integers(2, size=n)
    if trial.mirror:
        food = 1 - food
    cfg = Config(delay=trial.delay, grace=trial.grace, initial=trial.initial,
                 immediate_steps=trial.fast, nutrition=trial.nutrition, jitter=trial.jitter)
    env = Eden(cfg, food, timing)
    agent = make_agent(trial.model, n, weights)
    horizon = trial.horizon
    data = {"food": food, "death": np.zeros(n, int)}
    for k in ("first_pick", "first_swallow", "first_good", "first_gain", "second_gain",
              "gains", "early_eats", "early_good", "late_eats", "late_good", "late_steps"):
        data[k] = np.zeros(n, int)
    data["late_deviation"] = np.zeros(n, float)
    curve, log = [], []
    obs = env.obs()
    for t in range(horizon):
        if trial.flip and t == trial.flip:
            # World intervention. Previously swallowed items digest as before.
            env.food[:] = 1 - env.food
        if t in (0, 59, 119, 255, horizon - 1) and agent is not None:
            data[f"pref_{t}"], data[f"gulp_{t}"] = probe(agent, env)
        u = draws.random(n)
        if trial.model == "random":
            a = (u * 5).astype(int)
        elif trial.model == "clock":
            # Ignores observations. One of each object every 10 steps.
            a = np.full(n, (0, 2, 1, 2, 4, 4, 4, 4, 4, 4)[t % 10])
        else:
            p = agent.probs(obs)
            if not np.isfinite(p).all():
                raise ArithmeticError(f"Invalid policy at {t} in {trial.key}")
            a = sample(p, u)
        live = env.alive.copy()
        pick = live & (env.hand == -1) & (a < 2)
        eat = live & (env.hand >= 0) & (a == 2)
        good = eat & (env.hand == env.food)
        if example is not None and live[example]:
            i = example
            row = dict(step=t+1, energy_before=env.energy[i], hand=env.hand[i],
                       food=env.food[i], action=a[i], nutritious=int(good[i]))
        r = env.step(a)
        next_obs = env.obs()
        if agent is not None and (not trial.freeze_at or t < trial.freeze_at):
            agent.update(a, r, next_obs, env.alive)
        obs = next_obs
        if example is not None and live[example]:
            row.update(gain=int(env.delivered[i]), energy_after=env.energy[i], reward=r[i])
            log.append(row)
        data["death"][live & ~env.alive] = t + 1
        for key, event in (("first_pick", pick), ("first_swallow", eat), ("first_good", good),
                           ("first_gain", env.delivered), ("second_gain", env.delivered & (data["gains"] == 1))):
            data[key][(data[key] == 0) & event] = t + 1
        data["gains"] += env.delivered
        if 128 <= t < 256:
            data["early_eats"] += eat
            data["early_good"] += good
        if t >= horizon - 128:
            data["late_eats"] += eat
            data["late_good"] += good
            data["late_steps"] += live
            data["late_deviation"] += np.abs(env.energy - 80) * live
        if (t+1) % 8 == 0 or t in (0, 58, 59, 118):
            curve.append(dict(step=t+1, live=int(env.alive.sum()),
                              fed=int((data["first_gain"] > 0).sum()),
                              fed_twice=int((data["second_gain"] > 0).sum())))
    data["survived"] = env.alive.copy()
    data["selective"] = env.alive & (data["late_good"] >= 8) & (4*data["late_good"] >= 3*data["late_eats"])
    return data, curve, log


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("main", "growth", "transfer", "pretrain", "sensing",
                                          "replication", "mechanism", "timing", "short"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", help="One trial key, for exporting a life or rerunning one cell")
    parser.add_argument("--example", type=int, help="Zero-based world index to export")
    args = parser.parse_args()
    replicate = args.suite == "replication"
    if args.seed is None:
        args.seed = 28122026 if replicate else 20261218
    if args.out is None:
        args.out = Path("results") / ("replica" if replicate else "raw")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [t for t in trials(args.suite) if not args.only or t.key == args.only]
    if not cases:
        parser.error("Trial key not found")
    for trial in cases:
        start = perf_counter()
        data, curve, log = simulate(trial, args.n, args.seed, args.example)
        np.savez_compressed(args.out / (trial.key + ".npz"), seed=args.seed, **data)
        save_csv(args.out / (trial.key + ".csv"), curve)
        if log:
            save_csv(args.out / f"world{args.example}_{trial.key}.csv", log)
        print(trial.key, "alive", data["survived"].sum(), "selective", data["selective"].sum(),
              f"of {args.n}, {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    run()
