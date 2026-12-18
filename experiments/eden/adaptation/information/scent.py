"""001-C supplement: pay to sense a noisy cue during one continuing life."""
import argparse
from copy import deepcopy
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "movement"))
from memory_net import EventNet
from world import World

START, END = 256, 512
DEV = 681601
SEEDS = (681611, 681612)


@dataclass(frozen=True)
class Case:
    name: str
    cost: int = 1
    timing: str = "before"
    learn_gate: bool = True
    learn_colour: bool = True


CASES = (
    Case("early"),
    Case("noise", timing="noise"),
    Case("late", timing="after"),
    Case("frozen", learn_gate=False, learn_colour=False),
    Case("fixed_gate", learn_gate=False),
    Case("fixed_colour", learn_colour=False),
    Case("blind", timing="never"),
    *(Case(f"cost{cost}", cost) for cost in (0, 2, 3, 4, 5)),
)


def sample(p, u):
    return (u[:, None] >= p[:, :-1].cumsum(axis=1)).sum(axis=1)


def grow(seed, n):
    """Preserve the four streams of movement/experiment.run; add a fifth."""
    streams = np.random.SeedSequence(seed).spawn(5)
    islands, weights, draws = map(np.random.default_rng, streams[:3])
    env = World(islands.integers(2, size=n), int(islands.integers(2**32)))
    net = EventNet("both", n, weights, rule="history", replay=6)
    death = np.zeros(n, np.int16)
    for _ in range(START):
        actions = sample(net.probs(env.obs()), draws.random(n))
        reward = env.step(actions)
        net.update(actions, reward, env.obs(), env.alive)
        death[(death == 0) & ~env.alive] = env.t
    return env, net, death, streams[4]


class Draws:
    """Pair harvests by ordinal number, locomotion by world second."""

    def __init__(self, stream, n):
        rng = np.random.default_rng(stream)
        shape = ((END - START) // 5 + 1, n)
        self.key = rng.integers(2, size=n)
        self.food = rng.integers(2, size=shape)
        self.odor = self.food ^ self.key ^ (rng.random(shape) < 0.1)
        self.noise = rng.integers(2, size=shape)
        self.sniff = rng.random(shape)
        self.pick = rng.random(shape)
        self.walk = rng.random((END - START, n))


class Choice:
    """Two nested decisions. Both learn only from the observed body return."""

    def __init__(self, net, case):
        self.case = case
        n = len(net.rows)
        self.gate = np.zeros((n, 2))
        # Read the individual's own hungry, empty-hand contact preference.
        obs = np.zeros((n, 18), np.float32)
        obs[:, 0] = -0.5
        obs[:, 1] = obs[:, 4] = 1
        p = net.probe(obs)[:, :2]
        self.colour = np.repeat(0.1 * (p - p.mean(1, keepdims=True))[:, None], 3, axis=1)

    def p_sniff(self):
        if self.case.timing == "never":
            return np.zeros(len(self.gate))
        return 0.1 + 0.8 / (1 + np.exp((self.gate[:, 0] - self.gate[:, 1]) / 0.14))

    def pick(self, rows, seen, u):
        values = self.colour[rows, seen]
        return (u < 0.5 + 0.4 * np.sign(values[:, 1] - values[:, 0])).astype(int)

    def update(self, rows, paid, recalled, action, reward):
        # A late cue can participate in the same retrospective update, but
        # the choice has already been committed without seeing it.
        if self.case.learn_gate:
            index = (rows, paid.astype(int))
            self.gate[index] += 0.25 * (reward - self.gate[index])
        if self.case.learn_colour:
            index = (rows, recalled, action)
            self.colour[index] += 0.25 * (reward - self.colour[index])


def branch(start, net, death, draws, case):
    env = deepcopy(start)
    death = death.copy()
    n = len(env.alive)
    policy = Choice(net, case)
    counts = {k: np.zeros(n, np.int16) for k in (
        "offers", "sniffs", "eaten", "good", "early_offers", "early_sniffs",
        "late_offers", "late_sniffs", "late_eaten", "late_good",
    )}
    # Finish any old mouthful, including any fruit already in hand at 256.
    ready = np.full(n, START + 1 + env.cfg.delay)
    before = np.zeros(n)
    paid = np.zeros(n, bool)
    recalled = np.full(n, 2)
    action = np.zeros(n, int)
    for t in range(START, END):
        obs = env.obs()
        motor = sample(net.probe(obs), draws.walk[t - START])
        contact = obs[:, 4] == 1
        holding = env.hand >= 0
        motor[contact] = 4
        motor[holding] = 2
        # Allow walking to the next fruit during digestion. At contact wait
        # for the last return and enough headroom for one full portion.
        rows = np.flatnonzero(env.alive & contact & ~holding & (ready <= t) & (env.energy <= 75))
        if rows.size:
            index = counts["offers"][rows], rows
            env.food[rows] = draws.food[index]
            before[rows] = env.energy[rows]
            paid[rows] = draws.sniff[index] < policy.p_sniff()[rows]
            cue = draws.noise[index] if case.timing == "noise" else draws.odor[index]
            seen = np.where(paid[rows] & (case.timing != "after"), cue, 2)
            action[rows] = policy.pick(rows, seen, draws.pick[index])
            motor[rows] = action[rows]
            recalled[rows] = np.where(paid[rows], cue, 2)
            ready[rows] = t + 2 + env.cfg.delay
            for prefix in ("", "early_" if t < START + 64 else "late_" if t >= END - 64 else None):
                if prefix is not None:
                    counts[prefix + "offers"][rows] += 1
                    counts[prefix + "sniffs"][rows] += paid[rows]

        env.step(motor)
        # No digestion coincides with a new decision. Pay on the pick step.
        env.energy[rows] = np.maximum(0, env.energy[rows] - case.cost * paid[rows])
        env.alive[rows] &= env.energy[rows] > 0
        death[(death == 0) & ~env.alive] = env.t
        if t > START:
            counts["eaten"] += env.swallowed
            counts["good"] += env.good
            if t >= END - 64:
                counts["late_eaten"] += env.swallowed
                counts["late_good"] += env.good
        done = np.flatnonzero(env.alive & (ready == env.t) & (counts["offers"] > 0))
        if done.size:
            reward = (abs(before[done] - 80) - abs(env.energy[done] - 80)) / 10
            policy.update(done, paid[done], recalled[done], action[done], reward)

    return dict(**counts, death=death, energy=env.energy, p_last=policy.p_sniff())


def ratio(num, den):
    return num / den if den else np.nan


def summarize(case, result, entrants):
    d = result
    alive = d["death"] == 0
    summary = dict(case=case.name, cost=case.cost, births=len(alive), entered=entrants.sum(),
                   survived=alive.sum(), last=d["p_last"][entrants].mean(),
                   last_alive=d["p_last"][alive].mean() if alive.any() else np.nan,
                   good_per_birth=d["good"].mean(),
                   late_good_rate=ratio(d["late_good"].sum(), d["late_eaten"].sum()))
    for phase in ("early", "late"):
        paid, offers = d[phase + "_sniffs"], d[phase + "_offers"]
        summary[phase + "_participants"] = (offers > 0).sum()
        summary[phase + "_per_birth"] = paid.mean()
        summary[phase + "_rate"] = ratio(paid.sum(), offers.sum())
        summary[phase + "_alive_rate"] = ratio(paid[alive].sum(), offers[alive].sum())
    return summary


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pool():
    batches = []
    for seed in SEEDS:
        with np.load(HERE / "results" / f"scent-{seed}.npz") as d:
            batches.append(dict(d))
    pooled = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    entrants = pooled["entered"]
    summaries, comparisons = [], []
    for case in CASES:
        prefix = case.name + "_"
        d = {k[len(prefix):]: v for k, v in pooled.items() if k.startswith(prefix)}
        summaries.append(summarize(case, d, entrants))
        if case.name == "early":
            continue
        for metric, delta in (
            ("last", (pooled["early_p_last"] - d["p_last"])[entrants]),
            ("survival", (pooled["early_death"] == 0).astype(float) - (d["death"] == 0)),
        ):
            diff = delta.mean()
            half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
            comparisons.append(dict(early_minus=case.name, metric=metric, n=len(delta),
                                    diff=diff, low=diff-half, high=diff+half))
    save_rows(HERE / "results" / "pooled.csv", summaries)
    save_rows(HERE / "results" / "paired.csv", comparisons)


def run(seed, n, save):
    env, net, death, stream = grow(seed, n)
    draws = Draws(stream, n)
    data = dict(entered=env.alive, energy256=env.energy, old_food=env.food, key=draws.key)
    rows = []
    for case in CASES:
        d = branch(env, net, death, draws, case)
        data.update({case.name + "_" + k: v for k, v in d.items()})
        s = summarize(case, d, env.alive)
        rows.append(dict(seed=seed, **s))
        print(seed, case.name, s["entered"], s["survived"],
              *(round(s[k], 3) for k in ("early_rate", "late_rate", "last", "last_alive",
                                          "late_good_rate", "good_per_birth")), flush=True)
    if save:
        path = HERE / "results"
        path.mkdir(exist_ok=True)
        np.savez_compressed(path / f"scent-{seed}.npz", **data)
        save_rows(path / f"scent-{seed}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        for seed in SEEDS:
            run(seed, 1024, True)
        pool()
    else:
        run(DEV, 512, False)
