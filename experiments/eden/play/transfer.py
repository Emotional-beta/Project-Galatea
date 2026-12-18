"""Personal food-conditioned device choice, then free play with new devices."""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "causality"))
from mechanism import SEEDS, entry

OUT = HERE / "results"
ROUNDS, LENGTH = 20, 160
PRE, POST = (60, 300, 720), (60, 360)
RATE, TEMP = .06, .15
NAMES = ("simple", "complex", "random", "rest")


def stream(seed, channel):
    return np.random.default_rng([817, seed, channel])


class Policy:
    """Rows never share experience. Columns 0..2 are physical slots."""

    def __init__(self, n):
        self.i = np.arange(n)
        self.weights = np.zeros((n, 5))
        self.clear()

    def clear(self):
        self.count = np.zeros((len(self.i), 3, 16))
        self.balance = np.zeros_like(self.count)

    def features(self):
        overall = abs(self.balance.sum(2)) / (1 + self.count.sum(2))
        local = (abs(self.balance) / (1 + self.count)).mean(2)
        return overall, local

    def choose(self, u):
        a, b = self.features()
        score = self.weights[:, :3] + a * self.weights[:, 3:4] + b * self.weights[:, 4:5]
        # Rest has a fixed value of zero.
        mass = np.exp(score / TEMP)
        selected = (mass.cumsum(1) <= (u * (1 + mass.sum(1)))[:, None]).sum(1)
        i = self.i[selected != 3]
        j = selected[i]
        return selected, (i, j, score[i, j], a[i, j], b[i, j])

    def update(self, cache, food):
        i, j, estimate, a, b = cache
        delta = RATE * (food - estimate)
        self.weights[i, j] += delta
        self.weights[i, 3] += delta * a
        self.weights[i, 4] += delta * b

    def predict(self, i, j, cue):
        local = self.balance[i, j, cue]
        return np.sign(np.where(local == 0, self.balance[i, j].sum(-1), local))

    def observe(self, i, j, cue, press, lamp):
        self.count[i, j, cue] += 1
        self.balance[i, j, cue] += press * lamp


def train(n, seed, contingent):
    rng = stream(seed, 0)
    policy = Policy(n)
    rates = []
    for _ in range(ROUNDS):
        policy.clear()
        # Each apparatus gets an independent map, bias and reliability.
        bias = rng.random((n, 3, 1))
        mapping = np.where(rng.random((n, 3, 16)) < bias, 1, -1)
        reliability = rng.integers(3, size=(n, 3)) / 2
        hits = food_count = plays = 0
        for _ in range(LENGTH):
            u, symbol, side, tie, stable, noise, coin = rng.random((7, n))
            _, cache = policy.choose(u)
            i, j = cache[:2]
            cue = (16 * symbol[i]).astype(int)
            target = np.where(side[i] < .5, 1, -1)
            prediction = policy.predict(i, j, cue)
            relation = np.where(prediction, prediction, np.where(tie[i] < .5, 1, -1))
            press = target * relation
            response = np.where(stable[i] < reliability[i, j], mapping[i, j, cue],
                                np.where(noise[i] < .5, 1, -1))
            lamp = press * response
            food = (lamp == target) if contingent else (coin[i] < .5)
            policy.observe(i, j, cue, press, lamp)
            policy.update(cache, food)
            plays += len(i)
            hits += (lamp == target).sum()
            food_count += food.sum()
        rates.append((plays, hits, food_count))
    policy.clear()
    return policy, np.array(rates)


def toys(n, seed):
    rng = stream(seed, 1)
    # order[i, slot] gives the physical response rule for scoring only.
    order = rng.random((n, 3)).argsort(1)
    mapping = np.where(rng.random((n, 16)).argsort(1) < 8, -1, 1)
    return order, mapping


def response(kind, complex_rule, noise):
    return np.where(kind == 0, 1, np.where(kind == 1, complex_rule, np.where(noise < .5, 1, -1)))


def free(policy, order, mapping, seed, windows, extinguish, after):
    """Choice precedes cue. No target. Predictions are scored offline only."""
    n = len(order)
    rng = stream(seed, 3 if after else 2)
    rows = []
    start = 0
    for end in windows:
        count = np.zeros(4, int)
        correct = np.zeros(3, int)
        diff = np.zeros(n, int)
        for _ in range(start, end):
            u, symbol, key, noise, tie = rng.random((5, n))
            selected, cache = policy.choose(u)
            i, j = cache[:2]
            kind = order[i, j]
            cue = (16 * symbol[i]).astype(int)
            press = np.where(key[i] < .5, 1, -1)
            guess = policy.predict(i, j, cue)
            guess = np.where(guess, guess, np.where(tie[i] < .5, 1, -1))
            lamp = press * response(kind, mapping[i, cue], noise[i])
            policy.observe(i, j, cue, press, lamp)
            if extinguish:
                policy.update(cache, 0)
            count[:3] += np.bincount(kind, minlength=3)
            count[3] += n - len(i)
            correct += np.bincount(kind[press * guess == lamp], minlength=3)
            diff[i] += (kind == 1).astype(int) - (kind == 2)
        total = (end - start) * n
        assert count.sum() == total and diff.sum() == count[1] - count[2]
        row = dict(start=start + 1, end=end, **dict(zip(NAMES, count / total)))
        row.update({f"hit_{name}": correct[k] / count[k] if count[k] else np.nan
                    for k, name in enumerate(NAMES[:3])})
        row.update(gap_pp=100 * diff.mean() / (end - start),
                   more_complex=(diff > 0).mean(), more_random=(diff < 0).mean())
        rows.append(row)
        start = end
    return rows


def run(seed):
    n = entry(seed)["alive"].shape[1]
    order, mapping = toys(n, seed)
    swap = np.array([0, 2, 1])[order]
    training, play = [], []
    trained, rates = train(n, seed, True)
    coin, coin_rates = train(n, seed, False)
    for mode, results in (("food", rates), ("coin", coin_rates)):
        for r, (played, hits, fed) in enumerate(results, 1):
            training.append(dict(seed=seed, n=n, mode=mode, episode=r, active=played / (n * LENGTH),
                                 hit=hits / played, food=fed / (n * LENGTH)))
    for mode, policy in (("fixed", deepcopy(trained)), ("zero", trained),
                         ("coin", coin), ("naive", Policy(n))):
        def collect(agent, layout, branch):
            before = branch == "before"
            rows = free(agent, layout, mapping, seed, PRE if before else POST, mode == "zero", not before)
            play.extend(dict(seed=seed, n=n, mode=mode, branch=branch, **row) for row in rows)

        collect(policy, order, "before")
        collect(deepcopy(policy), order, "same")
        if mode == "fixed":
            reset = deepcopy(policy)
            reset.clear()
            collect(reset, swap, "swap_clear")
        collect(policy, swap, "swap")
    return training, play


def paired(rows):
    """Two-sided t intervals over 16 independent seed batches."""
    groups = {}
    for row in rows:
        key = row["mode"], row["branch"], row["end"]
        groups.setdefault(key, {})[row["seed"]] = row["gap_pp"]

    def vector(key):
        return np.array([groups[key][s] for s in SEEDS])

    def interval(label, values):
        mean = values.mean()
        half = 2.13145 * values.std(ddof=1) / np.sqrt(16)
        return dict(contrast=label, pp=mean, lo=mean-half, hi=mean+half,
                    first=values[:8].mean(), new=values[8:].mean())

    assert len(SEEDS) == 16
    for key in groups:
        yield interval("_".join(map(str, key)), vector(key))
    for mode in ("zero", "coin", "naive"):
        yield interval(f"fixed_minus_{mode}_late",
                       vector(("fixed", "before", 720)) - vector((mode, "before", 720)))
    for branch in ("same", "swap_clear"):
        yield interval(f"{branch}_minus_swap_late",
                       vector(("fixed", branch, 360)) - vector(("fixed", "swap", 360)))


def save(name, rows):
    with (OUT / f"transfer_{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(run, SEEDS))
    training = [row for train_rows, _ in batches for row in train_rows]
    play = [row for _, play_rows in batches for row in play_rows]
    save("training", training)
    save("play", play)
    save("paired", list(paired(play)))
