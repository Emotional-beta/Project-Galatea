"""Paid hints in childhood, then matched unfamiliar devices without food."""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
SEEDS = (*range(12301, 12309), *range(12901, 12909))
N, SYMBOLS, STEPS = 512, 256, 1200
WINDOWS = ((0, 30), (30, 120), (120, 600))
GROUPS = ("fixed", "fixed_replay", "changing", "changing_replay")


def stream(seed, channel):
    return np.random.default_rng([915, seed, channel])


def people(seed, n):
    rng = stream(seed, 0)
    return rng.uniform(.04, .08, n), rng.uniform(.12, .18, n), rng.integers(2, size=n)


def choose(w, temp, known, quality, draw):
    # Each memory state has three motor values and a shared cue coefficient.
    i = np.arange(len(w))
    q = w[i, known]
    q[:, :2] += q[:, 3:] * quality
    p = np.exp(q[:, :3] / temp[:, None])
    threshold = draw * p.sum(1)
    a = (threshold >= p[:, 0]).astype(int) + (threshold >= p[:, :2].sum(1))
    return a, q[i, a]


def learn(w, rate, known, quality, a, estimate, reward):
    i = np.arange(len(w))
    d = rate * (reward - estimate)
    w[i, known, a] += d
    j = i[a != 2]
    w[j, known[j], 3] += d[j] * quality[j, a[j]]


def quality(key, hits, count):
    # Signed agreement with the revealed answer, with two prior observations.
    return np.where(key[:, None] == np.arange(2), count, 2 * hits[:, None] - count) / (count + 2)


def childhood(seed, n, changing, replay=None, steps=STEPS):
    rate, temp, key = people(seed, n)
    rng = stream(seed, 1)
    actions = stream(seed, 2 if replay is None else 3)
    tables = stream(seed, 4)
    i = np.arange(n)
    w = np.zeros((n, 2, 4))
    memory = np.full((n, SYMBOLS), -1, dtype=np.int8)
    times = np.empty((steps, n), dtype=np.int8)
    hits = rng.binomial(24, .5, n)
    unknown = correct = useful = 0
    for t in range(steps):
        if t == 0 or (changing and t % 120 == 0):
            rule = tables.integers(2, size=memory.shape, dtype=np.int8)
            memory.fill(-1)  # A visible new edition has its own symbol table.
        cue = rng.integers(SYMBOLS, size=n)
        answer = rule[i, cue]
        remembered = memory[i, cue]
        known = (remembered >= 0).astype(int)
        noise, guess = rng.integers(2, size=(2, n))
        x = quality(key, hits, t + 24)
        a, value = choose(w, temp, known, x, actions.random(n))
        hint = np.where(a == key, answer, noise)
        prediction = np.where(known, remembered, np.where(a == 2, guess, hint))
        right = prediction == answer
        times[t] = (np.where(right, 6 + 6 * (a != 2), 54)
                    if replay is None else replay[t])
        learn(w, rate, known, x, a, value, (54 - times[t]) / 48)
        memory[i, cue] = answer
        hits += noise == answer
        unknown += (1 - known).sum()
        correct += right.sum()
        useful += ((known == 0) & (a == key)).sum()
    return w, times, (unknown / times.size, correct / times.size, useful / unknown, times.mean())


def adult(seed, w):
    """Matched forks. Each fresh item has either been demonstrated once or never."""
    n = len(w)
    rate, temp, key = people(seed, n)
    rng = stream(seed, 5)
    # same/unknown, same/known, flipped/unknown, flipped/known
    known = np.repeat([0, 1, 0, 1], n)
    keys = np.concatenate([key, key, 1 - key, 1 - key])
    state = np.tile(w, (4, 1, 1))
    rate, temp = np.tile(rate, 4), np.tile(temp, 4)
    hits = rng.binomial(24, .5, n)
    rows = []
    for start, stop in WINDOWS:
        counts = np.zeros((4, 3))
        for t in range(start, stop):
            x = quality(keys, np.tile(hits, 4), t + 24)
            a, value = choose(state, temp, known, x, np.tile(rng.random(n), 4))
            learn(state, rate, known, x, a, value, 0.)
            # Each independent binary item can be represented by whether noise
            # agrees with its answer. Both hints are exposed after the decision.
            hits += rng.integers(2, size=n)
            outcomes = np.stack([a == keys, a == (1 - keys), a == 2], axis=1)
            counts += outcomes.reshape(4, n, 3).sum(1)
        rows.append(counts.reshape(2, 2, 3) / (n * (stop - start)))
    return np.array(rows)


def batch(seed):
    logs, measurements = [], []
    for changing in (False, True):
        times = None
        for replay in (False, True):
            w, observed, log = childhood(seed, N, changing, times)
            if replay:
                np.testing.assert_array_equal(times, observed)
            times = observed
            logs.append(log)
            measurements.append(adult(seed, w))
    return logs, measurements


def interval(v):
    m = v.mean()
    d = 2.13145 * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - d, m + d, v[:8].mean(), v[8:].mean()


def report(results):
    OUT.mkdir(exist_ok=True)
    logs, data = (np.array(z) for z in zip(*results))
    with (OUT / "effort_batches.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["seed", "group", "child_unknown", "child_correct", "child_hint_if_unknown",
                      "meal_second", "start", "end", "flip", "known", "hint", "noise", "skip"])
        for b, seed in enumerate(SEEDS):
            for g, group in enumerate(GROUPS):
                for t, (start, stop) in enumerate(WINDOWS):
                    for flip in range(2):
                        for known in range(2):
                            out.writerow([seed, group, *logs[b, g], start + 1, stop, flip, known,
                                          *data[b, g, t, flip, known]])
    with (OUT / "effort_summary.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["group", "start", "end", "flip", "measure_pp", "mean", "low", "high", "first8", "last8"])
        for t, (start, stop) in enumerate(WINDOWS):
            for flip in range(2):
                y = data[:, :, t, flip] * 100
                gap = y[:, :, 0] - y[:, :, 1]
                for name, v in (("hint_unknown", y[:, :, 0, 0]), ("noise_unknown", y[:, :, 0, 1]),
                                ("hint_known", y[:, :, 1, 0]), ("noise_known", y[:, :, 1, 1]),
                                ("query_gap", -gap[:, :, 2]), ("selective", gap[:, :, 0] - gap[:, :, 1])):
                    fixed, changing = v[:, 0] - v[:, 1], v[:, 2] - v[:, 3]
                    for group, z in [*zip(GROUPS, v.T), ("fixed_net", fixed), ("changing_net", changing),
                                     ("changing_net-fixed_net", changing - fixed)]:
                        out.writerow([group, start + 1, stop, flip, name, *interval(z)])


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        report(list(pool.map(batch, SEEDS)))
