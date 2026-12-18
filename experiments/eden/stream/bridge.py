"""Frozen 001-E networks on interleaved observations of fruit and one door."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "doors"))
from cohort import Start, ORIGINAL, REPEAT, OUT

MODELS = ("middle", "same")
LINKS = ("aligned", "independent", "reversed")
RATE = 3 / 16
ALPHA = 1 / 24
SECONDS = 3072


def load():
    from learn import WINDOW
    weights = []
    groups = []
    for seed in ORIGINAL + REPEAT:
        n = Start(seed).n
        groups.extend(["D" if seed in ORIGINAL else "repeat"] * n)
        pair = []
        for model in MODELS:
            with np.load(OUT / f"memory-{seed}-{model}-16.npz") as z:
                c, m, v = (z[f"arr_{j}"] for j in range(3))
            assert c.shape == (n, 4, 6)
            pair.append((np.tanh(WINDOW @ c[:, :3] + c[:, 3:]), m, v[:, :, 0]))
        weights.append([np.stack(x, axis=1) for x in zip(*pair)])
    return np.array(groups), tuple(np.concatenate(x).astype(float) for x in zip(*weights))


def next_bad(previous, burst, draw):
    # Both transition matrices preserve P(bad) = 3/16, including at a switch.
    persistence = np.where(burst, 2 / 3, 0.)
    return draw < np.where(previous, persistence, RATE / (1 - RATE) * (1 - persistence))


def stream(n, seconds=SECONDS, seed=601):
    rng = np.random.default_rng(seed)
    mode = rng.random((n, 2)) < .5
    switch = rng.integers(320, 641, size=mode.shape)
    jam = rng.random(n) < RATE
    bad = np.repeat((rng.random((n, 1)) < RATE), 3, axis=1)
    for t in range(seconds):
        flip = switch == t
        mode ^= flip
        switch[flip] += rng.integers(320, 641, size=flip.sum())
        taste, attempt, fruit_draw, door_draw = rng.random((4, n))
        eat, try_door = taste < .25, attempt < .125
        fruit_mode = np.column_stack((mode, ~mode[:, 0]))
        bad[eat] = next_bad(bad[eat], fruit_mode[eat], fruit_draw[eat, None])
        jam[try_door] = next_bad(jam[try_door], mode[try_door, 0], door_draw[try_door])
        yield np.flatnonzero(eat), ~bad[eat], np.flatnonzero(try_door), ~jam[try_door]


class Reader:
    """Rows are people, then training versions, then paired fruit streams."""
    def __init__(self, weights):
        self.filters, self.m, self.v = weights
        n = len(self.m)
        self.z = np.zeros((n, 2, 3, 6))
        self.triplet = np.zeros((n, 3), dtype=int)
        self.fruits = np.zeros(n, dtype=int)
        self.lags = np.zeros((n, 4))

    def observe(self, eat, good, attempt, opened):
        self.triplet[eat] = (2 * self.triplet[eat] + good) % 8
        self.fruits[eat] += 1
        i = eat[self.fruits[eat] >= 3]
        x = self.filters[i[:, None, None], np.arange(2)[:, None], self.triplet[i, None, :]]
        a = np.where(self.fruits[i] == 3, 1., ALPHA)
        self.z[i] += a[:, None, None, None] * (x - self.z[i])
        self.lags[attempt, :3] = self.lags[attempt, 1:]
        self.lags[attempt, 3] = np.where(opened, 1., -1.)

    def predict_jam(self, i):
        m, v = self.m[i], self.v[i]
        h = self.z[i] @ m[:, :, :6]
        h += (self.lags[i, None, None, :] @ m[:, :, 6:10]) + m[:, :, 10:]
        logit = (np.tanh(h) @ v[:, :, :8, None])[..., 0] + v[:, :, 8:]
        return 1 / (1 + np.exp(logit))


def evaluate(weights, observations):
    reader = Reader(weights)
    n = len(reader.z)
    count = np.zeros((n, 2), dtype=int)
    jam = np.zeros_like(count)
    forecast = np.zeros((n, 2, 2, 3))
    loss = np.zeros_like(forecast)
    total = np.zeros((n, 6), dtype=int)
    for eat, good, attempt, opened in observations:
        ready = (reader.lags[attempt, 0] != 0) & (reader.fruits[attempt] >= 3)
        i, y = attempt[ready], ~opened[ready]
        p = reader.predict_jam(i)
        error = (p - y[:, None, None]) ** 2
        match = (reader.lags[i] == [1, 1, 1, -1]).all(axis=1)
        for k, keep in enumerate((slice(None), match)):
            rows = i[keep]
            count[rows, k] += 1
            jam[rows, k] += y[keep]
            forecast[rows, k] += p[keep]
            loss[rows, k] += error[keep]
        reader.observe(eat, good, attempt, opened)
        total[eat, 0] += 1
        total[eat, 1:4] += ~good
        total[attempt, 4] += 1
        total[attempt, 5] += ~opened
    return count, jam, forecast, loss, total


def interval(delta, count):
    # Ratio of sums, paired cluster standard error (one island per row).
    mean = delta.sum() / count.sum()
    residual = delta - mean * count
    width = 1.96 * residual.std(ddof=1) * np.sqrt(len(count)) / count.sum()
    return mean, mean - width, mean + width


def report(groups, count, jam, forecast, loss, total):
    for group in ("all", "D", "repeat"):
        take = np.ones(len(groups), bool) if group == "all" else groups == group
        totals = total[take].sum(axis=0)
        for k, history in enumerate(("all", "1110")):
            trials = count[take, k]
            events = trials.sum()
            for j, model in enumerate(MODELS):
                for a, link in enumerate(LINKS):
                    errors = loss[take, k, j, a]
                    gain, lo, hi = interval(loss[take, k, j, 1] - errors, trials)
                    yield dict(group=group, model=model, history=history, link=link,
                               islands=take.sum(), contributing=(trials > 0).sum(), events=events,
                               fruit_bad=totals[a+1] / totals[0], door_jam=totals[5] / totals[4],
                               observed=jam[take, k].sum() / events,
                               predicted=forecast[take, k, j, a].sum() / events,
                               brier=errors.sum() / events, gain=gain, lo=lo, hi=hi)


if __name__ == "__main__":
    groups, weights = load()
    assert len(groups) == 6573
    rows = list(report(groups, *evaluate(weights, stream(len(groups)))))
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / "bridge.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
