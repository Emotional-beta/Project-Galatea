"""Independent, supervised calibration of the three-device experiment."""
from math import comb
import csv

import numpy as np

from inherit import ORIGINAL, REPEAT, OUT, paired

CLASSES = ("light_to_door", "door_to_light", "common")
TRAIN = 192
TEST_PER_CLASS = 32
FLIP = .10
PLANS = {"observe": (), "light": (0,), "prop": (1,), "both": (0, 1),
         "balanced6": (0, 1) * 3, "random6": None, "adaptive6": None}


def device(kind, source, action=None):
    """Return physical light and door states. Either intervention is temporary."""
    light = np.asarray(source) | (action == 0)
    door = np.asarray(source) | (action == 1)
    return light | ((kind == 1) & door), door | ((kind == 0) & light)


def effects(kind):
    return np.stack((device(kind, False, 0)[1], device(kind, False, 1)[0]), axis=-1)


def ceiling(plan, flip):
    """Sum the largest joint mass over possible pairs of positive counts."""
    p = np.where(effects(np.arange(3)), 1 - flip, flip)
    mass = np.ones((1, 3)) / 3
    for action in (0, 1):
        n = plan.count(action)
        k = np.arange(n + 1)[:, None]
        multiplicity = np.array([comb(n, j) for j in range(n + 1)])[:, None]
        prob = multiplicity * p[:, action] ** k * (1 - p[:, action]) ** (n - k)
        mass = (mass[:, None, :] * prob).reshape(-1, 3)
    return mass.max(axis=1).sum()


def fit(labels, readings):
    """Separate Bernoulli estimates per person, class and action."""
    groups = labels[:, :, None] == np.arange(3)
    hits = groups.transpose(0, 2, 1).astype(int) @ readings.astype(int)
    return (hits + 1) / (groups.sum(axis=1)[:, :, None] + 2)


def predict(rates, name, read, random_actions, tie):
    # No class, source state, noise flags or unused readings are inputs.
    rows = np.arange(len(rates))
    weights = np.ones((len(rows), 3))
    for step in range(6):
        if name == "adaptive6":
            posterior = weights / weights.sum(axis=1, keepdims=True)
            mean = (posterior[:, :, None] * rates).sum(axis=1)
            variance = (posterior[:, :, None] * (rates - mean[:, None]) ** 2).sum(axis=1)
            action = variance.argmax(axis=1)
        elif name == "random6":
            action = random_actions[:, step]
        else:
            if step == len(PLANS[name]):
                break
            action = np.full(len(rows), PLANS[name][step])
        p = rates[rows, :, action]
        seen = read(step, action)
        weights *= np.where(seen[:, None], p, 1 - p)
    return np.where(weights == weights.max(axis=1, keepdims=True), tie, -1).argmax(axis=1)


def batch(seed, people):
    # Each row is a personal learner. Reuse draws across policies and worlds.
    learn, noise, control = [np.random.default_rng([7013, seed, i]) for i in range(3)]
    labels = learn.integers(3, size=(people, TRAIN))
    training = effects(labels) ^ (learn.random((people, TRAIN, 2)) < FLIP)
    rates = np.repeat(fit(labels, training), TEST_PER_CLASS, axis=0)
    n = len(rates)
    flips = noise.random((n, 6)) < FLIP
    random_actions = control.integers(2, size=(n, 6))
    tie = control.random((n, 3))
    result = {}
    for name in PLANS:
        counts = []
        for signature in effects(np.arange(3)):
            def read(step, action):
                return signature[action] ^ flips[:, step]
            answer = predict(rates, name, read, random_actions, tie)
            counts.append(np.bincount(answer, minlength=3))
        result[name] = np.array(counts)
    return result


def record(writer, group, seed, people, matrices):
    for name, matrix in matrices.items():
        for label, row in zip(CLASSES, matrix):
            writer.writerow([group, seed, people, name, label, *row])


def main():
    with (OUT / "diagnosis-limits.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["plan", "clean", "flip_10pct"])
        for name, plan in PLANS.items():
            if plan is not None:
                writer.writerow([name, *(round(ceiling(plan, q), 9) for q in (0, FLIP))])
    with (OUT / "diagnosis.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["group", "seed", "people", "plan", "truth", *CLASSES])
        for group, seeds in (("original", ORIGINAL), ("repeat", REPEAT)):
            total = {name: np.zeros((3, 3), int) for name in PLANS}
            population = 0
            for seed in seeds:
                people = int(paired(seed).sum())
                matrices = batch(seed, people)
                record(writer, group, seed, people, matrices)
                for name in PLANS:
                    total[name] += matrices[name]
                population += people
            record(writer, group, "all", population, total)
            print(group, population)
            for name, m in total.items():
                print(name, round(m.trace() / m.sum() * 100, 3), m.tolist())


if __name__ == "__main__":
    main()
