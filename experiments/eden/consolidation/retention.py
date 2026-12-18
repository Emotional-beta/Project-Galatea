"""M3: paired interference challenges on the 24 h K1 prediction head."""
import csv
from copy import deepcopy
from itertools import product
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ARMS = ("stable", "replay", "change")
MODES = ("rest", "shrink", "replay", "both", "awake", "shuffle", "recent", "last", "spaced")
HOURS = (4, 24, 168)
K = 32


class Head:
    """The m,u update from Yard.step after a non-fresh active observation."""
    def __init__(self, m, u):
        self.m, self.u = m.copy(), u.copy()

    def forward(self, x):
        h = np.tanh((x[:, :, None] * self.m[:, :4]).sum(1) + self.m[:, 4])
        logit = (h * self.u[:, :8]).sum(1) + self.u[:, 8]
        return h, 1 / (1 + np.exp(-logit))

    def learn(self, record):
        x, y = record[:, :4], record[:, 4]
        h, prob = self.forward(x)
        grad = .12 * (y - prob)
        delta = grad[:, None] * (1 - h*h) * self.u[:, :8]
        self.m[:, :4] += x[:, :, None] * delta[:, None, :]
        self.m[:, 4] += delta
        self.u[:, :8] += grad[:, None] * h
        self.u[:, 8] += grad
        return (prob >= .5) == y

    def score(self, records):
        return np.mean([(self.forward(x[:, :4])[1] >= .5) == x[:, 4] for x in records], 0)


def schedule(island):
    rng = np.random.default_rng([7301, 12908, int(island)])
    patterns = rng.permutation(list(product((-1, 1), repeat=4)))
    rows = np.column_stack((patterns, np.tile([0, 0, 1, 1], 4)))

    def blocks(items, count):
        return np.concatenate([rng.permutation(items) for _ in range(count)])

    initial = np.concatenate([blocks(rows[:4], 24), blocks(rows[8:], 4)])
    bank = initial[:K].copy()
    for i in range(K, len(initial)):
        j = rng.integers(i+1)
        if j < K:
            bank[j] = initial[i]
    order = rng.permutation(K)
    bank = bank[order]
    shuffled = bank.copy()
    shuffled[:, 4] = rng.permutation(shuffled[:, 4])
    reverse = blocks(rows[:4], 8)
    reverse[:, 4] = 1 - reverse[:, 4]
    return dict(initial=initial, bank=bank, recent=initial[-K:][order],
                shuffle=shuffled, last=np.repeat(initial[-1:], K, axis=0),
                during=blocks(rows[8:], 4), later=blocks(rows[8:], 21),
                old=rows[:4], reverse=reverse, novel=blocks(rows[4:8], 8))


def intervene(base, s, mode):
    model = deepcopy(base)
    replay = s[mode] if mode in ("shuffle", "recent", "last") else s["bank"]
    for t in range(4):
        for rec in s["during"][8*t:8*t+8]:
            model.learn(rec)
        if mode == "awake" and t == 3:
            for rec in replay:
                model.learn(rec)
        # Identical quiet intervals. No time-dependent parameters in this head.
        if mode == "spaced":
            for rec in replay[8*t:8*t+8]:
                model.learn(rec)
        if t == 3:
            if mode in ("shrink", "both"):
                model.u *= .5
            if mode not in ("rest", "shrink", "awake", "spaced"):
                for rec in replay:
                    model.learn(rec)
    return model


def challenge(model, records):
    branch = deepcopy(model)
    right = np.stack([branch.learn(rec) for rec in records])
    rounds = right.reshape(8, 4, -1).all(1)
    reached = rounds[1:] & rounds[:-1]
    # Count until the end of the second perfect round. Cap at 32, report failures too.
    cost = np.where(reached.any(0), 8+4*reached.argmax(0), 32)
    return right[:16].mean(0), cost, reached.any(0).astype(float)


def run(arm):
    with np.load(ROOT.parent / "continuity" / "results" / f"K1-{arm}-12908.npz") as z:
        ids = z["ids"]
        base = Head(z["m"], z["u"])
    draws = [schedule(i) for i in ids]
    s = {k: np.stack([d[k] for d in draws], axis=1) for k in draws[0]}
    for rec in s["initial"]:
        base.learn(rec)
    saved = dict(ids=ids, before=base.score(s["old"]))
    for mode in MODES:
        model = intervene(base, s, mode)
        saved[mode+"_m"] = model.m.copy()
        saved[mode+"_u"] = model.u.copy()
        if mode == "awake":
            np.testing.assert_array_equal(model.m, saved["replay_m"])
            np.testing.assert_array_equal(model.u, saved["replay_u"])
        for t, rec in enumerate(s["later"], 1):
            model.learn(rec)
            if t in HOURS:
                prefix = f"{mode}_{t}_"
                saved[prefix+"old"] = model.score(s["old"])
                for key in ("reverse", "novel"):
                    acc, cost, hit = challenge(model, s[key])
                    saved[prefix+key] = acc
                    saved[prefix+key+"_cost"] = cost
                    saved[prefix+key+"_hit"] = hit
    np.savez_compressed(OUT / f"{arm}.npz", **saved)
    print(arm, "initial accuracy", saved["before"].mean(), flush=True)
    for mode, ref in [(m, "rest") for m in MODES] + [
            ("both", "replay"), ("spaced", "replay"), ("awake", "replay"),
            ("replay", "shuffle"), ("replay", "recent"), ("replay", "last")]:
        for t in HOURS:
            for metric in ("old", "reverse", "novel", "reverse_cost", "novel_cost",
                           "reverse_hit", "novel_hit"):
                scale = 1 if metric.endswith("cost") else 100
                value = scale*saved[f"{mode}_{t}_{metric}"]
                diff = value - scale*saved[f"{ref}_{t}_{metric}"]
                mid = diff.mean()
                margin = 1.96*diff.std(ddof=1)/np.sqrt(len(ids))
                yield dict(arm=arm, mode=mode, ref=ref, hour=t, metric=metric, n=len(ids),
                           score=round(value.mean(), 4), diff=round(mid, 4),
                           lo=round(mid-margin, 4), hi=round(mid+margin, 4))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = [row for arm in ARMS for row in run(arm)]
    with (OUT/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
