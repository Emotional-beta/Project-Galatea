"""Paired 18:00 to noon food-delivery probes on the expanded garden."""
from __future__ import annotations

import argparse
import csv
import os
from copy import deepcopy
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from garden import Garden, grid, OUT as GARDEN

OUT = Path(__file__).parent / "results" / "morning"
HOME, DAY, EVENING = 12, 144, 60
CUTOFF, DAWN, STOP = 36, 72, 108  # steps from 18:00
HANG = 17
ARMS = ("stable", "replay", "change")
BRANCHES = ("none", "good", "bad")
ORDER = tuple((near, b) for near in (0, 1) for b in BRANCHES)


class Morning(Garden):
    def begin(self, near, branch):
        assert self.width == 21 and self.tick % DAY in (EVENING, EVENING + 24)
        self.start = self.tick - (self.tick % DAY - EVENING)
        self.offset = self.tick - self.start
        self.near = near
        self.branch = branch
        self.home = np.zeros_like(self.stock)
        self.offer = np.full(len(self.ids), -1)
        self.offer_energy = np.full(len(self.ids), np.nan)
        self.offer_expected = self.offer_energy.copy()
        self.missing = np.zeros_like(self.alive)
        self.reserve_missing = self.missing.copy()

    def transfer(self, item, eligible):
        """Move one existing fruit per eligible person, without making a new one."""
        idx = self.y.r, item
        moved = eligible & (self.stock[idx] > 0)
        self.stock[idx] -= moved
        self.home[idx] += moved
        return eligible & ~moved

    def decide(self, draw):
        # Days.step calls this after actual tree replenishment.
        t = self.tick - self.start
        if t == DAWN:
            rich = self.fertile()
            if self.near:
                self.reserve_missing = self.transfer(rich, self.alive)
            if self.branch != "none":
                self.missing = self.transfer(rich ^ int(self.branch == "bad"),
                                             self.alive & (self.offer >= 0))

        # Each of the two foods is represented by its nearest available source.
        # Keep this view through the physical walk, restoring the orchard afterwards.
        self.orchard, self.inventory = self.tree, self.stock
        if self.home.any():
            g = grid(self.width)
            def distance(target):
                pos = self.y.pos[:, None]
                return abs(g.X[pos] - g.X[target]) + abs(g.Y[pos] - g.Y[target])
            self.local_source = ((self.home > 0) &
                                 ((self.stock == 0) | (distance(HOME) <= distance(self.tree))))
            self.tree = np.where(self.local_source, HOME, self.tree)
            self.stock = np.where(self.local_source, self.home, self.stock)
        else:
            self.local_source = None
        action, direction = super().decide(draw)
        if t < CUTOFF:
            first = (self.offer < 0) & (self.y.pos == HOME) & ~self.asleep & (action == -1)
            self.offer[first] = t - self.offset
            self.offer_energy[first] = self.y.energy[first]
            self.offer_expected[first] = self.expected[first].sum(1)
            if self.branch != "none":
                action[first] = HANG
        return action, direction

    def step(self):
        before = self.home + self.stock
        replenishment = (self.alive & self.provision())[:, None] & (self.stock < 3)
        trace = super().step()
        self.ate_here = np.zeros_like(self.alive)
        if self.local_source is not None:
            self.ate_here = (self.local_source & (self.stock < self.home)).any(1)
            np.copyto(self.home, self.stock, where=self.local_source)
            np.copyto(self.inventory, self.stock, where=~self.local_source)
            self.tree, self.stock = self.orchard, self.inventory
            trace[:, 8:10] = self.stock
            trace[:, 10:12] = self.tree
        eaten = trace[:, 5, None] == np.array([11, 12])
        assert np.array_equal(before + replenishment - eaten, self.stock + self.home)
        assert (self.home >= 0).all() and (self.stock >= 0).all()
        return trace


def probe(initial, near, branch):
    p = deepcopy(initial)
    p.__class__ = Morning
    p.begin(near, branch)
    dawn = DAWN - p.offset
    traces = np.empty((len(p.ids), STOP - p.offset, 19), np.float32)
    for i in range(STOP - p.offset):
        traces[:, i, :16] = p.step()
        traces[:, i, 16:18] = p.home
        traces[:, i, 18] = p.ate_here
    np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                               rtol=0, atol=1e-7)
    np.testing.assert_array_equal(p.y.at - initial.y.at, (p.spent-initial.spent)*1200)
    act = traces[:, :, 5]
    prep = (act == HANG).sum(1) * 10
    assert np.array_equal(prep, ((p.offer >= 0) & (branch != "none")) * 10)
    food = np.isin(act, [11, 12, 14, 15])
    sleep = (act == 13).sum(1) * 10
    eat = np.isin(act[:, dawn:], [11, 12])
    breakfast = np.where(eat.any(1), eat.argmax(1), STOP - DAWN) * 10
    minimum = np.minimum(initial.y.energy, traces[:, :, 6].min(1))
    rich = initial.fertile()
    rows = []
    for i, ident in enumerate(p.ids):
        rows.append(dict(seed=p.seed, arm=p.arm, id=ident, eligible=int(p.offer[i] >= 0),
                         start_energy=initial.y.energy[i], start_sleep=initial.s[i],
                         start_expected=initial.expected[i].sum(), start_t=p.offer[i],
                         start_guess_a=initial.belief[i, 0], start_guess_b=initial.belief[i, 1],
                         offer_energy=p.offer_energy[i], offer_expected=p.offer_expected[i],
                         rich=rich[i], near=near, branch=branch, minutes=food[i].sum()*10+prep[i],
                         prep=prep[i], breakfast=breakfast[i], no_meal=int(not eat[i].any()),
                         sleep=sleep[i], minimum=minimum[i], alive=int(p.alive[i]),
                         missing=int(p.missing[i]), reserve_missing=int(p.reserve_missing[i]),
                         home_used=int(traces[i, :, 18].any()), dawn_pos=int(traces[i, dawn-1, 0])))
    return rows, traces


def run_arm(arm, seed, late=False):
    key = f"{arm}-{seed}.npz"
    p = Garden.load(GARDEN / ("end-" + key))
    assert p.tick % DAY == 0 and p.width == 21 and p.burn == .5
    offset = 24 if late else 0
    p.run(EVENING + offset)
    if late:
        key = "late-" + key
    outside = p.y.pos.copy()
    p.y.pos[p.alive] = HOME
    p.save(OUT / ("start-" + key))
    rows, records = [], {}
    for near, branch in ORDER:
        data, log = probe(p, near, branch)
        if records:
            assert all(a["start_t"] == b["start_t"] for a, b in zip(rows, data))
        if near:
            assert np.array_equal(records[f"0_{branch}"][:, :DAWN-offset], log[:, :DAWN-offset])
        rows.extend(data)
        records[f"{near}_{branch}"] = log
    np.savez_compressed(OUT / ("actions-" + key), ids=p.ids, pre_move=outside, **records)
    return rows


def run(seed, late=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [row for arm in ARMS for row in run_arm(arm, seed, late)]
    tag = "late-" if late else ""
    with (OUT / f"paths-{tag}{seed}.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(seed, len(rows)//6, "paths,", sum(r["eligible"] for r in rows)//6, "eligible", flush=True)


def summarize(late=False):
    tag = "late-" if late else ""
    report = []
    for group, seeds in (("original", [12908, 15311, 12307]), ("fresh", [26219])):
        rows = []
        for seed in seeds:
            with (OUT / f"paths-{tag}{seed}.csv").open(encoding="utf-8") as fp:
                rows.extend(csv.DictReader(fp))
        for near, branch in ORDER:
            base = {(r["seed"], r["arm"], r["id"]): int(r["minutes"]) for r in rows
                    if int(r["near"]) == near and r["branch"] == "none"}
            sample = [r for r in rows if int(r["near"]) == near and r["branch"] == branch]
            paired = {}
            for r in sample:
                key = r["seed"], r["arm"], r["id"]
                diff = base[key] - int(r["minutes"])
                paired.setdefault((key[0], key[2]), []).append(diff)
            assert all(len(v) == 3 for v in paired.values())
            delta = np.array([np.mean(v) for v in paired.values()])
            means = np.random.default_rng(2201).choice(delta, (5000, len(delta))).mean(1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            result = dict(group=group, near=near, branch=branch, n=len(sample), identities=len(paired),
                          saved=delta.mean(), lo=lo, hi=hi)
            for field in ("minutes", "breakfast", "sleep", "minimum"):
                result[field] = np.mean([float(r[field]) for r in sample])
            for field in ("no_meal", "eligible", "alive", "home_used", "missing", "reserve_missing"):
                result[field] = sum(int(r[field]) for r in sample)
            report.append(result)
    with (OUT / (tag + "summary.csv")).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=[12301, 12908, 15311, 12307, 26219])
    parser.add_argument("--late", action="store_true", help="Start the additional probe at 22:00")
    args = parser.parse_args()
    for case in args.seeds:
        run(case, args.late)
    if {12908, 15311, 12307, 26219}.issubset(args.seeds):
        summarize(args.late)
