"""001-C: decompose the original 001-B history policy, keeping its sampler."""
from copy import deepcopy
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "movement"))
from transfer import HELD_OUT, RESULTS
from memory_net import EventNet
from world import World

N = 1024
START = 256
END = 512
SOURCES = ("none", "max", "untried", "random")
# bits: nutrition reversed / uniform exploration / untried override / learning
CASES = tuple(product((1, 0), repeat=4))


class Observer(EventNet):
    frozen = False

    def _backup(self, *args):
        if not self.frozen:
            super()._backup(*args)


def source(net, actions):
    """Only requested for pick and swallow (world and relative IDs agree)."""
    s = net.s
    fresh = (net.allowed[s] & ~net.tried[net.rows, s]).any(1)
    q = net._values(s)
    top = q[net.rows, actions] == q.max(1)
    return np.where(fresh, 2, np.where(top, 1, 3))


def probe(net, alternate):
    """Read-only, canonical state 0: low energy, empty hand, food in reach."""
    obs = np.zeros((len(alternate), 18), np.float32)
    obs[:, 0] = -.5
    obs[:, [1, 4]] = 1
    p = net.probe(obs)
    return np.stack((p[net.rows, alternate], p[net.rows, 1-alternate]), axis=1)


def draw(env, net, rng):
    p = net.probs(env.obs())
    a = (rng.random(len(p))[:, None] >= p[:, :-1].cumsum(1)).sum(1)
    return a, p[net.rows, a]


def grow(seed):
    worlds, weights, draws, _ = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    env = World(worlds.integers(2, size=N), int(worlds.integers(2**32)), nutrition=10)
    net = Observer("both", N, weights, rule="history", replay=6)
    data = {k: np.zeros(N, np.int16) for k in ("death", "pre_good", "pre_eaten")}
    while env.t < START:
        a, _ = draw(env, net, draws)
        r = env.step(a)
        data["death"][net.live & ~env.alive] = env.t
        if env.t > 128:
            data["pre_good"] += env.good
            data["pre_eaten"] += env.swallowed
        net.update(a, r, env.obs(), env.alive)
    data.update(food=env.food.copy(), cohort=env.alive.copy())
    return env, net, draws, data


def follow(birth, case):
    reverse, uniform, priority, learn = case
    env, net, draws, d = deepcopy(birth)
    alternate = 1 - d["food"]
    if reverse:
        env.food[:] = alternate
    if not uniform:
        net.epsilon = 0.
    if not priority:
        net.tried.fill(True)
    net.frozen = not learn
    for key in ("pick", "eat", "first_new", "post_good", "post_eaten", "late", "late_eaten",
                "miss", "misses", "pick_source", "eat_source", "held_source", "held_pick"):
        d[key] = np.zeros(N, np.int16)
    for key in ("pick_p", "eat_p"):
        d[key] = np.zeros(N)
    last_source = np.zeros(N, np.int16)
    last_pick = np.zeros(N, np.int16)
    monitor = uniform and priority and learn
    if monitor:
        # Compare to stable branch at exactly the same calendar second.
        d["curve"] = np.full((END-START+1, N, 2), np.nan)
        d["curve"][0, env.alive] = probe(net, alternate)[env.alive]
        d["epochs"] = np.zeros((N, 6), np.int16)
    while env.t < END and env.alive.any():
        a, p = draw(env, net, draws)
        r = env.step(a)
        d["death"][net.live & ~env.alive] = env.t
        picked = env.picked & (a == alternate)
        ate = env.good if reverse else (env.swallowed & ~env.good)
        for name, event in (("pick", picked), ("eat", ate)):
            first = event & (d[name] == 0)
            if first.any():
                d[name][first] = env.t
                d[name+"_p"][first] = p[first]
                d[name+"_source"][first] = source(net, a)[first]
                if name == "eat":
                    d["held_source"][first] = last_source[first]
                    d["held_pick"][first] = last_pick[first]
        if picked.any():
            last_source[picked] = source(net, a)[picked]
            last_pick[picked] = env.t
        d["first_new"][env.good & (d["first_new"] == 0)] = env.t
        d["post_good"] += env.good
        d["post_eaten"] += env.swallowed
        if env.t > END-128:
            d["late"] += env.good
            d["late_eaten"] += env.swallowed
        # Save the transition leaving the pending queue, then read final credit.
        s, action = net.pending[0][:2]
        net.update(a, r, env.obs(), env.alive)
        if env.t > START + net.lag:
            missed = env.alive & (action == 2) & (s % 3 == 1+d["food"]) & ~net.used[:, net.lag]
            d["miss"][missed & (d["miss"] == 0)] = env.t
            d["misses"] += missed
            if monitor:
                rows = np.flatnonzero(missed & (d["eat"] == 0) & (d["misses"] <= 6))
                d["epochs"][rows, d["misses"][rows]-1] = env.t
        if monitor:
            d["curve"][env.t-START, env.alive] = probe(net, alternate)[env.alive]
    d["alive"] = env.alive.copy()
    return d


def verify(seed, reverse, d):
    with np.load(RESULTS / f"transfer-{seed}.npz") as old:
        for key in ("food", "death", "pre_good", "pre_eaten", "post_good", "post_eaten",
                    "late", "late_eaten", "first_new", "alive"):
            np.testing.assert_array_equal(d[key], old[f"{10+reverse}_{key}"], err_msg=key)


def summarize(seed, case, d):
    row = dict(seed=seed, reverse=case[0], uniform=case[1], priority=case[2], learn=case[3],
               cohort=d["cohort"].sum(), alive=d["alive"].sum(),
               late8=(d["alive"] & (d["late"] >= 8)).sum())
    for name in ("pick", "eat"):
        event = d[name] > 0
        row[name] = event.sum()
        row[name+"_before"] = (event & ((d["miss"] == 0) | (d[name] <= d["miss"]))).sum()
        for i, label in enumerate(SOURCES[1:], 1):
            row[name+"_"+label] = (d[name+"_source"] == i).sum()
    return row


def pairs(seed, rev, stable):
    rows = []
    for k, t in enumerate(rev["epochs"].T, 1):
        idx = np.flatnonzero(t)
        a = rev["curve"][0, idx]
        b = rev["curve"][t[idx]-START, idx]
        c = stable["curve"][t[idx]-START, idx]
        common = np.isfinite(c[:, 0])
        row = dict(seed=seed, misses=k, n=len(idx), paired=common.sum())
        for name, values in (("initial", a), ("reverse", b), ("paired_reverse", b[common]),
                             ("paired_stable", c[common])):
            for j, color in enumerate(("alt", "old")):
                row[name+"_"+color] = values[:, j].sum()
        rows.append(row)
    return rows


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    rows, probes = [], []
    for seed in HELD_OUT:
        birth = grow(seed)
        arrays, monitored = {}, {}
        for case in CASES:
            d = follow(birth, case)
            if "curve" in d:
                verify(seed, case[0], d)
                monitored[case[0]] = d
            row = summarize(seed, case, d)
            rows.append(row)
            print(*row.values(), flush=True)
            prefix = "".join(map(str, case))
            arrays.update({prefix+"_"+key: val for key, val in d.items() if key != "curve"})
        probes.extend(pairs(seed, monitored[1], monitored[0]))
        epochs = monitored[1]["epochs"]
        for j, data in monitored.items():
            values = data["curve"][np.maximum(epochs-START, 0), np.arange(N)[:, None]]
            arrays[f"probe{j}"] = np.where(epochs[:, :, None] > 0, values, np.nan)
        arrays["initial"] = monitored[1]["curve"][0]
        np.savez_compressed(HERE / f"native-{seed}.npz", **arrays)
    write("summary.csv", rows)
    write("probes.csv", probes)


if __name__ == "__main__":
    run()
