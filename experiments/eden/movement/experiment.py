"""One uninterrupted life per world. Run from experiments/eden/movement."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from world import World
from baseline import BASE
from neural import Neural

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEEDS = (312181, 312182)


class Learner(Neural):
    """Extend 001-A's online network to 5 bearings and 9 actions."""

    def __init__(self, n, rng, *, freeze=False, trace=True, explore=None, bearing="full"):
        cfg = BASE["policy"]
        width = cfg["width"]
        self.gamma = cfg["gamma"]
        self.alpha = 0 if freeze else cfg["alpha"]
        self.decay = self.gamma * cfg["lam"] if trace else 0
        self.epsilon = cfg["epsilon"] if explore is None else explore
        self.bearing = bearing
        self.w = rng.normal(0, 1/width**0.5, (n, 30, width)).astype(np.float32)
        self.u = rng.normal(0, cfg["scale"], (n, 9, width)).astype(np.float32)
        self.tw, self.tu = np.zeros_like(self.w), np.zeros_like(self.u)
        self.rows = np.arange(n)
        self.live = np.ones(n, bool)

    def _forward(self, obs):
        b = obs[:, 4:9].argmax(1)
        if self.bearing == "contact":
            b = (b > 0).astype(int)
        elif self.bearing == "none":
            b = 0
        s = obs[:, 1:4].argmax(1) + 3*(obs[:, 0] >= 0) + 6*b
        h = np.tanh(self.w[self.rows, s])
        q = np.einsum("nij,nj->ni", self.u, h)
        best = q == q.max(1, keepdims=True)
        p = best / best.sum(1, keepdims=True, dtype=np.float32)
        return s, h, q, p*(1-self.epsilon) + self.epsilon/9


class Spatial(Learner):
    """Study sensory reference frames and physical availability without reward hints."""
    def __init__(self, n, rng, name):
        frozen = name.endswith("Frozen")
        name = name.removesuffix("Frozen")
        super().__init__(n, rng, freeze=frozen,
                         explore=0.2 if name.endswith("20") else (0 if name.endswith("00") else None))
        self.relative = name not in ("possible", "still")
        self.mask = 0 if name == "relative" else (2 if name.startswith("care") or name == "still" else 1)
        if name.startswith("focus"):
            self.mask = 3

    def _forward(self, obs):
        bearing = obs[:, 4:9].argmax(1)
        s = obs[:, 1:4].argmax(1) + 3*(obs[:, 0] >= 0)
        s += 6*((bearing > 0) if self.relative else bearing)
        h = np.tanh(self.w[self.rows, s])
        q = np.einsum("nij,nj->ni", self.u, h)
        allowed = np.ones_like(q, bool)
        if self.mask:
            empty = obs[:, 1] > 0
            allowed[:, :2] = (empty & (bearing == 0))[:, None]
            allowed[:, 2:4] = (~empty)[:, None]
            if self.mask == 2:
                allowed[:, 5:] = empty[:, None]
            if self.mask == 3:
                allowed[:, 5:] = (empty & (bearing != 0))[:, None]
        best = (q == np.where(allowed, q, -np.inf).max(1, keepdims=True)) & allowed
        p = best / best.sum(1, keepdims=True, dtype=np.float32)
        return s, h, q, p*(1-self.epsilon) + self.epsilon * allowed / allowed.sum(1,keepdims=True)

    def _permutation(self, obs):
        # World action -> relative action (toward, away, clockwise, counterclockwise).
        order = np.array([[0,1,2,3], [0,1,2,3], [1,0,3,2], [3,2,0,1], [2,3,1,0]])
        return order[obs[:, 4:9].argmax(1)]

    def _outside(self, p, obs):
        if self.relative:
            p[:, 5:] = np.take_along_axis(p[:, 5:], self._permutation(obs), axis=1)
        return p

    def probs(self, obs):
        if self.relative:
            self.mapping = self._permutation(obs)
        return self._outside(super().probs(obs), obs)

    def probe(self, obs):
        return self._outside(super().probe(obs), obs)

    def update(self, actions, rewards, next_obs, alive):
        if self.relative:
            actions = np.where(actions < 5, actions, 5+self.mapping[self.rows,(actions-5).clip(0)])
        super().update(actions, rewards, next_obs, alive)


def make(name, n, rng):
    if name == "random":
        return None
    if name in ("A", "C", "A2", "C2", "A3", "C3"):
        import torch
        from ac_move import MoveAC
        torch.set_num_threads(2)
        return MoveAC(n, name[0] == "C", HERE / ("move"+name[1:]+".pt"))
    if name.removesuffix("Frozen") in ("relative", "possible", "still", "both", "careful", "both20",
                                      "care20", "care", "both00", "focus", "focus20", "focus00"):
        return Spatial(n, rng, name)
    if name not in ("B", "freeze", "short", "greedy", "eps20"):
        raise ValueError(name)
    return Learner(n, rng, freeze=name == "freeze", trace=name != "short",
                   explore={"eps20": 0.2, "greedy": 0}.get(name))


def bearing_test(agent, n):
    """P(toward) minus 1/4 of movement probability at four matched observations."""
    if agent is None:
        return np.zeros(n)
    x = np.zeros((n, 18), np.float32)
    x[:, 0] = -0.5
    x[:, [1, 13]] = 1
    diff = np.zeros(n)
    for j in range(4):
        x[:, 5+j] = 1
        p = agent.probe(x)
        diff += p[:, 5+j] - p[:, 5:9].mean(1)
        x[:, 5+j] = 0
    return diff / 4


def run(name="B", mode="moving", seed=312181, n=1024, horizon=512, scramble=False,
        watch=None, factory=None, reach=None, bearing="full", release=None, reverse_at=None,
        **options):
    worlds, weights, draws, turns = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    env = World(worlds.integers(2, size=n), int(worlds.integers(2**32)), mode, **options)
    agent = (factory or make)(name, n, weights)
    if bearing != "full":
        if type(agent) is not Learner or bearing not in ("contact", "none"):
            raise ValueError(bearing)
        agent.bearing = bearing
    if reach not in (None, "toward", "random"):
        raise ValueError(reach)
    out = {k: np.zeros(n, dtype=np.int32) for k in
           ("arrival", "pick", "first", "second", "third", "death", "portions", "eaten", "moves", "closer",
            "after60", "late", "first_move", "first_toward", "late_moves", "late_closer",
            "assisted", "late_eaten", "pre_good", "pre_eaten", "post_good", "post_eaten",
            "first_new", "post_10", "post_10_good")}
    out["food"] = env.food.copy()
    logs = {i: [] for i in (watch or [])}

    def record(i, a):
        logs[i].append(dict(step=env.t, x=int(env.x[i]), y=int(env.y[i]), foodX=int(env.fx[i]),
                            foodY=int(env.fy[i]), hand=int(env.hand[i]), energy=float(env.energy[i]),
                            action=int(a), gain=bool(env.delivered[i]),
                            swallow=bool(env.t and env.swallowed[i]), picked=bool(env.t and env.picked[i])))

    for i in logs:
        record(i, 4)
    obs = env.obs()
    out["arrival"][:] = np.where(obs[:, 4] > 0, 0, -1)
    for t in range(horizon):
        if reverse_at is not None and t == reverse_at:
            # Previously swallowed fruit remains in the stomach with its original effect.
            env.food[:] = 1 - env.food
        if t in (0, 59, 255, horizon-1):
            out[f"pref{t}"] = np.where(env.alive, bearing_test(agent, n), np.nan)
        if not env.alive.any():
            continue
        u = draws.random(n)
        if agent is None:
            a = (9*u).astype(np.int64)
        else:
            p = agent.probs(obs)
            if not np.isfinite(p).all():
                raise ArithmeticError("non-finite policy")
            a = (u[:, None] >= p[:, :-1].cumsum(1)).sum(1)
        if scramble:
            a = np.where(a >= 5, turns.integers(5, 9, n), a)
        live = env.alive.copy()
        distance = abs(env.fx-env.x) + abs(env.fy-env.y)
        motor = a
        if reach and (release is None or t < release):
            # Keep the chosen action for learning. An out-of-reach grasp executes
            # one step only. It never picks up anything, even upon arrival.
            request = (a < 2) & (env.hand == -1) & (obs[:, 4] == 0) & live
            step = 5+obs[:, 5:9].argmax(1) if reach == "toward" else turns.integers(5, 9, n)
            motor = np.where(request, step, a)
            out["assisted"] += request
        move = live & (motor >= 5) & (distance > 0) & (env.hand == -1)
        r = env.step(motor)
        obs = env.obs()
        if agent is not None:
            agent.update(a, r, obs, env.alive)
        for i in logs:
            if live[i]:
                record(i, motor[i])
                if motor[i] != a[i]:
                    logs[i][-1]["reaching"] = int(a[i])
        near = abs(env.fx-env.x) + abs(env.fy-env.y)
        closer = move & (near < distance)
        initial = move & (out["first_move"] == 0)
        out["first_move"][initial] = t+1
        out["first_toward"][initial] = closer[initial]
        out["moves"] += move
        out["closer"] += closer
        out["arrival"][(out["arrival"] < 0) & live & (near == 0)] = t+1
        out["pick"][(out["pick"] == 0) & env.picked] = t+1
        out["first"][(out["first"] == 0) & env.good] = t+1
        out["second"][(out["portions"] == 1) & env.good] = t+1
        out["third"][(out["portions"] == 2) & env.good] = t+1
        out["portions"] += env.good
        out["eaten"] += env.swallowed
        if 128 <= t < 256:
            out["pre_good"] += env.good
            out["pre_eaten"] += env.swallowed
        if t >= 256:
            out["first_new"][(out["first_new"] == 0) & env.good] = t+1
            out["post_10_good"] += env.good & (out["post_10"] < 10)
            out["post_10"] += env.swallowed & (out["post_10"] < 10)
            out["post_good"] += env.good
            out["post_eaten"] += env.swallowed
        if t >= 60:
            out["after60"] += env.good
        if t >= horizon - 128:
            out["late"] += env.good
            out["late_eaten"] += env.swallowed
            out["late_moves"] += move
            out["late_closer"] += closer
        out["death"][live & ~env.alive] = t+1
    out["alive"] = env.alive.copy()
    return out, logs


def summary(data):
    def avg(key):
        v = data[key]
        return round(float(np.nanmean(v)), 6) if np.isfinite(v).any() else None
    return dict(n=len(data["alive"]), arrived=int((data["arrival"] >= 0).sum()),
                picked=int((data["pick"] > 0).sum()), ate=int((data["first"] > 0).sum()),
                again=int((data["portions"] >= 3).sum()), alive=int(data["alive"].sum()),
                late=int((data["alive"] & (data["late"] >= 8)).sum()),
                mean_food=avg("portions"), first_toward=int(data["first_toward"].sum()),
                pref0=avg("pref0"), pref59=avg("pref59"), pref255=avg("pref255"),
                food0=int((data["food"] == 0).sum()),
                live0=int((data["alive"] & (data["food"] == 0)).sum()))


def cases(suite):
    if suite == "main":
        return [(name, mode, {}) for name in ("B", "freeze", "random", "short")
                for mode in ("home", "fixed", "moving", "gradual")]
    if suite == "ac":
        return [(name, mode, {}) for name in ("A", "C")
                for mode in ("home", "fixed", "moving", "gradual")]
    if suite == "direction":
        return [(name, "moving", dict(scramble=True)) for name in ("A", "C", "B")]
    if suite == "seeds":
        return [(name, "moving", {}) for name in ("A2", "C2", "A3", "C3")]
    if suite == "lean":
        return [(name, "moving", dict(nutrition=6)) for name in ("A", "C", "A2", "C2", "A3", "C3")]
    if suite == "isolate":
        return [(name, "stationary", {}) for name in ("B", "freeze", "short", "random")]
    if suite in ("reach", "reachslow"):
        opts = {} if suite == "reach" else dict(grace=240, early_cost=0.125)
        return [(name, "moving", dict(bearing=b, reach=aid, **opts))
                for b in ("full", "contact", "none")
                for name, aid in (("B", None), ("B", "random"), ("B", "toward"), ("freeze", "toward"))]
    if suite in ("support", "nursery"):
        opts = {} if suite == "support" else dict(grace=240, early_cost=0.125)
        return [(name, "moving", opts) for name in
                ("B", "relative", "possible", "still", "both", "careful", "care20", "care20Frozen",
                 "focus", "focus20", "focus20Frozen", "focus00", "focus00Frozen")]
    raise ValueError(suite)


def measure(suite, seed):
    RESULTS.mkdir(exist_ok=True)
    rows, arrays = [], {}
    for i, (name, mode, opts) in enumerate(cases(suite)):
        start = perf_counter()
        data, _ = run(name, mode, seed=seed, **opts)
        row = dict(seed=seed, case=i, name=name, mode=mode, options=json.dumps(opts, sort_keys=True),
                   **summary(data))
        rows.append(row)
        arrays.update({f"{i}_{k}": v for k,v in data.items()})
        print(name, mode, opts, row["ate"], row["again"], row["alive"], row["pref59"],
              round(perf_counter()-start,2), flush=True)
    with (RESULTS/f"{suite}-{seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS/f"{suite}-{seed}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite")
    args = parser.parse_args()
    for seed in ((412181, 412182) if args.suite == "lean" else SEEDS):
        measure(args.suite, seed)
