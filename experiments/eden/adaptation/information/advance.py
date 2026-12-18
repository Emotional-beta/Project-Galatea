"""Two views after swallowing: early knowledge cannot change any action before digestion."""
from copy import deepcopy

import numpy as np

from scent import START, END, Case, Choice, Draws, HERE, grow, ratio, sample, save_rows

SEEDS = (681631, 681632, 681633, 681634)
OUT = HERE / "advance_results"
MID = 384
# The surcharge always follows the original physical side, even when it shows noise.
ARMS = {"equal": (END, 0), "swap": (MID, 0), "pay_signal": (END, 0.5), "pay_noise": (START, 0.5)}


def branch(start, net, death, draws, switch, fee):
    env = deepcopy(start)
    death = death.copy()
    n = len(death)
    policy = Choice(net, Case("view"))
    # A separate readout predicts the same delayed body return after a cue.
    # It never feeds back into the action values.
    predictor = np.zeros((n, 2, 2))
    ready = np.full(n, START + 1 + env.cfg.delay)
    before = np.zeros(n)
    action = np.zeros(n, int)
    side = np.zeros(n, int)
    reliable = np.zeros(n, bool)
    cue = np.zeros(n, int)
    trial = np.zeros(n, int)
    d = {k: np.zeros((n, 4), np.int16) for k in ("views", "right", "signal", "paid")}
    d["p_right"] = np.zeros((n, 4))
    d["completed"] = np.zeros((n, 2), int)
    d["correct"] = np.zeros((n, 2))
    for t in range(START, END):
        w = (t - START) // 64
        obs = env.obs()
        motor = sample(net.probe(obs), draws.walk[t - START])
        contact = obs[:, 4] == 1
        holding = env.hand >= 0
        # Before the first trial let the old stomach clear. After each new
        # swallow even locomotion is locked until the outcome is revealed.
        motor[contact | (t < ready)] = 4
        motor[holding] = 2
        pick = np.flatnonzero(env.alive & contact & ~holding & (t >= ready) & (env.energy <= 75))
        if pick.size:
            env.food[pick] = draws.food[trial[pick], pick]
            before[pick] = env.energy[pick]
            action[pick] = policy.pick(pick, 2, draws.pick[trial[pick], pick])
            motor[pick] = action[pick]

        env.step(motor)
        rows = np.flatnonzero(env.swallowed & env.alive & (t > START))
        if rows.size:
            idx = trial[rows], rows
            side[rows] = draws.sniff[idx] < policy.p_sniff()[rows]
            original = side[rows] == draws.key[rows]
            reliable[rows] = original ^ (t >= switch)
            cue[rows] = np.where(reliable[rows], env.good[rows], draws.noise[idx])
            env.energy[rows] = np.maximum(0, env.energy[rows] - fee * original)
            env.alive[rows] &= env.energy[rows] > 0
            ready[rows] = env.t + env.cfg.delay
            trial[rows] += 1
            d["views"][rows, w] += 1
            d["right"][rows, w] += side[rows]
            d["signal"][rows, w] += reliable[rows]
            d["paid"][rows, w] += original & (fee > 0)
        death[(death == 0) & ~env.alive] = env.t
        done = np.flatnonzero(env.alive & (ready == env.t) & (trial > 0))
        if done.size:
            reward = (abs(before[done] - 80) - abs(env.energy[done] - 80)) / 10
            # Both choices use the same return. Colour was chosen without a cue.
            policy.update(done, side[done], 2, action[done], reward)
            key = done, side[done], cue[done]
            previous = predictor[key]
            slot = done, reliable[done].astype(int)
            d["completed"][slot] += 1
            d["correct"][slot] += 0.5 + 0.5 * np.sign(previous * reward)
            predictor[key] += 0.25 * (reward - previous)
        if (env.t - START) % 64 == 0:
            d["p_right"][:, w] = policy.p_sniff()
    return dict(**d, energy=env.energy, death=death)


def simulate(seed, n):
    env, net, death, stream = grow(seed, n)
    draws = Draws(stream, n)
    out = dict(entered=env.alive, side=draws.key)
    for arm, args in ARMS.items():
        d = branch(env, net, death, draws, *args)
        out.update({arm + "_" + k: v for k, v in d.items()})
    return out


def summarize(data, seed):
    mask = data["entered"]
    rows = []
    for arm, (switch, fee) in ARMS.items():
        prefix = arm + "_"
        d = {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}
        signal_side = data["side"] ^ int(switch < END)
        p_last = np.where(signal_side, d["p_right"][:, -1], 1 - d["p_right"][:, -1])
        p = p_last[mask]
        half = 1.96 * p.std(ddof=1) / np.sqrt(len(p))
        row = dict(seed=seed, arm=arm, births=len(mask), entered=mask.sum(),
                   ever=(d["views"].sum(1) > 0).sum(), alive=(d["death"] == 0).sum(),
                   p_last=p.mean(), low=p.mean()-half, high=p.mean()+half,
                   p_alive=p_last[d["death"] == 0].mean())
        for w in range(4):
            row[f"rate{START + 64*(w+1)}"] = ratio(d["signal"][:, w].sum(), d["views"][:, w].sum())
        for j, label in enumerate(("noise", "signal")):
            row[label + "_n"] = d["completed"][:, j].sum()
            row[label + "_accuracy"] = ratio(d["correct"][:, j].sum(), row[label + "_n"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    batches, rows = [], []
    for seed in SEEDS:
        data = simulate(seed, 1024)
        np.savez_compressed(OUT / f"advance-{seed}.npz", **data)
        batches.append(data)
        rows.extend(summarize(data, seed))
        print(seed, data["entered"].sum(), flush=True)
    rows.extend(summarize({k: np.concatenate([d[k] for d in batches]) for k in data}, "pooled"))
    save_rows(OUT / "summary.csv", rows)
