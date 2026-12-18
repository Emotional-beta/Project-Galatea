"""Change only cue reliability halfway through the paid sensing task."""
from copy import deepcopy

import numpy as np

from scent import START, END, Case, Choice, Draws, HERE, grow, ratio, sample, save_rows

SEEDS = (681621, 681622, 681623, 681624)
OUT = HERE / "switch_results"
MID = (START + END) // 2
WINDOW = (END - START) // 4


class Life:
    """Keep the pending mouthful and its original observation over a fork."""

    def __init__(self, start, net, death):
        self.env = deepcopy(start)
        self.death = death.copy()
        self.choice = Choice(net, Case("early"))
        n = len(death)
        self.ready = np.full(n, START + 1 + start.cfg.delay)
        self.before = np.zeros(n)
        self.paid = np.zeros(n, bool)
        self.seen = np.full(n, 2)
        self.action = np.zeros(n, int)
        self.trial = np.zeros(n, int)
        self.data = {k: np.zeros((n, 4), np.int16) for k in ("offers", "sniffs", "eaten", "good")}
        self.data.update(death=self.death, p=np.zeros((n, 4)), energy=np.zeros((n, 4)))

    def advance(self, net, draws, cues, stop):
        env, choice = self.env, self.choice
        while env.t < stop:
            t = env.t
            w = (t - START) // WINDOW
            obs = env.obs()
            motor = sample(net.probe(obs), draws.walk[t - START])
            contact = obs[:, 4] == 1
            holding = env.hand >= 0
            motor[contact] = 4
            motor[holding] = 2
            rows = np.flatnonzero(env.alive & contact & ~holding & (self.ready <= t) & (env.energy <= 75))
            if rows.size:
                index = self.trial[rows], rows
                env.food[rows] = draws.food[index]
                self.before[rows] = env.energy[rows]
                self.paid[rows] = draws.sniff[index] < choice.p_sniff()[rows]
                self.seen[rows] = np.where(self.paid[rows], cues[index], 2)
                self.action[rows] = choice.pick(rows, self.seen[rows], draws.pick[index])
                motor[rows] = self.action[rows]
                self.ready[rows] = t + 2 + env.cfg.delay
                self.trial[rows] += 1
                self.data["offers"][rows, w] += 1
                self.data["sniffs"][rows, w] += self.paid[rows]
            env.step(motor)
            env.energy[rows] = np.maximum(0, env.energy[rows] - self.paid[rows])
            env.alive[rows] &= env.energy[rows] > 0
            self.death[(self.death == 0) & ~env.alive] = env.t
            if t > START:
                self.data["eaten"][:, w] += env.swallowed
                self.data["good"][:, w] += env.good
            done = np.flatnonzero(env.alive & (self.ready == env.t) & (self.trial > 0))
            if done.size:
                reward = (abs(self.before[done] - 80) - abs(env.energy[done] - 80)) / 10
                choice.update(done, self.paid[done], self.seen[done], self.action[done], reward)
            if (env.t - START) % WINDOW == 0:
                self.data["p"][:, w] = choice.p_sniff()
                self.data["energy"][:, w] = env.energy


def simulate(seed, n):
    start, net, death, stream = grow(seed, n)
    draws = Draws(stream, n)
    data = dict(entered=start.alive, key=draws.key, energy256=start.energy)
    signals = {"U": draws.odor, "N": draws.noise}
    for first, cues in signals.items():
        life = Life(start, net, death)
        life.advance(net, draws, cues, MID)
        data[first + "_alive384"] = life.env.alive.copy()
        for second, future in signals.items():
            child = deepcopy(life)
            child.advance(net, draws, future, END)
            data.update({first + second + "_" + k: v for k, v in child.data.items()})
    return data


def describe(d, arm, mask):
    paid = d[arm + "_sniffs"][mask]
    offers = d[arm + "_offers"][mask]
    ps = d[arm + "_p"][mask]
    died = d[arm + "_death"][mask] > 0
    both = (offers[:, 1] > 0) & (offers[:, 3] > 0)
    row = dict(arm=arm, births=len(mask), entered=d["entered"].sum(), n=mask.sum(),
               never_paid_before=(paid[:, :2].sum(1) == 0).sum(),
               never_paid_after=(paid[:, 2:].sum(1) == 0).sum(),
               no_offer_after=(offers[:, 2:].sum(1) == 0).sum(),
               p_up=(ps[:, 3] > ps[:, 1]).sum(), p_down=(ps[:, 3] < ps[:, 1]).sum(),
               both_windows=both.sum(),
               person_pre=(paid[both, 1] / offers[both, 1]).mean() if both.any() else np.nan,
               person_post=(paid[both, 3] / offers[both, 3]).mean() if both.any() else np.nan,
               survivors=(~died).sum(), survivors_all=(d[arm + "_death"] == 0).sum(),
               died_last=ps[died, -1].mean() if died.any() else np.nan,
               alive_last=ps[~died, -1].mean() if not died.all() else np.nan)
    for i in range(4):
        end = START + (i + 1) * WINDOW
        row[f"p{end}"] = ps[:, i].mean()
        row[f"sniffs{end}"] = paid[:, i].sum()
        row[f"offers{end}"] = offers[:, i].sum()
        row[f"rate{end}"] = ratio(paid[:, i].sum(), offers[:, i].sum())
    return row


def stats(d, seed):
    rows, effects = [], []
    common = d["U_alive384"] & d["N_alive384"]
    for prefix, changed, stable in (("U", "UN", "UU"), ("N", "NU", "NN")):
        for group, mask in (("history", d[prefix + "_alive384"]), ("common", common)):
            for arm in (stable, changed):
                rows.append(dict(seed=seed, group=group, **describe(d, arm, mask)))
            for key in ("p", "survival"):
                def read(arm):
                    if key == "p":
                        return d[arm + "_p"][mask, -1]
                    return (d[arm + "_death"][mask] == 0).astype(float)
                delta = read(changed) - read(stable)
                mean = delta.mean()
                half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
                effects.append(dict(seed=seed, group=group, contrast=f"{changed}-{stable}",
                                    measure=key, n=len(delta), diff=mean, low=mean-half, high=mean+half))
    return rows, effects


def summarize():
    batches = {}
    for seed in SEEDS:
        with np.load(OUT / f"switch-{seed}.npz") as data:
            batches[seed] = dict(data)
    batches["pooled"] = {k: np.concatenate([b[k] for b in batches.values()]) for k in batches[SEEDS[0]]}
    rows, effects = [], []
    for seed, data in batches.items():
        values, differences = stats(data, seed)
        rows.extend(values)
        effects.extend(differences)
    save_rows(OUT / "summary.csv", rows)
    save_rows(OUT / "paired.csv", effects)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for seed in SEEDS:
        d = simulate(seed, 1024)
        np.savez_compressed(OUT / f"switch-{seed}.npz", **d)
        print(seed, d["entered"].sum(), d["U_alive384"].sum(), d["N_alive384"].sum(), flush=True)
    summarize()
