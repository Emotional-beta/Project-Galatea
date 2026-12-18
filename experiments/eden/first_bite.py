"""Read the matched first-swallow response without adding experiences to a life."""
from pathlib import Path
import numpy as np

from env import Config, Eden
from run import Trial, make_agent, sample, save_csv, simulate


OUT = Path("results")


def snapshot(agent, item):
    """Probabilities of picking that object and swallowing it in separate observations."""
    x = np.zeros((len(item), 9), np.float32)
    rows = np.arange(len(item))
    x[:, 0] = -0.5
    x[:, [1, 8]] = 1
    pick = agent.probe(x)[rows, item]
    x[:, 1] = 0
    x[rows, 2+item] = 1
    return np.column_stack((pick, agent.probe(x)[:, 2]))


def prefixes(trial):
    """Replay to step 119, before the first possible death, using saved world indices."""
    with np.load(OUT / "raw" / (trial.key + ".npz")) as data:
        n, seed = len(data["food"]), int(data["seed"])
        food, first, gain = data["food"], data["first_swallow"], data["first_gain"]
    _, weights, draws, _ = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    env = Eden(Config(delay=trial.delay, grace=trial.grace), food)
    agent = make_agent(trial.model, n, weights)
    item = np.zeros(n, int)
    result = np.full((n, 2), np.nan)
    for t in range(1, 120):
        a = sample(agent.probs(env.obs()), draws.random(n))
        mask = first == t
        assert np.all(a[mask] == 2) and np.all(env.hand[mask] >= 0)
        item[mask] = env.hand[mask]
        r = env.step(a)
        agent.update(a, r, env.obs(), env.alive)
        ready = (first > 0) & (first + trial.delay == t)
        if ready.any():
            np.testing.assert_array_equal(env.delivered[ready], (item == food)[ready])
            np.testing.assert_array_equal(env.delivered[ready], (gain == t)[ready])
            result[ready] = snapshot(agent, item)[ready]
    return first, item, item == food, result


def matched(model):
    f0, i0, fed, p = prefixes(Trial(model, 3, 120))
    f1, i1, rev, q = prefixes(Trial(model, 3, 120, mirror=True))
    np.testing.assert_array_equal(f0, f1)
    np.testing.assert_array_equal(i0, i1)
    assert np.all(rev != fed)
    ok = (f0 > 0) & (f0 + 3 <= 119)
    # Within each pair, which assignment makes their identical first bite nourishing?
    positive = np.where(fed[:, None], p, q)[ok]
    neutral = np.where(fed[:, None], q, p)[ok]
    rows = []
    for j, metric in enumerate(("pick_again", "swallow_if_held")):
        diff = positive[:, j] - neutral[:, j]
        rows.append(dict(model=model, metric=metric, n_pairs=len(ok), observed=int(ok.sum()),
                         nourished=positive[:, j].mean(), inert=neutral[:, j].mean(),
                         mean_difference=diff.mean(), increased=int((diff > 0).sum()),
                         decreased=int((diff < 0).sum())))
    return rows


def readout(model):
    """Paired preference before any possible death. Opposite mappings cancel side bias."""
    rows = []
    with np.load(OUT / "raw" / (Trial(model, 3, 120).key + ".npz")) as normal, \
            np.load(OUT / "raw" / (Trial(model, 3, 120, mirror=True).key + ".npz")) as opposite:
        for k in ("pref_0", "pref_59", "gulp_59", "pref_119", "gulp_119"):
            a, b = normal[k], opposite[k]
            assert np.isfinite(a+b).all()
            if k == "pref_0":
                np.testing.assert_array_equal(a, -b)
            rows.append(dict(model=model, metric=k, n_pairs=len(a),
                             mean_preference=((a+b)/2).mean(),
                             both_correct=int(((a > 0) & (b > 0)).sum()),
                             both_incorrect=int(((a < 0) & (b < 0)).sum())))
    return rows


if __name__ == "__main__":
    models = ("B", "frozen", "no_trace", "table")
    rows = [r for m in models for r in matched(m)]
    save_csv(OUT / "first_bite.csv", rows)
    save_csv(OUT / "preferences.csv", [r for m in models for r in readout(m)])
    # A fixed, unselected world index for the reader. Verify all fields on replay.
    for mirror in (False, True):
        trial = Trial("B", 3, 120, mirror=mirror)
        with np.load(OUT / "raw" / (trial.key + ".npz")) as data:
            again, _, log = simulate(trial, len(data["food"]), int(data["seed"]), example=0)
            for k, v in again.items():
                np.testing.assert_array_equal(v, data[k])
        save_csv(OUT / ("world0_mirror.csv" if mirror else "world0.csv"), log)
