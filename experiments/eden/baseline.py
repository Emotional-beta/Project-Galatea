"""Reusable 001-A starting conditions, independent of previous life histories."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from env import Config
from neural import Neural


ROOT = Path(__file__).resolve().parent
BASE = json.loads((ROOT / "baseline-001a-b-v1.json").read_text(encoding="utf-8"))


def body_config(**changes):
    return Config(**(BASE["world"] | changes))


def newborn(n, rng, **changes):
    params = dict(BASE["policy"])
    if params.pop("type") != "Neural":
        raise ValueError("Unexpected policy for 001-A")
    return Neural(n, rng, **(params | changes))


def verify():
    from env import Eden
    from run import sample
    cfg = BASE["sampling"]
    with ZipFile(ROOT / "results/lives.zip") as archive:
        for i, cohort in enumerate(("raw", "replica")):
            streams = np.random.SeedSequence(cfg["seeds"][i]).spawn(4)
            worlds, weights, draws, timing = map(np.random.default_rng, streams)
            n = cfg["n"]
            env = Eden(body_config(), worlds.integers(2, size=n), timing)
            agent = newborn(n, weights)
            death = np.zeros(n, int)
            for t in range(1, cfg["horizon"] + 1):
                action = sample(agent.probs(env.obs()), draws.random(n))
                reward = env.step(action)
                agent.update(action, reward, env.obs(), env.alive)
                death[(~env.alive) & (death == 0)] = t
            with archive.open(cohort + "/" + BASE["reference"] + ".npz") as f, np.load(f) as d:
                np.testing.assert_array_equal(env.food, d["food"])
                np.testing.assert_array_equal(death, d["death"])
            assert env.alive.sum() == cfg["survivors"][i]
            print(cohort, env.alive.sum(), "/", n)


if __name__ == "__main__":
    verify()
