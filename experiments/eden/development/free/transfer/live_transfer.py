"""Learn beside half, then drive the same body using Live's own choice rule."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from free_life import PLANS, SEEDS, START, ADULT, MODES, develop, follow
from motion import Live, Forecast, Islands, MONITOR, PRESETS, Reader

NEW = range(12501,12509)
ARMS = ("cluster","scatter")


class Participant(Live):
    controls = False

    def probs(self, obs):
        if not self.controls:
            return Forecast.probs(self, obs)
        return super().probs(obs)


class Counter(Reader):
    def __init__(self, seed, n):
        super().__init__(seed,n)
        self.events = np.zeros(n,int)
        self.rises = np.zeros(n,int)

    def see(self,item,outcome,live,learn=True):
        self.events += live
        self.rises += live & outcome
        return super().see(item,outcome,live,learn)


def grow(seed,n=1024):
    b = Islands(seed,n=n,agent_type=partial(Participant,model=PRESETS["half"]))
    b.agent.arm(MONITOR)
    b.grow(START)
    b.agent.memory = Counter(seed,n)
    d = dict(food=b.original, entered=b.env.alive, initial_energy=b.env.energy)
    bodies = {}
    for arm in ARMS:
        x = bodies[arm] = deepcopy(b)
        for k,v in develop(x,PLANS[arm]).items():
            d[arm+"_"+k] = v
        d[arm+"_early_death"] = x.death.copy()
        for k in ("events","rises"):
            d[arm+"_"+k] = getattr(x.agent.memory,k).copy()
    if seed in SEEDS and n==1024:
        with np.load(HERE.parent / f"free-{seed}.npz") as old:
            for k,v in d.items():
                if k.endswith("_early_death"):
                    death = old[k.replace("_early_death","_stable_death")]
                    np.testing.assert_array_equal(v,np.where(death<=ADULT,death,0))
                elif not k.endswith(("_events","_rises")):
                    np.testing.assert_array_equal(v,old[k])
    return bodies,d


def equip(body, donor):
    x = deepcopy(body)
    shared = body.env.alive & donor.env.alive
    for k in ("w","u","b"):
        getattr(x.agent.memory,k)[shared] = getattr(donor.agent.memory,k)[shared]
    x.agent.controls = True
    x.agent.touched = None
    return x


def observe(x,mode):
    # Record earlier alternative pickups without sending them to the learner.
    advance = x.step
    old_eaten = np.zeros(x.n,bool)
    early = np.zeros(x.n,int)
    before = np.zeros(x.n,int)
    def step(*args):
        result = advance(*args)
        e = x.env
        early[:] += ~old_eaten & e.picked & (e.hand != x.original)
        before[:] += ~old_eaten & e.swallowed & (result[1] != x.original)
        old_eaten[:] |= e.swallowed & (result[1] == x.original)
        return result
    x.step = step
    d = follow(x,mode)
    d.update(early_alt=early,before_alt_eaten=before)
    return d


def run(seed):
    bodies,d = grow(seed)
    both = d["both"] = d["cluster_adult"] & d["scatter_adult"]
    print(seed,"paired",both.sum(),flush=True)
    for arm in ARMS:
        for source in ARMS:
            prefix = arm+"_"+source+"_"
            for mode in MODES:
                x = equip(bodies[arm],bodies[source])
                vals = observe(x,mode)
                for k,v in vals.items():
                    # Outside the paired cohort only original assignments are reported.
                    d[prefix+mode+"_"+k] = v if arm==source else v[both]
            for k in ("probe","probe_energy","early_alt","before_alt_eaten"):
                for mode in ("once","reverse"):
                    np.testing.assert_array_equal(d[prefix+"stable_"+k],d[prefix+mode+"_"+k])
            for k in ("next","next_alt"):
                np.testing.assert_array_equal(d[prefix+"once_"+k],d[prefix+"reverse_"+k])
    np.savez_compressed(HERE/f"transfer-{seed}.npz",**d)
    print(seed,"saved",flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(run,(*SEEDS,*NEW)))
