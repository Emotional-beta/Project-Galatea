"""Factor predictor and mapping to an action apart, then test a small contribution."""
from functools import partial
from copy import deepcopy
import sys
import numpy as np
from motion import Live, Forecast, Adaptive, Islands, PRESETS, MONITOR, Reader
from orchard import sigmoid,OUT
from free.free_life import PLANS,MODES,develop,follow
from results_table import write,interval

COHORT=tuple(range(12701,12709))
ARMS=("half","neural","mixed","soft_half","soft_net")


class Rule(Live):
    def __init__(self,n,rng,*,variant,seed):
        super().__init__(n,rng,model=PRESETS["half"])
        self.variant=variant
        if variant not in ("half","soft_half"):
            self.memory=Reader(seed,n)

    def probs(self,obs):
        if self.variant=="soft_net":
            return Live.probs(self,obs)
        if self.variant=="soft_half":
            p=Adaptive.probs(self,obs)
            mass=p[:,:2].sum(1)
            if (mass>0).any():
                best=self.wins[:,1:,:].sum(1).argmax(1)
                q,_=Forecast._foresee(self,self.rows,best)
                share=.1+.8*sigmoid(5*(q[:,1]-q[:,0]))
                p[:,1]=share*mass
                p[:,0]=mass-p[:,1]
            return p
        return Forecast.probs(self,obs)

    def _foresee(self,r,k):
        half,_=Forecast._foresee(self,r,k)
        if self.variant=="half":
            return half,half
        net=self.memory.values()[r]
        q=net if self.variant=="neural" else .75*half+.25*net
        return q,q


def initialize(seed,variant="half",n=1024,watch=()):
    """New paired-compatible lives, without importing anyone else's experience."""
    if variant not in ARMS:
        raise ValueError(variant)
    b=Islands(seed,n=n,watch=watch,agent_type=partial(Rule,variant=variant,seed=seed))
    b.agent.arm(MONITOR)
    return b


def run(seed,arms=ARMS,short=False):
    data={}
    for name in arms:
        b=initialize(seed,name)
        b.grow(256)
        data[name+"_entered"]=b.env.alive.copy()
        print(seed,name,b.env.alive.sum(),flush=True)
        if short:
            continue
        for plan,hist in PLANS.items():
            x=deepcopy(b)
            d=develop(x,hist)
            pre=name+"_"+plan+"_"
            data[pre+"adult"]=d["adult"]
            for mode in MODES:
                out=follow(deepcopy(x),mode)
                for k in ("death","alive","probe","after","after_alt"):
                    data[pre+mode+"_"+k]=out[k]
                if seed in (12501,12502) and name in ("half","soft_net"):
                    with np.load(OUT/f"lifetime-{seed}.npz") as ref:
                        v="half" if name=="half" else "birth"
                        np.testing.assert_array_equal(out["death"],ref[f"{v}_{plan}_{mode}_death"])
            print(seed,name,plan,d["adult"].sum(),out["alive"].sum(),flush=True)
    if not short:
        np.savez_compressed(OUT/f"rules-{seed}.npz",**data)


def report():
    rows=[]
    with_files=[np.load(OUT/f"rules-{seed}.npz") for seed in COHORT]
    def a(key):
        return np.concatenate([z[key] for z in with_files])
    for plan in PLANS:
        for name in ARMS:
            key=name+"_"+plan+"_"
            adult=a(key+"adult")
            entered=a(name+"_entered")
            assert np.all(~adult|entered)
            print(plan,name,entered.sum(),adult.sum(),end=" ")
            for mode in MODES:
                alive=a(key+mode+"_alive")
                assert np.all(~alive|adult)
                np.testing.assert_array_equal(alive,a(key+mode+"_death")==0)
                rows.append(dict(plan=plan,policy=name,mode=mode,n=len(alive),
                            entered=entered.sum(),adult=adult.sum(),alive=alive.sum(),
                            **interval(alive.astype(float)-a("half_"+plan+"_"+mode+"_alive"))))
                print(int(alive.sum()),end=" ")
            print()
    for z in with_files:
        z.close()
    write("rules",rows)


if __name__=="__main__":
    if sys.argv[1:]==["--report"]:
        report()
    else:
        for s in map(int,sys.argv[1:] or COHORT):
            run(s)
        if not sys.argv[1:]:
            report()

