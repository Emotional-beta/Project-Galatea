"""Bounded Bayesian run-length filter. A change restarts both color estimates.
A branch per possible recent start retained by posterior mass, per motor action.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from functools import partial
from time import perf_counter
import argparse
import csv
import json

import numpy as np

from adaptive import Adaptive
from forecast import Forecast, Prediction, make_forecast
from islands import Islands, RESULTS, summarize
from study import schedule, STRATEGIES
from predict import MONITOR, PRESETS


@dataclass(frozen=True)
class ChangeModel(Prediction):
    history: str = "segments"
    hazard: float = .05
    slots: int = 12
    use_outcome: bool = True


def prior(hits, seen, weights, model):
    # State before the next attributed outcome. A fresh segment has equal priors.
    h = np.pad(hits, ((0,0),(0,0),(1,0)))
    c = np.pad(seen, ((0,0),(0,0),(1,0)))
    w = np.pad((1-model.hazard)*weights, ((0,0),(1,0)), constant_values=model.hazard)
    p = (model.prior+h)/(2*model.prior+c)
    return h,c,w,p


def incorporate(state, arm, y, model):
    h,c,w,p = state
    rows = np.arange(len(w))
    likelihood = p[rows,arm]
    posterior = w*np.where(y[:,None]>0, likelihood, 1-likelihood)
    # Remove the least likely history. The total probability removed is logged.
    drop = posterior.argmin(1)
    lost = posterior[rows,drop]/posterior.sum(1)
    latest = posterior[:,0]/posterior.sum(1)
    cols = np.arange(model.slots)[None,:]
    keep = cols+(cols>=drop[:,None])
    w = np.take_along_axis(posterior,keep,axis=1)
    w /= w.sum(1,keepdims=True)
    new_h = np.take_along_axis(h,keep[:,None,:],axis=2)
    new_c = np.take_along_axis(c,keep[:,None,:],axis=2)
    new_h[rows,arm] += y[:,None]
    new_c[rows,arm] += 1
    return new_h,new_c,w,latest,lost


def plan(state,model):
    h,c,w,p = state
    prob = (p*w[:,None,:]).sum(2)
    if model.horizon == 1:
        return prob,prob.copy()
    # One imagined observation, then use the preferred option repeatedly.
    # Keep all histories in the two imagined branches. Only live updates prune.
    adjusted = np.zeros_like(prob)
    fixed = np.zeros((*prob.shape,2))
    for y in (0,1):
        mass = (p if y else 1-p)*w[:,None,:]
        own = (mass*(model.prior+h+y)/(2*model.prior+c+1)).sum(2)
        other = (mass*p[:,::-1]).sum(2)
        fixed[:,:,0] += own
        fixed[:,:,1] += other
        adjusted += np.maximum(own,other)
    future = adjusted if model.use_outcome else fixed.max(2)
    return prob,prob+(model.horizon-1)*((1-model.hazard)*future+.5*model.hazard)


class Segments(Forecast):
    def __init__(self,n,rng,*,model):
        super().__init__(n,rng,model=model)
        self.positive = np.zeros((n,9,2,model.slots))
        self.seen = np.zeros_like(self.positive)
        self.weights = np.zeros((n,9,model.slots))
        self.weights[:,:,0] = 1.
        self.diagnostics.update({key: np.zeros(n) for key in
                                  ("max_pruned","max_restart","restart_first","restart_second")})

    def _watch(self,s,a):
        Adaptive._watch(self,s,a)
        hand = s%3
        r = self.rows[(hand>0)&self.live]
        if not len(r):
            return
        k = a[r]
        state = prior(self.positive[r,k],self.seen[r,k],self.weights[r,k],self.model)
        y = self.link[(self.t-6)%7,r].astype(float)
        h,c,w,fresh,lost = incorporate(state,hand[r]-1,y,self.model)
        self.positive[r,k], self.seen[r,k], self.weights[r,k] = h,c,w
        d = self.diagnostics
        d["max_pruned"][r] = np.maximum(d["max_pruned"][r],lost)
        if self.enabled:
            d["max_restart"][r] = np.maximum(d["max_restart"][r],fresh)
            count = self.misses[r,hand[r],k]
            for j,key in enumerate(("restart_first","restart_second"),start=1):
                selected = self.just_missed[r] & (count==j) & (d[key][r]==0)
                d[key][r[selected]] = fresh[selected]

    def _foresee(self,r,k):
        return plan(prior(self.positive[r,k],self.seen[r,k],self.weights[r,k],self.model),self.model)


BATCHES = (913301,913302,913303,913304)
CONFIGS = {"original":None, "slow6":PRESETS["slow6"], "half":PRESETS["half"], "fast":PRESETS["fast"],
           "cp1":ChangeModel(), "cpblind":ChangeModel(horizon=6,use_outcome=False),
           "cp6":ChangeModel(horizon=6), "volatile":ChangeModel(hazard=.15,horizon=6)}
WORLDS = ("stable","reverse","once","loss","noisy","return")


def actor(model):
    if model is None:
        return Adaptive
    if isinstance(model,ChangeModel):
        return partial(Segments,model=model)
    return make_forecast(model)


def run(seed):
    at = schedule(seed,1024)
    rows, arrays, shared = [],{},{}
    for label,model in CONFIGS.items():
        key = model.hazard if isinstance(model,ChangeModel) else label
        if key not in shared:
            shared[key] = Islands(seed,agent_type=actor(model)).grow()
        base = shared[key]
        if model:
            base.agent.model = model
        monitor = MONITOR if model else STRATEGIES["original"]
        for mode in WORLDS:
            start = datetime.now(timezone.utc).isoformat()
            tic = perf_counter()
            d,_ = base.branch(monitor,mode,at=at)
            info = summarize(d)
            i = len(rows)
            rows.append(dict(seed=seed,case=i,label=label,mode=mode,**info,
                spec=json.dumps(asdict(model or monitor),sort_keys=True),start_utc=start,
                elapsed=round(perf_counter()-tic,3)))
            arrays.update({f"{i}_{k}":v for k,v in d.items()})
            print(seed,label,mode,info["alive"],info["selective"],flush=True)
    np.savez_compressed(RESULTS/f"change-{seed}.npz",**arrays)
    with (RESULTS/f"change-{seed}.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seeds",type=int,nargs="*")
    for seed in parser.parse_args().seeds or BATCHES:
        run(seed)

