"""One limited branch of lookahead with or without observing its outcome.
Interpolates several estimates of different ages by within-life predictive fit.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
import json
from time import perf_counter

import numpy as np
from forecast import Forecast, Prediction, guide
from adaptive import Adaptive
from islands import Islands, RESULTS, summarize
from predict import MONITOR
from study import schedule, STRATEGIES


@dataclass(frozen=True)
class Model(Prediction):
    retain: float = .8  # used by the one-rate reference implementation for cross-checks
    rates: tuple = (.25,.5,.8,.95,1.)
    adaptive_weights: bool = True
    use_outcome: bool = True
    share: float = .05


def combine(prior, likelihood, model):
    if not model.adaptive_weights:
        return prior
    posterior = prior*likelihood
    posterior /= posterior.sum(-1,keepdims=True)
    return (1-model.share)*posterior + model.share/prior.shape[-1]


def scores(hits, count, weights, model):
    """Predict both choices from current sensory history. Shapes N x 2 x K.

    The blind comparison uses the very same future estimates but commits to a
    future repeated choice before seeing the sampled outcome (max of expectation).
    The looking policy can revise that choice (expectation of max).
    """
    a = model.prior
    retain = np.asarray(model.rates)
    means = (a+hits)/(2*a+count)
    probs = (means*weights[:,None,:]).sum(2)
    if model.horizon==1:
        return probs,probs.copy(),probs.copy()
    var = np.zeros_like(probs)
    fixed = np.zeros((*probs.shape,2))
    for y,occurs in [(1,probs),(0,1-probs)]:
        post = combine(np.broadcast_to(weights[:,None,:],means.shape), means if y else 1-means, model)
        this = (post*(a+hits*retain+y)/(2*a+count*retain+1)).sum(2)
        other = (post*(a+hits[:,::-1,:]*retain)/(2*a+count[:,::-1,:]*retain)).sum(2)
        var += occurs*np.maximum(this,other)
        fixed[:,:,0] += occurs*this
        fixed[:,:,1] += occurs*other
    return probs,probs+(model.horizon-1)*var,probs+(model.horizon-1)*fixed.max(2)


class Multiple(Forecast):
    def __init__(self,n,rng,*,model):
        super().__init__(n,rng,model=model)
        k = len(model.rates)
        self.rates = np.asarray(model.rates)
        self.seen = np.zeros((n,9,2,k))
        self.positive = np.zeros_like(self.seen)
        self.weights = np.full((n,9,k),1./k)
        self.diagnostics.update({key:np.zeros(n,np.int32) for key in
                              ("different_if_blind","paid_for_info","first_paid","first_clue")})
        self.diagnostics.update({k:np.full(n,np.nan) for k in ("weight_before","weight_after")})
        self.last_detail = {}

    def _watch(self,s,a):
        Adaptive._watch(self,s,a)
        hand = s % 3
        r = self.rows[(hand!=0)&self.live]
        h,act = hand[r]-1, a[r]
        y = self.link[(self.t-6)%7,r].astype(float)
        prior = self.model.prior
        prob = (prior+self.positive[r,act,h])/(2*prior+self.seen[r,act,h])
        likelihood = np.where(y[:,None]==1.,prob,1-prob)
        old = self.weights[r,act]
        revised = combine(old,likelihood,self.model)
        if self.enabled:
            ix = self.just_missed[r] & (self.diagnostics["first_clue"][r]==0)
            self.diagnostics["first_clue"][r[ix]]=self.t
            self.diagnostics["weight_before"][r[ix]]=(old[ix]*self.rates).sum(1)
            self.diagnostics["weight_after"][r[ix]]=(revised[ix]*self.rates).sum(1)
        self.weights[r,act] = revised
        self.seen[r,act] *= self.rates
        self.positive[r,act] *= self.rates
        self.seen[r,act,h] += 1
        self.positive[r,act,h] += y[:,None]

    def _foresee(self,r,k):
        prob, adaptive, fixed = scores(self.positive[r,k],self.seen[r,k],self.weights[r,k],self.model)
        self.unobserved = fixed
        self.estimated = adaptive
        return prob,adaptive if self.model.use_outcome else fixed

    def audit_draw(self, actions, u):
        super().audit_draw(actions,u)
        if self.touched is None:
            return
        r,original,now,imagined,prob,planned = self.touched
        blind = guide(original,self.unobserved,self.model)
        changed = (actions[r]<2) & ((u[r] < blind[:,0])!=(u[r]<imagined[:,0]))
        costly = changed & (actions[r]==prob.argmin(1)) & (abs(prob[:,0]-prob[:,1])>self.model.margin)
        # Exclude small-score ties. Both rankings must favor opposite arms.
        costly &= (abs(self.unobserved[:,0]-self.unobserved[:,1])>self.model.margin)
        costly &= (abs(planned[:,0]-planned[:,1])>self.model.margin)
        d = self.diagnostics
        d["different_if_blind"][r] += changed
        d["paid_for_info"][r] += costly
        first = costly & (d["first_paid"][r]==0)
        d["first_paid"][r[first]] = self.t+1


MODELS = {
    "original":None,
    "two":None,
    "single":Model(rates=(.80,),horizon=1),
    "blind6":Model(rates=(.80,),horizon=6,use_outcome=False),
    "look6":Model(rates=(.80,),horizon=6),
    "fixed":Model(horizon=6,adaptive_weights=False),
    "pool1":Model(horizon=1),
    "pool_blind":Model(horizon=6,use_outcome=False),
    "pool6":Model(horizon=6),
    "half6":Model(rates=(.50,),retain=.50,horizon=6),
    "fast":Model(rates=(.25,),retain=.25,horizon=1),
}
FRESH = (813301,813302,813303,813304)


def engine(name):
    m = MODELS[name]
    return partial(Multiple,model=m) if m else Adaptive


def observe(seed, labels=None, modes=None, output="evidence"):
    rows,arrays = [],{}
    t0 = schedule(seed,1024)
    for label in labels or MODELS:
        model = MODELS[label]
        b = Islands(seed,agent_type=engine(label)).grow()
        monitor = MONITOR if model else STRATEGIES[label]
        for mode in modes or ("stable","reverse","once","loss","return"):
            start = datetime.now(timezone.utc).isoformat()
            t = perf_counter()
            d,_ = b.branch(monitor,mode,at=t0)
            info = summarize(d)
            extra = {k:int((d[k]>0).sum()) if k in d else 0 for k in
                     ("advised","changed_by_future","different_if_blind","paid_for_info")}
            i = len(rows)
            print(seed,label,mode,info["alive"],info["selective"],extra["paid_for_info"],flush=True)
            rows.append(dict(case=i,seed=seed,label=label,mode=mode,**info,**extra,
                             spec=json.dumps(asdict(model or monitor),sort_keys=True),
                             start_utc=start,elapsed=round(perf_counter()-t,3)))
            arrays.update({f"{i}_{k}":v for k,v in d.items()})
    np.savez_compressed(RESULTS/f"{output}-{seed}.npz",**arrays)
    with (RESULTS/f"{output}-{seed}.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seeds",type=int,nargs="*")
    for seed in parser.parse_args().seeds or FRESH:
        observe(seed)
