"""A small predictive memory attached to the original fourth group.

One-step knowledge gradient for uncertain object effects. The original policy
controls locomotion, swallowing, waiting, and the joint probability of reaching
for an object. Neither the change point nor the useful motor action is supplied.
"""
from dataclasses import dataclass
from functools import partial
import numpy as np

from adaptive import Adaptive, Intervention


@dataclass(frozen=True)
class Prediction:
    history: str = "discount"    # all, discount, surprise
    retain: float = .5
    horizon: int = 1
    mix: float = .9
    prior: float = 1.0
    # Apply guidance only for a material difference in predicted value.
    margin: float = .02


def keep(prob, outcome, model):
    if model.history == "all":
        return np.ones_like(prob)
    if model.history == "surprise":
        # Unexpected outcomes make the evidence before this observation less informative.
        return 1 - (1-model.retain)*np.abs(prob-outcome)
    if model.history != "discount":
        raise ValueError(model.history)
    return np.full_like(prob,model.retain)


def evaluate(positive, seen, model):
    """Compare expected rises now plus repeated use of the next best option.

    Each hypothetical observation is credited to the sampled option. Both
    evidence counts are discounted, exactly as in the live estimator. The
    imagined branch ends after a single update, with no sample or learning.
    """
    a = model.prior
    prob = (a+positive) / (2*a+seen)
    if model.horizon == 1:
        return prob,prob.copy()
    values = prob.copy()
    for result,weight in [(0.,1-prob),(1.,prob)]:
        retain = keep(prob, result,model)
        own = (a + positive*retain + result)/(2*a + seen*retain + 1)
        other = (a + positive[:,::-1]*retain)/(2*a+seen[:,::-1]*retain)
        values += (model.horizon-1)*weight*np.maximum(own,other)
    return prob,values


def guide(pick_probs, values, model):
    mass = pick_probs.sum(1)
    best = (values[:,0] > values[:,1]).astype(float)
    b0 = (1-model.mix)*pick_probs[:,0] + model.mix*mass*best
    active = np.abs(values[:,0]-values[:,1]) > model.margin
    b0 = np.where(active, b0, pick_probs[:,0])
    return np.column_stack((b0, mass-b0))


class Forecast(Adaptive):
    def __init__(self, n, rng, *, model):
        super().__init__(n,rng)
        self.model = model
        self.positive = np.zeros((n,9,2))
        self.seen = np.zeros_like(self.positive)
        self.ids = np.full(n,-1,np.int32)
        self.diagnostics = {k:np.zeros(n,np.int32) for k in
                            ("comparable","info_chosen","changed_by_future","advised",
                             "changed_by_prediction","recall_action","hunger_picks")}
        self.touched = None
        self.initial_value = np.zeros((n,2))
        self.forecast_value = np.zeros_like(self.initial_value)

    def _watch(self, s, a):
        super()._watch(s,a)
        # Learn a model for every action that was tried while an object was held.
        # Use measured energy rises attributed by the same seven-decision memory.
        hand = s%3
        r = self.rows[(hand!=0)&self.live]
        h = hand[r]-1
        act = a[r]
        y = self.link[(self.t-6)%7,r].astype(float)
        prior = self.model.prior
        probability = (prior+self.positive[r,act,h])/(2*prior+self.seen[r,act,h])
        decay = keep(probability,y,self.model)
        self.seen[r,act] *= decay[:,None]
        self.positive[r,act] *= decay[:,None]
        self.seen[r,act,h] += 1
        self.positive[r,act,h] += y

    def probs(self, obs):
        p = super().probs(obs)
        self.touched = None
        if not self.enabled:
            return p
        # Determine the motor action most often followed by rising energy from this life.
        successes = self.wins[:,1:,:].sum(1)
        action = successes.argmax(1)
        confident = successes[self.rows,action]>=3
        self.ids[confident] = action[confident]
        self.diagnostics["recall_action"][:] = self.ids
        r = self.rows[self.live & confident & (p[:,:2].sum(1)>0) & (obs[:,0]<0)]
        if not len(r):
            return p
        k = action[r]
        prob, scores = self._foresee(r,k)
        original = p[r,:2].copy()
        now = guide(original,prob,self.model)
        imagined = guide(original,scores,self.model)
        self.touched = (r,original,now,imagined,prob,scores)
        self.initial_value[r], self.forecast_value[r] = prob, scores
        p[r,:2] = imagined
        return p

    def _foresee(self, r, k):
        return evaluate(self.positive[r,k],self.seen[r,k],self.model)

    def audit_draw(self, actions, u):
        if self.touched is None:
            return
        r, original, now, imagined, prob, scores = self.touched
        picked = actions[r]<2
        costly = ((prob[:,0]-prob[:,1])*(scores[:,0]-scores[:,1])<0)
        costly &= (np.abs(prob[:,0]-prob[:,1])>self.model.margin)
        costly &= (np.abs(scores[:,0]-scores[:,1])>self.model.margin)
        changed = picked & ((u[r] < now[:,0]) != (u[r] < imagined[:,0]))
        d = self.diagnostics
        d["comparable"][r] += picked
        d["hunger_picks"][r] += picked & self.testing[r]
        d["advised"][r] += picked & costly
        d["info_chosen"][r] += picked & costly & (actions[r]==prob.argmin(1))
        d["changed_by_future"][r] += changed & costly
        d["changed_by_prediction"][r] += picked & ((u[r]<original[:,0])!=(u[r]<imagined[:,0]))


def make_forecast(model):
    return partial(Forecast,model=model)

