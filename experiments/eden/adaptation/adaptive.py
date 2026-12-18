"""001-C. All behavioral decisions use the old actor's observations and its own replay buffer."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "movement"
sys.path.insert(0, str(PREV))
from memory_net import EventNet, MemoryNet


@dataclass(frozen=True)
class Intervention:
    threshold: int = 2
    search: str = "off"       # off, random, coin, scarce, switch, observed
    teaching: float = 0.0     # reuse a once-effective motor policy on the other object
    duration: int = 42        # max awake steps per exploration bout
    mix: float = 0.92
    fade: str = "off"         # off, global or color
    fade_amount: float = 0.8
    rest: int = 0             # forced idle seconds
    low_cost: int = 0         # seconds at fraction of ordinary cost
    cost: float = 0.25
    offline: int = 0          # extra backups per tick, for 6 ticks
    soften: float = 1.0       # scale negative learning feedback in an exploration bout
    reset_known: bool = False
    cancel_on_gain: bool = False
    repeat: bool = True


class Adaptive(EventNet):
    """Track which sensed contexts have reliably preceded a rise in energy.

    The additional memory has no access to the environment, its clock, food,
    actual digestion or a change signal. A rise is paired with a past action by
    001-B's history rule. Outcome counters are advanced once per mature event.
    """
    def __init__(self, n, rng):
        super().__init__("both", n, rng, rule="history", replay=6)
        self.spec = Intervention()
        self.enabled = False
        self.t = 0
        self.link = np.zeros((7, n), bool)
        self.trials = np.zeros((n, 3, 9), np.int32)
        self.wins = np.zeros_like(self.trials)
        self.misses = np.zeros_like(self.trials)
        self.established = np.zeros_like(self.trials, bool)
        self.average = np.zeros_like(self.trials, np.float32)
        self.taken = np.zeros((n, 2), np.int32)
        self.object_seen = np.zeros((n, 2), np.int32)
        self.belief = np.zeros((n, 2), np.float32)
        self.trigger = np.zeros(n, bool)
        self.source = np.zeros(n, np.int32)
        self.rare = np.zeros(n, np.int32)
        self.evidence_action = np.full(n, -1, np.int32)
        self.evidence_count = np.zeros(n, np.int32)
        self.learned = np.zeros(n, bool)
        self.resting = np.zeros(n, bool)
        self.testing = np.zeros(n, bool)
        self.probes = np.zeros(n, np.int32)
        self.bouts = np.zeros(n, np.int32)
        self.remaining = np.zeros(n, np.int32)
        self.sleep_left = self.remaining.copy()
        self.cheap_left = self.remaining.copy()
        self.recall_left = self.remaining.copy()
        self.rehearsed = self.remaining.copy()
        self.boosted = np.zeros(n, bool)
        self.proposal = np.zeros((n, 2))
        self.first_online = False
        self.history_bank = None
        self.just_missed = np.zeros(n, bool)

    def arm(self, spec):
        self.spec = spec
        self.enabled = True

    def _assign(self, rows, current):
        lag = super()._assign(rows, current)
        self.link[(self.t - lag) % 7, rows] = True
        return lag

    def _watch(self, s, a):
        # Pool bearings and satiety but preserve hand context and relative action.
        h = s % 3
        idx = (self.rows, h, a)
        live = self.live
        good = self.link[(self.t-6) % 7] & live
        miss = live & ~good
        self.trials[idx] += live
        self.wins[idx] += good
        score = self.average[idx]
        self.average[idx] = np.where(live, 0.75*score + 0.25*good, score)
        confident = (self.wins[idx] >= 3) & (self.average[idx] >= 0.55)
        self.established[idx] |= confident & good
        self.misses[idx] = np.where(good, 0, self.misses[idx] + miss)
        self.just_missed = miss & (h > 0) & self.established[idx]
        self.trigger[:] = False
        if not self.enabled:
            return
        phase = (self.remaining > 0) | (self.sleep_left > 0)
        hit = good & (h > 0)
        self.learned |= hit & phase
        if self.spec.cancel_on_gain:
            self.remaining[hit & (h == self.source+1)] = 0
        # Later positive or negative evidence updates a separate, short-lived estimate.
        use = (h > 0) & (a == self.evidence_action) & live
        sel = (self.rows[use], h[use]-1)
        self.belief[sel] = 0.45*self.belief[sel] + 0.55*good[use]
        self.object_seen[sel] += 1
        candidate = self.just_missed & (self.misses[idx] >= self.spec.threshold)
        candidate &= ~phase & ((self.bouts == 0) | self.spec.repeat)
        if not candidate.any():
            return
        self.trigger = candidate
        r = self.rows[candidate]
        self.bouts[r] += 1
        self.source[r] = h[r]-1
        self.evidence_action[r] = a[r]
        self.evidence_count[r] = self.misses[idx][r]
        visits = self.taken[r]
        self.rare[r] = np.where(visits[:,0] == visits[:,1], -1, visits.argmin(1))
        self.established[r, h[r], a[r]] = False
        self.learned[r] = False
        self.object_seen[r] = 0
        self.belief[r] = 0
        self.remaining[r] = self.spec.duration
        self.sleep_left[r] = self.spec.rest
        self.cheap_left[r] = self.spec.low_cost

    def _backup(self, s, a, next_s, rewards, alive):
        if self.first_online:
            self.first_online = False
            self._watch(s, a)
        super()._backup(s, a, next_s, rewards, alive)

    def _fade(self, r):
        if not len(r):
            return
        how = self.spec.fade
        strength = self.spec.fade_amount
        if how == "global":
            self.u[r] *= 1-strength
        elif how == "color":
            # Preserve the common component, shrink only red/purple distinctions.
            u = self.u[r, :2]
            self.u[r,:2] += strength*(u.mean(1, keepdims=True)-u)
            for lo in (1,4,7,10):
                w = self.w[r,lo:lo+2]
                self.w[r,lo:lo+2] += strength*(w.mean(1, keepdims=True)-w)
        elif how != "off":
            raise ValueError(how)

    def _memorize(self, r):
        if self.spec.offline and len(r) and len(self.recent) == 6:
            if self.history_bank is None:
                self.history_bank = tuple(np.zeros((6,len(self.rows)), x.dtype) for x in self.recent[0])
            for i, item in enumerate(reversed(self.recent)):
                for dest, val in zip(self.history_bank, item):
                    dest[i, r] = val[r]
            self.recall_left[r] = 6

    def _offline(self):
        # One recent transition per second, same operation in awake controls.
        sel = (self.recall_left > 0) & self.live
        if not sel.any():
            return
        buf = [dd[(6-self.recall_left).clip(0,5), self.rows] for dd in self.history_bank]
        # Use valid transitions on inactive rows too (masked actions have -inf value).
        original = self.live
        self.live = sel
        for _ in range(self.spec.offline):
            MemoryNet._backup(self, *buf)
        self.live = original
        self.rehearsed += sel*self.spec.offline
        self.recall_left[sel] -= 1

    def probs(self, obs):
        p = super().probs(obs)
        self.resting = (self.sleep_left > 0) & self.live
        self.testing = (self.remaining > 0) & ~self.resting & self.live
        self.boosted = (self.cheap_left > 0) & self.live
        self.proposal[:] = p[:, :2]
        if self.testing.any():
            self._explore(p, obs)
        p[self.resting] = 0
        p[self.resting,4] = 1
        return p

    def _explore(self, p, obs):
        spec = self.spec
        h = self.s % 3
        if spec.search == "random":
            # Increase random exploration across all legal actions.
            allowed = self.allowed[self.s]
            base = allowed/allowed.sum(1,keepdims=True)
            r = self.testing
            p[r] = (1-spec.mix)*p[r] + spec.mix*base[r]
        elif spec.search != "off":
            # Keep the probability of deciding to pick unchanged.
            mass = p[:, :2].sum(1)
            r = self.rows[self.testing & (mass>0)]
            if len(r):
                if spec.search == "coin":
                    choose0 = np.full(len(r), 0.5)
                elif spec.search == "switch":
                    choose0 = self.source[r].astype(float)
                elif spec.search in ("scarce", "observed"):
                    choose0 = np.where(self.rare[r] < 0, 0.5, (self.rare[r] == 0).astype(float))
                    if spec.search == "observed":
                        # Use earned evidence, favoring under-sampled objects before a successful trial.
                        score = self.belief[r]
                        clear = score.max(1) > 0.20
                        choose0 = np.where(clear, (score[:,0] > score[:,1]).astype(float), choose0)
                else:
                    raise ValueError(spec.search)
                p[r,0] = p[r,0]*(1-spec.mix) + mass[r]*spec.mix*choose0
                p[r,1] = mass[r]-p[r,0]
        if spec.teaching:
            use = self.testing & (h != 0) & (h != self.source+1)
            if use.any():
                other = self.s - h + self.source + 1
                proxy = super()._policy(other, obs)
                p[use] = (1-spec.teaching)*p[use] + spec.teaching*proxy[use]

    def update(self, actions, rewards, next_obs, alive):
        # The controller never observes the nutritional label, event calendar or hidden stomach.
        self.t += 1
        self.link[self.t % 7] = False
        self.first_online = True
        self.trigger[:] = False
        self.just_missed[:] = False
        picked = (actions < 2) & self.live
        self.taken[self.rows[picked],actions[picked]] += 1
        self.probes += self.testing & picked
        if self.spec.soften != 1:
            rewards = np.where(self.testing & (rewards < 0), rewards*self.spec.soften, rewards)
        self.sleep_left -= self.resting
        self.cheap_left -= self.boosted
        self.remaining -= self.testing
        super().update(actions, rewards, next_obs, alive)
        if self.spec.offline:
            self._offline()
        if self.trigger.any():
            r = self.rows[self.trigger & self.live]
            if self.spec.reset_known:
                self.tried[r] = False
            if not self.spec.rest:
                self._fade(r)
            self._memorize(r)
        if self.spec.rest:
            woke = self.resting & (self.sleep_left == 0) & self.live
            self._fade(self.rows[woke])

