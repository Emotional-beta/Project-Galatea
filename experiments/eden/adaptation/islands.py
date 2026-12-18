"""Paired, single-life 001-C rollouts. Calendar and labels live on this side only."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from adaptive import Adaptive, HERE, PREV, Intervention
from world import World

RESULTS = HERE / "results"


class Islands:
    def __init__(self, seed, n=1024, jitter=0, watch=(), agent_type=Adaptive):
        worlds, weights, draws, dynamics = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
        self.seed, self.n = seed, n
        self.env = World(worlds.integers(2,size=n), int(worlds.integers(2**32)), "moving", jitter=jitter)
        # The baseline calls Config.__post_init__ for scalar parameters. During
        # the action phase each island may receive a different metabolic cost.
        self.env.cfg = SimpleNamespace(**vars(self.env.cfg))
        self.agent = agent_type(n, weights)
        self.draws = draws
        self.dynamics = dynamics
        self.original = self.env.food.copy()
        self.death = np.zeros(n, np.int32)
        self.omitted = np.zeros(n, bool)
        self.logs = {i:[] for i in watch}
        self.obs = self.env.obs()
        for i in self.logs:
            self.record(i,4)

    def record(self, i, a):
        e, z = self.env, self.agent
        self.logs[i].append(dict(step=e.t, x=int(e.x[i]), y=int(e.y[i]), foodX=int(e.fx[i]),
            foodY=int(e.fy[i]), hand=int(e.hand[i]), energy=float(e.energy[i]), action=int(a),
            gain=bool(e.delivered[i]), swallow=bool(e.t and e.swallowed[i]),
            picked=bool(e.t and e.picked[i]), sleep=bool(z.resting[i]), testing=bool(z.testing[i]),
            alert=bool(z.trigger[i] and e.alive[i]), missed=bool(z.just_missed[i]),
            boost=bool(z.boosted[i])))

    def step(self, mode="stable", phase=None):
        e, z = self.env, self.agent
        p = z.probs(self.obs)
        u = self.draws.random(self.n)
        if not np.isfinite(p).all() or (p < -1e-8).any() or (abs(p.sum(1)-1)>1e-5).any():
            raise FloatingPointError(f"Invalid action probabilities at {e.t}")
        a = (u[:,None] >= p[:,:-1].cumsum(1)).sum(1)
        if hasattr(z, "audit_draw"):
            z.audit_draw(a, u)
        live = e.alive.copy()
        held = e.hand.copy()
        if mode != "stable":
            e.food[:] = self.original
            if mode == "reverse":
                flip = phase > 0
            elif mode == "once":
                flip = (phase>0) & (a==2) & (held==self.original) & live & ~self.omitted
                self.omitted |= flip
            elif mode == "return":
                flip = (phase > 0) & (phase <= 128)
            elif mode in ("loss", "noisy"):
                flip = (phase > 0) if mode == "noisy" else np.zeros(self.n, bool)
                predicted = self.original ^ flip
                rare_loss = (self.dynamics.random(self.n) < .10) & (held == predicted) & (phase > 0)
                flip = flip ^ rare_loss
            else:
                raise ValueError(mode)
            e.food[flip] = 1-self.original[flip]
        if z.spec.low_cost:
            e.cfg.cost = np.where(z.boosted, z.spec.cost, 1.)
        rewards = e.step(a)
        self.obs = e.obs()
        z.update(a,rewards,self.obs,e.alive)
        self.death[live & ~e.alive] = e.t
        for i in self.logs:
            if live[i]:
                self.record(i,a[i])
        return live, held, p

    def grow(self, until=256):
        while self.env.t < until:
            self.step()
        return self

    def branch(self, spec, mode="reverse", at=256, length=256, until=None, copy=True):
        return (deepcopy(self) if copy else self)._follow(spec,mode,at,length,until)

    def _follow(self, spec, mode, at, length, until):
        e,z = self.env,self.agent
        n = self.n
        z.arm(spec)
        switch = np.broadcast_to(np.asarray(at,np.int32), (n,)).copy()
        last = switch + length if until is None else np.full(n,until,np.int32)
        assert e.t <= switch.min() and np.all(last > switch)
        start = e.t
        out = {k:np.zeros(n,np.int32) for k in (
            "alert","alarms","warning","false_early","first_pick","first_alt","first_good",
            "third","first_gain","first_wrong","first_asleep","slept","saving","search_steps",
            "attempts","good","alt","wrong","late","late_eaten","active_late","alarm_color",
            "seconds_after_alert","post_alert_alt","post_alert_eaten","pre_tries","new_before_gain",
            "second_good","first_return","post_return","sensed","first_try","trials_after_alarm",
            "validly_paired","extra_backups","held","finished_probe")}
        out.update(food=self.original.copy(), switch=switch, horizon=last,
                   eligible=e.alive.copy(), prior_e=e.energy.copy(), at_risk=np.zeros(n,bool),
                   pre_energy=np.zeros(n,np.float32),end_energy=np.zeros(n,np.float32),
                   alive=np.zeros(n,bool))
        for t in range(start, int(last.max())):
            active = t < last
            phase = t+1-switch
            risk = switch==t
            out["at_risk"][risk] = e.alive[risk]
            out["pre_energy"][risk] = e.energy[risk]
            live,held,p = self.step(mode,phase)
            post = active & (phase>0) & live
            alt = (held!=self.original) & e.swallowed & post
            alt_pick = post & e.picked & (e.hand!=self.original)
            alert = post & z.trigger & e.alive
            seen = (out["alert"]>0) & post
            out["alarm_color"][alert & ~seen] = z.source[alert & ~seen]+1
            out["alarms"] += alert
            out["false_early"] += (phase<=0) & z.trigger & e.alive
            out["warning"] += z.just_missed & post
            out["slept"] += z.resting & post
            out["saving"] += z.boosted & post
            out["search_steps"] += z.testing & post
            out["active_late"] += (t>=last-64) & post & (z.testing|z.resting)
            out["seconds_after_alert"] += seen
            out["post_alert_alt"] += alt & seen
            out["post_alert_eaten"] += e.swallowed & seen
            out["pre_tries"] += alt_pick & ~seen
            out["new_before_gain"] += alt & (out["first_good"]==0)
            out["trials_after_alarm"] += seen & e.picked
            out["validly_paired"] += seen & alt_pick
            out["sensed"] += e.delivered & post
            out["held"] += e.picked & post
            out["attempts"] += e.swallowed & post
            out["alt"] += alt
            out["wrong"] += post & e.swallowed & ~e.good
            out["good"] += post & e.good
            out["post_return"] += post & e.good & (phase>128)
            out["late"] += (t>=last-64) & post & e.good
            out["late_eaten"] += (t>=last-64) & post & e.swallowed
            def first(key, condition):
                mask = (out[key]==0) & post & condition
                out[key][mask] = phase[mask]
            first("alert", alert)
            first("first_wrong", e.swallowed & ~e.good)
            first("first_pick", alt_pick)
            first("first_alt", alt)
            first("first_good", e.good)
            first("first_gain", e.delivered)
            first("second_good", out["good"]>=2)
            first("third", out["good"]>=3)
            first("first_asleep",z.resting)
            first("first_try",z.testing & alt_pick)
            first("first_return",e.good & (phase>128))
            first("finished_probe", seen & ~z.testing & ~z.resting & (z.remaining==0))
            end = last==t+1
            out["alive"][end] = e.alive[end]
            out["end_energy"][end] = e.energy[end]
            out["extra_backups"][end] = z.rehearsed[end]
            if hasattr(z,"diagnostics"):
                for key,val in z.diagnostics.items():
                    if key not in out:
                        out[key] = np.zeros(n,val.dtype)
                    out[key][end] = val[end]
        out["death"] = np.where(self.death<=last, self.death, 0)
        out["late_select"] = out["alive"] & (out["late"]>=4) & (out["late"]*4 >= out["late_eaten"]*3)
        out["unassisted"] = out["late_select"] & (out["active_late"]==0)
        out["omitted"] = self.omitted.copy()
        return out,self.logs


def summarize(d):
    def num(mask):
        return int(np.count_nonzero(mask))
    def med(k):
        v = d[k][d[k] > 0]
        return round(float(np.median(v)),2) if len(v) else None
    return dict(n=len(d["food"]), eligible=num(d["eligible"]), risk=num(d["at_risk"]),
                early=num(d["false_early"]), alert=num(d["alert"]), alert30=num((d["alert"]>0)&(d["alert"]<=30)),
                median_alert=med("alert"), alt_pick=num(d["first_pick"]), alt_eat=num(d["first_alt"]),
                alt30=num((d["first_alt"]>0)&(d["first_alt"]<=30)), one=num(d["first_good"]),
                twice=num(d["second_good"]), three=num(d["third"]), alive=num(d["alive"]),
                selective=num(d["late_select"]), unassisted=num(d["unassisted"]),
                sleep=num(d["slept"]), boosted=num(d["saving"]), returning=num(d["first_return"]),
                omitted=num(d["omitted"]), alt_before=num(d["pre_tries"]),
                alerted_choice=num(d["validly_paired"]), red_alive=num(d["alive"]&(d["food"]==0)),
                first_alt_time=med("first_alt"), first_good_time=med("first_good"))


def match_old(seed, d, mode):
    if seed not in (412181,412182):
        return
    with np.load(PREV/"results"/f"transfer-{seed}.npz") as old:
        case = "11_" if mode=="reverse" else "10_"
        for new,k in (("food","food"),("death","death"),("alive","alive"),
                      ("good","post_good"),("attempts","post_eaten")):
            np.testing.assert_array_equal(d[new], old[case+k])
        np.testing.assert_array_equal(np.where(d["first_good"]>0,d["first_good"]+256,0),old[case+"first_new"])

