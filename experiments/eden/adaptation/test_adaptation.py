"""Checks for the bridges between sensing, inference, intervention and reporting."""
from copy import deepcopy
from dataclasses import replace
import unittest
import numpy as np

from adaptive import Adaptive
from change import CONFIGS, prior, incorporate, plan
from evidence import MODELS, engine, scores
from forecast import evaluate, guide
from islands import Islands, RESULTS, match_old
from predict import MONITOR
from study import STRATEGIES, ORIGINAL, scenarios


class IslandTests(unittest.TestCase):
    def test_archive_matches_fourth_group(self):
        for seed in ORIGINAL:
            with np.load(RESULTS/f"classic-{seed}.npz") as data:
                for i,(mode,label,_) in enumerate(scenarios("classic")):
                    if label=="original" and mode in ("stable","reverse"):
                        d={k.split("_",1)[1]:data[k] for k in data.files if k.startswith(f"{i}_")}
                        match_old(seed,d,mode)

    def test_forecast_passively_records_once(self):
        ref=Islands(10918,64).grow(90)
        obs=Islands(10918,64,agent_type=engine("look6")).grow(90)
        for key in ("energy","hand","alive","x","y","fx","fy"):
            np.testing.assert_array_equal(getattr(obs.env,key),getattr(ref.env,key))
        for key in ("w","u","tried","chosen","wins","trials","taken"):
            np.testing.assert_array_equal(getattr(obs.agent,key),getattr(ref.agent,key))
        alive=obs.env.alive
        self.assertTrue(alive.any())
        np.testing.assert_array_equal(obs.agent.trials.sum((1,2))[alive],84)
        self.assertTrue(np.all(obs.agent.wins.sum((1,2))<=obs.agent.chosen.sum(1)))

    def test_no_change_hint_before_digest(self):
        left=Islands(10919,96,agent_type=engine("look6")).grow(82)
        left.agent.arm(MONITOR)
        right=deepcopy(left)
        divergent=np.zeros(left.n,bool)
        for t in range(1,4):
            _,_,p=left.step()
            _,_,q=right.step("reverse",np.full(left.n,t))
            divergent |= left.env.good!=right.env.good
            np.testing.assert_array_equal(p,q)
            np.testing.assert_array_equal(left.obs,right.obs)
        self.assertTrue(divergent.any())

    def test_missed_events_and_reset(self):
        z=Adaptive(2,np.random.default_rng(41))
        z.arm(STRATEGIES["two"])
        states=np.array([1,2]); actions=np.array([2,3])
        def record(i,a,b):
            z.t=7+i
            z.link[(z.t-6)%7]=[a,b]
            z._watch(states,actions)
        for i in range(3):
            record(i,True,True)
        record(3,False,False)
        self.assertFalse(z.trigger.any())
        record(4,True,False)
        self.assertEqual(z.trigger.tolist(),[False,True])
        self.assertEqual(z.remaining.tolist(),[0,42])
        record(5,False,False)
        self.assertFalse(z.trigger.any())
        record(6,False,False)
        self.assertEqual(z.trigger.tolist(),[True,False])
        self.assertEqual(z.bouts.tolist(),[1,1])

    def test_selective_fade_leaves_common_part(self):
        z=Adaptive(3,np.random.default_rng(33))
        z.arm(STRATEGIES["fade"])
        w,u=z.w.copy(),z.u.copy()
        z._fade(np.array([1]))
        for after,before,starts in [(z.u,u,[0]),(z.w,w,[1,4,7,10])]:
            np.testing.assert_array_equal(after[[0,2]],before[[0,2]])
            untouched=set(range(after.shape[1]))
            for a in starts:
                x,y=after[1,a:a+2],before[1,a:a+2]
                np.testing.assert_allclose(x.mean(0),y.mean(0),atol=1e-7)
                np.testing.assert_allclose(x[0]-x[1],.2*(y[0]-y[1]),atol=1e-7)
                untouched.difference_update([a,a+1])
            np.testing.assert_array_equal(after[1,list(untouched)],before[1,list(untouched)])

    def test_six_seconds_charge_and_memory(self):
        a=Islands(10920,16).grow(62)
        b=deepcopy(a)
        for obj,spec in ((a,replace(STRATEGIES["sleep_try"],offline=1)),
                         (b,replace(STRATEGIES["sleep_try"],low_cost=0))):
            z=obj.agent
            z.arm(spec)
            z.sleep_left[:]=6
            z.cheap_left[:]=spec.low_cost
            z._memorize(z.rows[::2])
        for _ in range(6):
            for obj in (a,b):
                _,_,p=obj.step()
                np.testing.assert_array_equal(p[:,4],1)
                self.assertFalse(obj.env.picked.any() or obj.env.swallowed.any())
        np.testing.assert_allclose(a.env.energy-b.env.energy,4.5)
        np.testing.assert_array_equal(a.agent.rehearsed[::2],6)
        np.testing.assert_array_equal(a.agent.rehearsed[1::2],0)
        np.testing.assert_array_equal(a.agent.wins,b.agent.wins)
        np.testing.assert_array_equal(a.agent.trials,b.agent.trials)
        self.assertFalse(a.agent.sleep_left.any())


class MathTests(unittest.TestCase):
    def test_knowledge_value_and_equivalence(self):
        rng=np.random.default_rng(192)
        seen=rng.uniform(0,10,(256,2))
        yes=seen*rng.random(seen.shape)
        for name in ("single","look6","fast","half6"):
            m=MODELS[name]
            p,v=evaluate(yes,seen,m)
            q,w,f=scores(yes[:,:,None],seen[:,:,None],np.ones((len(yes),1)),m)
            np.testing.assert_allclose(p,q)
            np.testing.assert_allclose(v,w)
            self.assertTrue((w+1e-10>=f).all())
        self.assertTrue((scores(yes[:,:,None],seen[:,:,None],np.ones((len(yes),1)),MODELS["look6"])[1]
                         >scores(yes[:,:,None],seen[:,:,None],np.ones((len(yes),1)),MODELS["look6"])[2]+.02).any())

    def test_guide_only_reallocates_reaching(self):
        p=np.array([[.25,.04],[0.,0.],[.01,.9]])
        v=np.array([[.1,.3],[.9,.1],[.502,.5]])
        new=guide(p,v,MODELS["look6"])
        np.testing.assert_allclose(new.sum(1),p.sum(1))
        np.testing.assert_allclose(new[1:],p[1:])
        self.assertGreater(new[0,1],new[0,0])

    def test_filter_consistency(self):
        m=CONFIGS["cp6"]
        h=np.zeros((2,2,m.slots)); c=h.copy()
        w=np.zeros((2,m.slots)); w[:,0]=1
        for i in range(40):
            state=prior(h,c,w,m)
            p,v=plan(state,m)
            _,f=plan(state,CONFIGS["cpblind"])
            np.testing.assert_allclose(f-p,5*((1-m.hazard)*p.max(1)[:,None]+m.hazard*.5)*np.ones_like(p))
            self.assertTrue(np.all(v+1e-9>=f))
            self.assertAlmostEqual(p[0,0],p[1,1])
            h,c,w,last,lost=incorporate(state,np.array([0,1]),np.full(2,i<32),m)
            np.testing.assert_allclose(w.sum(1),1)
            self.assertTrue((h<=c).all() and (lost<=1/(m.slots+1)).all())
            if i==32:
                self.assertGreater(last.min(),m.hazard)
            if i==31:
                self.assertGreater(p[0,0],.9)
        self.assertLess(p[0,0],.5)


if __name__=="__main__":
    unittest.main()

