import unittest
import numpy as np
from glimpse_score import (person, probe, panel_values, ABSOLUTE, GAINS, BY_SOURCE, gates, PANEL,
                           USE, GROUPS, describe)


def data():
    # The first training episode shows a mismatch. The second was never revealed.
    return dict(block=np.array([0,1,2,2,3,3]), rhythm=np.array([0,0,0,0,1,1]),
                flip=np.zeros(6,int), renew=np.array([0,0,0,0,1,1],bool),
                four=np.array([[a]*4 for a in (1,0,1,0,1,0)]),truth=np.array([0,0,1,1,1,0]),
                prob=np.array([.7,.6,.6,.4,.8,.2]),alt_prob=np.array([.8,.7,.8,.2,.6,.4]),
                now=np.full(6,.5),blind=np.full(6,.5),fertile=np.ones(6,int),
                opts=np.array([[0],[1],[0],[1],[0],[-1]]),alt_choice=np.array([0,1,1,0,-1,-1]),
                exact=np.ones(6,bool),same=np.ones(6,bool),seen_after=np.array([1,0,0,0,0,1],bool))


class Scores(unittest.TestCase):
    def test_visible_feedback_only(self):
        d = data()
        fit = probe(d)
        self.assertEqual(fit["pool"],0.)
        self.assertEqual(fit["training"],1)
        self.assertEqual(fit["b"],0.)
        d["seen_after"][1] = True
        self.assertEqual(probe(d)["pool"],.5)
        d["seen_after"][:] = False
        self.assertEqual(probe(d)["b"],.5)

    def test_direction_flip_and_no_walk(self):
        d = data()
        scores = person(d,"linked",(2,3),probe(d))
        self.assertEqual(scores["same"],4)
        self.assertAlmostEqual(scores["est_gap"],.2)
        self.assertAlmostEqual(scores["actual_gap"],.5)
        self.assertAlmostEqual(scores["alt_gap"],-.2)
        self.assertAlmostEqual(scores["swap_effect"],.2)
        self.assertEqual(scores["changed"],3)
        self.assertEqual(scores["reversed"],2)
        self.assertEqual(scores["better"],2)
        self.assertEqual(scores["worse"],1)
        self.assertAlmostEqual(scores["direction_gain"],.25)
        self.assertAlmostEqual(scores["network_loss"],(.16+.36+.04+.04)/4)
        self.assertGreater(scores["swap_gain"],0.)
        d["renew"] = ~d["renew"]
        self.assertAlmostEqual(person(d,"reverse",(2,3),probe(d))["actual_gap"],-.5)
        self.assertAlmostEqual(person(d,"mixed",(2,3),probe(d))["cue_actual_gap"],.5)

    def test_missing(self):
        d = data()
        d["same"][:] = False
        r = person(d,"linked",(2,3),probe(d))
        self.assertTrue(all(r[k]==0 for k in GAINS))
        self.assertTrue(all(r[k]=="" for k in ABSOLUTE))
        self.assertTrue(all(r[k]=="" for k in BY_SOURCE))
        observed = dict(person(data(),"linked",(2,3),probe(data())),seed=1,id=1,cluster="a")
        rows = [dict(r,seed=1,id=2,cluster="b"),observed]
        absolute = describe([x for x in rows if x["same"]],ABSOLUTE,{},404605)
        gain = describe(rows,GAINS,{},404605)
        self.assertEqual(absolute[0]["n"],1)
        self.assertEqual(gain[0]["n"],2)
        self.assertAlmostEqual(absolute[0]["mean"],observed[ABSOLUTE[0]])
        self.assertAlmostEqual(gain[0]["mean"],observed[GAINS[0]]/2)

    def test_panel_signs(self):
        ix = {("start",-1):dict(a_score=.5,b_score=.6),("linked",3):dict(a_score=.5,b_score=.7),
              ("reverse",3):dict(a_score=.6,b_score=.5),("mixed",3):dict(a_score=.5,b_score=.6)}
        v = panel_values(dict(flip=0),ix,3)
        for k,want in dict(L=.2,R=.1,L_gain=.1,R_gain=.2,L_mixed=.1,R_mixed=.2,both=.15).items():
            self.assertAlmostEqual(v[k],want)
            self.assertAlmostEqual(panel_values(dict(flip=1),ix,3)[k],-want)

    def test_inconclusive_replication(self):
        panel = [dict(group=g,block=3,covered=48,yards=12,metric=k,
                      lo=0. if g=="replication" and k=="R_mixed" else .1)
                 for g in GROUPS for k in PANEL]
        live = [dict(group=g,condition=c,stage="late",metric=k,lo=.1,n=48,clusters=12)
                for g in GROUPS for c in ("linked","reverse") for k in ("actual_gap","est_gap",*USE)]
        verdict = gates(panel,live,[])
        self.assertEqual(verdict[0]["learned"],1)
        self.assertEqual(verdict[0]["replicated_learned"],0)
        self.assertEqual(verdict[0]["replicated_information"],1)
        for r in panel:
            r.update(lo=.1,covered=47)
        verdict = gates(panel,live,[])
        self.assertEqual(verdict[0]["replicated_learned"],0)
        self.assertEqual(verdict[0]["replicated_useful"],1)
        self.assertEqual(verdict[0]["replicated_information"],1)


if __name__=="__main__":
    unittest.main()
