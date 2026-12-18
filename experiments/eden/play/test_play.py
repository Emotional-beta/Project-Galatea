"""Regression checks for the playroom and the handoff from G."""
import json
import unittest
from copy import deepcopy
from playroom import (Player, ROOT, BEFORE, AFTER, OUT, SEEDS, SETS, WINDOW, SOURCES, SECONDS, K,
                      resume, restore, np, world, segment, feedback, entry, arrays)
from matched import audit, replace_half
from summarize_play import read, windows
from make_view import pack


class Playground(unittest.TestCase):
    def test_rules_and_no_hidden_type(self):
        from itertools import product
        args=np.array(list(product(range(3),range(2),range(2))))
        y=feedback(args[:,0],args[:,1].astype(bool),args[:,2].astype(bool),"same",True)
        np.testing.assert_array_equal(y,np.r_[np.ones(4),[0,0,1,1],[0,1,0,1]])
        seed=SEEDS[0]
        p=Player(resume(seed,*SOURCES[0]),True)
        env=world(seed,p.n,0)
        # A changed hidden mechanism cannot affect actions before first contact.
        alt=(env[0],~env[1],*env[2:])
        a=segment(deepcopy(p),env,"shared","same",0,WINDOW)[0]
        b=segment(deepcopy(p),alt,"shared","same",0,WINDOW)[0]
        before=(a[:,:,0]==1).cumsum(1)==0
        np.testing.assert_array_equal(a[before],b[before])
        take=(a[:,:,0]==1).argmax(1)
        r=np.flatnonzero((a[:,:,0]==1).any(1))
        x,y=a[r,take[r]],b[r,take[r]]
        np.testing.assert_array_equal(x[:,[0,1,2,4]],y[:,[0,1,2,4]])
        np.testing.assert_array_equal(x[:,3],1-y[:,3])

    def test_inherited_predictions(self):
        p=Player(resume(SEEDS[0],*SOURCES[0]),True)
        env=world(SEEDS[0],p.n,0)
        segment(p,env,"shared","same",0,WINDOW)
        h,q,v=p.prior()
        for j in range(3):
            target,_,hidden=p.life.base.predict(np.full(p.n,2+j))
            np.testing.assert_allclose(h[:,j],hidden,atol=1e-10)
            np.testing.assert_allclose(q[:,j],target,atol=1e-10)

    def test_checkpoint_replay_and_wiring(self):
        for mode in ("numbered","gain","shared"):
            p,mapping,rule=restore(SEEDS[0],0,mode)
            env=world(SEEDS[0],p.n,0)
            np.testing.assert_array_equal(mapping,env[0])
            np.testing.assert_array_equal(rule,env[1])
            prefix="number" if mode=="numbered" else "play"
            label="shared" if mode=="numbered" else mode
            copied=deepcopy(p)
            trail,probe=segment(copied,env,label,"same",BEFORE,BEFORE+AFTER)
            with np.load(OUT/f"{prefix}-0-{SEEDS[0]}.npz") as old:
                np.testing.assert_array_equal(trail,old[label+"_same"])
                np.testing.assert_array_equal(probe,old[label+"_same_probe"])
            np.testing.assert_array_equal(copied.life.at,p.life.at+SECONDS*AFTER)
            np.testing.assert_array_equal(copied.life.room.energy,p.life.room.energy)
            if mode=="numbered":
                alt=(mapping,replace_half(rule,SEEDS[0],0),*env[2:])
                a=segment(deepcopy(p),alt,label,"same",BEFORE,BEFORE+AFTER)[0]
                b=segment(deepcopy(p),alt,label,"matched",BEFORE,BEFORE+AFTER)[0]
                audit(a,alt,True)
                audit(b,alt,False)
                with np.load(OUT/f"matched-0-{SEEDS[0]}.npz") as paired:
                    np.testing.assert_array_equal(paired["numbered_path"],np.stack([a[:,:,0],b[:,:,0]],1))

    def test_archive_and_cohorts(self):
        cfg=json.loads((ROOT/'baseline-001h-v1.json').read_text(encoding='utf8'))
        self.assertEqual(cfg["cohorts"],{k:list(v) for k,v in SETS.items()})
        self.assertEqual(cfg["candidate"],"numbered")
        self.assertEqual(cfg["clock"]["before"],BEFORE)
        self.assertEqual(cfg["bench"]["cue_count"],K)
        for source,(arm,kind) in enumerate(SOURCES):
            total=0
            for s in SEEDS:
                with np.load(OUT/f"memory-{source}-numbered-{s}.npz") as m, np.load(OUT/f"number-{source}-{s}.npz") as z:
                    total+=len(m["index"])
                    np.testing.assert_array_equal(m["index"],entry(s)["index"][arm])
                    np.testing.assert_array_equal(m["room_energy"],z["energy"])
                    np.testing.assert_array_equal(m["self_at"],z["start"]+SECONDS*BEFORE)
                    self.assertTrue(m["room_alive"].all())
                    self.assertFalse(m["rest_pending"].any())
                    np.testing.assert_array_equal(m["rule"].sum(1),np.full(len(m["index"]),8))
                    np.testing.assert_array_equal(m["visits"].sum((1,2)),(z["shared"][:,:,0]!=3).sum(1))
            self.assertEqual(total,cfg["n"]["all"])

    def test_unvisited_and_first_response(self):
        a=np.full((3,360),3)
        a[0,10:14]=1
        a[1,359]=1
        p=windows(a)
        np.testing.assert_allclose(p[:,3],[3/120,0,0])
        np.testing.assert_array_equal(p[:,0],[1,1,0])

    def test_visible_results(self):
        page=pack()
        self.assertEqual(len(page["log"]),BEFORE)
        self.assertEqual(page["log"][0][:4],[1,13,1,1])
        self.assertEqual(page["log"][6][:4],[1,13,0,1])
        self.assertAlmostEqual(sum(page["time"]["hour"]),1)
        for row in read("added"):
            if row["mode"]=="none" and row["end"]=="0" and row["cohort"]=="all":
                np.testing.assert_allclose(page["paired"],[float(row[k]) for k in ("fixed","random")])


if __name__=="__main__":
    unittest.main()
