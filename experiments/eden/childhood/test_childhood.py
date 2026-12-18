"""Paired food timing, response identities, adult independence and saved continuation."""
import json
import unittest
from grow import (ROOT,OUT,np,layout,reshape_rule,decode,newborn,train,SEEDS,ARMS,N,
                  STEPS,PERIOD,enter,deepcopy,h,rng)
from free_play import resume_adult, copies, three, replace_half, TOY_SEED, CLONE_SEED
from i_stats import read
import flex


class Childhood(unittest.TestCase):
    def test_newborn_and_schedule(self):
        seed=SEEDS[0]
        baby=newborn(seed,N)
        orig=deepcopy(baby)
        a=train(baby,seed,False,steps=PERIOD+1)
        b=train(orig,seed,True,steps=PERIOD+1)
        np.testing.assert_array_equal(a["code"][:,:PERIOD],b["code"][:,:PERIOD])
        with np.load(OUT/f"child-{seed}.npz") as z:
            for name,trial in (("stable",a),("change",b)):
                np.testing.assert_array_equal(trial["code"],z[name+"_code"][:,:PERIOD+1])
        _,old=layout(seed,N)
        new=old.copy()
        reshape_rule(new,rng(seed,2).random(new.shape))
        np.testing.assert_array_equal((old!=new).sum(2),8)
        np.testing.assert_array_equal(new.sum(2),8)

    def test_food_and_body_all_persons(self):
        conf=json.loads((ROOT/"baseline-001i-v1.json").read_text(encoding="utf8"))
        self.assertEqual(tuple(conf["child"]["arms"]),ARMS)
        self.assertEqual(len(SEEDS)*N,conf["n"]["paired"])
        for s in SEEDS:
            with np.load(OUT/f"child-{s}.npz") as z:
                for i in (0,2):
                    donor,paired=ARMS[i:i+2]
                    da=z[donor+"_code"]
                    db=z[paired+"_code"]
                    self.assertEqual(da.shape,(N,STEPS))
                    np.testing.assert_array_equal((da>>3)&1,(da>>4)&1)
                    np.testing.assert_array_equal((da>>4)&1,(db>>4)&1)
                    self.assertTrue((((db>>4)&1)!=((db>>3)&1)).any(1).all())
                    for group,code in ((donor,da),(paired,db)):
                        np.testing.assert_array_equal(z[group+"_energy"],z["energy"])
                        np.testing.assert_array_equal(z[group+"_at"],STEPS*10)
                        np.testing.assert_array_equal(((code>>2)&1)^ (1-((code>>9)&1))==((code>>10)&1),((code>>3)&1)>0)

    def test_transfer_is_blank_except_weights(self):
        p=enter(SEEDS[0],"stable")
        self.assertFalse(p.history.any())
        self.assertFalse(p.visits.any())
        self.assertFalse(p.error.any())
        self.assertFalse(p.progress.any())
        self.assertEqual(p.add_gain,0)
        self.assertEqual(p.add_error,0)
        self.assertTrue(np.any(p.v))
        with np.load(OUT/f"play-{SEEDS[0]}.npz") as z:
            for group in ("replay","change","shadow","untrained"):
                np.testing.assert_array_equal(z["stable_first"][:,0],z[group+"_first"][:,0])

    def test_replay_and_duplicate_memories(self):
        s=SEEDS[0]
        p=resume_adult(s,"stable")
        np.testing.assert_array_equal(p.life.at,13200)
        first=h.world(s,N,TOY_SEED)
        second=h.world(s,N,CLONE_SEED)
        alt=replace_half(first[1],s,CLONE_SEED)
        copies(p,first[0])
        for name in ("history","fast","slow","error","progress","visits"):
            x=getattr(p,name)
            np.testing.assert_array_equal(x[:,0],x[:,1])
            np.testing.assert_array_equal(x[:,0],x[:,2])
        a,b=three(p,second,first[1],alt,length=240)
        with np.load(OUT/f"play-{s}.npz") as z:
            np.testing.assert_array_equal(z["stable_second"][:,:240],a)
            np.testing.assert_array_equal(z["stable_check"][:,:2],b)
        np.testing.assert_array_equal(p.life.room.energy,60)
        np.testing.assert_array_equal(p.life.at,14400)

    def test_summary_accounts_for_rest(self):
        for r in read("time"):
            self.assertAlmostEqual(sum(float(r[k]) for k in ("old","target","random","rest")),1.)
            self.assertAlmostEqual(float(r["target"])-float(r["old"]),float(r["vs_old"]))

    def test_reverse_lamp_and_untrained(self):
        seed=SEEDS[0]
        with np.load(OUT/f"flex-{seed}.npz") as z:
            np.testing.assert_allclose(z["data"].sum(-1),1.)
            direct=flex.adult(seed,z["mixed_changing"],z["last"])
            np.testing.assert_array_equal(direct,z["data"][1,2])
        n=64
        w=np.zeros((n,2,3+flex.WIDTH))
        result=flex.adult(seed,w,np.zeros(n,int))
        np.testing.assert_array_equal(result[0],result[1])
        np.testing.assert_array_equal(result[0],result[3])


if __name__=="__main__":
    unittest.main()
