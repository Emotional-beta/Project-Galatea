"""Targeted invariants for the 001-D contrasts and archived examples."""
import json
import unittest
from copy import deepcopy
import numpy as np
from orchard import Reader, OUT, SEEDS, calendar, JUVENILE, birth, bite
import sensitivity
import frequency
from motion import Live
from predict import PRESETS,MONITOR
from islands import Islands
from functools import partial


class History(unittest.TestCase):
    def test_last_run_and_count(self):
        for loose in (True,False):
            a,b=calendar(498,64,loose)
            for y in (a,b):
                np.testing.assert_array_equal(y.sum(1),52)
                self.assertTrue(y[:,-8:].all() and not y[:,-9].any())
            pair=lambda y: ((~y[:,1:])&(~y[:,:-1])).sum(1)
            np.testing.assert_array_equal(pair(a),0)
            np.testing.assert_array_equal(pair(b),8)
        for k in (4,16):
            p=frequency.schedule(15,k)
            np.testing.assert_array_equal(p.sum(1),40)
            np.testing.assert_array_equal((p[:,1:]!=p[:,:-1]).sum(1),k-1)

    def test_energy_and_sensing(self):
        e,d=birth(12300,64)
        other=deepcopy(e)
        food=d["old"]
        for env,order in ((e,food),(other,1-food)):
            y1,ok=bite(env,food,order)
            np.testing.assert_array_equal(y1[ok],(food==order)[ok])
            y2,ok2=bite(env,1-food,order)
            np.testing.assert_array_equal(y2[ok2],~y1[ok])
            np.testing.assert_array_equal(d["initial"],env.energy)
            np.testing.assert_array_equal(ok,d["eligible"])
        np.testing.assert_array_equal(e.obs(),other.obs())

    def test_learner_has_no_neighbor_updates(self):
        z=Reader(100,2)
        old=deepcopy(z)
        live=np.array([True,False])
        item=np.array([0,1])
        z.see(item,live,live)
        self.assertGreater(z.values()[0,0],0)
        for k in ("w","u","b","hist","hits","counts"):
            np.testing.assert_array_equal(getattr(z,k)[1],getattr(old,k)[1])
        z.see(1-item,live,live)
        np.testing.assert_array_equal(z.hits[0],[.5,1])
        z.fresh()
        np.testing.assert_array_equal(z.hist[:,:,:4],0)
        self.assertGreater(np.linalg.norm(z.u-old.u),0)

    def test_shared_experience_is_needed(self):
        seq=calendar(34,32)
        f=np.arange(32)%2
        a,b=Reader(33,32),Reader(33,32)
        for z,s in zip((a,b),seq):
            sensitivity.fit(z,f,s)
        np.testing.assert_array_equal(a.hist,b.hist)
        self.assertGreater(np.linalg.norm(a.w-b.w),0)
        np.testing.assert_allclose(sensitivity.test(a,f),sensitivity.test(a,1-f))
        for k in ("w","u","b"):
            setattr(b,k,getattr(a,k).copy())
        np.testing.assert_allclose(sensitivity.test(a,f),sensitivity.test(b,f))

    def test_motion_keeps_probability_of_taking(self):
        from adaptive import Adaptive
        b=Islands(313,n=32,agent_type=partial(Live,model=PRESETS["half"]))
        z=b.agent
        z.arm(MONITOR)
        z.memory=Reader(313,32)
        b.env.fx[:],b.env.fy[:]=b.env.x,b.env.y
        x=b.env.obs()
        native=Adaptive.probs(z,x)
        updated=z.probs(x)
        self.assertTrue((native[:,:2].sum(1)>0).all())
        np.testing.assert_allclose(updated[:,:2].sum(1),native[:,:2].sum(1))
        np.testing.assert_allclose(updated[:,2:],native[:,2:])

    def test_held_out_preserves_start_and_mask(self):
        for seed in SEEDS:
            with np.load(OUT/f"orchard-{seed}.npz") as d, np.load(OUT/f"motion-{seed}.npz") as m:
                np.testing.assert_array_equal(d["scattered_hist"],d["runs_hist"])
                mask=d["eligible"]
                np.testing.assert_array_equal(mask,d["initial"]>=16)
                np.testing.assert_array_equal(np.flatnonzero(mask),m["ids"])
                for a in JUVENILE:
                    for k in ("energy","p","alt"):
                        np.testing.assert_array_equal(d[a+"_once_"+k],d[a+"_reverse_"+k])
                    np.testing.assert_array_equal(d[a+"_normal_energy"]-d[a+"_once_energy"],10)
                    np.testing.assert_array_equal(m[a+"_once_alt"],m[a+"_reverse_alt"])
                    z=Reader(seed)
                    sensitivity.fit(z,d["old"],d[a+"_history"])
                    for key in ("w","u","b"):
                        np.testing.assert_array_equal(getattr(z,key)[mask],d[a+"_"+key])
                    f=d["new_color"]
                    z.fresh()
                    sensitivity.fit(z,f,np.tile([True]*6+[False],(len(f),1)),both=False)
                    np.testing.assert_allclose(z.policy(f,half=True)[mask],d[a+"_once_half"])
                    np.testing.assert_allclose(z.policy(f)[mask],d[a+"_once_p"])

    def test_replay(self):
        stories=json.loads((OUT/"stories.json").read_text(encoding="utf-8"))["stories"]
        self.assertEqual(len(stories),5)
        l,r=[s["frames"] for s in stories[0]["sides"]]
        self.assertEqual(l[:572],r[:572])
        self.assertTrue(l[563]["omission"])
        self.assertEqual([l[572]["hand"],r[572]["hand"]],[0,1])
        for story in stories:
            for obj in story["sides"]:
                frames=obj["frames"]
                self.assertEqual(len(frames),frames[-1]["step"]+1)
                self.assertEqual(frames[-1]["count"],sum(x["omission"] for x in frames))


if __name__=="__main__":
    unittest.main()

