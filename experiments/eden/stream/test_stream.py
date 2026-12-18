import unittest
import numpy as np
from island import Start,scene,travel,OUT,ORIGINAL,REPEAT
from perception import observe,Trace
from rhythm import pool
from mixed_stream import select
from initiative import Rest
from contact import Touch


class StreamTests(unittest.TestCase):
    def test_future_does_not_leak(self):
        x=np.random.default_rng(5).choice([-1,1],size=(220,11,8)).astype(np.int8)
        y=x.copy()
        y[96:]*=-1
        forecasts=[]
        for v in (x,y):
            z=observe(v)
            broad=pool(v)
            combined,share=select(z["p"][:,:,0],broad,v[:,:,6])
            forecasts.append([*z.values(),broad,combined,share])
        for a,b in zip(*forecasts):
            np.testing.assert_array_equal(a[:96],b[:96])

    def test_lag_direction_and_private_state(self):
        x=np.random.default_rng(6).choice([-1,1],size=(310,4,8)).astype(np.int8)
        x[9:,:,6]=-x[:-9,:,3]
        x[12:,:,7]=x[:-12,:,4]
        z=observe(x)
        np.testing.assert_array_equal(z["lag"][-1],np.tile([9,12],(4,1)))
        np.testing.assert_array_equal(z["src"][-1],np.tile([3,4],(4,1)))
        np.testing.assert_array_equal(z["sign"][-1],np.tile([-1,1],(4,1)))
        np.testing.assert_array_equal(z["p"][-50:-2]>.5,x[-48:,:,6:]>0)
        x[:,0]*=-1
        for k,v in observe(x).items():
            np.testing.assert_array_equal(z[k][:,1:],v[:,1:])

    def test_contact_has_no_unobserved_target(self):
        x=np.ones((2,98),np.int8)
        model=Touch(2,False)
        for _ in range(8):
            model.see(x,model.predict(x),np.array([True,False]),np.array([False,True]),np.ones(2,bool))
        q=model.predict(x)
        self.assertLess(q[0,1],.5)
        self.assertGreater(q[1,0],.5)
        self.assertEqual(q[0,0],.5)
        self.assertEqual(q[1,1],.5)

    def test_wait_learns_both_directions(self):
        rest=Rest(2,"learn")
        y=np.ones(2,bool)
        for u in (np.zeros(2),np.ones(2)):
            waited=rest.choose(np.array([40,40]),y,u)
            change=np.where(waited,[6,-6],[-6,6])
            rest.settle(40+change,y)
        np.testing.assert_array_equal(rest.choose(np.array([40,40]),y,np.full(2,.5)),[True,False])

    def test_fate_and_matched_controls(self):
        for seed in ORIGINAL+REPEAT:
            with np.load(OUT/f"island-{seed}.npz") as z:
                for v in ("memory","detect","now","E","ahead","alone"):
                    self.assertTrue((z[v+"_meals"]<=z[v+"_trips"]).all())
                    self.assertTrue((z[v+"_trips"]<=128).all())
                    self.assertFalse((~z[v+"_at256"]&z[v+"_at512"]).any())
                    self.assertFalse((~z[v+"_at512"]&z[v+"_live"]).any())
                np.testing.assert_array_equal(z["alone_live"][0],z["alone_live"][1])
                np.testing.assert_array_equal(z["change_first64"],z["stable_first64"])
                np.testing.assert_array_equal(z["change_before"],z["stable_before"])

    def test_alarm_is_target_specific(self):
        # The latch itself is a candidate predictor of fruit. To isolate a reset
        # compare identical streams in which only the latch accumulator is reset.
        x=np.random.default_rng(25).choice([-1,1],size=(80,4,8)).astype(np.int8)
        a,b=Trace(4),Trace(4)
        for t,sample in enumerate(x):
            if t==40:
                a.error[:,0]=5
            u,v=a.tick(sample),b.tick(sample)
            if t==40:
                self.assertTrue(u[-1][:,0].all())
                self.assertFalse(v[-1][:,0].any())
            np.testing.assert_array_equal(u[-1][:,1],v[-1][:,1])
            np.testing.assert_array_equal(a.weight[:,1],b.weight[:,1])


if __name__=="__main__":
    unittest.main()
