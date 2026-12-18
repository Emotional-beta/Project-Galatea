"""Check replay, clocks, meal controls, resumability and observer scoring."""
import unittest
from probe import *


class TestYard(unittest.TestCase):
    def test_record_and_pause(self):
        seed=12301
        for arm in ARMS:
            p=Yard(seed,arm)
            self.assertTrue((p.at==9600).all() and (p.energy==60).all())
            first=p.run(seed,0,480)
            q=deepcopy(p)
            rng=stream(seed,490)
            continuous=np.stack([q.step(rng.random((N,3))) for _ in range(460)],1)
            second=p.run(seed,480,960)
            self.assertTrue((p.at-q.at==600).all())
            np.testing.assert_array_equal(continuous,second)
            last=p.run(seed,960,1440)
            with np.load(OUT/f'yard-{arm}-{seed}.npz') as z:
                for k,x in (('before',first),('after',second),('last',last)):
                    np.testing.assert_array_equal(x,z[k])
                    self.assertTrue(((x[:,:,1:3]==-1).sum(2)<=1).all())
                    self.assertTrue(((x[:,:,0]>=0)&(x[:,:,0]<25)).all())
            loaded=Yard.resume(seed,arm)
            for k,x in vars(p).items():
                np.testing.assert_array_equal(x,getattr(loaded,k))
            np.testing.assert_array_equal(p.run(seed,1440,1462),loaded.run(seed,1440,1462))
            self.assertTrue((loaded.diet==3).all() and (loaded.energy==59).all())

    def test_all_endpoints(self):
        for seed in SEEDS:
            for arm in ARMS:
                p=Yard.resume(seed,arm)
                self.assertTrue((p.diet==2).all() and (p.at==52800).all() and (p.energy==36).all())
                self.assertTrue(all(np.isfinite(v).all() for v in vars(p).values()))

    def test_observer(self):
        # Repeated stationary frames do not count as entries.
        x=np.array([[[10,10,6,10,14,4,0,0,1],[10,10,6,10,14,10,0,0,0],
                     [10,-1,6,10,14,9,0,0,1],[10,10,6,10,14,4,0,0,1]]])
        self.assertFalse(candidate(x[:,:2])[1][0])
        c,ok,k=candidate(x)
        self.assertTrue(ok[0] and c[0]==0 and k[0]==2)
        self.assertEqual(next_basket(x[:,1:3],c)[0],-1)
        x[:,:,[3,4]]=x[:,:,[4,3]]
        self.assertEqual(next_basket(x,c)[0],1)
