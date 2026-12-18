import unittest
from run import OUT, Model, simulate, restore, actual, plan, np


class Check(unittest.TestCase):
    def test_real_only(self):
        m = Model()
        s = (12,-1,3)
        for _ in range(260):
            m.observe(s,4,(12,12,3))
        self.assertEqual(len(m.records),256)
        before = list(m.records)
        self.assertEqual(m.predict((10,-1,7),4),(10,10,7))
        plan(m,s,(10,14),np.ones((2,5)))
        self.assertEqual(list(m.records),before)

    def test_ramp_and_wall(self):
        self.assertEqual(actual((7,-1,1),4),(7,12,1))
        self.assertEqual(actual((12,12,3),0,11),(12,12,3))
        self.assertEqual(actual((12,12,3),5,11),(12,12,3))

    def test_replay_and_resume(self):
        for seed in (12301,12901):
            for arm in ('stable','replay','change'):
                path = OUT/f'{arm}-{seed}.npz'
                model,state,bins,v,body,checkpoint = restore(path)
                self.assertEqual(body,dict(at=81600,energy=36,diet=4))
                with np.load(path) as z:
                    start = (int(z['pos']),*z['obj'].tolist())
                    full = simulate(model,start,bins,v,'free',int(z['draw']),520,())
                    np.testing.assert_array_equal(full[:460],z['trace'])
                rest = simulate(model,state,bins,v,'free',0,60,(),checkpoint=checkpoint)
                self.assertEqual(rest,full[460:])


if __name__=='__main__':
    unittest.main()
