import unittest
from lag import *
from pending import estimate,natural_change
from sensation import estimate as old_estimate,adjusted
from lag_score import error


class LagTests(unittest.TestCase):
    def test_shared_and_replaced(self):
        a = np.zeros((1,H+1,4))
        a[0,:,0] = 30.-.5*np.arange(H+1)
        a[0,:,1] = .15
        b = a.copy()
        b[0,0,2] = 27.
        b[0,1:,0] += 28.
        now = np.array([33.,.15,0.,19.])
        short,c1,_ = estimate(a,now,-.5,20)
        long,c2,_ = estimate(b,now,-.5,20)
        eq(short,long)
        eq(long[:2,0],[32.5,51.])
        self.assertEqual(c1,c2)
        q = np.array([.41,.41,.18])
        eq(adjusted(q,[c1,c2]),q)
        self.assertNotEqual(old_estimate(a,now,20)[0][0,0],old_estimate(b,now,20)[0][0,0])
        # The later course can favor either alternative. No duration input.
        b[0,5:,0] += 10
        b[0,0,2] = 0.
        now[3] = 0.
        _,c3,_ = estimate(a,now,-.5,20)
        good,c4,_ = estimate(b,now,-.5,20)
        self.assertGreater(c3,c4)
        eq(good[:2,0],[32.5,32.])
        self.assertGreater(adjusted(q,[c3,c4])[1],q[1])
        self.assertGreater(adjusted(q,[c4,c3])[0],q[0])

    def test_restore_all(self):
        total = 0
        for s,a in JOBS:
            p,t,m,eyes,rec = start(token(s,a),"linked")
            tape = LagTape(p,t,BEGIN,END)
            current = tape.sensor[:,BEGIN-tape.begin,:2]
            eq(current[:,0],p.y.energy)
            eq(current[:,1],p.s)
            total += int((t["sensory_start"]>=0).sum())
            saved = tape.retain(m,BEGIN)
            eq(saved["sensory_start"],t["sensory_start"])
            np.testing.assert_allclose(saved["sensory"],t["sensory"],atol=1e-6,equal_nan=True)
            self.assertTrue(np.isnan(tape.sensor[:,BEGIN+1-tape.begin:]).all())
        self.assertEqual(total,9124)

    def test_pending_time(self):
        from episodes_b import SEG,pack
        personal = np.full(16,-9,SEG)
        personal[0] = pack(37,[1,0],[-1,0])
        line = np.array([[25.,.2,24.,0.],[52.5,.2,0.,0.],[52.,.2,0.,0.]])
        self.assertIsNone(natural_change(line,36,personal,37))
        self.assertEqual(natural_change(line,36,personal,38),-.5)

    def test_accuracy_denominator(self):
        row = np.zeros((),ROW)
        row["size"] = 4
        row["oldcurve"][:2,0] = 18.
        z = np.zeros((H,2))
        e = error(row,z,z)
        self.assertEqual(e["prior_early"],1.)
        self.assertEqual(e["prior_late"],0.)
        self.assertAlmostEqual(e["prior"],2/H)
        self.assertEqual(e["path"],0.)
