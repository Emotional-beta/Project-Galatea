import unittest
import numpy as np
from sheet import stock, conductance, prepare, lattice, process, schedules
from seeding import make, templates, metric


class SeedTest(unittest.TestCase):
    def test_pairing(self):
        for n in (16,32):
            for w in (2,n//2):
                mask,z,q=templates(n,w,726)
                self.assertEqual(mask.sum(),4*w)
                np.testing.assert_array_equal(np.sort(z.ravel()),np.sort(stock(n).ravel()))
                np.testing.assert_array_equal(np.sort(z.ravel()),np.sort(q.ravel()))
                self.assertEqual(int((z!=q).sum()),2*w)
                np.testing.assert_array_equal(z[~mask],q[~mask])
                phase=1-2*(np.indices((n,n)).sum(0)%2)
                self.assertEqual(len(np.unique((phase*np.sign(z))[mask])),1)
                self.assertEqual(((phase*np.sign(q))[mask]).sum(),0)
                self.assertFalse(mask[[0,-1]].any() or mask[:,[0,-1]].any())

    def test_pins_release(self):
        n,w,s=16,8,718
        mask,same,opp=templates(n,w,s)
        _,p,u=prepare(n,s,sweeps=120)
        a,b,_=lattice(n)
        forbidden=mask.ravel()[a]|mask.ravel()[b]
        blocked=np.where(forbidden[p[:96]],-1,p[:96])
        ts=schedules()['slow']
        samples=dict((name,z) for name,_,z in make(n,w,s))
        for name,z in [('same',same),('opposite',opp)]:
            locked=process(z,blocked,u[:96],ts)
            np.testing.assert_array_equal(locked[mask],z[mask])
            free=process(locked,p[96:],u[96:],np.zeros(24))
            np.testing.assert_array_equal(free,samples[name])
            np.testing.assert_array_equal(np.sort(free.ravel()),np.sort(samples[name+'_shuffled'].ravel()))
            m=metric(free)
            rotated=metric(np.rot90(free))
            self.assertAlmostEqual(m['x'],rotated['y'])
            self.assertAlmostEqual(m['y'],rotated['x'])
            self.assertAlmostEqual(m['weak_dx'],-rotated['weak_dx'])


if __name__=='__main__':
    unittest.main()
