import unittest

import numpy as np

from sheet import (conductance,contacts,crystal,lattice,prepare,process,
                   schedules,series,stock,_change)
from witness import find_pair,signature,crosses
from elastic import shear


class SheetTest(unittest.TestCase):
    def test_delta(self):
        # Recount every edge of the sheet after each candidate swap.
        for n in (2,4,6):
            z = prepare(n,42)[0]
            a,b,near = lattice(n)
            self.assertEqual(len(set(zip(a,b))), 2*n*(n-1))
            for i,j in zip(a,b):
                new=z.copy()
                new.flat[i], new.flat[j]=z.flat[j],z.flat[i]
                self.assertEqual(_change(z.ravel(),i,j,near), contacts(new)-contacts(z))

    def test_history(self):
        z, proposals, draws = prepare(6,714)
        raw=z.copy()
        for temps in schedules().values():
            # Slow reference program. Decisions only use the change of bond count.
            ref=z.copy()
            a,b,_=lattice(len(z))
            for row,t in enumerate(temps):
                for e,u in zip(proposals[row],draws[row]):
                    i,j=a[e],b[e]
                    old=contacts(ref)
                    ref.flat[i],ref.flat[j]=ref.flat[j],ref.flat[i]
                    change=contacts(ref)-old
                    if change<0 and (t==0 or u>=np.exp(change/t)):
                        ref.flat[i],ref.flat[j]=ref.flat[j],ref.flat[i]
            actual=process(z,proposals,draws,temps)
            np.testing.assert_array_equal(ref,actual)
            np.testing.assert_array_equal(np.sort(raw.ravel()),np.sort(actual.ravel()))
            np.testing.assert_array_equal(z,raw)

    def test_electrodes(self):
        n=8
        full=crystal(n,"rows")
        self.assertAlmostEqual(conductance(full),n/(n-1))
        self.assertAlmostEqual(conductance(np.ones_like(full)),0)
        self.assertAlmostEqual(conductance(np.ones_like(full),.01),.01*n/(n-1))
        # Only the left column reaches both electrodes. Remaining rods are dead ends.
        single=np.ones_like(full)
        single[1::2,0]=-1
        self.assertAlmostEqual(conductance(single),1/(n-1))
        self.assertEqual(conductance(single.T),0)
        for z in series(n,275).values():
            self.assertAlmostEqual(conductance(z[::-1,::-1]),conductance(z))
            self.assertAlmostEqual(conductance(z),conductance(np.sign(z)))
            self.assertAlmostEqual(conductance(z),conductance(-z))

    def test_reference_flow(self):
        # Dense energy least squares, with no graph traversal or component filter.
        rng=np.random.default_rng(88)
        for n in (3,5,7):
            for _ in range(25):
                z=rng.choice([-1,1],(n,n))
                incidence=[]
                for p in np.ndindex(z.shape):
                    for delta in [(1,0),(0,1)]:
                        t=tuple(x+y for x,y in zip(p,delta))
                        if max(t)<n and z[p]!=z[t]:
                            row=np.zeros_like(z,dtype=float)
                            row[p],row[t]=1,-1
                            incidence.append(row.ravel())
                d=np.array(incidence).reshape(-1,n*n)
                v=np.zeros(n*n)
                v[:n]=1
                v[n:-n]=np.linalg.lstsq(d[:,n:-n],-d@v,rcond=None)[0]
                self.assertAlmostEqual(conductance(z),np.sum((d@v)**2),places=10)
                self.assertEqual(crosses(z),conductance(z)>0)

    def test_matched_examples(self):
        a,b,info=find_pair()
        np.testing.assert_array_equal(a[:,[0,-1]],b[:,[0,-1]])
        self.assertEqual(signature(a),signature(b))
        self.assertEqual(int((a!=b).sum()),2)
        self.assertEqual(conductance(a),0.)
        self.assertAlmostEqual(conductance(b),.2)
        self.assertGreater(info['ambiguous'],0)
        for n in (8,16,32):
            strip,rows=(crystal(n,k) for k in ('strip','rows'))
            for z in (strip,rows):
                np.testing.assert_array_equal(np.sort(z.ravel()),np.sort(stock(n).ravel()))
            self.assertAlmostEqual(conductance(strip),conductance(rows))
            self.assertLess(shear(np.sign(strip),strip==-2),1e-10)
            self.assertGreater(shear(np.sign(rows),rows==-2),1e-6)


if __name__ == '__main__':
    unittest.main()
