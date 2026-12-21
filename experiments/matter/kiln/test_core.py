"""Check balances, reversibility of local energy moves and actual spring masks."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core import World, Rules, PORTS, POLE, _next
from samples import crystal, strip, stiffness, immersed, spanning, escape
from elastic import shear
from study import old_partners, active_bands


class ModelTest(unittest.TestCase):
    def test_conservation_and_identities(self):
        for r in (Rules(),Rules(trap=True),Rules(mobility=1,barrier=0,cap_power=8)):
            g=np.arange(8*11).reshape(8,11)%6
            w=World(g,17934,rules=r)
            w.apply(np.arange(w.size),9)
            for t in range(100):
                if t%11==0:
                    w.apply([0,1,2],-3)
                if t%13==0:
                    w.apply([8,42],30)
                w.step()
                w.check()
                self.assertEqual(w.binding(),w.counters[3]-w.counters[4])
                self.assertEqual(w.counters[2],w.counters[3] if r.trap else 0)
            self.assertGreater(w.counters[5],0)
            self.assertGreater(w.counters[6],0)

    def test_serialization(self):
        w=immersed(438225)
        w.apply([0,11,50],34)
        w.step(51)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'state.npz'
            w.save(p)
            z=World.load(p)
        self.assertEqual(w.rules,z.rules)
        w.step(89)
        for n in (10,0,56,23):
            z.step(n)
        for key in ('z','ids','h','b','deg','counters','tick','external','rng','start'):
            np.testing.assert_array_equal(getattr(w,key),getattr(z,key))
        z.check()

    def test_frozen_tag_permutation(self):
        # Lock labels influence the subsequent stiffness reading only.
        a=crystal(8,12)
        b=np.where(a==2,3,np.where(a==3,2,a))
        u,v=[World(x,99452,heat=11).step(72) for x in (a,b)]
        for k in ('b','deg','h','ids','counters','rng'):
            np.testing.assert_array_equal(getattr(u,k),getattr(v,k))
        self.assertTrue(np.array_equal(POLE[u.z],POLE[v.z]))

    def test_old_sample(self):
        w=strip(31207,width=16,height=16,bonded=True)
        self.assertAlmostEqual(stiffness(w),shear(w.shape(POLE[w.z]),w.shape(w.z==3)))
        self.assertTrue(spanning(w))
        self.assertEqual(active_bands(w).tolist(),[108]*4)
        self.assertEqual(w.binding(),480*4)
        w.step(37)
        self.assertEqual(w.b.sum(),480)
        self.assertEqual(w.h.sum(),0)
        w.check()
        a=immersed(8993,fill=4)
        self.assertEqual(old_partners(a),dict(old=172,internal=172,foreign=0))
        self.assertEqual(escape(a),0)

    def test_weak_and_strong_contacts(self):
        g=np.zeros((5,9),int)
        g[2,3:5]=[1,4]
        r=Rules(loose=0,linked=0,mobility=0)
        for dose in (3,4):
            w=World(g,1421,rules=r)
            w.apply([21],dose)
            w.step(40)
            if dose==3:
                self.assertEqual(w.b.sum(),0)
                self.assertEqual(w.h.sum(),3)
            else:
                # Each successful flip pays 10 in one direction or the other.
                self.assertGreater(w.counters[0],0)
                self.assertGreater(w.counters[1],0)
                self.assertEqual(w.counters[0]*10,w.counters[3])
                self.assertEqual(w.counters[1]*10,w.counters[4])
            w.check()

    def test_microcanonical_exchange(self):
        # Exact transition matrix for a labelled isolated neighbouring pair
        # in the ideal random-choice model. Include rejected moves.
        from fractions import Fraction as F
        for balance in (0,3,4,8,10):
            states=[(link,q) for link in (0,1) for q in range(balance+4*link+1)]
            matrix={s:{t:F(0) for t in states} for s in states}
            for link,q in states:
                src=(link,q)
                row=matrix[src]
                total=balance+4*link
                rate=F(94 if link else 18,100)
                for z in range(total+1):
                    row[link,z]+=rate/2/(total+1)
                row[src]+=(1-rate)/2+F(1,4)
                for a in [0,1]:
                    can_pay=(q,total-q)[a]>=4+4*link
                    dst=(1-link,q+(1-a)*(4-8*link)) if can_pay else src
                    row[dst]+=F(1,8)
            for s in states:
                self.assertEqual(sum(matrix[s].values()),1)
                for t in states:
                    self.assertEqual(matrix[s][t],matrix[t][s])

    def test_no_wrap_or_overfill(self):
        g=np.ones((4,6),int)
        g[1,2]=4
        with self.assertRaises((ValueError,AssertionError)):
            World(g,11,True)
        links=np.zeros(48,int)
        links[10]=1
        with self.assertRaises(ValueError):
            World(g,11,links)
        with self.assertRaises(ValueError):
            World(g,0)
        z=World(g,422,heat=25)
        z.step(512)
        z.check()
        self.assertLessEqual(z.b.sum(),1)

    def test_hot_end_stays_local(self):
        w=strip(4882,rules=Rules(mobility=0,loose=0,linked=0))
        w.apply([0],100)
        w.step(500)
        self.assertEqual(w.h[1:].sum(),0)
        self.assertEqual(w.b[2:].sum(),0)
        self.assertFalse(spanning(w))
        w.check()


if __name__=='__main__':
    unittest.main()
