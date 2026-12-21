"""004-G. Entry-only and synthetic causal checks. None advances a life."""
import unittest
from types import SimpleNamespace
from copy import deepcopy
from canopy_base import *
from canopy_life import Garden
from canopy_choice import (choose, alternatives, LEFT, RIGHT, FREE, NAP, BASKET,
                           ordinary, Resident, walk, A, B)
from canopy_sense import observe, no_trail, MASK, accumulate
import canopy_net as net
from apprentice import Child, distance
from daylife import compare_future


class Protocol(unittest.TestCase):
    def test_clock_and_pairing(self):
        for seed,_ in JOBS[::3]:
            pop = calendar(seed,0)
            dark = pop["dark"]
            for mirror in (False,True):
                eq((dark&(pop["mirror"]==mirror)).sum(),32)
            pair = pop["partner"].repeat(6,axis=1)
            eq(dark[pair],np.broadcast_to(~dark[:,None],pair.shape))
            eq(pop["alloc"][pair,np.arange(CYCLES)]^pop["alloc"],
               np.broadcast_to(pop["mirror"][:,None],pair.shape))
            eq(pop["separate"][dark],pop["alloc"][dark])
        assert (END-BEGIN)==96*144

    def test_same_entry(self):
        seed,arm = JOBS[0]
        pop = calendar(seed,0)
        a,b = [Garden(seed,arm,0,c,pop) for c in ("linked","separate")]
        eq(a.p.y.energy,b.p.y.energy)
        eq(a.p.calories,b.p.calories)
        eq(a.m.own,b.m.own)
        eq(a.h,b.h)
        for key in a.state:
            eq(a.state[key],b.state[key])
            assert not np.shares_memory(a.state[key],b.state[key])
        # On a directly visible trial the old outcome is exactly retained.
        p,d = a.p,a.t
        p.__class__ = Resident
        p.instrument = SimpleNamespace(loaded=d["loaded"],kind=d["kind"],
                                       close=distance(p.y.pos,d["site"])<=1)
        p.visit = a
        a.j = 1
        draw = p.draws()
        val = compare_future(p.tick-12,p.asleep,p.s,p.y.energy+p.expected.sum(1),
                             p.belief,False,p.retuned)
        x,y = Child.decide(p,draw)
        u,v = ordinary(p,draw,p.tree,*val)
        eq(u,x)
        eq(v,y)
        # Shuffle all covered endpoint labels, but leave the chosen places intact.
        p.stock.fill(3)
        p.y.pos.fill(12)
        a.dim[:,1] = True
        a.prob = a.blind = a.now = np.tile([.15,.85],(len(p.ids),1))
        p.y.energy[:] = 28
        p.expected.fill(0.)
        p.s.fill(.1)
        p.asleep.fill(False)
        p.belief[:] = [28.,4.]
        p.instrument.close[:] = False
        x,y = p.decide(draw)
        q = a.opts[:,1].copy()
        assert (q[:,0]>=0).any()
        p.tree = p.tree[:,::-1].copy()
        u,v = p.decide(draw)
        eq(q,a.opts[:,1])
        eq(v,y)
        move = x>=14
        assert move.any()
        eq(u[move],29-x[move])
        eq(u[~move],x[~move])

    def test_preferences_and_alternatives(self):
        t = np.tile([1.,0.],(5,1))
        p = alternatives(t,t,t)
        chosen = choose(np.array([[1.,0.],[0.,1.],[0.,1.],[-1.,-1.],[1.,0.]]),
                        np.zeros((5,2)),np.array([0,0,2,0,0]),np.zeros(5),
                        np.array([0,0,0,0,1],bool),np.zeros(5,int),p)
        eq(chosen[:,0],[RIGHT,LEFT,NAP,FREE,BASKET])
        eq(chosen[:2,A],[LEFT,RIGHT])
        eq(chosen[:2,B],[RIGHT,LEFT])
        rng = np.random.default_rng(87)
        n = 1024
        q = rng.random((n,1))
        r = np.hstack([q,1-q])
        s = choose(rng.normal(size=(n,2)),rng.random((n,2))*.004,rng.normal(size=n),
                   rng.random(n)*.1,rng.random(n)<.5,rng.integers(2,size=n),alternatives(r,r,r))
        no = ~np.isin(s[:,[A,B]],[0,1]).any(1)
        assert (s[no]==s[no,:1]).all()

    def test_mask_and_diagnostics(self):
        ids = np.arange(4)
        a = net.empty(7,ids)
        x,seen = observe(np.full(4,12),np.full(4,42.),np.full(4,.2),np.ones((4,2)),
                         56,np.array([1,1,1,0],bool),np.array([5,5,-1,-1]),
                         np.array([3,3,-1,-1]),np.array([1,0,-1,-1]))
        for k in range(2):
            y,dropped,parts,lesions = net.step(a,x,seen,seen[:,0],MASK,
                                              np.broadcast_to(np.arange(4,dtype="i4"),(4,7,4)).copy())
            accumulate(seen,x,y,parts,lesions,np.zeros((4,7),"i8"),np.zeros((4,7)),
                       np.zeros((4,7,24)),np.zeros((4,7,7)))
        eq(a["count"][2,4:],0)
        eq(a["count"][3],0)
        b = deepcopy(a)
        b["trace"][:,8:10] = 0.
        q = no_trail(a["w"],a["v"],a["trace"],x)
        y,dropped,parts,lesions = net.step(b,x,seen,seen[:,0],MASK)
        accumulate(seen,x,y,parts,lesions,np.zeros((4,7),"i8"),np.zeros((4,7)),
                   np.zeros((4,7,24)),np.zeros((4,7,7)))
        np.testing.assert_allclose(y[:,6,0],q,atol=1e-12)
        eq(y[:,6,1],-y[:,6,0])


if __name__=="__main__":
    unittest.main()
