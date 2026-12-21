import unittest
from timing import *
from timefork import Window,select,Child,W,FREE
from timing_score import first,fold


class Tests(unittest.TestCase):
    def test_existing(self):
        n = 0
        for job in JOBS:
            p,t,m,eyes,r = start(token(*job),"linked")
            tape = LagTape(p,t,BEGIN,END)
            obs = Natural(p,t,m,tape,None)
            eq(obs.loaded,t["loaded"])
            eq(m.opened,t["opened"])
            n += obs.loaded.sum()
        self.assertEqual(n,1019)

    def test_cover_at_tree(self):
        p,t,m,eyes,r = start(token(*JOBS[0]),"linked")
        tape = LagTape(p,t,BEGIN,END)
        obs = Natural(p,t,m,tape,None)
        obs.j = 0
        obs.loaded[:3] = True
        obs.last[:3] = -1
        p.instrument = obs
        q = select(p,np.arange(3))
        del p.instrument
        w = Window(obs,q,np.arange(3),FREE)
        q.__class__ = Child
        q.instrument = w
        i = np.arange(3)
        q.stock[i,w.kind]=[2,1,1]
        q.y.pos[:]=q.tree[i,w.kind]
        w.close = np.zeros(3,bool)
        d,k,_ = q.orient()
        eq(k[i,w.kind],[True,False,False])
        w.close[:] = True
        d,k,_ = q.orient()
        eq(k[i,w.kind],True)
        eq(d[i,w.kind],0)

    def test_first(self):
        v = np.zeros((3,W),bool)
        v[0,2:] = True
        v[1,-1] = True
        eq(first(v),[3,12,13])
