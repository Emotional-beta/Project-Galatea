import unittest
from types import SimpleNamespace
from feel import *
from sensation import adjusted,estimate,H,FORECAST,bodily_cost
from episodes_b import pack,SEG
from feel_score import error,segments


class Tests(unittest.TestCase):
    def test_state_and_causality(self):
        p = SimpleNamespace(ids=[0],s=np.array([.1]),y=SimpleNamespace(energy=np.array([30.])))
        bank = Tape(p,0,90)
        own = np.full(16,-9,SEG)
        own[0] = pack(1,[0,1],[-1,1])
        own[1] = pack(23,[1,1,0,1],[-1,-1,-1,1])
        paths = {(0,1):(0.,1.),(1,1,0,1):(0.,1.)}
        bank.sensor[0,:33] = [30.,.1,0.,0.]
        self.assertIsNone(bank.forecast(0,31,31,(),paths,own,[14.,14.]))
        cost = bank.forecast(0,32,32,(),paths,own,[14.,14.])
        self.assertEqual(cost[0],cost[1])
        bank.sensor[0,24:32,0] = 50.
        cost = bank.forecast(0,32,32,(),paths,own,[14.,14.])
        self.assertLess(cost[1],cost[0])
        bank.sensor[0,33:] = -1000.
        eq(bank.forecast(0,32,32,(),paths,own,[14.,14.]),cost)
        self.assertIsNone(bank.forecast(0,32,32,(),paths,np.full(16,-9,SEG),[14.,14.]))

    def test_no_length_or_inactive_bias(self):
        q = np.array([.32,.32,.36])
        eq(adjusted(q,[9,9]),q)
        self.assertGreater(adjusted(q,[2,0])[1],q[1])
        for cost in ([.03,.17],[4,0],[0,100]):
            v = adjusted(q,cost)
            self.assertAlmostEqual(sum(v),1)
            self.assertEqual(v[2],q[2])
            self.assertGreaterEqual(min(v),.01)
        self.assertEqual(bodily_cost(np.tile([42.,.1],(H,1)),0),0.)

    def test_real_restore(self):
        for s,a in JOBS:
            p,t,m,eyes,r = start(token(s,a),"linked")
            tape = Tape(p,BEGIN,END)
            y = Feeling(p,t,m,tape,True)
            eq(m.opened,t["opened"])
            eq(t["last"],y.last)
            for i in range(len(p.ids)):
                self.assertIsNone(tape.forecast(i,BEGIN,p.tick,m.prefix[i],m.paths[i],m.own[i],[15.,15.]))
            self.assertFalse(tape.rows)

    def test_common_window(self):
        r=np.zeros((),FORECAST)
        r["size"]=4
        r["depth"]=1
        actual=np.zeros((H,2))
        actual[3:,0]=18
        e=error(r,actual,actual)
        self.assertEqual((e["path_during"],e["path_after"],e["pooled"]),(0,1,0))
