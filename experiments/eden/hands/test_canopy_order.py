"""No life steps. Validate the trace intervention against an explicit temporal replay."""
import unittest
from canopy_base import np,eq
from canopy_order import change,counter,table
from canopy_sense import XY,MASK
import canopy_net as net


class Order(unittest.TestCase):
    def test_reverse(self):
        pos = np.array([[5,7,-1,12,5,19,-1,14],[-1,11,-1,11,-1,11,-1,-1]])
        delta = change(pos,np.arange(2),7)
        def trace(xs):
            t = np.zeros(2)
            for x in xs:
                t = .85*t+.15*(0 if x<0 else XY[x])
            return t
        actual = trace(pos[0,:7])
        swapped = trace([5,19,-1,5,12,7,-1])
        np.testing.assert_allclose(delta[0],swapped-actual,atol=1e-15)
        eq(delta[1],0)
        p = np.tile(pos,4)
        eq(change(p,np.arange(2),24),0)
        eq(change(p,np.arange(2),25),0)
        eq(change(p,np.arange(2),26),change(p,np.arange(2),2))

    def test_counter(self):
        state = net.empty(11,np.arange(2))
        rng = np.random.default_rng(1)
        x = rng.uniform(-1,1,(2,7,2))
        on = np.ones(2,bool)
        valid = np.ones((2,7),bool)
        for _ in range(4):
            net.step(state,x,valid,on,MASK)
        before = {k:v.copy() for k,v in state.items()}
        pos = np.array([[11,19,10,13],[7,8,-1,8]])
        ds,alter = counter(state,x,np.array([1,0]),3,pos)
        eq(alter,True)
        for k,v in before.items():
            eq(state[k],v)
        def forecast(s,a):
            return .5+.5*net.step(s,a,valid,on,MASK)[0][::-1,6,0]
        np.testing.assert_allclose(ds[:,0],forecast(state,x))
        rev = {k:v.copy() for k,v in before.items()}
        rev["trace"][:,8:10] += change(pos,np.arange(2),3)
        np.testing.assert_allclose(ds[:,1],forecast(rev,x))
        x[:,4] = 0.
        np.testing.assert_allclose(ds[:,2],forecast(before,x))

    def test_sign(self):
        rows = [dict(id=0),dict(id=1)]
        d = dict(id=np.array([0,0]),truth=np.array([1,0]),fertile=np.array([1,1]),
                 choice=np.array([[0,1,1],[1,0,0]]),history_changed=np.array([True,True]),
                 visible=np.array([True,True]),prob=np.array([[1,.5,0],[0,.5,1]]))
        got = table(rows,np.arange(2),d)
        self.assertEqual(got[0]["brier"],.25)
        self.assertEqual(got[0]["action"],2.)
        self.assertEqual(got[0]["better"],2)
        self.assertEqual(got[1]["opportunities"],0)
        self.assertEqual(got[1]["brier"],0.)


if __name__=="__main__":
    unittest.main()
