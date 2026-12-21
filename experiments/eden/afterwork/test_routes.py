import unittest
from routes import np,settle,route,waiting,practice,value,wins,K,W


class Routes(unittest.TestCase):
    def test_jitter(self):
        # Numerical quadrature, independent of the integral in wins.
        u = (np.arange(1100)+.5)/1100*.004-.002
        for a,b,c in [(0.,0.,-10.),(.0004,0.,.001),(.010,.001,-.1),(-.2,.18,.5)]:
            wanted = ((a+u[:,None]>c)&(a+u[:,None]>b+u)).mean()
            self.assertAlmostEqual(float(wins(a,b,c)),wanted,delta=.001)

    def test_equal_no_value(self):
        p = np.array([.95,.05])
        for key in ('done','free','solo'):
            a,b = route(p,np.array([.2,.15]),key)
            np.testing.assert_array_equal(a,b)
        x = waiting(p,np.array([.3,.3]),'work',np.ones(2,bool),None,np.full(2,.3))
        np.testing.assert_array_equal(x['picked'],[True,False])
        x = waiting(p,np.array([.01,.01]),'long',np.ones(2,bool),None,np.full(2,.3),0.)
        assert x['abstain'].all()

    def test_active_permutation(self):
        x = np.random.default_rng(1)
        mark = x.integers(0,2,(4,20))
        forecast = np.where(mark==1,.8,.2)
        initial = np.full((4,20),.3)
        side = np.array([1,1,0,0],bool)
        y = x.integers(0,2,(4,20))
        same = x.random((4,20))
        a = practice(forecast,initial,side,mark,y,same)
        b = practice(forecast,initial,side,1-mark,y,same)
        for key in ('base','desk','probs','delay'):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(a['memory'][:,0],b['memory'][:,1])
        np.testing.assert_array_equal(a['memory'].sum((1,2)),20)

    def test_digest(self):
        e,pressure,spill = settle(np.array([50.,50.,50.]),np.tile([4.,0.],(3,1)),
                                  np.full(3,28.),np.full(3,.6),np.array([1,2,3]))
        np.testing.assert_array_equal(e[:,2],[52.5]*3)
        np.testing.assert_array_equal(e[:,3],[80.,52.,52.])
        np.testing.assert_array_equal(e[:,-1],[79.]*3)
        np.testing.assert_array_equal(pressure[0],pressure[2])
        np.testing.assert_array_equal(spill,0)

if __name__=='__main__':
    unittest.main()
