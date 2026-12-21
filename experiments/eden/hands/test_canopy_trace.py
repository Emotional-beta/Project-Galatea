import unittest
from canopy_trace import np,components,record,start_round,measure


class Contributions(unittest.TestCase):
    def test_readout_saturation_and_target_mask(self):
        w = np.zeros((2,24,29))
        w[:,:,12:14] = 1.
        w[:,:,26:28] = 1.
        v = np.ones((2,25))
        v[:,-1] = [-.8,.2]
        x = np.ones((2,7,2))
        t = np.ones((2,14))
        first = v.copy()
        first[:,-1] += [1.,1.2]
        last = first.copy()
        last[:,-1] += [.2,-.6]
        raw,p = components(x,t,w,v,first,last)
        np.testing.assert_allclose(raw,[[.1,.5,.1],[.6,.6,-.3]],atol=1e-14)
        np.testing.assert_allclose(p,[[.1,.6,.7],[.6,1.,.9]])
        self.assertTrue((v[:,-1]==[-.8,.2]).all())

    def test_never_once_many(self):
        v = np.zeros((3,25))
        r = start_round(v,np.array([1,1,0]))
        v[2] = 1.
        record(r,v,np.array([False,False,True]))
        v[1:] = 2.
        record(r,v,np.array([False,True,True]))
        np.testing.assert_array_equal(r["base"],0.)
        np.testing.assert_array_equal(r["one"][:,0],[0,2,1])
        np.testing.assert_array_equal(r["n"],[0,1,2])

    def test_prior_is_not_current(self):
        d = dict(id=np.array([0,0]),prob=np.array([[.5,.6,.75],[.5,.5,.5]]),
                 truth=np.array([1,0]),prior=np.array([0,1]),looks=np.array([3,0]),
                 arrived=np.array([True,False]))
        a,b,c,e = list(measure(d,[{"id":0}],"linked"))
        self.assertEqual(a["count"],2)
        self.assertEqual(b["count"],1)
        self.assertAlmostEqual(b["first_added"],-.1)
        self.assertAlmostEqual(b["rest_added"],-.15)
        self.assertAlmostEqual(b["final_error"],.0625)
        self.assertEqual(e["final_previous"],.25)


if __name__=="__main__":
    unittest.main()
