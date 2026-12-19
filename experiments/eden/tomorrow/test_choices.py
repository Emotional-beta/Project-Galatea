import unittest
import numpy as np
from choices import score, observe, choose, compose, sample_cards, card_day, Garden, MORN, GARDEN


class Choices(unittest.TestCase):
    def test_hidden_switch(self):
        earlier=np.array([0,1])
        car=np.array([1,0])
        hidden=observe(earlier,car,np.array([-1,-1]))
        shown=observe(earlier,car,np.array([0,0]))
        np.testing.assert_array_equal(hidden,earlier)
        np.testing.assert_array_equal(shown,1-earlier)
        values=np.array([[0.,1.],[1.,0.]])
        routes=compose(earlier,shown,values)
        np.testing.assert_array_equal(routes,values[:,::-1])
        self.assertTrue(np.array_equal(compose(earlier,hidden,values),values))

    def test_cost_and_omissions(self):
        v=np.array([[.1,.2],[.1,.2],[.9,0.]])
        z=np.zeros((3,3))
        eligible=np.array([True,True,False])
        np.testing.assert_array_equal(choose(v,z,eligible),[-1,-1,-1])
        a=np.array([0,-1,1])
        np.testing.assert_array_equal(choose(v,z,eligible,a),a)
        np.testing.assert_array_equal(choose(v,z,eligible,a,cost=0),[1,1,1])
        np.testing.assert_array_equal(score(a,np.array([0,1,0])),[1,0,-1])

    def test_observed_exposures(self):
        with np.load(GARDEN/'events-stable-12301.npz') as z:
            v,m,n,h=sample_cards(z,12301,z['ids'])
        self.assertTrue((n==0).all())
        for group in range(3):
            k=h[h[:,1]==group,3]
            self.assertTrue(len(k)>0 and (k==0).sum()==(k==1).sum())
        np.testing.assert_array_equal(v[:,1],0)

    def test_cards_cannot_feed(self):
        p=Garden.load(MORN/'start-stable-12301.npz')
        a,t=card_day(p,np.array([0]))
        b,u=card_day(p,np.array([1]))
        self.assertEqual((a.delivered[0],b.delivered[0]),(0,1))
        np.testing.assert_array_equal(t,u)
        for key in ('stock','s','expected','brain','belief','calories','pending'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        self.assertEqual(a.tick,p.tick+108)


if __name__=='__main__':
    unittest.main()
