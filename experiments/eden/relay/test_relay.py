import unittest
from c_life import np, start, Relay, DAY, action, SITE, swap


class RelayTest(unittest.TestCase):
    def test_order_and_masks(self):
        p, _, state, _ = start(27019,'change')
        rev = np.arange(len(p.ids))[::-1]
        other = p.select(rev)
        context = {k:state[k][rev] for k in ('mate','side','marks','h')}
        context['mate'] = rev[context['mate']]
        t = Relay(p,DAY,state).advance(p)
        u = Relay(other,DAY,context).advance(other)
        for name in ('trace','obs','note','view','h'):
            np.testing.assert_array_equal(getattr(t,name),getattr(u,name)[rev])
        x,y = t.signals(),u.signals()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k][rev])
        self.assertGreater(t.hit.sum(),0)
        blind = x['site']<0
        self.assertTrue((x['cues'][blind]==-1).all())
        self.assertTrue((x['outcome'][blind]==-1).all())
        self.assertTrue((x['outcome'][:,-1]==-1).all())
        r,j = np.nonzero(x['outcome']>=0)
        self.assertTrue(((x['cues'][r,j]&x['wiring'][r,x['site'][r,j]]>0)
                         == x['outcome'][r,j]).all())
        self.assertTrue((x['site'][r,j]==x['site'][r,j+1]).all())
        np.testing.assert_array_equal(swap(swap(np.arange(8))),np.arange(8))

    def test_individual(self):
        p,_,state,_ = start(12301,'stable')
        t = Relay(p,DAY,state).advance(p)
        x = t.signals()
        self.assertFalse(((x['cues']>=0) & (x['cues']&2 != 0)).any())


if __name__=='__main__':
    unittest.main()
