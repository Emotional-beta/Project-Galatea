import unittest
from d_life import *
from c_life import Relay
from room import probabilities, orientation
from travel import body_bytes


class HallTests(unittest.TestCase):
    def test_gates_and_order(self):
        p, _, s, _, _ = initial(27019,'stable')
        q = p.select(np.arange(len(p.ids))[::-1])
        sr = {k:s[k][::-1] for k in ('mate','side','marks','h')}
        sr['mate'] = len(p.ids)-1-sr['mate']
        x = Hall(p,2*DAY,s).advance(p)
        y = Hall(q,2*DAY,sr).advance(q)
        verify(p,x)
        verify(q,y)
        self.assertGreater(x.enter.sum(),0)
        self.assertGreater(x.won.sum(),0)
        for key in ('trace','obs','note','view','hit','h','habit','intent','won','slot',
                    'remaining','release_other','pattern','tie','device','table_side','lottery'):
            np.testing.assert_array_equal(getattr(x,key),getattr(y,key)[::-1])
        np.testing.assert_array_equal(x.signals()['outcome'],y.signals()['outcome'][::-1])

    def test_split(self):
        p, _, s, _, lamp = initial(26219,'stable')
        q = p.select(np.arange(len(p.ids)))
        x = Hall(p,DAY,s).advance(p)
        split = 62
        y = Hall(q,split,s).advance(q)
        before = y.state(q.ids,y.begin,specific(y))
        after = Hall(q,DAY-split,dict(s,h=y.h),prior=before).advance(q)
        self.assertEqual(body_bytes(p),body_bytes(q))
        for key in ('trace','slot','intent','won','hit','view','picture','remaining','release_other'):
            np.testing.assert_array_equal(getattr(x,key),np.concatenate(
                (getattr(y,key),getattr(after,key)),axis=1))
        expected = x.state(p.ids,x.begin,specific(x))
        actual = after.state(q.ids,after.begin,specific(after),before)
        for key in expected:
            np.testing.assert_array_equal(actual[key],expected[key])
        ref=continue_lamp(lamp,x.signals(),x.begin)
        new=continue_lamp(continue_lamp(lamp,y.signals(),y.begin),after.signals(),after.begin)
        for key in ref:
            np.testing.assert_array_equal(new[key],ref[key])

    def test_closed(self):
        p, _, s, _, _ = initial(26219,'change')
        q = p.select(np.arange(len(p.ids)))
        x = Relay(p,DAY,s).advance(p)
        y = Hall(q,DAY,s,'closed').advance(q)
        self.assertEqual(body_bytes(p),body_bytes(q))
        np.testing.assert_array_equal(x.trace,y.trace)
        np.testing.assert_array_equal(x.hit,y.hit)

    def test_tie(self):
        p,_,s,_,_ = initial(26219,'stable')
        t=Hall(p,1,s)
        r=np.flatnonzero(t.a)[0]
        q=t.mate[r]
        p.y.pos[[r,q]]=ENTRY[0]+t.table_side[[r,q]]
        # Force same proposals, but let the ordinary physical lottery resolve them.
        def both(body,rows,time,draw):
            t.intent[rows,time]=TURN
        p.startE += 80-p.y.energy
        p.y.energy[:] = 80
        p.s[:]=.1
        p.asleep[:]=False
        t=Hall(p,1,s)
        t.inside_moves=both
        t.advance(p)
        self.assertEqual(t.won[[r,q]].sum(),1)
        self.assertEqual(t.tie[[r,q]].sum(),2)
        self.assertTrue((t.cool[[r,q]]==2).all())
        self.assertTrue((t.last_other[[r,q]]!=t.won[[r,q],0]).all())


if __name__=='__main__':
    unittest.main()
