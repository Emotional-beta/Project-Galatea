import unittest
from f_time import E, restore, np, visit, delays, Clock, verify, specific, VISIT
from f_life import DAY
from workshop import Workshop


class TimeTest(unittest.TestCase):
    def test_insertion_and_clock(self):
        p,_,s,_,_,room = restore(12908,'stable',E)
        base = Workshop(p,DAY,s,prior=room).advance(p)
        assert base.free.any(1).all()
        when = base.begin+np.argmax(base.free,1)
        p,_,s,_,_,room = restore(12908,'stable',E)
        clone = Clock(p,DAY,s,room,when).advance(p)
        verify(p,clone)
        np.testing.assert_array_equal(specific(clone),specific(base))
        np.testing.assert_array_equal(clone.trace,base.trace)
        np.testing.assert_array_equal(clone.times[:,1]-clone.times[:,0],600)
        np.testing.assert_array_equal(clone.end[:,5],VISIT)
        np.testing.assert_array_equal(clone.hit_count,1)

    def test_outside_activity(self):
        stay = np.array([[[True,False],[False,True]]]*4)
        leave = np.zeros((4,16))
        remain = np.zeros_like(leave)
        remain[:,5] = VISIT
        events,x = delays(stay,np.arange(4),np.array([0,10,26,27]),leave,remain)
        np.testing.assert_array_equal(x['flipped_active'],[True,False,True,False])
        np.testing.assert_array_equal(x['flipped_walk'],[True,False,False,False])
        np.testing.assert_array_equal(events['spent_seconds'],600*stay)
        np.testing.assert_array_equal(events['departure'],np.arange(4)[:,None,None]+stay)

if __name__=='__main__':
    unittest.main()
