import unittest
from glimpse_trace import (np,rebuild,decoded,trace_person,reference,estimate_rule,RHYTHMS,
                           REPEAT,RENEW,MID,AMPLITUDES)


class Traces(unittest.TestCase):
    def test_remembered_and_current(self):
        signal = np.zeros((2,24))
        signal[0,RHYTHMS[0]] = 1.
        signal[1,RHYTHMS[1]] = -1.
        start,query,end = rebuild(np.array([-.8,-.8]),signal)
        d = dict(id=np.ones(2),block=np.full(2,3),tick=np.full(2,9),same=np.ones(2,bool),
                 four=np.array([[1]*4,[0]*4]),rhythm=np.arange(2),prob=np.array([.6,.4]),
                 alt_prob=np.array([.55,.45]))
        events = decoded(d,start.ravel(),query.ravel())
        self.assertTrue((events["sign"]).all())
        self.assertTrue((~events["correct"]).all())
        self.assertTrue(events["recovered"].all())
        self.assertGreater(AMPLITUDES[0],MID)
        self.assertAlmostEqual(trace_person(events,1)["balanced"],0.)
        np.testing.assert_allclose(end,query.ravel()*.85**15)

    def test_no_late_labels_for_rule(self):
        d = dict(block=np.array([0,0,1,1,2,2]),rhythm=np.array([0,1,0,1,0,1]),
                 exact=np.array([1,1,0,1,1,1],bool),same=np.array([1,0,0,1,1,1],bool),
                 four=np.array([[1]*4,[0,0,0,1],[1,0,0,0],[0]*4,[1]*4,[1]*4]),
                 truth=np.array([0,0,0,1,0,1]),flip=np.zeros(6,int),prob=np.full(6,.5))
        r = reference(d,"linked",dict(a=.6,b=.7,pool=.66))
        self.assertEqual(r["b_is_four"],1.)
        self.assertEqual(r["a_changes"],0)
        self.assertEqual(r["b_changes"],1)
        self.assertEqual(r["rule_correct"],1)
        self.assertAlmostEqual(r["physics_loss"],.5*(REPEAT**2+(RENEW-1.)**2))
        d["truth"] ^= 1
        self.assertEqual(estimate_rule(d)["b_is_four"],1.)
        d["exact"][1] = False
        self.assertEqual(estimate_rule(d)["b_is_four"],.5)
        self.assertEqual(reference(d,"mixed",dict(a=.6,b=.7,pool=.66))["rule_correct"],"")


if __name__=="__main__":
    unittest.main()
