import unittest

import numpy as np

import cues
import e_analysis as e


def sample():
    tick = np.tile(np.arange(8), (4,1))
    marks = np.array([0,2,2,3])
    home = np.array([1,0,3,2])
    guest = np.array([2,3,0,1])
    condition = np.array([[0,1,0,0,1,0,1,1], [0,0,1,0,0,1,1,1],
                          [0,0,0,0,0,1,1,1], [-1]*8])
    mark = np.where(condition==0, marks[home,None], marks[guest,None])
    mark[3] = -1
    return dict(tick=tick, marks=marks, mark=mark, home=home, guest=guest,
                condition=condition, scene=np.zeros_like(tick), y=(condition==0).astype(int))


class NaturalTests(unittest.TestCase):
    def test_equal_and_full(self):
        events = sample()
        counts, scores = e.score(events, 4)
        self.assertEqual(counts['collision'].tolist(), [True,False,False,True])
        self.assertEqual(counts['zero'].tolist(), [False,False,False,True])
        self.assertEqual(counts['comparable'].tolist(), [True,True,False,False])
        np.testing.assert_array_equal(scores['equal'][:,0], [2,2,0,0])
        np.testing.assert_array_equal(scores['full'][:,0], [4,4,4,0])
        idx = lambda key: 1+e.METRICS.index(key)
        self.assertEqual(scores['equal'][0,idx('book')], .5)
        self.assertAlmostEqual(scores['equal'][1,idx('book')], 2/9)
        self.assertAlmostEqual(scores['equal'][1,idx('last')], 0)
        np.testing.assert_allclose(scores['equal'][:,idx('gain_net')],
                                   scores['equal'][:,idx('blind')]-scores['equal'][:,idx('net')])
        # First home, first guest. Every test item reads the same two-event state.
        _, state = cues.run([[0,2]], [[0,3]], [[0,0]], [[1,0]])
        p = cues.predict(state, [[0,3]], [[0,0]])
        expected = ((p.astype(float)-np.array([1,0])[:,None])**2).sum(1)
        np.testing.assert_allclose(scores['equal'][1,1:10], expected[0])

    def test_chronology_and_missing_labels(self):
        events = sample()
        events['y'][1,2] = -1
        counts, scores = e.score(events, 4)
        self.assertTrue(counts['no_train_pair'][1])
        self.assertEqual(scores['equal'][1,0], 0)
        self.assertEqual(scores['full'][1,0], 4)
        first = e.first_equal(events['tick']<4, events['condition'])
        np.testing.assert_array_equal(np.flatnonzero(first[1]), [0,2])

    def test_cluster_sums_and_empty_stratum(self):
        events = sample()
        events['marks'] = np.array([1,2,2,1])
        events['mark'][1:3] = 1
        counts, scores = e.score(events, 4)
        columns, batch = e.blocks(counts, scores, np.arange(4))
        self.assertEqual(len(batch), 1)
        rows = list(e.summarize('test', [3*batch], columns, 20, 5))
        def lookup(mode, subset, weight, key):
            return next(r for r in rows if (r['mode'],r['subset'],r['weight'],r['metric']) ==
                        (mode,subset,weight,key))
        primary = lookup('equal','all','question','gain_net')
        self.assertEqual(primary['n'], 12)
        self.assertEqual(primary['mean'], primary['lower'])
        self.assertEqual(lookup('equal','same_mark','observer','count')['n'], 6)
        self.assertEqual(lookup('coverage','all','history','zero')['total'], 3)
        self.assertEqual(lookup('equal','distinct','question','book')['mean'], '')


if __name__ == '__main__':
    unittest.main()
