import unittest
import numpy as np

import c_analysis as c
import learning


class AnalysisTests(unittest.TestCase):
    def test_split_and_interruption(self):
        z = dict(ids=np.array([1, 2]), mate=np.array([1, 0]), side=np.array([0, 1]),
                 high=np.array([0, 1]), wiring=np.array([[3, 5], [5, 3]]),
                 site=np.array([[0, 0, 0, 0, 0, 1, -1], [1, 1, 1, 1, 1, 1, 1]], 'i1'),
                 cues=np.array([[0, 2, 2, 2, 0, 0, -1], [0, 1, 1, 1, 0, 0, 0]], 'i1'),
                 outcome=np.array([[0, 1, 1, 1, -1, -1, -1], [0, 1, 1, 1, 0, 0, -1]], 'i1'))
        frozen = c.frozen(z, 3, 100)
        np.testing.assert_array_equal(frozen['learned'], [2,2])
        self.assertAlmostEqual(frozen['prob'][0, 0, 1], 2/3)
        rows = c.natural(z, frozen['prob'], 3)
        record = rows['natural','all','frozen',0]
        for key, expected in dict(n=[1,3], asked=[3,4], interrupted=[2,0], censored=[0,1]).items():
            np.testing.assert_array_equal(record[key], expected)
        self.assertAlmostEqual(record['gain'][0], .25-1/9)
        np.testing.assert_array_equal(rows['natural','other','frozen',0]['asked'], [1,0])

    def test_removal_and_relearning(self):
        state = learning.empty(2)
        wiring = np.array([[3, 5], [6, 3]], 'i1')
        for s in range(2):
            for m in range(8):
                state['counts'][0,s,m,int(bool(m & wiring[0,s]))] = 1
                state['recent'][0,s,m,0] = int(bool(m & wiring[0,s]))
        saved = state['counts'].copy()
        results, prob = c.controlled(state, wiring)
        np.testing.assert_array_equal(results['singles','all','end',0]['joint_full'], [2,0])
        np.testing.assert_array_equal(results['grid','evidence','end',0]['n'], [2,0])
        for k, n in [('necessary',8), ('redundant',8), ('inactive_wire',6)]:
            x = results['removal','all',k,0]
            np.testing.assert_array_equal(x['n'], [n,n])
            np.testing.assert_array_equal(x['accuracy_full'], [n,0])
        grid = c.update_grid(state, wiring, 400)
        np.testing.assert_array_equal(state['counts'], saved)
        np.testing.assert_array_equal(grid[0,0], prob)
        np.testing.assert_array_equal(grid[1,-1,0,1], prob[0,1])
        self.assertEqual(grid[0,1,0,0,2,1], .5)
        self.assertEqual(grid[1,1,0,0,2,1], .75)
        updates = c.updates(state, wiring, grid)
        np.testing.assert_array_equal(updates['far_only','evidence','cut',1]['accuracy_full'], [0,0])
        np.testing.assert_array_equal(updates['far_only','all','cut',4]['accuracy_full'], [1,2])
        np.testing.assert_array_equal(updates['other_same','all','cut',4]['n'], [6,12])
        np.testing.assert_array_equal(updates['other_change','all','cut',4]['n'], [1,2])

    def test_bootstrap(self):
        columns = [('natural','all','frozen',0,k) for k in ('n','gain')]
        blocks = [np.array([[2, 1.], [0,0]]), np.array([[1, -.5]])]
        record, = c.summary('test', blocks, columns, 100)
        self.assertEqual(record['pairs'], 3)
        self.assertAlmostEqual(record['mean'], 1/6)
        self.assertAlmostEqual(record['lower'], -.5)
        self.assertAlmostEqual(record['upper'], .3)


if __name__ == '__main__':
    unittest.main()
