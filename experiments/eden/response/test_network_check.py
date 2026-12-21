import unittest

import numpy as np

import network_check as n
import score_forecast as base


class NetworkTests(unittest.TestCase):
    def test_feature_masks(self):
        # One stationary training answer. At t=3 the motion and scene
        # differ from the first question, as do both
        # personal features. Only the bias contributes.
        view = np.tile(np.array([0, 0, 4, 0, 1], 'i1'), (1, 4, 1))
        act = np.array([[0, 13, 1, 2]], 'i1')
        test = view.copy()
        test[0, 1] = -1
        test[0, 2] = [0, 0, 4, 1, 1]
        test[0, 3] = [1, 0, 4, 0, 1]
        # At t=2 motion is unknown, just as on the first training tick.
        p = n._fit(view, np.zeros_like(act), 2, np.array([1]), test, act,
                   np.array([0, 0]), np.array([2, 3]))
        matches = np.array([[2, 3, 3, 4], [1, 1, 1, 1]])
        np.testing.assert_allclose(p[:, :, 0], 1/(1+6*np.exp(-n.RATE*matches)), rtol=1e-6)

    def test_shared_stream_and_pair_denominator(self):
        view = np.tile(np.array([0, 0, 3, 0, 1], 'i1'), (4, 8, 1))
        view[2:] = -1
        view[0, 5, 3] = 1
        view[1, 6, 2:] = -1
        act = np.zeros((4, 8), 'i1')
        act[0, 4] = 10
        live = dict(ids=np.arange(4), a=np.array([True, False, True, False]),
                    mate=np.array([1, 0, 3, 2]), begin=100, view=view, act=act)
        replay = dict(live, view=view.copy())
        replay['view'][0, 1] = -1
        replay['view'][:, 4:] = -1
        data = base.compare(live, replay, 4)
        _, _, sums = n.compare(live, replay, data)
        np.testing.assert_array_equal(sums[:, :, 0], [[5, 1], [0, 0]])
        _, _, _, ref = base.pair_scores(data, live)
        for history in base.HISTORIES:
            np.testing.assert_allclose(sums[:, 0, 1+n.METRICS.index(history+'_full')],
                                       ref[:, 0, 0, base.METRICS.index(history+'_softmax')])
        rows = list(n.summary([sums], 'test', draws=50))
        self.assertTrue(all(0 < r['valid_draws'] < 50 for r in rows))
        for row in rows:
            self.assertAlmostEqual(row['mean'], row['lower'])
            self.assertAlmostEqual(row['mean'], row['upper'])


if __name__ == '__main__':
    unittest.main()

