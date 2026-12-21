from io import BytesIO
import unittest

import numpy as np

from learning import predict, run


class LampLearningTest(unittest.TestCase):
    def test_private_predictions_and_freeze(self):
        site = np.array([[0, 0, 1, -1, 0], [0]*5], 'i1')
        cues = np.array([[3, 1, 3, -1, 3], [3]*5], 'i1')
        y = np.array([[1, -1, 0, -1, 0], [-1]*5], 'i1')
        log, state = run(site, cues, y, split=3)
        p = log['prob']
        np.testing.assert_array_equal(log['learned'], [1, 0])
        self.assertTrue((p[1] == .5).all())
        self.assertTrue((p[0, [0, 2]] == .5).all())
        self.assertTrue((p[0, 3] == -1).all())
        np.testing.assert_allclose(p[0, 1], [2/3, .5, 2/3, 1/(1+np.exp(-.1)), .5, .5])
        np.testing.assert_allclose(p[0, 4], [2/3, 2/3, 2/3, 1/(1+np.exp(-.15)), 1, 2/3])
        self.assertEqual(sum(a.nbytes for a in state.values()), 2*992)
        grid = predict(state)
        self.assertEqual(grid.shape, (2, 2, 8, 6))
        frozen, same = run(site, cues, y, 0, state)
        r, t = np.nonzero(site >= 0)
        np.testing.assert_array_equal(frozen['prob'][r, t], grid[r, site[r,t], cues[r,t]])
        for key in state:
            np.testing.assert_array_equal(state[key], same[key])

    def test_resume_and_recent_history(self):
        site = np.zeros((1, 103), 'i1')
        cues = np.full_like(site, 7)
        y = np.zeros_like(site)
        y[:, 94:] = 1
        log, state = run(site, cues, y, 103, begin=800)
        np.testing.assert_allclose(log['prob'][0, -1, [1, 4, 5]], [9/104, 1, 9/10])
        pages = state['pages'][0]
        np.testing.assert_array_equal(np.sort(pages['tick']), np.arange(806, 902))
        a, start = run(site[:, :99], cues[:, :99], y[:, :99], 99, begin=800)
        stream = BytesIO()
        np.savez_compressed(stream, **start)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as initial:
            b, end = run(site[:, 98:], cues[:, 98:], y[:, 98:], 5, initial, begin=898)
        np.testing.assert_array_equal(log['prob'], np.concatenate((a['prob'][:, :-1], b['prob']), 1))
        for key in state:
            np.testing.assert_array_equal(state[key], end[key])
