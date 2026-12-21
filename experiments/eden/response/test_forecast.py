from io import BytesIO
import unittest

import numpy as np

from forecast import evaluate


class ForecastTest(unittest.TestCase):
    def test_relative_motion_and_interruptions(self):
        # Observer moves right and inward while the object stays in place.
        view = np.array([[
            [-1, 0, 3, 1, 2], [0, 1, 3, 0, 3], [0, 1, 3, -1, 3],
            [0, 1, 3, 0, 3], [0, 1, 3, 0, 2], [0, 1, 3, 0, 3],
            [0, 1, 3, 1, 4], [0, 1, -1, -1, -1], [0, 1, 3, 0, 3],
            [-1]*5, [0, 1, 3, 0, 3], [-1]*5, [0, 1, 3, 0, 3]
        ]], 'i1')
        act = np.zeros(view.shape[:2], 'i1')
        act[0, 11] = 13
        log, state = evaluate(view, act, split=13)
        np.testing.assert_array_equal(log['target'][0], [0,1,2,3,4,5,6,-1,-2,-1,-2,-1,-2])
        np.testing.assert_array_equal(np.flatnonzero(log['censored']), [12])
        self.assertEqual(log['learned'][0], 7)
        self.assertEqual(state['counts'].sum(), 4*7)
        visible = view[..., 2] >= 0
        np.testing.assert_allclose(log['prob'][visible].sum(-1), 1, atol=1e-6)
        self.assertTrue((log['prob'][~visible] == 0).all())
        np.testing.assert_allclose(log['prob'][0, 0], 1/7)
        np.testing.assert_allclose(log['prob'][0, 1, :4, 0], 4/7)

    def test_freeze_and_external_reuse(self):
        view = np.tile(np.array([0, 1, 2, 0, 3], 'i1'), (2, 10, 1))
        act = np.full((2, 10), 19, 'i1')
        view[:, 5, 3] = 1
        log, state = evaluate(view, act, split=5, learn_limit=[2, 9])
        np.testing.assert_array_equal(log['learned'], [2, 4])
        prefix, trained = evaluate(view[:, :5], act[:, :5], split=5, learn_limit=[2, 9])
        np.testing.assert_array_equal(prefix['prob'], log['prob'][:, :5])
        buf = BytesIO()
        np.savez(buf, **trained)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as initial:
            test, unchanged = evaluate(view[:, 4:], act[:, 4:], split=0, initial=initial)
        for key in state:
            np.testing.assert_array_equal(trained[key], state[key])
            np.testing.assert_array_equal(unchanged[key], state[key])
        np.testing.assert_array_equal(test['prob'][:, 1:], log['prob'][:, 5:])
        self.assertFalse(test['learned'].any())
        # A changed action first affects the following forecast, from level 2.
        act[:, 7] = 16
        changed, _ = evaluate(view, act, split=5, learn_limit=[2, 9])
        np.testing.assert_array_equal(changed['prob'][:, :8], log['prob'][:, :8])
        np.testing.assert_array_equal(changed['prob'][:, 8, :2], log['prob'][:, 8, :2])
        self.assertTrue((changed['prob'][:, 8, 2:, 0] < log['prob'][:, 8, 2:, 0]).all())
