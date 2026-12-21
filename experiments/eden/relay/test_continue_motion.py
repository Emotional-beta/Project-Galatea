import unittest

import numpy as np

from continue_motion import advance
from forecast import evaluate


class ContinueMotionTest(unittest.TestCase):
    def test_boundary_matches_uninterrupted_learning(self):
        view = np.tile(np.array([0, 1, 3, 0, 3], 'i1'), (3, 13, 1))
        view[0, 1::3, 3] = 1
        view[1, 5, 2:] = -1
        view[2, 5] = -1
        view[1, 8:, 2] = 7
        act = np.tile(np.arange(13, dtype='i1'), (3, 1))
        act[2, 5] = 13
        act[:, 3] = 19
        ids = np.array([1, 4, 7])

        def reference(end):
            log, state = evaluate(view[:, :end], act[:, :end], end)
            return dict(**state, ids=ids, tick=100+end, learned=log['learned'],
                        pending=log['censored'][:, -1], tail_view=view[:, end-2:end],
                        tail_act=act[:, end-2:end])

        state = reference(5)
        for start, stop in ((5, 6), (6, 9), (9, 13)):
            state = advance(state, view[:, start:stop], act[:, start:stop], 100+start)
            expected = reference(stop)
            self.assertEqual(state.keys(), expected.keys())
            for key, value in expected.items():
                np.testing.assert_array_equal(state[key], value, err_msg=key)
