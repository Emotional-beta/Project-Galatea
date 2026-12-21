"""Run from window/ with python -B -m unittest test_visual_pages."""
from io import BytesIO
import unittest

import numpy as np

import visual_pages as v


class VisualPagesTest(unittest.TestCase):
    def test_observations_and_resume(self):
        view = np.array([[
            [-1, 0, 3, 1, 1], [0, 1, 3, -1, 3], [0, 1, -1, -1, -1],
            [0, 1, 3, 2, 4], [-1]*5, [0, 1, 3, 2, 4], [-1]*5,
            [0, 0, 4, 0, 2], [0, 1, 3, 0, 4], [0, 1, 3, 1, 3]
        ]], 'i1')
        act = np.array([[16, 1, 2, 3, 4, 19, 13, 1, 2, 3]], 'i1')
        state, log = v.update(137, view, act)
        np.testing.assert_array_equal(log['recall'][0], [-1]*8 + [142, 142])
        np.testing.assert_array_equal(np.flatnonzero(log['after_sleep']), [8])
        pages = state['pages'][0, :state['size'][0]]
        np.testing.assert_array_equal(pages['outcome'],
                                      [v.VISIBLE, v.VANISHED, v.LEFT, v.SLEEP, v.VANISHED, v.VISIBLE])
        np.testing.assert_array_equal(pages['act'], [16, 1, 3, 19, 1, 2])
        np.testing.assert_array_equal(pages['delta_x'], [-2] + [v.UNKNOWN]*4 + [1])
        np.testing.assert_array_equal(pages['delta_depth'], [2] + [v.UNKNOWN]*4 + [-1])
        self.assertEqual(state['pending']['tick'][0], 146)
        first, a = v.update(137, view[:, :6], act[:, :6])
        self.assertEqual(first['pending']['outcome'][0], -1)
        asleep, _ = v.update(143, view[:, 6:7], act[:, 6:7], first)
        np.testing.assert_array_equal(asleep['pending'], np.full(1, -1, v.PAGE))
        buf = BytesIO()
        np.savez_compressed(buf, **first)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as archive:
            second, b = v.update(143, view[:, 6:], act[:, 6:], archive)
        for key in state:
            np.testing.assert_array_equal(second[key], state[key])
        for key in log:
            np.testing.assert_array_equal(np.concatenate((a[key], b[key]), axis=1), log[key])

    def test_eviction_and_private_rows(self):
        view = np.tile(np.array([0, 0, 2, 0, 1], 'i1'), (2, 98, 1))
        view[1, 0, 2] = 1
        act = np.zeros(view.shape[:2], 'i1')
        empty, _ = v.update(143, view[:, :0], act[:, :0])
        state, log = v.update(143, view, act, empty)
        np.testing.assert_array_equal(state['size'], [96, 96])
        np.testing.assert_array_equal(log['recall'][0], [-1] + [143]*96 + [-1])
        self.assertTrue((log['recall'][1] == -1).all())


if __name__ == '__main__':
    unittest.main()
