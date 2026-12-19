"""Run with python -m unittest test_habitat from this directory."""
import unittest

import numpy as np

if __package__:
    from . import habitat as h
else:
    import habitat as h


class HabitatTest(unittest.TestCase):
    def test_mixed_actions(self):
        s = h.init(4)
        self.assertEqual(s.shape, (4, 4, 4))
        self.assertEqual(s.dtype, np.int16)
        indices = np.arange(4)
        for tick, expected in enumerate(([1, 11, 1, 1], [11, 10, 2, 2], [11, 10, 3, 3])):
            changed = h.touch(s, indices, indices, indices, tick, 0)
            np.testing.assert_array_equal(changed, [tick < 2, tick < 2, True, True])
            np.testing.assert_array_equal(s[indices, indices, indices], expected)
        self.assertEqual(s[1, 1, 0], 10)
        np.testing.assert_array_equal(s[indices, (indices + 1) % 4], [[0, 2, 0, 0]] * 4)
        h.advance(s, 3, 2)
        self.assertEqual(s[1, 1, 1], 0)
        self.assertTrue(np.all((s[:, :, 2] >= 4) & (s[:, :, 2] <= 6)))
        h.advance(s, 6, 0)
        self.assertFalse(s[:, :, 2].any())

    def test_growth_and_water(self):
        s = h.init(1)
        idx = np.array([0])
        h.touch(s, idx, idx, idx, 1, 0)
        h.advance(s, 72, 0)
        self.assertEqual(s[0, 0, 0], 1)
        h.touch(s, idx, idx, idx + 1, 73, 0)
        for tick, sky, stage in [(144, 0, 2), (216, 1, 3), (288, 1, 4),
                                 (360, 0, 5), (432, 0, 0)]:
            h.advance(s, tick, sky)
            self.assertEqual(s[0, 0, 0], stage)
        self.assertEqual(s[0, 0, 1], 3)
        self.assertEqual(s[0, 1, 1], 4)

    def test_persistence_and_continuation(self):
        s = h.init(2)
        rows = np.arange(2)
        for tick in range(9):
            h.touch(s, rows, rows, rows * 0 + 3, tick, 0)
        stones = s[:, :, 3].copy()
        self.assertEqual(stones[0, 0], 17)
        for tick in range(28 * 144):
            h.advance(s, tick, h.weather_at(tick))
        np.testing.assert_array_equal(s[:, :, 3], stones)
        resumed = np.frombuffer(s.tobytes(), np.int16).copy().reshape(s.shape)
        for tick in range(28 * 144, 35 * 144):
            for state in (s, resumed):
                sky = h.weather_at(tick)
                h.advance(state, tick, sky)
                h.touch(state, rows, (rows + tick // 4) % 4, (rows + tick) % 4, tick, sky)
        np.testing.assert_array_equal(s, resumed)
