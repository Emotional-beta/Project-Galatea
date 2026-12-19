"""Focused checks for map growth and continuity. Run from tomorrow/."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from garden import DAY, ORIGINAL, Days, Garden, grid


class GardenTests(unittest.TestCase):
    source = ORIGINAL / "end-stable-12908.npz"

    def test_first_day_matches_old_kernel(self):
        p = Garden.load(self.source)
        q = Days.load(self.source)
        np.testing.assert_array_equal(p.run(DAY), q.run(DAY))
        for a, b in ((p, q), (p.y, q.y)):
            for key, value in vars(b).items():
                if key != "y":
                    np.testing.assert_array_equal(getattr(a, key), value, err_msg=key)

    def test_growing_preserves_internal_edges(self):
        for small, large in ((5, 13), (13, 21)):
            a, b = grid(small), grid(large)
            old = slice(0, small ** 2)
            np.testing.assert_array_equal(a.X, b.X[old])
            np.testing.assert_array_equal(a.Y, b.Y[old])
            internal = a.D != np.arange(small ** 2)[:, None]
            np.testing.assert_array_equal(a.D[internal], b.D[old][internal])
            self.assertEqual(b.index[0, 0], 12)
            self.assertEqual(len(b.index), large ** 2)
            np.testing.assert_array_equal(a.RAMP, b.RAMP[old])
            distance = abs(b.X[b.D] - b.X[:, None]) + abs(b.Y[b.D] - b.Y[:, None])
            self.assertEqual(distance.max(), 1)

    def test_routes_take_two_and_three_ticks(self):
        for width, distance in ((13, 10), (21, 18)):
            p = Garden.load(self.source).select([5, 6])
            p.expand(width)
            p.move_trees(distance)
            p.y.pos[:] = 12
            p.y.energy[:] = 16
            p.s[:] = 0
            p.asleep[:] = False
            p.stock[:] = 3
            p.belief[:] = [[28, 4], [4, 28]]
            p.seen[:] = 1
            p.expected[:] = 0
            p.calories[:] = 0
            p.pending[:] = -1
            while distance:
                np.testing.assert_array_equal(p.orient()[0].diagonal(), distance)
                np.testing.assert_array_equal(p.step()[:, 5], [14, 15])
                distance = max(0, distance - 8)
            np.testing.assert_array_equal(p.y.pos, p.tree.diagonal())
            np.testing.assert_array_equal(p.step()[:, 5], [11, 12])
            np.testing.assert_array_equal(p.step()[:, 12], 0)
            expected = np.where(p.fertile() == np.arange(2), 28, 4)
            np.testing.assert_array_equal(p.step()[:, 12], expected)

    def test_resume_after_expansion_and_isolated_row(self):
        p = Garden.load(self.source).select([0, 4, 7])
        p.expand(21)
        p.move_trees(18)
        p.run(63)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tmp.npz"
            p.save(path)
            q = Garden.load(path)
        self.assertEqual(q.width, 21)
        single = q.select([2])
        expected = p.run(DAY)
        np.testing.assert_array_equal(expected, q.run(DAY))
        np.testing.assert_array_equal(expected[[2]], single.run(DAY))


if __name__ == "__main__":
    unittest.main()
