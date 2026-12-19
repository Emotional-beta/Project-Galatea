"""Run with python -B -m unittest test_natural from this directory."""
import unittest

from natural import BOARD, DAY, DIST, Garden, NEW, OLD, OUT, candidate, match, np, visits


def make_trace(xs, actions):
    z = np.zeros((len(xs), 16))
    z[:, 0] = [BOARD.index[x, 0] for x in xs]
    z[:, 5] = actions
    z[:, 15] = 1
    return z


class NaturalTest(unittest.TestCase):
    def test_candidate(self):
        z = make_trace([1, 1, 1, 1, 0, 0], [13, 11, 14, 0, 10, 0])
        self.assertEqual(candidate(z), (BOARD.index[0, 0], 2))
        self.assertEqual(candidate(z[:3]), (None, 0))

    def test_excursions(self):
        z = make_trace([2, 1, 0, 0, 1, 0, 3, 3, 0, 0, 4, 3, 2, 1, 0],
                       [0, 0, 0, 10, 1, 0, 14, 11, 15, 10, 14, 0, 0, 0, 0])
        stats = visits(z, BOARD.index[0, 0], BOARD.index[3, 0])
        self.assertEqual(stats, dict(free_min=50, returns=2, after_meal=1,
                                    departures=1, free_departures=0))

    def test_control(self):
        self.assertIsNone(match(OLD[0], OLD[0], NEW))
        control = match(OLD[0], NEW[0], NEW)
        self.assertIsNotNone(control)
        np.testing.assert_array_equal(DIST[control, NEW], DIST[OLD[0], NEW])

    def test_replay(self):
        key = "stable-12301.npz"
        for branch, trees in (("keep", OLD), ("shift", NEW)):
            p = Garden.load(OUT / f"end58-{key}")
            self.assertEqual(p.tick, 58*DAY)
            p.tree[:] = trees
            with np.load(OUT / f"{branch}-{key}") as f:
                np.testing.assert_array_equal(p.run(DAY), f["trace"][:, :DAY])
