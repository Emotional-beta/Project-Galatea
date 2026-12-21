import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

import bench


class BenchTests(unittest.TestCase):
    def test_placement(self):
        for cut, a, b, grain in product((2, 3, 4), (0, 1), (0, 1), ("rows", "shift", "band")):
            w = bench.prepare(6, cut, a, b, 0, 1, grain)
            z = w.shape(w.z)
            self.assertEqual((z[cut-1, 0] == 1, z[cut, 0] == 1), (a, b))
            np.testing.assert_array_equal(np.bincount(w.z), [0, 18, 9, 9])
            locks = {"rows": [3, 0]*3, "shift": [0, 3]*3, "band": [3]*3 + [0]*3}
            np.testing.assert_array_equal((z == 3).sum(axis=1), locks[grain])
            h, v = w.adjacency()
            self.assertTrue(h.all() and not v[cut-1].any() and v.sum() == 24)
            flipped = bench.prepare(6, cut, a, b, 1, 1, grain)
            np.testing.assert_array_equal(flipped.shape(flipped.z),
                                          np.vstack((z[:cut], z[cut:, ::-1])))

    def test_grain_and_timing(self):
        outputs = []
        for grain in ("rows", "shift", "band"):
            w = bench.prepare(10, 5, 1, 0, 0, 42, grain)
            snapshots = []
            step = w.step

            def record_step(duration):
                step(duration)
                snapshots.append((w.tick, w.external, w.h.tobytes(), w.b.tobytes()))

            with patch.object(bench, "prepare", return_value=w), patch.object(w, "step", record_step):
                result = bench.run(10, 5, 1, 0, (0, 4, 8, 5, 4), 42, grain=grain, detailed=True)
            self.assertEqual([s[:2] for s in snapshots[:2]], [(24, 80), (96, 120)])
            if not outputs:
                baseline = snapshots
            self.assertEqual(snapshots, baseline)
            self.assertEqual((w.tick, w.h.sum(), result.residual), (128, 0, 0))
            self.assertEqual(result.lamp, int(result.g > 0))
            outputs.append((w, result))
        ref, r = outputs[0]
        self.assertEqual((r.lamp, r.touch, r.links), (1, 2, 167))
        self.assertAlmostEqual(r.k, .22065736884400636)
        self.assertAlmostEqual(r.g, .9282532565972416)
        for w, result in outputs[1:]:
            np.testing.assert_array_equal(w.b, ref.b)
            np.testing.assert_array_equal(w.counters, ref.counters)
            self.assertEqual((w.external, result.g), (ref.external, r.g))
        self.assertTrue(any(abs(result.k - r.k) > 1e-6 for _, result in outputs))

    def test_idle_and_fast_path(self):
        with patch.object(bench, "network_conductance", side_effect=AssertionError):
            result = bench.run(6, 2, 0, 1, (0, 0, 0, 5, 0), 9)
            self.assertEqual(result, bench.Result(0, 0, 0., None, 54, 0))
        for flip in (0, 1):
            args = (6, 4, 1, 1, (flip, 0, 24, 5, 24), 9)
            fast, full = bench.run(*args), bench.run(*args, detailed=True)
            self.assertEqual(fast.lamp, int(full.g > 0))
            self.assertEqual((fast.k, fast.links), (full.k, full.links))

    def test_touch_thresholds(self):
        for expected, k in enumerate((.05999, .06, .16, .25)):
            with patch.object(bench, "stiffness", return_value=k):
                self.assertEqual(bench.run(6, 2, 1, 0, (0, 0, 0, 0, 0), 1).touch, expected)

    def test_invalid(self):
        for args in ((4, 2, 0, 1, 0), (7, 3, 0, 1, 0), (6, 1, 0, 1, 0),
                     (6, 5, 0, 1, 0), (6, 2, 2, 1, 0), (6, 2, 0, -1, 0)):
            self.assertRaises(ValueError, bench.prepare, *args, 1)
        self.assertRaises(ValueError, bench.prepare, 6, 2, 1, 0, 0, 1, "cols")
        for action in ((2, 1, 1, 1, 1), (0, -1, 0, 1, 0), (0, 0, 0, 6, 0),
                       (0, 0, -1, 1, 0), (0, 0, 0, 1, 25), (0, 1.5, 1, 1, 1)):
            self.assertRaises((ValueError, TypeError), bench.run, 6, 2, 1, 0, action, 1)


if __name__ == "__main__":
    unittest.main()
