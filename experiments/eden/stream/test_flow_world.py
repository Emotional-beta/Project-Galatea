import unittest

import numpy as np

from flow_world import World


class WorldTests(unittest.TestCase):
    def test_signals_and_rules(self):
        w = World(12, 128)
        self.assertEqual(w.senses.shape, (1025, 128, 8))
        self.assertEqual(w.senses.dtype, np.int8)
        self.assertTrue((abs(w.senses) == 1).all())
        for values in (w.source, w.delay, w.sign):
            self.assertEqual(values.shape, (128, 3))
            self.assertTrue(np.issubdtype(values.dtype, np.integer))
        self.assertTrue(((0 <= w.source) & (w.source < 6)).all())
        self.assertTrue((np.diff(np.sort(w.source, axis=1), axis=1) > 0).all())
        self.assertTrue(((3 <= w.delay) & (w.delay <= 15)).all())
        self.assertTrue((abs(w.sign) == 1).all())
        self.assertTrue(((432 <= w.at) & (w.at <= 592)).all())
        x = w.senses[:, :, :6]
        self.assertLess(abs(x.mean()), .01)
        self.assertAlmostEqual((x[1:] != x[:-1]).mean(), .32, delta=.003)
        self.assertLess(abs((x[:, 1:] * x[:, :-1]).mean()), .01)

    def test_paired_modes(self):
        n = 64
        stable = World(31, n, 'stable')
        t = np.arange(24, 1025)[:, None]
        islands = np.arange(n)

        def read(column, lag):
            return stable.senses[t - lag, islands, stable.source[:, column]]

        old, new, tree = [read(i, stable.delay[:, i]) * stable.sign[:, i] for i in range(3)]
        noise = stable.senses[24:, :, 6] * old
        fruit_noise = stable.senses[24:, :, 7] * tree
        for flips in (noise, fruit_noise):
            self.assertAlmostEqual((flips < 0).mean(), .03, delta=.004)
        self.assertAlmostEqual(((noise < 0) & (fruit_noise < 0)).mean(), .03**2, delta=.0005)

        for kind in ('change', 'long', 'xor', 'jitter', 'null'):
            with self.subTest(kind=kind):
                w = World(31, n, kind)
                np.testing.assert_array_equal(w.senses[:, :, :6], stable.senses[:, :, :6])
                np.testing.assert_array_equal(w.senses[:, :, 7], stable.senses[:, :, 7])
                for field in ('at', 'source', 'sign'):
                    np.testing.assert_array_equal(getattr(w, field), getattr(stable, field))
                door = w.senses[24:, :, 6] * noise
                if kind == 'change':
                    np.testing.assert_array_equal(door, np.where(t >= w.at, new, old))
                    np.testing.assert_array_equal(w.senses[:24], stable.senses[:24])
                elif kind == 'long':
                    self.assertTrue((w.delay[:, 0] == 24).all())
                    np.testing.assert_array_equal(door, read(0, 24) * w.sign[:, 0])
                elif kind == 'xor':
                    np.testing.assert_array_equal(door, old * read(1, w.delay[:, 0]))
                elif kind == 'jitter':
                    candidates = [read(0, w.delay[:, 0] + d) * w.sign[:, 0] for d in (-1, 0, 1)]
                    self.assertTrue(np.any(candidates == door, axis=0).all())
                    self.assertAlmostEqual((door != old).mean(), .32 * 2 / 3, delta=.008)
                else:
                    self.assertAlmostEqual((door[1:] != door[:-1]).mean(), .32, delta=.008)
                    self.assertLess(abs((door * old).mean()), .02)

    def test_prefix_includes_time_zero(self):
        for kind in ('change', 'stable', 'null', 'long', 'xor', 'jitter'):
            short = World(44, 7, kind, duration=8)
            longer = World(44, 7, kind, duration=100)
            np.testing.assert_array_equal(short.senses, longer.senses[:9])


if __name__ == '__main__':
    unittest.main()
