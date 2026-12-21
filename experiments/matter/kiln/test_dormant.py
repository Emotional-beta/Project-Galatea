import unittest
from copy import deepcopy

import numpy as np

from core import Rules, World
from dormant import advance, can_sleep
from samples import impulse, strip


class DormantTest(unittest.TestCase):
    def compare(self, w, ref, n):
        self.assertIs(advance(w, n), w)
        ref.step(n)
        for name, value in vars(ref).items():
            np.testing.assert_equal(getattr(w, name), value, err_msg=name)
        w.check()

    def test_sleep_and_wake(self):
        full = strip(0xffffffff, bonded=True)
        bonds = full.b.copy()
        bonds.reshape(full.height, full.width, 2)[4, 1:, 1] = 0
        joined = World(full.shape(full.z), 173, bonded=bonds)
        for w in (full, joined):
            ref = deepcopy(w)
            self.assertTrue(can_sleep(w))
            for n in (0, 1, 23, 1025):
                self.compare(w, ref, n)
            for obj in (w, ref):
                impulse(obj, size=60)
            self.assertFalse(can_sleep(w))
            self.compare(w, ref, 30)
            self.assertGreater(w.counters[1], 0)

    def test_free_neighbors(self):
        for mobility in (0, 1):
            w = World([[0, 0], [0, 0]], 392, rules=Rules(mobility=mobility))
            self.assertEqual(can_sleep(w), mobility == 0)
            self.compare(w, deepcopy(w), 80)
            self.assertEqual(w.counters[5] > 0, mobility == 1)

    def test_dimer(self):
        bonds = np.zeros(12, dtype=np.int8)
        bonds[[0, 6, 8]] = 1
        for pivots in (False, True):
            w = World([[1, 2, 0], [1, 2, 1]], 31, bonded=bonds,
                      rules=Rules(mobility=1, pivots=pivots))
            self.assertEqual(can_sleep(w), not pivots)
            self.compare(w, deepcopy(w), 80)
            self.assertEqual(w.counters[6] > 0, pivots)

    def test_zero_barrier(self):
        w = strip(12, Rules(barrier=0, mobility=0))
        self.assertFalse(can_sleep(w))
        self.compare(w, deepcopy(w), 20)
        self.assertGreater(w.counters[0], 0)

    def test_invalid_duration(self):
        w = strip(3, bonded=True)
        for n in (-1, 1.5):
            with self.assertRaises(ValueError):
                advance(w, n)
