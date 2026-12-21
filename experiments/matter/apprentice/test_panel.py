import unittest
from itertools import permutations
from unittest.mock import patch

import numpy as np

import bench
from panel import Panel, Signals


def snapshot(w):
    arrays = (w.z, w.ids, w.h, w.deg, w.b, w.counters)
    return (w.tick, w.rng, w.external, w.start, *(a.tobytes() for a in arrays))


class PanelTests(unittest.TestCase):
    def test_reflection(self):
        p = Panel(8, 3, 1, 1, 42, range(4), "band")
        p.press(3, 0, 1)
        w = p.w
        slots = w.b.reshape(8, 8, 2)
        slots[3, 0, 0] = slots[6, 1, 1] = 0
        w.deg = w.degrees()
        w.start = -w.binding()
        w.apply(np.arange(64), np.arange(64))
        w.check()
        before = snapshot(w)
        p._mirror()
        w.check()
        self.assertEqual(p.turned, 1)
        self.assertEqual((slots[3, 6, 0], slots[6, 6, 1]), (0, 0))
        self.assertFalse(slots[:, -1, 0].any() or slots[-1, :, 1].any())
        for field in (w.h, w.ids):
            np.testing.assert_array_equal(field[:24], np.arange(24))
            np.testing.assert_array_equal(field[24:], np.arange(24, 64).reshape(5, 8)[:, ::-1].ravel())
        p._mirror()
        self.assertEqual(p.turned, 0)
        self.assertEqual(snapshot(w), before)

    def test_blocked_reflection_equals_wait(self):
        p, q = [Panel(8, 3, 1, 0, 42, range(4)) for _ in range(2)]
        for panel in (p, q):
            w = panel.w
            w.b.reshape(8, 8, 2)[2, 4, 1] = 1
            w.deg = w.degrees()
            w.start = -w.binding()
            w.check()
        p.press(0, 2, 1)
        q.press(3, 2, 1)
        self.assertEqual(snapshot(p.w), snapshot(q.w))
        self.assertEqual((p.turned, p.w.tick, p.sense().lamp), (0, 16, 1))

    def test_rewiring_and_clock(self):
        actions = [(0, 0, 1), (1, 2, 24), (3, 1, 2), (1, 5, 7), (2, 0, 1)]
        reference = []
        for wiring in permutations(range(4)):
            p = Panel(6, 3, 0, 0, 42, wiring)
            clock = bench.prepare(6, 3, 0, 0, 0, 42)
            for i, (op, row, power) in enumerate(actions):
                p.press(wiring.index(op), row, power)
                clock.step(16)
                self.assertEqual((p.w.tick, p.w.rng, p.w.residual()), (clock.tick, clock.rng, 0))
                if i == 1:
                    self.assertEqual(p.w.external, 144)
                if i == 3:
                    self.assertEqual(p.w.external, 186)
                if i == 4:
                    self.assertFalse(p.w.h.any())
                if wiring == (0, 1, 2, 3):
                    reference.append(snapshot(p.w))
                self.assertEqual(snapshot(p.w), reference[i])

    def test_sense_and_no_implicit_cooling(self):
        p = Panel(6, 2, 1, 1, 31, range(4))
        self.assertEqual(p.sense(), Signals(0, 0, 0, 0))
        p.press(0, 0, 1)
        p.press(1, 5, 1)
        for _ in range(9):
            p.press(3, 0, 1)
        before = snapshot(p.w)
        self.assertEqual(p.sense()[:2], (1, 1))
        for level, k in enumerate((.059, .06, .16, .25)):
            with patch.object(bench, "stiffness", return_value=k):
                self.assertEqual(p.sense().touch, level)
        self.assertEqual(snapshot(p.w), before)
        p.press(2, 0, 1)
        self.assertEqual(p.sense().warm, 0)

    def test_invalid(self):
        for wiring in ((0, 0, 2, 3), (0, 1, 2), (0, 1, 2, 4)):
            self.assertRaises(ValueError, Panel, 6, 2, 0, 0, 42, wiring)
        p = Panel(6, 2, 0, 0, 42, range(4))
        for args in ((-1, 0, 1), (4, 0, 1), (0, -1, 1), (0, 6, 1), (1, 2, 0), (1, 2, 25)):
            self.assertRaises(ValueError, p.press, *args)
        self.assertEqual(p.w.tick, 0)


if __name__ == "__main__":
    unittest.main()
