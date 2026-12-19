"""Admission, consumption, and time-accounting checks using unchanged 001 archives."""
import unittest

from morning import (DAWN, EVENING, HOME, HANG, Garden, Morning, np, probe)
from garden import ORIGINAL


def evening():
    p = Garden.load(ORIGINAL / "end-stable-12301.npz")
    p.expand(21)
    p.move_trees(18)
    p.run(EVENING)
    p.y.pos[:] = HOME
    return p


class PhysicalChecks(unittest.TestCase):
    def test_no_basket_matches_original(self):
        p = evening()
        _, trace = probe(p, 0, "none")
        np.testing.assert_array_equal(trace[:, :, :16], p.run(trace.shape[1]))

    def test_delivered_fruit_can_be_eaten(self):
        p = evening()
        p.__class__ = Morning
        p.begin(0, "good")
        # Wake at home with an empty stomach, enough hunger and accurate expectations.
        p.start = p.tick - DAWN
        p.offer[:] = 0
        p.y.energy[:] = 18.
        p.s[:] = .1
        p.asleep[:] = False
        p.pending[:] = -1
        p.expected[:] = p.calories[:] = 0
        p.stock[:] = 3
        p.belief[:] = 4
        j = int(p.fertile()[0])
        p.belief[0, j] = 28.
        trace = p.step()
        self.assertEqual(trace[0, 5], 11 + j)
        self.assertEqual(p.home.sum(), 0)
        self.assertEqual(p.stock[0, j], 2)
        self.assertTrue(p.ate_here[0])
        self.assertEqual(p.step()[0, 12], 0)
        self.assertEqual(p.step()[0, 12], 28)

    def test_shortage(self):
        p = evening()
        p.__class__ = Morning
        p.begin(1, "good")
        p.start = p.tick - DAWN
        p.stock[:] = 0
        p.stock[0, p.fertile()[0]] = 1
        p.offer[:] = 0
        p.step()
        self.assertFalse(p.reserve_missing[0])
        self.assertTrue(p.missing[0])

    def test_preparation_does_not_spend_an_extra_step(self):
        p = evening()
        p.s[:] = .1
        p.asleep[:] = False
        p.startE += 95 - p.y.energy
        p.y.energy[:] = 95
        a, log = probe(p, 0, "good")
        self.assertEqual(a[0]["prep"], 10)
        self.assertEqual(log[0, 0, 5], HANG)
        self.assertEqual(log[0, 0, 6], 94.5)
        self.assertEqual(log[0, 0, 0], HOME)

    def test_late_sleep_can_skip_the_offer(self):
        p = evening()
        p.run(24)
        p.y.pos[:] = HOME
        p.asleep[:] = True
        p.s[:] = 1.
        p.startE += 95 - p.y.energy
        p.y.energy[:] = 95
        rows, log = probe(p, 0, "good")
        self.assertEqual(rows[0]["start_t"], -1)
        self.assertEqual(rows[0]["prep"], 0)
        self.assertEqual(log.shape[1], 84)
        np.testing.assert_array_equal(log[:, :, :16], p.run(84))


if __name__ == "__main__":
    unittest.main()
