import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from cold import ColdSample, ColdReading
from core import World, Rules
from samples import crystal, strip, impulse, stiffness
from sheet import network_conductance


class ColdTest(unittest.TestCase):
    def same_world(self, got, expected):
        for field, value in vars(expected).items():
            np.testing.assert_equal(getattr(got, field), value, err_msg=field)

    def test_moving_dimer(self):
        grid = np.zeros((3, 8), dtype=int)
        grid[:, :4] = crystal(3, 4)
        grid[1, 5:7] = [1, 3]
        w = World(grid, 31, bonded=True, rules=Rules(mobility=1)).step(4)
        sample = ColdSample(w)
        self.assertFalse(sample.can_skip)
        origin = deepcopy(w)
        impulse(w)
        w.step(2)
        for n in (120, 0, 37, 120):
            expected = deepcopy(origin).step(n)
            reading = sample.read(n)
            self.assertEqual(reading.tick, expected.tick)
            self.assertEqual(reading.links, expected.b.sum())
            self.assertAlmostEqual(reading.g, network_conductance(*expected.adjacency()))
            self.assertAlmostEqual(reading.k, stiffness(expected))
            if n:
                self.assertGreater(expected.counters[6], origin.counters[6])
            got = sample.snapshot(n)
            self.same_world(got, expected)
            for obj in (got, expected):
                impulse(obj, size=60)
                obj.step(20)
            self.same_world(got, expected)
        self.same_world(sample.snapshot(), origin)

    def test_lazy_read(self):
        w = strip(1, bonded=True).step(2)
        with patch("cold.stiffness", wraps=stiffness) as k, \
                patch("cold.network_conductance", wraps=network_conductance) as g, \
                patch("cold.advance", side_effect=AssertionError):
            sample = ColdSample(w)
            self.assertTrue(sample.can_skip)
            k.assert_not_called()
            g.assert_not_called()
            first = sample.read()
            self.assertEqual(sample.read(10**12),
                             ColdReading(2 + 10**12, first.links, first.g, first.k))
            k.assert_called_once()
            g.assert_called_once()
        self.same_world(sample.snapshot(100), w.step(100))

    def test_invalid(self):
        hot = strip(1)
        impulse(hot)
        for w in (hot, strip(1, height=2), strip(1, Rules(barrier=0))):
            with self.assertRaises(ValueError):
                ColdSample(w)
        sample = ColdSample(strip(1))
        for query in (sample.read, sample.snapshot):
            for n in (-1, 1.2):
                with self.assertRaises(ValueError):
                    query(n)
