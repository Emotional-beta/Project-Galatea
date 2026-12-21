"""004-H. Read the previous households without advancing them."""
import unittest

import glimpse_elders as elders
from glimpse_base import BEGIN, END, G, SPAN, eq, readnp


class ElderEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = elders.origin()["stable-26219.npz"]

    def test_household(self):
        name = self.row["file"]
        world, wheel = elders.load(26219, "stable", -1, self.row)
        p, _, eyes, _, _, room, _, dev = world
        self.assertEqual((BEGIN, END), (1109*144, 1205*144))
        self.assertEqual(p.tick, BEGIN)
        prior = elders.read_world(26219, "stable", G.seniors(2))
        eq(p.y.at, prior[0].y.at + SPAN*600)
        final = G.seniors(3)
        counter = readnp(final/"counter"/name)
        self.assertEqual(counter["tick"], BEGIN)
        eq(counter["ids"], p.ids)
        eq(wheel, counter["wheel"])
        for key, data in (("room", room), ("eyes", eyes), ("tool", dev)):
            for field, value in readnp(final/key/name).items():
                eq(data[field], value)

    def test_invalid_entry(self):
        for key, value in (("block", 2), ("tick", BEGIN-1), ("visitors", 1),
                           ("counter", ""), ("room", "")):
            with self.subTest(field=key), self.assertRaises(AssertionError):
                elders.load(26219, "stable", -1, {**self.row, key: value})


if __name__ == "__main__":
    unittest.main()
