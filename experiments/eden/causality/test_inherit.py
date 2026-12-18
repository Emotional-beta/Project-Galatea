"""Regression checks for the 001-F handoff."""
import unittest

import numpy as np

from inherit import (DURATION, F_RESULTS, SEEDS, Start, load_start, paired,
                     replay, scene)
from initiative import journey


class Inheritance(unittest.TestCase):
    def test_saved_handoff(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                b = Start(seed)
                arms = [load_start(seed, a) for a in (0, 1)]
                with np.load(F_RESULTS / f"initiative-{seed}.npz") as data:
                    expected = data["change_learn"]
                for arm, d in enumerate(arms):
                    np.testing.assert_array_equal(d["index"], b.index)
                    np.testing.assert_array_equal(d["checkpoint"], expected[arm])
                    np.testing.assert_array_equal(d["alive"], d["energy"] > 0)
                    at = d["at"][d["alive"]]
                    self.assertTrue(((at >= DURATION) & (at <= DURATION + 7)).all())
                np.testing.assert_array_equal(paired(seed), arms[0]["alive"] & arms[1]["alive"])

    def test_first_outing(self):
        b = Start(SEEDS[0])
        world = scene(b, "change", 9)
        # At 1 the door has not been touched. At 3 failures just returned.
        early = replay(b, world, 0, end=1)
        returned = replay(b, world, 0, end=3)
        for key in ("at", "energy", "hist", "m", "u", "w", "mass", "loss"):
            np.testing.assert_array_equal(early[key], returned[key])
        self.assertEqual(set(early["at"]), {3, 8})
        np.testing.assert_array_equal(early["mass"].sum(1), np.ones(b.n))

        # At 4 some failed attempts are already waiting and others went again.
        later = replay(b, world, 0, end=4)
        waiting = later["checkpoint"][:, 2] == 1
        self.assertTrue(waiting.any())
        self.assertTrue((later["at"][waiting] == 8).all())
        np.testing.assert_array_equal(later["energy"][waiting], b.energy[waiting] - 8)
        self.assertFalse(later["count"][waiting].any())
        self.assertFalse(later["total"][waiting].any())
        expected = journey(b, scene(b, "change", 4), 0, "learn")
        np.testing.assert_array_equal(later["checkpoint"], expected)


if __name__ == "__main__":
    unittest.main()
