import unittest
import numpy as np

from free_life import initialize, PLANS, MODES, START, STOP, ADULT, END, SEEDS, PILOT, HERE
from summarize_free import load


class FreeLifeTests(unittest.TestCase):
    def test_natural_reproduces_unbranched_half(self):
        b = initialize(PILOT, "half").grow(END)
        with np.load(HERE / f"free-{PILOT}.npz") as f:
            np.testing.assert_array_equal(b.death, f["natural_stable_death"])
            np.testing.assert_array_equal(b.env.alive, f["natural_stable_alive"])

    def test_contacts_and_branches(self):
        d = load((PILOT, *SEEDS))
        for name, plan in PLANS.items():
            p = name + "_"
            scheduled = np.zeros_like(d[p+"misses"])
            for i in plan:
                scheduled += d[p+"opportunities"] >= i
            np.testing.assert_array_equal(scheduled, d[p+"misses"])
            np.testing.assert_array_equal(scheduled > 0, d[p+"last_miss"] > START)
            self.assertTrue((d[p+"last_miss"] <= STOP).all())
            for mode in MODES:
                m = p + mode + "_"
                death = d[m+"death"]
                for t, k in ((START,"entered"), (STOP,p+"grown"), (ADULT,p+"adult"), (END,m+"alive")):
                    np.testing.assert_array_equal((death == 0) | (death > t), d[k])
                probe = d[m+"probe"]
                np.testing.assert_array_equal(probe, d[p+"stable_probe"])
                self.assertTrue(((probe == 0) | (probe > ADULT)).all())
                for key, delay in (("next", 0), ("after", 6)):
                    t = d[m+key]
                    self.assertTrue(((t == 0) | ((probe > 0) & (t > probe+delay))).all())
                    self.assertTrue((d[m+key+"_alt"] <= (t > 0)).all())
            for k in ("next", "next_alt"):
                np.testing.assert_array_equal(d[p+"once_"+k], d[p+"reverse_"+k])


if __name__ == "__main__":
    unittest.main()
