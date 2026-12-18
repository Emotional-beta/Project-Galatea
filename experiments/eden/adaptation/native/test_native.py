import unittest

import numpy as np

from native import CASES, HELD_OUT, HERE, Observer, probe, source, verify


class NativeTest(unittest.TestCase):
    def test_sampling(self):
        agent = Observer("both", 3, np.random.default_rng(1234), rule="history", replay=6)
        agent.s = np.zeros(3, int)
        agent.w.fill(1)
        agent.u.fill(0)
        agent.u[:, 0] = 1
        agent.u[2, 1] = 1
        agent.tried.fill(True)
        agent.tried[1, 0, 1] = False
        alt = np.ones(3, int)
        np.testing.assert_allclose(probe(agent, alt)[:, 0], [1/35, 1., .4+1/35])
        np.testing.assert_array_equal(source(agent, alt), [3, 2, 1])

    def test_records(self):
        for seed in HELD_OUT:
            with np.load(HERE / f"native-{seed}.npz") as data:
                cohort = data["1111_cohort"]
                for case in CASES:
                    reverse, uniform, priority, learn = case
                    prefix = "".join(map(str, case)) + "_"
                    d = {k[len(prefix):]: data[k] for k in data if k.startswith(prefix)}
                    if uniform and priority and learn:
                        verify(seed, reverse, d)
                    np.testing.assert_array_equal(d["cohort"], cohort)
                    np.testing.assert_array_equal(d["alive"], d["death"] == 0)
                    self.assertFalse((d["alive"] & ~cohort).any())
                    if reverse:
                        np.testing.assert_array_equal(d["first_new"], d["eat"])
                    for key in ("eat", "pick"):
                        occurred = d[key] > 0
                        np.testing.assert_array_equal(occurred, d[key+"_source"] > 0)
                        self.assertFalse((occurred & ~cohort).any())
                        if not uniform:
                            self.assertFalse((d[key+"_source"] == 3).any())
                        if not priority:
                            self.assertFalse((d[key+"_source"] == 2).any())
                        random = d[key+"_source"] == 3
                        np.testing.assert_allclose(d[key+"_p"][random], 1/35)


if __name__ == "__main__":
    unittest.main()
