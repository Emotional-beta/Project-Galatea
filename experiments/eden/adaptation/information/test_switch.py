import unittest
from unittest.mock import patch

import numpy as np

import scent
from switch import MID, simulate


class SwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = simulate(scent.DEV, 128)

    def test_unchanged_arms_match_original(self):
        env, net, death, stream = scent.grow(scent.DEV, 128)
        draws = scent.Draws(stream, 128)
        for arm, timing in (("UU", "before"), ("NN", "noise")):
            result = scent.branch(env, net, death, draws, scent.Case(timing, timing=timing))
            np.testing.assert_array_equal(self.d[arm + "_death"], result["death"])
            np.testing.assert_array_equal(self.d[arm + "_energy"][:, -1], result["energy"])
            np.testing.assert_array_equal(self.d[arm + "_p"][:, -1], result["p_last"])
            for k in ("offers", "sniffs", "eaten", "good"):
                np.testing.assert_array_equal(self.d[arm + "_" + k].sum(1), result[k])
                np.testing.assert_array_equal(self.d[arm + "_" + k][:, -1], result["late_" + k])

    def test_identical_pre_switch_and_no_learning_after_death(self):
        for prefix in ("U", "N"):
            for k in ("offers", "sniffs", "eaten", "good", "p", "energy"):
                np.testing.assert_array_equal(self.d[prefix + "U_" + k][:, :2],
                                              self.d[prefix + "N_" + k][:, :2])
            for arm in (prefix + "U", prefix + "N"):
                death = self.d[arm + "_death"]
                np.testing.assert_array_equal(self.d[prefix + "_alive384"], (death == 0) | (death > MID))
                gone = (death > 0) & (death <= MID)
                np.testing.assert_array_equal(self.d[arm + "_offers"][gone, 2:], 0)
                np.testing.assert_array_equal(self.d[arm + "_p"][gone, 1], self.d[arm + "_p"][gone, -1])

    def test_original_cue_read_and_credit_times(self):
        env = scent.World([0], 9)
        env.t = scent.START
        env.x[:] = env.fx
        env.y[:] = env.fy
        net = scent.EventNet("both", 1, np.random.default_rng(3), rule="history")
        draws = scent.Draws(np.random.SeedSequence(5), 1)
        draws.sniff[0] = 0
        draws.odor[0] = 1
        draws.noise[0] = 0

        class Trace(scent.Choice):
            def pick(self, rows, seen, u):
                log.append(("pick", seen.item()))
                return super().pick(rows, seen, u)

            def update(self, rows, paid, recalled, action, reward):
                log.append(("update", recalled.item()))
                super().update(rows, paid, recalled, action, reward)

        for timing, seen, recalled in (("before", 1, 1), ("noise", 0, 0), ("after", 2, 1)):
            for end in (264, 265):
                log = []
                with patch.object(scent, "Choice", Trace), patch.object(scent, "END", end):
                    out = scent.branch(env, net, np.zeros(1, int), draws, scent.Case(timing, timing=timing))
                self.assertEqual(out["sniffs"].item(), 1)
                expected = [("pick", seen)]
                if end == 265:
                    expected.append(("update", recalled))
                self.assertEqual(log, expected)


if __name__ == "__main__":
    unittest.main()
