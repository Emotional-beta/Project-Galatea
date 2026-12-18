import unittest
from unittest.mock import patch

import numpy as np

import scent
from experiment import run


class ScentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start, cls.net, cls.death, stream = scent.grow(scent.DEV, 64)
        cls.draws = scent.Draws(stream, 64)

    def test_growth_matches_fourth_group(self):
        data, logs = run("both", "moving", scent.DEV, 64, scent.START,
                         factory=lambda *a: scent.EventNet(*a, rule="history"),
                         watch=np.flatnonzero(self.start.alive).tolist())
        np.testing.assert_array_equal(data["death"], self.death)
        np.testing.assert_array_equal(data["food"], self.start.food)
        for i, log in logs.items():
            for attr in ("energy", "x", "y", "hand"):
                self.assertEqual(log[-1][attr], getattr(self.start, attr)[i])

    def test_too_late_to_change_action(self):
        draws = scent.Draws(np.random.SeedSequence(11), 64)
        late = scent.Case("late", timing="after")
        args = self.start, self.net, self.death, draws, late
        first = scent.branch(*args)
        draws.odor[:] = draws.noise
        second = scent.branch(*args)
        for k in first:
            np.testing.assert_array_equal(first[k], second[k])
        self.assertTrue(first["sniffs"].any())

    def test_cost_digestion_and_death(self):
        env = scent.World(np.zeros(3, int), 10)
        env.t = scent.START
        env.x[:] = env.fx
        env.y[:] = env.fy
        env.energy[:] = [65, 65, 6]
        net = scent.EventNet("both", 3, np.random.default_rng(1), rule="history")
        draws = scent.Draws(np.random.SeedSequence(12), 3)
        draws.sniff[0] = [0, 1, 0]
        draws.pick[0] = 0.99
        draws.food[0] = 0
        with patch.object(scent, "END", scent.START + 9):
            d = scent.branch(env, net, np.zeros(3, int), draws, scent.Case("early"))
        # Four seconds for previous digestion, then pick, swallow, three steps.
        np.testing.assert_array_equal(d["energy"], [65, 66, 0])
        np.testing.assert_array_equal(d["death"], [0, 0, scent.START + 5])
        np.testing.assert_array_equal(d["eaten"], [1, 1, 0])
        np.testing.assert_array_equal(d["sniffs"], [1, 0, 1])
        self.assertGreater(d["p_last"][0], 0.5)
        self.assertLess(d["p_last"][1], 0.5)
        self.assertEqual(d["p_last"][2], 0.5)

    def test_branch_does_not_change_parent_or_frozen_gate(self):
        energy = self.start.energy.copy()
        d = scent.branch(self.start, self.net, self.death, self.draws,
                         scent.Case("fixed_gate", learn_gate=False))
        np.testing.assert_array_equal(d["p_last"], 0.5)
        np.testing.assert_array_equal(self.start.energy, energy)
        np.testing.assert_array_equal(d["death"][~self.start.alive], self.death[~self.start.alive])
        self.assertEqual(self.start.t, 256)


if __name__ == "__main__":
    unittest.main()
